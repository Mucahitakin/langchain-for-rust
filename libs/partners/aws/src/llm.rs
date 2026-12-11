//! `BedrockLLM`: text completion with Bedrock models through InvokeModel
//! and InvokeModelWithResponseStream, with the request and reply shapes of
//! `langchain_aws.llms.bedrock.LLMInputOutputAdapter` for a prompt.

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine;
use futures::{StreamExt, stream};
use langchain_core::language_models::{Generation, GenerationStream, Llm};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::auth::{BedrockAuth, client, resolve_region};
use crate::converse::ChatBedrockConverse;
use crate::eventstream;
use crate::util::{encode_label, parse_model_provider, py_dumps, str_of, truthy};

/// The provider name of [`BedrockLlm`] requests.
const PROVIDER: &str = "bedrock";
const HUMAN_PROMPT: &str = "\n\nHuman:";
const ASSISTANT_PROMPT: &str = "\n\nAssistant:";
const ALTERNATION_ERROR: &str =
    "Error: Prompt must alternate between '\n\nHuman:' and '\n\nAssistant:'.";

/// Receives a Bedrock service signal, such as a guardrail intervention:
/// the error Python passes to `run_manager.on_llm_error` and its keyword
/// arguments (`signal`, `reason`, `trace`).
pub type ServicesSignalHandler = Arc<dyn Fn(&Error, &Map<String, Value>) + Send + Sync>;

/// A Bedrock model that continues a prompt, LangChain's `BedrockLLM`.
#[derive(Clone)]
pub struct BedrockLlm {
    http: HttpClient,
    model_id: String,
    provider: Option<String>,
    base_model_id: Option<String>,
    max_tokens: Option<u64>,
    temperature: Option<Value>,
    model_kwargs: Map<String, Value>,
    streaming: bool,
    guardrails_trace: bool,
    /// For `GetInferenceProfile` (the control-plane client).
    lookup: Arc<ChatBedrockConverse>,
    /// The base model of an application inference profile, once looked up.
    profile_base: Arc<tokio::sync::OnceCell<Option<String>>>,
    signal_handler: Option<ServicesSignalHandler>,
}

impl std::fmt::Debug for BedrockLlm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BedrockLlm").field("model_id", &self.model_id).finish_non_exhaustive()
    }
}

impl BedrockLlm {
    /// A model in `region` (else the environment's) with credentials from
    /// the environment.
    pub fn new(model_id: impl Into<String>, region: Option<&str>) -> Result<Self> {
        Self::with_auth(model_id, &BedrockAuth::from_env()?, region, None)
    }

    /// A model with these credentials; `config` replaces the endpoint and
    /// limits. Claude 3 models are refused (`validate_environment_llm`).
    pub fn with_auth(
        model_id: impl Into<String>,
        auth: &BedrockAuth,
        region: Option<&str>,
        config: Option<HttpConfig>,
    ) -> Result<Self> {
        let model_id = model_id.into();
        if model_id.trim().is_empty() {
            return Err(Error::Config("model_id must not be empty".into()));
        }
        let lookup = Arc::new(ChatBedrockConverse::with_auth(
            model_id.clone(),
            auth,
            region,
            config.clone(),
        )?);
        let region = resolve_region(region, auth)?;
        let http = client(PROVIDER, auth, &region, config)?;
        let llm = Self {
            http,
            model_id,
            provider: None,
            base_model_id: None,
            max_tokens: None,
            temperature: None,
            model_kwargs: Map::new(),
            streaming: false,
            guardrails_trace: false,
            lookup,
            profile_base: Arc::default(),
            signal_handler: None,
        };
        llm.validate()?;
        Ok(llm)
    }

    /// `validate_environment_llm`.
    fn validate(&self) -> Result<()> {
        self.validate_base(self.base_model_id.as_deref())
    }

    fn validate_base(&self, base: Option<&str>) -> Result<()> {
        let model = base.filter(|b| !b.is_empty()).unwrap_or(&self.model_id);
        if model.starts_with("anthropic.claude-3") {
            return Err(Error::Config(
                "Claude v3 models are not supported by this LLM.Please use `from langchain_aws \
                 import ChatBedrock` instead."
                    .into(),
            ));
        }
        Ok(())
    }

    /// `provider`, required for an ARN model id.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into()).filter(|p| !p.is_empty());
        self
    }

    /// `base_model_id`: the model an inference profile stands for.
    pub fn with_base_model(mut self, base_model_id: impl Into<String>) -> Result<Self> {
        self.base_model_id = Some(base_model_id.into());
        self.validate()?;
        Ok(self)
    }

    /// `max_tokens`.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// `temperature`.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = Some(json!(temperature));
        self
    }

    /// `model_kwargs`: fields of the request body. Their `temperature` and
    /// `max_tokens` become the fields of those names where unset
    /// (`validate_environment`).
    #[must_use]
    pub fn with_model_kwargs(mut self, kwargs: Map<String, Value>) -> Self {
        self.model_kwargs = kwargs;
        self
    }

    /// `streaming`: calls collect a stream.
    #[must_use]
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// `guardrails`: InvokeModel's guardrail identifier and version, sent
    /// when both are set, and `trace`.
    pub fn with_guardrails(mut self, identifier: &str, version: &str, trace: bool) -> Result<Self> {
        if identifier.is_empty() || version.is_empty() {
            return Ok(self);
        }
        self.http = self
            .http
            .with_header("x-amzn-bedrock-guardrailidentifier", identifier)?
            .with_header("x-amzn-bedrock-guardrailversion", version)?;
        if trace {
            self.http = self.http.with_header("x-amzn-bedrock-trace", "ENABLED")?;
        }
        self.guardrails_trace = trace;
        Ok(self)
    }

    /// `service_tier`: `priority`, `default`, `flex` or `reserved`.
    pub fn with_service_tier(mut self, tier: &str) -> Result<Self> {
        if !tier.is_empty() {
            self.http = self.http.with_header("x-amzn-bedrock-service-tier", tier)?;
        }
        Ok(self)
    }

    /// `request_metadata`: key-value pairs to filter invocation logs by,
    /// sent as their JSON.
    pub fn with_request_metadata(mut self, metadata: &Map<String, Value>) -> Result<Self> {
        if !metadata.is_empty() {
            let value = py_dumps(metadata, true)?;
            self.http = self.http.with_header("x-amzn-bedrock-request-metadata", &value)?;
        }
        Ok(self)
    }

    /// Called when a reply signals that a Bedrock service intervened, as
    /// Python's `run_manager.on_llm_error(..., signal=True, reason=...)`:
    /// a guardrail intervention with `trace` on.
    #[must_use]
    pub fn with_services_signal_handler(mut self, handler: ServicesSignalHandler) -> Self {
        self.signal_handler = Some(handler);
        self
    }

    /// `base_model_id`, else for an application inference profile the
    /// base model `GetInferenceProfile` names (looked up once), checked by
    /// `validate_environment_llm`.
    async fn base_model(&self) -> Result<Option<String>> {
        if self.base_model_id.is_some() || !self.model_id.contains("application-inference-profile")
        {
            return Ok(self.base_model_id.clone());
        }
        let base = self
            .profile_base
            .get_or_try_init(|| self.lookup.inference_profile_base_model())
            .await?
            .clone();
        self.validate_base(base.as_deref())?;
        Ok(base)
    }

    /// `_get_provider`.
    fn provider(&self) -> Result<String> {
        if let Some(provider) = &self.provider {
            return Ok(provider.clone());
        }
        if self.model_id.starts_with("arn") {
            return Err(Error::Config(
                "Model provider should be supplied when passing a model ARN as model_id".into(),
            ));
        }
        Ok(parse_model_provider(&self.model_id))
    }

    /// `_get_format_provider`: Amazon `ergo` models take OpenAI's format,
    /// Nova models `messages-v1`.
    async fn format_provider(&self) -> Result<String> {
        let provider = self.provider()?;
        let base = self.base_model().await?;
        if provider == "amazon" {
            let model = base.as_deref().filter(|b| !b.is_empty()).unwrap_or(&self.model_id);
            if model.contains("ergo") {
                return Ok("openai".into());
            }
            if model.contains("nova") {
                return Ok("nova".into());
            }
        }
        Ok(provider)
    }

    /// `model_kwargs` without `temperature` and `max_tokens`, and the
    /// fields those fill (`validate_environment`).
    fn settings(&self) -> (Map<String, Value>, Option<u64>, Option<Value>) {
        let mut kwargs = self.model_kwargs.clone();
        let temperature = kwargs.shift_remove("temperature");
        let max_tokens = kwargs.shift_remove("max_tokens");
        let temperature = self.temperature.clone().or(temperature);
        let max_tokens = self
            .max_tokens
            .filter(|m| *m > 0)
            .or_else(|| max_tokens.as_ref().and_then(Value::as_u64));
        (kwargs, max_tokens, temperature)
    }

    /// `LLMInputOutputAdapter.prepare_input` for a prompt.
    fn body(&self, provider: &str, kwargs: Map<String, Value>, prompt: &str) -> Value {
        let (_, max_tokens, temperature) = self.settings();
        prepare_input(provider, kwargs, prompt, max_tokens.filter(|m| *m > 0), temperature)
    }

    fn path(&self, stream: bool) -> String {
        let action = if stream { "invoke-with-response-stream" } else { "invoke" };
        format!("/model/{}/{action}", encode_label(&self.model_id))
    }

    /// `_prepare_input_and_invoke`: the text of the reply. The stop
    /// sequences are not sent; the text is cut at the first of them.
    async fn invoke(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        let provider = self.format_provider().await?;
        let (kwargs, _, _) = self.settings();
        let body = self.body(&provider, kwargs, prompt);
        let bytes = serde_json::to_vec(&body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let raw = self
            .http
            .clone()
            .with_header("accept", "application/json")?
            .send_raw("POST", &self.path(false), Some(("application/json", bytes.into())))
            .await
            .map_err(crate::converse::invoke_error(
                "InvokeModel",
                &self.model_id,
                self.http.retry_policy(),
            ))?;
        let reply: Value = serde_json::from_slice(&raw.body)
            .map_err(|e| Error::Parse(format!("unexpected Bedrock response: {e}")))?;
        let text = output_text(&provider, &reply)?;
        // `_get_bedrock_services_signal`.
        if self.guardrails_trace
            && reply.get("amazon-bedrock-guardrailAction").and_then(Value::as_str)
                == Some("INTERVENED")
            && let Some(handler) = &self.signal_handler
        {
            let error =
                Error::Value("Error raised by bedrock service: GUARDRAIL_INTERVENED".into());
            let mut signal = Map::new();
            signal.insert("signal".into(), true.into());
            signal.insert("reason".into(), "GUARDRAIL_INTERVENED".into());
            signal.insert(
                "trace".into(),
                reply.get("amazon-bedrock-trace").cloned().unwrap_or(Value::Null),
            );
            handler(&error, &signal);
        }
        Ok(match stop {
            Some(stop) => enforce_stop_tokens(&text, stop),
            None => text,
        })
    }

    /// `_prepare_input_and_invoke_stream`.
    async fn invoke_stream(
        &self,
        prompt: &str,
        stop: Option<&[String]>,
    ) -> Result<GenerationStream> {
        let provider = self.format_provider().await?;
        let (mut kwargs, _, _) = self.settings();
        if let Some(stop) = stop.filter(|s| !s.is_empty()) {
            let Some(key) = stop_key(&provider) else {
                return Err(Error::InvalidInput(format!(
                    "Stop sequence key name for {provider} is not supported."
                )));
            };
            kwargs.insert(key.into(), json!(stop));
        }
        if provider == "cohere" {
            kwargs.insert("stream".into(), true.into());
        }
        let body = self.body(&provider, kwargs, prompt);
        let (_, bytes) = crate::bedrock::stream_client(&self.http)?
            .post_stream_with_headers(&self.path(true), &body)
            .await
            .map_err(crate::converse::invoke_error(
                "InvokeModelWithResponseStream",
                &self.model_id,
                self.http.retry_policy(),
            ))?;
        let Some(output_key) = output_key(&provider) else {
            return Err(Error::InvalidInput(format!(
                "Unknown streaming response output key for provider: {provider}"
            )));
        };
        let events = eventstream::decode(bytes);
        let state = Some((events, std::collections::VecDeque::<Generation>::new(), false));
        Ok(stream::unfold(state, move |state| {
            let provider = provider.clone();
            async move {
                let (mut events, mut pending, mut finished) = state?;
                loop {
                    if let Some(next) = pending.pop_front() {
                        return Some((Ok(next), Some((events, pending, finished))));
                    }
                    if finished {
                        return None;
                    }
                    let event = match events.next().await? {
                        Ok(event) => event,
                        Err(e) => return Some((Err(e), None)),
                    };
                    match stream_event(&provider, output_key, &event) {
                        Ok((chunks, end)) => {
                            pending.extend(chunks);
                            finished = end;
                        }
                        Err(e) => return Some((Err(e), None)),
                    }
                }
            }
        })
        .boxed())
    }
}

#[async_trait]
impl Llm for BedrockLlm {
    fn llm_type(&self) -> &str {
        "amazon_bedrock"
    }

    /// `_call`: with `streaming`, the streamed text, else the reply's text
    /// cut at the first stop sequence.
    async fn call(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        if self.streaming {
            let mut chunks = self.invoke_stream(prompt, stop).await?;
            let mut completion = String::new();
            while let Some(chunk) = chunks.next().await {
                completion.push_str(&chunk?.text);
            }
            return Ok(completion);
        }
        self.invoke(prompt, stop).await
    }

    /// `_stream`.
    async fn stream_call(
        &self,
        prompt: &str,
        stop: Option<&[String]>,
    ) -> Result<Option<GenerationStream>> {
        Ok(Some(self.invoke_stream(prompt, stop).await?))
    }
}

/// `provider_stop_sequence_key_name_map`.
fn stop_key(provider: &str) -> Option<&'static str> {
    match provider {
        "anthropic" | "ai21" | "cohere" | "mistral" => Some("stop_sequences"),
        "amazon" | "nova" => Some("stopSequences"),
        _ => None,
    }
}

/// `provider_to_output_key_map`.
fn output_key(provider: &str) -> Option<&'static str> {
    Some(match provider {
        "anthropic" => "completion",
        "amazon" => "outputText",
        "cohere" => "text",
        "deepseek" | "openai" | "qwen" | "writer" => "choices",
        "meta" => "generation",
        "mistral" => "outputs",
        "nova" => "contentBlockDelta",
        _ => return None,
    })
}

/// `_add_newlines_before_ha`.
fn add_newlines_before_ha(text: &str) -> String {
    let mut text = text.to_owned();
    for word in ["Human:", "Assistant:"] {
        text = text.replace(word, &format!("\n\n{word}"));
        for _ in 0..2 {
            text = text.replace(&format!("\n\n\n{word}"), &format!("\n\n{word}"));
        }
    }
    text
}

/// `_human_assistant_format`: the prompt of legacy Anthropic models.
pub fn human_assistant_format(input: &str) -> String {
    let mut text = input.to_owned();
    let human = text.find("Human:");
    let assistant = text.find("Assistant:");
    // `str.find` is -1 when absent.
    if human.is_none() || (assistant.is_some() && human > assistant) {
        text = format!("{HUMAN_PROMPT} {text}");
    }
    if !text.contains("Assistant:") {
        text.push_str(ASSISTANT_PROMPT);
    }
    if text.starts_with("Human:") {
        text = format!("\n\n{text}");
    }
    text = add_newlines_before_ha(&text);
    let mut count = 0;
    for (i, _) in text.char_indices() {
        let rest = &text[i..];
        if rest.starts_with(HUMAN_PROMPT) {
            if count % 2 == 0 {
                count += 1;
            } else {
                tracing::warn!("{ALTERNATION_ERROR} Received {text}");
            }
        }
        if rest.starts_with(ASSISTANT_PROMPT) {
            if count % 2 == 1 {
                count += 1;
            } else {
                tracing::warn!("{ALTERNATION_ERROR} Received {text}");
            }
        }
    }
    if count % 2 == 1 {
        text.push_str(ASSISTANT_PROMPT);
    }
    text
}

/// `LLMInputOutputAdapter.prepare_input` without messages.
fn prepare_input(
    provider: &str,
    model_kwargs: Map<String, Value>,
    prompt: &str,
    max_tokens: Option<u64>,
    temperature: Option<Value>,
) -> Value {
    let mut body = model_kwargs.clone();
    match provider {
        "anthropic" => {
            if !prompt.is_empty() {
                body.insert("prompt".into(), human_assistant_format(prompt).into());
                match max_tokens {
                    Some(max) => {
                        body.insert("max_tokens_to_sample".into(), max.into());
                    }
                    None => {
                        body.entry("max_tokens_to_sample").or_insert_with(|| 1024.into());
                    }
                }
            }
            if let Some(t) = temperature {
                body.insert("temperature".into(), t);
            }
        }
        "ai21" | "cohere" | "meta" | "mistral" | "deepseek" | "writer" => {
            body.insert("prompt".into(), prompt.into());
            if let Some(max) = max_tokens {
                let key = match provider {
                    "meta" => Some("max_gen_len"),
                    "ai21" => None,
                    _ => Some("max_tokens"),
                };
                if let Some(key) = key {
                    body.insert(key.into(), max.into());
                }
            }
            if let Some(t) = temperature {
                body.insert("temperature".into(), t);
            }
        }
        "openai" | "qwen" => {
            body.insert("messages".into(), json!([{"role": "user", "content": prompt}]));
            if let Some(max) = max_tokens {
                let key = if provider == "openai" { "max_completion_tokens" } else { "max_tokens" };
                body.insert(key.into(), max.into());
            }
            if let Some(t) = temperature {
                body.insert("temperature".into(), t);
            }
        }
        "nova" => {
            let mut config = match body.shift_remove("inferenceConfig") {
                Some(Value::Object(config)) => config,
                _ => Map::new(),
            };
            if let Some(stop) = body.shift_remove("stopSequences") {
                config.insert("stopSequences".into(), stop);
            }
            if let Some(max) = max_tokens {
                config.insert("maxTokens".into(), max.into());
            }
            if let Some(t) = temperature {
                config.insert("temperature".into(), t);
            }
            body.insert("schemaVersion".into(), "messages-v1".into());
            body.insert(
                "messages".into(),
                json!([{"role": "user", "content": [{"text": prompt}]}]),
            );
            if !config.is_empty() {
                body.insert("inferenceConfig".into(), Value::Object(config));
            }
        }
        "amazon" => {
            let mut config = model_kwargs;
            if let Some(max) = max_tokens {
                config.insert("maxTokenCount".into(), max.into());
            }
            if let Some(t) = temperature {
                config.insert("temperature".into(), t);
            }
            return json!({"inputText": prompt, "textGenerationConfig": config});
        }
        _ => {
            body.insert("inputText".into(), prompt.into());
        }
    }
    Value::Object(body)
}

/// `response[key]` of Python: a missing key is an error.
fn at<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value.get(key).ok_or_else(|| Error::Parse(format!("KeyError: '{key}'")))
}

fn first<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    at(value, key)?.get(0).ok_or_else(|| Error::Parse("IndexError: list index out of range".into()))
}

fn text_of(value: &Value) -> String {
    value.as_str().map_or_else(
        || if value.is_null() { String::new() } else { value.to_string() },
        str::to_owned,
    )
}

/// `LLMInputOutputAdapter.prepare_output`'s text.
fn output_text(provider: &str, body: &Value) -> Result<String> {
    Ok(match provider {
        "anthropic" => {
            if let Some(completion) = body.get("completion") {
                text_of(completion)
            } else if let Some(Value::Array(content)) = body.get("content") {
                content
                    .iter()
                    .filter(|b| str_of(b.get("type")) == "text")
                    .map(|b| text_of(b.get("text").unwrap_or(&Value::Null)))
                    .collect()
            } else {
                String::new()
            }
        }
        "deepseek" | "writer" => text_of(at(first(body, "choices")?, "text")?),
        "ai21" => text_of(at(at(first(body, "completions")?, "data")?, "text")?),
        "cohere" => text_of(at(first(body, "generations")?, "text")?),
        "meta" => text_of(body.get("generation").unwrap_or(&Value::Null)),
        "mistral" => text_of(at(first(body, "outputs")?, "text")?),
        "openai" | "qwen" => text_of(at(at(first(body, "choices")?, "message")?, "content")?),
        "nova" => at(at(at(body, "output")?, "message")?, "content")?
            .as_array()
            .into_iter()
            .flatten()
            .map(|b| text_of(b.get("text").unwrap_or(&Value::Null)))
            .collect(),
        _ => text_of(at(first(body, "results")?, "outputText")?),
    })
}

/// `enforce_stop_tokens` of `langchain_aws.utils`: `re.split` on the
/// `re.escape`d stop sequences joined by `|`, so the text before the
/// leftmost literal occurrence of any of them (an empty one matches at the
/// start). An empty list keeps the text.
fn enforce_stop_tokens(text: &str, stop: &[String]) -> String {
    match stop.iter().filter_map(|s| text.find(s.as_str())).min() {
        Some(end) => text[..end].to_owned(),
        None => text.to_owned(),
    }
}

/// `_get_invocation_metrics_chunk`.
fn metrics_chunk(object: &Value) -> Generation {
    let mut info = Map::new();
    if let Some(metrics) =
        object.get("amazon-bedrock-invocationMetrics").filter(|m| truthy(Some(m)))
    {
        let n = |k: &str| metrics.get(k).and_then(Value::as_u64).unwrap_or(0);
        let read = n("cacheReadInputTokenCount");
        let write = n("cacheWriteInputTokenCount");
        let input = n("inputTokenCount") + read + write;
        let output = n("outputTokenCount");
        info.insert(
            "usage_metadata".into(),
            json!({"input_tokens": input, "output_tokens": output,
                   "total_tokens": input + output,
                   "input_token_details": {"cache_creation": write, "cache_read": read}}),
        );
    }
    Generation { text: String::new(), generation_info: Some(info) }
}

/// `_stream_response_to_generation_chunk` (without the Messages API).
fn generation_chunk(provider: &str, output_key: &str, object: &Value) -> Result<Generation> {
    if provider == "nova" {
        let text = object
            .get("contentBlockDelta")
            .and_then(|d| d.get("delta"))
            .and_then(|d| d.get("text"))
            .map(text_of)
            .unwrap_or_default();
        let mut info = Map::new();
        if let Some(stop) = object.get("messageStop").filter(|s| truthy(Some(s))) {
            info.insert(
                "stop_reason".into(),
                stop.get("stopReason").cloned().unwrap_or(Value::Null),
            );
        }
        if let Some(usage) =
            object.get("metadata").and_then(|m| m.get("usage")).filter(|u| truthy(Some(u)))
        {
            let mut metrics = match object.get("amazon-bedrock-invocationMetrics") {
                Some(Value::Object(m)) => m.clone(),
                _ => Map::new(),
            };
            for (to, from) in [
                ("inputTokenCount", "inputTokens"),
                ("outputTokenCount", "outputTokens"),
                ("cacheReadInputTokenCount", "cacheReadInputTokenCount"),
                ("cacheWriteInputTokenCount", "cacheWriteInputTokenCount"),
            ] {
                metrics.insert(to.into(), usage.get(from).cloned().unwrap_or_else(|| 0.into()));
            }
            info.insert("amazon-bedrock-invocationMetrics".into(), Value::Object(metrics));
        }
        return Ok(Generation { text, generation_info: Some(info) });
    }
    let mut info = Map::new();
    if let Some(fields) = object.as_object() {
        for (key, value) in fields {
            if ![output_key, "prompt_token_count", "generation_token_count", "created"]
                .contains(&key.as_str())
            {
                info.insert(key.clone(), value.clone());
            }
        }
    }
    let text = match provider {
        "mistral" | "deepseek" | "writer" => text_of(at(first(object, output_key)?, "text")?),
        "openai" | "qwen" => first(object, output_key)?
            .get("delta")
            .ok_or_else(|| Error::Parse("KeyError: 'delta'".into()))?
            .get("content")
            .map(text_of)
            .unwrap_or_default(),
        _ => text_of(at(object, output_key)?),
    };
    Ok(Generation { text, generation_info: Some(info) })
}

/// One event of `prepare_output_stream`: the chunks it yields and whether
/// the stream ends.
fn stream_event(
    provider: &str,
    output_key: &str,
    event: &eventstream::Message,
) -> Result<(Vec<Generation>, bool)> {
    let header = |name: &str| event.headers.get(name).map(String::as_str).unwrap_or_default();
    let payload: Value = if event.payload.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&event.payload)
            .map_err(|e| Error::Parse(format!("invalid InvokeModel stream event: {e}")))?
    };
    match header(":message-type") {
        "event" if header(":event-type") == "chunk" => {}
        "event" => return Ok((Vec::new(), false)),
        "exception" => {
            let code = header(":exception-type").to_owned();
            let retryable = matches!(
                code.as_str(),
                "throttlingException"
                    | "serviceUnavailableException"
                    | "internalServerException"
                    | "modelStreamErrorException"
            );
            return Err(langchain_http::stream_error(
                PROVIDER,
                format!(
                    "An error occurred ({code}) when calling the InvokeModelWithResponseStream \
                     operation: {}",
                    str_of(payload.get("message").or_else(|| payload.get("Message")))
                ),
                retryable,
            ));
        }
        other => return Err(Error::Parse(format!("unknown event stream message type {other:?}"))),
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(str_of(payload.get("bytes")))
        .map_err(|e| Error::Parse(format!("invalid chunk bytes: {e}")))?;
    let object: Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Parse(format!("invalid chunk JSON: {e}")))?;
    if provider == "writer" && object == "[DONE]" {
        return Ok((Vec::new(), true));
    }
    if provider == "cohere"
        && (truthy(Some(at(&object, "is_finished")?)) || *at(&object, output_key)? == "<EOS_TOKEN>")
    {
        return Ok((Vec::new(), true));
    }
    let chunk = generation_chunk(provider, output_key, &object)?;
    let first_opt = object.get(output_key).and_then(|o| o.get(0));
    let end = match provider {
        "deepseek" => first_opt.is_some_and(|o| {
            matches!(str_of(o.get("stop_reason")), "stop" | "length")
                || str_of(o.get("finish_reason")) == "eos_token"
        }),
        "mistral" => first_opt.is_some_and(|o| str_of(o.get("stop_reason")) == "stop"),
        "meta" => str_of(object.get("stop_reason")) == "stop",
        "qwen" | "openai" => {
            first_opt.is_some_and(|o| matches!(str_of(o.get("finish_reason")), "stop" | "length"))
        }
        _ => false,
    };
    if end {
        return Ok((vec![chunk, metrics_chunk(&object)], true));
    }
    Ok((vec![chunk], false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_legacy_anthropic_prompts_and_stops() {
        assert_eq!(human_assistant_format("Hi"), "\n\nHuman: Hi\n\nAssistant:");
        assert_eq!(human_assistant_format("Human: Hi Assistant:"), "\n\nHuman: Hi \n\nAssistant:");
        assert_eq!(enforce_stop_tokens("a STOP b END", &["END".into(), "STOP".into()]), "a ");
        assert_eq!(enforce_stop_tokens("abc", &[]), "abc");
        assert_eq!(enforce_stop_tokens("abc", &[String::new()]), "");
        // Stop sequences are escaped: `.` is a dot.
        assert_eq!(enforce_stop_tokens("ab.c", &[".".into()]), "ab");
        assert_eq!(
            prepare_input("amazon", Map::new(), "p", Some(5), None),
            json!({"inputText": "p", "textGenerationConfig": {"maxTokenCount": 5}})
        );
        assert_eq!(
            prepare_input("nova", Map::new(), "p", Some(5), None),
            json!({"schemaVersion": "messages-v1",
                   "messages": [{"role": "user", "content": [{"text": "p"}]}],
                   "inferenceConfig": {"maxTokens": 5}})
        );
    }
}
