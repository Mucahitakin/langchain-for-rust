//! `ChatBedrock`: Bedrock models called through InvokeModel and
//! InvokeModelWithResponseStream, with the request and reply shapes of
//! `langchain_aws.llms.bedrock.LLMInputOutputAdapter` and the prompts of
//! `langchain_aws.chat_models.bedrock.ChatPromptAdapter`.
//!
//! Anthropic models use the Messages API (`anthropic_version`
//! `bedrock-2023-05-31`), OpenAI and Qwen models chat messages, and the
//! other providers (Meta, Mistral, DeepSeek, Writer, Amazon Titan) a
//! prompt in the model's chat template. Amazon Nova models go through the
//! Converse API, as `beta_use_converse_api` makes them.

mod llm_string;

use std::sync::Arc;

use async_trait::async_trait;
use base64::Engine;
use futures::{StreamExt, stream as futures_stream};
use langchain_core::language_models::{ToolChoice, invoke_chat_model};
use langchain_core::messages::{
    AiMessageChunk, ContentDelta, InputTokenDetails, StopReason, ToolCall, Usage,
};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, ContentBlock, Error, Message, Result,
};
use langchain_http::{ChunkDecoder, HttpClient, HttpConfig, chunk_stream};
use serde_json::{Map, Value, json};

use crate::auth::{BedrockAuth, client, resolve_region};
use crate::converse::ChatBedrockConverse;
use crate::eventstream;
use crate::llm_string::ClientFields;
use crate::util::{encode_label, parse_model_provider, str_of};

/// The client of InvokeModelWithResponseStream, whose `accept` botocore
/// sends as `X-Amzn-Bedrock-Accept`.
pub(crate) fn stream_client(http: &HttpClient) -> Result<HttpClient> {
    http.clone().with_header("x-amzn-bedrock-accept", "application/json")
}

/// `Structured output is not supported for model {base}`, kept once per
/// base model so the style can hold it.
fn unsupported_structured_output(base: &str) -> &'static str {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static MESSAGES: OnceLock<Mutex<HashMap<String, &'static str>>> = OnceLock::new();
    let mut messages =
        MESSAGES.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner());
    messages.entry(base.to_owned()).or_insert_with(|| {
        Box::leak(format!("Structured output is not supported for model {base}").into_boxed_str())
    })
}

/// The provider name of [`ChatBedrock`].
const PROVIDER: &str = "bedrock";
/// `anthropic_version` of Messages API requests.
pub const ANTHROPIC_VERSION: &str = "bedrock-2023-05-31";

/// A Bedrock model called through InvokeModel, LangChain's `ChatBedrock`.
#[derive(Clone)]
pub struct ChatBedrock {
    http: HttpClient,
    model_id: String,
    provider: String,
    max_tokens: Option<u32>,
    temperature: Option<f32>,
    stop_sequences: Option<Vec<String>>,
    model_kwargs: Map<String, Value>,
    streaming: bool,
    base_model_id: Option<String>,
    /// `guardrails`: identifier, version and trace.
    guardrails: Option<(String, String, bool)>,
    /// `system_prompt_with_tools`.
    system_prompt_with_tools: String,
    /// The Converse model `_as_converse` configures, for Nova models and
    /// application inference profiles.
    converse: Option<Arc<ChatBedrockConverse>>,
    /// `beta_use_converse_api`, when known without a lookup.
    use_converse: Option<bool>,
    /// `beta_use_converse_api` of an application inference profile, from
    /// `GetInferenceProfile` on the first call.
    profile_is_nova: Arc<tokio::sync::OnceCell<bool>>,
    /// `service_tier`.
    service_tier: Option<crate::converse::ServiceTier>,
    /// `request_metadata`.
    request_metadata: Option<Map<String, Value>>,
    /// Receives guardrail interventions (`run_manager.on_llm_error`).
    signal_handler: Option<crate::llm::ServicesSignalHandler>,
    /// `provider_stop_sequence_key_name_map`, when replaced.
    stop_sequence_keys: Option<Map<String, Value>>,
    /// Whether `provider` was given, not taken from the model id.
    given_provider: bool,
    /// Constructor arguments the HTTP client holds.
    client: ClientFields,
}

impl std::fmt::Debug for ChatBedrock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatBedrock")
            .field("model_id", &self.model_id)
            .field("provider", &self.provider)
            .finish_non_exhaustive()
    }
}

impl ChatBedrock {
    /// A model in `region` (else the environment's) with credentials from
    /// the environment ([`BedrockAuth::from_env`]).
    pub fn new(model_id: impl Into<String>, region: Option<&str>) -> Result<Self> {
        Self::with_auth(model_id, &BedrockAuth::from_env()?, region, None)
    }

    /// A model with these credentials; `config` replaces the endpoint and
    /// limits (`endpoint_url`, `timeout`, `max_retries`). Amazon Nova
    /// models use the Converse API (`beta_use_converse_api`).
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
        let given_region = region;
        let region = resolve_region(region, auth)?;
        let fields = ClientFields::new(
            auth,
            given_region,
            config.as_ref(),
            &crate::runtime_endpoint(&region),
        );
        // botocore sends `accept` as `Accept` on InvokeModel and as
        // `X-Amzn-Bedrock-Accept` on InvokeModelWithResponseStream.
        let http = client(PROVIDER, auth, &region, config.clone())?;
        // `set_beta_use_converse_api`: Nova models use Converse; an
        // application inference profile does when its base model is Nova.
        let use_converse = if model_id.contains("amazon.nova") {
            Some(true)
        } else if model_id.contains("application-inference-profile") {
            None
        } else {
            Some(false)
        };
        // `_as_converse` is available to every model, as a base model given
        // later (`with_base_model`) can still make it a Converse one.
        let converse = Some(Arc::new(ChatBedrockConverse::with_auth(
            model_id.clone(),
            auth,
            Some(&region),
            config,
        )?));
        let provider = if model_id.starts_with("arn") {
            String::new()
        } else {
            parse_model_provider(&model_id)
        };
        Ok(Self {
            http,
            model_id,
            provider,
            max_tokens: None,
            temperature: None,
            stop_sequences: None,
            model_kwargs: Map::new(),
            streaming: false,
            base_model_id: None,
            guardrails: None,
            system_prompt_with_tools: String::new(),
            converse,
            use_converse,
            profile_is_nova: Arc::default(),
            service_tier: None,
            request_metadata: None,
            signal_handler: None,
            stop_sequence_keys: None,
            given_provider: false,
            client: fields,
        })
    }

    /// The model provider (`provider`), required for ARNs.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = provider.into();
        self.given_provider = true;
        self
    }

    /// `base_model_id`: the model an inference profile stands for. A Nova
    /// base model makes the model use the Converse API
    /// (`beta_use_converse_api`).
    #[must_use]
    pub fn with_base_model(mut self, base_model_id: impl Into<String>) -> Self {
        let base = base_model_id.into();
        if base.contains("amazon.nova") {
            self.use_converse = Some(true);
        } else if self.use_converse.is_none() {
            // A base model is given: no `GetInferenceProfile` lookup.
            self.use_converse = Some(false);
        }
        self.base_model_id = Some(base);
        self
    }

    /// `set_system_prompt_with_tools`: the tools prompt put before the
    /// system prompt of Anthropic requests.
    #[must_use]
    pub fn with_system_prompt_with_tools(mut self, prompt: impl Into<String>) -> Self {
        self.system_prompt_with_tools = prompt.into();
        self
    }

    /// Replaces `provider_stop_sequence_key_name_map`: the body key under
    /// which streamed requests send stop sequences, by provider. A provider
    /// missing from it cannot stream with stop sequences.
    #[must_use]
    pub fn with_stop_sequence_keys(mut self, keys: Map<String, Value>) -> Self {
        self.stop_sequence_keys = Some(keys);
        self
    }

    /// `beta_use_converse_api`: whether calls go through the Converse API
    /// (`_as_converse`), instead of the choice made from the model id.
    #[must_use]
    pub fn with_converse_api(mut self, use_converse: bool) -> Self {
        self.use_converse = Some(use_converse);
        self
    }

    /// `_get_base_model`: `base_model_id`, else the model id after its
    /// first `.`.
    fn base_model(&self) -> String {
        match &self.base_model_id {
            Some(base) if !base.is_empty() => base.clone(),
            _ => self.model_id.split_once('.').map_or(&*self.model_id, |(_, r)| r).to_owned(),
        }
    }

    /// `beta_use_converse_api`, looking up an application inference
    /// profile's base model once.
    async fn uses_converse(&self) -> Result<bool> {
        if let Some(known) = self.use_converse {
            return Ok(known);
        }
        let Some(converse) = &self.converse else { return Ok(false) };
        self.profile_is_nova
            .get_or_try_init(|| async {
                Ok(converse
                    .inference_profile_base_model()
                    .await?
                    .is_some_and(|base| base.contains("nova")))
            })
            .await
            .copied()
    }

    /// `_as_converse`: the Converse model with this model's settings.
    fn as_converse(&self) -> Result<Option<ChatBedrockConverse>> {
        let Some(base) = &self.converse else { return Ok(None) };
        let mut converse = (**base).clone();
        if !self.provider.is_empty() {
            converse = converse.with_provider(self.provider.clone());
        }
        let bad = |key: &str| Error::Config(format!("model_kwargs[{key:?}] has the wrong type"));
        for (key, value) in &self.model_kwargs {
            converse = match key.as_str() {
                "stop" | "stop_sequences" => converse.with_stop_sequences(
                    serde_json::from_value(value.clone()).map_err(|_| bad(key))?,
                ),
                "max_tokens" => converse.with_max_tokens(
                    value.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| bad(key))?,
                ),
                "temperature" => {
                    #[allow(clippy::cast_possible_truncation)]
                    let t = value.as_f64().ok_or_else(|| bad(key))? as f32;
                    converse.with_temperature(t)
                }
                "top_p" => {
                    #[allow(clippy::cast_possible_truncation)]
                    let t = value.as_f64().ok_or_else(|| bad(key))? as f32;
                    converse.with_top_p(t)
                }
                "additional_model_request_fields" => converse
                    .with_additional_model_request_fields(
                        value.as_object().cloned().ok_or_else(|| bad(key))?,
                    )?,
                "additional_model_response_field_paths" => converse
                    .with_additional_model_response_field_paths(
                        serde_json::from_value(value.clone()).map_err(|_| bad(key))?,
                    ),
                "performance_config" => converse.with_performance_config(value.clone()),
                "request_metadata" => converse
                    .with_request_metadata(value.as_object().cloned().ok_or_else(|| bad(key))?),
                "service_tier" => {
                    use crate::converse::ServiceTier;
                    let tier = match value.as_str() {
                        Some("priority") => ServiceTier::Priority,
                        Some("default") => ServiceTier::Default,
                        Some("flex") => ServiceTier::Flex,
                        Some("reserved") => ServiceTier::Reserved,
                        Some("ultrafast") => ServiceTier::Ultrafast,
                        _ => return Err(bad(key)),
                    };
                    converse.with_service_tier(tier)
                }
                _ => converse,
            };
        }
        if let Some(max) = self.max_tokens.filter(|m| *m > 0) {
            converse = converse.with_max_tokens(max);
        }
        if let Some(t) = self.temperature {
            converse = converse.with_temperature(t);
        }
        if let Some(stop) = self.stop_sequences.clone().filter(|s| !s.is_empty()) {
            converse = converse.with_stop_sequences(stop);
        }
        if let Some(tier) = self.service_tier {
            converse = converse.with_service_tier(tier);
        }
        if let Some(metadata) = &self.request_metadata {
            converse = converse.with_request_metadata(metadata.clone());
        }
        if let Some((identifier, version, trace)) = &self.guardrails {
            let mut config =
                json!({"guardrailIdentifier": identifier, "guardrailVersion": version});
            // Python hands its `guardrails` dict over unchanged
            // (`{"trace": True}` stays a boolean); an unset trace is `None`,
            // which `_drop_none` leaves out.
            if *trace {
                config["trace"] = true.into();
            }
            converse = converse.with_guardrails(config);
        }
        Ok(Some(converse))
    }

    /// `max_tokens`.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// `temperature`.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// `stop_sequences`.
    #[must_use]
    pub fn with_stop_sequences(mut self, stop: Vec<String>) -> Self {
        self.stop_sequences = Some(stop);
        self
    }

    /// `model_kwargs`: fields of the request body.
    #[must_use]
    pub fn with_model_kwargs(mut self, kwargs: Map<String, Value>) -> Self {
        self.model_kwargs = kwargs;
        self
    }

    /// `streaming`: `generate` collects a stream.
    #[must_use]
    pub fn with_streaming(mut self, streaming: bool) -> Self {
        self.streaming = streaming;
        self
    }

    /// `guardrails`: InvokeModel's `guardrailIdentifier`,
    /// `guardrailVersion` and `trace`, sent when both are set.
    pub fn with_guardrails(mut self, identifier: &str, version: &str, trace: bool) -> Result<Self> {
        if identifier.is_empty() || version.is_empty() {
            return Ok(self);
        }
        self.guardrails = Some((identifier.to_owned(), version.to_owned(), trace));
        self.http = self
            .http
            .with_header("x-amzn-bedrock-guardrailidentifier", identifier)?
            .with_header("x-amzn-bedrock-guardrailversion", version)?;
        if trace {
            self.http = self.http.with_header("x-amzn-bedrock-trace", "ENABLED")?;
        }
        Ok(self)
    }

    /// Called when an InvokeModel reply signals a guardrail intervention
    /// (guardrails with `trace` on), as Python's
    /// `run_manager.on_llm_error(..., signal=True, reason=...)`.
    #[must_use]
    pub fn with_services_signal_handler(
        mut self,
        handler: crate::llm::ServicesSignalHandler,
    ) -> Self {
        self.signal_handler = Some(handler);
        self
    }

    /// `service_tier`: InvokeModel's `serviceTier`, and the Converse
    /// model's.
    pub fn with_service_tier(mut self, tier: crate::converse::ServiceTier) -> Result<Self> {
        self.http = self.http.with_header("x-amzn-bedrock-service-tier", tier.as_str())?;
        self.service_tier = Some(tier);
        Ok(self)
    }

    /// `request_metadata`: InvokeModel's `requestMetadata` (its JSON), and
    /// the Converse model's.
    pub fn with_request_metadata(mut self, metadata: Map<String, Value>) -> Result<Self> {
        if !metadata.is_empty() {
            let value = crate::util::py_dumps(&metadata, true)?;
            self.http = self.http.with_header("x-amzn-bedrock-request-metadata", &value)?;
        }
        self.request_metadata = Some(metadata);
        Ok(self)
    }

    fn path(&self, stream: bool) -> String {
        let action = if stream { "invoke-with-response-stream" } else { "invoke" };
        format!("/model/{}/{action}", encode_label(&self.model_id))
    }

    fn check_provider(&self) -> Result<&str> {
        if self.provider.is_empty() {
            return Err(Error::Config(
                "Model provider should be supplied when passing a model ARN as model_id.".into(),
            ));
        }
        Ok(&self.provider)
    }

    /// The stop key of the provider (`provider_stop_sequence_key_name_map`).
    fn stop_key(&self, provider: &str) -> Option<String> {
        if let Some(keys) = &self.stop_sequence_keys {
            return keys.get(provider).and_then(Value::as_str).map(str::to_owned);
        }
        Self::default_stop_key(provider).map(str::to_owned)
    }

    /// The default `provider_stop_sequence_key_name_map`.
    fn default_stop_key(provider: &str) -> Option<&'static str> {
        match provider {
            "anthropic" | "ai21" | "cohere" | "mistral" => Some("stop_sequences"),
            "amazon" | "nova" => Some("stopSequences"),
            _ => None,
        }
    }

    /// The request body, `prepare_input` of the formatted messages. The
    /// call's keyword arguments are `provider_options["bedrock"]`, over
    /// `model_kwargs`; its `cache_control` goes on the last message block
    /// of Anthropic requests (`_apply_cache_control_to_messages`).
    pub fn body(&self, request: &ChatRequest) -> Result<Value> {
        self.body_for(request, false)
    }

    /// `_get_format_provider`: Amazon `ergo` models take OpenAI's format.
    fn format_provider(&self) -> Result<String> {
        let provider = self.check_provider()?;
        if provider == "amazon" {
            let model = self.base_model_id.as_deref().filter(|b| !b.is_empty());
            if model.unwrap_or(&self.model_id).contains("ergo") {
                return Ok("openai".into());
            }
        }
        Ok(provider.to_owned())
    }

    /// The request body of `_generate` (`stream` false) or `_stream`.
    /// `_generate` sends the call's stop sequences as `stop_sequences`
    /// whatever the provider; `_stream` under the provider's key
    /// (`provider_stop_sequence_key_name_map`), and refuses a provider
    /// without one. Neither reads the `stop_sequences` field, which only
    /// the Converse API uses.
    fn body_for(&self, request: &ChatRequest, stream: bool) -> Result<Value> {
        let provider = self.format_provider()?;
        if request.strict.is_some() && !request.tools.is_empty() {
            // `bind_tools` outside the Converse API.
            tracing::warn!(
                "The 'strict' parameter is only supported when using the Converse API \
                 (beta_use_converse_api=True). It will be ignored."
            );
        }
        let mut kwargs = self.model_kwargs.clone();
        let mut cache_control = None;
        match request.provider_options.get(PROVIDER) {
            Some(Value::Object(options)) => {
                for (key, value) in options {
                    if key == "cache_control" {
                        cache_control = Some(value.clone());
                    } else {
                        kwargs.insert(key.clone(), value.clone());
                    }
                }
            }
            Some(Value::Null) | None => {}
            Some(_) => {
                return Err(Error::InvalidInput(format!(
                    "provider_options[{PROVIDER:?}] must be an object"
                )));
            }
        }
        let stop = &request.stop;
        if !stop.is_empty() {
            let key = if stream {
                let Some(key) = self.stop_key(&provider) else {
                    return Err(Error::InvalidInput(format!(
                        "Stop sequence key name for {provider} is not supported."
                    )));
                };
                key
            } else {
                "stop_sequences".to_owned()
            };
            if stream {
                // `{**model_kwargs, key: stop, **kwargs}`: a keyword
                // argument of the call wins.
                let in_call = matches!(request.provider_options.get(PROVIDER),
                    Some(Value::Object(options)) if options.contains_key(&key));
                if !in_call {
                    kwargs.insert(key, json!(stop));
                }
            } else {
                // `params["stop_sequences"] = stop`, over the keyword
                // arguments.
                kwargs.insert(key, json!(stop));
            }
        }
        // `if max_tokens:`: zero is not sent.
        let max_tokens = request.max_tokens.or(self.max_tokens).filter(|m| *m > 0);
        let temperature = request.temperature.or(self.temperature).map(crate::converse::f32_value);
        let mut body = kwargs;
        match provider.as_str() {
            "anthropic" => {
                let (system, mut messages) = format_anthropic_messages(&request.messages)?;
                // `bind_tools`: Claude models take tools natively; older
                // Anthropic models get them in the system prompt.
                let mut tools_prompt = self.system_prompt_with_tools.clone();
                if !request.tools.is_empty() {
                    self.check_forced_tool_use(request.tool_choice.as_ref())?;
                    if self.base_model().contains("claude-") {
                        body.insert("tools".into(), Value::Array(anthropic_tools(&request.tools)));
                        if let Some(choice) = &request.tool_choice {
                            body.insert("tool_choice".into(), anthropic_tool_choice(choice)?);
                        }
                    } else {
                        tools_prompt = tools_system_prompt(&request.tools)?;
                    }
                }
                let system = match (
                    system.filter(|s| crate::util::truthy(Some(s))),
                    tools_prompt.is_empty(),
                ) {
                    (system, true) => system,
                    (None, false) => Some(Value::String(tools_prompt)),
                    (Some(Value::String(s)), false) => {
                        Some(Value::String(format!("{tools_prompt}\n{s}")))
                    }
                    (Some(Value::Array(blocks)), false) => {
                        let mut list = vec![json!({"type": "text", "text": tools_prompt})];
                        list.extend(blocks);
                        Some(Value::Array(list))
                    }
                    (Some(other), false) => Some(other),
                };
                crate::bedrock_anthropic::apply_cache_control(
                    cache_control.as_ref(),
                    &mut messages,
                );
                body.insert("anthropic_version".into(), ANTHROPIC_VERSION.into());
                body.insert("messages".into(), Value::Array(messages));
                if let Some(system) = system {
                    body.insert("system".into(), system);
                }
                let max = max_tokens
                    .map(Value::from)
                    .or_else(|| body.get("max_tokens").cloned())
                    .unwrap_or_else(|| 1024.into());
                body.insert("max_tokens".into(), max);
                if let Some(t) = temperature {
                    body.insert("temperature".into(), t);
                }
            }
            "openai" | "qwen" => {
                body.insert("messages".into(), Value::Array(openai_messages(&request.messages)?));
                if let Some(max) = max_tokens {
                    let key =
                        if provider == "openai" { "max_completion_tokens" } else { "max_tokens" };
                    body.insert(key.into(), max.into());
                }
                if let Some(t) = temperature {
                    body.insert("temperature".into(), t);
                }
            }
            "meta" | "mistral" | "deepseek" | "writer" | "amazon" => {
                let prompt =
                    convert_messages_to_prompt(&provider, &request.messages, &self.base_model())?;
                if provider == "amazon" {
                    let mut config = body;
                    if let Some(max) = max_tokens {
                        config.insert("maxTokenCount".into(), max.into());
                    }
                    if let Some(t) = temperature {
                        config.insert("temperature".into(), t);
                    }
                    return Ok(json!({"inputText": prompt, "textGenerationConfig": config}));
                }
                body.insert("prompt".into(), prompt.into());
                let key = match provider.as_str() {
                    "meta" => "max_gen_len",
                    _ => "max_tokens",
                };
                if let Some(max) = max_tokens.filter(|m| *m > 0) {
                    body.insert(key.into(), max.into());
                }
                if let Some(t) = temperature {
                    body.insert("temperature".into(), t);
                }
            }
            other => return Err(unsupported_provider(other)),
        }
        Ok(Value::Object(body))
    }

    /// `bind_tools`' check: Claude 3.7/4 with thinking on does not take a
    /// forced tool choice.
    fn check_forced_tool_use(&self, choice: Option<&ToolChoice>) -> Result<()> {
        let base = self.base_model();
        let thinking = matches!(
            self.model_kwargs.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str),
            Some("enabled" | "adaptive")
        );
        if !(crate::converse::thinking_forced_tool_use_unsupported(&base) && thinking) {
            return Ok(());
        }
        let forced = match choice {
            Some(ToolChoice::Any | ToolChoice::Required | ToolChoice::Tool(_)) => true,
            Some(ToolChoice::Auto | ToolChoice::None) | None => false,
            Some(_) => false,
        };
        if forced {
            return Err(Error::InvalidInput(
                "Anthropic Claude (3.7/4/4.1/4.5) with thinking enabled does not support forced \
                 tool use. Remove forced tool_choice (e.g. 'any' or a specific tool), or set \
                 tool_choice='auto', or disable thinking."
                    .into(),
            ));
        }
        Ok(())
    }

    /// `prepare_output` and `_generate`'s message. With thinking, or
    /// with `citations` enabled in the request, the reply's content blocks
    /// are the message content (LangChain's Anthropic translation of
    /// them); otherwise its text and tool calls.
    fn message(
        &self,
        body: &Value,
        headers: &[(String, String)],
        citations: bool,
        stop: &[String],
    ) -> AiMessage {
        let provider = self.format_provider().unwrap_or_default();
        let header = |name: &str| -> u64 {
            headers
                .iter()
                .find(|(n, _)| n.eq_ignore_ascii_case(name))
                .and_then(|(_, v)| v.trim().parse().ok())
                .unwrap_or(0)
        };
        let prompt = header("x-amzn-bedrock-input-token-count");
        let completion = header("x-amzn-bedrock-output-token-count");
        let cache_read = header("x-amzn-bedrock-cache-read-input-token-count");
        let cache_write = header("x-amzn-bedrock-cache-write-input-token-count");
        let at = |v: &Value, path: &[&str]| -> String {
            let mut v = v;
            for key in path {
                v = match key.parse::<usize>() {
                    Ok(i) => &v[i],
                    Err(_) => &v[*key],
                };
            }
            v.as_str().unwrap_or_default().to_owned()
        };
        let mut content = Vec::new();
        let mut raw: Option<Vec<ContentBlock>> = None;
        let text = match provider.as_str() {
            "anthropic" if body.get("completion").is_some() => at(body, &["completion"]),
            "anthropic" => {
                let blocks = body["content"].as_array().cloned().unwrap_or_default();
                let thinking = blocks.iter().any(|b| str_of(b.get("type")) == "thinking");
                if !blocks.is_empty() && (thinking || citations) {
                    raw = Some(
                        blocks.into_iter().map(crate::bedrock_anthropic::block_to_v1).collect(),
                    );
                    String::new()
                } else {
                    let text: String = blocks
                        .iter()
                        .filter(|b| str_of(b.get("type")) == "text")
                        .map(|b| str_of(b.get("text")))
                        .collect();
                    for block in blocks.iter().filter(|b| str_of(b.get("type")) == "tool_use") {
                        content.push(ContentBlock::ToolCall(ToolCall {
                            extras: Default::default(),
                            id: str_of(block.get("id")).to_owned(),
                            name: str_of(block.get("name")).to_owned(),
                            args: block.get("input").cloned().unwrap_or_else(|| json!({})),
                        }));
                    }
                    text
                }
            }
            "deepseek" | "writer" => at(body, &["choices", "0", "text"]),
            "ai21" => at(body, &["completions", "0", "data", "text"]),
            "cohere" => at(body, &["generations", "0", "text"]),
            "meta" => at(body, &["generation"]),
            "mistral" => at(body, &["outputs", "0", "text"]),
            "openai" | "qwen" => at(body, &["choices", "0", "message", "content"]),
            _ => at(body, &["results", "0", "outputText"]),
        };
        // `enforce_stop_tokens`: the text up to the first stop sequence.
        let text = match stop.iter().filter_map(|s| text.find(s.as_str())).min() {
            Some(end) => text[..end].to_owned(),
            None => text,
        };
        let blocks = match raw {
            Some(blocks) => blocks,
            None => {
                let mut blocks = Vec::new();
                if !text.is_empty() {
                    blocks.push(ContentBlock::text(text));
                }
                blocks.extend(content);
                blocks
            }
        };
        let stop = body.get("stop_reason").and_then(Value::as_str).map(stop_reason);
        let input = prompt + cache_read + cache_write;
        let usage = Usage {
            input_tokens: input,
            output_tokens: completion,
            total_tokens: input + completion,
            input_token_details: InputTokenDetails {
                cache_read: Some(cache_read),
                cache_creation: Some(cache_write),
                ..InputTokenDetails::default()
            },
            ..Usage::default()
        };
        let mut kwargs = Map::new();
        kwargs.insert(
            "usage".into(),
            json!({"prompt_tokens": prompt, "completion_tokens": completion,
                   "cache_read_input_tokens": cache_read,
                   "cache_write_input_tokens": cache_write,
                   "total_tokens": input + completion}),
        );
        kwargs
            .insert("stop_reason".into(), body.get("stop_reason").cloned().unwrap_or(Value::Null));
        if !crate::util::truthy(body.get("content")) {
            // `llm_output.pop("thinking")` runs only for a reply with
            // content; otherwise the empty thinking stays.
            kwargs.insert("thinking".into(), json!({}));
        }
        kwargs.insert("model_id".into(), self.model_id.clone().into());
        let mut metadata = Map::new();
        metadata.insert("model_provider".into(), "bedrock".into());
        metadata.insert("model_name".into(), self.model_id.clone().into());
        AiMessage {
            content: blocks,
            model: Some(self.model_id.clone()),
            stop_reason: stop,
            usage: Some(usage),
            additional_kwargs: kwargs,
            response_metadata: metadata,
            ..AiMessage::default()
        }
    }
}

/// `convert_to_anthropic_tool` of each tool; an empty description becomes
/// the name.
fn anthropic_tools(tools: &[langchain_core::tools::ToolDefinition]) -> Vec<Value> {
    tools
        .iter()
        .map(|tool| {
            let description =
                if tool.description.is_empty() { &tool.name } else { &tool.description };
            json!({
                "name": tool.name,
                "description": description,
                "input_schema": tool.parameters,
            })
        })
        .collect()
}

/// The `tool_choice` of `ChatBedrock.bind_tools` for Claude models.
fn anthropic_tool_choice(choice: &ToolChoice) -> Result<Value> {
    Ok(match choice {
        ToolChoice::Auto => json!({"type": "auto"}),
        ToolChoice::Any | ToolChoice::Required => json!({"type": "any"}),
        ToolChoice::Tool(name) => json!({"type": "tool", "name": name}),
        // Python: a tool choice string other than "any" or "auto" names a
        // tool.
        ToolChoice::None => json!({"type": "tool", "name": "none"}),
        other => {
            return Err(Error::InvalidInput(format!(
                "Unrecognized 'tool_choice' type tool_choice={other:?}.Expected dict, str, or None."
            )));
        }
    })
}

fn stop_reason(reason: &str) -> StopReason {
    match reason {
        "end_turn" | "stop" => StopReason::EndTurn,
        "max_tokens" | "length" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        "stop_sequence" => StopReason::StopSequence,
        other => StopReason::Other(other.to_owned()),
    }
}

#[async_trait]
impl ChatModel for ChatBedrock {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    /// `_resolve_model_profile`: the data of the model, without the
    /// `mid_conversation_*` entries.
    fn profile(&self) -> Option<langchain_core::language_models::ModelProfile> {
        let model = self.base_model_id.as_deref().filter(|b| !b.is_empty());
        let mut profile = crate::profiles::default_model_profile(model.unwrap_or(&self.model_id));
        profile.mid_conversation_system_messages = None;
        profile.mid_conversation_tools = None;
        Some(profile)
    }

    /// `ChatBedrock.with_structured_output`: the Converse model's with the
    /// Converse API; otherwise function calling (whatever `method`) on
    /// Claude models only, forcing the schema's tool unless thinking is on,
    /// when a reply without tool calls is an error. `strict` is ignored.
    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        use langchain_core::language_models::{
            StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
        };
        if self.use_converse == Some(true)
            && let Ok(Some(converse)) = self.as_converse()
        {
            return converse.structured_output_style(request);
        }
        let base = self.base_model();
        if !base.contains("claude-") {
            return StructuredOutputStyle {
                unsupported: Some(unsupported_structured_output(&base)),
                ..StructuredOutputStyle::LANGCHAIN_CORE
            };
        }
        let thinking = matches!(
            self.model_kwargs.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str),
            Some("enabled" | "adaptive")
        );
        let has_thinking = crate::converse::forced_tool_choice_unsupported(&base)
            || (crate::converse::thinking_forced_tool_use_unsupported(&base) && thinking);
        StructuredOutputStyle {
            tool_choice: if has_thinking {
                StructuredToolChoice::Unforced
            } else {
                StructuredToolChoice::Named
            },
            json_mode: Some(StructuredOutputMethod::FunctionCalling),
            json_schema: Some(StructuredOutputMethod::FunctionCalling),
            unforced_admonition: Some(
                "Model with thinking enabled was expected to call tools but did not. This can \
                 happen when tool_choice is downgraded from forced to 'auto' due to thinking \
                 mode limitations.",
            ),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        if self.uses_converse().await?
            && let Some(converse) = self.as_converse()?
        {
            if self.streaming {
                return langchain_core::language_models::collect_stream(
                    converse.stream(request).await?,
                )
                .await;
            }
            return converse.generate(request).await;
        }
        if self.streaming {
            let stream = self.stream(request).await?;
            if self.format_provider()? == "anthropic" {
                return langchain_core::language_models::collect_stream(stream).await;
            }
            // Python's `_generate` streams other providers to the end, then
            // reads `body`, which only its non-streaming branch assigns.
            let _ = langchain_core::language_models::collect_stream(stream).await?;
            return Err(Error::Value(
                "UnboundLocalError: cannot access local variable 'body' where it is not \
                 associated with a value"
                    .into(),
            ));
        }
        let body = self.body(request)?;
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
        // `_get_bedrock_services_signal`: `run_manager.on_llm_error`.
        if let (Some((_, _, true)), Some(handler)) = (&self.guardrails, &self.signal_handler)
            && reply.get("amazon-bedrock-guardrailAction").and_then(Value::as_str)
                == Some("INTERVENED")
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
        let citations = body
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| crate::bedrock_anthropic::citations_enabled(m));
        Ok(self.message(&reply, &raw.headers, citations, &request.stop))
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        if self.uses_converse().await?
            && let Some(converse) = self.as_converse()?
        {
            return converse.stream(request).await;
        }
        let body = self.body_for(request, true)?;
        let provider = self.format_provider()?;
        if !matches!(
            provider.as_str(),
            "anthropic"
                | "amazon"
                | "cohere"
                | "deepseek"
                | "meta"
                | "mistral"
                | "openai"
                | "qwen"
                | "writer"
        ) {
            let message = invoke_chat_model(self, request).await?;
            return Ok(futures_stream::iter([Ok(message.into())]).boxed());
        }
        let messages_api = body.get("messages").is_some() && provider == "anthropic";
        let (_, bytes) = stream_client(&self.http)?
            .post_stream_with_headers(&self.path(true), &body)
            .await
            .map_err(crate::converse::invoke_error(
                "InvokeModelWithResponseStream",
                &self.model_id,
                self.http.retry_policy(),
            ))?;
        let events = eventstream::decode(bytes)
            .map(|event| event.map(Some))
            .chain(futures_stream::once(async { Ok(None) }))
            .boxed();
        let decoder = InvokeDecoder {
            provider,
            messages_api,
            model_id: self.model_id.clone(),
            done: false,
            first: true,
        };
        Ok(chunk_stream(events, decoder))
    }
}

/// `prepare_output_stream` of InvokeModelWithResponseStream events.
struct InvokeDecoder {
    provider: String,
    messages_api: bool,
    model_id: String,
    done: bool,
    first: bool,
}

impl InvokeDecoder {
    fn metrics(&mut self, object: &Value) -> AiMessageChunk {
        self.done = true;
        let metrics = &object["amazon-bedrock-invocationMetrics"];
        if !crate::util::truthy(Some(metrics)) {
            // `if metrics := chunk.get(...)`: no usage without them.
            return AiMessageChunk::default();
        }
        let n = |k: &str| metrics.get(k).and_then(Value::as_u64).unwrap_or(0);
        let read = n("cacheReadInputTokenCount");
        let write = n("cacheWriteInputTokenCount");
        let input = n("inputTokenCount") + read + write;
        let output = n("outputTokenCount");
        AiMessageChunk {
            usage: Some(Usage {
                input_tokens: input,
                output_tokens: output,
                total_tokens: input + output,
                input_token_details: InputTokenDetails {
                    cache_read: Some(read),
                    cache_creation: Some(write),
                    ..InputTokenDetails::default()
                },
                ..Usage::default()
            }),
            ..AiMessageChunk::default()
        }
    }

    fn object(&mut self, object: &Value) -> Result<Option<AiMessageChunk>> {
        let provider = self.provider.clone();
        if provider == "writer" && object == "[DONE]" {
            self.done = true;
            return Ok(None);
        }
        if provider == "cohere"
            && (object.get("is_finished").and_then(Value::as_bool) == Some(true)
                || object.get("text").and_then(Value::as_str) == Some("<EOS_TOKEN>"))
        {
            self.done = true;
            return Ok(None);
        }
        let mut chunk = AiMessageChunk::default();
        if self.messages_api {
            let index = object.get("index").and_then(Value::as_u64).unwrap_or(0);
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            match str_of(object.get("type")) {
                "error" => {
                    // `_raise_stream_error`: an `EventStreamError` of the
                    // operation.
                    let error = object.get("error").filter(|e| e.is_object());
                    let code = match error.and_then(|e| e.get("type")).and_then(Value::as_str) {
                        Some("overloaded_error") => "serviceUnavailableException",
                        Some("rate_limit_error") => "throttlingException",
                        Some("api_error") => "internalServerException",
                        _ => "modelStreamErrorException",
                    };
                    let mut message = match error.and_then(|e| e.get("message")) {
                        None => String::new(),
                        Some(Value::String(m)) => m.clone(),
                        Some(other) => other.to_string(),
                    };
                    if let Some(id) =
                        object.get("request_id").filter(|i| crate::util::truthy(Some(i)))
                    {
                        let id = id.as_str().map_or_else(|| id.to_string(), str::to_owned);
                        message = format!("{message} (request_id: {id})");
                    }
                    return Err(langchain_http::stream_error(
                        PROVIDER,
                        format!(
                            "An error occurred ({code}) when calling the \
                             InvokeModelWithResponseStream operation: {message}"
                        ),
                        // Every code here is retryable, as for the same
                        // exceptions of the event stream itself.
                        true,
                    ));
                }
                "content_block_start" => {
                    let block = &object["content_block"];
                    if str_of(block.get("type")) == "tool_use" {
                        chunk.deltas.push(ContentDelta::ToolCall {
                            index,
                            id: Some(str_of(block.get("id")).to_owned()),
                            name: Some(str_of(block.get("name")).to_owned()),
                            args: String::new(),
                        });
                    }
                }
                "content_block_delta" => {
                    let delta = &object["delta"];
                    match str_of(delta.get("type")) {
                        "text_delta" => chunk.deltas.push(ContentDelta::Text {
                            index,
                            text: str_of(delta.get("text")).to_owned(),
                        }),
                        // `{"type": "text", "text": "", "citations": [citation]}`
                        // at the block's index.
                        "citations_delta" => chunk.deltas.push(ContentDelta::TextAnnotation {
                            index,
                            annotation: crate::bedrock_anthropic::citation(
                                delta.get("citation").cloned().unwrap_or(Value::Null),
                            ),
                        }),
                        "input_json_delta" => chunk.deltas.push(ContentDelta::ToolCall {
                            index,
                            id: None,
                            name: None,
                            args: str_of(delta.get("partial_json")).to_owned(),
                        }),
                        "thinking_delta" => chunk.deltas.push(ContentDelta::Reasoning {
                            index,
                            reasoning: str_of(delta.get("thinking")).to_owned(),
                            extras: Map::new(),
                        }),
                        "signature_delta" => {
                            let mut extras = Map::new();
                            extras.insert("signature".into(), delta["signature"].clone());
                            chunk.deltas.push(ContentDelta::Reasoning {
                                index,
                                reasoning: String::new(),
                                extras,
                            });
                        }
                        _ => {}
                    }
                }
                "message_delta" => {
                    let delta = &object["delta"];
                    if let Some(reason) = delta.get("stop_reason").and_then(Value::as_str) {
                        chunk.stop_reason = Some(stop_reason(reason));
                    }
                    chunk.response_metadata.insert(
                        "stop_reason".into(),
                        delta.get("stop_reason").cloned().unwrap_or(Value::Null),
                    );
                    chunk.response_metadata.insert(
                        "stop_sequence".into(),
                        delta.get("stop_sequence").cloned().unwrap_or(Value::Null),
                    );
                }
                "message_stop" => return Ok(Some(self.metrics(object))),
                _ => {}
            }
        } else {
            let first = |key: &str| object.get(key).and_then(|v| v.get(0)).cloned();
            let text = match provider.as_str() {
                "mistral" => first("outputs").map(|o| str_of(o.get("text")).to_owned()),
                "deepseek" | "writer" => first("choices").map(|o| str_of(o.get("text")).to_owned()),
                "openai" | "qwen" => first("choices")
                    .map(|o| str_of(o.get("delta").and_then(|d| d.get("content"))).to_owned()),
                "anthropic" => object.get("completion").and_then(Value::as_str).map(str::to_owned),
                "amazon" => object.get("outputText").and_then(Value::as_str).map(str::to_owned),
                "cohere" => object.get("text").and_then(Value::as_str).map(str::to_owned),
                _ => object.get("generation").and_then(Value::as_str).map(str::to_owned),
            };
            if let Some(text) = text.filter(|t| !t.is_empty()) {
                chunk.deltas.push(ContentDelta::Text { index: 0, text });
            }
            // `generation_info`: the event's other fields, the chunk's
            // response metadata.
            let output_key = match provider.as_str() {
                "anthropic" => "completion",
                "amazon" => "outputText",
                "cohere" => "text",
                "mistral" => "outputs",
                "meta" => "generation",
                _ => "choices",
            };
            if let Some(object) = object.as_object() {
                for (key, value) in object {
                    if ![output_key, "prompt_token_count", "generation_token_count", "created"]
                        .contains(&key.as_str())
                    {
                        chunk.response_metadata.insert(key.clone(), value.clone());
                    }
                }
            }
            let stop = match provider.as_str() {
                "deepseek" => first("choices").is_some_and(|o| {
                    matches!(str_of(o.get("stop_reason")), "stop" | "length")
                        || str_of(o.get("finish_reason")) == "eos_token"
                }),
                "mistral" => {
                    first("outputs").is_some_and(|o| str_of(o.get("stop_reason")) == "stop")
                }
                "meta" => str_of(object.get("stop_reason")) == "stop",
                "openai" | "qwen" => first("choices")
                    .is_some_and(|o| matches!(str_of(o.get("finish_reason")), "stop" | "length")),
                _ => false,
            };
            if stop {
                let mut metrics = self.metrics(object);
                metrics.deltas = chunk.deltas;
                metrics.response_metadata = chunk.response_metadata;
                chunk = metrics;
            }
        }
        if self.first {
            self.first = false;
            chunk.response_metadata.insert("model_name".into(), self.model_id.clone().into());
        }
        chunk.response_metadata.insert("model_provider".into(), "bedrock".into());
        Ok(Some(chunk))
    }
}

impl ChunkDecoder for InvokeDecoder {
    type Event = Option<eventstream::Message>;

    fn decode(&mut self, event: Self::Event) -> Result<Option<AiMessageChunk>> {
        let Some(event) = event else {
            self.done = true;
            return Ok(None);
        };
        if self.done {
            return Ok(None);
        }
        let header = |name: &str| event.headers.get(name).map(String::as_str).unwrap_or_default();
        let payload: Value = if event.payload.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&event.payload)
                .map_err(|e| Error::Parse(format!("invalid InvokeModel stream event: {e}")))?
        };
        match header(":message-type") {
            "event" if header(":event-type") == "chunk" => {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(str_of(payload.get("bytes")))
                    .map_err(|e| Error::Parse(format!("invalid chunk bytes: {e}")))?;
                let object: Value = serde_json::from_slice(&bytes)
                    .map_err(|e| Error::Parse(format!("invalid chunk JSON: {e}")))?;
                self.object(&object)
            }
            "event" => Ok(None),
            "exception" => {
                let code = header(":exception-type").to_owned();
                let retryable = matches!(
                    code.as_str(),
                    "throttlingException"
                        | "serviceUnavailableException"
                        | "internalServerException"
                        | "modelStreamErrorException"
                );
                Err(langchain_http::stream_error(
                    PROVIDER,
                    format!(
                        "An error occurred ({code}) when calling the \
                         InvokeModelWithResponseStream operation: {}",
                        str_of(payload.get("message").or_else(|| payload.get("Message")))
                    ),
                    retryable,
                ))
            }
            other => Err(Error::Parse(format!("unknown event stream message type {other:?}"))),
        }
    }

    fn is_done(&self) -> bool {
        self.done
    }
}

/// The text of a message, Python's `message.content` as a string.
fn content_text(message: &Message) -> String {
    message.text()
}

/// `ChatPromptAdapter.convert_messages_to_prompt`.
pub fn convert_messages_to_prompt(
    provider: &str,
    messages: &[Message],
    model: &str,
) -> Result<String> {
    let unsupported =
        |m: &Message| Error::InvalidInput(format!("Got unknown type {}", m.type_name()));
    let llama2 = |messages: &[Message]| -> Result<String> {
        let parts: Result<Vec<String>> = messages
            .iter()
            .map(|m| match m {
                Message::Human { .. } => Ok(format!("[INST] {} [/INST]", content_text(m))),
                Message::Ai(_) => Ok(content_text(m)),
                Message::System { .. } => Ok(format!("<<SYS>> {} <</SYS>>", content_text(m))),
                other => Err(unsupported(other)),
            })
            .collect();
        Ok(parts?.join("\n"))
    };
    match provider {
        "anthropic" | "amazon" => {
            let (human, ai) = if provider == "anthropic" {
                ("\n\nHuman:", "\n\nAssistant:")
            } else {
                ("\n\nUser:", "\n\nBot:")
            };
            let mut messages = messages.to_vec();
            if !matches!(messages.last(), Some(Message::Ai(_))) {
                messages.push(Message::ai(""));
            }
            let mut out = String::new();
            for m in &messages {
                match m {
                    Message::Human { .. } => out.push_str(&format!("{human} {}", content_text(m))),
                    Message::Ai(_) => out.push_str(&format!("{ai} {}", content_text(m))),
                    Message::System { .. } => out.push_str(&content_text(m)),
                    other => return Err(unsupported(other)),
                }
            }
            Ok(out.trim_end().to_owned())
        }
        "deepseek" => {
            let mut out = String::from("\n<|begin_of_sentence|>");
            for m in messages {
                let tag = match m {
                    Message::Human { .. } => "<|User|>",
                    Message::Ai(_) => "<|Assistant|>",
                    Message::System { .. } => "<|System|>",
                    other => return Err(unsupported(other)),
                };
                out.push_str(tag);
                out.push_str(&content_text(m));
            }
            out.push_str("<|Assistant|>\n\n");
            Ok(out)
        }
        "meta" if model.contains("llama4") => {
            let parts: Result<Vec<String>> = messages
                .iter()
                .map(|m| {
                    let (role, end) = match m {
                        Message::Human { .. } => ("user", "<|eot|>"),
                        Message::Ai(_) => ("assistant", "<|eot|>"),
                        Message::System { .. } => ("system", "<|eot|>"),
                        Message::Tool(_) => ("ipython", "<|eom|>"),
                        other => return Err(unsupported(other)),
                    };
                    Ok(format!("<|header_start|>{role}<|header_end|>{}{end}", content_text(m)))
                })
                .collect();
            // `"\n".join(["<|begin_of_text|>", *messages, assistant])`.
            let mut parts = parts?;
            parts.insert(0, "<|begin_of_text|>".into());
            parts.push("<|header_start|>assistant<|header_end|>".into());
            Ok(parts.join("\n"))
        }
        "meta" if model.contains("llama3") => {
            let parts: Result<Vec<String>> = messages
                .iter()
                .map(|m| {
                    let role = match m {
                        Message::Human { .. } => "user",
                        Message::Ai(_) => "assistant",
                        Message::System { .. } => "system",
                        other => return Err(unsupported(other)),
                    };
                    Ok(format!(
                        "<|start_header_id|>{role}<|end_header_id|>{}<|eot_id|>",
                        content_text(m)
                    ))
                })
                .collect();
            let mut parts = parts?;
            parts.insert(0, "<|begin_of_text|>".into());
            parts.push("<|start_header_id|>assistant<|end_header_id|>\n\n".into());
            Ok(parts.join("\n"))
        }
        "meta" | "mistral" | "writer" => llama2(messages),
        "openai" => {
            // Harmony format.
            let mut out = String::from("\n");
            for m in messages {
                match m {
                    Message::System { .. } => out
                        .push_str(&format!("<|start|>system<|message|>{}<|end|>", content_text(m))),
                    Message::Human { .. } => {
                        out.push_str(&format!("<|start|>user<|message|>{}<|end|>", content_text(m)))
                    }
                    Message::Ai(_) => out.push_str(&format!(
                        "<|start|>assistant<|channel|>final<|message|>{}<|end|>",
                        content_text(m)
                    )),
                    Message::Tool(tool) => {
                        let name = [tool.name.as_str(), tool.tool_call_id.as_str()]
                            .into_iter()
                            .find(|n| !n.is_empty())
                            .unwrap_or("tool");
                        out.push_str(&format!(
                            "<|start|>{name} to=assistant<|channel|>commentary<|message|>{}<|end|>",
                            content_text(m)
                        ));
                    }
                    other => return Err(unsupported(other)),
                }
            }
            out.push_str("<|start|>assistant\n\n");
            Ok(out)
        }
        "qwen" => {
            // ChatML.
            let parts: Result<Vec<String>> = messages
                .iter()
                .map(|m| {
                    let role = match m {
                        Message::System { .. } => "system",
                        Message::Human { .. } => "user",
                        Message::Ai(_) => "assistant",
                        other => return Err(unsupported(other)),
                    };
                    Ok(format!("<|im_start|>{role}\n{}<|im_end|>", content_text(m)))
                })
                .collect();
            let mut parts = parts?;
            parts.push("<|im_start|>assistant\n".into());
            Ok(parts.join("\n"))
        }
        other => Err(unsupported_provider(other)),
    }
}

/// `ChatPromptAdapter.convert_messages_to_prompt`'s `NotImplementedError`.
fn unsupported_provider(provider: &str) -> Error {
    Error::InvalidInput(format!(
        "ChatBedrock doesn't support {provider} models through InvokeModel. Please try using \
         ChatBedrockConverse instead."
    ))
}

pub use crate::bedrock_anthropic::{format_anthropic_messages, tools_system_prompt};

/// `convert_to_openai_messages` of the messages, for OpenAI and Qwen.
fn openai_messages(messages: &[Message]) -> Result<Vec<Value>> {
    langchain_core::messages::convert_to_openai_messages(messages)
}
