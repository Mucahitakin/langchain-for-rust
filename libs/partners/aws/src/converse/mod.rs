//! `ChatBedrockConverse`: Bedrock models through the Converse API.

mod llm_string;
mod messages;
mod params;
mod prefill;
mod response;
mod stream;

use std::sync::Arc;

use async_trait::async_trait;
use futures::{StreamExt, stream as futures_stream};
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
    invoke_chat_model,
};
use langchain_core::utils::RetryPolicy;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result};
use langchain_http::{HttpClient, HttpConfig, chunk_stream};
use serde_json::{Map, Value, json};

use crate::auth::{BedrockAuth, client, resolve_region};
use crate::llm_string::ClientFields;
use crate::util::{encode_label, parse_model_provider};
use crate::{PROVIDER, eventstream};

pub(crate) use messages::rebase64 as b64decode;
pub use messages::{EMPTY_CONTENT, known_model_provider};
pub(crate) use params::{forced_tool_choice_unsupported, thinking_forced_tool_use_unsupported};
pub use prefill::{
    PROMPT_PREFILL_STOP, PROMPT_PREFILL_VALUE, PromptPrefill, append_to_system_message,
    prompt_prefill_instructions,
};

/// Lower-case markers of a context window overflow in a
/// `ValidationException` message.
const CONTEXT_OVERFLOW_MARKERS: &[&str] = &[
    "input is too long",
    "prompt is too long",
    "input tokens exceeded",
    "maximum context length",
    "context_length_exceeded",
    "exceeds the context window",
    "input tokens exceed the configured limit",
    "exceed model maximum",
    "too many input tokens",
    "is longer than the model's context length",
];

/// `service_tier` of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServiceTier {
    /// `priority`.
    Priority,
    /// `default`.
    Default,
    /// `flex`.
    Flex,
    /// `reserved`.
    Reserved,
    /// `ultrafast`, sent as `additionalModelRequestFields.service_tier`.
    Ultrafast,
}

impl ServiceTier {
    /// The wire name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Priority => "priority",
            Self::Default => "default",
            Self::Flex => "flex",
            Self::Reserved => "reserved",
            Self::Ultrafast => "ultrafast",
        }
    }
}

/// Whether a model streams, as `_get_streaming_support` and
/// `_resolve_disable_streaming` decide (`disable_streaming`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Streaming {
    /// Streams, with tool calls (`disable_streaming=False`).
    Enabled,
    /// Streams only without tools (`disable_streaming="tool_calling"`).
    WithoutTools,
    /// Never streams: `stream` makes one call (`disable_streaming=True`).
    Disabled,
}

/// `_get_streaming_support`.
pub fn streaming_support(provider: &str, model_id: &str) -> Streaming {
    let id = model_id.to_lowercase();
    let any = |needles: &[&str]| needles.iter().any(|n| id.contains(n));
    let full = match provider {
        "ai21" => any(&["jamba-1-5"]),
        "amazon" => {
            any(&["nova-lite", "nova-micro", "nova-pro", "nova-premier", "nova-2-lite", "ergo"])
        }
        "anthropic" => any(&[
            "claude-3",
            "claude-sonnet-4",
            "claude-opus-4",
            "claude-haiku-4",
            "claude-fable-5",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-5",
        ]),
        "openai" => any(&["gpt-"]),
        "cohere" => any(&["command-r"]),
        "deepseek" => any(&["v3"]),
        "qwen" => any(&["qwen3"]),
        "moonshot" | "moonshotai" => any(&["kimi"]),
        "xai" => any(&["grok"]),
        "zai" => any(&["glm"]),
        _ => false,
    };
    if full {
        return Streaming::Enabled;
    }
    let text_only = match provider {
        "ai21" => any(&["jamba-instruct"]),
        "amazon" => any(&["titan-text"]),
        "anthropic" => any(&["claude-v2", "claude-instant"]),
        "cohere" => id.contains("command") && !id.contains("command-r"),
        "meta" | "mistral" => true,
        "deepseek" => any(&["r1"]),
        "writer" => any(&["palmyra"]),
        _ => false,
    };
    if text_only { Streaming::WithoutTools } else { Streaming::Disabled }
}

/// A float as JSON, keeping its decimal form (`0.1`, not
/// `0.10000000149011612`).
pub(crate) fn f32_value(value: f32) -> Value {
    value.to_string().parse::<f64>().map_or(Value::Null, Value::from)
}

/// `_raise_if_context_overflow`: a `ValidationException` about the context
/// window becomes a context overflow error caused by `error`.
pub(crate) fn overflow(code: &str, message: &str, error: Error) -> Error {
    let message = message.to_lowercase();
    if code.eq_ignore_ascii_case("validationexception")
        && CONTEXT_OVERFLOW_MARKERS.iter().any(|m| message.contains(m))
    {
        // `BedrockContextOverflowError` keeps the `ClientError`'s text.
        let text = match &error {
            Error::Provider { message, .. } => message.clone(),
            other => other.to_string(),
        };
        return Error::context_overflow_from(text, error);
    }
    error
}

/// `_handle_bedrock_error` of an HTTP error of `operation`, with botocore's
/// `ClientError` text: `An error occurred ({code}) when calling the
/// {operation} operation: {message}`, the code being the HTTP status when
/// the reply names none.
pub(crate) fn handle_error(operation: &'static str, retry: RetryPolicy) -> impl Fn(Error) -> Error {
    move |error| handle_operation_error(operation, error, retry)
}

/// botocore's `ClientError` text of an HTTP error of `operation`, with its
/// code and message. An error the client retried until `retry` ran out
/// gets botocore's ` (reached max retries: N)` after the operation name.
pub(crate) fn client_error(
    operation: &str,
    error: Error,
    retry: RetryPolicy,
) -> (Error, String, String) {
    let retry_info = if retry.max_retries > 0 && retry.retry_on.accepts(&error) {
        format!(" (reached max retries: {})", retry.max_retries)
    } else {
        String::new()
    };
    let Error::Provider { provider, status: Some(status), message, retryable, retry_after } = error
    else {
        return (error, String::new(), String::new());
    };
    let (code, detail) = error_code(&message);
    let code = code.unwrap_or_else(|| status.to_string());
    let message = format!(
        "An error occurred ({code}) when calling the {operation} operation{retry_info}: {detail}"
    );
    (
        Error::Provider { provider, status: Some(status), message, retryable, retry_after },
        code,
        detail,
    )
}

/// `_REQUEST_FORMAT_ERRORS`.
const REQUEST_FORMAT_ERRORS: &[&str] = &[
    "Malformed input request",
    "Failed to deserialize the JSON body",
    "The provided request is not valid",
];

/// An HTTP error of `InvokeModel` (or its stream) as `BedrockLLM` and
/// `ChatBedrock` raise it: botocore's `ClientError`, with
/// `_add_converse_hint`'s note (on a line of its own) when the request
/// format was rejected.
pub(crate) fn invoke_error(
    operation: &'static str,
    model_id: &str,
    retry: RetryPolicy,
) -> impl Fn(Error) -> Error {
    let model_id = model_id.to_owned();
    move |error| {
        let (error, code, detail) = client_error(operation, error, retry);
        if code != "ValidationException"
            || !REQUEST_FORMAT_ERRORS.iter().any(|m| detail.contains(m))
        {
            return error;
        }
        let Error::Provider { provider, status, message, retryable, retry_after } = error else {
            return error;
        };
        let message = format!(
            "{message}\n{model_id} may not support the request format that BedrockLLM and \
             ChatBedrock send to InvokeModel. Use ChatBedrockConverse, which works with all \
             Bedrock text models. If you set model_kwargs, also check that the model accepts \
             them."
        );
        Error::Provider { provider, status, message, retryable, retry_after }
    }
}

fn handle_operation_error(operation: &str, error: Error, retry: RetryPolicy) -> Error {
    let (error, code, detail) = client_error(operation, error, retry);
    if !matches!(error, Error::Provider { status: Some(_), .. }) {
        return error;
    }
    if code == "ValidationException" {
        return overflow("ValidationException", &detail, error);
    }
    let Error::Provider { message, .. } = &error else { return error };
    let message = message.clone();
    if code == "AccessDeniedException" && message.contains("InvokeTool") {
        return Error::InvalidInput(format!(
            "System tools require 'bedrock:InvokeTool' IAM permission. Please add this \
             permission to your IAM role/user policy. Example policy statement:\n{{\n  \
             \"Effect\": \"Allow\",\n  \"Action\": [\"bedrock:InvokeModel\"],\n  \"Resource\": \
             \"arn:aws:bedrock:*::foundation-model/*\"\n}}\nOriginal error: {message}"
        ));
    }
    error
}

/// botocore's error code and message of a failed reply: the code from the
/// `x-amzn-ErrorType` header (put before the message by the client), else
/// from the body's `__type` (or `code`), the part after `#` and before `:`.
pub(crate) fn error_code(message: &str) -> (Option<String>, String) {
    let (header_code, body) = match message.split_once(": ") {
        Some((code, rest))
            if !code.is_empty() && code.bytes().all(|b| b.is_ascii_alphanumeric()) =>
        {
            (Some(code.to_owned()), rest)
        }
        _ => (None, message),
    };
    let parsed = serde_json::from_str::<Value>(body).ok();
    let detail = parsed
        .as_ref()
        .and_then(|v| v.get("message").or_else(|| v.get("Message")).and_then(Value::as_str))
        .map_or_else(|| body.to_owned(), str::to_owned);
    let body_code = parsed.as_ref().and_then(|v| {
        let raw = v.get("__type").or_else(|| v.get("code")).and_then(Value::as_str)?;
        let raw = raw.rsplit('#').next().unwrap_or(raw);
        Some(raw.split(':').next().unwrap_or(raw).to_owned())
    });
    (header_code.or(body_code), detail)
}

/// botocore's `ResponseMetadata` of a reply.
fn response_metadata(headers: &[(String, String)], retry_attempts: u32) -> Value {
    let mut http_headers = Map::new();
    for (name, value) in headers {
        let name = name.to_ascii_lowercase();
        match http_headers.get_mut(&name) {
            Some(Value::String(existing)) => {
                existing.push(',');
                existing.push_str(value);
            }
            _ => {
                http_headers.insert(name, Value::String(value.clone()));
            }
        }
    }
    let request_id = http_headers.get("x-amzn-requestid").cloned().unwrap_or(Value::Null);
    json!({
        "RequestId": request_id,
        "HTTPStatusCode": 200,
        "HTTPHeaders": http_headers,
        "RetryAttempts": retry_attempts,
    })
}

/// A Bedrock model called through the Converse API, LangChain's
/// `ChatBedrockConverse`, such as `anthropic.claude-3-5-sonnet-20240620-v1:0`,
/// an inference profile id (`us.amazon.nova-pro-v1:0`) or an ARN.
///
/// Replies are LangChain's v1 standard blocks of the Converse content (as
/// `content_blocks` gives them): text with citations as annotations,
/// reasoning with its `signature` or `redacted_content` in the extras,
/// tool calls, and other blocks (guard content, documents, images, JSON) as
/// non-standard blocks of the Bedrock form. Earlier replies are sent back
/// as `_convert_from_v1_to_converse` converts them.
#[derive(Clone)]
pub struct ChatBedrockConverse {
    http: HttpClient,
    model_id: String,
    base_model_id: Option<String>,
    provider: String,
    system: Vec<Value>,
    max_tokens: Option<u32>,
    stop_sequences: Option<Vec<String>>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    additional_model_request_fields: Option<Map<String, Value>>,
    reasoning_effort: Option<String>,
    additional_model_response_field_paths: Option<Vec<String>>,
    guardrail_config: Option<Value>,
    performance_config: Option<Value>,
    service_tier: Option<ServiceTier>,
    output_config: Option<Value>,
    request_metadata: Option<Map<String, Value>>,
    guard_last_turn_only: bool,
    supports_tool_choice_values: Option<Vec<String>>,
    disable_streaming: Option<Streaming>,
    raw_blocks: Option<Vec<Value>>,
    /// `streaming=True`: `generate` streams and collects the reply.
    streaming_field: bool,
    /// `profile`, when given.
    profile: Option<ModelProfile>,
    /// The Bedrock control plane, for `GetInferenceProfile`.
    control: HttpClient,
    /// The base model of an application inference profile, once looked up.
    profile_base: Arc<std::sync::OnceLock<String>>,
    /// Constructor arguments the HTTP client holds.
    client: ClientFields,
    /// `default_headers`, when given.
    default_headers: Option<Map<String, Value>>,
    /// Set once the "Streaming disabled" warning was logged.
    streaming_warned: Arc<std::sync::OnceLock<()>>,
}

impl std::fmt::Debug for ChatBedrockConverse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatBedrockConverse")
            .field("model_id", &self.model_id)
            .field("provider", &self.provider)
            .finish_non_exhaustive()
    }
}

impl ChatBedrockConverse {
    /// A model in `region` (else `AWS_REGION` or `AWS_DEFAULT_REGION`) with
    /// credentials from the environment ([`BedrockAuth::from_env`]).
    pub fn new(model_id: impl Into<String>, region: Option<&str>) -> Result<Self> {
        Self::with_auth(model_id, &BedrockAuth::from_env()?, region, None)
    }

    /// A model with these credentials. `config` replaces the endpoint and
    /// limits (Python's `endpoint_url`, `timeout`, `max_retries`); requests
    /// are still signed for `region`.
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
        // The control plane of the region, with the same limits; a custom
        // endpoint (`endpoint_url`) serves both.
        let control_url = format!("https://bedrock.{region}.amazonaws.com");
        let control_config = match config.clone() {
            Some(mut c) if c.base_url.trim_end_matches('/') == crate::runtime_endpoint(&region) => {
                c.base_url = control_url;
                c
            }
            Some(c) => c,
            None => crate::botocore_http_config(control_url),
        };
        let control = client(PROVIDER, auth, &region, Some(control_config))?;
        let http = client(PROVIDER, auth, &region, config)?;
        // An ARN names no provider: Python requires `provider` then.
        let provider = if model_id.starts_with("arn") {
            String::new()
        } else {
            parse_model_provider(&model_id)
        };
        Ok(Self {
            http,
            model_id,
            base_model_id: None,
            provider,
            system: Vec::new(),
            max_tokens: None,
            stop_sequences: None,
            temperature: None,
            top_p: None,
            additional_model_request_fields: None,
            reasoning_effort: None,
            additional_model_response_field_paths: None,
            guardrail_config: None,
            performance_config: None,
            service_tier: None,
            output_config: None,
            request_metadata: None,
            guard_last_turn_only: false,
            supports_tool_choice_values: None,
            disable_streaming: None,
            raw_blocks: None,
            streaming_field: false,
            profile: None,
            control,
            profile_base: Arc::default(),
            client: fields,
            default_headers: None,
            streaming_warned: Arc::default(),
        })
    }

    /// `validate_environment`'s lookup of an application inference
    /// profile's base model: `GetInferenceProfile`, then the last part of
    /// the first model's ARN. Done once, before the first request.
    async fn resolve_profile(&self) -> Result<()> {
        if self.provider.is_empty() {
            return Err(Error::Config(
                "Model provider should be supplied when passing a model ARN as model_id.".into(),
            ));
        }
        if self.base_model_id.is_some()
            || !self.model_id.contains("application-inference-profile")
            || self.profile_base.get().is_some()
        {
            return Ok(());
        }
        let path = format!("/inference-profiles/{}", encode_label(&self.model_id));
        let reply: Value = self
            .control
            .get_json(&path)
            .await
            .map_err(handle_error("GetInferenceProfile", self.control.retry_policy()))?;
        if let Some(arn) = reply
            .get("models")
            .and_then(Value::as_array)
            .and_then(|models| models.first())
            .and_then(|model| model.get("modelArn"))
            .and_then(Value::as_str)
        {
            let base = arn.rsplit('/').next().unwrap_or(arn).to_owned();
            let _ = self.profile_base.set(base);
        }
        Ok(())
    }

    /// `GetInferenceProfile` of the model id: the last part of the first
    /// model's ARN, as `ChatBedrock.set_beta_use_converse_api` reads it.
    pub(crate) async fn inference_profile_base_model(&self) -> Result<Option<String>> {
        let path = format!("/inference-profiles/{}", encode_label(&self.model_id));
        let reply: Value = self
            .control
            .get_json(&path)
            .await
            .map_err(handle_error("GetInferenceProfile", self.control.retry_policy()))?;
        Ok(reply
            .get("models")
            .and_then(Value::as_array)
            .and_then(|models| models.first())
            .and_then(|model| model.get("modelArn"))
            .and_then(Value::as_str)
            .map(|arn| arn.rsplit('/').next().unwrap_or(arn).to_owned()))
    }

    /// The model the id stands for (`base_model_id`), for inference
    /// profile ARNs whose id does not name it. It decides tool choice,
    /// streaming and reasoning support, and is the reply's `model_name`.
    #[must_use]
    pub fn with_base_model(mut self, base_model_id: impl Into<String>) -> Self {
        self.base_model_id = Some(base_model_id.into());
        self
    }

    /// The model provider (`provider`), such as `anthropic`, when the
    /// model id does not show it.
    #[must_use]
    pub fn with_provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = provider.into();
        self
    }

    /// System prompt blocks sent before any system message (`system`):
    /// strings become text blocks, objects are Converse blocks.
    #[must_use]
    pub fn with_system(mut self, system: Vec<Value>) -> Self {
        self.system = system;
        self
    }

    /// `max_tokens`.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// `stop_sequences`.
    #[must_use]
    pub fn with_stop_sequences(mut self, stop: Vec<String>) -> Self {
        self.stop_sequences = Some(stop);
        self
    }

    /// `temperature`.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// `top_p`.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// `additional_model_request_fields`, such as Claude's `thinking`.
    ///
    /// A Nova 2 `reasoningConfig` is checked here, as Python checks it when
    /// the model is built (`_validate_nova_reasoning_config`). Set the base
    /// model first; every request checks again.
    pub fn with_additional_model_request_fields(
        mut self,
        fields: Map<String, Value>,
    ) -> Result<Self> {
        self.additional_model_request_fields = Some(fields);
        self.validate_nova_reasoning_config()?;
        Ok(self)
    }

    /// `reasoning_effort`: the model's reasoning fields
    /// (`reasoning_effort_additional_fields`), under explicit
    /// `additional_model_request_fields`.
    ///
    /// Checked here, as Python checks it when the model is built: an
    /// effort outside the profile's `reasoning_effort_levels` is an error,
    /// and a model without levels logs that the effort is ignored. Set the
    /// base model, provider and profile first; every request checks again.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Result<Self> {
        let effort = effort.into();
        self.reasoning_effort_fields(&effort, true)?;
        self.reasoning_effort = Some(effort);
        self.validate_nova_reasoning_config()?;
        Ok(self)
    }

    /// `additional_model_response_field_paths`.
    #[must_use]
    pub fn with_additional_model_response_field_paths(mut self, paths: Vec<String>) -> Self {
        self.additional_model_response_field_paths = Some(paths);
        self
    }

    /// `guardrail_config` (alias `guardrails`), such as
    /// `{"guardrailIdentifier": "...", "guardrailVersion": "1", "trace": true}`.
    #[must_use]
    pub fn with_guardrails(mut self, config: Value) -> Self {
        self.guardrail_config = Some(config);
        self
    }

    /// `guard_last_turn_only`: guardrails check only the last user turn,
    /// sent as guard content. Requires guardrails
    /// ([`with_guardrails`](Self::with_guardrails), before or after this):
    /// without them every request is an error.
    #[must_use]
    pub fn with_guard_last_turn_only(mut self, on: bool) -> Self {
        self.guard_last_turn_only = on;
        self
    }

    /// `validate_environment`'s check of `guard_last_turn_only`.
    pub(crate) fn validate_guard_last_turn_only(&self) -> Result<()> {
        if self.guard_last_turn_only && !crate::util::truthy(self.guardrail_config.as_ref()) {
            return Err(Error::Config(
                "`guard_last_turn_only=True` but no `guardrail_config` supplied. Provide a \
                 guardrail via `guardrail_config` or disable `guard_last_turn_only`."
                    .into(),
            ));
        }
        Ok(())
    }

    /// `performance_config`, such as `{"latency": "optimized"}`.
    #[must_use]
    pub fn with_performance_config(mut self, config: Value) -> Self {
        self.performance_config = Some(config);
        self
    }

    /// `service_tier`.
    #[must_use]
    pub fn with_service_tier(mut self, tier: ServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    /// `output_config`.
    #[must_use]
    pub fn with_output_config(mut self, config: Value) -> Self {
        self.output_config = Some(config);
        self
    }

    /// `request_metadata`.
    #[must_use]
    pub fn with_request_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.request_metadata = Some(metadata);
        self
    }

    /// `supports_tool_choice_values`, such as `["auto", "any", "tool"]`;
    /// inferred from the model when not set.
    #[must_use]
    pub fn with_tool_choice_values(mut self, values: Vec<String>) -> Self {
        self.supports_tool_choice_values = Some(values);
        self
    }

    /// `disable_streaming`; inferred from the model when not set.
    #[must_use]
    pub fn with_streaming(mut self, streaming: Streaming) -> Self {
        self.disable_streaming = Some(streaming);
        self
    }

    /// `raw_blocks`: Converse messages sent instead of the request's
    /// messages.
    #[must_use]
    pub fn with_raw_blocks(mut self, blocks: Vec<Value>) -> Self {
        self.raw_blocks = Some(blocks);
        self
    }

    /// The `streaming` field: when true, [`generate`](ChatModel::generate)
    /// streams the reply and collects it, as `BaseChatModel._should_stream`
    /// makes `invoke` do (unless streaming is disabled, when the stream is
    /// one reply anyway).
    #[must_use]
    pub fn with_streaming_field(mut self, streaming: bool) -> Self {
        self.streaming_field = streaming;
        self
    }

    /// `default_headers`: headers added to every Converse and ConverseStream
    /// request (botocore's `before-send` hook), replacing any of the same
    /// name.
    pub fn with_default_headers(mut self, headers: &Map<String, Value>) -> Result<Self> {
        for (name, value) in headers {
            let Some(value) = value.as_str() else {
                return Err(Error::InvalidInput(format!(
                    "default_headers: the value of `{name}` must be a string"
                )));
            };
            self.http = self.http.with_named_header(name, value)?;
        }
        self.default_headers.get_or_insert_default().extend(headers.clone());
        Ok(self)
    }

    /// The model `ChatBedrock._as_converse` builds has these arguments.
    pub(crate) fn with_client_fields(mut self, client: ClientFields) -> Self {
        self.client = client;
        self
    }

    /// `create_cache_point`.
    pub fn create_cache_point(cache_type: &str) -> Value {
        json!({"cachePoint": {"type": cache_type}})
    }

    /// `base_model_id or model_id`: the reply's `model_name`.
    fn reply_model_name(&self) -> String {
        self.base_model_id
            .as_ref()
            .or(self.profile_base.get())
            .cloned()
            .unwrap_or_else(|| self.model_id.clone())
    }

    /// `_validate_nova_reasoning_config`: a Nova 2 `reasoningConfig` of
    /// type `enabled` needs a `maxReasoningEffort` of `low`, `medium` or
    /// `high`.
    pub(crate) fn validate_nova_reasoning_config(&self) -> Result<()> {
        const VALID: &str = "['low', 'medium', 'high']";
        if !self.base_model().to_lowercase().starts_with("amazon.nova-2") {
            return Ok(());
        }
        let Some(config) = self
            .additional_fields_for_validation()
            .and_then(|f| f.get("reasoningConfig").cloned())
            .filter(|c| crate::util::truthy(Some(c)))
        else {
            return Ok(());
        };
        if config.get("type").and_then(Value::as_str) != Some("enabled") {
            return Ok(());
        }
        let Some(effort) = config.get("maxReasoningEffort") else {
            return Err(Error::Config(format!(
                "When reasoningConfig type is 'enabled', 'maxReasoningEffort' must be \
                 specified. Valid values: {VALID}"
            )));
        };
        let Some(effort) = effort.as_str() else {
            let kind = match effort {
                Value::Null => "NoneType",
                Value::Bool(_) => "bool",
                Value::Number(n) if n.is_f64() => "float",
                Value::Number(_) => "int",
                Value::Array(_) => "list",
                Value::Object(_) => "dict",
                Value::String(_) => "str",
            };
            return Err(Error::Config(format!(
                "Invalid maxReasoningEffort type: {kind}. Must be a string, one of: {VALID}"
            )));
        };
        if !["low", "medium", "high"].contains(&effort) {
            return Err(Error::Config(format!(
                "Invalid maxReasoningEffort: '{effort}'. Must be one of: {VALID}"
            )));
        }
        Ok(())
    }

    /// `additional_model_request_fields` after `validate_environment`
    /// merged the reasoning effort fields in, or `None` when empty.
    fn additional_fields_for_validation(&self) -> Option<Map<String, Value>> {
        Some(self.additional_fields()).filter(|f| !f.is_empty())
    }

    /// The model the reply comes from: the base model, else the model id.
    fn base_model(&self) -> String {
        if let Some(base) = self.base_model_id.as_ref().or(self.profile_base.get()) {
            return base.clone();
        }
        match self.model_id.split_once('.') {
            Some((prefix, rest))
                if !rest.is_empty()
                    && crate::util::MODEL_ID_GEO_PREFIXES
                        .contains(&prefix.to_lowercase().as_str()) =>
            {
                rest.to_owned()
            }
            _ => self.model_id.clone(),
        }
    }

    /// `_reasoning_effort_fields`: `effort` checked against the profile's
    /// `reasoning_effort_levels`, then translated for the base model.
    /// `warn`: log when the effort is ignored (Python warns when the model
    /// is built and on each call given one, not on every use).
    pub(crate) fn reasoning_effort_fields(
        &self,
        effort: &str,
        warn: bool,
    ) -> Result<Map<String, Value>> {
        let base = self.base_model();
        let levels = self.model_profile().reasoning_effort_levels.unwrap_or_default();
        if levels.is_empty() {
            if warn {
                tracing::warn!("reasoning_effort is not supported for model {base}; ignoring.");
            }
            return Ok(Map::new());
        }
        if !levels.iter().any(|l| l == effort) {
            let listed: Vec<String> = levels.iter().map(|l| format!("'{l}'")).collect();
            return Err(Error::InvalidInput(format!(
                "reasoning_effort='{effort}' is not supported for model {base}. Valid values: \
                 [{}]",
                listed.join(", ")
            )));
        }
        Ok(params::reasoning_effort_fields(&base, effort, warn))
    }

    /// The model's profile: the one given ([`with_profile`](Self::with_profile)),
    /// else `_resolve_model_profile`'s: the data of the model id, else of
    /// the base model, without `mid_conversation_tools`, and without
    /// `mid_conversation_system_messages` unless the model is Claude.
    pub fn model_profile(&self) -> ModelProfile {
        if let Some(profile) = self.profile.as_ref().filter(|p| !p.is_empty()) {
            return profile.clone();
        }
        let base = self.base_model();
        let mut profile = crate::profiles::default_model_profile(&self.model_id);
        if profile.is_empty() {
            profile = crate::profiles::default_model_profile(&base);
        }
        if !(self.provider == "anthropic" || base.contains("anthropic")) {
            profile.mid_conversation_system_messages = None;
        }
        profile.mid_conversation_tools = None;
        profile
    }

    /// `profile`: replaces the profile from LangChain's data.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// `additional_model_request_fields` with the reasoning effort fields
    /// under them.
    fn additional_fields(&self) -> Map<String, Value> {
        let mut fields = match &self.reasoning_effort {
            Some(effort) => self.reasoning_effort_fields(effort, false).unwrap_or_default(),
            None => Map::new(),
        };
        fields.extend(self.additional_model_request_fields.clone().unwrap_or_default());
        fields
    }

    /// `supports_tool_choice_values`, set or inferred.
    fn tool_choice_values(&self) -> Vec<String> {
        match &self.supports_tool_choice_values {
            Some(values) => values.clone(),
            None => {
                params::inferred_tool_choice_values(&self.base_model(), &self.additional_fields())
                    .into_iter()
                    .map(str::to_owned)
                    .collect()
            }
        }
    }

    /// `disable_streaming`, set or inferred.
    pub fn streaming(&self) -> Streaming {
        self.disable_streaming
            .unwrap_or_else(|| streaming_support(&self.provider, &self.base_model()))
    }

    /// `_resolve_disable_streaming`'s warning, once per model: streaming
    /// was not set and the model is not known to stream. Python logs it
    /// when the model is built, with `base_model_id` (else the model id),
    /// and for an application inference profile once its base model is
    /// known.
    pub(crate) fn warn_if_streaming_disabled(&self) {
        if self.disable_streaming.is_some() || self.streaming() != Streaming::Disabled {
            return;
        }
        let model = match self.base_model_id.as_ref().or(self.profile_base.get()) {
            Some(base) => base.clone(),
            None if self.model_id.contains("application-inference-profile") => return,
            None => self.model_id.clone(),
        };
        if self.streaming_warned.set(()).is_ok() {
            tracing::warn!(
                "Streaming disabled for model '{}': provider '{}' is not verified as \
                 streaming-capable with ChatBedrockConverse, so calls will fall back to the \
                 non-streaming Converse API. If this model does support streaming, pass \
                 disable_streaming=False to override.",
                model.to_lowercase(),
                self.provider
            );
        }
    }

    /// `get_num_tokens_from_messages`: the input tokens of `messages` from
    /// the `CountTokens` API, for the Claude models it supports. Other
    /// models, and a failed call, fall back to `BaseLanguageModel`'s count:
    /// the GPT-2 tokens of each message's `get_buffer_string`
    /// ([`gpt2_num_tokens_from_messages`](crate::util::gpt2_num_tokens_from_messages)).
    pub async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::messages::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<usize> {
        self.resolve_profile().await?;
        let model_id = self.base_model();
        // `super().get_num_tokens_from_messages(messages, tools=tools)`.
        let fallback = || {
            if tools.is_some() {
                tracing::warn!(
                    "Counting tokens in tool schemas is not yet supported. Ignoring tools."
                );
            }
            crate::util::gpt2_num_tokens_from_messages(messages)
        };
        if !crate::util::count_tokens_api_supported_for_model(&model_id) {
            return fallback();
        }
        if tools.is_some() {
            tracing::warn!(
                "Tool schemas are not yet supported by AWS Bedrock count_tokens API. Ignoring \
                 tools parameter."
            );
        }
        let converted = match &self.raw_blocks {
            Some(blocks) if !blocks.is_empty() => {
                messages::Converted { messages: blocks.clone(), system: Vec::new() }
            }
            _ => match messages::messages_to_bedrock(
                messages,
                &self.system,
                &model_id,
                &self.provider,
                self.model_profile().mid_conversation_system_messages.unwrap_or(false),
            ) {
                Ok(converted) => converted,
                Err(e) => {
                    tracing::warn!("count_tokens API failed: {e}. Using fallback.");
                    return fallback();
                }
            },
        };
        let mut converse = Map::new();
        converse.insert("messages".into(), Value::Array(converted.messages));
        if !converted.system.is_empty() {
            converse.insert("system".into(), Value::Array(converted.system));
        }
        let path = format!("/model/{}/count-tokens", encode_label(&model_id));
        let body = json!({"input": {"converse": converse}});
        match self.http.post_json::<Value>(&path, &body).await {
            Ok(reply) => match reply.get("inputTokens").and_then(Value::as_u64) {
                Some(tokens) => Ok(usize::try_from(tokens).unwrap_or(usize::MAX)),
                None => {
                    tracing::warn!("count_tokens API failed: 'inputTokens'. Using fallback.");
                    fallback()
                }
            },
            Err(e) => {
                tracing::warn!("count_tokens API failed: {e}. Using fallback.");
                fallback()
            }
        }
    }

    fn path(model_id: &str, stream: bool) -> String {
        let operation = if stream { "converse-stream" } else { "converse" };
        format!("/model/{}/{operation}", encode_label(model_id))
    }
}

/// The admonition of `_get_llm_for_structured_output_no_tool_choice`,
/// which a reply without tool calls fails with.
fn unforced_admonition(base_model: &str) -> &'static str {
    macro_rules! base {
        () => {
            "ChatBedrockConverse structured output relies on forced tool calling, which is not \
             supported for this model. This method will raise \
             langchain_core.exceptions.OutputParserException if tool calls are not generated. \
             Consider adjusting your prompt to ensure the tool is called."
        };
    }
    macro_rules! claude {
        () => {
            " For Claude 3/4 models, you can also support forced tool use by disabling \
             `thinking`."
        };
    }
    macro_rules! deepseek {
        () => {
            " For DeepSeek V3 models, forced tool use is not available while `reasoning_effort` \
             is set in `additional_model_request_fields`."
        };
    }
    let claude =
        base_model.contains("claude") && params::thinking_forced_tool_use_unsupported(base_model);
    let deepseek = base_model.contains("deepseek.v3");
    match (claude, deepseek) {
        (false, false) => base!(),
        (true, false) => concat!(base!(), claude!()),
        (false, true) => concat!(base!(), deepseek!()),
        (true, true) => concat!(base!(), claude!(), deepseek!()),
    }
}

#[async_trait]
impl ChatModel for ChatBedrockConverse {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model_id
    }

    fn profile(&self) -> Option<ModelProfile> {
        Some(self.model_profile())
    }

    fn supports_native_structured_output(&self) -> bool {
        true
    }

    /// `ChatBedrockConverse.with_structured_output`: function calling by
    /// default, forcing the schema's tool where the model takes
    /// `tool_choice` of type `tool` (else `any`, else none); JSON schema as
    /// `output_config`; JSON mode is function calling, as Python dispatches
    /// any other method there; `strict` goes to the tool only.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        let values = self.tool_choice_values();
        let tool_choice = if values.iter().any(|v| v == "tool") {
            StructuredToolChoice::Named
        } else if values.iter().any(|v| v == "any") {
            StructuredToolChoice::Any
        } else if params::thinking_forced_tool_use_unsupported(&self.base_model()) {
            StructuredToolChoice::Unforced
        } else {
            StructuredToolChoice::Auto
        };
        StructuredOutputStyle {
            default_method: StructuredOutputMethod::FunctionCalling,
            tool_choice,
            json_mode: Some(StructuredOutputMethod::FunctionCalling),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            strict_tools: true,
            // `schema.model_json_schema()`, and a dictionary as given.
            typed_plain_schema: true,
            dict_schema_as_given: true,
            warn_strict_outside_function_calling: true,
            unforced_admonition: Some(unforced_admonition(&self.base_model())),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        media_type.starts_with("image/") && media_type != "image/*"
            || media_type.starts_with("video/")
            || media_type == "application/pdf"
            || media_type.starts_with("text/")
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let disabled = match self.streaming() {
            Streaming::Enabled => false,
            Streaming::WithoutTools => !request.tools.is_empty(),
            Streaming::Disabled => true,
        };
        if self.streaming_field && !disabled {
            // `BaseChatModel._should_stream` with `streaming=True`, unless
            // `disable_streaming` says otherwise.
            return langchain_core::language_models::collect_stream(self.stream(request).await?)
                .await;
        }
        self.resolve_profile().await?;
        let prepared = self.prepare(request)?;
        let body =
            serde_json::to_vec(&prepared.body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let raw = self
            .http
            .send_raw(
                "POST",
                &Self::path(&prepared.model_id, false),
                Some(("application/json", body.into())),
            )
            .await
            .map_err(handle_error("Converse", self.http.retry_policy()))?;
        let mut reply: Map<String, Value> = serde_json::from_slice(&raw.body)
            .map_err(|e| Error::Parse(format!("unexpected Bedrock Converse response: {e}")))?;
        reply
            .insert("ResponseMetadata".into(), response_metadata(&raw.headers, raw.retry_attempts));
        let inline =
            messages::inline_reasoning_tags(&self.provider, &self.base_model().to_lowercase());
        response::message(reply, &self.reply_model_name(), &self.model_id, inline)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.resolve_profile().await?;
        let prepared = self.prepare(request)?;
        let disabled = match self.streaming() {
            Streaming::Enabled => false,
            Streaming::WithoutTools => prepared.has_tools,
            Streaming::Disabled => true,
        };
        if disabled {
            let message = invoke_chat_model(self, request).await?;
            return Ok(futures_stream::iter([Ok(message.into())]).boxed());
        }
        let (headers, retry_attempts, bytes) = self
            .http
            .post_stream_with_attempts(&Self::path(&prepared.model_id, true), &prepared.body)
            .await
            .map_err(handle_error("ConverseStream", self.http.retry_policy()))?;
        let events = eventstream::decode(bytes)
            .map(|event| event.map(Some))
            .chain(futures_stream::once(async { Ok(None) }))
            .boxed();
        let decoder = stream::Decoder::new(
            self.reply_model_name(),
            self.model_id.clone(),
            response_metadata(&headers, retry_attempts),
        );
        Ok(chunk_stream(events, decoder))
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::messages::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        let count =
            ChatBedrockConverse::get_num_tokens_from_messages(self, messages, tools).await?;
        Ok(u64::try_from(count).unwrap_or(u64::MAX))
    }
}

#[cfg(test)]
mod error_tests {
    use super::*;

    #[test]
    fn retried_errors_say_retries_ran_out_as_botocore_does() {
        let throttled = || Error::Provider {
            provider: "bedrock".into(),
            status: Some(429),
            message: r#"ThrottlingException: {"message":"Too many requests"}"#.into(),
            retryable: true,
            retry_after: None,
        };
        let (error, _, _) = client_error("Converse", throttled(), RetryPolicy::botocore_legacy());
        assert!(
            error.to_string().contains(
                "An error occurred (ThrottlingException) when calling the Converse operation \
                 (reached max retries: 4): Too many requests"
            ),
            "{error}"
        );
        // Without retries, or for an error not retried, no note.
        let (error, _, _) = client_error("Converse", throttled(), RetryPolicy::none());
        assert!(error.to_string().contains("Converse operation: Too many requests"), "{error}");
    }

    #[test]
    fn reads_codes_as_botocore() {
        let (code, detail) = error_code(r#"ValidationException: {"message":"too long"}"#);
        assert_eq!((code.as_deref(), detail.as_str()), (Some("ValidationException"), "too long"));
        let body = r#"{"__type":"com.amazon#ThrottlingException:http://x","message":"m"}"#;
        assert_eq!(error_code(body).0.as_deref(), Some("ThrottlingException"));
        assert_eq!(error_code(r#"{"message":"input is too long"}"#).0, None);
        let other = Error::Provider {
            provider: "bedrock".into(),
            status: Some(400),
            message: r#"AccessDeniedException: {"message":"input is too long"}"#.into(),
            retryable: false,
            retry_after: None,
        };
        let error = handle_error("Converse", RetryPolicy::botocore_legacy())(other);
        assert!(!matches!(error, Error::ContextOverflow { .. }));
        assert!(
            error.to_string().ends_with(
                "An error occurred (AccessDeniedException) when calling the Converse operation: \
                 input is too long"
            ),
            "{error}"
        );
    }
}
