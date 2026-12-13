//! Workers AI chat models, like Python's `ChatCloudflareWorkersAI`.
//!
//! Requests go to `POST /accounts/{account_id}/ai/run/{model}` (the native
//! Workers AI format, the default) or `POST /accounts/{account_id}/ai/v1/chat/completions`
//! ([`EndpointFormat::OpenAiCompatible`], with the model in the body). The
//! body is built as Python builds it:
//!
//! - `messages` with the roles `system`, `user`, `assistant` and `tool`;
//!   assistant tool calls are `{"id", "type": "function", "function": {"name",
//!   "arguments"}}` with the arguments as JSON text, and Llama models also get
//!   the first call as `{"name", "parameters"}` JSON in `content`;
//! - `temperature` (0.7 unless set; 0 is sent as 1e-8) and `stop` (`null`
//!   when empty), the model keyword arguments, then `max_tokens`, `top_p`,
//!   `top_k`, `repetition_penalty`, `frequency_penalty` and
//!   `presence_penalty` when set;
//! - `tools` in OpenAI's format, with `$schema` (draft 7) and
//!   `"additionalProperties": false` added to the parameters when missing,
//!   and `tool_choice` (`auto`, `none`, `required` or a named function);
//! - `options.rejectIfBusy` when [`with_reject_if_busy`](ChatCloudflareWorkersAI::with_reject_if_busy) is on.
//!
//! Model families differ as in Python's `MODEL_BEHAVIORS` (a substring match
//! on the model id, first match wins): GLM 4.7 drops `max_tokens` and
//! `repetition_penalty`; Mistral and Inkling drop `tool_choice` (and a
//! JSON answer to a forced tool call becomes that call); Mistral sends
//! `guided_json` instead of `response_format`; reasoning models (Qwen, GLM,
//! GPT-OSS, Gemma, Kimi, DeepSeek, Nemotron, Inkling) return their
//! reasoning, which becomes a provider block named `cloudflare` with the data
//! `{"type": "thinking", "thinking": "..."}` before the text.
//!
//! # Structured output
//!
//! [`ChatRequest::output_schema`] follows Python's `json_schema` method:
//! GPT-OSS gets `response_format: {"type": "json_schema", "json_schema":
//! <schema>}`, other models get `response_format: {"type": "json_object"}`
//! (`guided_json: {}` for Mistral) and a system message with the schema
//! (merged into a leading system message). Reasoning models get
//! `max_tokens: 4096` unless a limit is set. Python's default
//! `function_calling` method corresponds to binding the schema as a tool.
//!
//! # Replies
//!
//! Both the native (`result.response`, `result.tool_calls`) and the OpenAI
//! (`result.choices[0].message`) reply formats are read, and a reply whose
//! text is a JSON tool call (`{"name", "arguments"}`) becomes that call, as
//! in Python. Streaming reads both formats of server-sent events; tool calls
//! that arrive as JSON text are recognized once the text so far parses.

use std::fmt;

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::language_models::{ToolChoice, params_llm_string, python_float};
use langchain_core::messages::{AiMessageChunk, ContentDelta, ToolCall};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, ContentBlock, Error, Message, Result,
    SecretString, StopReason, Usage,
};
use langchain_http::{ChunkDecoder, HttpClient, HttpConfig, SseEvent, chunk_stream, decode_sse};
use serde_json::{Map, Value, json};

use crate::common::{
    account_from_env, apply_reject_if_busy, check_account_id, check_model, check_token, env,
    py_json, uuid4,
};
use crate::{AI_API_TOKEN_VARIABLE, AI_GATEWAY_VARIABLE, API_BASE_URL};

const PROVIDER: &str = "cloudflare";
const DEFAULT_TEMPERATURE: f64 = 0.7;
const AUTO_ROUTER_MODEL: &str = "cloudflare/auto";
const DYNAMIC_ROUTE_PREFIX: &str = "dynamic/";
const REASONING_STRUCTURED_OUTPUT_MIN_MAX_TOKENS: u32 = 4096;
/// Environment variable with another API root, read by
/// [`ChatCloudflareWorkersAI::from_env`] as Python reads it.
const BASE_URL_VARIABLE: &str = "BASE_URL";

/// Which API a [`ChatCloudflareWorkersAI`] calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EndpointFormat {
    /// `POST /accounts/{account_id}/ai/run/{model}`, the default.
    #[default]
    WorkersAi,
    /// `POST /accounts/{account_id}/ai/v1/chat/completions`, with the model
    /// in the body. AI Gateway dynamic routes (`dynamic/<route>`) and the
    /// Auto Router (`cloudflare/auto`) need it.
    OpenAiCompatible,
}

/// AI Gateway settings, sent as `cf-aig-*` headers.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AiGateway {
    /// The gateway id (`cf-aig-gateway-id`).
    pub id: String,
    /// Models the gateway may route to (`cf-aig-allowed-models`); the Auto
    /// Router needs Workers AI ids (`@cf/...`) here.
    pub allowed_models: Vec<String>,
    /// Auto Router session (`cf-aig-session-id`).
    pub session_id: Option<String>,
    /// Auto Router turn (`cf-aig-turn-id`).
    pub turn_id: Option<String>,
    /// Turns off the Auto Router's session affinity
    /// (`cf-aig-no-session-affinity: true`).
    pub no_session_affinity: bool,
    /// Gateway request timeout in milliseconds (`cf-aig-request-timeout`).
    pub request_timeout_ms: Option<u64>,
    /// Gateway attempts (`cf-aig-max-attempts`).
    pub max_attempts: Option<u32>,
    /// Gateway delay between attempts in milliseconds (`cf-aig-retry-delay`).
    pub retry_delay_ms: Option<u64>,
    /// Gateway backoff: `constant`, `linear` or `exponential`
    /// (`cf-aig-backoff`).
    pub backoff: Option<String>,
}

impl AiGateway {
    /// Routes through the gateway `id`.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), ..Self::default() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonSchemaMode {
    JsonObject,
    JsonSchemaRf,
}

/// How a model family differs, as Python's `ModelBehavior`.
#[derive(Debug, Clone, Copy)]
struct ModelBehavior {
    embed_tool_calls_in_content: bool,
    unsupported_params: &'static [&'static str],
    guided_json: bool,
    reasoning: bool,
    json_schema_mode: JsonSchemaMode,
}

const DEFAULT_BEHAVIOR: ModelBehavior = ModelBehavior {
    embed_tool_calls_in_content: false,
    unsupported_params: &[],
    guided_json: false,
    reasoning: false,
    json_schema_mode: JsonSchemaMode::JsonObject,
};

const REASONING: ModelBehavior = ModelBehavior { reasoning: true, ..DEFAULT_BEHAVIOR };

/// Python's `MODEL_BEHAVIORS`, in its order.
const MODEL_BEHAVIORS: &[(&str, ModelBehavior)] = &[
    ("glm-5.3", REASONING),
    (
        "glm",
        ModelBehavior { unsupported_params: &["max_tokens", "repetition_penalty"], ..REASONING },
    ),
    ("gemma", REASONING),
    ("gpt-oss", ModelBehavior { json_schema_mode: JsonSchemaMode::JsonSchemaRf, ..REASONING }),
    ("deepseek", REASONING),
    ("inkling", ModelBehavior { unsupported_params: &["tool_choice"], ..REASONING }),
    ("kimi", REASONING),
    ("llama", ModelBehavior { embed_tool_calls_in_content: true, ..DEFAULT_BEHAVIOR }),
    (
        "mistral",
        ModelBehavior {
            unsupported_params: &["tool_choice"],
            guided_json: true,
            ..DEFAULT_BEHAVIOR
        },
    ),
    ("nemotron", REASONING),
    ("qwen", REASONING),
];

fn is_route(model: &str) -> bool {
    let lower = model.to_lowercase();
    lower.starts_with(DYNAMIC_ROUTE_PREFIX) || lower == AUTO_ROUTER_MODEL
}

fn model_behavior(model: &str) -> ModelBehavior {
    if is_route(model) {
        return DEFAULT_BEHAVIOR;
    }
    let lower = model.to_lowercase();
    MODEL_BEHAVIORS
        .iter()
        .find(|(family, _)| lower.contains(family))
        .map_or(DEFAULT_BEHAVIOR, |(_, behavior)| *behavior)
}

/// A Workers AI chat model, for example `@cf/meta/llama-3.3-70b-instruct-fp8-fast`.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_cloudflare::ChatCloudflareWorkersAI;
/// use langchain_core::{ChatModel, ChatRequest, Message};
///
/// let model = ChatCloudflareWorkersAI::from_env("@cf/meta/llama-3.3-70b-instruct-fp8-fast")?
///     .with_temperature(0.2);
/// let reply = model.generate(&ChatRequest::new(vec![Message::human("Hello!")])).await?;
/// println!("{}", reply.text());
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ChatCloudflareWorkersAI {
    http: HttpClient,
    model: String,
    account_id: String,
    endpoint_format: EndpointFormat,
    temperature: f64,
    max_tokens: Option<u32>,
    top_p: Option<f64>,
    top_k: Option<u32>,
    frequency_penalty: Option<f64>,
    presence_penalty: Option<f64>,
    repetition_penalty: Option<f64>,
    stop: Vec<String>,
    model_kwargs: Map<String, Value>,
    reject_if_busy: bool,
    gateway: Option<AiGateway>,
    behavior: ModelBehavior,
}

impl fmt::Debug for ChatCloudflareWorkersAI {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatCloudflareWorkersAI")
            .field("model", &self.model)
            .field("account_id", &self.account_id)
            .field("endpoint_format", &self.endpoint_format)
            .field("temperature", &self.temperature)
            .field("gateway", &self.gateway)
            .finish_non_exhaustive()
    }
}

impl ChatCloudflareWorkersAI {
    /// A model of the account `account_id`, with the API token `api_token`.
    pub fn new(
        model: impl Into<String>,
        account_id: &str,
        api_token: &SecretString,
    ) -> Result<Self> {
        Self::with_config(model, account_id, api_token, HttpConfig::new(API_BASE_URL))
    }

    /// Reads the account id from `CF_ACCOUNT_ID`, the token from
    /// `CF_AI_API_TOKEN`, an AI Gateway id from `AI_GATEWAY` and another API
    /// root from `BASE_URL`, when set, as Python does.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        let token = SecretString::from_env(AI_API_TOKEN_VARIABLE)?;
        let base_url = env(BASE_URL_VARIABLE).unwrap_or_else(|| API_BASE_URL.to_owned());
        let model =
            Self::with_config(model, &account_from_env()?, &token, HttpConfig::new(base_url))?;
        match env(AI_GATEWAY_VARIABLE) {
            Some(id) => model.with_ai_gateway(AiGateway::new(id)),
            None => Ok(model),
        }
    }

    /// Uses another API root (`config.base_url`, normally
    /// `https://api.cloudflare.com/client/v4`) or other limits.
    pub fn with_config(
        model: impl Into<String>,
        account_id: &str,
        api_token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = model.into();
        let model = if is_route(&model) { model } else { check_model(&model)? };
        let token = check_token(
            api_token,
            "a Cloudflare API token must be given, or set in CF_AI_API_TOKEN",
        )?;
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &token)?;
        Ok(Self {
            http,
            behavior: model_behavior(&model),
            model,
            account_id: check_account_id(account_id)?,
            endpoint_format: EndpointFormat::WorkersAi,
            temperature: DEFAULT_TEMPERATURE,
            max_tokens: None,
            top_p: None,
            top_k: None,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop: Vec::new(),
            model_kwargs: Map::new(),
            reject_if_busy: false,
            gateway: None,
        })
    }

    /// Calls the native or the OpenAI-compatible endpoint.
    #[must_use]
    pub fn with_endpoint_format(mut self, format: EndpointFormat) -> Self {
        self.endpoint_format = format;
        self
    }

    /// Sets the sampling temperature (0.7 by default; 0 is sent as 1e-8).
    #[must_use]
    pub fn with_temperature(mut self, temperature: f64) -> Self {
        self.temperature = temperature;
        self
    }

    /// Caps the reply length.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets `top_p`.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f64) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets `top_k`.
    #[must_use]
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    /// Sets `frequency_penalty`.
    #[must_use]
    pub fn with_frequency_penalty(mut self, penalty: f64) -> Self {
        self.frequency_penalty = Some(penalty);
        self
    }

    /// Sets `presence_penalty`.
    #[must_use]
    pub fn with_presence_penalty(mut self, penalty: f64) -> Self {
        self.presence_penalty = Some(penalty);
        self
    }

    /// Sets `repetition_penalty`.
    #[must_use]
    pub fn with_repetition_penalty(mut self, penalty: f64) -> Self {
        self.repetition_penalty = Some(penalty);
        self
    }

    /// Stop sequences sent unless a request has its own.
    #[must_use]
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = stop;
        self
    }

    /// Adds a field to every request body, like Python's `model_kwargs`.
    /// `messages` and `model` cannot be set this way.
    pub fn with_model_kwarg(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        if matches!(name.as_str(), "messages" | "model" | "stream") {
            return Err(Error::InvalidInput(format!("`{name}` cannot be set as a model kwarg")));
        }
        self.model_kwargs.insert(name, value);
        Ok(self)
    }

    /// Asks Workers AI to reject the request with HTTP 429 (code 3040)
    /// instead of queueing it (`options.rejectIfBusy`).
    #[must_use]
    pub fn with_reject_if_busy(mut self, reject: bool) -> Self {
        self.reject_if_busy = reject;
        self
    }

    /// Sends `x-session-affinity`, so requests of one session reach the
    /// same server and reuse its prompt cache.
    pub fn with_session_id(mut self, session_id: &str) -> Result<Self> {
        self.http = self.http.with_header("x-session-affinity", session_id)?;
        Ok(self)
    }

    /// Routes requests through an AI Gateway.
    pub fn with_ai_gateway(mut self, gateway: AiGateway) -> Result<Self> {
        if gateway.id.trim().is_empty() {
            return Err(Error::Config("the AI Gateway id is empty".into()));
        }
        let auto = self.model.to_lowercase() == AUTO_ROUTER_MODEL;
        let mut http = self.http.with_header("cf-aig-gateway-id", &gateway.id)?;
        if !gateway.allowed_models.is_empty() {
            http = http.with_header("cf-aig-allowed-models", &gateway.allowed_models.join(","))?;
        }
        if auto {
            if let Some(id) = &gateway.session_id {
                http = http.with_header("cf-aig-session-id", id)?;
            }
            if let Some(id) = &gateway.turn_id {
                http = http.with_header("cf-aig-turn-id", id)?;
            }
            if gateway.no_session_affinity {
                http = http.with_header("cf-aig-no-session-affinity", "true")?;
            }
        }
        if let Some(ms) = gateway.request_timeout_ms {
            http = http.with_header("cf-aig-request-timeout", &ms.to_string())?;
        }
        if let Some(n) = gateway.max_attempts {
            http = http.with_header("cf-aig-max-attempts", &n.to_string())?;
        }
        if let Some(ms) = gateway.retry_delay_ms {
            http = http.with_header("cf-aig-retry-delay", &ms.to_string())?;
        }
        if let Some(backoff) = &gateway.backoff {
            http = http.with_header("cf-aig-backoff", backoff)?;
        }
        self.http = http;
        self.gateway = Some(gateway);
        Ok(self)
    }

    /// The checks Python runs when the model is created, run before each
    /// request since the settings arrive through builders.
    fn check(&self) -> Result<()> {
        let lower = self.model.to_lowercase();
        let auto = lower == AUTO_ROUTER_MODEL;
        let gateway = self.gateway.as_ref();
        let session = gateway.is_some_and(|g| {
            g.session_id.is_some() || g.turn_id.is_some() || g.no_session_affinity
        });
        if !auto && session {
            return Err(Error::Config(
                "Auto Router session and turn controls require model='cloudflare/auto'.".into(),
            ));
        }
        if auto {
            let Some(gateway) = gateway else {
                return Err(Error::Config("Auto Router requires ai_gateway.".into()));
            };
            if gateway.allowed_models.is_empty()
                || gateway.allowed_models.iter().any(|m| !m.starts_with("@cf/"))
            {
                return Err(Error::Config(
                    "Auto Router requires aig_allowed_models containing only Workers AI model \
                     IDs (@cf/...)."
                        .into(),
                ));
            }
        }
        if self.endpoint_format == EndpointFormat::WorkersAi {
            if lower.starts_with(DYNAMIC_ROUTE_PREFIX) {
                return Err(Error::Config(format!(
                    "model={:?} is an AI Gateway dynamic route, which over REST resolves only \
                     with the OpenAI-compatible endpoint format",
                    self.model
                )));
            }
            if auto {
                return Err(Error::Config(
                    "Auto Router requires the OpenAI-compatible endpoint format for REST calls."
                        .into(),
                ));
            }
        }
        Ok(())
    }

    fn path(&self) -> String {
        match self.endpoint_format {
            EndpointFormat::OpenAiCompatible => {
                format!("/accounts/{}/ai/v1/chat/completions", self.account_id)
            }
            EndpointFormat::WorkersAi => {
                format!("/accounts/{}/ai/run/{}", self.account_id, self.model)
            }
        }
    }

    /// The request body and the tool a stripped forced `tool_choice` names.
    fn body(&self, request: &ChatRequest, stream: bool) -> Result<(Value, Option<String>)> {
        self.check()?;
        let mut params = Map::new();
        let temperature = request.temperature.map_or(self.temperature, f64::from);
        let temperature = if temperature == 0.0 { 1e-8 } else { temperature };
        params.insert("temperature".into(), json!(temperature));
        let stop = if request.stop.is_empty() { &self.stop } else { &request.stop };
        params.insert("stop".into(), if stop.is_empty() { Value::Null } else { json!(stop) });
        params.extend(self.model_kwargs.clone());
        let max_tokens = request.max_tokens.or(self.max_tokens);
        if let Some(max) = max_tokens {
            params.insert("max_tokens".into(), json!(max));
        }
        for (name, value) in [
            ("top_p", self.top_p),
            ("repetition_penalty", self.repetition_penalty),
            ("frequency_penalty", self.frequency_penalty),
            ("presence_penalty", self.presence_penalty),
        ] {
            if let Some(value) = value {
                params.insert(name.into(), json!(value));
            }
        }
        if let Some(top_k) = self.top_k {
            params.insert("top_k".into(), json!(top_k));
        }

        let mut messages = request.messages.clone();
        if !request.tools.is_empty() {
            let tools: Vec<Value> = request.tools.iter().map(tool_json).collect();
            params.insert("tools".into(), Value::Array(tools));
        }
        if let Some(choice) = &request.tool_choice {
            params.insert("tool_choice".into(), tool_choice(choice));
        }
        if let Some(schema) = &request.output_schema {
            if max_tokens.is_none() && self.behavior.reasoning {
                params
                    .insert("max_tokens".into(), json!(REASONING_STRUCTURED_OUTPUT_MIN_MAX_TOKENS));
            }
            match self.behavior.json_schema_mode {
                JsonSchemaMode::JsonSchemaRf => {
                    params.insert(
                        "response_format".into(),
                        json!({"type": "json_schema", "json_schema": schema.schema}),
                    );
                }
                JsonSchemaMode::JsonObject => {
                    inject_schema_message(&mut messages, &schema.schema);
                    params.insert("response_format".into(), json!({"type": "json_object"}));
                }
            }
        }
        params.extend(request.provider_options.clone());
        if stream {
            params.insert("stream".into(), Value::Bool(true));
        }

        let forced_tool = self.stripped_forced_tool(&params);
        self.translate(&mut params);

        let messages = messages.iter().map(|m| self.message_json(m)).collect::<Result<Vec<_>>>()?;
        let mut body = Map::new();
        body.insert("messages".into(), Value::Array(messages));
        if self.endpoint_format == EndpointFormat::OpenAiCompatible {
            body.insert("model".into(), Value::String(self.model.clone()));
        }
        for (name, value) in params {
            body.entry(name).or_insert(value);
        }
        apply_reject_if_busy(&mut body, self.reject_if_busy);
        Ok((Value::Object(body), forced_tool))
    }

    /// Python's `_stripped_forced_tool`.
    fn stripped_forced_tool(&self, params: &Map<String, Value>) -> Option<String> {
        if !self.behavior.unsupported_params.contains(&"tool_choice") {
            return None;
        }
        let names: Vec<&str> = params
            .get("tools")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str))
            .collect();
        match params.get("tool_choice") {
            Some(choice @ Value::Object(_)) => {
                let name = choice.pointer("/function/name").and_then(Value::as_str)?;
                names.contains(&name).then(|| name.to_owned())
            }
            Some(Value::String(choice)) if choice == "required" && names.len() == 1 => {
                names.first().map(|n| (*n).to_owned())
            }
            _ => None,
        }
    }

    /// Python's `_translate_params_for_model`.
    fn translate(&self, params: &mut Map<String, Value>) {
        for name in self.behavior.unsupported_params {
            params.remove(*name);
        }
        if self.behavior.guided_json
            && let Some(Value::Object(format)) = params.remove("response_format")
        {
            match format.get("type").and_then(Value::as_str) {
                Some("json_schema") => {
                    let json_schema = format.get("json_schema").cloned().unwrap_or(json!({}));
                    let schema = json_schema.get("schema").cloned().unwrap_or(json_schema);
                    params.insert("guided_json".into(), schema);
                }
                Some("json_object") => {
                    params.insert("guided_json".into(), json!({}));
                }
                _ => {}
            }
        }
        // OpenAI's nested `json_schema: {"name", "schema"}` holds the schema directly.
        if let Some(Value::Object(format)) = params.get_mut("response_format")
            && format.get("type").and_then(Value::as_str) == Some("json_schema")
            && let Some(Value::Object(inner)) = format.get("json_schema")
            && inner.contains_key("schema")
            && inner.contains_key("name")
        {
            let schema = inner.get("schema").cloned().unwrap_or(Value::Null);
            format.insert("json_schema".into(), schema);
        }
    }

    fn message_json(&self, message: &Message) -> Result<Value> {
        Ok(match message {
            Message::System { content, .. } => json!({"role": "system", "content": content}),
            Message::Human { content, .. } => {
                json!({"role": "user", "content": human_content(content)?})
            }
            Message::Ai(ai) => {
                let calls: Vec<&ToolCall> = ai.tool_calls().collect();
                if calls.is_empty() {
                    let texts: Vec<&str> = ai
                        .content
                        .iter()
                        .filter_map(|b| match b {
                            ContentBlock::Text { text, .. } => Some(text.as_str()),
                            // A refusal is model output with no input form here.
                            ContentBlock::Refusal(_) => None,
                            _ => None,
                        })
                        .collect();
                    json!({"role": "assistant", "content": texts.join(" ")})
                } else {
                    let content = match calls.first() {
                        Some(first) if self.behavior.embed_tool_calls_in_content => {
                            py_json(&json!({"name": first.name, "parameters": first.args}), None)
                        }
                        _ => String::new(),
                    };
                    let tool_calls: Vec<Value> = calls
                        .iter()
                        .map(|call| {
                            let arguments = match &call.args {
                                Value::String(text) => text.clone(),
                                args => py_json(args, None),
                            };
                            json!({
                                "id": call.id,
                                "type": "function",
                                "function": {"name": call.name, "arguments": arguments},
                            })
                        })
                        .collect();
                    json!({"role": "assistant", "content": content, "tool_calls": tool_calls})
                }
            }
            Message::Tool(tool) => {
                let mut message =
                    json!({"role": "tool", "name": tool.name, "content": tool.content});
                if !tool.tool_call_id.is_empty()
                    && let Some(object) = message.as_object_mut()
                {
                    object.insert("tool_call_id".into(), json!(tool.tool_call_id));
                }
                message
            }
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
        })
    }

    /// The model reported for a reply, as Python's `_response_model_metadata`.
    fn reply_model(&self, reported: Option<&str>) -> Option<String> {
        match reported.filter(|m| !m.is_empty() && !is_route(m)) {
            Some(model) => Some(model.to_owned()),
            None if is_route(&self.model) => None,
            None => Some(self.model.clone()),
        }
    }
}

/// The schema system message of Python's `json_object` structured output,
/// merged into a leading system message.
fn inject_schema_message(messages: &mut Vec<Message>, schema: &Value) {
    let instruction = format!(
        "You must respond with valid JSON that matches this schema. Return only the JSON \
         object. Do not include prose, markdown, or tool/function calls.\n{}",
        py_json(schema, Some(2))
    );
    if let Some(Message::System { content, .. }) = messages.first_mut() {
        *content = format!("{content}\n\n{instruction}");
    } else {
        messages.insert(0, Message::system(instruction));
    }
}

/// A tool in OpenAI's format, with the fields Python adds.
fn tool_json(tool: &langchain_core::tools::ToolDefinition) -> Value {
    let mut parameters = tool.parameters.clone();
    if let Some(object) = parameters.as_object_mut() {
        object.entry("$schema").or_insert_with(|| json!("http://json-schema.org/draft-07/schema#"));
        object.entry("additionalProperties").or_insert(Value::Bool(false));
    }
    json!({
        "type": "function",
        "function": {"name": tool.name, "description": tool.description, "parameters": parameters},
    })
}

fn tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        // `ChatCloudflareWorkersAI.bind_tools` maps `"any"` to `"required"`.
        ToolChoice::Any => json!("required"),
        ToolChoice::Tool(name) => json!({"type": "function", "function": {"name": name}}),
        _ => json!("auto"),
    }
}

/// Text alone is sent as a string; images go in OpenAI's content parts.
fn human_content(blocks: &[ContentBlock]) -> Result<Value> {
    if blocks.iter().all(|b| matches!(b, ContentBlock::Text { .. })) {
        let text: String = blocks
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text, .. } => Some(text.as_str()),
                _ => None,
            })
            .collect();
        return Ok(Value::String(text));
    }
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text, .. } => parts.push(json!({"type": "text", "text": text})),
            ContentBlock::Image(image) if image.url.is_some() || image.data_url().is_some() => {
                let url = image.url.clone().or_else(|| image.data_url());
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            _ => {
                return Err(Error::InvalidInput(
                    "Workers AI messages take text and images only".into(),
                ));
            }
        }
    }
    Ok(Value::Array(parts))
}

/// Python's `_normalize_message_content`.
fn normalize_content(content: Option<&Value>) -> String {
    match content {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(object @ Value::Object(_)) => py_json(object, None),
        Some(other) => py_str(other),
    }
}

/// Python's `str()` of a JSON scalar or list, near enough.
fn py_str(value: &Value) -> String {
    match value {
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        other => other.to_string(),
    }
}

fn id_of(raw: &Value) -> String {
    raw.get("id").and_then(Value::as_str).map_or_else(uuid4, str::to_owned)
}

/// A tool call block from a name and arguments that may be JSON text.
fn call_block(id: String, name: String, args: Value) -> ContentBlock {
    match args {
        Value::Object(_) => {
            ContentBlock::ToolCall(ToolCall { extras: Default::default(), id, name, args })
        }
        Value::String(text) => ContentBlock::tool_call_from_raw(id, name, text),
        other => ContentBlock::InvalidToolCall {
            extras: Default::default(),
            id,
            name,
            args: other.to_string(),
            error: "arguments are not a JSON object".into(),
            index: None,
        },
    }
}

/// `{"name", "arguments"}` items, as the reply parsers of Python read them.
fn direct_calls(items: &[Value], parameters_too: bool) -> Vec<ContentBlock> {
    items
        .iter()
        .filter_map(|item| {
            let name = item.get("name")?.as_str()?.to_owned();
            let args = match item.get("arguments") {
                Some(args) => args.clone(),
                None if parameters_too => item.get("parameters")?.clone(),
                None => return None,
            };
            Some(call_block(id_of(item), name, args))
        })
        .collect()
}

/// A call in OpenAI's format; arguments that are not JSON become
/// `{"raw": "<text>"}`, as in Python.
fn function_call(raw: &Value, raw_key: &str) -> Option<ContentBlock> {
    let function = raw.get("function")?.as_object()?;
    let name = function.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
    let args = match function.get("arguments") {
        Some(Value::String(text)) => {
            serde_json::from_str(text).unwrap_or_else(|_| json!({ raw_key: text }))
        }
        Some(other) => other.clone(),
        None => json!({}),
    };
    Some(call_block(id_of(raw), name, args))
}

/// Python's `_extract_tool_calls_from_content`, used while streaming.
fn calls_in_text(content: &str) -> Vec<ContentBlock> {
    let looks_like_json = (content.starts_with('{') && content.ends_with('}'))
        || (content.starts_with('[') && content.ends_with(']'));
    if !looks_like_json {
        return Vec::new();
    }
    let Ok(parsed) = langchain_core::output_parsers::loads_strict(content) else {
        return Vec::new();
    };
    match &parsed {
        Value::Object(object) => {
            if let Some(calls) = object.get("tool_calls") {
                return direct_calls(calls.as_array().map_or(&[], Vec::as_slice), false);
            }
            if let Some(Value::Object(result)) = object.get("result")
                && let Some(calls) = result.get("tool_calls")
            {
                return direct_calls(calls.as_array().map_or(&[], Vec::as_slice), false);
            }
            if object.contains_key("name")
                && (object.contains_key("arguments") || object.contains_key("parameters"))
            {
                return direct_calls(std::slice::from_ref(&parsed), true);
            }
            if object.get("function").is_some_and(Value::is_object)
                && parsed.pointer("/function/name").and_then(Value::as_str).is_some()
            {
                return function_call(&parsed, "raw_args").into_iter().collect();
            }
            Vec::new()
        }
        Value::Array(items) => items
            .iter()
            .filter_map(|item| {
                if item.get("name").is_some()
                    && (item.get("arguments").is_some() || item.get("parameters").is_some())
                {
                    direct_calls(std::slice::from_ref(item), true).pop()
                } else if item.pointer("/function/name").and_then(Value::as_str).is_some() {
                    function_call(item, "raw_args")
                } else {
                    None
                }
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn usage_of(usage: Option<&Value>) -> Option<Usage> {
    let usage = usage?.as_object().filter(|u| !u.is_empty())?;
    let count = |name: &str| usage.get(name).and_then(Value::as_u64).unwrap_or(0);
    Some(Usage::new(count("prompt_tokens"), count("completion_tokens")))
}

fn thinking_block(reasoning: &str) -> ContentBlock {
    ContentBlock::Provider {
        provider: PROVIDER.into(),
        data: json!({"type": "thinking", "thinking": reasoning}),
    }
}

impl ChatCloudflareWorkersAI {
    /// Python's `_create_chat_result`.
    fn parse_reply(&self, reply: Value, routed_model: Option<&str>) -> Result<AiMessage> {
        let mut reply = reply;
        if reply.get("success").and_then(Value::as_bool) == Some(false)
            || reply.get("result").is_some_and(Value::is_null)
        {
            return crate::common::envelope_result(PROVIDER, reply)
                .and_then(|_| Err(Error::Parse("the Workers AI reply has no result".into())));
        }
        let result = match reply.get_mut("result") {
            Some(result) => result.take(),
            None => reply,
        };
        let empty = Map::new();
        let first_choice = result.pointer("/choices/0");
        let (content, message_data, finish_reason) = match first_choice {
            Some(choice) => {
                let message = choice.get("message").and_then(Value::as_object).unwrap_or(&empty);
                (
                    normalize_content(message.get("content")),
                    message,
                    choice.get("finish_reason").and_then(Value::as_str),
                )
            }
            None => (normalize_content(result.get("response")), &empty, None),
        };
        let usage = usage_of(result.get("usage"));

        let mut calls = Vec::new();
        if let Some(raw) =
            message_data.get("tool_calls").and_then(Value::as_array).filter(|c| !c.is_empty())
        {
            for raw in raw {
                if raw.get("function").is_some() {
                    calls.extend(function_call(raw, "raw"));
                } else {
                    calls.extend(direct_calls(std::slice::from_ref(raw), false));
                }
            }
        } else if let Some(raw) = result.get("tool_calls") {
            calls = direct_calls(raw.as_array().map_or(&[], Vec::as_slice), false);
        } else if (content.starts_with('{') || content.starts_with('['))
            && let Ok(parsed) = langchain_core::output_parsers::loads_strict(&content)
        {
            match &parsed {
                Value::Object(object) => {
                    if object.contains_key("name") && object.contains_key("arguments") {
                        calls = direct_calls(std::slice::from_ref(&parsed), false);
                    } else if let Some(nested) = parsed.pointer("/result/tool_calls") {
                        calls = direct_calls(nested.as_array().map_or(&[], Vec::as_slice), false);
                    }
                }
                Value::Array(items) => calls = direct_calls(items, false),
                _ => {}
            }
        }

        let reasoning = ["reasoning_content", "reasoning"]
            .iter()
            .filter_map(|key| message_data.get(*key).and_then(Value::as_str))
            .find(|text| !text.is_empty());

        let mut blocks = Vec::new();
        match (calls.is_empty(), reasoning) {
            (false, Some(reasoning)) => {
                blocks.push(thinking_block(reasoning));
                if !content.is_empty() {
                    blocks.push(ContentBlock::text(content));
                }
            }
            (false, None) => {}
            (true, Some(reasoning)) => {
                blocks.push(thinking_block(reasoning));
                if !content.is_empty() {
                    blocks.push(ContentBlock::text(content));
                }
            }
            (true, None) => blocks.push(ContentBlock::text(content)),
        }
        let has_calls = !calls.is_empty();
        blocks.extend(calls);
        let stop_reason = if has_calls {
            StopReason::ToolUse
        } else if finish_reason == Some("length") {
            StopReason::MaxTokens
        } else {
            StopReason::EndTurn
        };
        let reported = result.get("model").and_then(Value::as_str);
        let model = routed_model
            .filter(|m| !m.is_empty() && *m != self.model)
            .map(str::to_owned)
            .or_else(|| self.reply_model(reported));
        Ok(AiMessage {
            content: blocks,
            id: result.get("id").and_then(Value::as_str).map(str::to_owned),
            model,
            stop_reason: Some(stop_reason),
            usage,
            name: None,
            ..AiMessage::default()
        })
    }
}

/// Python's `_apply_forced_tool_call`: a JSON answer to a forced tool call
/// that the model family cannot force becomes that call.
fn apply_forced_tool_call(message: &mut AiMessage, tool: Option<&str>) {
    let Some(tool) = tool else { return };
    if message.tool_calls().next().is_some()
        || message.content.iter().any(|b| !matches!(b, ContentBlock::Text { .. }))
    {
        return;
    }
    let text = message.text();
    let mut text = text.trim();
    if text.starts_with("```") {
        text = text.split_once('\n').map_or("", |(_, rest)| rest);
        text = text.rsplit_once("```").map_or(text, |(body, _)| body).trim();
    }
    let Ok(mut args) = langchain_core::output_parsers::loads_strict(text) else { return };
    if let Value::Array(items) = &mut args
        && items.len() == 1
    {
        args = items.remove(0);
    }
    if !args.is_object() {
        return;
    }
    message.content = vec![ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: format!("call_{}", uuid4()),
        name: tool.to_owned(),
        args,
    })];
    message.stop_reason = Some(StopReason::ToolUse);
}

/// The string of `ChatCloudflareWorkersAI._get_llm_string`. The class is not
/// serializable and has no `_identifying_params`, so it names only the class
/// and the call's arguments: models with other names share it, as in Python.
fn python_llm_string(
    model: &ChatCloudflareWorkersAI,
    call: &ChatRequest,
    settings: &ChatRequest,
) -> Option<String> {
    // Fields the model does not read.
    let unsupported = |request: &ChatRequest| {
        request.logprobs.is_some()
            || request.top_logprobs.is_some()
            || request.reasoning_effort.is_some()
            || request.parallel_tool_calls.is_some()
            || request.strict.is_some()
            || request.json_mode
            || !request.tool_extras.is_empty()
    };
    if unsupported(call)
        || unsupported(settings)
        || (call.tools.is_empty() && call.tool_choice.is_some())
    {
        return None;
    }
    let mut kwargs = call.provider_options.clone();
    if let Some(max_tokens) = call.max_tokens {
        kwargs.insert("max_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = call.temperature {
        kwargs.insert("temperature".into(), python_float(temperature));
    }
    if let Some(schema) = &call.output_schema {
        // Otherwise Python puts the schema in the messages, before the
        // cache's prompt is made, and not in the arguments. With tools,
        // Python does not bind it this way.
        if model.behavior.json_schema_mode != JsonSchemaMode::JsonSchemaRf || !call.tools.is_empty()
        {
            return None;
        }
        let max_tokens = settings.max_tokens.or(model.max_tokens);
        if max_tokens.is_none() && model.behavior.reasoning {
            kwargs.entry("max_tokens").or_insert(REASONING_STRUCTURED_OUTPUT_MIN_MAX_TOKENS.into());
        }
        let format = json!({"type": "json_schema", "json_schema": schema.schema});
        kwargs.insert("response_format".into(), format);
    }
    if !call.tools.is_empty() {
        kwargs.insert("tools".into(), call.tools.iter().map(tool_json).collect());
        if let Some(choice) = &call.tool_choice {
            kwargs.insert("tool_choice".into(), tool_choice(choice));
        }
    }
    let mut params = Map::new();
    params.insert("_type".into(), "cloudflare-workers-ai-chat".into());
    Some(params_llm_string(params, kwargs, &call.stop))
}

#[async_trait]
impl ChatModel for ChatCloudflareWorkersAI {
    /// Python's string names no model and no setting of it, so a cache
    /// answers for every `ChatCloudflareWorkersAI`, as in Python.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        python_llm_string(self, call, settings)
    }

    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    /// GPT-OSS models are constrained by a `json_schema` response format;
    /// other models are asked for JSON and shown the schema.
    fn supports_native_structured_output(&self) -> bool {
        self.behavior.json_schema_mode == JsonSchemaMode::JsonSchemaRf
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let (body, forced_tool) = self.body(request, false)?;
        let bytes = serde_json::to_vec(&body)
            .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
        let reply = self
            .http
            .send_raw("POST", &self.path(), Some(("application/json", bytes.into())))
            .await?;
        let routed = if self.model.to_lowercase() == AUTO_ROUTER_MODEL {
            reply.header("cf-aig-routed-model").map(str::to_owned)
        } else {
            None
        };
        let json: Value = serde_json::from_slice(&reply.body)
            .map_err(|e| Error::Parse(format!("unexpected {PROVIDER} response: {e}")))?;
        let mut message = self.parse_reply(json, routed.as_deref())?;
        apply_forced_tool_call(&mut message, forced_tool.as_deref());
        Ok(message)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let (body, _) = self.body(request, true)?;
        let bytes = self.http.post_stream(&self.path(), &body).await?;
        let events = decode_sse(bytes, self.http.max_response_bytes()).boxed();
        let decoder = StreamDecoder {
            model: self.reply_model(None),
            model_sent: false,
            accumulated: String::new(),
            calls_detected: false,
            next_index: 1,
            done: false,
            sent_usage: Usage::default(),
        };
        Ok(chunk_stream(events, decoder))
    }
}

/// Python's streaming loop over `choices`, `streamed_data` and `response`
/// events.
struct StreamDecoder {
    model: Option<String>,
    model_sent: bool,
    accumulated: String,
    calls_detected: bool,
    next_index: u32,
    done: bool,
    /// The sum of the usage sent so far: chunk usage is summed, so a count
    /// the server repeats is sent once.
    sent_usage: Usage,
}

impl StreamDecoder {
    /// The part of a reported (cumulative) usage not sent yet, `None` when
    /// nothing is new.
    fn usage_increment(&mut self, reported: Option<Usage>) -> Option<Usage> {
        let reported = reported?;
        let sent = &self.sent_usage;
        let increment = Usage::new(
            reported.input_tokens.saturating_sub(sent.input_tokens),
            reported.output_tokens.saturating_sub(sent.output_tokens),
        );
        if increment.input_tokens == 0 && increment.output_tokens == 0 && sent.total_tokens > 0 {
            return None;
        }
        self.sent_usage.accumulate(&increment);
        Some(increment)
    }

    fn calls(&mut self, chunk: &mut AiMessageChunk, calls: Vec<ContentBlock>) {
        for block in calls {
            chunk.deltas.push(ContentDelta::Block { index: self.next_index, block });
            self.next_index = self.next_index.saturating_add(1);
        }
    }

    /// One `{"response", "tool_calls"?, "usage"?}` item.
    fn response_item(&mut self, chunk: &mut AiMessageChunk, item: &Value, explicit: bool) {
        let text = normalize_content(item.get("response"));
        self.accumulated.push_str(&text);
        let mut calls = Vec::new();
        if !self.calls_detected {
            if explicit && let Some(raw) = item.get("tool_calls") {
                calls = direct_calls(raw.as_array().map_or(&[], Vec::as_slice), false);
                self.calls_detected = true;
            } else {
                calls = calls_in_text(&self.accumulated);
                self.calls_detected = !calls.is_empty();
            }
        }
        if calls.is_empty() {
            if !self.calls_detected && !text.is_empty() {
                chunk.deltas.push(ContentDelta::Text { index: 0, text });
            }
        } else {
            self.calls(chunk, calls);
        }
        if let Some(usage) = self.usage_increment(usage_of(item.get("usage"))) {
            chunk.usage = Some(usage);
        }
    }
}

impl ChunkDecoder for StreamDecoder {
    type Event = SseEvent;

    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let data = event.data.trim();
        if data.is_empty() {
            return Ok(None);
        }
        if data == "[DONE]" {
            self.done = true;
            return Ok(None);
        }
        let Ok(value) = serde_json::from_str::<Value>(data) else {
            return Ok(None);
        };
        let mut chunk = AiMessageChunk::default();
        if value.get("choices").is_some() {
            let reported = value.get("model").and_then(Value::as_str).filter(|m| !is_route(m));
            if let Some(model) = reported {
                chunk.model = Some(model.to_owned());
            }
            if let Some(choice) = value.pointer("/choices/0") {
                let delta =
                    choice.get("delta").filter(|d| !d.is_null()).or_else(|| choice.get("message"));
                let text = normalize_content(delta.and_then(|d| d.get("content")));
                if !text.is_empty() {
                    chunk.deltas.push(ContentDelta::Text { index: 0, text });
                }
            }
            chunk.usage = self.usage_increment(usage_of(value.get("usage")));
        } else if let Some(items) = value.get("streamed_data").and_then(Value::as_array) {
            for item in items {
                self.response_item(&mut chunk, item, false);
            }
        } else if value.get("response").is_some() {
            self.response_item(&mut chunk, &value, true);
        } else {
            return Ok(None);
        }
        if !self.model_sent && chunk.model.is_none() {
            chunk.model.clone_from(&self.model);
        }
        self.model_sent = true;
        if chunk.deltas.iter().any(|d| matches!(d, ContentDelta::Block { .. })) {
            chunk.stop_reason = Some(StopReason::ToolUse);
        }
        let useful = !chunk.deltas.is_empty() || chunk.usage.is_some() || chunk.model.is_some();
        Ok(useful.then_some(chunk))
    }

    fn is_done(&self) -> bool {
        self.done
    }

    /// Python reads until the connection closes, `[DONE]` or not.
    fn may_end(&self) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn picks_model_families_in_order() {
        assert!(model_behavior("@cf/zai-org/glm-5.3").unsupported_params.is_empty());
        assert_eq!(model_behavior("@cf/zai-org/glm-4.7-flash").unsupported_params.len(), 2);
        assert!(model_behavior("@cf/meta/llama-3.1-8b-instruct").embed_tool_calls_in_content);
        assert!(!model_behavior("dynamic/llama").embed_tool_calls_in_content);
        assert_eq!(
            model_behavior("@cf/openai/gpt-oss-20b").json_schema_mode,
            JsonSchemaMode::JsonSchemaRf
        );
        assert!(model_behavior("@cf/mistralai/mistral-small").guided_json);
    }

    #[test]
    fn finds_tool_calls_in_text() {
        let calls = calls_in_text(r#"{"name": "f", "parameters": {"a": 1}}"#);
        assert!(
            matches!(&calls[..], [ContentBlock::ToolCall(c)] if c.name == "f" && c.args == json!({"a": 1}))
        );
        let calls = calls_in_text(r#"[{"function": {"name": "g", "arguments": "{\"b\": 2}"}}]"#);
        assert!(
            matches!(&calls[..], [ContentBlock::ToolCall(c)] if c.name == "g" && c.args == json!({"b": 2}))
        );
        assert!(calls_in_text("{\"name\": \"f\"").is_empty());
        assert!(calls_in_text("hello").is_empty());
    }

    #[test]
    fn forced_tool_call_reads_fenced_json() {
        let mut message = AiMessage::new("```json\n{\"x\": 1}\n```");
        apply_forced_tool_call(&mut message, Some("answer"));
        let call = message.tool_calls().next().unwrap();
        assert_eq!((call.name.as_str(), &call.args), ("answer", &json!({"x": 1})));
        let mut prose = AiMessage::new("no json");
        apply_forced_tool_call(&mut prose, Some("answer"));
        assert_eq!(prose.text(), "no json");
    }
}
