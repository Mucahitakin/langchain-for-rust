//! Databricks Model Serving, `databricks_langchain.ChatDatabricks`.
//!
//! Requests go where `DatabricksOpenAI` sends them: `{host}/serving-endpoints`,
//! or `{host}/ai-gateway/mlflow/v1` (`use_ai_gateway`) or
//! `{host}/ai-gateway/openai/v1` (`use_ai_gateway_native_api`), with the
//! endpoint name as `model`, as Chat Completions or, with
//! `use_responses_api`, the Responses API.
//!
//! Authentication is the Databricks SDK's default chain
//! ([`DatabricksAuth::from_config`] of [`DatabricksConfig::from_env`]): a
//! personal access token, a user name and password, the metadata service,
//! an OAuth service principal, OIDC ID tokens of the environment or a file
//! (token exchange), an Azure service principal, the browser login
//! (`auth_type = "external-browser"`), `databricks auth token`, Google
//! credentials and the model serving environment.
//!
//! Claude endpoints reply with `thinking_blocks`, which become reasoning
//! blocks (`_from_thinking_blocks`) and are sent back as Databricks takes
//! them (`_to_gateway_content_blocks`). `provider_options["databricks"]`
//! holds the call's keyword arguments: `custom_inputs` (sent in the body,
//! as the OpenAI client sends `extra_body`), `stream_usage`, and request
//! fields. A reply's `custom_outputs` is put in
//! `additional_kwargs["custom_outputs"]` (Python sets it as an attribute of
//! the message).

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice, ToolChoice,
    params_llm_string,
};
use langchain_core::messages::{
    AiMessageChunk, ContentDelta, InputTokenDetails, OutputTokenDetails, ReasoningContent,
    ToolCall, Usage,
};
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, ContentBlock, Error, Message, Result,
    SecretString,
};
use langchain_http::{
    ChunkDecoder, HttpClient, HttpConfig, SseEvent, chunk_stream, decode_sse, stream_error,
};
use serde_json::{Map, Value, json};

use super::databricks_auth::normalize_host;
pub use super::databricks_auth::{
    AZURE_LOGIN_APP_ID, AzureServicePrincipal, DatabricksAuth, DatabricksConfig, GoogleAuth,
    LocalToken, OAuthToken, SessionCredentials,
};

const PROVIDER: &str = "databricks";

/// Where requests go (`_resolve_base_url`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Route {
    /// `{host}/serving-endpoints`.
    #[default]
    ServingEndpoints,
    /// `use_ai_gateway`: `{host}/ai-gateway/mlflow/v1`.
    AiGateway,
    /// `use_ai_gateway_native_api`: `{host}/ai-gateway/openai/v1`.
    AiGatewayNative,
}

impl Route {
    fn base(self, host: &str) -> String {
        let suffix = match self {
            Self::ServingEndpoints => "/serving-endpoints",
            Self::AiGateway => "/ai-gateway/mlflow/v1",
            Self::AiGatewayNative => "/ai-gateway/openai/v1",
        };
        format!("{host}{suffix}")
    }
}

/// A Databricks Model Serving endpoint, such as
/// `databricks-claude-sonnet-4-5` or `databricks-meta-llama-3-3-70b-instruct`.
#[derive(Clone)]
pub struct ChatDatabricks {
    http: HttpClient,
    endpoint: String,
    temperature: Option<f32>,
    n: u32,
    stop: Option<Vec<String>>,
    max_tokens: Option<u32>,
    extra_params: Map<String, Value>,
    stream_usage: bool,
    use_responses_api: bool,
}

impl std::fmt::Debug for ChatDatabricks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatDatabricks").field("endpoint", &self.endpoint).finish_non_exhaustive()
    }
}

/// The workspace URL and token of the environment (`pat` auth only).
pub fn workspace_from_env() -> Result<(String, SecretString)> {
    let config = DatabricksConfig::from_env();
    match (config.host, config.token) {
        (Some(host), Some(token)) => Ok((host, SecretString::new(token))),
        _ => Err(Error::Config(
            "default auth: cannot configure default credentials: set DATABRICKS_HOST and \
             DATABRICKS_TOKEN, or a profile in ~/.databrickscfg"
                .into(),
        )),
    }
}

impl ChatDatabricks {
    /// The endpoint of the workspace in the environment, with the SDK's
    /// default authentication ([`DatabricksAuth::from_config`]).
    pub async fn from_env(endpoint: impl Into<String>) -> Result<Self> {
        let config = DatabricksConfig::from_env();
        let auth = DatabricksAuth::from_config(&config).await?;
        let host = config
            .host
            .clone()
            .or_else(|| auth.discovered_host().map(normalize_host))
            .unwrap_or_default();
        Self::with_auth(endpoint, &host, auth, Route::ServingEndpoints, None)
    }

    /// The endpoint of the workspace at `host`, with a token.
    pub fn new(endpoint: impl Into<String>, host: &str, token: &SecretString) -> Result<Self> {
        Self::with_auth(
            endpoint,
            &normalize_host(host),
            DatabricksAuth::Pat(token.clone()),
            Route::ServingEndpoints,
            None,
        )
    }

    /// The endpoint at `host` through `route`, authenticated by `auth`.
    /// `config` replaces the base URL (Python's `base_url`) and limits.
    pub fn with_auth(
        endpoint: impl Into<String>,
        host: &str,
        auth: DatabricksAuth,
        route: Route,
        config: Option<HttpConfig>,
    ) -> Result<Self> {
        let config = config.unwrap_or_else(|| HttpConfig::new(route.base(host)));
        let http = HttpClient::new(PROVIDER, config)?.with_signer(Arc::new(auth));
        Ok(Self {
            http,
            endpoint: endpoint.into(),
            temperature: None,
            n: 1,
            stop: None,
            max_tokens: None,
            extra_params: Map::new(),
            stream_usage: true,
            use_responses_api: false,
        })
    }

    /// The endpoint with `config.base_url` as the serving endpoints URL.
    pub fn with_config(
        endpoint: impl Into<String>,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Self::with_auth(
            endpoint,
            "",
            DatabricksAuth::Pat(token.clone()),
            Route::default(),
            Some(config),
        )
    }

    /// `temperature`.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// `n`.
    #[must_use]
    pub fn with_n(mut self, n: u32) -> Self {
        self.n = n;
        self
    }

    /// `stop`.
    #[must_use]
    pub fn with_stop(mut self, stop: Vec<String>) -> Self {
        self.stop = Some(stop);
        self
    }

    /// `max_tokens`.
    #[must_use]
    pub fn with_max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// `extra_params`: fields of every request body.
    #[must_use]
    pub fn with_extra_params(mut self, params: Map<String, Value>) -> Self {
        self.extra_params = params;
        self
    }

    /// `stream_usage` (default true): a final chunk with the usage.
    #[must_use]
    pub fn with_stream_usage(mut self, stream_usage: bool) -> Self {
        self.stream_usage = stream_usage;
        self
    }

    /// `use_responses_api`.
    #[must_use]
    pub fn with_responses_api(mut self, use_responses_api: bool) -> Self {
        self.use_responses_api = use_responses_api;
        self
    }

    fn is_claude(&self) -> bool {
        self.endpoint.to_lowercase().contains("claude")
    }

    /// `bind_tools` and the call's keyword arguments.
    fn kwargs(&self, request: &ChatRequest) -> Result<(Map<String, Value>, Option<Value>, bool)> {
        let mut kwargs = match request.provider_options.get(PROVIDER) {
            Some(Value::Object(options)) => options.clone(),
            Some(Value::Null) | None => Map::new(),
            Some(_) => {
                return Err(Error::InvalidInput(format!(
                    "provider_options[{PROVIDER:?}] must be an object"
                )));
            }
        };
        let custom_inputs = kwargs.shift_remove("custom_inputs").filter(|v| !v.is_null());
        let stream_usage = match kwargs.shift_remove("stream_usage") {
            Some(Value::Bool(b)) => b,
            _ => self.stream_usage,
        };
        if let Some(max) = request.max_tokens {
            kwargs.insert("max_tokens".into(), max.into());
        }
        if let Some(t) = request.temperature {
            kwargs.insert("temperature".into(), f32_value(t));
        }
        if !request.tools.is_empty() {
            let tools: Vec<Value> = request
                .tools
                .iter()
                .map(|t| {
                    json!({"type": "function", "function": {
                        "name": t.name, "description": t.description, "parameters": t.parameters,
                    }})
                })
                .collect();
            if let Some(choice) = &request.tool_choice {
                let choice = match choice {
                    ToolChoice::Auto => json!("auto"),
                    ToolChoice::None => json!("none"),
                    ToolChoice::Required | ToolChoice::Any => json!("required"),
                    // A tool name becomes `{"type": "function", ...}` without
                    // the check Python makes of dict choices.
                    ToolChoice::Tool(name) => {
                        json!({"type": "function", "function": {"name": name}})
                    }
                    other => {
                        return Err(Error::InvalidInput(format!(
                            "Unrecognized tool_choice type. Expected str, bool or dict. \
                             Received: {other:?}"
                        )));
                    }
                };
                kwargs.insert("tool_choice".into(), choice);
            }
            kwargs.insert("tools".into(), Value::Array(tools));
        }
        if request.json_mode {
            kwargs.insert("response_format".into(), json!({"type": "json_object"}));
        } else if let Some(schema) = &request.output_schema {
            // `convert_to_openai_function(schema, strict=True)`, whose
            // parameters have no title or description.
            let mut parameters = schema.schema.clone();
            if let Value::Object(parameters) = &mut parameters {
                parameters.shift_remove("title");
                parameters.shift_remove("description");
            }
            langchain_core::language_models::set_additional_properties_false(&mut parameters);
            let mut format = Map::new();
            format.insert("name".into(), schema.name.clone().into());
            if let Some(description) = request.output_schema_description.clone().or_else(|| {
                schema.schema.get("description").and_then(Value::as_str).map(str::to_owned)
            }) {
                format.insert("description".into(), description.into());
            }
            format.insert("strict".into(), true.into());
            format.insert("schema".into(), parameters);
            kwargs.insert(
                "response_format".into(),
                json!({"type": "json_schema", "json_schema": format}),
            );
        }
        Ok((kwargs, custom_inputs, stream_usage))
    }

    /// `_get_llm_string`. The class is not serializable; its `stop` is lost
    /// to the call's, also when the call has none.
    fn python_llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        // Fields `ChatDatabricks` has no argument for.
        let unsupported = |request: &ChatRequest| {
            request.logprobs.is_some()
                || request.top_logprobs.is_some()
                || request.reasoning_effort.is_some()
                || request.parallel_tool_calls.is_some()
                || request.strict.is_some()
                || !request.tool_extras.is_empty()
        };
        let given = |request: &ChatRequest| {
            request.provider_options.get(PROVIDER).filter(|options| !options.is_null()).cloned()
        };
        if unsupported(call)
            || unsupported(settings)
            || given(settings).is_some()
            || (call.tools.is_empty() && call.tool_choice.is_some())
            // Python binds an agent's schema another way.
            || (!call.tools.is_empty() && call.output_schema.is_some())
        {
            return None;
        }
        let (mut kwargs, _, _) = self.kwargs(call).ok()?;
        if let Some(Value::Object(options)) = given(call) {
            for key in ["custom_inputs", "stream_usage"] {
                if let Some(value) = options.get(key) {
                    kwargs.insert(key.into(), value.clone());
                }
            }
        }
        let mut params = Map::new();
        params.insert("model".into(), self.endpoint.as_str().into());
        if let Some(temperature) = self.temperature.or(settings.temperature) {
            params.insert("temperature".into(), f32_value(temperature));
        }
        params.insert("n".into(), self.n.into());
        if let Some(max_tokens) = self.max_tokens.or(settings.max_tokens) {
            params.insert("max_tokens".into(), max_tokens.into());
        }
        params.insert("extra_params".into(), Value::Object(self.extra_params.clone()));
        params.insert("_type".into(), "chat-databricks".into());
        Some(params_llm_string(params, kwargs, &call.stop))
    }

    /// `_prepare_inputs`.
    fn prepare(&self, request: &ChatRequest, stream: bool) -> Result<(Value, bool)> {
        let (kwargs, custom_inputs, stream_usage) = self.kwargs(request)?;
        let mut data = Map::new();
        data.insert("model".into(), self.endpoint.clone().into());
        data.insert("stream".into(), stream.into());
        data.extend(self.extra_params.clone());
        data.extend(kwargs);
        if let Some(inputs) = custom_inputs {
            data.insert("extra_body".into(), json!({"custom_inputs": inputs}));
        }
        if self.use_responses_api {
            data.insert("input".into(), Value::Array(messages_to_responses(&request.messages)?));
            if let Some(t) = self.temperature {
                data.insert("temperature".into(), f32_value(t));
            }
            if let Some(Value::Array(tools)) = data.get_mut("tools") {
                for tool in tools.iter_mut() {
                    if let Some(function) = tool.get("function").cloned() {
                        *tool = json!({
                            "type": "function",
                            "name": function.get("name").cloned().unwrap_or(Value::Null),
                            "description": function.get("description").cloned().unwrap_or_else(|| "".into()),
                            "parameters": function.get("parameters").cloned().unwrap_or_else(|| json!({})),
                        });
                    }
                }
            }
        } else {
            let claude = self.is_claude();
            let mut messages = Vec::new();
            for message in &request.messages {
                let mut dict = message_to_dict(message)?;
                if claude {
                    to_gateway_content_blocks(&mut dict);
                }
                messages.push(dict);
            }
            data.insert("messages".into(), Value::Array(messages));
            if let Some(t) = self.temperature {
                data.insert("temperature".into(), f32_value(t));
            }
            let stop =
                self.stop.clone().filter(|s| !s.is_empty()).unwrap_or_else(|| request.stop.clone());
            if !stop.is_empty() {
                data.insert("stop".into(), json!(stop));
            }
            if let Some(max) = self.max_tokens {
                data.insert("max_tokens".into(), max.into());
            }
            if self.n != 1 {
                data.insert("n".into(), self.n.into());
            }
        }
        // The OpenAI client merges `extra_body` into the JSON body.
        if let Some(Value::Object(extra)) = data.shift_remove("extra_body") {
            data.extend(extra);
        }
        Ok((Value::Object(data), stream_usage))
    }

    fn path(&self) -> &'static str {
        if self.use_responses_api { "/responses" } else { "/chat/completions" }
    }
}

/// A float as JSON, keeping its decimal form.
fn f32_value(value: f32) -> Value {
    value.to_string().parse::<f64>().map_or(Value::Null, Value::from)
}

/// `json.dumps` of the arguments.
fn dumps(value: &Value) -> String {
    langchain_core::messages::python_json_dumps(value)
}

/// A content block as the OpenAI-style dict a Python caller would give.
fn user_block(block: &ContentBlock) -> Result<Value> {
    Ok(match block {
        ContentBlock::Text { text, .. } => json!({"type": "text", "text": text}),
        ContentBlock::NonStandard { value, .. } => value.clone(),
        ContentBlock::Image(data) => {
            let url = match (&data.base64, &data.url) {
                (Some(b64), _) => format!(
                    "data:{};base64,{b64}",
                    data.mime_type.as_deref().unwrap_or("image/jpeg")
                ),
                (None, Some(url)) => url.clone(),
                _ => {
                    return Err(Error::InvalidInput(
                        "image blocks need a URL or base64 data".into(),
                    ));
                }
            };
            json!({"type": "image_url", "image_url": {"url": url}})
        }
        other => serde_json::to_value(other).map_err(|e| Error::InvalidInput(e.to_string()))?,
    })
}

fn content_value(blocks: &[ContentBlock]) -> Result<Value> {
    match blocks {
        // No blocks is the empty list (`Message::human("")` is one empty text
        // block, the empty string).
        [] => Ok(Value::Array(Vec::new())),
        [ContentBlock::Text { text, annotations, extras, .. }]
            if annotations.is_empty() && extras.is_empty() =>
        {
            Ok(Value::String(text.clone()))
        }
        blocks => Ok(Value::Array(blocks.iter().map(user_block).collect::<Result<_>>()?)),
    }
}

/// The content of an AI message, as Databricks gave it.
fn ai_content(blocks: &[ContentBlock]) -> Result<Value> {
    let kept: Vec<&ContentBlock> = blocks
        .iter()
        .filter(|b| !matches!(b, ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. }))
        .collect();
    match kept.as_slice() {
        [] => Ok(Value::String(String::new())),
        [ContentBlock::Text { text, annotations, extras, .. }]
            if annotations.is_empty() && extras.is_empty() =>
        {
            Ok(Value::String(text.clone()))
        }
        kept => {
            let mut out = Vec::new();
            for block in kept {
                out.push(match block {
                    ContentBlock::Reasoning(r) => {
                        let mut summary = json!({"type": "summary_text", "text": r.reasoning});
                        if let Some(signature) = r.extras.get("signature") {
                            summary["signature"] = signature.clone();
                        }
                        json!({"type": "reasoning", "summary": [summary]})
                    }
                    other => user_block(other)?,
                });
            }
            Ok(Value::Array(out))
        }
    }
}

/// `_convert_message_to_dict`.
fn message_to_dict(message: &Message) -> Result<Value> {
    Ok(match message {
        Message::System { content, content_blocks, .. } => {
            // `message.content` as it is: a list (`[]` included) stays one.
            let content = if message.is_list_content() {
                Value::Array(content_blocks.iter().map(user_block).collect::<Result<_>>()?)
            } else {
                Value::String(content.clone())
            };
            json!({"content": content, "role": "system"})
        }
        Message::Human { content, .. } => {
            json!({"content": content_value(content)?, "role": "user"})
        }
        Message::Ai(ai) => {
            let mut content = ai_content(&ai.content)?;
            let mut calls: Vec<Value> = ai
                .tool_calls()
                .map(|c| {
                    json!({"type": "function", "id": c.id, "function": {
                        "name": c.name, "arguments": dumps(&c.args)}})
                })
                .collect();
            for block in &ai.content {
                if let ContentBlock::InvalidToolCall { id, name, args, .. } = block {
                    calls.push(json!({"type": "function", "id": id, "function": {
                        "name": name, "arguments": args}}));
                }
            }
            let mut dict = json!({"role": "assistant"});
            if calls.is_empty() {
                if let Some(Value::Array(raw)) = ai.additional_kwargs.get("tool_calls") {
                    let kept: Vec<Value> = raw
                        .iter()
                        .map(|c| {
                            let mut out = Map::new();
                            for key in ["id", "type", "function", "thoughtSignature"] {
                                if let Some(v) = c.get(key) {
                                    out.insert(key.into(), v.clone());
                                }
                            }
                            Value::Object(out)
                        })
                        .collect();
                    if !kept.is_empty() {
                        dict["tool_calls"] = Value::Array(kept);
                    }
                }
            } else {
                if content == json!("") {
                    content = Value::Null;
                }
                dict["tool_calls"] = Value::Array(calls);
            }
            dict["content"] = content;
            dict
        }
        Message::Tool(tool) => {
            // `message.content` as it is (a list, `[]` included, stays one),
            // text blocks narrowed to `type` and `text`.
            let content = if tool.is_multimodal() {
                Value::Array(
                    tool.content_blocks
                        .iter()
                        .map(user_block)
                        .map(|item| {
                            let item = item?;
                            Ok(match (&item.get("type"), item.get("text")) {
                                (Some(Value::String(t)), Some(Value::String(text)))
                                    if t == "text" =>
                                {
                                    json!({"type": "text", "text": text})
                                }
                                _ => item,
                            })
                        })
                        .collect::<Result<_>>()?,
                )
            } else {
                Value::String(tool.content.clone())
            };
            json!({"content": content, "role": "tool", "tool_call_id": tool.tool_call_id})
        }
        Message::Remove(_) => {
            return Err(Error::InvalidInput("Got unknown message type: RemoveMessage".into()));
        }
    })
}

/// `_to_gateway_content_blocks`: an assistant turn's blocks without
/// stream indexes or empty strings.
fn to_gateway_content_blocks(dict: &mut Value) {
    if dict.get("role").and_then(Value::as_str) != Some("assistant") {
        return;
    }
    let Some(Value::Array(content)) = dict.get("content").cloned() else { return };
    let mut blocks = Vec::new();
    for block in content {
        match block {
            Value::String(s) => {
                if !s.is_empty() {
                    blocks.push(json!({"type": "text", "text": s}));
                }
            }
            Value::Object(mut object)
                if matches!(
                    object.get("type").and_then(Value::as_str),
                    Some("text" | "reasoning")
                ) =>
            {
                object.shift_remove("index");
                if let Some(Value::Array(summary)) = object.get_mut("summary") {
                    for part in summary.iter_mut() {
                        if let Value::Object(part) = part {
                            part.shift_remove("index");
                        }
                    }
                }
                blocks.push(Value::Object(object));
            }
            other => blocks.push(other),
        }
    }
    dict["content"] = Value::Array(blocks);
}

/// `_convert_lc_messages_to_responses_api`.
fn messages_to_responses(messages: &[Message]) -> Result<Vec<Value>> {
    const MAX_ID: usize = 64;
    let truncate = |s: &str| s.chars().take(MAX_ID).collect::<String>();
    let msg_id = |id: Option<&str>| -> Value {
        match id.filter(|i| !i.is_empty()) {
            None => id.map_or(Value::Null, |i| i.into()),
            Some(id) if id.starts_with("msg_") => truncate(id).into(),
            Some(id) => truncate(&format!("msg_{id}")).into(),
        }
    };
    let mut out = Vec::new();
    for message in messages {
        let mut cc = message_to_dict(message)?;
        if let Value::Object(object) = &mut cc {
            object.shift_remove("name");
        }
        match cc.get("role").and_then(Value::as_str).unwrap_or_default() {
            "assistant" => {
                let Message::Ai(ai) = message else { continue };
                let id = msg_id(ai.id.as_deref());
                match cc.get("content") {
                    Some(Value::Array(blocks)) => {
                        for block in blocks {
                            let Some(kind) = block.get("type").and_then(Value::as_str) else {
                                continue;
                            };
                            match kind {
                                "text" | "output_text" => out.push(json!({
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": block.get("text"),
                                                 "annotations": block.get("annotations").filter(|a| !a.is_null()).cloned().unwrap_or_else(|| json!([]))}],
                                    "role": "assistant",
                                    "id": id,
                                })),
                                "refusal" => out.push(json!({
                                    "type": "message",
                                    "content": [{"type": "refusal", "refusal": block.get("refusal")}],
                                    "role": "assistant",
                                    "id": id,
                                })),
                                "reasoning" | "web_search_call" | "file_search_call"
                                | "function_call" | "computer_call" | "code_interpreter_call"
                                | "mcp_call" | "mcp_list_tools" | "mcp_approval_request" => {
                                    let mut block = block.clone();
                                    if let Value::Object(object) = &mut block {
                                        object.shift_remove("status");
                                        match object.get("id").and_then(Value::as_str) {
                                            None => {
                                                let call_id = object
                                                    .get("call_id")
                                                    .and_then(Value::as_str)
                                                    .unwrap_or_default();
                                                let raw = if !call_id.is_empty() {
                                                    if call_id.starts_with("fc_") {
                                                        call_id.to_owned()
                                                    } else {
                                                        format!("fc_{call_id}")
                                                    }
                                                } else {
                                                    ai.id.clone().filter(|i| !i.is_empty()).unwrap_or_else(uuid4)
                                                };
                                                object.insert("id".into(), truncate(&raw).into());
                                            }
                                            Some(existing) if existing.chars().count() > MAX_ID => {
                                                let cut = truncate(existing);
                                                object.insert("id".into(), cut.into());
                                            }
                                            Some(_) => {}
                                        }
                                    }
                                    out.push(block);
                                }
                                _ => {}
                            }
                        }
                    }
                    Some(Value::String(text)) => out.push(json!({
                        "type": "message",
                        "role": "assistant",
                        "id": id,
                        "content": [{"type": "output_text", "text": text}],
                    })),
                    _ => {}
                }
                if let Some(Value::Array(calls)) = cc.get("tool_calls") {
                    for call in calls {
                        let call_id = call.get("id").and_then(Value::as_str).unwrap_or_default();
                        out.push(json!({
                            "type": "function_call",
                            "id": truncate(&format!("fc_{call_id}")),
                            "call_id": call_id,
                            "name": call.get("function").and_then(|f| f.get("name")),
                            "arguments": call.get("function").and_then(|f| f.get("arguments")),
                        }));
                    }
                }
            }
            "tool" => out.push(json!({
                "type": "function_call_output",
                "call_id": cc.get("tool_call_id"),
                "output": cc.get("content"),
            })),
            "user" | "system" | "developer" => out.push(cc),
            _ => {}
        }
    }
    Ok(out)
}

/// `str(uuid4())`.
fn uuid4() -> String {
    langchain_core::utils::uuid4()
}

/// `_from_thinking_blocks`: Claude's `thinking_blocks` as reasoning
/// blocks before the text.
fn from_thinking_blocks(dict: &mut Map<String, Value>) {
    let Some(Value::Array(thinking)) = dict.shift_remove("thinking_blocks") else { return };
    if thinking.is_empty() {
        return;
    }
    let mut content = Vec::new();
    for block in thinking {
        if block.get("type").and_then(Value::as_str) != Some("thinking") {
            continue;
        }
        let text =
            block.get("thinking").filter(|t| truthy(t)).cloned().unwrap_or_else(|| "".into());
        let mut summary = json!({"type": "summary_text", "text": text});
        if let Some(signature) = block.get("signature").filter(|s| truthy(s)) {
            summary["signature"] = signature.clone();
        }
        content.push(json!({"type": "reasoning", "summary": [summary]}));
    }
    match dict.get("content") {
        Some(Value::String(text)) if !text.is_empty() => {
            content.push(json!({"type": "text", "text": text}));
        }
        Some(Value::Array(items)) => content.extend(items.iter().cloned()),
        _ => {}
    }
    dict.insert("content".into(), Value::Array(content));
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// A Databricks content part as a LangChain block: text, reasoning (the
/// summary's text, its `signature` in `extras`), or non-standard.
fn part_to_block(part: &Value) -> ContentBlock {
    match part.get("type").and_then(Value::as_str) {
        Some("text") => {
            ContentBlock::text(part.get("text").and_then(Value::as_str).unwrap_or_default())
        }
        Some("reasoning") if part.get("summary").is_some() => {
            let summary =
                part.get("summary").and_then(Value::as_array).cloned().unwrap_or_default();
            let reasoning: String =
                summary.iter().filter_map(|s| s.get("text").and_then(Value::as_str)).collect();
            let mut extras = Map::new();
            if let Some(signature) = summary.iter().find_map(|s| s.get("signature")) {
                extras.insert("signature".into(), signature.clone());
            }
            ContentBlock::Reasoning(ReasoningContent {
                reasoning,
                extras,
                ..ReasoningContent::default()
            })
        }
        _ => ContentBlock::NonStandard { id: None, index: None, value: part.clone() },
    }
}

/// `_convert_completion_usage_to_usage_metadata`.
fn completion_usage(usage: &Value) -> Usage {
    let n = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0);
    let prompt = n(usage.get("prompt_tokens"));
    let completion = n(usage.get("completion_tokens"));
    let total = n(usage.get("total_tokens"));
    if let Some(details) = usage.get("prompt_tokens_details").filter(|d| !d.is_null()) {
        let mut out = Usage {
            input_tokens: prompt,
            output_tokens: completion,
            total_tokens: total,
            ..Usage::default()
        };
        if truthy(details) {
            out.input_token_details = InputTokenDetails {
                audio: Some(n(details.get("audio_tokens"))),
                cache_read: Some(n(details.get("cached_tokens"))),
                ..InputTokenDetails::default()
            };
        }
        if let Some(c) = usage.get("completion_tokens_details").filter(|d| !d.is_null()) {
            out.output_token_details = OutputTokenDetails {
                reasoning: Some(n(c.get("reasoning_tokens"))),
                audio: Some(n(c.get("audio_tokens"))),
                ..OutputTokenDetails::default()
            };
        }
        return out;
    }
    if usage.get("cache_read_input_tokens").is_some_and(|v| !v.is_null()) {
        let read = n(usage.get("cache_read_input_tokens"));
        let creation = n(usage.get("cache_creation_input_tokens"));
        return Usage {
            input_tokens: prompt + read + creation,
            output_tokens: completion,
            total_tokens: total,
            input_token_details: InputTokenDetails {
                cache_read: Some(read),
                cache_creation: Some(creation),
                ..InputTokenDetails::default()
            },
            ..Usage::default()
        };
    }
    Usage {
        input_tokens: prompt,
        output_tokens: completion,
        total_tokens: total,
        ..Usage::default()
    }
}

/// `_convert_responses_usage_to_usage_metadata`.
fn responses_usage(usage: &Value) -> Usage {
    let n = |v: Option<&Value>| v.and_then(Value::as_u64).unwrap_or(0);
    let mut out = Usage {
        input_tokens: n(usage.get("input_tokens")),
        output_tokens: n(usage.get("output_tokens")),
        total_tokens: n(usage.get("total_tokens")),
        ..Usage::default()
    };
    if let Some(details) = usage.get("input_tokens_details").filter(|d| !d.is_null()) {
        out.input_token_details.cache_read = Some(n(details.get("cached_tokens")));
    }
    if let Some(details) = usage.get("output_tokens_details").filter(|d| !d.is_null()) {
        out.output_token_details.reasoning = Some(n(details.get("reasoning_tokens")));
    }
    out
}

/// `parse_tool_call(..., return_id=True)`, or an invalid tool call.
fn parse_tool_call(raw: &Value) -> ContentBlock {
    let function = raw.get("function");
    let name = function.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or_default();
    let id = raw.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
    let arguments =
        function.and_then(|f| f.get("arguments")).and_then(Value::as_str).unwrap_or_default();
    let text = if arguments.is_empty() { "{}" } else { arguments };
    match serde_json::from_str::<Value>(text) {
        Ok(args) => ContentBlock::ToolCall(ToolCall::new(id, name, args)),
        Err(e) => ContentBlock::invalid_tool_call(
            id,
            name,
            arguments,
            format!(
                "Function {name} arguments:\n\n{arguments}\n\nare not valid JSON. Received \
                 JSONDecodeError {e}"
            ),
        ),
    }
}

impl ChatDatabricks {
    /// `_convert_response_to_chat_result` (the first generation).
    fn chat_result(&self, response: Value) -> Result<AiMessage> {
        let mut message = AiMessage::default();
        if response.get("choices").is_none_or(Value::is_null)
            && let Some(Value::Array(messages)) = response.get("messages")
        {
            // A ChatAgent reply.
            message.content = messages
                .iter()
                .map(|m| ContentBlock::NonStandard { id: None, index: None, value: m.clone() })
                .collect();
            message.id = response.get("id").and_then(Value::as_str).map(str::to_owned);
            if let Some(outputs) = response.get("custom_outputs") {
                message.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
            }
            return Ok(message);
        }
        let choice = response
            .get("choices")
            .and_then(|c| c.get(0))
            .ok_or_else(|| Error::Parse("the Databricks reply has no choices".into()))?;
        let mut dict =
            choice.get("message").and_then(Value::as_object).cloned().unwrap_or_default();
        let claude = self.is_claude();
        if claude {
            from_thinking_blocks(&mut dict);
        }
        let content = match dict.get("content") {
            None | Some(Value::Null) => Value::String(String::new()),
            Some(Value::Array(items)) if claude => Value::Array(items.clone()),
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(other) => Value::String(dumps(other)),
        };
        message.content = match content {
            Value::String(text) if text.is_empty() => Vec::new(),
            Value::String(text) => vec![ContentBlock::text(text)],
            Value::Array(items) => items.iter().map(part_to_block).collect(),
            _ => Vec::new(),
        };
        if let Some(Value::Array(calls)) = dict.get("tool_calls") {
            message.additional_kwargs.insert("tool_calls".into(), Value::Array(calls.clone()));
            message.content.extend(calls.iter().map(parse_tool_call));
        }
        message.id = dict.get("id").and_then(Value::as_str).map(str::to_owned);
        if let Some(outputs) = dict.get("custom_outputs").filter(|o| truthy(o)) {
            message.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
        }
        if let Some(usage) = response.get("usage").filter(|u| !u.is_null()) {
            message.usage = Some(completion_usage(usage));
        }
        if let Some(reason) = choice.get("finish_reason").filter(|r| truthy(r)) {
            message.response_metadata.insert("finish_reason".into(), reason.clone());
        }
        message.model = response.get("model").and_then(Value::as_str).map(str::to_owned);
        Ok(message)
    }
}

/// `_convert_responses_api_response_to_chat_result`.
fn responses_result(response: &Value) -> Result<AiMessage> {
    if let Some(error) = response.get("error").filter(|e| truthy(e)) {
        return Err(Error::InvalidInput(error.to_string()));
    }
    let mut message = AiMessage::default();
    for item in response.get("output").and_then(Value::as_array).into_iter().flatten() {
        match item.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message" => {
                for part in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            let annotations = part
                                .get("annotations")
                                .and_then(Value::as_array)
                                .into_iter()
                                .flatten()
                                .map(|a| {
                                    langchain_core::messages::Annotation::NonStandardAnnotation {
                                        id: None,
                                        value: a.clone(),
                                    }
                                })
                                .collect();
                            message.content.push(ContentBlock::text_with_annotations(
                                part.get("text").and_then(Value::as_str).unwrap_or_default(),
                                annotations,
                            ));
                        }
                        Some("refusal") => message.content.push(ContentBlock::NonStandard {
                            id: None,
                            index: None,
                            value: json!({"type": "refusal", "refusal": part.get("refusal")}),
                        }),
                        _ => {}
                    }
                }
            }
            "function_call" => {
                let raw = json!({"id": item.get("call_id"), "function": {
                    "name": item.get("name"), "arguments": item.get("arguments")}});
                message.content.push(parse_tool_call(&raw));
            }
            "function_call_output" => message.content.push(ContentBlock::NonStandard {
                id: None,
                index: None,
                value: json!({"role": "tool", "content": item.get("output"),
                              "tool_call_id": item.get("call_id")}),
            }),
            "reasoning"
            | "web_search_call"
            | "file_search_call"
            | "computer_call"
            | "code_interpreter_call"
            | "mcp_call"
            | "mcp_list_tools"
            | "mcp_approval_request"
            | "image_generation_call" => message.content.push(ContentBlock::NonStandard {
                id: None,
                index: None,
                value: drop_nulls(item.clone()),
            }),
            _ => {}
        }
    }
    if let Some(usage) = response.get("usage").filter(|u| !u.is_null()) {
        message.usage = Some(responses_usage(usage));
    }
    message.id = response.get("id").and_then(Value::as_str).map(str::to_owned);
    if let Some(outputs) = response.get("custom_outputs") {
        message.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
    }
    Ok(message)
}

/// `model_dump(exclude_none=True)`.
fn drop_nulls(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k, drop_nulls(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(drop_nulls).collect()),
        other => other,
    }
}

#[async_trait]
impl ChatModel for ChatDatabricks {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.endpoint
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        StructuredOutputStyle {
            default_method: StructuredOutputMethod::FunctionCalling,
            tool_choice: StructuredToolChoice::Named,
            json_mode: Some(StructuredOutputMethod::JsonMode),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let (body, _) = self.prepare(request, false)?;
        let response: Value = self.http.post_json(self.path(), &body).await?;
        if self.use_responses_api {
            responses_result(&response)
        } else {
            self.chat_result(response)
        }
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let (body, stream_usage) = self.prepare(request, true)?;
        let bytes = self.http.post_stream(self.path(), &body).await?;
        let max = self.http.max_response_bytes();
        let decoder = StreamDecoder {
            responses: self.use_responses_api,
            claude: self.is_claude(),
            stream_usage,
            final_usage: None,
            blocks: StreamBlocks::default(),
            tool_slots: std::collections::HashMap::new(),
            streamed_text: Vec::new(),
            done: false,
        };
        let events = decode_sse(bytes, max)
            .map(|e| e.map(Some))
            .chain(futures::stream::once(async { Ok(None) }));
        Ok(chunk_stream(events.boxed(), decoder))
    }
}

/// `_StreamContentBlocks`: stable indexes of Claude's text and reasoning
/// parts.
#[derive(Default)]
struct StreamBlocks {
    next_index: u32,
    open: Option<(&'static str, u32)>,
    has_blocks: bool,
}

impl StreamBlocks {
    fn index(&mut self, kind: &'static str) -> u32 {
        match self.open {
            Some((open, index)) if open == kind => index,
            _ => {
                let index = self.next_index;
                self.next_index += 1;
                self.open = Some((kind, index));
                index
            }
        }
    }

    fn convert(&mut self, content: Option<&Value>, deltas: &mut Vec<ContentDelta>) {
        match content {
            None | Some(Value::Null) => {}
            Some(Value::String(text)) => {
                if text.is_empty() {
                    return;
                }
                let index = if self.has_blocks { self.index("text") } else { 0 };
                deltas.push(ContentDelta::Text { index, text: text.clone() });
            }
            Some(Value::Array(parts)) => {
                self.has_blocks = true;
                for part in parts {
                    match part.get("type").and_then(Value::as_str) {
                        Some("text") => {
                            let index = self.index("text");
                            let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
                            deltas.push(ContentDelta::Text { index, text: text.to_owned() });
                        }
                        Some("reasoning") => {
                            let index = self.index("reasoning");
                            let summary = part
                                .get("summary")
                                .and_then(Value::as_array)
                                .cloned()
                                .unwrap_or_default();
                            let reasoning: String = summary
                                .iter()
                                .filter_map(|s| s.get("text").and_then(Value::as_str))
                                .collect();
                            let mut extras = Map::new();
                            let signature = summary
                                .iter()
                                .find_map(|s| s.get("signature"))
                                .filter(|s| truthy(s));
                            if let Some(signature) = signature {
                                extras.insert("signature".into(), signature.clone());
                                self.open = None;
                            }
                            deltas.push(ContentDelta::Reasoning { index, reasoning, extras });
                        }
                        _ => {
                            let index = self.next_index;
                            self.next_index += 1;
                            deltas.push(ContentDelta::Block {
                                index,
                                block: ContentBlock::NonStandard {
                                    id: None,
                                    index: None,
                                    value: part.clone(),
                                },
                            });
                        }
                    }
                }
            }
            Some(other) => {
                let index = if self.has_blocks { self.index("text") } else { 0 };
                deltas.push(ContentDelta::Text { index, text: dumps(other) });
            }
        }
    }
}

struct StreamDecoder {
    responses: bool,
    claude: bool,
    stream_usage: bool,
    final_usage: Option<Usage>,
    blocks: StreamBlocks,
    /// The block index given to each streamed tool call index of a Claude
    /// endpoint.
    tool_slots: std::collections::HashMap<u64, u32>,
    /// Output items whose text was streamed as deltas.
    streamed_text: Vec<String>,
    done: bool,
}

impl StreamDecoder {
    /// The block index of the tool call with Python's `tc["index"]`. Python
    /// keeps tool call chunks apart from the content; here they share the
    /// block indexes, so the text keeps block 0 and a call goes to its own
    /// index plus one, or, after Claude's content blocks, to the next free
    /// block (the raw indexes stay in `additional_kwargs["tool_calls"]`).
    fn tool_slot(&mut self, index: u64) -> u32 {
        if !self.claude {
            return u32::try_from(index).unwrap_or(u32::MAX).saturating_add(1);
        }
        if let Some(slot) = self.tool_slots.get(&index) {
            return *slot;
        }
        let slot = self.blocks.next_index.max(1);
        self.blocks.next_index = slot + 1;
        self.blocks.open = None;
        self.tool_slots.insert(index, slot);
        slot
    }

    fn chat_event(&mut self, chunk: &Value) -> Result<Option<AiMessageChunk>> {
        let choices = chunk.get("choices");
        if choices.is_none_or(Value::is_null)
            && let Some(delta) = chunk.get("delta")
        {
            // A ChatAgent chunk.
            let mut out = AiMessageChunk::default();
            self.blocks.convert(delta.get("content"), &mut out.deltas);
            if let Some(outputs) = chunk
                .get("custom_outputs")
                .or_else(|| delta.get("custom_outputs"))
                .filter(|o| truthy(o))
            {
                out.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
            }
            return Ok(Some(out));
        }
        let usage =
            chunk.get("usage").filter(|u| !u.is_null() && self.stream_usage).map(completion_usage);
        let Some(choice) = choices.and_then(Value::as_array).and_then(|c| c.first()) else {
            if let Some(usage) = usage {
                self.final_usage = Some(usage);
            }
            return Ok(None);
        };
        if let Some(usage) = &usage {
            self.final_usage = Some(usage.clone());
        }
        let mut delta = choice.get("delta").and_then(Value::as_object).cloned().unwrap_or_default();
        if self.claude {
            from_thinking_blocks(&mut delta);
        }
        let mut out = AiMessageChunk::default();
        if self.claude {
            self.blocks.convert(delta.get("content"), &mut out.deltas);
        } else {
            match delta.get("content") {
                Some(Value::String(text)) if !text.is_empty() => {
                    out.deltas.push(ContentDelta::Text { index: 0, text: text.clone() });
                }
                Some(Value::Null) | None => {}
                Some(Value::String(_)) => {}
                Some(other) => out.deltas.push(ContentDelta::Text { index: 0, text: dumps(other) }),
            }
        }
        if let Some(Value::Array(calls)) = delta.get("tool_calls") {
            out.additional_kwargs.insert("tool_calls".into(), Value::Array(calls.clone()));
            for call in calls {
                let index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
                let function = call.get("function");
                out.deltas.push(ContentDelta::ToolCall {
                    index: self.tool_slot(index),
                    id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                    name: function
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    args: function
                        .and_then(|f| f.get("arguments"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                });
            }
        }
        if let Some(outputs) = delta.get("custom_outputs").filter(|o| truthy(o)) {
            out.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
        }
        out.usage = usage;
        if let Some(reason) = choice.get("finish_reason").filter(|r| truthy(r)) {
            out.response_metadata.insert("finish_reason".into(), reason.clone());
        }
        if let Some(logprobs) = choice.get("logprobs").filter(|l| truthy(l)) {
            out.response_metadata.insert("logprobs".into(), logprobs.clone());
        }
        Ok(Some(out))
    }

    fn responses_event(&mut self, chunk: &Value) -> Result<Option<AiMessageChunk>> {
        let kind = chunk.get("type").and_then(Value::as_str).unwrap_or_default();
        let output_index = chunk.get("output_index").and_then(Value::as_u64).unwrap_or(0);
        let index = u32::try_from(output_index).unwrap_or(u32::MAX);
        let mut out = AiMessageChunk::default();
        match kind {
            "response.output_text.delta" => {
                let item_id = chunk.get("item_id").and_then(Value::as_str).unwrap_or_default();
                self.streamed_text.push(item_id.to_owned());
                out.id = Some(item_id.to_owned());
                out.deltas.push(ContentDelta::Text {
                    index,
                    text: chunk.get("delta").and_then(Value::as_str).unwrap_or_default().to_owned(),
                });
            }
            "response.output_item.done" => {
                let item = chunk.get("item").cloned().unwrap_or(Value::Null);
                match item.get("type").and_then(Value::as_str).unwrap_or_default() {
                    "function_call" => {
                        out.id = item.get("call_id").and_then(Value::as_str).map(str::to_owned);
                        out.deltas.push(ContentDelta::ToolCall {
                            index,
                            id: item.get("call_id").and_then(Value::as_str).map(str::to_owned),
                            name: item.get("name").and_then(Value::as_str).map(str::to_owned),
                            args: item
                                .get("arguments")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_owned(),
                        });
                    }
                    "message" => {
                        let id =
                            item.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                        let streamed = self.streamed_text.contains(&id);
                        out.id = Some(id);
                        for part in
                            item.get("content").and_then(Value::as_array).into_iter().flatten()
                        {
                            match part.get("type").and_then(Value::as_str) {
                                Some("output_text") => {
                                    let annotations: Vec<Value> = part
                                        .get("annotations")
                                        .and_then(Value::as_array)
                                        .cloned()
                                        .unwrap_or_default();
                                    if streamed {
                                        for annotation in annotations {
                                            out.deltas.push(ContentDelta::TextAnnotation {
                                                index,
                                                annotation: langchain_core::messages::Annotation::NonStandardAnnotation {
                                                    id: None,
                                                    value: annotation,
                                                },
                                            });
                                        }
                                    } else {
                                        out.deltas.push(ContentDelta::Text {
                                            index,
                                            text: part.get("text").and_then(Value::as_str).unwrap_or_default().to_owned(),
                                        });
                                    }
                                }
                                Some("refusal") => out.deltas.push(ContentDelta::Block {
                                    index,
                                    block: ContentBlock::NonStandard {
                                        id: None,
                                        index: None,
                                        value: json!({"type": "refusal", "refusal": part.get("refusal")}),
                                    },
                                }),
                                _ => {}
                            }
                        }
                    }
                    "web_search_call"
                    | "file_search_call"
                    | "computer_call"
                    | "code_interpreter_call"
                    | "mcp_call"
                    | "mcp_list_tools"
                    | "mcp_approval_request"
                    | "image_generation_call"
                    | "reasoning"
                    | "function_call_output" => {
                        out.deltas.push(ContentDelta::Block {
                            index,
                            block: ContentBlock::NonStandard { id: None, index: None, value: item },
                        });
                    }
                    _ => return Ok(None),
                }
            }
            "response.created" => {
                out.id = chunk
                    .get("response")
                    .and_then(|r| r.get("id"))
                    .and_then(Value::as_str)
                    .map(str::to_owned);
            }
            "response.completed" => {
                if self.stream_usage
                    && let Some(usage) =
                        chunk.get("response").and_then(|r| r.get("usage")).filter(|u| !u.is_null())
                {
                    self.final_usage = Some(responses_usage(usage));
                }
                return Ok(None);
            }
            "error" => {
                let message = chunk.get("message").and_then(Value::as_str).unwrap_or_default();
                return Err(stream_error(PROVIDER, message.to_owned(), false));
            }
            _ => return Ok(None),
        }
        if let Some(outputs) = chunk.get("custom_outputs") {
            out.additional_kwargs.insert("custom_outputs".into(), outputs.clone());
        }
        Ok(Some(out))
    }
}

impl ChunkDecoder for StreamDecoder {
    type Event = Option<SseEvent>;

    fn decode(&mut self, event: Option<SseEvent>) -> Result<Option<AiMessageChunk>> {
        let Some(event) = event else {
            self.done = true;
            return Ok(self
                .final_usage
                .take()
                .map(|usage| AiMessageChunk { usage: Some(usage), ..Default::default() }));
        };
        let data = event.data.trim();
        if data.is_empty() || data == "[DONE]" {
            return Ok(None);
        }
        let chunk: Value = serde_json::from_str(data)
            .map_err(|e| Error::Parse(format!("invalid Databricks stream event: {e}")))?;
        if self.responses { self.responses_event(&chunk) } else { self.chat_event(&chunk) }
    }

    fn is_done(&self) -> bool {
        self.done
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn system_and_tool_send_an_empty_list_as_a_list() {
        let tool = langchain_core::ToolMessage::new("c", "t", "");
        let cases = [
            (Message::system(""), json!("")),
            (Message::system_blocks(Vec::new()), json!([])),
            (
                Message::system_blocks(vec![ContentBlock::text("x")]),
                json!([{"type": "text", "text": "x"}]),
            ),
            (Message::Tool(tool.clone()), json!("")),
            (Message::Tool(tool.with_blocks(Vec::new())), json!([])),
            (Message::human(""), json!("")),
            (Message::human_blocks(Vec::new()), json!([])),
        ];
        for (message, content) in cases {
            assert_eq!(message_to_dict(&message).unwrap()["content"], content, "{message:?}");
        }
    }

    #[test]
    fn makes_request_ids() {
        assert_eq!(uuid4().len(), 36);
    }

    #[test]
    fn thinking_blocks_round_trip() {
        let mut dict = json!({"content": "hi", "thinking_blocks": [
            {"type": "thinking", "thinking": "hmm", "signature": "s"}]});
        from_thinking_blocks(dict.as_object_mut().unwrap());
        assert_eq!(
            dict["content"],
            json!([
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "hmm", "signature": "s"}]},
            {"type": "text", "text": "hi"}])
        );
        let blocks: Vec<ContentBlock> =
            dict["content"].as_array().unwrap().iter().map(part_to_block).collect();
        assert_eq!(ai_content(&blocks).unwrap(), dict["content"]);
    }
}
