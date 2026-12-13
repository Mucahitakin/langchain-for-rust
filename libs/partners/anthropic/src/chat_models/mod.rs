//! Messages API.

mod llm_string;
mod request;
mod response;
mod stream;
mod transform;

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::tools::ToolDefinition;
use langchain_core::{
    AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Message, Result, SecretString,
};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::vertex::VertexRetry;
use crate::{API_KEY_VARIABLE, BASE_URL, PROVIDER, profiles};
use llm_string::ClientFields;
pub use request::{Effort, Thinking, ThinkingDisplay};
use request::{Options, ProfileTraits, WireRequest};
use response::WireResponse;
use stream::Decoder;

const PATH: &str = "/v1/messages";
const COUNT_TOKENS_PATH: &str = "/v1/messages/count_tokens";
const API_VERSION: &str = "2026-10-21";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";
const THINKING_UPDATES_BETA: &str = "thinking-display-updates-2026-08-18";

/// A Claude model.
///
/// `temperature`, `top_k` and `top_p` are sent as set, like LangChain's
/// `ChatAnthropic`; a request's `temperature` wins over the model's. Models
/// that take only the default values (Fable 5, Mythos 5.2 and Sonnet 5.5)
/// reject others before anything is sent, and Fable and Mythos 5.2 models get
/// none of them.
#[derive(Clone)]
pub struct ChatAnthropic {
    http: HttpClient,
    model: String,
    options: Options,
    /// Beta features sent in the `anthropic-beta` header.
    betas: Vec<String>,
    /// Those of `betas` the caller gave, LangChain's `betas` field.
    own_betas: Vec<String>,
    /// Constructor arguments the HTTP client holds; `None` on Vertex AI.
    client: Option<ClientFields>,
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
    /// On Vertex AI, as `ChatAnthropicVertex`.
    vertex: Option<Vertex>,
    /// Set with `with_constructor_argument`.
    arguments: Map<String, Value>,
}

/// Where and how a model on Vertex AI is reached.
#[derive(Clone)]
struct Vertex {
    /// `/projects/{p}/locations/{l}/publishers/anthropic/models`.
    models: String,
    /// `ChatAnthropicVertex`'s retries.
    retry: VertexRetry,
}

/// `anthropic_version` of requests to Vertex AI, as the Anthropic SDK's
/// `AnthropicVertex` client sends it.
pub const VERTEX_ANTHROPIC_VERSION: &str = "vertex-2023-10-16";

impl ChatAnthropic {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `ANTHROPIC_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let client = ClientFields::new(&config, !api_key.expose().is_empty());
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("anthropic-version", API_VERSION)?
            .with_secret("x-api-key", "", api_key)?;
        let model = model.into();
        let options =
            Options { max_tokens: profiles::default_max_tokens(&model), ..Options::default() };
        Ok(Self {
            http,
            model,
            options,
            betas: Vec::new(),
            own_betas: Vec::new(),
            client: Some(client),
            profile: None,
            vertex: None,
            arguments: Map::new(),
        })
    }

    /// A Claude model on Google Cloud Vertex AI that behaves as
    /// `langchain-google-vertexai`'s `ChatAnthropicVertex` (see
    /// [`ChatAnthropicVertex`](crate::ChatAnthropicVertex)): `http` reaches
    /// the regional Vertex AI endpoint with Google credentials (and should
    /// not retry), and `models` is
    /// `/projects/{project}/locations/{location}/publishers/anthropic/models`.
    /// As the Anthropic SDK's `AnthropicVertex` client does, requests go to
    /// `{models}/{model}:rawPredict` (`:streamRawPredict` when streaming)
    /// without `model` in the body and with `anthropic_version`
    /// `vertex-2023-10-16`. Token counting is approximated, as
    /// `ChatAnthropicVertex` has no token counting API.
    pub fn vertex(model: impl Into<String>, http: HttpClient, models: impl Into<String>) -> Self {
        let model = model.into();
        let options = Options {
            max_tokens: profiles::vertex_default_max_tokens(&model),
            vertex: true,
            ..Options::default()
        };
        let vertex = Vertex { models: models.into(), retry: VertexRetry::default() };
        Self {
            http,
            model,
            options,
            betas: Vec::new(),
            own_betas: Vec::new(),
            client: None,
            profile: None,
            vertex: Some(vertex),
            arguments: Map::new(),
        }
    }

    /// Sets the retries of a model on Vertex AI, `ChatAnthropicVertex`'s
    /// `max_retries` and `wait_exponential_kwargs`. No effect on the
    /// Anthropic API, whose HTTP client retries.
    #[must_use]
    pub fn with_vertex_retry(mut self, retry: VertexRetry) -> Self {
        if let Some(vertex) = &mut self.vertex {
            vertex.retry = retry;
        }
        self
    }

    /// The settings a request is built with. On Vertex AI, those of
    /// `ChatAnthropic` that `ChatAnthropicVertex` has no field for are left
    /// out.
    fn request_options(&self) -> std::borrow::Cow<'_, Options> {
        if self.vertex.is_none() {
            return std::borrow::Cow::Borrowed(&self.options);
        }
        std::borrow::Cow::Owned(Options {
            effort: None,
            output_config: None,
            context_management: None,
            mcp_servers: None,
            container: None,
            reuse_last_container: false,
            inference_geo: None,
            user_profile_id: None,
            refusal_fallback: false,
            ..self.options.clone()
        })
    }

    /// The path and body of a request: Anthropic's, or Vertex AI's.
    fn target(&self, body: &WireRequest<'_>, stream: bool) -> Result<(String, Value)> {
        let value = serde_json::to_value(body).map_err(|e| Error::Parse(e.to_string()))?;
        let Some(Vertex { models, .. }) = &self.vertex else {
            return Ok((PATH.to_owned(), value));
        };
        let Value::Object(mut map) = value else {
            return Err(Error::Parse("the request is not an object".into()));
        };
        map.remove("model");
        if let Some(cache_control) = map.remove("cache_control") {
            vertex_cache_control(&mut map, cache_control);
        }
        map.insert("anthropic_version".into(), VERTEX_ANTHROPIC_VERSION.into());
        let method = if stream { "streamRawPredict" } else { "rawPredict" };
        Ok((format!("{models}/{}:{method}", self.model), Value::Object(map)))
    }

    /// Records a constructor argument of LangChain's `ChatAnthropic`, under
    /// its field name, for [`llm_string`](ChatModel::llm_string) only: it
    /// changes no request. Use it for what Python serializes but cannot be
    /// told from the settings here, such as `stop` given as `[]`
    /// (`stop_sequences`). It wins over the model's other settings. Not
    /// used on Vertex AI, whose `ChatAnthropicVertex` is not serialized.
    #[must_use]
    pub fn with_constructor_argument(mut self, name: impl Into<String>, value: Value) -> Self {
        self.arguments.insert(name.into(), value);
        self
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name. The default `max_tokens` stays the data's
    /// `max_output_tokens` (else 4096), as in LangChain.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Sets how much the model thinks and writes, LangChain's
    /// `reasoning_effort` (`output_config.effort`).
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.options.effort = Some(effort);
        self
    }

    /// Sets how the model thinks, LangChain's `thinking=`. Without it, setting
    /// an [effort](Self::with_effort) turns on adaptive, summarized thinking
    /// for models whose profile lists the `xhigh` effort. Showing thinking as
    /// [updates](ThinkingDisplay::Updates) turns on its beta feature.
    pub fn with_thinking(mut self, thinking: Thinking) -> Result<Self> {
        // `ChatAnthropicVertex` sends only the betas it is given.
        if self.vertex.is_none()
            && matches!(thinking, Thinking::Adaptive { display: Some(ThinkingDisplay::Updates) })
        {
            self = self.add_beta(THINKING_UPDATES_BETA)?;
        }
        self.options.thinking = Some(thinking);
        Ok(self)
    }

    /// The parts of the profile a request depends on.
    fn traits(&self) -> ProfileTraits {
        ProfileTraits::of(self.profile().as_ref())
    }

    /// Sets the sampling temperature, LangChain's `temperature`.
    #[must_use]
    pub fn with_temperature(mut self, temperature: f32) -> Self {
        self.options.temperature = Some(temperature);
        self
    }

    /// Considers only this many of the most likely tokens, LangChain's `top_k`.
    #[must_use]
    pub fn with_top_k(mut self, top_k: u32) -> Self {
        self.options.top_k = Some(top_k);
        self
    }

    /// Considers only tokens within this probability mass, LangChain's `top_p`.
    #[must_use]
    pub fn with_top_p(mut self, top_p: f32) -> Self {
        self.options.top_p = Some(top_p);
        self
    }

    /// Caches the conversation prefix on the server, which makes repeated
    /// prefixes cheaper and faster. Writing the cache costs slightly more.
    #[must_use]
    pub fn with_prompt_caching(mut self) -> Self {
        self.options.prompt_caching = true;
        self
    }

    /// Lets the API answer with another model when this one declines. Applies
    /// to [`ChatModel::generate`] only: a streamed reply could otherwise contain
    /// tool calls from the model that declined. Not every model supports it.
    pub fn with_refusal_fallback(mut self) -> Result<Self> {
        self = self.add_beta(FALLBACK_BETA)?;
        self.options.refusal_fallback = true;
        Ok(self)
    }

    /// Sets context management, LangChain's `context_management`, such as
    /// `{"edits": [{"type": "clear_tool_uses_20250919"}]}`. Also sent when
    /// counting tokens. The edits applied come back in
    /// `response_metadata["context_management"]`.
    #[must_use]
    pub fn with_context_management(mut self, context_management: Value) -> Self {
        self.options.context_management = Some(context_management);
        self
    }

    /// Sets the MCP servers the API connects to, LangChain's `mcp_servers`,
    /// such as `[{"type": "url", "url": "https://mcp.example.com/mcp", "name": "example"}]`.
    /// Requests with servers turn on the `mcp-client-2025-11-20` beta.
    #[must_use]
    pub fn with_mcp_servers(mut self, servers: Vec<Value>) -> Self {
        self.options.mcp_servers = Some(servers);
        self
    }

    /// Sets the code execution container, LangChain's `container`: the id of
    /// one from an earlier reply, or an object of settings such as
    /// `{"skills": [{"type": "anthropic", "skill_id": "pptx", "version": "latest"}]}`
    /// (skills need a code execution server tool; a warning says so).
    #[must_use]
    pub fn with_container(mut self, container: Value) -> Self {
        self.options.container = Some(container);
        self
    }

    /// Reuses the container of the most recent reply in the conversation when
    /// no container id is set, LangChain's `reuse_last_container=True`.
    #[must_use]
    pub fn with_reuse_last_container(mut self) -> Self {
        self.options.reuse_last_container = true;
        self
    }

    /// Sets where inference runs, LangChain's `inference_geo`.
    #[must_use]
    pub fn with_inference_geo(mut self, geo: impl Into<String>) -> Self {
        self.options.inference_geo = Some(geo.into());
        self
    }

    /// Attributes requests to a user profile, LangChain's `user_profile_id`;
    /// turns on the `user-profiles-2026-03-24` beta.
    #[must_use]
    pub fn with_user_profile_id(mut self, id: impl Into<String>) -> Self {
        self.options.user_profile_id = Some(id.into());
        self
    }

    /// Sets `output_config` fields, LangChain's `output_config`, such as
    /// `{"task_budget": {...}}` (which turns on its beta). The
    /// [effort](Self::with_effort) and a structured output format win over
    /// these.
    #[must_use]
    pub fn with_output_config(mut self, output_config: Map<String, Value>) -> Self {
        self.options.output_config = Some(output_config);
        self
    }

    /// Counts the input tokens of `messages` with `tools`, LangChain's
    /// `get_num_tokens_from_messages`, through the token counting API
    /// (`/v1/messages/count_tokens`) with the model's betas and context
    /// management.
    ///
    /// On Vertex AI, `ChatAnthropicVertex` does not override it, so the
    /// count is the base model's: the GPT-2 tokens of each message's buffer
    /// string, tools ignored with LangChain's warning.
    pub async fn get_num_tokens_from_messages(
        &self,
        messages: &[Message],
        tools: &[ToolDefinition],
    ) -> Result<u64> {
        #[derive(Deserialize)]
        struct Count {
            input_tokens: u64,
        }
        if self.vertex.is_some() {
            if !tools.is_empty() {
                tracing::warn!(
                    "Counting tokens in tool schemas is not yet supported. Ignoring tools."
                );
            }
            let count = langchain_core::language_models::gpt2_num_tokens_from_messages(messages)?;
            return Ok(u64::try_from(count).unwrap_or(u64::MAX));
        }
        let mut request = ChatRequest::new(messages.to_vec());
        request.tools = tools.to_vec();
        let options = request::Options {
            context_management: self.options.context_management.clone(),
            max_tokens: self.options.max_tokens,
            ..request::Options::default()
        };
        let body = WireRequest::new(&self.model, &request, &options, self.traits(), false)?;
        let Value::Object(mut full) =
            serde_json::to_value(&body).map_err(|e| Error::Parse(e.to_string()))?
        else {
            return Err(Error::Parse("the request is not an object".into()));
        };
        let mut count = Map::new();
        for key in ["model", "messages", "system", "tools", "context_management"] {
            if let Some(value) = full.remove(key) {
                count.insert(key.into(), value);
            }
        }
        let reply: Count = self.http.post_json(COUNT_TOKENS_PATH, &count).await?;
        Ok(reply.input_tokens)
    }

    /// The client for a request, with the beta features it needs added to
    /// the model's.
    fn client_for(&self, body: &WireRequest<'_>) -> Result<std::borrow::Cow<'_, HttpClient>> {
        // `ChatAnthropicVertex` sends only the betas it was given.
        if self.vertex.is_some() {
            return Ok(std::borrow::Cow::Borrowed(&self.http));
        }
        let missing: Vec<&str> = body
            .required_betas(&self.betas)
            .into_iter()
            .filter(|beta| !self.betas.iter().any(|b| b == beta))
            .collect();
        if missing.is_empty() {
            return Ok(std::borrow::Cow::Borrowed(&self.http));
        }
        let all: Vec<&str> = self.betas.iter().map(String::as_str).chain(missing).collect();
        Ok(std::borrow::Cow::Owned(
            self.http.clone().with_header("anthropic-beta", &all.join(","))?,
        ))
    }

    /// Turns on a beta feature, LangChain's `betas`: the names go,
    /// comma-separated, in the `anthropic-beta` header. For example
    /// `files-api-2025-04-14` for image and file blocks given by file id.
    pub fn with_beta(mut self, beta: &str) -> Result<Self> {
        if !self.own_betas.iter().any(|b| b == beta) {
            self.own_betas.push(beta.to_owned());
        }
        self.add_beta(beta)
    }

    /// Sends a beta feature.
    fn add_beta(mut self, beta: &str) -> Result<Self> {
        if !self.betas.iter().any(|b| b == beta) {
            self.betas.push(beta.to_owned());
        }
        self.http = self.http.with_header("anthropic-beta", &self.betas.join(","))?;
        Ok(self)
    }
}

#[async_trait]
impl ChatModel for ChatAnthropic {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.profile.clone().or_else(|| profiles::lookup(&self.model))
    }

    fn supports_native_structured_output(&self) -> bool {
        self.vertex.is_none()
    }

    /// `ChatAnthropic.with_structured_output`: function calling by default,
    /// forcing the schema's tool unless thinking is on or the model takes no
    /// forced tool choice (then the reply must call it), and JSON mode as an
    /// alias of JSON schema. `strict` is not passed on.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        // `ChatAnthropicVertex.with_structured_output` always calls the
        // schema's tool, forced by name.
        if self.vertex.is_some() {
            return StructuredOutputStyle {
                tool_choice: StructuredToolChoice::Named,
                json_mode: Some(StructuredOutputMethod::FunctionCalling),
                json_schema: Some(StructuredOutputMethod::FunctionCalling),
                strict_tools: false,
                ..StructuredOutputStyle::LANGCHAIN_CORE
            };
        }
        let unforced = self.options.thinking_on() || !supports_forced_tool_choice(&self.model);
        StructuredOutputStyle {
            tool_choice: if unforced {
                StructuredToolChoice::Unforced
            } else {
                StructuredToolChoice::Named
            },
            json_mode: Some(StructuredOutputMethod::JsonSchema),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    /// `_get_llm_string` of `ChatAnthropic`, or of `ChatAnthropicVertex`
    /// on Vertex AI.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    /// Common images, and PDF and plain-text documents, which are sent as
    /// `document` blocks like LangChain's file blocks.
    fn supports_media(&self, media_type: &str) -> bool {
        matches!(
            media_type,
            "image/png"
                | "image/jpeg"
                | "image/gif"
                | "image/webp"
                | "image/*"
                | "application/pdf"
                | "text/plain"
        )
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let options = self.request_options();
        let body = WireRequest::new(&self.model, request, &options, self.traits(), false)?;
        let (path, json) = self.target(&body, false)?;
        let client = self.client_for(&body)?;
        let response: WireResponse = match &self.vertex {
            Some(vertex) => vertex.retry.run(|| client.post_json(&path, &json)).await?,
            None => client.post_json(&path, &json).await?,
        };
        Ok(response.into_message())
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let options = self.request_options();
        let body = WireRequest::new(&self.model, request, &options, self.traits(), true)?;
        let (path, json) = self.target(&body, true)?;
        let client = self.client_for(&body)?;
        // `ChatAnthropicVertex` retries opening the stream.
        let bytes = match &self.vertex {
            Some(vertex) => vertex.retry.run(|| client.post_stream(&path, &json)).await?,
            None => client.post_stream(&path, &json).await?,
        };
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(max)))
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[Message],
        tools: Option<&[ToolDefinition]>,
    ) -> Result<u64> {
        ChatAnthropic::get_num_tokens_from_messages(self, messages, tools.unwrap_or_default()).await
    }
}

/// `ChatAnthropicVertex._format_params`'s `cache_control`: on the last
/// block of the last message with a block to carry it, a text message
/// becoming a text block.
fn vertex_cache_control(request: &mut Map<String, Value>, cache_control: Value) {
    let Some(Value::Array(messages)) = request.get_mut("messages") else { return };
    for message in messages.iter_mut().rev() {
        match message.get_mut("content") {
            Some(Value::Array(blocks)) => {
                if let Some(Value::Object(last)) =
                    blocks.iter_mut().rev().find(|block| block.is_object())
                {
                    last.insert("cache_control".into(), cache_control);
                    return;
                }
            }
            Some(content @ Value::String(_)) => {
                let text = content.take();
                *content = serde_json::json!([
                    {"type": "text", "text": text, "cache_control": cache_control}
                ]);
                return;
            }
            _ => {}
        }
    }
}

/// Models that take `tool_choice` types `any` and `tool`, LangChain's
/// `_supports_forced_tool_choice`.
fn supports_forced_tool_choice(model: &str) -> bool {
    const UNFORCED: [&str; 5] = [
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-2",
        "claude-opus-5-5",
        "claude-sonnet-5-5",
    ];
    !UNFORCED.iter().any(|prefix| model.starts_with(prefix))
}
