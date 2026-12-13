//! Chat Completions.

mod request;
mod response;
pub(crate) mod responses;
mod stream;
#[cfg(feature = "tiktoken")]
mod tokens;
mod typed_content;

use std::borrow::Cow;

use async_trait::async_trait;
use langchain_core::language_models::{
    LEAVE_STRICT_UNSET, ModelProfile, StructuredOutputMethod, StructuredOutputStyle,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use serde_json::{Map, Value};

use crate::llm_string::{Arguments, Binding, EXPLICIT_RETRIES, Env, process_env};
use crate::profiles::{ProfileLookup, chat_completions_profile};
use crate::{API_KEY_VARIABLE, BASE_URL, Compatibility, client};
use request::{ProviderOptions, RESERVED_FIELDS, WireRequest};
use response::WireResponse;
use stream::Decoder;

pub(crate) const PATH: &str = "/chat/completions";

/// An OpenAI chat model, or one from a server that speaks the same API.
#[derive(Clone)]
pub struct ChatOpenAi {
    http: HttpClient,
    model: String,
    compat: Compatibility,
    /// Path after the base URL, with any query.
    path: String,
    /// Path for streamed replies, when it differs from `path`.
    stream_path: Option<String>,
    /// Extra body fields sent with every request.
    extra: Map<String, Value>,
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
    /// Finds the default profile.
    profile_lookup: ProfileLookup,
    /// LangChain's `use_responses_api`; `None` infers it.
    use_responses_api: Option<bool>,
    /// Whether `use_responses_api` may be inferred (OpenAI and Azure OpenAI).
    infer_responses: bool,
    /// LangChain's `use_previous_response_id`.
    use_previous_response_id: bool,
    /// LangChain's `output_version`.
    output_version: Option<String>,
    /// Path of the Responses API after the base URL, with any query.
    responses_path: String,
    /// Client for the Responses API when it differs from the chat one.
    responses_http: Option<HttpClient>,
    /// LangChain's `include_response_headers`.
    include_response_headers: bool,
    /// `BaseChatOpenAI`'s `stream_chunk_timeout`; `None` turns it off.
    stream_chunk_timeout: Option<std::time::Duration>,
    /// LangChain's `tiktoken_model_name`.
    tiktoken_model_name: Option<String>,
    /// LangChain's `custom_get_token_ids`.
    custom_get_token_ids: Option<TokenIdsFn>,
    /// The client settings, for `llm_string`; `None` on a client made by the
    /// caller.
    connection: Option<Connection>,
    /// Headers set with `with_header`.
    headers: Map<String, Value>,
    /// Arguments recorded with `with_constructor_argument`.
    arguments: Map<String, Value>,
    /// Whether this is LangChain's `ChatOpenAI`, not a compatible server.
    is_chat_openai: bool,
}

/// What `llm_string` writes of an [`HttpConfig`].
#[derive(Clone)]
struct Connection {
    base_url: String,
    /// `None` without a timeout, or with one nobody chose.
    timeout: Option<std::time::Duration>,
    max_retries: u32,
}

impl Connection {
    fn of(config: &HttpConfig) -> Self {
        let defaults = [HttpConfig::new("").timeout, crate::sdk_http_config("").timeout];
        Self {
            base_url: config.base_url.clone(),
            timeout: Some(config.timeout).filter(|t| !defaults.contains(t)),
            max_retries: config.retry.max_retries,
        }
    }
}

/// A tokenizer replacing tiktoken in [`ChatOpenAi::get_token_ids`],
/// LangChain's `custom_get_token_ids`.
pub type TokenIdsFn = std::sync::Arc<dyn Fn(&str) -> Vec<u32> + Send + Sync>;

/// Body fields of `BaseChatOpenAI` settings that are not sent: they choose
/// how requests are made.
const SETTINGS: &[&str] = &[
    "use_responses_api",
    "use_previous_response_id",
    "output_version",
    "include_response_headers",
];

/// Responses payload fields that the request sets itself.
const RESPONSES_RESERVED: &[&str] = &["model", "input", "tools", "tool_choice", "stream"];

/// `ChatOpenAI`'s own settings.
const CHAT_OPENAI: Compatibility =
    Compatibility { stream_chunk_timeout: true, ..Compatibility::openai() };

impl ChatOpenAi {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, crate::sdk_http_config(BASE_URL))
    }

    /// Creates a model with the key from `OPENAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let mut model = Self::compatible(model, api_key, config, CHAT_OPENAI)?;
        model.is_chat_openai = true;
        Ok(model)
    }

    /// Creates a model for a compatible server that differs as `compat` says.
    /// The key is sent as `Authorization: Bearer`.
    pub fn compatible(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
        compat: Compatibility,
    ) -> Result<Self> {
        let connection = Connection::of(&config);
        let http = client(compat.provider, api_key, config)?;
        let mut model = Self::from_parts(http, model.into(), compat, PATH.to_owned());
        model.connection = Some(connection);
        Ok(model)
    }

    /// Creates a model on a client the caller set up, for servers whose
    /// authentication is not a fixed key, such as one with an access token
    /// from [`HttpClient::with_token_source`]. Requests go to
    /// `/chat/completions` unless [`with_path`](Self::with_path) says otherwise.
    pub fn from_client(http: HttpClient, model: impl Into<String>, compat: Compatibility) -> Self {
        Self::from_parts(http, model.into(), compat, PATH.to_owned())
    }

    pub(crate) fn from_parts(
        http: HttpClient,
        model: String,
        compat: Compatibility,
        path: String,
    ) -> Self {
        let infer_responses =
            compat.provider == "openai" || compat.provider == crate::AZURE_PROVIDER;
        Self {
            http,
            model,
            compat,
            responses_path: responses::path_for(&path),
            path,
            stream_path: None,
            extra: Map::new(),
            profile: None,
            profile_lookup: chat_completions_profile,
            use_responses_api: None,
            infer_responses,
            use_previous_response_id: false,
            output_version: None,
            responses_http: None,
            include_response_headers: false,
            stream_chunk_timeout: if compat.stream_chunk_timeout {
                crate::stream_chunk_timeout(
                    std::env::var("LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S").ok().as_deref(),
                )
            } else {
                None
            },
            tiktoken_model_name: None,
            custom_get_token_ids: None,
            connection: None,
            headers: Map::new(),
            arguments: Map::new(),
            is_chat_openai: false,
        }
    }

    /// Remembers the settings of the client for `llm_string`.
    pub(crate) fn with_connection(mut self, config: &HttpConfig) -> Self {
        self.connection = Some(Connection::of(config));
        self
    }

    /// Records a constructor argument of the LangChain Python class, under
    /// its field name, for [`llm_string`](ChatModel::llm_string) only: it
    /// changes no request. Use it for what Python serializes but cannot be
    /// told from the settings here, such as `max_retries` given as its
    /// default, `stop` given as `[]`, or `openai_api_base` given as OpenAI's
    /// own address. It wins over the model's other
    /// settings.
    #[must_use]
    pub fn with_constructor_argument(mut self, name: impl Into<String>, value: Value) -> Self {
        let name = name.into();
        let name = if name == "max_retries" { EXPLICIT_RETRIES.to_owned() } else { name };
        self.arguments.insert(name, value);
        self
    }

    /// The constructor arguments of the model's LangChain Python class, for
    /// the `llm_string` of integrations built on this model (see
    /// [`crate::llm_string`]): `base_url`, `request_timeout` (in seconds),
    /// `max_retries` and `default_headers` of the client, the body fields,
    /// and `settings` (see [`ChatModel::llm_string`]). `None` for a client
    /// made by the caller, or for settings no constructor takes.
    pub fn constructor_arguments(&self, settings: &ChatRequest) -> Option<Arguments> {
        let connection = self.connection.as_ref()?;
        if !crate::llm_string::constructor_takes(settings) {
            return None;
        }
        let mut out = Map::new();
        out.insert("model_name".into(), self.model.clone().into());
        out.insert("base_url".into(), connection.base_url.clone().into());
        if let Some(timeout) = connection.timeout {
            out.insert("request_timeout".into(), timeout.as_secs_f64().into());
        }
        out.insert("max_retries".into(), connection.max_retries.into());
        if !self.headers.is_empty() {
            out.insert("default_headers".into(), self.headers.clone().into());
        }
        out.extend(self.extra.iter().map(|(name, value)| (name.clone(), value.clone())));
        let flags = [
            ("use_responses_api", self.use_responses_api),
            ("use_previous_response_id", self.use_previous_response_id.then_some(true)),
            ("include_response_headers", self.include_response_headers.then_some(true)),
        ];
        out.extend(flags.into_iter().filter_map(|(name, v)| Some((name.to_owned(), v?.into()))));
        if let Some(version) = &self.output_version {
            out.insert("output_version".into(), version.clone().into());
        }
        if let Some(name) = &self.tiktoken_model_name {
            out.insert("tiktoken_model_name".into(), name.clone().into());
        }
        out.extend(self.arguments.iter().map(|(name, value)| (name.clone(), value.clone())));
        if let Some(Value::Object(options)) = settings.provider_options.get(self.compat.provider) {
            let own = [crate::DEFER_LOADING, crate::SERVER_TOOLS, LEAVE_STRICT_UNSET];
            if options.keys().any(|name| own.contains(&name.as_str())) {
                return None;
            }
            out.extend(options.iter().map(|(name, value)| (name.clone(), value.clone())));
        }
        let set = [
            (
                "temperature",
                settings.temperature.map(langchain_core::language_models::python_float),
            ),
            ("max_tokens", settings.max_tokens.map(Value::from)),
            ("stop", (!settings.stop.is_empty()).then(|| Value::from(settings.stop.clone()))),
            ("parallel_tool_calls", settings.parallel_tool_calls.map(Value::from)),
            ("logprobs", settings.logprobs.map(Value::from)),
            ("top_logprobs", settings.top_logprobs.map(Value::from)),
            ("reasoning_effort", settings.reasoning_effort.clone().map(Value::from)),
        ];
        out.extend(set.into_iter().filter_map(|(name, v)| Some((name.to_owned(), v?))));
        Some(Arguments::new(out))
    }

    /// `ChatOpenAI`'s `llm_string` in the environment `env`.
    pub(crate) fn chat_openai_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
        env: Env<'_>,
    ) -> Option<String> {
        let own_paths = self.path == PATH
            && self.stream_path.is_none()
            && self.responses_path == responses::path_for(PATH);
        if !self.is_chat_openai || !own_paths {
            return None;
        }
        let mut arguments = self
            .constructor_arguments(settings)?
            .organization_from_headers()
            .organization_from_env(env)
            .base_url("openai_api_base", BASE_URL, &["OPENAI_API_BASE"], None, env)?
            .or_env("openai_proxy", "OPENAI_PROXY", env)
            .base_chat_openai(&[], env)?;
        if ["stream_usage", "openai_proxy", "openai_api_base"]
            .iter()
            .all(|name| arguments.get(name).is_none())
            && env("OPENAI_BASE_URL").is_none()
        {
            arguments = arguments.set("stream_usage", true);
        }
        let model = arguments
            .serialized(&["langchain", "chat_models", "openai"], "ChatOpenAI")
            .secret("openai_api_key", API_KEY_VARIABLE);
        Binding::BASE_OPENAI.serialized(model, call, self.compat.provider)
    }

    /// LangChain's `include_response_headers`: the HTTP headers of the reply
    /// go in `response_metadata["headers"]` (of the first chunk when
    /// streaming), lowercase names to values, repeated headers joined with
    /// `", "`.
    #[must_use]
    pub fn with_response_headers(mut self, include: bool) -> Self {
        self.include_response_headers = include;
        self
    }

    /// Posts JSON and reads the JSON reply, with its headers when
    /// `include_response_headers` is set.
    async fn post<R: serde::de::DeserializeOwned>(
        &self,
        http: &HttpClient,
        path: &str,
        body: &impl serde::Serialize,
    ) -> Result<(R, Option<Value>)> {
        if !self.include_response_headers {
            return Ok((http.post_json(path, body).await?, None));
        }
        let bytes = serde_json::to_vec(body).map_err(|e| Error::InvalidInput(e.to_string()))?;
        let raw = http.send_raw("POST", path, Some(("application/json", bytes.into()))).await?;
        let reply = serde_json::from_slice(&raw.body).map_err(|e| {
            Error::Parse(format!("unexpected {} response: {e}", self.compat.provider))
        })?;
        Ok((reply, Some(headers_value(raw.headers))))
    }

    /// Opens a stream, with its headers when `include_response_headers` is set.
    async fn open(
        &self,
        http: &HttpClient,
        path: &str,
        body: &impl serde::Serialize,
    ) -> Result<(langchain_http::ByteStream, Option<Value>)> {
        if !self.include_response_headers {
            return Ok((http.post_stream(path, body).await?, None));
        }
        let (headers, bytes) = http.post_stream_with_headers(path, body).await?;
        Ok((bytes, Some(headers_value(headers))))
    }

    /// `BaseChatOpenAI`'s `stream_chunk_timeout`, in seconds: the longest
    /// wait for a stream to open (retries included) and for each event of
    /// it, after which the stream fails with
    /// [`Error::StreamChunkTimeout`]. `None` or `0` turns it off; a
    /// negative value falls back to the default
    /// (`LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S`, else 120) with a warning,
    /// as `_validate_stream_chunk_timeout` does.
    #[must_use]
    pub fn with_stream_chunk_timeout(mut self, seconds: Option<f64>) -> Self {
        let seconds = match seconds {
            Some(value) if value < 0.0 => {
                let fallback = crate::stream_chunk_timeout(
                    std::env::var("LANGCHAIN_OPENAI_STREAM_CHUNK_TIMEOUT_S").ok().as_deref(),
                );
                tracing::warn!(
                    "Invalid `stream_chunk_timeout={}` (negative); falling back to {}. Pass \
                     `None` or `0` to disable.",
                    langchain_core::utils::python::repr_float(value),
                    fallback.map_or_else(
                        || "0.0".to_owned(),
                        |d| langchain_core::utils::python::repr_float(d.as_secs_f64())
                    ),
                );
                self.stream_chunk_timeout = fallback;
                return self;
            }
            Some(value) => value,
            None => 0.0,
        };
        self.stream_chunk_timeout = (seconds > 0.0 && seconds.is_finite())
            .then(|| std::time::Duration::from_secs_f64(seconds));
        self
    }

    /// Opens a stream and reads its events, within `stream_chunk_timeout`.
    async fn open_events(
        &self,
        http: &HttpClient,
        path: &str,
        body: &impl serde::Serialize,
    ) -> Result<(
        futures::stream::BoxStream<'static, Result<langchain_http::SseEvent>>,
        Option<Value>,
    )> {
        let max = http.max_response_bytes();
        let Some(timeout) = self.stream_chunk_timeout else {
            let (bytes, headers) = self.open(http, path, body).await?;
            return Ok((decode_sse(bytes, max), headers));
        };
        let model = self.model.clone();
        let fired = move |chunks_received: u64| {
            tracing::warn!(
                source = "stream_chunk_timeout",
                timeout_s = timeout.as_secs_f64(),
                model_name = %model,
                chunks_received,
                "langchain_openai.stream_chunk_timeout fired"
            );
            Error::StreamChunkTimeout {
                timeout,
                model_name: Some(model.clone()).filter(|m| !m.is_empty()),
                chunks_received,
            }
        };
        // `_await_stream_open`: the SDK's retries and their waits included.
        let (bytes, headers) = tokio::time::timeout(timeout, self.open(http, path, body))
            .await
            .map_err(|_| fired(0))??;
        // `_astream_with_chunk_timeout`: parsed events only, so keepalive
        // comments do not reset it.
        let events = futures::stream::unfold(
            (decode_sse(bytes, max), 0u64, false),
            move |(mut events, received, stopped)| {
                let fired = fired.clone();
                async move {
                    if stopped {
                        return None;
                    }
                    match tokio::time::timeout(timeout, futures::StreamExt::next(&mut events)).await
                    {
                        Ok(Some(event)) => Some((event, (events, received + 1, false))),
                        Ok(None) => None,
                        Err(_) => Some((Err(fired(received)), (events, received, true))),
                    }
                }
            },
        );
        Ok((Box::pin(events), headers))
    }

    /// Sends Responses API requests with `http` to `path` instead, for
    /// servers that put that API elsewhere, such as Azure OpenAI's dated API.
    pub(crate) fn with_responses_client(mut self, http: HttpClient, path: String) -> Self {
        self.responses_http = Some(http);
        self.responses_path = path;
        self
    }

    /// LangChain's `use_responses_api`: `true` sends every request to the
    /// Responses API (`/responses`), `false` to Chat Completions. Without
    /// it, OpenAI and Azure OpenAI models use the Responses API as
    /// `BaseChatOpenAI` decides: for an `output_version` of
    /// `"responses/v1"`, the `reasoning`, `include`, `truncation` or
    /// `context_management` body fields, [`with_previous_response_id`](Self::with_previous_response_id),
    /// models served only there (`gpt-5-pro`, `…-codex`, ...), and requests
    /// with hosted tools or with `previous_response_id`, `text` or the
    /// fields above among their provider options. Other servers use Chat
    /// Completions unless this is `true`.
    #[must_use]
    pub fn with_responses_api(mut self, use_responses_api: bool) -> Self {
        self.use_responses_api = Some(use_responses_api);
        self
    }

    /// LangChain's `use_previous_response_id`: requests go to the Responses
    /// API with `previous_response_id` set to the id of the last reply whose
    /// `response_metadata["id"]` starts with `resp_`, and only the messages
    /// after that reply.
    #[must_use]
    pub fn with_previous_response_id(mut self, use_previous_response_id: bool) -> Self {
        self.use_previous_response_id = use_previous_response_id;
        self
    }

    /// LangChain's `output_version`. Replies are always LangChain's v1
    /// standard content blocks here (what Python's `content_blocks`
    /// returns); `"responses/v1"` also routes requests to the Responses API,
    /// as in LangChain.
    #[must_use]
    pub fn with_output_version(mut self, version: impl Into<String>) -> Self {
        self.output_version = Some(version.into());
        self
    }

    /// LangChain's `n`: how many choices Chat Completions makes. Replies are
    /// the first choice, as LangChain's `invoke` returns; all choices come
    /// from [`generate_choices`](Self::generate_choices). `n` below 1 is an
    /// error, as in LangChain.
    pub fn with_n(self, n: u32) -> Result<Self> {
        self.with_body_field("n", n.into())
    }

    /// Every choice of a Chat Completions reply (LangChain's `generations`
    /// of `generate`), for `n` above 1. Each has the response's usage.
    /// Responses API requests have one reply.
    pub async fn generate_choices(&self, request: &ChatRequest) -> Result<Vec<AiMessage>> {
        let routing = self.routing(request)?;
        if routing {
            return Ok(vec![self.generate(request).await?]);
        }
        let fields = self.fields_for(request, false)?;
        let body = WireRequest::new(&self.model, request, false, &self.compat, &fields)?;
        let response: WireResponse = self.http.post_json(&self.path, &body).await?;
        response.into_messages(&self.compat)
    }

    /// Request-level body fields: the provider options other than the
    /// crate's own, LangChain's invoke kwargs.
    fn request_fields(&self, request: &ChatRequest) -> Map<String, Value> {
        let Some(Value::Object(options)) = request.provider_options.get(self.compat.provider)
        else {
            return Map::new();
        };
        options
            .iter()
            .filter(|(k, v)| {
                !v.is_null()
                    && !matches!(k.as_str(), crate::DEFER_LOADING | crate::SERVER_TOOLS)
                    && k.as_str() != LEAVE_STRICT_UNSET
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Whether the request goes to the Responses API.
    fn routing(&self, request: &ChatRequest) -> Result<bool> {
        let options = ProviderOptions::of(request, self.compat.provider)?;
        let request_fields = self.request_fields(request);
        let routing = responses::Routing {
            use_responses_api: self.use_responses_api,
            infer: self.infer_responses,
            output_version: self.output_version.as_deref(),
            use_previous_response_id: self.use_previous_response_id,
            model: &self.model,
            body_fields: &self.extra,
            request_fields: &request_fields,
            server_tools: options.server_tools,
        };
        Ok(routing.uses_responses(request))
    }

    /// Model-level body fields with the request-level ones on top, for
    /// Chat Completions (`responses: false`) or the Responses API.
    fn fields_for(
        &self,
        request: &ChatRequest,
        responses: bool,
    ) -> Result<Cow<'_, Map<String, Value>>> {
        let request_fields = self.request_fields(request);
        if request_fields.is_empty() {
            return Ok(Cow::Borrowed(&self.extra));
        }
        let reserved = if responses { RESPONSES_RESERVED } else { RESERVED_FIELDS };
        let mut fields = self.extra.clone();
        for (name, value) in request_fields {
            if !reserved.contains(&name.as_str()) && !SETTINGS.contains(&name.as_str()) {
                fields.insert(name, value);
            }
        }
        Ok(Cow::Owned(fields))
    }

    /// The Responses payload of a request.
    fn responses_payload(&self, request: &ChatRequest, stream: bool) -> Result<Map<String, Value>> {
        let options = ProviderOptions::of(request, self.compat.provider)?;
        let request_fields: Map<String, Value> = self
            .request_fields(request)
            .into_iter()
            .filter(|(k, _)| {
                !RESPONSES_RESERVED.contains(&k.as_str()) && !SETTINGS.contains(&k.as_str())
            })
            .collect();
        let parts = responses::request::Parts {
            model: &self.model,
            request,
            stream,
            compat: &self.compat,
            body_fields: &self.extra,
            request_fields: &request_fields,
            server_tools: options.server_tools,
            deferred: &options.deferred,
            use_previous_response_id: self.use_previous_response_id,
            default_strict_off: !request
                .provider_options
                .get(self.compat.provider)
                .and_then(|o| o.get(LEAVE_STRICT_UNSET))
                .is_some_and(|v| v.as_bool() == Some(true)),
        };
        responses::request::payload(&parts)
    }

    /// LangChain's `tiktoken_model_name`: the model name whose tiktoken
    /// encoding and message format token counts use instead of the model's
    /// own, for names tiktoken does not know (such as Azure deployments).
    #[must_use]
    pub fn with_tiktoken_model_name(mut self, name: impl Into<String>) -> Self {
        self.tiktoken_model_name = Some(name.into());
        self
    }

    /// LangChain's `custom_get_token_ids`: the tokenizer
    /// [`get_token_ids`](Self::get_token_ids) uses instead of tiktoken.
    #[must_use]
    pub fn with_custom_get_token_ids(mut self, tokenizer: TokenIdsFn) -> Self {
        self.custom_get_token_ids = Some(tokenizer);
        self
    }

    /// The model name token counts use, `_get_encoding_model`'s.
    fn encoding_model(&self) -> &str {
        self.tiktoken_model_name.as_deref().unwrap_or(&self.model)
    }

    /// The tokens of `text`, LangChain's `get_token_ids`: the custom
    /// tokenizer's, or else tiktoken's for the model (the model name's
    /// encoding, else `o200k_base` for `gpt-4o`, `gpt-4.1`, `gpt-5` and
    /// `gpt-6` models and `cl100k_base` for others).
    ///
    /// # Errors
    ///
    /// Text with a special token such as `<|endoftext|>`, which tiktoken
    /// refuses.
    #[cfg(feature = "tiktoken")]
    pub fn get_token_ids(&self, text: &str) -> Result<Vec<u32>> {
        if let Some(custom) = &self.custom_get_token_ids {
            return Ok(custom(text));
        }
        tokens::encode(tokens::encoding_for_model(self.encoding_model())?, text)
    }

    /// The number of tokens of `text`, LangChain's `get_num_tokens`.
    ///
    /// # Errors
    ///
    /// As [`get_token_ids`](Self::get_token_ids).
    #[cfg(feature = "tiktoken")]
    pub fn get_num_tokens(&self, text: &str) -> Result<usize> {
        self.get_token_ids(text).map(|ids| ids.len())
    }

    /// LangChain's `get_num_tokens_from_messages(messages, tools,
    /// allow_fetching_images=...)`: OpenAI's per-message formula over the
    /// messages as Chat Completions receives them, with tiktoken. Tool
    /// schemas are not counted (with LangChain's warning); tool call names
    /// and arguments are. An image costs 85 tokens at `detail: "low"`,
    /// else is sized (fetched through an SSRF-safe client when
    /// `allow_fetching_images`, failures ignored, or decoded from a
    /// `data:image` URL) and counted by OpenAI's tiling rule. Files are not
    /// counted, with a warning. The custom tokenizer is not used, as in
    /// LangChain.
    ///
    /// # Errors
    ///
    /// Models other than `gpt-3.5-turbo…`, `gpt-4…`, `gpt-5…`, `gpt-6…`,
    /// `o1…`, `o3…` and `o4…`; content blocks LangChain does not count
    /// (such as audio); text with a special token; an inline image that
    /// cannot be read.
    #[cfg(feature = "tiktoken")]
    pub async fn get_num_tokens_from_messages_with(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
        allow_fetching_images: bool,
    ) -> Result<u64> {
        if tools.is_some() {
            tracing::warn!("Counting tokens in tool schemas is not yet supported. Ignoring tools.");
        }
        let dicts = messages
            .iter()
            .map(|m| request::message_dict(m, &self.compat))
            .collect::<Result<Vec<_>>>()?;
        tokens::count_message_dicts(self.encoding_model(), &dicts, allow_fetching_images).await
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is OpenAI's data for the
    /// model name, with `mid_conversation_tools` off since requests go
    /// through Chat Completions.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Finds the default profile with `lookup` instead of OpenAI's data, for
    /// integrations built on this model, as LangChain's integrations override
    /// `_resolve_model_profile`. A profile set with
    /// [`with_profile`](Self::with_profile) still wins.
    #[must_use]
    pub fn with_profile_lookup(mut self, lookup: ProfileLookup) -> Self {
        self.profile_lookup = lookup;
        self
    }

    /// Sends requests to `path` after the base URL instead of
    /// `/chat/completions`, for servers that put the API elsewhere. It must
    /// start with `/` and may end with a query, such as `/chat?version=1`.
    pub fn with_path(mut self, path: impl Into<String>) -> Result<Self> {
        self.path = checked_path(path.into())?;
        self.responses_path = responses::path_for(&self.path);
        Ok(self)
    }

    /// Sends Responses API requests to `path` after the base URL instead of
    /// `/responses`. The rules of [`with_path`](Self::with_path) apply.
    pub fn with_responses_path(mut self, path: impl Into<String>) -> Result<Self> {
        self.responses_path = checked_path(path.into())?;
        Ok(self)
    }

    /// Sends streaming requests to their own `path`, for servers with a
    /// separate streaming endpoint. The rules of [`with_path`](Self::with_path) apply.
    pub fn with_stream_path(mut self, path: impl Into<String>) -> Result<Self> {
        self.stream_path = Some(checked_path(path.into())?);
        Ok(self)
    }

    /// Sends a header with every request, such as an attribution header.
    /// `name` must be lowercase ASCII letters, digits and `-`.
    pub fn with_header(mut self, name: &'static str, value: &str) -> Result<Self> {
        let valid = !name.is_empty()
            && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if !valid {
            return Err(Error::Config(format!("`{name}` is not a valid lowercase header name")));
        }
        self.http = self.http.with_header(name, value)?;
        self.headers.insert(name.to_owned(), value.into());
        Ok(self)
    }

    /// The body field set with [`with_body_field`](Self::with_body_field).
    pub fn body_field(&self, name: &str) -> Option<&Value> {
        self.extra.get(name)
    }

    /// Whether a header with this name (any case) is sent with every request,
    /// such as one set with [`with_header`](Self::with_header).
    pub fn has_header(&self, name: &str) -> bool {
        self.http.has_header(name)
    }

    /// Sends a body field with every request, for server options this crate
    /// does not model, such as `top_p` (LangChain's `model_kwargs`). Fields
    /// the crate sets itself (`model`, `messages`, `tools`, `max_tokens`,
    /// ...) are refused with [`Error::Config`]. `parallel_tool_calls`,
    /// `logprobs`, `top_logprobs` and `reasoning_effort` set here are
    /// replaced by a request's own values.
    ///
    /// The `BaseChatOpenAI` settings `use_responses_api`,
    /// `use_previous_response_id` (booleans) and `output_version` (a
    /// string) given here are not sent but set as their `with_…` methods
    /// do, and `n` must be at least 1, so that `init_chat_model` keyword
    /// arguments work as in LangChain.
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        if RESERVED_FIELDS.contains(&name.as_str()) {
            return Err(Error::Config(format!("the body field `{name}` is set by the request")));
        }
        let wrong_type = || Error::Config(format!("`{name}` has the wrong type"));
        match name.as_str() {
            "use_responses_api" => {
                self.use_responses_api = match value {
                    Value::Null => None,
                    Value::Bool(b) => Some(b),
                    _ => return Err(wrong_type()),
                };
                return Ok(self);
            }
            "use_previous_response_id" => {
                self.use_previous_response_id = value.as_bool().ok_or_else(wrong_type)?;
                return Ok(self);
            }
            "include_response_headers" => {
                self.include_response_headers = value.as_bool().ok_or_else(wrong_type)?;
                return Ok(self);
            }
            "output_version" => {
                self.output_version = match value {
                    Value::Null => None,
                    Value::String(s) => Some(s),
                    _ => return Err(wrong_type()),
                };
                return Ok(self);
            }
            "n" if value.as_i64().is_some_and(|n| n < 1) => {
                return Err(Error::Config("n must be at least 1.".into()));
            }
            _ => {}
        }
        self.extra.insert(name, value);
        Ok(self)
    }
}

#[async_trait]
impl ChatModel for ChatOpenAi {
    fn provider(&self) -> &str {
        self.compat.provider
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    /// The profile set with [`with_profile`](Self::with_profile), or else the
    /// default for the model name.
    fn profile(&self) -> Option<ModelProfile> {
        self.profile.clone().or_else(|| (self.profile_lookup)(&self.model))
    }

    /// As [`Compatibility::native_structured_output`] says.
    fn supports_native_structured_output(&self) -> bool {
        self.compat.native_structured_output
    }

    /// As [`Compatibility::structured_output`] says, except that, as in
    /// `BaseChatOpenAI.with_structured_output`, `json_schema` falls back to
    /// function calling for models without OpenAI's Structured Outputs
    /// (`gpt-3…`, `gpt-4-…` and `gpt-4`).
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        let mut style = self.compat.structured_output;
        let legacy = self.model.starts_with("gpt-3")
            || self.model.starts_with("gpt-4-")
            || self.model == "gpt-4";
        if style.openai_refusals && legacy {
            // The default method resolves through this too.
            style.json_schema = Some(StructuredOutputMethod::FunctionCalling);
        }
        style
    }

    /// `ChatOpenAI`'s; `None` for a model of another server, for output
    /// schemas (whose Python form depends on how the schema was written),
    /// and while the LangSmith gateway is on.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.chat_openai_string(call, settings, &process_env)
    }

    /// As [`Compatibility::media_types`] says.
    fn supports_media(&self, media_type: &str) -> bool {
        self.compat.media_types.contains(&media_type)
    }

    /// [`get_num_tokens_from_messages_with`](Self::get_num_tokens_from_messages_with),
    /// images fetched.
    #[cfg(feature = "tiktoken")]
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.get_num_tokens_from_messages_with(messages, tools, true).await
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        if self.routing(request)? {
            let payload = self.responses_payload(request, false)?;
            let http = self.responses_http.as_ref().unwrap_or(&self.http);
            let (response, headers): (Value, _) =
                self.post(http, &self.responses_path, &payload).await?;
            let parse_json = request.output_schema.is_some();
            let mut reply = responses::output::message(response, self.compat.provider, parse_json)?;
            if let Some(headers) = headers {
                reply.response_metadata.insert("headers".into(), headers);
            }
            return Ok(reply);
        }
        let fields = self.fields_for(request, false)?;
        let body = WireRequest::new(&self.model, request, false, &self.compat, &fields)?;
        let (response, headers): (WireResponse, _) =
            self.post(&self.http, &self.path, &body).await?;
        let mut reply = response.into_message(&self.compat)?;
        if let Some(headers) = headers {
            reply.response_metadata.insert("headers".into(), headers);
        }
        Ok(reply)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        if self.routing(request)? {
            let payload = self.responses_payload(request, true)?;
            let http = self.responses_http.as_ref().unwrap_or(&self.http);
            let (events, headers) = self.open_events(http, &self.responses_path, &payload).await?;
            let decoder = responses::stream::Decoder::new(
                self.compat.provider,
                request.output_schema.is_some(),
            );
            return Ok(chunk_stream(events, WithHeaders { decoder, headers }));
        }
        let fields = self.fields_for(request, false)?;
        let body = WireRequest::new(&self.model, request, true, &self.compat, &fields)?;
        let path = self.stream_path.as_deref().unwrap_or(&self.path);
        let (events, headers) = self.open_events(&self.http, path, &body).await?;
        let max = self.http.max_response_bytes();
        let decoder = Decoder::new(self.compat, max);
        Ok(chunk_stream(events, WithHeaders { decoder, headers }))
    }
}

impl ChatOpenAi {
    /// A streamed Responses API request whose payload `edit` changes
    /// before it is sent, for models built on this one.
    pub(crate) async fn stream_responses_with(
        &self,
        request: &ChatRequest,
        edit: impl FnOnce(&mut Map<String, Value>),
    ) -> Result<ChunkStream> {
        let mut payload = self.responses_payload(request, true)?;
        edit(&mut payload);
        let http = self.responses_http.as_ref().unwrap_or(&self.http);
        let (events, headers) = self.open_events(http, &self.responses_path, &payload).await?;
        let decoder =
            responses::stream::Decoder::new(self.compat.provider, request.output_schema.is_some());
        Ok(chunk_stream(events, WithHeaders { decoder, headers }))
    }
}

/// A path may not leave the base URL's host or carry a fragment.
fn checked_path(path: String) -> Result<String> {
    let valid = path.starts_with('/')
        && !path.starts_with("//")
        && !path.contains("..")
        && path.chars().all(|c| c.is_ascii_graphic() && c != '#' && c != '\\');
    if valid {
        Ok(path)
    } else {
        Err(Error::Config("the path must start with `/` and hold no spaces, `..` or `#`".into()))
    }
}

/// Response headers as LangChain's `dict(headers)`: lowercase names, values
/// of repeated headers joined with `", "`.
fn headers_value(headers: Vec<(String, String)>) -> Value {
    let mut out = Map::new();
    for (name, value) in headers {
        let name = name.to_ascii_lowercase();
        match out.get_mut(&name) {
            Some(Value::String(existing)) => {
                existing.push_str(", ");
                existing.push_str(&value);
            }
            _ => {
                out.insert(name, Value::String(value));
            }
        }
    }
    Value::Object(out)
}

/// Puts the reply's headers in the response metadata of the first chunk.
struct WithHeaders<D> {
    decoder: D,
    headers: Option<Value>,
}

impl<D: langchain_http::ChunkDecoder> langchain_http::ChunkDecoder for WithHeaders<D> {
    type Event = D::Event;

    fn decode(
        &mut self,
        event: D::Event,
    ) -> Result<Option<langchain_core::messages::AiMessageChunk>> {
        let mut chunk = self.decoder.decode(event)?;
        if let Some(chunk) = &mut chunk
            && let Some(headers) = self.headers.take()
        {
            chunk.response_metadata.insert("headers".into(), headers);
        }
        Ok(chunk)
    }

    fn is_done(&self) -> bool {
        self.decoder.is_done()
    }

    fn may_end(&self) -> bool {
        self.decoder.may_end()
    }
}
