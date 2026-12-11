//! Chat Completions.

mod request;
mod response;
mod stream;

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use serde_json::{Map, Value};

use crate::profiles::{ProfileLookup, chat_completions_profile};
use crate::{API_KEY_VARIABLE, BASE_URL, Compatibility, client};
use request::{RESERVED_FIELDS, WireRequest};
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
}

impl ChatOpenAi {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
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
        Self::compatible(model, api_key, config, Compatibility::openai())
    }

    /// Creates a model for a compatible server that differs as `compat` says.
    /// The key is sent as `Authorization: Bearer`.
    pub fn compatible(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
        compat: Compatibility,
    ) -> Result<Self> {
        let http = client(compat.provider, api_key, config)?;
        Ok(Self::from_parts(http, model.into(), compat, PATH.to_owned()))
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
        Self {
            http,
            model,
            compat,
            path,
            stream_path: None,
            extra: Map::new(),
            profile: None,
            profile_lookup: chat_completions_profile,
        }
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
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        if RESERVED_FIELDS.contains(&name.as_str()) {
            return Err(Error::Config(format!("the body field `{name}` is set by the request")));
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

    /// As [`Compatibility::media_types`] says.
    fn supports_media(&self, media_type: &str) -> bool {
        self.compat.media_types.contains(&media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let body = WireRequest::new(&self.model, request, false, &self.compat, &self.extra)?;
        let response: WireResponse = self.http.post_json(&self.path, &body).await?;
        response.into_message(&self.compat)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, true, &self.compat, &self.extra)?;
        let path = self.stream_path.as_deref().unwrap_or(&self.path);
        let bytes = self.http.post_stream(path, &body).await?;
        let max = self.http.max_response_bytes();
        let events = decode_sse(bytes, max);
        Ok(chunk_stream(events, Decoder::new(self.compat, max)))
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
