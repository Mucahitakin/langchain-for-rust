//! Messages API.

mod request;
mod response;
mod stream;
mod transform;

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};

use crate::{API_KEY_VARIABLE, BASE_URL, PROVIDER, profiles};
pub use request::{Effort, Thinking, ThinkingDisplay};
use request::{Options, ProfileTraits, WireRequest};
use response::WireResponse;
use stream::Decoder;

const PATH: &str = "/v1/messages";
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
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
}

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
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("anthropic-version", API_VERSION)?
            .with_secret("x-api-key", "", api_key)?;
        let model = model.into();
        let options =
            Options { max_tokens: profiles::default_max_tokens(&model), ..Options::default() };
        Ok(Self { http, model, options, betas: Vec::new(), profile: None })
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
        if matches!(thinking, Thinking::Adaptive { display: Some(ThinkingDisplay::Updates) }) {
            self = self.with_beta(THINKING_UPDATES_BETA)?;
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
        self = self.with_beta(FALLBACK_BETA)?;
        self.options.refusal_fallback = true;
        Ok(self)
    }

    /// Turns on a beta feature, LangChain's `betas`: the names go,
    /// comma-separated, in the `anthropic-beta` header. For example
    /// `files-api-2025-04-14` for image and file blocks given by file id.
    pub fn with_beta(mut self, beta: &str) -> Result<Self> {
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
        true
    }

    /// `ChatAnthropic.with_structured_output`: function calling by default,
    /// forcing the schema's tool unless thinking is on or the model takes no
    /// forced tool choice (then the reply must call it), and JSON mode as an
    /// alias of JSON schema. `strict` is not passed on.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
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
        let body = WireRequest::new(&self.model, request, &self.options, self.traits(), false)?;
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response.into_message())
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, &self.options, self.traits(), true)?;
        let bytes = self.http.post_stream(PATH, &body).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(max)))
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
