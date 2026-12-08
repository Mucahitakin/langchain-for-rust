//! Messages API.

mod request;
mod response;
mod stream;

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};

use crate::{API_KEY_VARIABLE, BASE_URL, PROVIDER};
pub use request::Effort;
use request::{Options, WireRequest};
use response::WireResponse;
use stream::Decoder;

const PATH: &str = "/v1/messages";
const API_VERSION: &str = "2026-10-21";
const FALLBACK_BETA: &str = "server-side-fallback-2026-07-01";

/// A Claude model.
///
/// The API no longer accepts sampling parameters, so a request with a
/// `temperature` is rejected before it is sent; use [`Effort`] instead.
#[derive(Clone)]
pub struct ChatAnthropic {
    http: HttpClient,
    model: String,
    options: Options,
    /// Beta features sent in the `anthropic-beta` header.
    betas: Vec<String>,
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
        Ok(Self { http, model: model.into(), options: Options::default(), betas: Vec::new() })
    }

    /// Sets how much the model thinks and writes.
    #[must_use]
    pub fn with_effort(mut self, effort: Effort) -> Self {
        self.options.effort = Some(effort);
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

    fn supports_native_structured_output(&self) -> bool {
        true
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
        let body = WireRequest::new(&self.model, request, &self.options, false)?;
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response.into_message())
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, &self.options, true)?;
        let bytes = self.http.post_stream(PATH, &body).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(max)))
    }
}
