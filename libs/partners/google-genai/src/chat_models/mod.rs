//! `generateContent`.

pub(crate) mod request;
pub(crate) mod response;
pub(crate) mod stream;

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};

use crate::{BASE_URL, PROVIDER, api_key_from_env, client, model_name};
use request::WireRequest;
use response::WireResponse;
use stream::Decoder;

/// Prefix of tool call ids made up locally because the API sent none. Such
/// ids are never sent back.
const GENERATED_ID_PREFIX: &str = "lc_";

/// A Gemini chat model, for example `gemini-3.8-flash`.
///
/// Replies carry a [`ContentBlock::Provider`](langchain_core::ContentBlock::Provider)
/// block with the model's raw parts, including thought signatures. Keep it in
/// the conversation: it is sent back verbatim, which multi-turn tool use needs.
#[derive(Clone)]
pub struct ChatGoogleGenerativeAi {
    http: HttpClient,
    model: String,
}

impl ChatGoogleGenerativeAi {
    /// Creates a model with default settings. A `models/` prefix is accepted.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `GOOGLE_API_KEY`, or else `GEMINI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &api_key_from_env()?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Ok(Self { http: client(api_key, config)?, model: model_name(model)? })
    }
}

#[async_trait]
impl ChatModel for ChatGoogleGenerativeAi {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn supports_native_structured_output(&self) -> bool {
        true
    }

    /// Images, audio, video, PDF and plain text; see
    /// [`gemini::supports_media`](crate::gemini::supports_media).
    fn supports_media(&self, media_type: &str) -> bool {
        crate::gemini::supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let path = format!("/models/{}:generateContent", self.model);
        let body = WireRequest::new(request, PROVIDER)?;
        let response: WireResponse = self.http.post_json(&path, &body).await?;
        response.into_message(PROVIDER)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let path = format!("/models/{}:streamGenerateContent?alt=sse", self.model);
        let bytes = self.http.post_stream(&path, &WireRequest::new(request, PROVIDER)?).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(PROVIDER, max)))
    }
}
