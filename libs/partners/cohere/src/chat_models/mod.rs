//! Chat API v2.

mod llm_string;
mod request;
mod response;
mod stream;

use async_trait::async_trait;
use langchain_core::language_models::{
    StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use request::{Options, WireRequest};
use response::WireResponse;
use stream::Decoder;

use crate::{BASE_URL, PROVIDER, api_key_from_env, client};

const PATH: &str = "/v2/chat";

/// A Cohere Command model, such as `command-a-03-2025`.
///
/// Grounded answers: pass documents in the provider options (see the crate
/// documentation); the reply then carries citations, read with
/// [`citations`](crate::citations).
#[derive(Clone)]
pub struct ChatCohere {
    http: HttpClient,
    model: String,
    options: Options,
}

impl ChatCohere {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, HttpConfig::new(BASE_URL))
    }

    /// Creates a model with the key from `CO_API_KEY` or `COHERE_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &api_key_from_env()?)
    }

    /// Creates a model with a custom endpoint or limits, for example a
    /// private deployment.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let http = client(config, api_key)?;
        Ok(Self { http, model: model.into(), options: Options::default() })
    }

    /// Makes sampling repeatable, as far as the service allows.
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.options.seed = Some(seed);
        self
    }

    /// Samples only from the smallest set of tokens whose probabilities add
    /// up to `p` (0.01 to 0.99).
    #[must_use]
    pub fn with_top_p(mut self, p: f32) -> Self {
        self.options.p = Some(p);
        self
    }

    /// Samples only from the `k` most likely tokens (0 to 500; 0 turns it off).
    #[must_use]
    pub fn with_top_k(mut self, k: u32) -> Self {
        self.options.k = Some(k);
        self
    }

    /// Penalizes tokens by how often they already appeared (0 to 1).
    #[must_use]
    pub fn with_frequency_penalty(mut self, penalty: f32) -> Self {
        self.options.frequency_penalty = Some(penalty);
        self
    }

    /// Penalizes tokens that already appeared at all (0 to 1).
    #[must_use]
    pub fn with_presence_penalty(mut self, penalty: f32) -> Self {
        self.options.presence_penalty = Some(penalty);
        self
    }
}

#[async_trait]
impl ChatModel for ChatCohere {
    fn provider(&self) -> &str {
        PROVIDER
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.python_llm_string(call, settings)
    }

    fn supports_native_structured_output(&self) -> bool {
        true
    }

    /// `ChatCohere.with_structured_output`: JSON schema by default, function
    /// calling without a tool choice (a reply without the call parses to
    /// nothing), and JSON mode as a `json_object` response format.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        StructuredOutputStyle {
            default_method: StructuredOutputMethod::JsonSchema,
            tool_choice: StructuredToolChoice::Auto,
            json_mode: Some(StructuredOutputMethod::JsonMode),
            json_schema: Some(StructuredOutputMethod::JsonSchema),
            dict_schema_as_given: true,
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    fn supports_media(&self, _media_type: &str) -> bool {
        false
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let body = WireRequest::new(&self.model, request, &self.options, false)?;
        let response: WireResponse = self.http.post_json(PATH, &body).await?;
        Ok(response.into_message(&self.model))
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let body = WireRequest::new(&self.model, request, &self.options, true)?;
        let bytes = self.http.post_stream(PATH, &body).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), Decoder::new(self.model.clone(), max)))
    }
}
