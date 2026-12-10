//! `generateContent` on Vertex AI.

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result};
use langchain_google_genai::gemini::{GeminiRequest, GeminiResponse, GeminiStreamDecoder};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};

use crate::{GoogleCredentials, PROVIDER, Target, endpoint, profiles};

/// A Gemini chat model on Vertex AI, for example `gemini-2.5-flash`.
///
/// The request and reply format is Gemini's, as in
/// `langchain-google-genai`: tools, tool choice, structured output (enforced
/// by the API), images, and streaming. Replies carry a
/// [`ContentBlock::Provider`](langchain_core::ContentBlock::Provider) block
/// named `google_vertexai` with the model's raw parts, including thought
/// signatures; keep it in the conversation, as multi-turn tool use needs it.
#[derive(Clone)]
pub struct ChatVertexAi {
    http: HttpClient,
    model: String,
    resource: String,
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
}

impl ChatVertexAi {
    /// Creates a model in `project` at `location` (such as `us-central1` or
    /// `global`). A `publishers/google/models/` or `models/` prefix is accepted.
    pub fn new(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: &GoogleCredentials,
    ) -> Result<Self> {
        let config = HttpConfig::new(endpoint(location)?);
        Self::with_config(model, project, location, credentials, config)
    }

    /// Creates a model from the environment: Application Default
    /// Credentials, `GOOGLE_CLOUD_PROJECT` (or the key's `project_id`) and
    /// `GOOGLE_CLOUD_LOCATION` (default `us-central1`).
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Ok(Self::from_target(Target::from_env(model.into())?))
    }

    /// Creates a model with custom limits or endpoint. `config.base_url` is
    /// the API root, such as `https://us-central1-aiplatform.googleapis.com/v1`
    /// (see [`endpoint`](crate::endpoint)); the project, location and model
    /// path is added to it.
    pub fn with_config(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: &GoogleCredentials,
        config: HttpConfig,
    ) -> Result<Self> {
        let target = Target::new(model.into(), project, location, credentials, config)?;
        Ok(Self::from_target(target))
    }

    fn from_target(target: Target) -> Self {
        Self { http: target.http, model: target.model, resource: target.resource, profile: None }
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }
}

#[async_trait]
impl ChatModel for ChatVertexAi {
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

    /// `ChatVertexAI.with_structured_output`: function calling naming the
    /// schema's tool, except with JSON mode, which sends the schema as
    /// `response_schema`; JSON schema is function calling.
    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        StructuredOutputStyle {
            tool_choice: StructuredToolChoice::Named,
            json_mode: Some(StructuredOutputMethod::JsonSchema),
            json_schema: Some(StructuredOutputMethod::FunctionCalling),
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    /// Images, audio, video, PDF and plain text, as on the Gemini API.
    fn supports_media(&self, media_type: &str) -> bool {
        langchain_google_genai::gemini::supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let path = format!("{}:generateContent", self.resource);
        let body = GeminiRequest::new(request, PROVIDER)?;
        let response: GeminiResponse = self.http.post_json(&path, &body).await?;
        response.into_message(PROVIDER)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let path = format!("{}:streamGenerateContent?alt=sse", self.resource);
        let bytes = self.http.post_stream(&path, &GeminiRequest::new(request, PROVIDER)?).await?;
        let max = self.http.max_response_bytes();
        Ok(chunk_stream(decode_sse(bytes, max), GeminiStreamDecoder::new(PROVIDER, max)))
    }
}
