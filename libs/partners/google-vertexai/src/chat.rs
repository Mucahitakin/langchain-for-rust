//! `generateContent` on Vertex AI.

use async_trait::async_trait;
use langchain_core::language_models::{
    ModelProfile, StructuredOutputMethod, StructuredOutputStyle, StructuredToolChoice,
};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result};
use langchain_google_genai::gemini::{
    Downloads, GeminiRequest, GeminiResponse, GeminiSettings, GeminiStreamDecoder, vertex_gcs_uris,
};
use langchain_http::{HttpClient, HttpConfig, chunk_stream, decode_sse};
use serde_json::{Map, Value};

use crate::{GoogleCredentials, PROVIDER, Target, endpoint, llm_string, profiles};

/// The Cloud Storage JSON API.
pub const STORAGE_URL: &str = "https://storage.googleapis.com/storage/v1";

fn storage_client(
    source: &std::sync::Arc<GoogleCredentials>,
    config: HttpConfig,
) -> Result<HttpClient> {
    Ok(HttpClient::new(PROVIDER, config)?.with_token_source(
        "authorization",
        "Bearer ",
        std::sync::Arc::clone(source) as _,
    ))
}

/// `urllib.parse.quote(value, safe="")`, as the storage client encodes
/// bucket and object names.
fn quote(value: &str) -> String {
    let mut out = String::new();
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"_.-~".contains(&byte) {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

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
    /// The Cloud Storage JSON API, for the `contentType` of `gs://` images.
    storage: HttpClient,
    source: std::sync::Arc<GoogleCredentials>,
    model: String,
    resource: String,
    /// The profile set with `with_profile`.
    profile: Option<ModelProfile>,
    thinking_budget: Option<i64>,
    include_thoughts: Option<bool>,
    settings: GeminiSettings,
    /// `generation_config` given to the model, which is never sent.
    generation_config: Option<Map<String, Value>>,
    arguments: llm_string::Arguments,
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
        Self::from_target(Target::from_env(model.into())?)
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
        Self::from_target(target)
    }

    fn from_target(target: Target) -> Result<Self> {
        let storage = storage_client(&target.source, HttpConfig::new(STORAGE_URL))?;
        Ok(Self {
            http: target.http,
            storage,
            source: target.source,
            model: target.model,
            resource: target.resource,
            profile: None,
            thinking_budget: None,
            include_thoughts: None,
            settings: GeminiSettings::default(),
            generation_config: None,
            arguments: target.arguments,
        })
    }

    /// The Cloud Storage JSON API endpoint (default [`STORAGE_URL`]) and
    /// limits, for reading the `contentType` of `gs://` images as
    /// `ChatVertexAI` does (`storage.Blob.reload`).
    ///
    /// # Errors
    ///
    /// When the client cannot be built.
    pub fn with_storage_config(mut self, config: HttpConfig) -> Result<Self> {
        self.storage = storage_client(&self.source, config)?;
        Ok(self)
    }

    /// `ImageBytesLoader._blob_from_gcs(uri).content_type` of each `gs://`
    /// image (`objects.get` on the Cloud Storage JSON API).
    async fn gcs_content_types(&self, request: &ChatRequest) -> Result<Downloads> {
        #[derive(serde::Deserialize)]
        struct Object {
            #[serde(rename = "contentType", default)]
            content_type: Option<String>,
        }
        let mut types = Downloads::new();
        for uri in vertex_gcs_uris(&request.messages) {
            // `storage.Blob.from_uri`: the bucket, then the object name.
            let rest = uri.trim_start_matches("gs://");
            let (bucket, name) = rest.split_once('/').unwrap_or((rest, ""));
            let path = format!("/b/{}/o/{}", quote(bucket), quote(name));
            let object: Object = self.storage.get_json(&path).await?;
            types.insert(uri.to_owned(), (String::new(), object.content_type));
        }
        Ok(types)
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.profile = Some(profile);
        self
    }

    /// Sets how many tokens the model may think with, LangChain's
    /// `thinking_budget` (`0` turns thinking off where the model allows it).
    #[must_use]
    pub fn with_thinking_budget(mut self, budget: i64) -> Self {
        self.thinking_budget = Some(budget);
        self
    }

    /// Whether replies include the model's thought summaries, LangChain's
    /// `include_thoughts`.
    #[must_use]
    pub fn with_include_thoughts(mut self, include: bool) -> Self {
        self.include_thoughts = Some(include);
        self
    }

    /// Sets the generation settings beyond those of a request, such as
    /// `top_k`, `seed`, safety settings, labels, cached content or built-in
    /// tools (`google_search`, `google_search_retrieval`, `code_execution`,
    /// `retrieval`); see [`GeminiSettings`]. Per-call values go in the
    /// request's provider options under `"google_vertexai"`. As in
    /// `ChatVertexAI`, all tools are sent as one tool object, and a cache
    /// name that is not a resource name gets this model's project and
    /// location.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`](langchain_core::Error::InvalidInput) for a
    /// value out of range, with LangChain's message.
    pub fn with_settings(mut self, mut settings: GeminiSettings) -> Result<Self> {
        settings.validate()?;
        // LangChain's `_build_model_kwargs` moves an unknown constructor
        // argument to `model_kwargs`, which it never sends for this one.
        self.generation_config = settings.generation_config.take();
        if self.generation_config.is_some() {
            tracing::warn!(
                "WARNING! generation_config is not default parameter.\n                \
                 generation_config was transferred to model_kwargs.\n                Please \
                 confirm that generation_config is what you intended."
            );
        }
        self.settings = settings;
        Ok(self)
    }

    /// LangChain's `_prepare_request_gemini`.
    /// The number of tokens of `text`, LangChain's `get_num_tokens`: the
    /// `countTokens` API's `totalTokens` for a human message of the text.
    ///
    /// # Errors
    ///
    /// Transport and API errors.
    pub async fn get_num_tokens(&self, text: &str) -> Result<u64> {
        self.count_tokens(&[langchain_core::Message::human(text)]).await
    }

    /// `countTokens` on the contents `_parse_chat_history_gemini` gives for
    /// `messages` (system messages go to the system instruction, which is
    /// not sent), with the model's full name as `model`.
    async fn count_tokens(&self, messages: &[langchain_core::Message]) -> Result<u64> {
        #[derive(serde::Deserialize)]
        struct Count {
            #[serde(rename = "totalTokens", default)]
            total_tokens: u64,
        }
        let request = ChatRequest::new(messages.to_vec());
        let gcs = self.gcs_content_types(&request).await?;
        let gemini = serde_json::to_value(GeminiRequest::new_with_downloads(
            &request,
            PROVIDER,
            Some(&gcs),
        )?)
        .map_err(|e| langchain_core::Error::InvalidInput(e.to_string()))?;
        let contents = gemini.get("contents").cloned().unwrap_or_else(|| Value::Array(Vec::new()));
        let body = serde_json::json!({
            "model": self.resource.trim_start_matches('/'),
            "contents": contents,
        });
        let path = format!("{}:countTokens", self.resource);
        let count: Count = self.http.post_json(&path, &body).await?;
        Ok(count.total_tokens)
    }

    fn body<'a>(&self, request: &'a ChatRequest, gcs: &'a Downloads) -> Result<GeminiRequest<'a>> {
        let settings = self.settings.for_request(request, PROVIDER)?;
        let mut body = GeminiRequest::new_with_downloads(request, PROVIDER, Some(gcs))?
            .with_settings(&settings, &self.model, true)?
            .with_single_tool();
        let mut thinking = Map::new();
        if let Some(budget) = self.thinking_budget {
            thinking.insert("thinkingBudget".into(), budget.into());
        }
        if let Some(include) = self.include_thoughts {
            thinking.insert("includeThoughts".into(), include.into());
        }
        if !thinking.is_empty() {
            body = body.with_thinking_config(Value::Object(thinking));
        }
        // `projects/{p}/locations/{l}`, from the model's resource path.
        let scope = self
            .resource
            .trim_start_matches('/')
            .split("/publishers/")
            .next()
            .unwrap_or_default()
            .to_owned();
        Ok(body.map_cached_content(|name| {
            if name.starts_with("projects/") || name.contains("/cachedContents/") {
                name
            } else {
                format!("{scope}/cachedContents/{name}")
            }
        }))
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

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let given = self.settings.for_request(settings, PROVIDER).ok()?;
        self.settings.for_request(call, PROVIDER).ok()?;
        let model = self.arguments.serialized(
            &given,
            settings,
            self.generation_config.as_ref(),
            self.thinking_budget,
            self.include_thoughts,
        )?;
        Some(model.llm_string(llm_string::bound_kwargs(call)?, &call.stop))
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
            dict_schema_as_given: true,
            ..StructuredOutputStyle::LANGCHAIN_CORE
        }
    }

    /// Images, audio, video, PDF and plain text, as on the Gemini API.
    fn supports_media(&self, media_type: &str) -> bool {
        langchain_google_genai::gemini::supports_media(media_type)
    }

    /// `ChatVertexAI.get_num_tokens_from_messages`: one `countTokens` call
    /// for all the messages' contents, as
    /// [`get_num_tokens`](Self::get_num_tokens). Tools are ignored, with
    /// LangChain's warning when some are given.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        if tools.is_some_and(|tools| !tools.is_empty()) {
            tracing::warn!(
                "Tool token counting is not yet supported for ChatVertexAI. The tools parameter \
                 will be ignored."
            );
        }
        self.count_tokens(messages).await
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let path = format!("{}:generateContent", self.resource);
        let gcs = self.gcs_content_types(request).await?;
        let body = self.body(request, &gcs)?;
        let top = self.settings.for_request(request, PROVIDER)?.logprobs_top();
        let response: GeminiResponse = self.http.post_json(&path, &body).await?;
        response.into_message_with_logprobs(PROVIDER, top, true)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let path = format!("{}:streamGenerateContent?alt=sse", self.resource);
        // `_prepare_params(stream=True)` drops `candidate_count`.
        let gcs = self.gcs_content_types(request).await?;
        let body = self.body(request, &gcs)?.without_candidate_count();
        let bytes = self.http.post_stream(&path, &body).await?;
        let max = self.http.max_response_bytes();
        let top = self.settings.for_request(request, PROVIDER)?.logprobs_top();
        let decoder = GeminiStreamDecoder::new(PROVIDER, max).with_vertex_logprobs(top);
        Ok(chunk_stream(decode_sse(bytes, max), decoder))
    }
}
