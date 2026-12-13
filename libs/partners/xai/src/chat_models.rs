//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::{LEAVE_STRICT_UNSET, ModelProfile};
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::llm_string::{Binding, Env, one_forced_tool, process_env};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::Value;

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

/// An xAI chat model, for example `grok-4`.
#[derive(Clone)]
pub struct ChatXai(ChatOpenAi);

impl ChatXai {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, langchain_openai::sdk_http_config(BASE_URL))
    }

    /// Creates a model with the key from `XAI_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        ChatOpenAi::compatible(model, api_key, config, COMPAT)
            .map(|model| Self(model.with_profile_lookup(profiles::lookup)))
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(self, profile: ModelProfile) -> Self {
        Self(self.0.with_profile(profile))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`, for models that
    /// have it.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// See [`ChatOpenAi::with_constructor_argument`].
    #[must_use]
    pub fn with_constructor_argument(self, name: impl Into<String>, value: Value) -> Self {
        Self(self.0.with_constructor_argument(name, value))
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }
}

#[async_trait]
impl ChatModel for ChatXai {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.0.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.0.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.0.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.0.structured_output_style(request)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.0.supports_media(media_type)
    }

    /// `ChatXAI`'s; `None` where [`ChatOpenAi`] gives it, and for the request
    /// of function calling with `strict=True`, which Python marks and which
    /// here looks like a tool bound by hand.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.string(call, settings, &process_env)
    }

    /// `BaseChatOpenAI`'s tiktoken count, which `ChatXAI` inherits.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.0.get_num_tokens_from_messages(messages, tools).await
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        match self.without_rejected_stop(request) {
            Some(request) => self.0.generate(&request).await,
            None => self.0.generate(request).await,
        }
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        match self.without_rejected_stop(request) {
            Some(request) => self.0.stream(&request).await,
            None => self.0.stream(request).await,
        }
    }
}

impl ChatXai {
    /// `llm_string` in the environment `env`.
    fn string(&self, call: &ChatRequest, settings: &ChatRequest, env: Env<'_>) -> Option<String> {
        let marked = call
            .provider_options
            .get(COMPAT.provider)
            .is_some_and(|options| options.get(LEAVE_STRICT_UNSET).is_some());
        if !marked
            && call.strict.is_none()
            && call.parallel_tool_calls == Some(false)
            && one_forced_tool(call)
        {
            return None;
        }
        let arguments = self
            .0
            .constructor_arguments(settings)?
            .organization_from_headers()
            .base_url(
                "xai_api_base",
                BASE_URL,
                &["XAI_API_BASE"],
                Some("https://api.x.ai/v1/"),
                env,
            )?
            .or_env("openai_proxy", "OPENAI_PROXY", env)
            .or("stream_usage", true)
            .base_chat_openai(&["xai_api_base", "search_parameters"], env)?;
        let model = arguments
            .serialized(&["langchain_xai", "chat_models"], "ChatXAI")
            .secret("xai_api_key", API_KEY_VARIABLE);
        Binding::BASE_OPENAI.serialized(model, call, COMPAT.provider)
    }

    /// The request without `stop` when the model rejects it, as LangChain's
    /// `ChatXAI` drops it: the model's own profile data (not one set with
    /// [`with_profile`](Self::with_profile)) decides by `reasoning_output`;
    /// models without data are judged by name.
    fn without_rejected_stop(&self, request: &ChatRequest) -> Option<ChatRequest> {
        if request.stop.is_empty() {
            return None;
        }
        let model = self.0.model_name();
        let rejects_stop = match profiles::lookup(model) {
            Some(profile) => profile.reasoning_output.unwrap_or(false),
            None => model_rejects_stop(model),
        };
        rejects_stop.then(|| ChatRequest { stop: Vec::new(), ..request.clone() })
    }
}

/// Whether an xAI model without profile data rejects `stop`: every
/// `grok-3`, `grok-4` and `grok-code-fast` model does, as LangChain's
/// `_model_rejects_stop` says.
fn model_rejects_stop(model: &str) -> bool {
    model.starts_with("grok-3") || model.starts_with("grok-4") || model.contains("grok-code-fast")
}
