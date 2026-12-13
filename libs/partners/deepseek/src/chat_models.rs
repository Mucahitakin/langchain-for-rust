//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Result, SecretString};
use langchain_openai::llm_string::{Binding, process_env};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::{Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, BETA_BASE_URL, COMPAT, profiles};

/// A DeepSeek chat model, for example `deepseek-chat` or `deepseek-reasoner`.
#[derive(Clone)]
pub struct ChatDeepSeek {
    inner: ChatOpenAi,
    /// The same model on the beta endpoint, for `strict` requests; only when
    /// `inner` uses the default base URL.
    beta: Option<Box<ChatOpenAi>>,
}

impl ChatDeepSeek {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, langchain_openai::sdk_http_config(BASE_URL))
    }

    /// Creates a model with the key from `DEEPSEEK_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        Self::build(model.into(), api_key, config, BASE_URL, BETA_BASE_URL)
    }

    /// The model, with a beta twin when `config` uses `default_base`.
    fn build(
        model: String,
        api_key: &SecretString,
        config: HttpConfig,
        default_base: &str,
        beta_base: &str,
    ) -> Result<Self> {
        let beta = if config.base_url == default_base {
            let beta_config = HttpConfig { base_url: beta_base.to_owned(), ..config.clone() };
            let beta = ChatOpenAi::compatible(model.clone(), api_key, beta_config, COMPAT)?;
            Some(Box::new(beta.with_profile_lookup(profiles::lookup)))
        } else {
            None
        };
        let inner = ChatOpenAi::compatible(model, api_key, config, COMPAT)?
            .with_profile_lookup(profiles::lookup);
        Ok(Self { inner, beta })
    }

    /// Applies `change` to the model and its beta twin.
    fn map(self, change: impl Fn(ChatOpenAi) -> Result<ChatOpenAi>) -> Result<Self> {
        let beta = match self.beta {
            Some(beta) => Some(Box::new(change(*beta)?)),
            None => None,
        };
        Ok(Self { inner: change(self.inner)?, beta })
    }

    /// The model a request goes to: the beta twin when `strict` is `true`,
    /// as `ChatDeepSeek.bind_tools` and `with_structured_output` switch to
    /// `DEFAULT_BETA_API_BASE`.
    fn target(&self, request: &ChatRequest) -> &ChatOpenAi {
        match &self.beta {
            Some(beta) if request.strict == Some(true) => beta,
            _ => &self.inner,
        }
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(self, profile: ModelProfile) -> Self {
        Self {
            inner: self.inner.with_profile(profile.clone()),
            beta: self.beta.map(|beta| Box::new(beta.with_profile(profile))),
        }
    }

    /// Turns thinking on or off (`thinking: {"type": "enabled"}`), for
    /// models that have both modes. In thinking mode DeepSeek rejects
    /// `tool_choice` values that force a tool.
    pub fn with_thinking(self, enabled: bool) -> Result<Self> {
        let kind = if enabled { "enabled" } else { "disabled" };
        self.with_body_field("thinking", json!({"type": kind}))
    }

    /// Sets `reasoning_effort`, such as `low` or `high`.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning_effort", effort.into())
    }

    /// See [`ChatOpenAi::with_body_field`].
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        self.map(|model| model.with_body_field(name.clone(), value.clone()))
    }
}

#[async_trait]
impl ChatModel for ChatDeepSeek {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    /// DeepSeek's API takes text only.
    fn supports_media(&self, _media_type: &str) -> bool {
        false
    }

    /// `ChatDeepSeek`'s, which is not LangChain-serializable; `None` where
    /// [`ChatOpenAi`] gives it for the call.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let params = self
            .inner
            .constructor_arguments(settings)?
            .base_chat_openai(&[], &process_env)?
            .base_chat_openai_params();
        Binding::BASE_OPENAI.params(params, "chat-deepseek", call, COMPAT.provider)
    }

    /// `BaseChatOpenAI`'s tiktoken count, which `ChatDeepSeek` inherits.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[langchain_core::Message],
        tools: Option<&[langchain_core::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.inner.get_num_tokens_from_messages(messages, tools).await
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.target(request).generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.target(request).stream(request).await
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use langchain_core::Message;
    use langchain_core::tools::ToolDefinition;
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn reply() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(json!({
            "id": "r", "object": "chat.completion", "model": "deepseek-chat",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "ok"}}]
        }))
    }

    async fn start() -> MockServer {
        let server = MockServer::start().await;
        for route in ["/v1/chat/completions", "/beta/chat/completions"] {
            Mock::given(method("POST")).and(path(route)).respond_with(reply()).mount(&server).await;
        }
        server
    }

    fn request(strict: Option<bool>) -> ChatRequest {
        let tool = ToolDefinition {
            name: "f".into(),
            description: "F".into(),
            parameters: json!({"type": "object", "properties": {}}),
        };
        let mut request = ChatRequest::new(vec![Message::human("Hi")]).with_tools(vec![tool]);
        request.strict = strict;
        request
    }

    async fn paths(server: &MockServer) -> Vec<String> {
        let requests = server.received_requests().await.unwrap();
        requests.iter().map(|r| r.url.path().to_owned()).collect()
    }

    /// `strict=True` on the default base goes to the beta base; other
    /// requests, and every request on another base, stay.
    #[tokio::test]
    async fn strict_requests_use_the_beta_base_only_from_the_default_base() {
        let server = start().await;
        let default = format!("{}/v1", server.uri());
        let beta = format!("{}/beta", server.uri());
        let config = HttpConfig { allow_insecure_http: true, ..HttpConfig::new(default.clone()) };
        let model = ChatDeepSeek::build(
            "deepseek-chat".into(),
            &"k".into(),
            config.clone(),
            &default,
            &beta,
        )
        .unwrap()
        .with_body_field("thinking", json!({"type": "disabled"}))
        .unwrap();
        for strict in [Some(true), Some(false), None] {
            model.generate(&request(strict)).await.unwrap();
        }
        assert_eq!(
            paths(&server).await,
            ["/beta/chat/completions", "/v1/chat/completions", "/v1/chat/completions"]
        );
        // Body fields reach the beta twin too.
        let body: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
        assert_eq!(body["thinking"], json!({"type": "disabled"}));
        assert_eq!(body["tools"][0]["function"]["strict"], true);

        let server2 = start().await;
        let other = ChatDeepSeek::build(
            "deepseek-chat".into(),
            &"k".into(),
            HttpConfig { base_url: format!("{}/v1", server2.uri()), ..config },
            &default,
            &beta,
        )
        .unwrap();
        other.generate(&request(Some(true))).await.unwrap();
        assert_eq!(paths(&server2).await, ["/v1/chat/completions"]);
    }

    #[test]
    fn default_bases_are_langchains() {
        assert_eq!(BASE_URL, "https://api.deepseek.com/v1");
        assert_eq!(BETA_BASE_URL, "https://api.deepseek.com/beta");
    }
}
