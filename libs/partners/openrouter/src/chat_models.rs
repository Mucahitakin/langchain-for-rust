//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

/// Which upstream providers OpenRouter may route to, sent as the `provider`
/// body field. Empty and unset fields are left out.
///
/// ```
/// use langchain_openrouter::ProviderPreferences;
///
/// let preferences = ProviderPreferences {
///     order: vec!["anthropic".into(), "amazon-bedrock".into()],
///     allow_fallbacks: Some(false),
///     data_collection: Some("deny".into()),
///     ..Default::default()
/// };
/// # let _ = preferences;
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ProviderPreferences {
    /// Providers to try first, in order.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    /// Whether other providers may serve the request when those fail.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
    /// Only use providers that support every parameter of the request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub require_parameters: Option<bool>,
    /// `allow` or `deny` providers that may store or train on data.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_collection: Option<String>,
    /// Only use providers with zero data retention.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub zdr: Option<bool>,
    /// Only these providers.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub only: Vec<String>,
    /// Never these providers.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub ignore: Vec<String>,
    /// Allowed quantizations of open-weight models, such as `fp8`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub quantizations: Vec<String>,
    /// Sort providers by `price`, `throughput` or `latency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sort: Option<String>,
}

/// An OpenRouter chat model, for example `openai/gpt-4o`.
#[derive(Clone)]
pub struct ChatOpenRouter(ChatOpenAi);

impl ChatOpenRouter {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, Self::http_config(BASE_URL, 2))
    }

    /// The client settings of `ChatOpenRouter(max_retries=...)`: `httpx`'s
    /// 5-second default timeouts (no `timeout_ms`), and the `openrouter`
    /// SDK's retries of transport failures, timeouts and `5xx` statuses
    /// until `max_retries * 150` seconds have passed. With `0`,
    /// LangChain passes no `retry_config` and the SDK's own default (an
    /// hour) applies.
    pub fn http_config(base_url: impl Into<String>, max_retries: u32) -> HttpConfig {
        let budget = if max_retries == 0 { 3_600 } else { u64::from(max_retries) * 150 };
        let five = std::time::Duration::from_secs(5);
        HttpConfig {
            timeout: five,
            connect_timeout: five,
            stream_idle_timeout: five,
            retry: langchain_core::utils::RetryPolicy::speakeasy_sdk(
                std::time::Duration::from_secs(budget),
            ),
            ..HttpConfig::new(base_url)
        }
    }

    /// Creates a model with the key from `OPENROUTER_API_KEY`.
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

    /// Attributes requests to your app on openrouter.ai: `site_url` goes in
    /// `HTTP-Referer`, `site_name` in `X-OpenRouter-Title` and `X-Title`.
    pub fn with_app(self, site_url: Option<&str>, site_name: Option<&str>) -> Result<Self> {
        let mut model = self.0;
        if let Some(url) = site_url {
            model = model.with_header("http-referer", url)?;
        }
        if let Some(name) = site_name {
            model = model.with_header("x-openrouter-title", name)?.with_header("x-title", name)?;
        }
        Ok(Self(model))
    }

    /// Sets the provider routing preferences.
    pub fn with_provider_preferences(self, preferences: &ProviderPreferences) -> Result<Self> {
        let value = serde_json::to_value(preferences)
            .map_err(|e| Error::InvalidInput(format!("provider preferences: {e}")))?;
        self.with_body_field("provider", value)
    }

    /// Models to try, in order, when the main model is unavailable or
    /// refuses the request.
    pub fn with_fallback_models(self, models: &[String]) -> Result<Self> {
        self.with_body_field("models", json!(models))
    }

    /// Sets `reasoning.effort`, such as `low` or `high`, for reasoning models.
    pub fn with_reasoning_effort(self, effort: &str) -> Result<Self> {
        self.with_body_field("reasoning", json!({"effort": effort}))
    }

    /// See [`ChatOpenAi::with_body_field`], for example for `plugins`.
    pub fn with_body_field(self, name: impl Into<String>, value: Value) -> Result<Self> {
        self.0.with_body_field(name, value).map(Self)
    }
}

#[async_trait]
impl ChatModel for ChatOpenRouter {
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

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.0.stream(request).await
    }
}

#[cfg(test)]
mod http_config_tests {
    use std::time::Duration;

    use super::ChatOpenRouter;

    #[test]
    fn uses_the_openrouter_sdk_settings() {
        let config = ChatOpenRouter::http_config("https://openrouter.ai/api/v1", 2);
        assert_eq!(config.timeout, Duration::from_secs(5));
        assert_eq!(config.stream_idle_timeout, Duration::from_secs(5));
        assert_eq!(config.retry.max_elapsed, Some(Duration::from_secs(300)));
        assert_eq!(config.retry.retry_on, langchain_core::utils::RetryOn::TransportAndServerErrors);
        let config = ChatOpenRouter::http_config("https://openrouter.ai/api/v1", 0);
        assert_eq!(config.retry.max_elapsed, Some(Duration::from_secs(3_600)));
    }
}
