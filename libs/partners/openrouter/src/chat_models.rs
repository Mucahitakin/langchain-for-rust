//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_openai::llm_string::{Binding, Env, SchemaFormat, Strict, process_env};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde::Serialize;
use serde_json::{Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

/// `ChatOpenRouter`'s fields, without the API key and `model_kwargs`.
const FIELDS: &[&str] = &[
    "openrouter_api_base",
    "app_url",
    "app_title",
    "app_categories",
    "request_timeout",
    "max_retries",
    "model_name",
    "temperature",
    "max_tokens",
    "max_completion_tokens",
    "top_p",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "stop",
    "n",
    "streaming",
    "stream_usage",
    "reasoning",
    "openrouter_provider",
    "route",
    "plugins",
    "session_id",
    "trace",
    "output_version",
];

/// How `ChatOpenRouter` binds the keyword arguments of a call.
const BINDING: Binding =
    Binding { strict: Strict::InTools, schema: SchemaFormat::Named, ..Binding::KEYWORDS };

/// [`ChatOpenRouter::http_config`]'s seconds of retries, for each of
/// `max_retries` and without it.
const RETRY_SECONDS: u64 = 150;
const DEFAULT_RETRY_SECONDS: u64 = 3_600;
/// `httpx`'s default timeout in seconds, without `timeout_ms`.
const DEFAULT_TIMEOUT: u64 = 5;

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
        let budget = if max_retries == 0 {
            DEFAULT_RETRY_SECONDS
        } else {
            u64::from(max_retries) * RETRY_SECONDS
        };
        let five = std::time::Duration::from_secs(DEFAULT_TIMEOUT);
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
        let retries = match config.retry.max_elapsed.map(|limit| limit.as_secs()) {
            None => Some(config.retry.max_retries),
            // `max_retries` 0 and 24 both stand for this.
            Some(DEFAULT_RETRY_SECONDS) => None,
            Some(limit) if limit % RETRY_SECONDS == 0 => u32::try_from(limit / RETRY_SECONDS).ok(),
            Some(_) => None,
        };
        let unset = [std::time::Duration::from_secs(DEFAULT_TIMEOUT), HttpConfig::new("").timeout];
        // Python's `timeout` is in milliseconds.
        let timeout =
            (!unset.contains(&config.timeout)).then_some(config.timeout.as_secs_f64() * 1000.0);
        let mut model = ChatOpenAi::compatible(model, api_key, config, COMPAT)?
            .with_profile_lookup(profiles::lookup)
            .with_constructor_argument("request_timeout", json!(timeout));
        if let Some(retries) = retries {
            model = model.with_constructor_argument("max_retries", retries.into());
        }
        Ok(Self(model))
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

    /// See [`ChatOpenAi::with_constructor_argument`].
    #[must_use]
    pub fn with_constructor_argument(self, name: impl Into<String>, value: Value) -> Self {
        Self(self.0.with_constructor_argument(name, value))
    }

    /// `llm_string` in the environment `env`.
    fn string(&self, call: &ChatRequest, settings: &ChatRequest, env: Env<'_>) -> Option<String> {
        let mut arguments = self.0.constructor_arguments(settings)?;
        if let Some(Value::Object(headers)) = arguments.take("default_headers") {
            // The other headers are `default_headers`, an excluded field.
            for (header, field) in [("http-referer", "app_url"), ("x-title", "app_title")] {
                if let Some(value) = headers.get(header) {
                    arguments = arguments.or(field, value.clone());
                }
            }
        }
        let mut arguments = arguments
            .base_url("openrouter_api_base", BASE_URL, &["OPENROUTER_API_BASE"], None, env)?
            .rename("provider", "openrouter_provider")
            .or_env("app_url", "OPENROUTER_APP_URL", env)
            .or("app_url", "https://docs.langchain.com")
            .or_env("app_title", "OPENROUTER_APP_TITLE", env)
            .or("app_title", "LangChain")
            .or_env("session_id", "OPENROUTER_SESSION_ID", env)
            .or_env("output_version", "LC_OUTPUT_VERSION", env)
            .or("n", 1)
            .or("stream_usage", true)
            .declare(FIELDS);
        // Retries that are not `http_config`'s: no `max_retries` gives them.
        if arguments.get("max_retries") == Some(&u32::MAX.into()) {
            return None;
        }
        // An `int` field.
        if let Some(timeout) = arguments.get("request_timeout").and_then(Value::as_f64) {
            arguments = arguments.set("request_timeout", whole(timeout)?);
        }
        let model = arguments
            .serialized(&["langchain_openrouter", "chat_models"], "ChatOpenRouter")
            .secret("openrouter_api_key", API_KEY_VARIABLE);
        BINDING.serialized(model, call, COMPAT.provider)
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

    /// `ChatOpenRouter`'s; `None` for a schema without a title or
    /// description, for `strict` on the one tool that must be called (whose
    /// form depends on where it came from), for retries no `max_retries`
    /// gives (0 and 24 give the same: name it with
    /// [`with_constructor_argument`](Self::with_constructor_argument)), and
    /// while the LangSmith gateway is on.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.string(call, settings, &process_env)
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

/// `number` as an integer, if it is one.
fn whole(number: f64) -> Option<u64> {
    let rounded = number.round();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    ((number - rounded).abs() < 1e-6 && rounded >= 0.0).then_some(rounded as u64)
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
