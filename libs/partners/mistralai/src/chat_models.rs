//! Chat completions.

use async_trait::async_trait;
use langchain_core::language_models::ModelProfile;
use std::borrow::Cow;

use langchain_core::{AiMessage, ChatModel, ChatRequest, ChunkStream, Error, Result, SecretString};
use langchain_openai::{ChatOpenAi, HttpConfig};
use serde_json::{Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, COMPAT, profiles};

/// A Mistral AI chat model, for example `mistral-large-latest`.
///
/// As LangChain's `ChatMistralAI`, every request carries `temperature` (0.7
/// unless set, on the model or the request) and `top_p` (1 unless set), and
/// the model's `random_seed`, `safe_prompt`, `reasoning_effort` and stop
/// sequences when set. Other fields of a request's `"mistralai"` provider
/// options are sent as body fields, as LangChain's call keyword arguments.
#[derive(Clone)]
pub struct ChatMistralAi {
    inner: ChatOpenAi,
    temperature: f32,
    stop: Vec<String>,
}

impl ChatMistralAi {
    /// Creates a model with default settings.
    pub fn new(model: impl Into<String>, api_key: &SecretString) -> Result<Self> {
        Self::with_config(model, api_key, Self::http_config(BASE_URL))
    }

    /// `ChatMistralAI`'s client settings for `base_url`: `timeout=120`, and
    /// `max_retries=5` attempts of `create_base_retry_decorator` (tenacity's
    /// `wait_exponential(multiplier=1, min=4, max=10)`), retrying only
    /// transport failures and timeouts, never an error status.
    pub fn http_config(base_url: impl Into<String>) -> HttpConfig {
        // `httpx.Client(timeout=120)`: every phase.
        let timeout = std::time::Duration::from_secs(120);
        HttpConfig {
            timeout,
            connect_timeout: timeout,
            stream_idle_timeout: timeout,
            retry: langchain_core::utils::RetryPolicy::langchain_transport(5),
            ..HttpConfig::new(base_url)
        }
    }

    /// Creates a model with the key from `MISTRAL_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &SecretString::from_env(API_KEY_VARIABLE)?)
    }

    /// Creates a model with a custom endpoint or limits.
    pub fn with_config(
        model: impl Into<String>,
        api_key: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let inner = ChatOpenAi::compatible(model, api_key, config, COMPAT)?
            .with_profile_lookup(profiles::lookup)
            .with_body_field("top_p", json!(1))?;
        Ok(Self { inner, temperature: 0.7, stop: Vec::new() })
    }

    /// Sends a body field with every request, LangChain's `model_kwargs`;
    /// see [`ChatOpenAi::with_body_field`]. The `ChatMistralAI` fields
    /// `temperature`, `top_p`, `random_seed`, `safe_mode` (sent as
    /// `safe_prompt`), `reasoning_effort` and `stop` are set as their
    /// `with_…` methods do.
    pub fn with_body_field(mut self, name: impl Into<String>, value: Value) -> Result<Self> {
        let name = name.into();
        let wrong_type = || Error::Config(format!("`{name}` has the wrong type"));
        match name.as_str() {
            "temperature" => {
                #[allow(clippy::cast_possible_truncation)]
                let temperature = value.as_f64().ok_or_else(wrong_type)? as f32;
                self.with_temperature(temperature)
            }
            "top_p" => {
                #[allow(clippy::cast_possible_truncation)]
                let top_p = value.as_f64().ok_or_else(wrong_type)? as f32;
                self.with_top_p(top_p)
            }
            "random_seed" => self.with_random_seed(value.as_i64().ok_or_else(wrong_type)?),
            "safe_mode" => self.with_safe_mode(value.as_bool().ok_or_else(wrong_type)?),
            "stop" => {
                self.stop = serde_json::from_value(value).map_err(|_| wrong_type())?;
                Ok(self)
            }
            _ => {
                self.inner = self.inner.with_body_field(name, value)?;
                Ok(self)
            }
        }
    }

    /// Sets the sampling temperature, LangChain's `temperature` (default
    /// 0.7); a request's own temperature wins.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] outside `[0, 1]`, LangChain's check.
    pub fn with_temperature(mut self, temperature: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&temperature) {
            return Err(Error::Config("temperature must be in the range [0.0, 1.0]".into()));
        }
        self.temperature = temperature;
        Ok(self)
    }

    /// Sets nucleus sampling, LangChain's `top_p` (default 1).
    ///
    /// # Errors
    ///
    /// [`Error::Config`] outside `[0, 1]`, LangChain's check.
    pub fn with_top_p(mut self, top_p: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&top_p) {
            return Err(Error::Config("top_p must be in the range [0.0, 1.0]".into()));
        }
        self.inner = self.inner.with_body_field("top_p", json!(top_p))?;
        Ok(self)
    }

    /// Sets the sampling seed, LangChain's `random_seed`.
    pub fn with_random_seed(mut self, seed: i64) -> Result<Self> {
        self.inner = self.inner.with_body_field("random_seed", json!(seed))?;
        Ok(self)
    }

    /// Whether to prepend Mistral's safety prompt, LangChain's `safe_mode`
    /// (sent as `safe_prompt`).
    pub fn with_safe_mode(mut self, safe_mode: bool) -> Result<Self> {
        self.inner = self.inner.with_body_field("safe_prompt", json!(safe_mode))?;
        Ok(self)
    }

    /// Sets the reasoning effort, LangChain's `reasoning_effort` (such as
    /// `"none"` or `"high"`); a request's own effort wins.
    pub fn with_reasoning_effort(mut self, effort: impl Into<String>) -> Result<Self> {
        self.inner = self.inner.with_body_field("reasoning_effort", json!(effort.into()))?;
        Ok(self)
    }

    /// Sets default stop sequences, LangChain's `stop`; a request's own stop
    /// sequences win.
    #[must_use]
    pub fn with_stop<S: Into<String>>(mut self, stop: impl IntoIterator<Item = S>) -> Self {
        self.stop = stop.into_iter().map(Into::into).collect();
        self
    }

    /// The request with the model's temperature and stop sequences where it
    /// has none.
    fn complete<'a>(&self, request: &'a ChatRequest) -> Cow<'a, ChatRequest> {
        if request.temperature.is_some() && (self.stop.is_empty() || !request.stop.is_empty()) {
            return Cow::Borrowed(request);
        }
        let mut request = request.clone();
        request.temperature.get_or_insert(self.temperature);
        if request.stop.is_empty() {
            request.stop.clone_from(&self.stop);
        }
        Cow::Owned(request)
    }

    /// Replaces the model's [profile](ChatModel::profile), LangChain's
    /// `profile=` argument. Without it, the profile is LangChain's data for
    /// the model name.
    #[must_use]
    pub fn with_profile(mut self, profile: ModelProfile) -> Self {
        self.inner = self.inner.with_profile(profile);
        self
    }
}

#[async_trait]
impl ChatModel for ChatMistralAi {
    fn provider(&self) -> &str {
        COMPAT.provider
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile()
    }

    fn structured_output_style(
        &self,
        request: &ChatRequest,
    ) -> langchain_core::language_models::StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(&self.complete(request)).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.inner.stream(&self.complete(request)).await
    }
}
