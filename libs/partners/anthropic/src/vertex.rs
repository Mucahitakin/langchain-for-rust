//! Claude on Google Cloud Vertex AI, `ChatAnthropicVertex` of
//! `langchain-google-vertexai` (`model_garden.py`).

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, HttpConfig, TokenSource};

use crate::ChatAnthropic;

/// Location used when none is given, as `ChatAnthropicVertex`'s default.
pub const DEFAULT_VERTEX_LOCATION: &str = "us-central1";

/// Constructors of a [`ChatAnthropic`] that runs on Vertex AI and behaves
/// as `langchain-google-vertexai`'s `ChatAnthropicVertex`.
///
/// Messages, tools and streamed events are formatted as `ChatAnthropic`
/// formats them, but the request is `ChatAnthropicVertex`'s
/// (`_format_params`):
///
/// - only the beta features given with [`ChatAnthropic::with_beta`] are
///   sent; none is added for the request's tools or fields;
/// - `ChatAnthropic`'s fields that `ChatAnthropicVertex` does not have are
///   not sent: the effort and `output_config`, `context_management`,
///   `mcp_servers`, `container` (and `reuse_last_container`),
///   `inference_geo`, `user_profile_id` and the refusal fallback. An
///   effort does not turn on adaptive thinking. A request's provider
///   options (call-time keyword arguments there) are still sent;
/// - there are no model checks: sampling settings are sent as set and a
///   forced tool choice is kept with thinking;
/// - `cache_control` (a provider option, or
///   [`with_prompt_caching`](ChatAnthropic::with_prompt_caching)) goes on
///   the last block of the last message, not on the system prompt, tools
///   or the top level;
/// - structured output always forces the schema's tool;
/// - failed API calls are retried as its `max_retries=3` with
///   `wait_exponential(multiplier=1, min=4, max=10)` do (see
///   [`VertexRetry`]); the HTTP client itself does not retry
///   (`max_retries=0` of the SDK client).
///
/// Credentials are a [`TokenSource`] of OAuth access tokens, such as
/// `langchain_google_vertexai::GoogleCredentials`, sent as
/// `Authorization: Bearer`.
pub struct ChatAnthropicVertex;

impl ChatAnthropicVertex {
    /// A model in `project` at `location` (`us-central1`, `global`, ...).
    pub fn model(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: Arc<dyn TokenSource>,
    ) -> Result<ChatAnthropic> {
        Self::with_config(
            model,
            project,
            location,
            credentials,
            HttpConfig::new(endpoint(location)?),
        )
    }

    /// Like [`new`](Self::model), with a custom endpoint or limits;
    /// `config.base_url` is the API root, such as
    /// `https://us-east5-aiplatform.googleapis.com/v1`.
    pub fn with_config(
        model: impl Into<String>,
        project: &str,
        location: &str,
        credentials: Arc<dyn TokenSource>,
        config: HttpConfig,
    ) -> Result<ChatAnthropic> {
        check_segment("project", project)?;
        check_segment("location", location)?;
        let model = model.into();
        check_segment("model", &model)?;
        let mut config = config;
        // The Anthropic SDK client is built with `max_retries=0`; retries
        // are `ChatAnthropicVertex`'s own.
        config.retry = RetryPolicy::none();
        let http = HttpClient::new(crate::PROVIDER, config)?.with_token_source(
            "authorization",
            "Bearer ",
            credentials,
        );
        let models =
            format!("/projects/{project}/locations/{location}/publishers/anthropic/models");
        Ok(ChatAnthropic::vertex(model, http, models))
    }
}

/// Retries of `ChatAnthropicVertex`: its `max_retries` (attempts in all,
/// tenacity's `stop_after_attempt`, default 3) and `wait_exponential_kwargs`
/// (default `multiplier=1.0, min=4.0, max=10.0, exp_base=2.0`). Every
/// failed API call is retried, as `anthropic.APIError` covers every HTTP
/// status, connection failure and timeout.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VertexRetry {
    /// Attempts in all, `max_retries`.
    pub max_retries: u32,
    /// `multiplier` of the wait.
    pub multiplier: f64,
    /// Shortest wait in seconds, `min`.
    pub min: f64,
    /// Longest wait in seconds, `max`.
    pub max: f64,
    /// `exp_base` of the wait.
    pub exp_base: f64,
}

impl Default for VertexRetry {
    fn default() -> Self {
        Self { max_retries: 3, multiplier: 1.0, min: 4.0, max: 10.0, exp_base: 2.0 }
    }
}

impl VertexRetry {
    /// The wait after failed attempt `attempt` (counted from one),
    /// tenacity's `wait_exponential`.
    pub fn wait(&self, attempt: u32) -> Duration {
        let exponent = i32::try_from(attempt.saturating_sub(1)).unwrap_or(i32::MAX);
        let seconds = self.multiplier * self.exp_base.powi(exponent);
        let seconds = if seconds.is_finite() { seconds } else { self.max };
        Duration::try_from_secs_f64(seconds.max(self.min).min(self.max).max(0.0))
            .unwrap_or_default()
    }

    /// Runs `operation` until it succeeds, fails with an error that is not
    /// an API error, or `max_retries` attempts failed.
    pub(crate) async fn run<T, F, Fut>(&self, mut operation: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let mut attempt = 1;
        loop {
            match operation().await {
                Ok(value) => return Ok(value),
                Err(error) if attempt < self.max_retries && is_api_error(&error) => {
                    tokio::time::sleep(self.wait(attempt)).await;
                    attempt += 1;
                }
                Err(error) => return Err(error),
            }
        }
    }
}

/// Whether an error is the Anthropic SDK's `APIError`: an HTTP error
/// status, a connection failure or a timeout.
fn is_api_error(error: &Error) -> bool {
    matches!(error, Error::Provider { .. } | Error::Transport { .. } | Error::Timeout(_))
}

/// The Vertex AI API root for `location`, as the Anthropic SDK picks it:
/// `https://aiplatform.googleapis.com/v1` for `global`, otherwise
/// `https://{location}-aiplatform.googleapis.com/v1`.
pub fn endpoint(location: &str) -> Result<String> {
    check_segment("location", location)?;
    Ok(if location == "global" {
        "https://aiplatform.googleapis.com/v1".to_owned()
    } else {
        format!("https://{location}-aiplatform.googleapis.com/v1")
    })
}

/// Names that become path segments: letters, digits, `-`, `_`, `.` and
/// `@` (model versions such as `claude-sonnet-4-5@20250929`).
fn check_segment(what: &str, value: &str) -> Result<()> {
    let valid = (1..=256).contains(&value.len())
        && value != "."
        && value != ".."
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'@'));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "the Vertex AI {what} must be letters, digits, `-`, `_`, `.` or `@`"
        )));
    }
    Ok(())
}
