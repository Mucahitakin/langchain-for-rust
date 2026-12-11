//! Trying again, LangChain's `ModelRetryMiddleware` and `ToolRetryMiddleware`.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::utils::{Jitter, RetryPolicy, default_retry_on};
use langchain_core::{AiMessage, Error, Result};

use super::{Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
use crate::agents::ToolOutput;

/// Which errors are retried, LangChain's `retry_on`: a predicate that
/// returns `true` for errors worth another attempt. Errors it rejects are not
/// retried and not handled by [`OnFailure`].
pub type RetryOn = Arc<dyn Fn(&Error) -> bool + Send + Sync>;

/// What happens when the retries are used up, LangChain's `on_failure`.
#[derive(Clone, Default)]
pub enum OnFailure {
    /// `'continue'`, the default: the model is told about the failure and the
    /// run goes on. [`ToolRetry`] answers the call with a failed tool result,
    /// [`ModelRetry`] replies with an AI message holding the error.
    #[default]
    Continue,
    /// `'error'`: the error ends the run.
    Error,
    /// A callable: like [`Continue`](Self::Continue), with the text this
    /// function makes of the error.
    Message(Arc<dyn Fn(&Error) -> String + Send + Sync>),
}

impl OnFailure {
    /// A callable `on_failure`; see [`OnFailure::Message`].
    pub fn message(format: impl Fn(&Error) -> String + Send + Sync + 'static) -> Self {
        Self::Message(Arc::new(format))
    }
}

impl fmt::Debug for OnFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Continue => f.write_str("Continue"),
            Self::Error => f.write_str("Error"),
            Self::Message(_) => f.write_str("Message(..)"),
        }
    }
}

/// The settings both retry middleware share.
#[derive(Clone)]
struct Settings {
    policy: RetryPolicy,
    retry_on: RetryOn,
    on_failure: OnFailure,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            policy: RetryPolicy::agent_middleware(),
            retry_on: Arc::new(default_retry_on),
            on_failure: OnFailure::Continue,
        }
    }
}

impl fmt::Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Settings")
            .field("policy", &self.policy)
            .field("on_failure", &self.on_failure)
            .finish_non_exhaustive()
    }
}

impl Settings {
    /// Whether this error is retried at all; interrupts and handoffs never are.
    fn retries(&self, error: &Error) -> bool {
        !matches!(error, Error::Interrupted | Error::Handoff) && (self.retry_on)(error)
    }

    fn set_jitter(&mut self, jitter: bool) {
        self.policy.jitter = if jitter { Jitter::Relative(0.25) } else { Jitter::None };
    }
}

/// Generates the setters both middleware offer.
macro_rules! settings {
    () => {
        /// Sets every delay setting and the number of retries at once.
        pub fn policy(mut self, policy: RetryPolicy) -> Self {
            self.settings.policy = policy;
            self
        }

        /// Retries after the first attempt, `max_retries` (2 by default).
        pub fn max_retries(mut self, retries: u32) -> Self {
            self.settings.policy.max_retries = retries;
            self
        }

        /// Multiplier of the delay for every retry, `backoff_factor` (2.0 by
        /// default); `0.0` waits [`initial_delay`](Self::initial_delay) every
        /// time. A negative factor makes every call fail, as LangChain's
        /// constructor does.
        pub fn backoff_factor(mut self, factor: f64) -> Self {
            self.settings.policy.backoff_factor = factor;
            self
        }

        /// The first delay, `initial_delay` (one second by default).
        pub fn initial_delay(mut self, delay: Duration) -> Self {
            self.settings.policy.base_delay = delay;
            self
        }

        /// Cap on delays, `max_delay` (60 seconds by default).
        pub fn max_delay(mut self, delay: Duration) -> Self {
            self.settings.policy.max_delay = delay;
            self
        }

        /// Whether delays vary by up to 25 percent either way, `jitter`
        /// (`true` by default).
        pub fn jitter(mut self, jitter: bool) -> Self {
            self.settings.set_jitter(jitter);
            self
        }

        /// Which errors are retried, `retry_on`. By default every error,
        /// except errors of a provider or the connection that say they are
        /// not worth retrying (see
        /// [`default_retry_on`](langchain_core::utils::default_retry_on)).
        pub fn retry_on(
            mut self,
            retry_on: impl Fn(&Error) -> bool + Send + Sync + 'static,
        ) -> Self {
            self.settings.retry_on = Arc::new(retry_on);
            self
        }

        /// What happens when the retries are used up, `on_failure`.
        pub fn on_failure(mut self, on_failure: OnFailure) -> Self {
            self.settings.on_failure = on_failure;
            self
        }
    };
}

/// Retries failed model calls, LangChain's `ModelRetryMiddleware`.
///
/// With the defaults (see [`RetryPolicy::agent_middleware`]) a call is tried
/// up to three times, waiting about one and then two seconds; once retries
/// are used up the model's reply is an [`AiMessage`] saying
/// `Model call failed after 3 attempts with <kind>: <error>`
/// ([`OnFailure::Continue`]). The provider crates already retry on their
/// own; this adds to that.
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct ModelRetry {
    settings: Settings,
}

impl ModelRetry {
    /// The middleware with LangChain's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// The middleware with these retries and delays, and the default
    /// `retry_on` and `on_failure`.
    pub fn from_policy(policy: RetryPolicy) -> Self {
        Self::new().policy(policy)
    }

    settings!();
}

#[async_trait]
impl Middleware for ModelRetry {
    fn name(&self) -> String {
        "ModelRetryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let settings = &self.settings;
        settings.policy.validate()?;
        let mut attempt = 0;
        loop {
            let error = match next.run(request.clone()).await {
                Ok(reply) => return Ok(reply),
                Err(error) => error,
            };
            if !settings.retries(&error) {
                return Err(error);
            }
            if attempt < settings.policy.max_retries {
                tokio::time::sleep(settings.policy.delay(attempt)).await;
                attempt += 1;
                continue;
            }
            let attempts = attempt + 1;
            return match &settings.on_failure {
                OnFailure::Error => Err(error),
                OnFailure::Message(format) => Ok(AiMessage::new(format(&error))),
                OnFailure::Continue => Ok(AiMessage::new(format!(
                    "Model call failed after {attempts} {} with {}: {}",
                    attempt_word(attempts),
                    error_kind(&error),
                    error_text(&error),
                ))),
            };
        }
    }
}

/// Retries failed tool calls, LangChain's `ToolRetryMiddleware`.
///
/// A call fails when its tool returns an error, LangChain's exception; a tool
/// that answers with a failed result of its own is not retried. By default every tool's calls are retried (`tools=None`)
/// with the delays of [`RetryPolicy::agent_middleware`], and once retries are
/// used up the model is told `Tool '<name>' failed after 3 attempts with
/// <kind>: <error>. Please try again.` ([`OnFailure::Continue`]), with the
/// error's own text as Python's `str(exc)`. Errors the `retry_on` predicate
/// rejects pass through and end the run, as without this middleware.
#[derive(Debug, Clone, Default)]
#[must_use]
pub struct ToolRetry {
    /// `None`: every tool.
    tools: Option<HashSet<String>>,
    settings: Settings,
}

impl ToolRetry {
    /// Retries calls of the named tools only, with these retries and delays.
    pub fn new<'a>(tools: impl IntoIterator<Item = &'a str>, policy: RetryPolicy) -> Self {
        Self::all().tools(tools).policy(policy)
    }

    /// Retries calls of every tool, with LangChain's defaults.
    pub fn all() -> Self {
        Self::default()
    }

    /// Retries calls of these tools only, `tools`.
    pub fn tools<'a>(mut self, tools: impl IntoIterator<Item = &'a str>) -> Self {
        self.tools = Some(tools.into_iter().map(str::to_owned).collect());
        self
    }

    settings!();
}

#[async_trait]
impl Middleware for ToolRetry {
    fn name(&self) -> String {
        "ToolRetryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.tools.as_ref().is_some_and(|tools| !tools.contains(&request.call.name)) {
            return next.run(request).await;
        }
        let settings = &self.settings;
        settings.policy.validate()?;
        let name = request.call.name.clone();
        let mut attempt = 0;
        loop {
            let error = match next.run(request.clone()).await {
                Ok(output) => return Ok(output),
                Err(error @ (Error::Interrupted | Error::Handoff)) => return Err(error),
                Err(error) => error,
            };
            if !settings.retries(&error) {
                return Err(error);
            }
            if attempt < settings.policy.max_retries {
                tokio::time::sleep(settings.policy.delay(attempt)).await;
                attempt += 1;
                continue;
            }
            let attempts = attempt + 1;
            let content = match &settings.on_failure {
                OnFailure::Error => return Err(error),
                OnFailure::Message(format) => format(&error),
                OnFailure::Continue => format!(
                    "Tool '{name}' failed after {attempts} {} with {}: {}. Please try again.",
                    attempt_word(attempts),
                    error_kind(&error),
                    error_text(&error),
                ),
            };
            return Ok(ToolOutput::error(content));
        }
    }
}

/// Python's `str(exc)` of an error: its message, without the prefix the
/// error's kind adds when it is displayed.
fn error_text(error: &Error) -> String {
    match error {
        Error::InvalidInput(text)
        | Error::Config(text)
        | Error::Template(text)
        | Error::Parse(text)
        | Error::LimitExceeded(text)
        | Error::Tool(text) => text.clone(),
        Error::StructuredOutputValidation { message, .. } => message.clone(),
        other => other.to_string(),
    }
}

fn attempt_word(attempts: u32) -> &'static str {
    if attempts == 1 { "attempt" } else { "attempts" }
}

/// The kind of an error, in place of Python's exception class name.
fn error_kind(error: &Error) -> &'static str {
    match error {
        Error::InvalidInput(_) => "InvalidInput",
        Error::Config(_) => "Config",
        Error::Template(_) => "Template",
        Error::Parse(_) => "Parse",
        Error::StructuredOutputValidation { .. } => "StructuredOutputValidationError",
        Error::Provider { .. } => "Provider",
        Error::Transport { .. } => "Transport",
        Error::Timeout(_) => "Timeout",
        Error::LimitExceeded(_) => "LimitExceeded",
        Error::Tool(_) => "Tool",
        Error::Interrupted => "Interrupted",
        Error::Handoff => "Handoff",
        _ => "Error",
    }
}
