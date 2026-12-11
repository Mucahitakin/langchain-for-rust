//! Retries of failed nodes, LangGraph's `RetryPolicy`.

use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result};

/// Decides whether an error is retried, LangGraph's `retry_on`.
pub type RetryOn = Arc<dyn Fn(&Error) -> bool + Send + Sync>;

/// How a failed node is retried. Python `langgraph.types.RetryPolicy`, with
/// the same fields and defaults.
///
/// After the `n`-th failure (counted from one) the node waits
/// `initial_interval * backoff_factor^(n - 1)`, capped at `max_interval`, plus
/// up to one second at random with [`jitter`](Self::jitter), and runs again,
/// until it has run [`max_attempts`](Self::max_attempts) times.
///
/// A node can have several policies (see
/// [`NodeOptions::retry_policies`](super::NodeOptions::retry_policies)): the
/// first whose [`retry_on`](Self::retry_on) accepts an error decides; an
/// error none accepts ends the node at once. Interrupts and handoffs
/// ([`Error::Interrupted`], [`Error::Handoff`]) are never retried.
#[derive(Clone)]
pub struct RetryPolicy {
    /// Wait before the first retry. Python: `0.5` seconds.
    pub initial_interval: Duration,
    /// Multiplier of the wait for every further retry. Python: `2.0`.
    pub backoff_factor: f64,
    /// Longest wait, before jitter. Python: `128.0` seconds.
    pub max_interval: Duration,
    /// Most attempts, the first one included. Python: `3`.
    pub max_attempts: u32,
    /// Adds up to one second at random to every wait. Python: `True`.
    pub jitter: bool,
    /// Which errors are retried; [`default_retry_on`] by default.
    pub retry_on: RetryOn,
}

impl std::fmt::Debug for RetryPolicy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RetryPolicy")
            .field("initial_interval", &self.initial_interval)
            .field("backoff_factor", &self.backoff_factor)
            .field("max_interval", &self.max_interval)
            .field("max_attempts", &self.max_attempts)
            .field("jitter", &self.jitter)
            .field("retry_on", &"...")
            .finish()
    }
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            initial_interval: Duration::from_millis(500),
            backoff_factor: 2.0,
            max_interval: Duration::from_secs(128),
            max_attempts: 3,
            jitter: true,
            retry_on: Arc::new(default_retry_on),
        }
    }
}

impl RetryPolicy {
    /// LangGraph's defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the wait before the first retry.
    #[must_use]
    pub fn with_initial_interval(mut self, interval: Duration) -> Self {
        self.initial_interval = interval;
        self
    }

    /// Sets the multiplier of the wait for every further retry.
    #[must_use]
    pub fn with_backoff_factor(mut self, factor: f64) -> Self {
        self.backoff_factor = factor;
        self
    }

    /// Sets the longest wait, before jitter.
    #[must_use]
    pub fn with_max_interval(mut self, interval: Duration) -> Self {
        self.max_interval = interval;
        self
    }

    /// Sets the most attempts, the first one included.
    #[must_use]
    pub fn with_max_attempts(mut self, attempts: u32) -> Self {
        self.max_attempts = attempts;
        self
    }

    /// Turns the random extra wait on or off.
    #[must_use]
    pub fn with_jitter(mut self, jitter: bool) -> Self {
        self.jitter = jitter;
        self
    }

    /// Retries the errors `retry_on` accepts.
    #[must_use]
    pub fn with_retry_on(
        mut self,
        retry_on: impl Fn(&Error) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.retry_on = Arc::new(retry_on);
        self
    }

    /// The wait after `failures` failures (at least one), as Python computes
    /// it: `min(max_interval, initial_interval * backoff_factor ** (failures
    /// - 1))`, plus `random.uniform(0, 1)` seconds with jitter.
    pub fn interval(&self, failures: u32) -> Duration {
        let exponent = i32::try_from(failures.saturating_sub(1)).unwrap_or(i32::MAX);
        let seconds = self.initial_interval.as_secs_f64() * self.backoff_factor.powi(exponent);
        let max = self.max_interval.as_secs_f64();
        let seconds = if seconds.is_nan() { max } else { seconds.clamp(0.0, max) };
        let wait = Duration::try_from_secs_f64(seconds).unwrap_or(self.max_interval);
        if self.jitter {
            wait.saturating_add(Duration::from_secs_f64(fastrand::f64()))
        } else {
            wait
        }
    }
}

impl From<langchain_core::utils::RetryPolicy> for RetryPolicy {
    /// The same number of attempts, first wait, and cap; doubling waits
    /// without jitter, retrying the errors that say they are
    /// [retryable](Error::is_retryable), as the policy of LangChain's core
    /// does.
    fn from(policy: langchain_core::utils::RetryPolicy) -> Self {
        Self {
            initial_interval: policy.base_delay,
            backoff_factor: 2.0,
            max_interval: policy.max_delay,
            max_attempts: policy.max_retries.saturating_add(1),
            jitter: false,
            retry_on: Arc::new(Error::is_retryable),
        }
    }
}

/// LangGraph's `default_retry_on`, for the errors of this workspace.
///
/// Python retries every exception except `ValueError`, `TypeError`,
/// `ArithmeticError`, `ImportError`, `LookupError`, `NameError`,
/// `SyntaxError`, `RuntimeError`, `ReferenceError`, `StopIteration`,
/// `StopAsyncIteration`, and `OSError` (but `ConnectionError` is retried),
/// and retries HTTP status errors of `httpx` and `requests` only for a 5xx
/// status. Provider errors here stand for the chat-model SDK exceptions,
/// which Python retries at any status. The errors here map to those as follows:
///
/// | Error | Python counterpart | Retried |
/// |---|---|---|
/// | [`Error::InvalidInput`], [`Error::Value`], [`Error::Config`], [`Error::Parse`] | `ValueError` | no |
/// | [`Error::Template`] | `KeyError` (`LookupError`) | no |
/// | [`Error::LimitExceeded`] | `GraphRecursionError` (`RuntimeError`) | no |
/// | [`Error::Provider`] (any status) | a provider SDK exception such as `openai.RateLimitError` | yes |
/// | [`Error::Transport`] | `ConnectionError`, `httpx.TransportError` | yes |
/// | [`Error::Timeout`] | `httpx.TimeoutException` | yes |
/// | [`Error::Tool`] (also a node that panicked) | any other exception | yes |
/// | [`Error::Interrupted`], [`Error::Handoff`] | `GraphBubbleUp` | never |
pub fn default_retry_on(error: &Error) -> bool {
    match error {
        Error::InvalidInput(_)
        | Error::Config(_)
        | Error::Parse(_)
        | Error::Template(_)
        | Error::LimitExceeded(_)
        // Python's `ValueError` and `RuntimeError`.
        | Error::Value(_)
        | Error::Interrupted
        | Error::Drained(_)
        | Error::Handoff => false,
        // Python's chat models raise SDK exceptions (`openai.RateLimitError`,
        // `anthropic.APIStatusError`, ...), which are plain `Exception`s and so
        // are retried whatever their status.
        _ => true,
    }
}

/// Runs `operation` until it succeeds or the policies give up, Python's
/// `arun_with_retry`. Failures are counted across all policies, as in Python.
pub(crate) async fn run_with_retry<T, F, Fut>(
    policies: &[RetryPolicy],
    mut operation: F,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T>>,
{
    let mut failures: u32 = 0;
    loop {
        let error = match operation().await {
            Ok(value) => return Ok(value),
            Err(error) => error,
        };
        if matches!(error, Error::Interrupted | Error::Handoff) {
            return Err(error);
        }
        let Some(policy) = policies.iter().find(|policy| (policy.retry_on)(&error)) else {
            return Err(error);
        };
        failures = failures.saturating_add(1);
        if failures >= policy.max_attempts {
            return Err(error);
        }
        tokio::time::sleep(policy.interval(failures)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_python_intervals() {
        let policy = RetryPolicy::new().with_jitter(false);
        assert_eq!(policy.interval(1), Duration::from_millis(500));
        assert_eq!(policy.interval(2), Duration::from_secs(1));
        assert_eq!(policy.interval(3), Duration::from_secs(2));
        assert_eq!(policy.interval(20), Duration::from_secs(128));
        assert_eq!(policy.interval(u32::MAX), Duration::from_secs(128));
        let jittered = RetryPolicy::new().interval(1).as_secs_f64();
        assert!((0.5..=1.5).contains(&jittered), "{jittered}");
    }

    #[test]
    fn default_retry_on_follows_python() {
        let provider = |status| Error::Provider {
            provider: "p".into(),
            status,
            message: String::new(),
            retryable: true,
            retry_after: None,
        };
        assert!(!default_retry_on(&Error::InvalidInput("x".into())));
        assert!(!default_retry_on(&Error::LimitExceeded("x".into())));
        assert!(!default_retry_on(&Error::Interrupted));
        assert!(default_retry_on(&provider(Some(429))));
        assert!(default_retry_on(&provider(Some(400))));
        assert!(default_retry_on(&provider(Some(503))));
        assert!(default_retry_on(&provider(None)));
        assert!(default_retry_on(&Error::Tool("x".into())));
        assert!(default_retry_on(&Error::Timeout(Duration::ZERO)));
        assert!(default_retry_on(&Error::Transport { message: String::new(), retryable: false }));
    }
}
