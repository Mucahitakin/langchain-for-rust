//! Retry with exponential backoff and jitter.

use std::future::Future;
use std::time::Duration;

use crate::{Error, Result};

/// How a retry delay is randomized, so that many clients do not retry at
/// the same moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Jitter {
    /// The computed delay, unchanged.
    None,
    /// A random delay between zero and the computed one ("full jitter"), as
    /// the HTTP clients of this workspace do.
    Full,
    /// The computed delay plus or minus this fraction of it, never below
    /// zero; LangChain's retry middleware uses `0.25` (`jitter=True`).
    Relative(f64),
    /// The computed delay plus a random delay between zero and this one;
    /// LangGraph's `RetryPolicy(jitter=True)` adds up to one second.
    Additive(Duration),
}

/// How often and how patiently to retry.
///
/// The delay before retry `n` (counted from zero) is
/// `base_delay * backoff_factor^n`, capped at `max_delay`, then randomized
/// by [`jitter`](Self::jitter); see [`delay`](Self::delay).
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    /// Attempts after the first one.
    pub max_retries: u32,
    /// The first delay, before randomizing; LangChain's `initial_delay`,
    /// LangGraph's `initial_interval`.
    pub base_delay: Duration,
    /// Cap on any delay before randomizing. In [`run`](Self::run) (not
    /// [`run_if`](Self::run_if)), a provider asking for longer ends the
    /// retries.
    pub max_delay: Duration,
    /// Multiplier of the delay for every retry; `0.0` keeps it constant.
    pub backoff_factor: f64,
    /// How delays are randomized.
    pub jitter: Jitter,
}

impl Default for RetryPolicy {
    /// Two retries, starting at half a second, doubling up to 30 seconds,
    /// with full jitter: the policy of the HTTP clients.
    fn default() -> Self {
        Self {
            max_retries: 2,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
            backoff_factor: 2.0,
            jitter: Jitter::Full,
        }
    }
}

impl RetryPolicy {
    /// Never retries.
    pub const fn none() -> Self {
        Self {
            max_retries: 0,
            base_delay: Duration::ZERO,
            max_delay: Duration::ZERO,
            backoff_factor: 2.0,
            jitter: Jitter::None,
        }
    }

    /// The defaults of LangChain's `ModelRetryMiddleware` and
    /// `ToolRetryMiddleware`: `max_retries=2`, `initial_delay=1.0`,
    /// `backoff_factor=2.0`, `max_delay=60.0`, `jitter=True` (plus or minus
    /// 25 percent).
    pub const fn agent_middleware() -> Self {
        Self {
            max_retries: 2,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(60),
            backoff_factor: 2.0,
            jitter: Jitter::Relative(0.25),
        }
    }

    /// The defaults of LangGraph's `RetryPolicy`: `max_attempts=3` (two
    /// retries), `initial_interval=0.5`, `backoff_factor=2.0`,
    /// `max_interval=128.0`, `jitter=True` (up to one second added).
    pub const fn graph_node() -> Self {
        Self {
            max_retries: 2,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(128),
            backoff_factor: 2.0,
            jitter: Jitter::Additive(Duration::from_secs(1)),
        }
    }

    /// The same policy with this many retries.
    #[must_use]
    pub const fn with_max_retries(mut self, max_retries: u32) -> Self {
        self.max_retries = max_retries;
        self
    }

    /// The same policy with this first delay.
    #[must_use]
    pub const fn with_base_delay(mut self, delay: Duration) -> Self {
        self.base_delay = delay;
        self
    }

    /// The same policy with this cap on delays.
    #[must_use]
    pub const fn with_max_delay(mut self, delay: Duration) -> Self {
        self.max_delay = delay;
        self
    }

    /// The same policy with this backoff factor.
    #[must_use]
    pub const fn with_backoff_factor(mut self, factor: f64) -> Self {
        self.backoff_factor = factor;
        self
    }

    /// The same policy with this jitter.
    #[must_use]
    pub const fn with_jitter(mut self, jitter: Jitter) -> Self {
        self.jitter = jitter;
        self
    }

    /// Fails, as LangChain's `validate_retry_params` does, for a negative or
    /// not finite backoff factor or jitter fraction.
    pub fn validate(&self) -> Result<()> {
        if !self.backoff_factor.is_finite() || self.backoff_factor < 0.0 {
            return Err(Error::InvalidInput("backoff_factor must be >= 0".into()));
        }
        if let Jitter::Relative(fraction) = self.jitter
            && (!fraction.is_finite() || fraction < 0.0)
        {
            return Err(Error::InvalidInput("the jitter fraction must be >= 0".into()));
        }
        Ok(())
    }

    /// The delay before retry `retry` (counted from zero), LangChain's
    /// `calculate_delay`: `base_delay * backoff_factor^retry` (just
    /// `base_delay` when the factor is `0.0`), capped at `max_delay`, then
    /// randomized.
    pub fn delay(&self, retry: u32) -> Duration {
        let ceiling = self.ceiling(retry);
        match self.jitter {
            Jitter::None => ceiling,
            Jitter::Full => ceiling.mul_f64(fastrand::f64()),
            Jitter::Relative(fraction) => {
                let base = ceiling.as_secs_f64();
                if base <= 0.0 || !fraction.is_finite() || fraction <= 0.0 {
                    return ceiling;
                }
                let spread = base * fraction;
                let seconds = base + spread * (fastrand::f64() * 2.0 - 1.0);
                seconds_or(seconds.max(0.0), ceiling)
            }
            Jitter::Additive(extra) => ceiling.saturating_add(extra.mul_f64(fastrand::f64())),
        }
    }

    /// The delay before randomizing.
    fn ceiling(&self, retry: u32) -> Duration {
        if self.backoff_factor == 0.0 {
            return self.base_delay.min(self.max_delay);
        }
        let exponent = i32::try_from(retry).unwrap_or(i32::MAX);
        let seconds = self.base_delay.as_secs_f64() * self.backoff_factor.powi(exponent);
        if !seconds.is_finite() || seconds >= self.max_delay.as_secs_f64() {
            return self.max_delay;
        }
        seconds_or(seconds.max(0.0), self.max_delay)
    }

    /// Runs `operation` until it succeeds, fails with an error that is not
    /// [retryable](Error::is_retryable), or retries run out, as the HTTP
    /// clients (and the providers' SDKs) do: a delay the provider asks for
    /// (`Retry-After`) is waited instead of the computed one, and one longer
    /// than [`max_delay`](Self::max_delay) ends the retries.
    pub async fn run<T, F, Fut>(&self, operation: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        self.retry(Error::is_retryable, true, operation).await
    }

    /// Retries the errors `retry_on` accepts, LangChain's and LangGraph's
    /// `retry_on`, waiting [`delay`](Self::delay) between attempts until
    /// retries run out, as LangChain's `calculate_delay` loop does: a delay
    /// the provider asks for is ignored and never ends the retries early.
    /// Interrupts and handoffs ([`Error::Interrupted`], [`Error::Handoff`])
    /// are never retried.
    pub async fn run_if<T, F, Fut, P>(&self, retry_on: P, operation: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
        P: Fn(&Error) -> bool,
    {
        self.retry(retry_on, false, operation).await
    }

    async fn retry<T, F, Fut, P>(
        &self,
        retry_on: P,
        honour_retry_after: bool,
        mut operation: F,
    ) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
        P: Fn(&Error) -> bool,
    {
        let mut attempt = 0;
        loop {
            let error = match operation().await {
                Ok(value) => return Ok(value),
                Err(error) => error,
            };
            if attempt >= self.max_retries
                || matches!(error, Error::Interrupted | Error::Handoff | Error::Drained(_))
                || !retry_on(&error)
            {
                return Err(error);
            }
            let delay = match error.retry_after().filter(|_| honour_retry_after) {
                Some(requested) if requested > self.max_delay => return Err(error),
                Some(requested) => requested,
                None => self.delay(attempt),
            };
            tokio::time::sleep(delay).await;
            attempt += 1;
        }
    }
}

/// LangChain's `default_retry_on` for its retry middleware: every error,
/// except that model errors (LangChain's `ModelError`, see
/// [`Error::model_error_kind`]) are retried only when their class is
/// retryable ([`ModelErrorKind::is_retryable`](crate::ModelErrorKind::is_retryable)),
/// and interrupts and handoffs (LangGraph's `GraphBubbleUp`, not an
/// `Exception`) never are. Provider errors that LangChain's integrations
/// leave as raw SDK errors (such as HTTP 409 or 422) are not model errors,
/// so they are retried whatever the provider says.
pub fn default_retry_on(error: &Error) -> bool {
    match (error, error.model_error_kind()) {
        (Error::Interrupted | Error::Handoff | Error::Drained(_), _) => false,
        (_, Some(kind)) => kind.is_retryable(),
        _ => true,
    }
}

/// `seconds` as a duration, or `fallback` if it cannot be one.
fn seconds_or(seconds: f64, fallback: Duration) -> Duration {
    Duration::try_from_secs_f64(seconds).unwrap_or(fallback)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;
    use crate::Error;

    async fn attempts(error: fn() -> Error) -> u32 {
        let calls = AtomicU32::new(0);
        let result: Result<()> = RetryPolicy::default()
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(error()) }
            })
            .await;
        assert!(result.is_err());
        calls.into_inner()
    }

    #[tokio::test(start_paused = true)]
    async fn retries_only_retryable_errors() {
        assert_eq!(attempts(|| Error::Timeout(Duration::ZERO)).await, 3);
        assert_eq!(attempts(|| Error::InvalidInput("x".into())).await, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn gives_up_when_the_provider_asks_for_too_long_a_wait() {
        let calls = attempts(|| Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: String::new(),
            retryable: true,
            retry_after: Some(Duration::from_secs(3600)),
        });
        assert_eq!(calls.await, 1);
    }

    #[test]
    fn computes_langchain_delays() {
        let policy = RetryPolicy::agent_middleware().with_jitter(Jitter::None);
        assert_eq!(policy.delay(0), Duration::from_secs(1));
        assert_eq!(policy.delay(1), Duration::from_secs(2));
        assert_eq!(policy.delay(2), Duration::from_secs(4));
        assert_eq!(policy.delay(10), Duration::from_secs(60));
        assert_eq!(policy.delay(u32::MAX), Duration::from_secs(60));
        let constant = policy.with_backoff_factor(0.0).with_base_delay(Duration::from_secs(2));
        assert_eq!(constant.delay(5), Duration::from_secs(2));
    }

    #[test]
    fn jitters_within_bounds() {
        let relative = RetryPolicy::agent_middleware();
        for _ in 0..100 {
            let delay = relative.delay(1).as_secs_f64();
            assert!((1.5..=2.5).contains(&delay), "{delay}");
        }
        let additive = RetryPolicy::graph_node();
        for _ in 0..100 {
            let delay = additive.delay(0).as_secs_f64();
            assert!((0.5..=1.5).contains(&delay), "{delay}");
        }
        let full = RetryPolicy::default();
        assert!(full.delay(0) <= Duration::from_millis(500));
    }

    #[test]
    fn validates_like_langchain() {
        assert!(RetryPolicy::agent_middleware().validate().is_ok());
        assert!(RetryPolicy::default().with_backoff_factor(-1.0).validate().is_err());
        assert!(RetryPolicy::default().with_jitter(Jitter::Relative(f64::NAN)).validate().is_err());
    }

    #[test]
    fn retries_every_error_by_default_in_middleware() {
        assert!(default_retry_on(&Error::InvalidInput("x".into())));
        assert!(default_retry_on(&Error::Tool("x".into())));
        assert!(!default_retry_on(&Error::Interrupted));
        // A connection failure is `ModelConnectionError`, which is retryable.
        assert!(default_retry_on(&Error::Transport { message: String::new(), retryable: false }));
        assert!(default_retry_on(&Error::Transport { message: String::new(), retryable: true }));
        let provider = |status, retryable| Error::Provider {
            provider: "p".into(),
            status,
            message: "x".into(),
            retryable,
            retry_after: None,
        };
        assert!(!default_retry_on(&provider(Some(401), true)));
        assert!(default_retry_on(&provider(Some(429), false)));
        assert!(default_retry_on(&provider(Some(503), false)));
        // 409 and 422 stay raw SDK errors in Python, so they are retried.
        assert!(default_retry_on(&provider(Some(409), false)));
        assert!(default_retry_on(&provider(Some(422), false)));
        assert!(default_retry_on(&provider(None, false)));
        assert!(!default_retry_on(&provider(Some(400), true)));
        assert!(default_retry_on(&provider(None, true)));
        assert!(!default_retry_on(&Error::model_refusal("no", None)));
        assert!(default_retry_on(&Error::IncompleteStream {
            message: "x".into(),
            raw_message: None
        }));
    }

    #[tokio::test(start_paused = true)]
    async fn run_if_ignores_retry_after_like_calculate_delay() {
        let calls = AtomicU32::new(0);
        let policy = RetryPolicy::agent_middleware().with_jitter(Jitter::None);
        let start = tokio::time::Instant::now();
        let result: Result<()> = policy
            .run_if(default_retry_on, || {
                calls.fetch_add(1, Ordering::Relaxed);
                async {
                    Err(Error::Provider {
                        provider: "p".into(),
                        status: Some(429),
                        message: String::new(),
                        retryable: true,
                        retry_after: Some(Duration::from_secs(3600)),
                    })
                }
            })
            .await;
        assert!(result.is_err());
        // Never gives up early, and waits the computed 1 s and 2 s.
        assert_eq!(calls.into_inner(), 3);
        assert_eq!(start.elapsed(), Duration::from_secs(3));
    }

    #[tokio::test(start_paused = true)]
    async fn retries_what_the_predicate_accepts() {
        let calls = AtomicU32::new(0);
        let result: Result<()> = RetryPolicy::agent_middleware()
            .run_if(default_retry_on, || {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(Error::InvalidInput("x".into())) }
            })
            .await;
        assert!(result.is_err());
        assert_eq!(calls.into_inner(), 3);
        let calls = AtomicU32::new(0);
        let result: Result<()> = RetryPolicy::agent_middleware()
            .run_if(default_retry_on, || {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(Error::Interrupted) }
            })
            .await;
        assert!(result.is_err());
        assert_eq!(calls.into_inner(), 1);
    }
}
