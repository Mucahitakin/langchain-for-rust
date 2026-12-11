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
    /// The computed delay times a random factor between `1 - fraction` and
    /// one, as the Stainless SDKs (`openai`, `anthropic`, `groq`) do with
    /// `0.25`.
    Reduce(f64),
    /// The computed delay plus a random delay between zero and this one;
    /// LangGraph's `RetryPolicy(jitter=True)` adds up to one second.
    Additive(Duration),
    /// As [`Additive`](Self::Additive), then capped at
    /// [`max_delay`](RetryPolicy::max_delay), as the Speakeasy SDKs
    /// (`openrouter`) do.
    AdditiveCapped(Duration),
}

/// Which errors [`RetryPolicy::run`] retries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryOn {
    /// Every [retryable](Error::is_retryable) error.
    Retryable,
    /// Transport failures and timeouts ([`Error::Transport`],
    /// [`Error::Timeout`]), never an error status of the server, as
    /// `ChatMistralAI` retries only `httpx.RequestError` and
    /// `httpx.StreamError`.
    Transport,
    /// Transport failures, timeouts and `5xx` statuses, as the Speakeasy
    /// SDKs' `retry_config=(..., ["5XX"])` with `retry_connection_errors=True`
    /// do.
    TransportAndServerErrors,
    /// Timeouts and `429` or `5xx` statuses, `MistralAIEmbeddings`'
    /// `_is_retryable_error`.
    TimeoutsAndBusyStatuses,
    /// Transport failures, timeouts, these statuses, and `400` errors whose
    /// message starts with one of these error codes and `": "` (as
    /// `langchain-http`'s `HttpClient::with_error_code_header` writes them),
    /// as botocore's legacy retry policies match them.
    TransportStatusesAndCodes {
        /// Statuses always retried.
        statuses: &'static [u16],
        /// Error codes retried with status `400`.
        codes: &'static [&'static str],
    },
}

impl RetryOn {
    /// Whether `error` is retried.
    pub fn accepts(self, error: &Error) -> bool {
        match self {
            Self::Retryable => error.is_retryable(),
            Self::Transport => matches!(error, Error::Transport { .. } | Error::Timeout(_)),
            Self::TransportAndServerErrors => matches!(
                error,
                Error::Transport { .. }
                    | Error::Timeout(_)
                    | Error::Provider { status: Some(500..=599), .. }
            ),
            Self::TimeoutsAndBusyStatuses => matches!(
                error,
                Error::Timeout(_) | Error::Provider { status: Some(429 | 500..), .. }
            ),
            Self::TransportStatusesAndCodes { statuses, codes } => match error {
                Error::Transport { .. } | Error::Timeout(_) => true,
                Error::Provider { status: Some(400), message, .. } => codes.iter().any(|code| {
                    message.strip_prefix(code).is_some_and(|rest| rest.starts_with(": "))
                }),
                Error::Provider { status: Some(status), .. } => statuses.contains(status),
                _ => false,
            },
        }
    }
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
    /// Floor of any delay before randomizing, tenacity's
    /// `wait_exponential(min=...)`.
    pub min_delay: Duration,
    /// Which errors [`run`](Self::run) retries.
    pub retry_on: RetryOn,
    /// In [`run`](Self::run): a delay the provider asks for up to this long
    /// is waited, and a longer one is replaced by the computed delay, as the
    /// Stainless SDKs treat `Retry-After` (up to 60 seconds). `None` waits
    /// any requested delay up to [`max_delay`](Self::max_delay) and ends the
    /// retries for a longer one.
    pub retry_after_cap: Option<Duration>,
    /// With [`retry_after_cap`](Self::retry_after_cap): a longer requested
    /// delay ends the retries instead, as the current `openai` SDK does.
    pub refuse_retry_after_over_cap: bool,
    /// In [`run`](Self::run): waits the computed delay even when the
    /// provider asks for another, as tenacity does.
    pub ignore_retry_after: bool,
    /// Stops retrying once this long has passed since the first attempt
    /// began, checked after each failure, Speakeasy's `max_elapsed_time`.
    pub max_elapsed: Option<Duration>,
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
            min_delay: Duration::ZERO,
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::Retryable,
            max_elapsed: None,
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
            min_delay: Duration::ZERO,
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::Retryable,
            max_elapsed: None,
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
            min_delay: Duration::ZERO,
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::Retryable,
            max_elapsed: None,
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
            min_delay: Duration::ZERO,
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::Retryable,
            max_elapsed: None,
        }
    }

    /// The retries of the Stainless SDKs (`groq`, and `openai` before its
    /// 120-second `Retry-After` limit)
    /// with their default `max_retries=2`: `0.5 * 2^n` seconds capped at 8,
    /// times a random factor in `[0.75, 1]`, and a `Retry-After` of up to 60
    /// seconds waited instead.
    pub const fn stainless_sdk() -> Self {
        Self {
            max_retries: 2,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            backoff_factor: 2.0,
            jitter: Jitter::Reduce(0.25),
            min_delay: Duration::ZERO,
            retry_after_cap: Some(Duration::from_secs(60)),
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::Retryable,
            max_elapsed: None,
        }
    }

    /// The retries of the `openai` SDK: those of
    /// [`stainless_sdk`](Self::stainless_sdk), except that a `Retry-After`
    /// of up to 120 seconds (`MAX_RETRY_AFTER_DELAY`) is waited and a longer
    /// one ends the retries (`_should_retry`).
    pub const fn openai_sdk() -> Self {
        Self {
            retry_after_cap: Some(Duration::from_secs(120)),
            refuse_retry_after_over_cap: true,
            ..Self::stainless_sdk()
        }
    }

    /// The retries of the Speakeasy SDKs (`openrouter`) with LangChain's
    /// `BackoffStrategy(initial_interval=500, max_interval=60000,
    /// exponent=1.5, max_elapsed_time=...)`: `0.5 * 1.5^n` seconds plus up to
    /// one second, capped at 60; a `Retry-After` waited as it is; transport
    /// failures, timeouts and `5xx` statuses retried until `max_elapsed`
    /// has passed, with no limit on the number of attempts.
    pub const fn speakeasy_sdk(max_elapsed: Duration) -> Self {
        Self {
            max_retries: u32::MAX,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(60),
            backoff_factor: 1.5,
            jitter: Jitter::AdditiveCapped(Duration::from_secs(1)),
            min_delay: Duration::ZERO,
            retry_after_cap: Some(Duration::MAX),
            refuse_retry_after_over_cap: false,
            ignore_retry_after: false,
            retry_on: RetryOn::TransportAndServerErrors,
            max_elapsed: Some(max_elapsed),
        }
    }

    /// botocore's default `legacy` retry mode (`_retry.json`): 5 attempts,
    /// waits of `random() * 2^(n-1)` seconds with no cap, `Retry-After`
    /// ignored, retrying connection errors and timeouts, statuses 500, 502,
    /// 503, 504, 509 and 429, and `400` errors with a throttling code.
    pub const fn botocore_legacy() -> Self {
        Self {
            max_retries: 4,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::MAX,
            backoff_factor: 2.0,
            jitter: Jitter::Full,
            min_delay: Duration::ZERO,
            retry_on: RetryOn::TransportStatusesAndCodes {
                statuses: &[500, 502, 503, 504, 509, 429],
                codes: &[
                    "ThrottlingException",
                    "ThrottledException",
                    "RequestThrottledException",
                    "Throttling",
                    "ProvisionedThroughputExceededException",
                ],
            },
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: true,
            max_elapsed: None,
        }
    }

    /// `MistralAIEmbeddings`' tenacity retry with its defaults
    /// (`max_retries=5`, `wait_time=30`): `stop_after_attempt(5)` and
    /// `wait_fixed(30)`, retrying timeouts and `429` or `5xx` statuses.
    pub const fn mistral_embeddings() -> Self {
        Self {
            max_retries: 4,
            base_delay: Duration::from_secs(30),
            max_delay: Duration::from_secs(30),
            backoff_factor: 0.0,
            jitter: Jitter::None,
            min_delay: Duration::ZERO,
            retry_on: RetryOn::TimeoutsAndBusyStatuses,
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: true,
            max_elapsed: None,
        }
    }

    /// LangChain's `create_base_retry_decorator` (tenacity) for transport
    /// errors: `stop_after_attempt(max_retries)` and
    /// `wait_exponential(multiplier=1, min=4, max=10)`, retrying only
    /// transport failures and timeouts, as `ChatMistralAI` does.
    pub const fn langchain_transport(max_attempts: u32) -> Self {
        Self {
            max_retries: max_attempts.saturating_sub(1),
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(10),
            backoff_factor: 2.0,
            jitter: Jitter::None,
            min_delay: Duration::from_secs(4),
            retry_after_cap: None,
            refuse_retry_after_over_cap: false,
            ignore_retry_after: true,
            retry_on: RetryOn::Transport,
            max_elapsed: None,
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
        if let Jitter::Relative(fraction) | Jitter::Reduce(fraction) = self.jitter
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
            Jitter::AdditiveCapped(extra) => {
                ceiling.saturating_add(extra.mul_f64(fastrand::f64())).min(self.max_delay)
            }
            Jitter::Reduce(fraction) => {
                if !fraction.is_finite() || fraction <= 0.0 {
                    return ceiling;
                }
                let factor = (1.0 - fraction * fastrand::f64()).max(0.0);
                seconds_or(ceiling.as_secs_f64() * factor, ceiling)
            }
        }
    }

    /// The delay before randomizing, at least [`min_delay`](Self::min_delay).
    fn ceiling(&self, retry: u32) -> Duration {
        self.exponential(retry).max(self.min_delay)
    }

    fn exponential(&self, retry: u32) -> Duration {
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
        let retry_on = self.retry_on;
        self.retry(move |error| retry_on.accepts(error), !self.ignore_retry_after, operation).await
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
        let started = tokio::time::Instant::now();
        loop {
            let error = match operation().await {
                Ok(value) => return Ok(value),
                Err(error) => error,
            };
            if attempt >= self.max_retries
                || matches!(error, Error::Interrupted | Error::Handoff | Error::Drained(_))
                || !retry_on(&error)
                || self.max_elapsed.is_some_and(|budget| started.elapsed() > budget)
            {
                return Err(error);
            }
            let delay =
                match (error.retry_after().filter(|_| honour_retry_after), self.retry_after_cap) {
                    // `0 < retry_after <= MAX_RETRY_AFTER_DELAY`.
                    (Some(requested), Some(cap)) if !requested.is_zero() && requested <= cap => {
                        requested
                    }
                    (Some(requested), Some(cap))
                        if requested > cap && self.refuse_retry_after_over_cap =>
                    {
                        return Err(error);
                    }
                    (Some(_), Some(_)) => self.delay(attempt),
                    (Some(requested), None) if requested > self.max_delay => return Err(error),
                    (Some(requested), None) => requested,
                    (None, _) => self.delay(attempt),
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

    #[test]
    fn waits_like_tenacity_and_the_stainless_sdks() {
        // `wait_exponential(multiplier=1, min=4, max=10)`, 5 attempts.
        let tenacity = RetryPolicy::langchain_transport(5);
        assert_eq!(tenacity.max_retries, 4);
        let waits: Vec<u64> = (0..5).map(|n| tenacity.delay(n).as_secs()).collect();
        assert_eq!(waits, [4, 4, 4, 8, 10]);
        // `min(0.5 * 2**n, 8) * (1 - 0.25 * random())`.
        let sdk = RetryPolicy::stainless_sdk();
        for (n, ceiling) in [(0, 0.5), (1, 1.0), (2, 2.0), (4, 8.0), (6, 8.0)] {
            let delay = sdk.delay(n).as_secs_f64();
            assert!(delay <= ceiling && delay >= ceiling * 0.75, "{n}: {delay}");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn transport_only_leaves_error_statuses_alone() {
        let policy = RetryPolicy::langchain_transport(5);
        let count = |error: fn() -> Error| {
            let calls = AtomicU32::new(0);
            async move {
                let _: Result<()> = policy
                    .run(|| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        async { Err(error()) }
                    })
                    .await;
                calls.into_inner()
            }
        };
        assert_eq!(
            count(|| Error::Transport { message: "reset".into(), retryable: true }).await,
            5
        );
        assert_eq!(count(|| Error::Timeout(Duration::from_secs(1))).await, 5);
        let status = || Error::Provider {
            provider: "p".into(),
            status: Some(503),
            message: "busy".into(),
            retryable: true,
            retry_after: None,
        };
        assert_eq!(count(status).await, 1);
    }

    #[tokio::test(start_paused = true)]
    async fn a_long_retry_after_falls_back_to_the_computed_delay_with_a_cap() {
        let error = || Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: "slow down".into(),
            retryable: true,
            retry_after: Some(Duration::from_secs(120)),
        };
        let calls = AtomicU32::new(0);
        let started = tokio::time::Instant::now();
        let _: Result<()> = RetryPolicy::stainless_sdk()
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(error()) }
            })
            .await;
        // Retried with backoff (at most 0.5 + 1 seconds), not given up.
        assert_eq!(calls.into_inner(), 3);
        assert!(started.elapsed() <= Duration::from_millis(1500));

        // The `openai` SDK waits up to 120 seconds and gives up past that.
        let waited = || Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: "slow down".into(),
            retryable: true,
            retry_after: Some(Duration::from_secs(120)),
        };
        let calls = AtomicU32::new(0);
        let started = tokio::time::Instant::now();
        let _: Result<()> = RetryPolicy::openai_sdk()
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(waited()) }
            })
            .await;
        assert_eq!(calls.into_inner(), 3);
        assert_eq!(started.elapsed(), Duration::from_secs(240));
        let too_long = || Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: "slow down".into(),
            retryable: true,
            retry_after: Some(Duration::from_secs(121)),
        };
        let calls = AtomicU32::new(0);
        let _: Result<()> = RetryPolicy::openai_sdk()
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(too_long()) }
            })
            .await;
        assert_eq!(calls.into_inner(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn speakeasy_retries_server_errors_until_the_time_budget_runs_out() {
        let policy = RetryPolicy::speakeasy_sdk(Duration::from_secs(300));
        for n in [0u32, 3, 20] {
            let delay = policy.delay(n).as_secs_f64();
            let base = (0.5 * 1.5f64.powi(i32::try_from(n).unwrap())).min(60.0);
            assert!(delay >= base && delay <= (base + 1.0).min(60.0), "{n}: {delay}");
        }
        let status = |code| {
            move || Error::Provider {
                provider: "p".into(),
                status: Some(code),
                message: "x".into(),
                retryable: true,
                retry_after: None,
            }
        };
        let calls = AtomicU32::new(0);
        let started = tokio::time::Instant::now();
        let _: Result<()> = policy
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(status(503)()) }
            })
            .await;
        // Retried until the 300 seconds had passed, then given up.
        assert!(calls.into_inner() > 5);
        let elapsed = started.elapsed();
        assert!(elapsed > Duration::from_secs(300) && elapsed <= Duration::from_secs(361));
        // `429` is not in `["5XX"]`.
        let calls = AtomicU32::new(0);
        let _: Result<()> = policy
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(status(429)()) }
            })
            .await;
        assert_eq!(calls.into_inner(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn mistral_embeddings_wait_thirty_seconds_between_five_attempts() {
        let policy = RetryPolicy::mistral_embeddings();
        let busy = || Error::Provider {
            provider: "p".into(),
            status: Some(429),
            message: "x".into(),
            retryable: true,
            retry_after: Some(Duration::from_secs(1)),
        };
        let calls = AtomicU32::new(0);
        let started = tokio::time::Instant::now();
        let _: Result<()> = policy
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(busy()) }
            })
            .await;
        assert_eq!(calls.into_inner(), 5);
        // `Retry-After` is not read by tenacity.
        assert_eq!(started.elapsed(), Duration::from_secs(120));
        let calls = AtomicU32::new(0);
        let _: Result<()> = policy
            .run(|| {
                calls.fetch_add(1, Ordering::Relaxed);
                async { Err(Error::Transport { message: "reset".into(), retryable: true }) }
            })
            .await;
        assert_eq!(calls.into_inner(), 1);
    }

    #[test]
    fn botocore_legacy_retries_what_its_policies_name() {
        let policy = RetryPolicy::botocore_legacy();
        let error = |status, message: &str| Error::Provider {
            provider: "bedrock".into(),
            status: Some(status),
            message: message.into(),
            retryable: true,
            retry_after: None,
        };
        let retried = |e: &Error| policy.retry_on.accepts(e);
        assert!(retried(&error(429, "ThrottlingException: {}")));
        assert!(retried(&error(503, "x")));
        assert!(retried(&error(400, "ThrottlingException: {}")));
        assert!(!retried(&error(400, "ValidationException: {}")));
        assert!(!retried(&error(501, "x")));
        assert!(retried(&Error::Transport { message: "reset".into(), retryable: false }));
        for n in 0..4 {
            assert!(policy.delay(n) <= Duration::from_secs(1 << n));
        }
    }
}
