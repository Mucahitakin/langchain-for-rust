//! Python's `RunnableWithFallbacks` and `RunnableRetry`.

use std::sync::Arc;
use std::time::Duration;

use super::{BoxRunnable, Runnable};
use crate::{Error, Result};

type ErrorFilter = Arc<dyn Fn(&Error) -> bool + Send + Sync>;

/// tenacity's `MAX_WAIT` (`sys.maxsize / 2`), the default `max` of
/// `wait_exponential_jitter`, in seconds.
const TENACITY_MAX_WAIT: f64 = 4_611_686_018_427_387_903.5;

/// Tries a runnable, then each fallback in order, on errors the filter
/// accepts (all by default). Python's `RunnableWithFallbacks`.
///
/// An error the filter rejects is returned at once; when every runnable
/// fails, the first error is returned, as in Python. Python's
/// `exception_key` is not supported.
pub struct RunnableWithFallbacks<I, O> {
    runnable: BoxRunnable<I, O>,
    fallbacks: Vec<BoxRunnable<I, O>>,
    exceptions_to_handle: ErrorFilter,
}

impl<I, O> Clone for RunnableWithFallbacks<I, O> {
    fn clone(&self) -> Self {
        Self {
            runnable: self.runnable.clone(),
            fallbacks: self.fallbacks.clone(),
            exceptions_to_handle: Arc::clone(&self.exceptions_to_handle),
        }
    }
}

impl<I, O> std::fmt::Debug for RunnableWithFallbacks<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnableWithFallbacks").field("fallbacks", &self.fallbacks.len()).finish()
    }
}

impl<I: Send + 'static, O: Send + 'static> RunnableWithFallbacks<I, O> {
    /// Creates the wrapper. Python's `runnable.with_fallbacks(fallbacks)`.
    pub fn new(
        runnable: impl Runnable<Input = I, Output = O> + 'static,
        fallbacks: Vec<BoxRunnable<I, O>>,
    ) -> Self {
        Self {
            runnable: BoxRunnable::new(runnable),
            fallbacks,
            exceptions_to_handle: Arc::new(|_| true),
        }
    }

    /// Falls back only on errors for which `filter` is true. Python's
    /// `exceptions_to_handle`.
    #[must_use]
    pub fn with_exceptions_to_handle(
        mut self,
        filter: impl Fn(&Error) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.exceptions_to_handle = Arc::new(filter);
        self
    }
}

impl<I: Clone + Send + Sync, O: Send> Runnable for RunnableWithFallbacks<I, O> {
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        let mut first_error = None;
        for runnable in std::iter::once(&self.runnable).chain(&self.fallbacks) {
            match runnable.invoke(input.clone()).await {
                Ok(output) => return Ok(output),
                Err(error) if (self.exceptions_to_handle)(&error) => {
                    first_error.get_or_insert(error);
                }
                Err(error) => return Err(error),
            }
        }
        Err(first_error
            .unwrap_or_else(|| Error::InvalidInput("No error stored at end of fallbacks.".into())))
    }
}

/// Retries a runnable on errors the filter accepts (all by default), up to
/// `stop_after_attempt` attempts (3), waiting with exponential backoff and
/// jitter in between. Python's `RunnableRetry` (`runnable.with_retry()`).
///
/// The wait after failed attempt `n` (from 1) is `initial * exp_base^(n - 1)`
/// plus a random `0..jitter` seconds, capped at `max`: tenacity's
/// `wait_exponential_jitter` with its defaults (initial 1, max
/// `sys.maxsize / 2`, exp_base 2, jitter 1). A delay the provider asks for
/// (`Retry-After`) is ignored, as tenacity ignores it. Built by
/// [`RunnableExt::with_retry`](super::RunnableExt::with_retry); for the
/// HTTP clients' policy, which retries only retryable errors and honours
/// `Retry-After`, see
/// [`RunnableExt::with_retry_policy`](super::RunnableExt::with_retry_policy).
///
/// [`batch`](super::RunnableExt::batch) retries each input on its own,
/// where Python reruns the failed inputs of a batch together; the attempts
/// each input gets are the same.
#[derive(Clone)]
pub struct RunnableRetry<R> {
    inner: R,
    retry_if: ErrorFilter,
    stop_after_attempt: u32,
    wait_exponential_jitter: bool,
    initial: f64,
    max: f64,
    exp_base: f64,
    jitter: f64,
}

impl<R> std::fmt::Debug for RunnableRetry<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnableRetry")
            .field("stop_after_attempt", &self.stop_after_attempt)
            .field("wait_exponential_jitter", &self.wait_exponential_jitter)
            .finish_non_exhaustive()
    }
}

impl<R: Runnable> RunnableRetry<R> {
    /// Wraps a runnable with Python's defaults.
    pub fn new(inner: R) -> Self {
        Self {
            inner,
            retry_if: Arc::new(|_| true),
            stop_after_attempt: 3,
            wait_exponential_jitter: true,
            initial: 1.0,
            max: TENACITY_MAX_WAIT,
            exp_base: 2.0,
            jitter: 1.0,
        }
    }

    /// Retries only errors for which `filter` is true. Python's
    /// `retry_if_exception_type`.
    #[must_use]
    pub fn with_retry_if(
        mut self,
        filter: impl Fn(&Error) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.retry_if = Arc::new(filter);
        self
    }

    /// Total attempts, Python's `stop_after_attempt` (3); `0` never stops,
    /// as Python sets no stop condition for it.
    #[must_use]
    pub fn with_stop_after_attempt(mut self, attempts: u32) -> Self {
        self.stop_after_attempt = attempts;
        self
    }

    /// Whether to wait between attempts. Python's `wait_exponential_jitter`.
    #[must_use]
    pub fn with_wait_exponential_jitter(mut self, wait: bool) -> Self {
        self.wait_exponential_jitter = wait;
        self
    }

    /// Backoff settings in seconds. Python's `exponential_jitter_params`.
    #[must_use]
    pub fn with_exponential_jitter_params(
        mut self,
        initial: f64,
        max: f64,
        exp_base: f64,
        jitter: f64,
    ) -> Self {
        (self.initial, self.max, self.exp_base, self.jitter) = (initial, max, exp_base, jitter);
        self
    }

    fn wait(&self, attempt: u32) -> Duration {
        if !self.wait_exponential_jitter {
            return Duration::ZERO;
        }
        let jitter = fastrand::f64() * self.jitter;
        let exponent = i32::try_from(attempt.saturating_sub(1)).unwrap_or(i32::MAX);
        let mut seconds = self.initial * self.exp_base.powi(exponent) + jitter;
        if !seconds.is_finite() {
            seconds = self.max;
        }
        Duration::try_from_secs_f64(seconds.min(self.max).max(0.0)).unwrap_or(Duration::MAX)
    }
}

impl<R: Runnable> Runnable for RunnableRetry<R>
where
    R::Input: Clone + Sync,
{
    type Input = R::Input;
    type Output = R::Output;

    async fn invoke(&self, input: R::Input) -> Result<R::Output> {
        let mut attempt = 1;
        loop {
            match self.inner.invoke(input.clone()).await {
                Ok(output) => return Ok(output),
                Err(error)
                    if (self.stop_after_attempt == 0 || attempt < self.stop_after_attempt)
                        && (self.retry_if)(&error) =>
                {
                    tokio::time::sleep(self.wait(attempt)).await;
                    attempt = attempt.saturating_add(1);
                }
                Err(error) => return Err(error),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runnables::runnable_fn;

    #[test]
    fn waits_like_tenacity_without_a_60_second_cap() {
        let retry = || RunnableRetry::new(runnable_fn(|x: i32| async move { Ok(x) }));
        // After the 8th failure: 2^7 = 128 s plus up to 1 s of jitter.
        let wait = retry().wait(8).as_secs_f64();
        assert!((128.0..=129.0).contains(&wait), "{wait}");
        let capped = retry().with_exponential_jitter_params(1.0, 10.0, 2.0, 1.0);
        assert_eq!(capped.wait(8), Duration::from_secs(10));
        assert_eq!(retry().with_wait_exponential_jitter(false).wait(1), Duration::ZERO);
    }
}
