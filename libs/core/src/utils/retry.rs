//! Retry with exponential backoff and full jitter.

use std::future::Future;
use std::time::Duration;

use crate::Result;

/// How often and how patiently to retry errors that report themselves retryable.
#[derive(Debug, Clone, Copy)]
pub struct RetryPolicy {
    /// Attempts after the first one.
    pub max_retries: u32,
    /// Upper bound of the first delay; doubles every attempt.
    pub base_delay: Duration,
    /// Cap on any delay. A provider asking for longer ends the retries.
    pub max_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: 2,
            base_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    /// Never retries.
    pub const fn none() -> Self {
        Self { max_retries: 0, base_delay: Duration::ZERO, max_delay: Duration::ZERO }
    }

    /// Runs `operation` until it succeeds, fails permanently, or retries run out.
    pub async fn run<T, F, Fut>(&self, mut operation: F) -> Result<T>
    where
        F: FnMut() -> Fut,
        Fut: Future<Output = Result<T>>,
    {
        let mut attempt = 0;
        loop {
            let error = match operation().await {
                Ok(value) => return Ok(value),
                Err(error) => error,
            };
            if attempt >= self.max_retries || !error.is_retryable() {
                return Err(error);
            }
            let delay = match error.retry_after() {
                Some(requested) if requested > self.max_delay => return Err(error),
                Some(requested) => requested,
                None => self.backoff(attempt),
            };
            tokio::time::sleep(delay).await;
            attempt += 1;
        }
    }

    fn backoff(&self, attempt: u32) -> Duration {
        let factor = 2u32.saturating_pow(attempt);
        let ceiling = self.base_delay.saturating_mul(factor).min(self.max_delay);
        ceiling.mul_f64(fastrand::f64())
    }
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
}
