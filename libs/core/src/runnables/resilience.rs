//! Retry, timeout, and fallback wrappers.

use std::time::Duration;

use super::Runnable;
use crate::utils::RetryPolicy;
use crate::{Error, Result};

/// Retries the inner step on retryable errors.
#[derive(Debug, Clone)]
pub struct WithRetry<R> {
    inner: R,
    policy: RetryPolicy,
}

impl<R> WithRetry<R> {
    pub(super) fn new(inner: R, policy: RetryPolicy) -> Self {
        Self { inner, policy }
    }
}

impl<R: Runnable> Runnable for WithRetry<R>
where
    R::Input: Clone + Sync,
{
    type Input = R::Input;
    type Output = R::Output;

    async fn invoke(&self, input: R::Input) -> Result<R::Output> {
        self.policy.run(|| self.inner.invoke(input.clone())).await
    }
}

/// Bounds how long the inner step may take.
#[derive(Debug, Clone)]
pub struct WithTimeout<R> {
    inner: R,
    limit: Duration,
}

impl<R> WithTimeout<R> {
    pub(super) fn new(inner: R, limit: Duration) -> Self {
        Self { inner, limit }
    }
}

impl<R: Runnable> Runnable for WithTimeout<R> {
    type Input = R::Input;
    type Output = R::Output;

    async fn invoke(&self, input: R::Input) -> Result<R::Output> {
        tokio::time::timeout(self.limit, self.inner.invoke(input))
            .await
            .unwrap_or(Err(Error::Timeout(self.limit)))
    }
}

/// Runs a second step if the first fails.
#[derive(Debug, Clone)]
pub struct WithFallback<A, B> {
    primary: A,
    fallback: B,
}

impl<A, B> WithFallback<A, B> {
    pub(super) fn new(primary: A, fallback: B) -> Self {
        Self { primary, fallback }
    }
}

impl<A, B> Runnable for WithFallback<A, B>
where
    A: Runnable,
    B: Runnable<Input = A::Input, Output = A::Output>,
    A::Input: Clone,
{
    type Input = A::Input;
    type Output = A::Output;

    async fn invoke(&self, input: A::Input) -> Result<A::Output> {
        match self.primary.invoke(input.clone()).await {
            Ok(output) => Ok(output),
            Err(_) => self.fallback.invoke(input).await,
        }
    }
}
