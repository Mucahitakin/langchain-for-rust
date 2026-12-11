//! Runnable traits.

use std::future::Future;
use std::time::Duration;

use futures::StreamExt;
use futures::stream::{self, BoxStream};

use serde_json::Value;

use super::{
    BoxRunnable, Dict, Join, ParallelMap, PickKeys, Pipe, RunnableAssign, RunnablePick,
    RunnableRetry, RunnableWithFallbacks, RunnableWithListeners, WithFallback, WithRetry,
    WithTimeout,
};
use crate::Result;
use crate::utils::RetryPolicy;

/// An async step with one input and one output.
pub trait Runnable: Send + Sync {
    /// Input type.
    type Input: Send;
    /// Output type.
    type Output: Send;

    /// Runs the step.
    fn invoke(&self, input: Self::Input) -> impl Future<Output = Result<Self::Output>> + Send;

    /// Runs many inputs with at most `max_concurrency` in flight, Python's
    /// `batch(..., return_exceptions=True)`. Results keep the input order
    /// and one failure does not affect the others. Steps whose Python
    /// `batch` differs from running each input (a sequence, a retry)
    /// override it.
    fn batch(
        &self,
        inputs: Vec<Self::Input>,
        max_concurrency: usize,
    ) -> impl Future<Output = Vec<Result<Self::Output>>> + Send {
        stream::iter(inputs.into_iter().map(|input| self.invoke(input)))
            .buffered(max_concurrency.max(1))
            .collect()
    }
}

/// A step that can also produce its output incrementally.
pub trait StreamRunnable: Runnable {
    /// One increment.
    type Chunk: Send;

    /// Starts the step and returns its increments.
    fn stream(
        &self,
        input: Self::Input,
    ) -> impl Future<Output = Result<BoxStream<'static, Result<Self::Chunk>>>> + Send;
}

/// Combinators available on every [`Runnable`].
pub trait RunnableExt: Runnable + Sized {
    /// Feeds this step's output into `next`.
    fn pipe<B: Runnable<Input = Self::Output>>(self, next: B) -> Pipe<Self, B> {
        Pipe::new(self, next)
    }

    /// Runs this and `other` concurrently on copies of the same input.
    fn join<B: Runnable<Input = Self::Input>>(self, other: B) -> Join<Self, B> {
        Join::new(self, other)
    }

    /// Retries every error up to three attempts in all, with tenacity's
    /// exponential backoff and jitter: Python's `with_retry()` with its
    /// defaults. Configure it with [`RunnableRetry`]'s builders
    /// (`retry_if_exception_type`, `stop_after_attempt`, ...). Do not wrap
    /// steps with side effects.
    fn with_retry(self) -> RunnableRetry<Self> {
        RunnableRetry::new(self)
    }

    /// Retries [retryable](crate::Error::is_retryable) errors with `policy`,
    /// waiting what the provider asks for (`Retry-After`) as the HTTP
    /// clients do. Not a Python API; see [`with_retry`](Self::with_retry)
    /// for Python's. Do not wrap steps with side effects.
    fn with_retry_policy(self, policy: RetryPolicy) -> WithRetry<Self> {
        WithRetry::new(self, policy)
    }

    /// Fails with [`Error::Timeout`](crate::Error::Timeout) after `limit`.
    fn with_timeout(self, limit: Duration) -> WithTimeout<Self> {
        WithTimeout::new(self, limit)
    }

    /// Runs `fallback` on the same input if this step fails.
    fn with_fallback<B>(self, fallback: B) -> WithFallback<Self, B>
    where
        B: Runnable<Input = Self::Input, Output = Self::Output>,
    {
        WithFallback::new(self, fallback)
    }

    /// Tries `fallbacks` in order when this step fails. Python's
    /// `with_fallbacks`; see [`RunnableWithFallbacks`] to choose which errors
    /// fall back.
    fn with_fallbacks(
        self,
        fallbacks: Vec<BoxRunnable<Self::Input, Self::Output>>,
    ) -> RunnableWithFallbacks<Self::Input, Self::Output>
    where
        Self: 'static,
        Self::Input: 'static,
        Self::Output: 'static,
    {
        RunnableWithFallbacks::new(self, fallbacks)
    }

    /// Calls listeners on start, end, and error. Python's `with_listeners`.
    fn with_listeners(self) -> RunnableWithListeners<Self> {
        RunnableWithListeners::new(self)
    }

    /// Adds the outputs of `mapper` to this step's output object. Python's
    /// `Runnable.assign`.
    fn assign(self, mapper: ParallelMap<Dict, Value>) -> Pipe<Self, RunnableAssign>
    where
        Self: Runnable<Output = Dict>,
    {
        Pipe::new(self, RunnableAssign::new(mapper))
    }

    /// Takes keys from this step's output object. Python's `Runnable.pick`.
    fn pick(self, keys: impl Into<PickKeys>) -> Pipe<Self, RunnablePick>
    where
        Self: Runnable<Output = Dict>,
    {
        Pipe::new(self, RunnablePick::new(keys))
    }

    /// Runs many inputs with at most `max_concurrency` in flight and yields
    /// each result as soon as it is ready, with the index of its input.
    /// Python's `batch_as_completed(..., return_exceptions=True)`; stop at
    /// the first error to get `return_exceptions=False`.
    fn batch_as_completed(
        &self,
        inputs: Vec<Self::Input>,
        max_concurrency: usize,
    ) -> BoxStream<'_, (usize, Result<Self::Output>)> {
        stream::iter(inputs.into_iter().enumerate().map(|(index, input)| {
            let call = self.invoke(input);
            async move { (index, call.await) }
        }))
        .buffer_unordered(max_concurrency.max(1))
        .boxed()
    }

    /// Erases the concrete type.
    fn boxed(self) -> BoxRunnable<Self::Input, Self::Output>
    where
        Self: 'static,
    {
        BoxRunnable::new(self)
    }
}

impl<R: Runnable> RunnableExt for R {}
