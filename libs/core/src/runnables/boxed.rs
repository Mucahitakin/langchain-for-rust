//! Type-erased runnable.

use std::sync::Arc;

use futures::future::BoxFuture;

use super::Runnable;
use crate::Result;

trait ErasedRunnable<I, O>: Send + Sync {
    fn invoke_boxed(&self, input: I) -> BoxFuture<'_, Result<O>>;
}

impl<R: Runnable> ErasedRunnable<R::Input, R::Output> for R {
    fn invoke_boxed(&self, input: R::Input) -> BoxFuture<'_, Result<R::Output>> {
        Box::pin(self.invoke(input))
    }
}

/// A cheaply cloneable runnable whose concrete type is hidden.
pub struct BoxRunnable<I, O>(Arc<dyn ErasedRunnable<I, O>>);

impl<I: Send, O: Send> BoxRunnable<I, O> {
    /// Wraps a runnable.
    pub fn new(runnable: impl Runnable<Input = I, Output = O> + 'static) -> Self {
        Self(Arc::new(runnable))
    }
}

impl<I, O> Clone for BoxRunnable<I, O> {
    fn clone(&self) -> Self {
        Self(Arc::clone(&self.0))
    }
}

impl<I: Send, O: Send> Runnable for BoxRunnable<I, O> {
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        self.0.invoke_boxed(input).await
    }
}
