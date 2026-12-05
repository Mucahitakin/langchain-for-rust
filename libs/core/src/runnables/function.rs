//! Async closures as runnables.

use std::future::Future;
use std::marker::PhantomData;

use super::Runnable;
use crate::Result;

/// A runnable made from an async closure. See [`runnable_fn`].
pub struct RunnableFn<F, I> {
    function: F,
    input: PhantomData<fn(I)>,
}

/// Turns an async closure into a runnable.
pub fn runnable_fn<F, I, O, Fut>(function: F) -> RunnableFn<F, I>
where
    F: Fn(I) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O>> + Send,
{
    RunnableFn { function, input: PhantomData }
}

impl<F, I, O, Fut> Runnable for RunnableFn<F, I>
where
    F: Fn(I) -> Fut + Send + Sync,
    Fut: Future<Output = Result<O>> + Send,
    I: Send,
    O: Send,
{
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        (self.function)(input).await
    }
}
