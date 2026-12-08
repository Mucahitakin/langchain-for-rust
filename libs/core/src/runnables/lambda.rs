//! Python's `RunnableLambda` for plain functions.

use std::marker::PhantomData;

use futures::StreamExt;
use futures::stream::{self, BoxStream};

use super::{Runnable, StreamRunnable};
use crate::Result;

/// A runnable made from a plain function. Python's `RunnableLambda` with a
/// synchronous function; for an async one use
/// [`runnable_fn`](super::runnable_fn). Python also runs a runnable that the
/// function returns; here the function returns the output itself.
pub struct RunnableLambda<F, I> {
    function: F,
    input: PhantomData<fn(I)>,
}

impl<F: Clone, I> Clone for RunnableLambda<F, I> {
    fn clone(&self) -> Self {
        Self { function: self.function.clone(), input: PhantomData }
    }
}

impl<F, I> std::fmt::Debug for RunnableLambda<F, I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("RunnableLambda")
    }
}

impl<F, I, O> RunnableLambda<F, I>
where
    F: Fn(I) -> Result<O> + Send + Sync,
{
    /// Wraps a function.
    pub fn new(function: F) -> Self {
        Self { function, input: PhantomData }
    }
}

impl<F, I, O> Runnable for RunnableLambda<F, I>
where
    F: Fn(I) -> Result<O> + Send + Sync,
    I: Send,
    O: Send,
{
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        (self.function)(input)
    }
}

impl<F, I, O> StreamRunnable for RunnableLambda<F, I>
where
    F: Fn(I) -> Result<O> + Send + Sync,
    I: Send,
    O: Send + 'static,
{
    /// The whole output, once, as Python streams a function that is not a
    /// generator.
    type Chunk = O;

    async fn stream(&self, input: I) -> Result<BoxStream<'static, Result<O>>> {
        Ok(stream::iter([(self.function)(input)]).boxed())
    }
}
