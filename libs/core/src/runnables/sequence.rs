//! Sequential composition.

use futures::stream::BoxStream;

use super::{Runnable, StreamRunnable};
use crate::Result;

/// Runs `first`, then `second` on its output.
#[derive(Debug, Clone)]
pub struct Pipe<A, B> {
    first: A,
    second: B,
}

impl<A, B> Pipe<A, B> {
    pub(super) fn new(first: A, second: B) -> Self {
        Self { first, second }
    }
}

impl<A, B> Runnable for Pipe<A, B>
where
    A: Runnable,
    B: Runnable<Input = A::Output>,
{
    type Input = A::Input;
    type Output = B::Output;

    async fn invoke(&self, input: A::Input) -> Result<B::Output> {
        let middle = self.first.invoke(input).await?;
        self.second.invoke(middle).await
    }
}

impl<A, B> StreamRunnable for Pipe<A, B>
where
    A: Runnable,
    B: StreamRunnable<Input = A::Output>,
{
    type Chunk = B::Chunk;

    async fn stream(&self, input: A::Input) -> Result<BoxStream<'static, Result<B::Chunk>>> {
        let middle = self.first.invoke(input).await?;
        self.second.stream(middle).await
    }
}
