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

    /// Python's `RunnableSequence.batch(..., return_exceptions=True)`: each
    /// step runs as a batch over the inputs that have not failed yet, so a
    /// step's own `batch` (such as a retry's) applies.
    async fn batch(&self, inputs: Vec<A::Input>, max_concurrency: usize) -> Vec<Result<B::Output>> {
        let count = inputs.len();
        let mut results: Vec<Option<Result<B::Output>>> = (0..count).map(|_| None).collect();
        let mut ok = Vec::new();
        let mut indices = Vec::new();
        for (index, middle) in
            self.first.batch(inputs, max_concurrency).await.into_iter().enumerate()
        {
            match middle {
                Ok(middle) => {
                    ok.push(middle);
                    indices.push(index);
                }
                Err(error) => results[index] = Some(Err(error)),
            }
        }
        if !ok.is_empty() {
            let outputs = self.second.batch(ok, max_concurrency).await;
            for (index, output) in indices.into_iter().zip(outputs) {
                results[index] = Some(output);
            }
        }
        results
            .into_iter()
            .map(|result| {
                result
                    .unwrap_or_else(|| Err(crate::Error::Value("no result for this input".into())))
            })
            .collect()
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
