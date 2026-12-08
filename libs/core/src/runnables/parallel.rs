//! Concurrent composition.

use std::collections::BTreeMap;

use futures::future::{try_join, try_join_all};

use super::{BoxRunnable, Runnable};
use crate::Result;

/// Runs two steps concurrently and returns both outputs.
#[derive(Debug, Clone)]
pub struct Join<A, B> {
    left: A,
    right: B,
}

impl<A, B> Join<A, B> {
    pub(super) fn new(left: A, right: B) -> Self {
        Self { left, right }
    }
}

impl<A, B> Runnable for Join<A, B>
where
    A: Runnable,
    B: Runnable<Input = A::Input>,
    A::Input: Clone,
{
    type Input = A::Input;
    type Output = (A::Output, B::Output);

    async fn invoke(&self, input: A::Input) -> Result<Self::Output> {
        try_join(self.left.invoke(input.clone()), self.right.invoke(input)).await
    }
}

/// Runs named steps concurrently on copies of the same input and returns
/// their outputs by name. Python's `RunnableParallel` (also `RunnableMap`);
/// use `O = serde_json::Value` for steps with different output types.
pub struct ParallelMap<I, O> {
    steps: BTreeMap<String, BoxRunnable<I, O>>,
}

impl<I: Send, O: Send> ParallelMap<I, O> {
    /// Creates an empty map.
    pub fn new() -> Self {
        Self { steps: BTreeMap::new() }
    }

    /// Adds a step, replacing any with the same name.
    #[must_use]
    pub fn step(
        mut self,
        name: impl Into<String>,
        runnable: impl Runnable<Input = I, Output = O> + 'static,
    ) -> Self {
        self.steps.insert(name.into(), BoxRunnable::new(runnable));
        self
    }

    /// The step names, sorted.
    pub fn names(&self) -> Vec<String> {
        self.steps.keys().cloned().collect()
    }

    pub(super) fn steps(&self) -> impl Iterator<Item = (&String, &BoxRunnable<I, O>)> {
        self.steps.iter()
    }
}

/// Python's name for [`ParallelMap`].
pub type RunnableParallel<I, O> = ParallelMap<I, O>;
/// Python's other name for [`ParallelMap`].
pub type RunnableMap<I, O> = ParallelMap<I, O>;

impl<I: Send, O: Send> Default for ParallelMap<I, O> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I: Clone + Send, O: Send> Runnable for ParallelMap<I, O> {
    type Input = I;
    type Output = BTreeMap<String, O>;

    async fn invoke(&self, input: I) -> Result<BTreeMap<String, O>> {
        let mut pending = Vec::with_capacity(self.steps.len());
        for (name, step) in &self.steps {
            let input = input.clone();
            pending.push(async move { Ok((name.clone(), step.invoke(input).await?)) });
        }
        Ok(try_join_all(pending).await?.into_iter().collect())
    }
}
