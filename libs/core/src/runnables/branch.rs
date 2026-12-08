//! Python's `RunnableBranch` and `RouterRunnable`.

use std::collections::BTreeMap;

use super::{BoxRunnable, Runnable};
use crate::{Error, Result};

/// Runs the first branch whose condition holds for the input, or the
/// default. Python's `RunnableBranch`.
///
/// Conditions run one after another on copies of the input. Python requires
/// at least one condition besides the default, which the constructor
/// enforces.
pub struct RunnableBranch<I, O> {
    branches: Vec<(BoxRunnable<I, bool>, BoxRunnable<I, O>)>,
    default: BoxRunnable<I, O>,
}

impl<I, O> Clone for RunnableBranch<I, O> {
    fn clone(&self) -> Self {
        Self { branches: self.branches.clone(), default: self.default.clone() }
    }
}

impl<I, O> std::fmt::Debug for RunnableBranch<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunnableBranch").field("branches", &self.branches.len()).finish()
    }
}

impl<I: Send + 'static, O: Send + 'static> RunnableBranch<I, O> {
    /// Creates a branch with one condition and a default.
    pub fn new(
        condition: impl Runnable<Input = I, Output = bool> + 'static,
        runnable: impl Runnable<Input = I, Output = O> + 'static,
        default: impl Runnable<Input = I, Output = O> + 'static,
    ) -> Self {
        Self {
            branches: vec![(BoxRunnable::new(condition), BoxRunnable::new(runnable))],
            default: BoxRunnable::new(default),
        }
    }

    /// Adds a branch, tried after the earlier ones.
    #[must_use]
    pub fn branch(
        mut self,
        condition: impl Runnable<Input = I, Output = bool> + 'static,
        runnable: impl Runnable<Input = I, Output = O> + 'static,
    ) -> Self {
        self.branches.push((BoxRunnable::new(condition), BoxRunnable::new(runnable)));
        self
    }
}

impl<I: Clone + Send + Sync, O: Send> Runnable for RunnableBranch<I, O> {
    type Input = I;
    type Output = O;

    async fn invoke(&self, input: I) -> Result<O> {
        for (condition, runnable) in &self.branches {
            if condition.invoke(input.clone()).await? {
                return runnable.invoke(input).await;
            }
        }
        self.default.invoke(input).await
    }
}

/// The input of a [`RouterRunnable`]: which runnable, and its input.
/// Python's `RouterInput`.
#[derive(Debug, Clone, PartialEq)]
pub struct RouterInput<I> {
    /// The name of the runnable to run.
    pub key: String,
    /// Its input.
    pub input: I,
}

/// Runs the runnable named by the input's key. Python's `RouterRunnable`.
pub struct RouterRunnable<I, O> {
    runnables: BTreeMap<String, BoxRunnable<I, O>>,
}

impl<I, O> Clone for RouterRunnable<I, O> {
    fn clone(&self) -> Self {
        Self { runnables: self.runnables.clone() }
    }
}

impl<I, O> std::fmt::Debug for RouterRunnable<I, O> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RouterRunnable").field("keys", &self.runnables.keys()).finish()
    }
}

impl<I: Send + 'static, O: Send + 'static> Default for RouterRunnable<I, O> {
    fn default() -> Self {
        Self { runnables: BTreeMap::new() }
    }
}

impl<I: Send + 'static, O: Send + 'static> RouterRunnable<I, O> {
    /// Creates a router without routes.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a route, replacing any with the same key.
    #[must_use]
    pub fn route(
        mut self,
        key: impl Into<String>,
        runnable: impl Runnable<Input = I, Output = O> + 'static,
    ) -> Self {
        self.runnables.insert(key.into(), BoxRunnable::new(runnable));
        self
    }
}

impl<I: Send, O: Send> Runnable for RouterRunnable<I, O> {
    type Input = RouterInput<I>;
    type Output = O;

    async fn invoke(&self, input: RouterInput<I>) -> Result<O> {
        let runnable = self.runnables.get(&input.key).ok_or_else(|| {
            Error::InvalidInput(format!("No runnable associated with key '{}'", input.key))
        })?;
        runnable.invoke(input.input).await
    }
}
