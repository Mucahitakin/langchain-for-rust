//! Settings of one run.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::Result;
use langgraph_checkpoint::ThreadKey;
use serde_json::Value;

use super::Durability;

/// What to run.
#[derive(Debug, Clone)]
pub enum Input<U> {
    /// Apply an update to the saved state and start from the beginning.
    New(U),
    /// Carry on with unfinished work after an error, a crash, or a pause.
    Continue,
    /// Answer interrupts and carry on.
    Resume(Answers),
}

/// Answers to interrupts.
#[derive(Debug, Clone)]
pub enum Answers {
    /// Answer to the only open interrupt. An error if there are several.
    One(Value),
    /// Answers by interrupt identifier. The others stay open.
    ById(BTreeMap<String, Value>),
}

/// Settings of one run.
#[derive(Clone)]
pub struct RunConfig {
    pub(crate) thread: Option<ThreadKey>,
    pub(crate) checkpoint_id: Option<String>,
    pub(crate) step_limit: usize,
    pub(crate) max_concurrency: usize,
    pub(crate) context: Option<Arc<dyn Any + Send + Sync>>,
    pub(crate) durability: Durability,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            thread: None,
            checkpoint_id: None,
            step_limit: 1000,
            max_concurrency: 64,
            context: None,
            durability: Durability::Sync,
        }
    }
}

impl RunConfig {
    /// Settings for a conversation. Requires a checkpointer.
    ///
    /// Whoever picks the identifier can read and change that conversation, so
    /// check that it belongs to the current user.
    pub fn thread(id: impl Into<String>) -> Result<Self> {
        Ok(Self { thread: Some(ThreadKey::root(id)?), ..Self::default() })
    }

    /// Starts from an older checkpoint. The later ones stay in the history.
    #[must_use]
    pub fn at_checkpoint(mut self, id: impl Into<String>) -> Self {
        self.checkpoint_id = Some(id.into());
        self
    }

    /// Sets the most steps one run may take. Each subgraph counts its own.
    #[must_use]
    pub fn with_step_limit(mut self, steps: usize) -> Self {
        self.step_limit = steps;
        self
    }

    /// Sets how many nodes of a step may run at once.
    #[must_use]
    pub fn with_max_concurrency(mut self, nodes: usize) -> Self {
        self.max_concurrency = nodes.max(1);
        self
    }

    /// Passes data to nodes that is never saved, such as the current user.
    #[must_use]
    pub fn with_context<T: Send + Sync + 'static>(mut self, context: T) -> Self {
        self.context = Some(Arc::new(context));
        self
    }

    /// Sets when checkpoints are written; [`Durability::Sync`] by default.
    /// Nested graphs follow the run they are part of.
    #[must_use]
    pub fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = durability;
        self
    }
}
