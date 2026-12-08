//! Settings of one run.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::Result;
use langchain_core::callbacks::CallbackHandler;
use langgraph_checkpoint::ThreadKey;
use serde_json::{Map, Value};

use super::{Durability, Rewrite};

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
    /// Set by the caller; otherwise a default applies.
    pub(crate) step_limit: Option<usize>,
    pub(crate) max_concurrency: usize,
    pub(crate) context: Option<Arc<dyn Any + Send + Sync>>,
    pub(crate) durability: Durability,
    pub(crate) callbacks: Vec<Arc<dyn CallbackHandler>>,
    pub(crate) tags: Vec<String>,
    pub(crate) metadata: Map<String, Value>,
    pub(crate) run_name: Option<String>,
    pub(crate) rewrite: Option<Rewrite>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            thread: None,
            checkpoint_id: None,
            step_limit: None,
            max_concurrency: 64,
            context: None,
            durability: Durability::Sync,
            callbacks: Vec::new(),
            tags: Vec::new(),
            metadata: Map::new(),
            run_name: None,
            rewrite: None,
        }
    }
}

impl RunConfig {
    /// The step limit unless one is set, LangGraph's `DEFAULT_RECURSION_LIMIT`.
    pub const DEFAULT_STEP_LIMIT: usize = 10_007;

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

    /// Sets the most steps one run may take, LangGraph's `recursion_limit`;
    /// [`DEFAULT_STEP_LIMIT`](Self::DEFAULT_STEP_LIMIT) unless set. A run that
    /// needs more fails with
    /// [`Error::LimitExceeded`](langchain_core::Error::LimitExceeded) and the
    /// message of `GraphRecursionError`. Steps are counted as in LangGraph: a
    /// run from new input may finish within `steps` steps and fails after
    /// executing one more, one that continues a saved checkpoint (an answer
    /// to an interrupt, say) gets one step more. Each subgraph counts its own.
    #[must_use]
    pub fn with_step_limit(mut self, steps: usize) -> Self {
        self.step_limit = Some(steps);
        self
    }

    /// The same as [`with_step_limit`](Self::with_step_limit), under
    /// LangGraph's name.
    #[must_use]
    pub fn with_recursion_limit(self, limit: usize) -> Self {
        self.with_step_limit(limit)
    }

    /// Sets the step limit unless one was set already, like the defaults a
    /// graph binds with `with_config` in LangGraph, which a config given to
    /// the run overrides.
    #[must_use]
    pub fn with_default_step_limit(mut self, steps: usize) -> Self {
        self.step_limit.get_or_insert(steps);
        self
    }

    /// The most steps one run may take.
    pub fn step_limit(&self) -> usize {
        self.step_limit.unwrap_or(Self::DEFAULT_STEP_LIMIT)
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

    /// Adds a handler that receives the events of the run, the same ones
    /// `stream_events` yields, like `callbacks` in a LangChain config. It
    /// also receives the events of nested graphs and tasks.
    #[must_use]
    pub fn with_callback(mut self, handler: Arc<dyn CallbackHandler>) -> Self {
        self.callbacks.push(handler);
        self
    }

    /// Adds several handlers; see [`with_callback`](Self::with_callback).
    #[must_use]
    pub fn with_callbacks(
        mut self,
        handlers: impl IntoIterator<Item = Arc<dyn CallbackHandler>>,
    ) -> Self {
        self.callbacks.extend(handlers);
        self
    }

    /// Adds tags to the events of the run and of everything in it.
    #[must_use]
    pub fn with_tags<S: Into<String>>(mut self, tags: impl IntoIterator<Item = S>) -> Self {
        self.tags.extend(tags.into_iter().map(Into::into));
        self
    }

    /// Adds metadata to the events of the run and of everything in it.
    #[must_use]
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Names the run in its events; `LangGraph` by default, or the name of
    /// an entrypoint.
    #[must_use]
    pub fn with_run_name(mut self, name: impl Into<String>) -> Self {
        self.run_name = Some(name.into());
        self
    }

    /// The name given with [`with_run_name`](Self::with_run_name).
    pub fn run_name(&self) -> Option<&str> {
        self.run_name.as_deref()
    }

    /// The data given with [`with_context`](Self::with_context), whatever
    /// its type.
    pub fn context_any(&self) -> Option<&Arc<dyn Any + Send + Sync>> {
        self.context.as_ref()
    }

    /// Whether anyone receives events of the run besides a stream.
    pub(crate) fn has_callbacks(&self) -> bool {
        !self.callbacks.is_empty()
    }
}
