//! Settings of one run.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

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
    /// `None`: as many as are scheduled, as in Python.
    pub(crate) max_concurrency: Option<usize>,
    pub(crate) context: Option<Arc<dyn Any + Send + Sync>>,
    /// `None` unless set, so that a merge can tell.
    pub(crate) durability: Option<Durability>,
    pub(crate) callbacks: Vec<Arc<dyn CallbackHandler>>,
    pub(crate) tags: Vec<String>,
    pub(crate) metadata: Map<String, Value>,
    pub(crate) run_name: Option<String>,
    pub(crate) run_id: Option<String>,
    pub(crate) rewrite: Option<Rewrite>,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            thread: None,
            checkpoint_id: None,
            step_limit: None,
            max_concurrency: None,
            context: None,
            durability: None,
            callbacks: Vec::new(),
            tags: Vec::new(),
            metadata: Map::new(),
            run_name: None,
            run_id: None,
            rewrite: None,
        }
    }
}

impl RunConfig {
    /// The step limit unless one is set or the environment variable
    /// `LANGGRAPH_DEFAULT_RECURSION_LIMIT` gives another, LangGraph's
    /// `DEFAULT_RECURSION_LIMIT`; see
    /// [`default_step_limit`](Self::default_step_limit).
    pub const DEFAULT_STEP_LIMIT: usize = 10_007;

    /// The step limit of runs that set none: `LANGGRAPH_DEFAULT_RECURSION_LIMIT`
    /// if it is set, read once like Python reads it at import, else
    /// [`DEFAULT_STEP_LIMIT`](Self::DEFAULT_STEP_LIMIT).
    ///
    /// Python fails to import with a value that is not a whole number; here
    /// that is an [`Error::Config`](langchain_core::Error::Config) with
    /// Python's message, `invalid literal for int() with base 10: '...'`,
    /// at the first use. A limit below 1 is read (negative ones as 0), and a
    /// run with it fails, as in Python; see [`with_step_limit`](Self::with_step_limit).
    pub fn default_step_limit() -> Result<usize> {
        static LIMIT: LazyLock<std::result::Result<usize, String>> =
            LazyLock::new(|| match std::env::var("LANGGRAPH_DEFAULT_RECURSION_LIMIT") {
                Ok(value) => parse_python_int(&value),
                Err(std::env::VarError::NotPresent) => Ok(RunConfig::DEFAULT_STEP_LIMIT),
                Err(std::env::VarError::NotUnicode(value)) => {
                    parse_python_int(&value.to_string_lossy())
                }
            });
        LIMIT.clone().map_err(langchain_core::Error::Config)
    }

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
    /// [`default_step_limit`](Self::default_step_limit) unless set. A run that
    /// needs more fails with
    /// [`Error::LimitExceeded`](langchain_core::Error::LimitExceeded) and the
    /// message of `GraphRecursionError`. Steps are counted as in LangGraph: a
    /// run from new input may finish within `steps` steps and fails after
    /// executing one more, one that continues a saved checkpoint (an answer
    /// to an interrupt, say) gets one step more. Each subgraph counts its own.
    /// A run with a limit of 0 fails with
    /// [`Error::InvalidInput`](langchain_core::Error::InvalidInput)
    /// `recursion_limit must be at least 1`, Python's `ValueError`.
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

    /// The most steps one run may take: the limit set, or
    /// [`default_step_limit`](Self::default_step_limit), whose error it
    /// passes on.
    pub fn step_limit(&self) -> Result<usize> {
        match self.step_limit {
            Some(limit) => Ok(limit),
            None => Self::default_step_limit(),
        }
    }

    /// The step limit of a run, checked as Python checks `recursion_limit`
    /// before a run: `recursion_limit must be at least 1`.
    pub(crate) fn checked_step_limit(&self) -> Result<usize> {
        match self.step_limit()? {
            0 => Err(langchain_core::Error::InvalidInput(
                "recursion_limit must be at least 1".into(),
            )),
            limit => Ok(limit),
        }
    }

    /// Sets how many nodes of a step may run at once, Python's
    /// `max_concurrency`; unlimited unless set.
    #[must_use]
    pub fn with_max_concurrency(mut self, nodes: usize) -> Self {
        self.max_concurrency = Some(nodes.max(1));
        self
    }

    /// Passes data to nodes that is never saved, such as the current user.
    #[must_use]
    pub fn with_context<T: Send + Sync + 'static>(mut self, context: T) -> Self {
        self.context = Some(Arc::new(context));
        self
    }

    /// Sets when checkpoints are written; [`Durability::Async`] by default,
    /// as in Python.
    /// Nested graphs follow the run they are part of.
    #[must_use]
    pub fn with_durability(mut self, durability: Durability) -> Self {
        self.durability = Some(durability);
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

    /// Identifies the run, Python's `run_id`; nodes read it from
    /// [`ExecutionInfo::run_id`](super::ExecutionInfo::run_id).
    #[must_use]
    pub fn with_run_id(mut self, run_id: impl Into<String>) -> Self {
        self.run_id = Some(run_id.into());
        self
    }

    /// The identifier given with [`with_run_id`](Self::with_run_id).
    pub fn run_id(&self) -> Option<&str> {
        self.run_id.as_deref()
    }

    /// The tags given with [`with_tags`](Self::with_tags).
    pub fn tags(&self) -> &[String] {
        &self.tags
    }

    /// The metadata given with [`with_metadata`](Self::with_metadata).
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }

    /// The conversation, if one was given with [`thread`](Self::thread).
    pub fn thread_id(&self) -> Option<&str> {
        self.thread.as_ref().map(|key| key.thread_id.as_str())
    }

    /// The checkpoint given with [`at_checkpoint`](Self::at_checkpoint).
    pub fn checkpoint_id(&self) -> Option<&str> {
        self.checkpoint_id.as_deref()
    }

    /// How checkpoints are written; see [`with_durability`](Self::with_durability).
    pub fn durability(&self) -> Durability {
        self.durability.unwrap_or_default()
    }

    /// `other` laid over this config, Python's `merge_configs(self, other)`:
    /// metadata is merged, `other`'s entries winning, except that the
    /// package versions of `lc_versions` are gathered; tags are joined,
    /// this config's first, as they are (repeats are kept); callbacks are
    /// joined; everything else
    /// `other` sets replaces what this one sets, and the step limit only if
    /// `other` sets one.
    #[must_use]
    pub fn merge(&self, other: &RunConfig) -> RunConfig {
        let mut merged = self.clone();
        let versions = match (merged.metadata.get("lc_versions"), other.metadata.get("lc_versions"))
        {
            // `lc_versions` gathers the versions of all packages.
            (Some(Value::Object(base)), Some(Value::Object(incoming))) => {
                let mut versions = base.clone();
                versions.extend(incoming.iter().map(|(k, v)| (k.clone(), v.clone())));
                Some(Value::Object(versions))
            }
            _ => None,
        };
        merged.metadata.extend(other.metadata.iter().map(|(k, v)| (k.clone(), v.clone())));
        if let Some(versions) = versions {
            merged.metadata.insert("lc_versions".into(), versions);
        }
        // `[*base, *value]`: in order, repeats kept.
        merged.tags.extend(other.tags.iter().cloned());
        merged.callbacks.extend(other.callbacks.iter().cloned());
        if other.thread.is_some() {
            merged.thread.clone_from(&other.thread);
        }
        if other.checkpoint_id.is_some() {
            merged.checkpoint_id.clone_from(&other.checkpoint_id);
        }
        // Python skips values that are not truthy, such as a limit of 0.
        merged.step_limit = other.step_limit.filter(|&limit| limit != 0).or(merged.step_limit);
        merged.max_concurrency = other.max_concurrency.or(merged.max_concurrency);
        if other.context.is_some() {
            merged.context.clone_from(&other.context);
        }
        merged.durability = other.durability.or(merged.durability);
        if other.run_name.is_some() {
            merged.run_name.clone_from(&other.run_name);
        }
        if other.run_id.is_some() {
            merged.run_id.clone_from(&other.run_id);
        }
        if other.rewrite.is_some() {
            merged.rewrite.clone_from(&other.rewrite);
        }
        merged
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

/// Python's `int(text)` of a decimal number: surrounding whitespace, a sign
/// and single underscores between digits are allowed. Negative numbers are
/// read as 0, numbers too large for `usize` as `usize::MAX`.
fn parse_python_int(text: &str) -> std::result::Result<usize, String> {
    let invalid = || {
        format!(
            "invalid literal for int() with base 10: {}",
            langchain_core::utils::python::repr_str(text)
        )
    };
    let trimmed = text.trim();
    let (negative, digits) = match trimmed.as_bytes().first() {
        Some(b'-') => (true, &trimmed[1..]),
        Some(b'+') => (false, &trimmed[1..]),
        _ => (false, trimmed),
    };
    let well_formed = !digits.is_empty()
        && !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits.chars().all(|c| c.is_ascii_digit() || c == '_');
    if !well_formed {
        return Err(invalid());
    }
    let digits: String = digits.chars().filter(|c| *c != '_').collect();
    if negative {
        return Ok(0);
    }
    Ok(digits.parse::<usize>().unwrap_or(usize::MAX))
}

#[cfg(test)]
mod tests {
    use super::parse_python_int;

    #[test]
    fn limits_are_read_like_python_int() {
        assert_eq!(parse_python_int(" 25\n"), Ok(25));
        assert_eq!(parse_python_int("+1_000"), Ok(1000));
        assert_eq!(parse_python_int("0"), Ok(0));
        assert_eq!(parse_python_int("-5"), Ok(0));
        assert_eq!(
            parse_python_int("ten"),
            Err("invalid literal for int() with base 10: 'ten'".to_owned())
        );
        for bad in ["", "1__0", "_1", "1_", "1.5", "- 1"] {
            assert!(parse_python_int(bad).is_err(), "{bad}");
        }
    }
}
