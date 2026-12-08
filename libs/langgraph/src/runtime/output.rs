//! Results of runs.

use langgraph_checkpoint::{CheckpointConfig, CheckpointMetadata, Interrupt, Source};
use serde_json::Value;

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
pub enum Status {
    /// Nothing is left to run.
    Done,
    /// Nodes wait for answers; continue with [`Input::Resume`](super::Input::Resume).
    Interrupted(Vec<Interrupt>),
    /// A configured pause; continue with [`Input::Continue`](super::Input::Continue).
    Paused,
}

/// State at the end of a run.
#[derive(Debug, Clone)]
#[must_use = "check `status` before using the state"]
pub struct RunOutput<S> {
    /// The state after the last finished step.
    pub state: S,
    /// How the run ended.
    pub status: Status,
}

/// A saved point in a thread. Python `StateSnapshot`.
#[derive(Debug, Clone)]
pub struct Snapshot<S> {
    /// The state. Python `values`.
    pub state: S,
    /// Pass to [`RunConfig::at_checkpoint`](super::RunConfig::at_checkpoint).
    pub checkpoint_id: String,
    /// Where it came from.
    pub parent_id: Option<String>,
    /// Python's step: `-1` for the first input, `0` for the step that
    /// applies it, then one more per step. Same as `metadata.step`.
    pub step: i64,
    /// What created it. Same as `metadata.source`.
    pub source: Source,
    /// Nodes that run next, `__start__` for input not applied yet.
    pub next: Vec<String>,
    /// Interrupts: for the latest checkpoint those still waiting for an
    /// answer, otherwise the latest each task raised.
    pub interrupts: Vec<Interrupt>,
    /// Failed nodes and their errors.
    pub errors: Vec<(String, String)>,
    /// Creation time, milliseconds since 1970.
    pub created_at_ms: u64,
    /// Creation time in ISO 8601. Python `created_at`.
    pub created_at: String,
    /// Where it is. Python `config`.
    pub config: CheckpointConfig,
    /// Where its parent is. Python `parent_config`.
    pub parent_config: Option<CheckpointConfig>,
    /// Its metadata: source, step, parents, run id and the run's metadata.
    pub metadata: CheckpointMetadata,
    /// The tasks of the next step, with what is known of them. Python
    /// `tasks`.
    pub tasks: Vec<SnapshotTask>,
}

/// A task of a [`Snapshot`]. Python `PregelTask`.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTask {
    /// Identifier, as [`Context::task_id`](super::Context::task_id).
    pub id: String,
    /// Node name.
    pub name: String,
    /// Python's task path, e.g. `~__pregel_pull, node`.
    pub path: String,
    /// Why it failed, if it did.
    pub error: Option<String>,
    /// Its interrupts.
    pub interrupts: Vec<Interrupt>,
    /// Its result, `{"update": ..., "goto": [...]}`, if it finished.
    pub result: Option<Value>,
}
