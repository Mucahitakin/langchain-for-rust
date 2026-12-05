//! Results of runs.

use langgraph_checkpoint::{Interrupt, Source};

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

/// A saved point in a thread.
#[derive(Debug, Clone)]
pub struct Snapshot<S> {
    /// The state.
    pub state: S,
    /// Pass to [`RunConfig::at_checkpoint`](super::RunConfig::at_checkpoint).
    pub checkpoint_id: String,
    /// Where it came from.
    pub parent_id: Option<String>,
    /// Steps since the thread began.
    pub step: u64,
    /// What created it.
    pub source: Source,
    /// Nodes that run next.
    pub next: Vec<String>,
    /// Open interrupts.
    pub interrupts: Vec<Interrupt>,
    /// Failed nodes and their errors.
    pub errors: Vec<(String, String)>,
    /// Creation time.
    pub created_at_ms: u64,
}
