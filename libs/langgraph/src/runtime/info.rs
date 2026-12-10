//! What a node knows about the run it is part of: Python's
//! `Runtime.execution_info` and the `RunnableConfig` a node is called with.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Read-only facts about the run of one node, Python's `ExecutionInfo`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionInfo {
    /// The checkpoint the node's step started from.
    pub checkpoint_id: String,
    /// The checkpoint namespace of the node's task, Python's
    /// `langgraph_checkpoint_ns`.
    pub checkpoint_ns: String,
    /// The task's identifier.
    pub task_id: String,
    /// The conversation; `None` without a checkpointer.
    pub thread_id: Option<String>,
    /// The run's identifier, given with
    /// [`RunConfig::with_run_id`](super::RunConfig::with_run_id).
    pub run_id: Option<String>,
    /// Which attempt this is, starting at 1.
    pub node_attempt: u32,
    /// When the first attempt started, in seconds since the Unix epoch.
    pub node_first_attempt_time: Option<f64>,
}

/// The configuration a node runs with, Python's `RunnableConfig` inside a
/// node: the run's tags and metadata, with LangGraph's `langgraph_*`
/// entries, the node's name as `run_name`, the step limit, and the
/// `configurable` entries LangGraph sets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeConfig {
    /// Tags of the run.
    pub tags: Vec<String>,
    /// Metadata of the run and `langgraph_step`, `langgraph_node`,
    /// `langgraph_checkpoint_ns`.
    pub metadata: Map<String, Value>,
    /// The node's name.
    pub run_name: String,
    /// The step limit, Python's `recursion_limit`.
    pub recursion_limit: usize,
    /// `thread_id`, `checkpoint_ns` and `checkpoint_id`, as LangGraph sets
    /// them for a node.
    pub configurable: Map<String, Value>,
}
