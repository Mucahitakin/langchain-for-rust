//! Data model and interface.

use std::collections::{BTreeMap, BTreeSet};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Identifies a conversation, and a subgraph call inside it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadKey {
    /// Conversation identifier. Anyone who can choose it can read the
    /// conversation, so derive it from an authenticated user.
    pub thread_id: String,
    /// Empty for the top-level graph.
    pub namespace: String,
}

impl ThreadKey {
    /// Creates a key for a top-level graph.
    pub fn root(thread_id: impl Into<String>) -> Result<Self> {
        let thread_id = thread_id.into();
        if thread_id.is_empty() || thread_id.len() > 255 || thread_id.contains('\0') {
            return Err(Error::InvalidInput("thread_id must have 1 to 255 bytes".into()));
        }
        Ok(Self { thread_id, namespace: String::new() })
    }
}

/// What created a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    /// New input.
    Input,
    /// A finished step.
    Loop,
    /// A manual state change.
    Update,
    /// A copy of an older checkpoint, made to run again from there.
    Fork,
}

/// A node scheduled to run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    /// Unique within the thread.
    pub id: String,
    /// Node name.
    pub node: String,
    /// Argument for this run only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arg: Option<Value>,
}

/// A question that paused the graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interrupt {
    /// Pass this back together with the answer.
    pub id: String,
    /// Node that asked.
    pub node: String,
    /// What it asked.
    pub value: Value,
    /// Why the previous answer was refused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<String>,
}

/// What is known about a task that has started.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskProgress {
    /// Answers to earlier interrupts, in order.
    #[serde(default)]
    pub answers: Vec<Value>,
    /// Unanswered interrupts.
    #[serde(default)]
    pub interrupts: Vec<Interrupt>,
    /// Serialized output, kept while other tasks of the step are unfinished.
    #[serde(default)]
    pub result: Option<Value>,
    /// Last failure.
    #[serde(default)]
    pub error: Option<String>,
}

/// State between two steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Unique identifier.
    pub id: String,
    /// Checkpoint this one was derived from.
    pub parent_id: Option<String>,
    /// Steps finished in this thread.
    pub step: u64,
    /// What created it.
    pub source: Source,
    /// Serialized state.
    pub state: Value,
    /// What runs next; empty when the graph is finished.
    pub tasks: Vec<Task>,
    /// For each join that is waiting, the nodes that already arrived.
    #[serde(default)]
    pub joins: BTreeMap<String, BTreeSet<String>>,
    /// Creation time.
    pub created_at_ms: u64,
}

/// A checkpoint with the progress of its tasks, by task identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct SavedCheckpoint {
    /// The checkpoint.
    pub checkpoint: Checkpoint,
    /// Progress since it was written.
    pub progress: BTreeMap<String, TaskProgress>,
}

/// Stores checkpoints. Content is stored as given, so protect the storage like
/// the conversations themselves.
#[async_trait]
pub trait CheckpointSaver: Send + Sync {
    /// Adds a checkpoint and makes it the latest one.
    async fn put(&self, key: &ThreadKey, checkpoint: &Checkpoint) -> Result<()>;

    /// Replaces the progress of one task.
    async fn put_progress(
        &self,
        key: &ThreadKey,
        checkpoint_id: &str,
        task_id: &str,
        progress: &TaskProgress,
    ) -> Result<()>;

    /// Returns a checkpoint by identifier, or the latest one.
    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<SavedCheckpoint>>;

    /// Returns checkpoints, newest first.
    async fn list(&self, key: &ThreadKey, limit: usize) -> Result<Vec<SavedCheckpoint>>;

    /// Deletes a thread, including its subgraphs.
    async fn delete_thread(&self, thread_id: &str) -> Result<()>;
}
