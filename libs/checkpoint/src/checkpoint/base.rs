//! Data model and interface. Python `langgraph.checkpoint.base`.
//!
//! | Python                              | Rust                                   |
//! |-------------------------------------|----------------------------------------|
//! | `Checkpoint`                        | [`Checkpoint`]                         |
//! | `CheckpointMetadata`                | [`CheckpointMetadata`]                 |
//! | `CheckpointTuple`                   | [`CheckpointTuple`]                    |
//! | `config["configurable"]`            | [`CheckpointConfig`]                   |
//! | `PendingWrite`                      | [`PendingWrite`]                       |
//! | `BaseCheckpointSaver`               | [`CheckpointSaver`]                    |
//! | `get_tuple` / `list` / `put` / `put_writes` / `delete_thread` | the same methods |
//! | `list(filter=, before=, limit=)`    | [`ListOptions`]                        |
//! | `WRITES_IDX_MAP`                    | [`write_index`]                        |
//! | `get_checkpoint_metadata`           | [`get_checkpoint_metadata`]            |
//! | `get_next_version`                  | [`CheckpointSaver::get_next_version`]  |
//!
//! Rust has only async methods, so there is no separate `aget_tuple` etc.

use std::collections::BTreeMap;
use std::fmt;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};

/// Write channel of a task's error. Python `ERROR`.
pub const ERROR: &str = "__error__";
/// Write channel naming the node whose error went to its error handler.
/// Python `ERROR_SOURCE_NODE`.
pub const ERROR_SOURCE_NODE: &str = "__error_source_node__";
/// Write channel of a scheduled task. Python `SCHEDULED`.
pub const SCHEDULED: &str = "__scheduled__";
/// Write channel of a task's open interrupts. Python `INTERRUPT`.
pub const INTERRUPT: &str = "__interrupt__";
/// Write channel of the answers to a task's interrupts. Python `RESUME`.
pub const RESUME: &str = "__resume__";
/// The task of writes that belong to no task: the input of a step, such as
/// the answer of a `Command(resume=...)` not addressed to an interrupt.
/// Python `NULL_TASK_ID`.
pub const NULL_TASK_ID: &str = "00000000-0000-0000-0000-000000000000";
/// Write channel of the result of a task of the functional API. Python
/// `RETURN`.
pub const RETURN: &str = "__return__";
/// Channel of the runs with their own argument (`Send`). Python `TASKS`.
pub const TASKS: &str = "__pregel_tasks";
/// Written by a task that finished without writing anything. Python
/// `NO_WRITES`.
pub const NO_WRITES: &str = "__no_writes__";
/// Format version of [`Checkpoint`]s written by this crate. Python
/// `LATEST_VERSION` of `langgraph.pregel._checkpoint`.
pub const CHECKPOINT_VERSION: u32 = 4;

/// Python `WRITES_IDX_MAP`: the index under which write number `idx` of a
/// task is stored. Writes to the special channels have fixed negative
/// indexes, so that writing them again replaces them; other writes keep
/// the first value stored under their index.
pub fn write_index(channel: &str, idx: usize) -> i64 {
    match channel {
        ERROR => -1,
        SCHEDULED => -2,
        INTERRUPT => -3,
        RESUME => -4,
        _ => i64::try_from(idx).unwrap_or(i64::MAX),
    }
}

/// Identifies a conversation, and a subgraph call inside it.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ThreadKey {
    /// Conversation identifier. Anyone who can choose it can read the
    /// conversation, so derive it from an authenticated user.
    pub thread_id: String,
    /// Empty for the top-level graph. Python `checkpoint_ns`.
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

/// Which checkpoint, Python's `config["configurable"]` with `thread_id`,
/// `checkpoint_ns` and `checkpoint_id`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CheckpointConfig {
    /// Conversation identifier.
    pub thread_id: String,
    /// Subgraph namespace; `None` means `""` when reading or writing one
    /// checkpoint, and every namespace when listing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_ns: Option<String>,
    /// A checkpoint; `None` for the latest. When putting, the parent of the
    /// new checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_id: Option<String>,
}

impl CheckpointConfig {
    /// The latest checkpoint of a top-level graph.
    pub fn new(thread_id: impl Into<String>) -> Self {
        Self {
            thread_id: thread_id.into(),
            checkpoint_ns: Some(String::new()),
            checkpoint_id: None,
        }
    }

    /// A checkpoint of `key`, or its latest one.
    pub fn from_key(key: &ThreadKey, checkpoint_id: Option<String>) -> Self {
        Self {
            thread_id: key.thread_id.clone(),
            checkpoint_ns: Some(key.namespace.clone()),
            checkpoint_id,
        }
    }

    /// The namespace, `""` if unset.
    pub fn ns(&self) -> &str {
        self.checkpoint_ns.as_deref().unwrap_or("")
    }

    /// The thread and namespace.
    pub fn key(&self) -> ThreadKey {
        ThreadKey { thread_id: self.thread_id.clone(), namespace: self.ns().to_owned() }
    }

    /// This config pointing at checkpoint `id`.
    #[must_use]
    pub fn with_checkpoint_id(mut self, id: impl Into<String>) -> Self {
        self.checkpoint_id = Some(id.into());
        self
    }
}

/// What created a checkpoint. Python `CheckpointMetadata["source"]`.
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

impl Source {
    /// The name Python uses.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Loop => "loop",
            Self::Update => "update",
            Self::Fork => "fork",
        }
    }
}

impl fmt::Display for Source {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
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
    /// Time limits of this run only, Python's `Send(timeout=...)`, as
    /// `{"run_timeout": seconds, "idle_timeout": seconds, "refresh_on": ...}`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout: Option<Value>,
}

impl Task {
    /// A task of `node`, without an argument; its identifier is given when
    /// it is scheduled.
    pub fn new(node: impl Into<String>, arg: Option<Value>) -> Self {
        Self { id: String::new(), node: node.into(), arg, timeout: None }
    }
}

/// A question that paused the graph.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Interrupt {
    /// Pass this back together with the answer.
    pub id: String,
    /// Node that asked. Python's interrupts do not name it; read from
    /// them, it is the node of the task that stored them.
    #[serde(default)]
    pub node: String,
    /// What it asked.
    pub value: Value,
    /// The JSON schema of the expected answer, Python's `response_schema`.
    #[serde(default)]
    pub response_schema: Option<Value>,
}

/// What is known about a task that has started, read from its pending
/// writes with [`read_progress`](super::progress::read_progress).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TaskProgress {
    /// Answers to earlier interrupts, in order (the `__resume__` write).
    #[serde(default)]
    pub answers: Vec<Value>,
    /// Unanswered interrupts (the `__interrupt__` write).
    #[serde(default)]
    pub interrupts: Vec<Interrupt>,
    /// The node's result (`{"update": ..., "goto": [...]}`), kept while
    /// other tasks of the step are unfinished: the task's other writes.
    #[serde(default)]
    pub result: Option<Value>,
    /// Last failure (the `__error__` write).
    #[serde(default)]
    pub error: Option<String>,
    /// The node whose failure went to its error handler (the
    /// `__error_source_node__` write): the task is done, and its handler
    /// runs instead of it.
    #[serde(default)]
    pub error_source: Option<String>,
}

/// Versions of channels. Python `ChannelVersions`; numbers written by other
/// savers are read as text.
pub type ChannelVersions = BTreeMap<String, String>;

/// State between two steps. Python `Checkpoint`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Format version, [`CHECKPOINT_VERSION`].
    pub v: u32,
    /// Unique and increasing, so that it sorts checkpoints by age.
    pub id: String,
    /// Creation time in ISO 8601.
    pub ts: String,
    /// Channel values. Savers that keep values apart from the checkpoint
    /// leave them out when storing and add them back when reading.
    #[serde(default)]
    pub channel_values: Map<String, Value>,
    /// Channel versions.
    #[serde(default, deserialize_with = "versions")]
    pub channel_versions: ChannelVersions,
    /// For each node, the versions of the channels it saw when it last ran.
    #[serde(default, deserialize_with = "versions_seen")]
    pub versions_seen: BTreeMap<String, ChannelVersions>,
    /// Channels updated by the step that made this checkpoint.
    #[serde(default)]
    pub updated_channels: Option<Vec<String>>,
}

impl Checkpoint {
    /// An empty checkpoint with a fresh identifier. Python
    /// `empty_checkpoint()`.
    pub fn empty() -> Self {
        Self {
            v: CHECKPOINT_VERSION,
            id: super::uuid6(-2),
            ts: super::iso_now(),
            channel_values: Map::new(),
            channel_versions: ChannelVersions::new(),
            versions_seen: BTreeMap::new(),
            updated_channels: None,
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Version {
    Text(String),
    Number(serde_json::Number),
}

fn versions<'de, D: Deserializer<'de>>(deserializer: D) -> Result<ChannelVersions, D::Error> {
    let raw = Option::<BTreeMap<String, Version>>::deserialize(deserializer)?;
    Ok(raw
        .unwrap_or_default()
        .into_iter()
        .map(|(k, v)| {
            let v = match v {
                Version::Text(text) => text,
                Version::Number(n) => n.to_string(),
            };
            (k, v)
        })
        .collect())
}

fn versions_seen<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<BTreeMap<String, ChannelVersions>, D::Error> {
    #[derive(Deserialize)]
    struct Seen(#[serde(deserialize_with = "versions")] ChannelVersions);
    let raw = Option::<BTreeMap<String, Seen>>::deserialize(deserializer)?;
    Ok(raw.unwrap_or_default().into_iter().map(|(k, Seen(v))| (k, v)).collect())
}

/// What is known about a checkpoint besides its channels. Python
/// `CheckpointMetadata`; keys other than the ones below are kept in
/// [`extra`](Self::extra), such as those copied from the run's metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    /// What created the checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Source>,
    /// `-1` for the first input, `0` for the first step, and so on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step: Option<i64>,
    /// The checkpoints of the graphs around this one, by namespace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parents: Option<BTreeMap<String, String>>,
    /// The run that created the checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run_id: Option<String>,
    /// Other keys.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl CheckpointMetadata {
    /// As a JSON object.
    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or_else(|_| Value::Object(Map::new()))
    }

    /// Whether every key of `filter` has the same value here. Python
    /// `list(filter=...)` of the in-memory saver.
    pub fn matches(&self, filter: &Map<String, Value>) -> bool {
        let Value::Object(own) = self.to_value() else { return filter.is_empty() };
        filter.iter().all(|(key, value)| own.get(key).unwrap_or(&Value::Null) == value)
    }
}

/// Keys of a run's metadata that are not copied into checkpoint metadata.
/// Python `EXCLUDED_METADATA_KEYS`.
pub const EXCLUDED_METADATA_KEYS: &[&str] = &[
    "thread_id",
    "checkpoint_id",
    "checkpoint_ns",
    "checkpoint_map",
    "langgraph_step",
    "langgraph_node",
    "langgraph_triggers",
    "langgraph_path",
    "langgraph_checkpoint_ns",
];

/// Adds the text, number and boolean entries of a run's metadata to
/// `metadata`, without replacing keys it has, and removes NUL characters
/// from text. Python `get_checkpoint_metadata`.
pub fn get_checkpoint_metadata(
    run_metadata: &Map<String, Value>,
    metadata: &CheckpointMetadata,
) -> CheckpointMetadata {
    let strip = |value: &Value| match value {
        Value::String(s) => Value::String(s.replace('\0', "")),
        other => other.clone(),
    };
    let mut out = metadata.clone();
    out.extra = out.extra.iter().map(|(k, v)| (k.clone(), strip(v))).collect();
    out.run_id = out.run_id.map(|id| id.replace('\0', ""));
    let own = metadata.to_value();
    for (key, value) in run_metadata {
        let taken = own.get(key).is_some();
        if taken || EXCLUDED_METADATA_KEYS.contains(&key.as_str()) || key.starts_with("__") {
            continue;
        }
        match value {
            Value::String(s) if key == "run_id" => out.run_id = Some(s.replace('\0', "")),
            Value::String(_) | Value::Number(_) | Value::Bool(_) => {
                out.extra.insert(key.clone(), strip(value));
            }
            _ => {}
        }
    }
    out
}

/// A write of a task not yet applied: task identifier, channel, value.
/// Python `PendingWrite`.
pub type PendingWrite = (String, String, Value);

/// A checkpoint with everything stored with it. Python `CheckpointTuple`.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointTuple {
    /// Where it is, with its identifier.
    pub config: CheckpointConfig,
    /// The checkpoint, with its channel values.
    pub checkpoint: Checkpoint,
    /// Its metadata.
    pub metadata: CheckpointMetadata,
    /// Where its parent is, if it has one.
    pub parent_config: Option<CheckpointConfig>,
    /// Writes of its tasks, by task path, task and index.
    pub pending_writes: Vec<PendingWrite>,
}

impl CheckpointTuple {
    /// The progress of each task that wrote something, by task identifier.
    pub fn progress(&self) -> BTreeMap<String, TaskProgress> {
        super::progress::read_progress(&self.pending_writes)
    }

    /// The answer given to the step without naming an interrupt, kept for
    /// tasks that ask after a failure; see [`null_resume`](super::progress::null_resume).
    pub fn null_resume(&self) -> Option<Value> {
        super::progress::null_resume(&self.pending_writes)
    }
}

/// What one channel contributed along the ancestors of a checkpoint, Python
/// `DeltaChannelHistory` (beta there): the result of
/// [`CheckpointSaver::get_delta_channel_history`] for one channel.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DeltaChannelHistory {
    /// The writes to the channel stored on the ancestors, oldest first; on
    /// each ancestor in the order its pending writes are read. Writes stored
    /// on the checkpoint itself belong to its next step and are left out.
    pub writes: Vec<PendingWrite>,
    /// The value stored for the channel at the nearest ancestor that has
    /// one; `None` if no ancestor has one, which means "start empty".
    pub seed: Option<Value>,
}

/// What [`CheckpointSaver::list`] returns. Python's `list` arguments
/// `filter`, `before` and `limit`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ListOptions {
    /// Only checkpoints whose metadata has these values.
    pub filter: Option<Map<String, Value>>,
    /// Only checkpoints older than this one.
    pub before: Option<CheckpointConfig>,
    /// At most this many.
    pub limit: Option<usize>,
}

impl ListOptions {
    /// At most `limit` checkpoints.
    pub fn limit(limit: usize) -> Self {
        Self { limit: Some(limit), ..Self::default() }
    }

    /// Whether `limit` is zero, so that nothing is returned.
    pub fn is_empty_page(&self) -> bool {
        self.limit == Some(0)
    }
}

/// What [`CheckpointSaver::prune`] keeps. Python's `strategy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PruneStrategy {
    /// The latest checkpoint of each namespace, with its writes.
    KeepLatest,
    /// Nothing.
    Delete,
}

/// The error of a method a saver does not offer, like Python's
/// `NotImplementedError`.
pub fn not_implemented(method: &str) -> Error {
    Error::Config(format!("this checkpointer does not implement `{method}`"))
}

/// Stores checkpoints. Python `BaseCheckpointSaver`. Content is stored as
/// given, so protect the storage like the conversations themselves.
#[async_trait]
pub trait CheckpointSaver: Send + Sync {
    /// A checkpoint by identifier, or the latest of its thread and namespace,
    /// with its metadata and pending writes. Python `get_tuple`.
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>>;

    /// Checkpoints, newest (largest identifier) first. `config` limits them
    /// to a thread, a namespace (all if `checkpoint_ns` is `None`) and a
    /// checkpoint identifier; `None` lists every thread. Python `list`.
    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>>;

    /// Stores a checkpoint whose parent is `config.checkpoint_id`, and the
    /// values of the channels in `new_versions`. Returns its config. Python
    /// `put`.
    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig>;

    /// Stores writes of task `task_id` to the checkpoint of `config`, with
    /// the indexes of [`write_index`]. Python `put_writes`.
    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()>;

    /// Deletes a thread, including its subgraphs. Python `delete_thread`.
    async fn delete_thread(&self, thread_id: &str) -> Result<()>;

    /// A checkpoint without the rest. Python `get`.
    async fn get(&self, config: &CheckpointConfig) -> Result<Option<Checkpoint>> {
        Ok(self.get_tuple(config).await?.map(|tuple| tuple.checkpoint))
    }

    /// For each of `channels`, its writes stored on the ancestors of the
    /// checkpoint of `config` and the nearest value stored for it. Python
    /// `get_delta_channel_history` (beta there), which a `DeltaChannel`
    /// rebuilds its value from.
    ///
    /// Walks the parent chain (not the list of checkpoints, so that only
    /// the ancestors of a fork count), once for all channels: each ancestor
    /// adds its pending writes to a channel, and the walk stops for a channel
    /// at the first ancestor whose `channel_values` has it. Savers with
    /// direct access to their storage may do it faster, with the same result.
    async fn get_delta_channel_history(
        &self,
        config: &CheckpointConfig,
        channels: &[String],
    ) -> Result<BTreeMap<String, DeltaChannelHistory>> {
        if channels.is_empty() {
            return Ok(BTreeMap::new());
        }
        let mut collected: BTreeMap<&str, Vec<PendingWrite>> =
            channels.iter().map(|channel| (channel.as_str(), Vec::new())).collect();
        let mut seeds: BTreeMap<&str, Value> = BTreeMap::new();
        let mut remaining: Vec<&str> = channels.iter().map(String::as_str).collect();
        let mut cursor = self.get_tuple(config).await?.and_then(|target| target.parent_config);
        while let Some(at) = cursor.take() {
            if remaining.is_empty() {
                break;
            }
            let Some(tuple) = self.get_tuple(&at).await? else { break };
            for write in tuple.pending_writes.iter().rev() {
                if remaining.contains(&write.1.as_str())
                    && let Some(writes) = collected.get_mut(write.1.as_str())
                {
                    writes.push(write.clone());
                }
            }
            remaining.retain(|channel| match tuple.checkpoint.channel_values.get(*channel) {
                Some(value) => {
                    seeds.insert(channel, value.clone());
                    false
                }
                None => true,
            });
            cursor = tuple.parent_config;
        }
        Ok(channels
            .iter()
            .map(|channel| {
                let mut writes = collected.remove(channel.as_str()).unwrap_or_default();
                writes.reverse();
                let seed = seeds.remove(channel.as_str());
                (channel.clone(), DeltaChannelHistory { writes, seed })
            })
            .collect())
    }

    /// The version that follows `current`. Python's in-memory, SQLite and
    /// PostgreSQL savers: a 32-digit counter, a dot and a random fraction.
    fn get_next_version(&self, current: Option<&str>) -> String {
        next_version(current)
    }

    /// Deletes the checkpoints and writes of these runs. Python
    /// `delete_for_runs`; not offered by default.
    async fn delete_for_runs(&self, _run_ids: &[String]) -> Result<()> {
        Err(not_implemented("delete_for_runs"))
    }

    /// Copies a thread. Python `copy_thread`; not offered by default.
    async fn copy_thread(&self, _source_thread_id: &str, _target_thread_id: &str) -> Result<()> {
        Err(not_implemented("copy_thread"))
    }

    /// Deletes old checkpoints of threads. Python `prune`; not offered by
    /// default.
    async fn prune(&self, _thread_ids: &[String], _strategy: PruneStrategy) -> Result<()> {
        Err(not_implemented("prune"))
    }
}

/// The version after `current`, as Python's `get_next_version` of the
/// in-memory, SQLite and PostgreSQL savers makes it.
pub fn next_version(current: Option<&str>) -> String {
    let current = current
        .and_then(|text| text.split('.').next())
        .and_then(|number| number.parse::<u64>().ok())
        .unwrap_or(0);
    format!("{:032}.{:016}", current + 1, fastrand::f64())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn versions_increase() {
        let first = next_version(None);
        assert!(first.starts_with("00000000000000000000000000000001."));
        let second = next_version(Some(&first));
        assert!(second > first);
        assert!(next_version(Some("7")).starts_with("00000000000000000000000000000008."));
    }

    #[test]
    fn metadata_takes_run_metadata_like_python() {
        let metadata = CheckpointMetadata {
            source: Some(Source::Loop),
            step: Some(1),
            parents: Some(BTreeMap::new()),
            ..CheckpointMetadata::default()
        };
        let run = json!({
            "user": "a\u{0}b", "n": 2, "nested": {"x": 1}, "thread_id": "t", "__hidden": 1,
            "step": 9, "run_id": "r",
        });
        let merged = get_checkpoint_metadata(run.as_object().unwrap(), &metadata);
        assert_eq!(
            merged.to_value(),
            json!({"source": "loop", "step": 1, "parents": {}, "user": "ab", "n": 2, "run_id": "r"})
        );
        assert!(merged.matches(json!({"source": "loop", "n": 2}).as_object().unwrap()));
        assert!(!merged.matches(json!({"source": "input"}).as_object().unwrap()));
        let read: CheckpointMetadata = serde_json::from_value(merged.to_value()).unwrap();
        assert_eq!(read, merged);
    }

    #[test]
    fn numeric_versions_are_read_as_text() {
        let checkpoint: Checkpoint = serde_json::from_value(json!({
            "v": 1, "id": "x", "ts": "t", "channel_values": {},
            "channel_versions": {"a": 2, "b": "3.5"}, "versions_seen": {"n": {"a": 1}},
        }))
        .unwrap();
        assert_eq!(checkpoint.channel_versions["a"], "2");
        assert_eq!(checkpoint.versions_seen["n"]["a"], "1");
        assert_eq!(checkpoint.updated_channels, None);
    }
}
