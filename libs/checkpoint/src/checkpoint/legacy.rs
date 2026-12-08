//! Reading checkpoints written by earlier versions of this crate, which
//! kept the whole state, the scheduled tasks and the waiting joins in one
//! JSON document, and the progress of each task in another.

use std::collections::{BTreeMap, HashMap};

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::base::{
    CHECKPOINT_VERSION, Checkpoint, CheckpointMetadata, Source, Task, TaskProgress, write_index,
};
use super::id::iso_from_micros;
use super::progress::{
    JOIN_PREFIX, assign_task_ids, progress_writes, schedule_channels, sort_tasks, state_channels,
    task_paths,
};

/// The version of every channel of a converted checkpoint: the first
/// version in the format of [`next_version`](super::next_version).
pub const LEGACY_VERSION: &str = "00000000000000000000000000000001.0000000000000000";

/// A write as savers store it.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredWrite {
    /// Task that wrote it.
    pub task_id: String,
    /// Path of that task.
    pub task_path: String,
    /// Index from [`write_index`].
    pub idx: i64,
    /// Channel.
    pub channel: String,
    /// Value.
    pub value: Value,
}

/// An old checkpoint in the current model.
#[derive(Debug, Clone, PartialEq)]
pub struct Upgraded {
    /// The checkpoint.
    pub checkpoint: Checkpoint,
    /// Its metadata.
    pub metadata: CheckpointMetadata,
    /// Its parent.
    pub parent_id: Option<String>,
    /// The progress of its tasks as writes.
    pub writes: Vec<StoredWrite>,
}

/// Whether `document` is a checkpoint in the old format.
pub fn is_legacy(document: &Value) -> bool {
    document.get("state").is_some()
        && document.get("tasks").is_some()
        && document.get("channel_values").is_none()
}

fn corrupt(what: &str) -> Error {
    Error::Parse(format!("stored checkpoint in the old format has no valid `{what}`"))
}

/// Converts an old checkpoint of namespace `ns` and the progress of its
/// tasks (by old task identifier). Tasks get the identifiers graphs now
/// derive, and their progress moves with them.
pub fn upgrade(document: &Value, progress: &BTreeMap<String, Value>, ns: &str) -> Result<Upgraded> {
    let text = |key: &str| document.get(key).and_then(Value::as_str);
    let id = text("id").ok_or_else(|| corrupt("id"))?.to_owned();
    let parent_id = text("parent_id").map(str::to_owned);
    let step = document.get("step").and_then(Value::as_i64).unwrap_or(0);
    let source: Source = document
        .get("source")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|_| corrupt("source"))?
        .unwrap_or(Source::Loop);
    let created_ms = document.get("created_at_ms").and_then(Value::as_u64).unwrap_or(0);
    let state = document.get("state").cloned().unwrap_or(Value::Null);
    let mut tasks: Vec<Task> = document
        .get("tasks")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(|_| corrupt("tasks"))?
        .unwrap_or_default();

    sort_tasks(&mut tasks);
    let old_ids: Vec<String> = tasks.iter().map(|task| task.id.clone()).collect();
    assign_task_ids(&mut tasks, &id, ns, step);
    let renamed: HashMap<&str, (&str, String)> = old_ids
        .iter()
        .zip(&tasks)
        .zip(task_paths(&tasks))
        .map(|((old, task), path)| (old.as_str(), (task.id.as_str(), path)))
        .collect();

    let mut values = state_channels(state);
    schedule_channels(&mut values, &tasks);
    if let Some(Value::Object(joins)) = document.get("joins") {
        for (join, arrived) in joins {
            let channel = match join.split_once("->") {
                Some((from, to)) => format!("{JOIN_PREFIX}{from}:{to}"),
                None => join.clone(),
            };
            values.insert(channel, arrived.clone());
        }
    }
    // Fixed, so that converting the same checkpoint twice gives the same result.
    let versions = values.keys().map(|key| (key.clone(), LEGACY_VERSION.to_owned())).collect();

    let mut writes = Vec::new();
    for (old, stored) in progress {
        let stored: TaskProgress =
            serde_json::from_value(stored.clone()).map_err(|_| corrupt("progress"))?;
        let (task_id, task_path) = match renamed.get(old.as_str()) {
            Some((new, path)) => ((*new).to_owned(), path.clone()),
            None => (old.clone(), String::new()),
        };
        let task_writes = progress_writes(&TaskProgress::default(), &stored);
        for (idx, (channel, value)) in task_writes.into_iter().enumerate() {
            writes.push(StoredWrite {
                task_id: task_id.clone(),
                task_path: task_path.clone(),
                idx: write_index(&channel, idx),
                channel,
                value,
            });
        }
    }

    Ok(Upgraded {
        checkpoint: Checkpoint {
            v: CHECKPOINT_VERSION,
            id,
            ts: iso_from_micros(created_ms.saturating_mul(1000)),
            channel_values: values,
            channel_versions: versions,
            versions_seen: BTreeMap::new(),
            updated_channels: None,
        },
        metadata: CheckpointMetadata {
            source: Some(source),
            step: Some(step),
            parents: Some(BTreeMap::new()),
            run_id: None,
            extra: Map::new(),
        },
        parent_id,
        writes,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::super::progress::{read_progress, scheduled_tasks};
    use super::*;

    #[test]
    fn old_checkpoints_keep_their_meaning() {
        let old = json!({
            "id": "0190-1", "parent_id": "0190-0", "step": 2, "source": "loop",
            "state": {"n": 1},
            "tasks": [{"id": "x", "node": "b"}, {"id": "y", "node": "a", "arg": 5}],
            "joins": {"a+b->c": ["a"]},
            "created_at_ms": 1_722_429_296_789_u64,
        });
        assert!(is_legacy(&old));
        let progress = BTreeMap::from([(
            "y".to_owned(),
            json!({"answers": ["ok"], "interrupts": [], "result": null, "error": null}),
        )]);
        let up = upgrade(&old, &progress, "").unwrap();
        assert_eq!(up.parent_id.as_deref(), Some("0190-0"));
        assert_eq!(up.metadata.step, Some(2));
        assert_eq!(up.checkpoint.ts, "2024-07-31T12:34:56.789000+00:00");
        assert_eq!(up.checkpoint.channel_values["join:a+b:c"], json!(["a"]));
        let tasks = scheduled_tasks(&up.checkpoint.channel_values, "0190-1", "", 2);
        assert_eq!(tasks.iter().map(|t| t.node.as_str()).collect::<Vec<_>>(), ["b", "a"]);
        let pending: Vec<_> = up
            .writes
            .iter()
            .map(|w| (w.task_id.clone(), w.channel.clone(), w.value.clone()))
            .collect();
        assert_eq!(read_progress(&pending)[&tasks[1].id].answers, [json!("ok")]);
        assert_eq!(up.writes[0].idx, -4);
        assert!(!is_legacy(&serde_json::to_value(&up.checkpoint).unwrap()));
    }
}
