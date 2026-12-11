//! What the savers share for [`prune`](super::CheckpointSaver::prune),
//! [`delete_for_runs`](super::CheckpointSaver::delete_for_runs) and
//! [`copy_thread`](super::CheckpointSaver::copy_thread): Python
//! `PostgresSaver.prune`'s `keep_latest` rules, worked out from a thread's
//! checkpoints, for savers that are not PostgreSQL.

use std::collections::{BTreeMap, BTreeSet};

use langchain_core::{Error, Result};

use super::{Checkpoint, CheckpointMetadata};
use crate::serializer::is_delta_snapshot;

/// A stored checkpoint, as [`keep_latest`] needs it.
#[derive(Debug, Clone)]
pub struct Stored {
    /// Its namespace.
    pub ns: String,
    /// Its identifier.
    pub id: String,
    /// Its parent's identifier.
    pub parent: Option<String>,
    /// Its format version, `v`.
    pub v: u32,
    /// The root checkpoint its subgraph call started from: Python's
    /// `metadata["parents"][""]`.
    pub root: Option<String>,
}

impl Stored {
    /// What [`keep_latest`] needs of a checkpoint.
    pub fn of(
        ns: &str,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        parent: Option<&str>,
    ) -> Self {
        Self {
            ns: ns.to_owned(),
            id: checkpoint.id.clone(),
            parent: parent.map(str::to_owned),
            v: checkpoint.v,
            root: metadata.parents.as_ref().and_then(|parents| parents.get("").cloned()),
        }
    }
}

/// What `keep_latest` keeps of a thread, Python's `_keep_latest`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KeepLatest {
    /// Per namespace, the checkpoints kept: the latest one, and its parent
    /// when it predates format 4 and its pending sends are written there.
    pub kept: BTreeMap<String, Vec<String>>,
    /// Namespaces of subgraph calls deleted whole: those with a `:` whose
    /// root checkpoint is saved and not kept.
    pub calls: BTreeSet<String>,
}

impl KeepLatest {
    /// Whether the checkpoint `id` of `ns` stays.
    pub fn keeps(&self, ns: &str, id: &str) -> bool {
        !self.calls.contains(ns) && self.kept.get(ns).is_some_and(|ids| ids.iter().any(|k| k == id))
    }
}

/// Python's `_keep_latest` decisions for one thread's checkpoints.
/// `has_sends(ns, id)` tells whether checkpoint `id` of `ns` has writes to
/// `__pregel_tasks`.
pub fn keep_latest(
    checkpoints: &[Stored],
    mut has_sends: impl FnMut(&str, &str) -> bool,
) -> KeepLatest {
    let mut heads: BTreeMap<&str, &Stored> = BTreeMap::new();
    for checkpoint in checkpoints {
        let head = heads.entry(checkpoint.ns.as_str()).or_insert(checkpoint);
        if checkpoint.id > head.id {
            *head = checkpoint;
        }
    }
    let roots: BTreeSet<&str> =
        checkpoints.iter().filter(|c| c.ns.is_empty()).map(|c| c.id.as_str()).collect();
    let mut plan = KeepLatest::default();
    for (ns, head) in &heads {
        let sends_parent =
            head.parent.as_ref().filter(|parent| head.v < 4 && has_sends(ns, parent)).cloned();
        plan.kept.insert(
            (*ns).to_owned(),
            std::iter::once(head.id.clone()).chain(sends_parent).collect(),
        );
    }
    let root_kept = plan.kept.get("").cloned().unwrap_or_default();
    for (ns, head) in &heads {
        let Some(root) = &head.root else { continue };
        if ns.contains(':') && roots.contains(root.as_str()) && !root_kept.contains(root) {
            plan.calls.insert((*ns).to_owned());
        }
    }
    plan
}

/// Whether a checkpoint shows that its thread uses a `DeltaChannel`: update
/// counters or LangGraph.js's `delta_writes_versioned` in its metadata, or a
/// snapshot among its values. Python's `PRUNE_DELTA_THREADS_SQL`.
pub fn uses_delta(checkpoint: &Checkpoint, metadata: &CheckpointMetadata) -> bool {
    metadata.extra.contains_key("counters_since_delta_snapshot")
        || metadata.extra.contains_key("delta_writes_versioned")
        || checkpoint.channel_values.values().any(is_delta_snapshot)
}

/// Python's refusal of `keep_latest` for threads with a `DeltaChannel`,
/// `NotImplementedError`.
pub fn refuse_delta(mut thread_ids: Vec<String>) -> Result<()> {
    if thread_ids.is_empty() {
        return Ok(());
    }
    thread_ids.sort();
    thread_ids.dedup();
    Err(Error::Config(format!(
        "keep_latest can't prune threads that use a DeltaChannel: {}",
        thread_ids.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn stored(ns: &str, id: &str, parent: Option<&str>, root: Option<&str>) -> Stored {
        Stored {
            ns: ns.into(),
            id: id.into(),
            parent: parent.map(Into::into),
            v: 4,
            root: root.map(Into::into),
        }
    }

    #[test]
    fn keeps_heads_and_drops_old_calls() {
        let checkpoints = [
            stored("", "1", None, None),
            stored("", "2", Some("1"), None),
            stored("", "3", Some("2"), None),
            stored("call:t1", "a", None, Some("1")),
            stored("call:t2", "b", None, Some("3")),
            stored("persist", "c", None, Some("1")),
            stored("early:t3", "d", None, Some("9")),
        ];
        let plan = keep_latest(&checkpoints, |_, _| false);
        assert_eq!(plan.kept[""], ["3"]);
        assert_eq!(plan.calls, BTreeSet::from(["call:t1".to_owned()]));
        assert!(
            plan.keeps("call:t2", "b") && plan.keeps("persist", "c") && plan.keeps("early:t3", "d")
        );
        assert!(!plan.keeps("", "2") && !plan.keeps("call:t1", "a"));
        let mut old = stored("", "4", Some("3"), None);
        old.v = 3;
        let plan = keep_latest(&[stored("", "3", None, None), old], |_, id| id == "3");
        assert_eq!(plan.kept[""], ["4", "3"]);
        assert_eq!(
            refuse_delta(vec!["b".into(), "a".into()]).unwrap_err().to_string(),
            "configuration error: keep_latest can't prune threads that use a DeltaChannel: a, b"
        );
    }
}
