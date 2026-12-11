//! Checkpoints in memory. Python `langgraph.checkpoint.memory.InMemorySaver`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde_json::Value;

use super::maintenance::{self, Stored};
use super::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ListOptions, PendingWrite, PruneStrategy, write_index,
};
use crate::serializer::{JsonPlusSerializer, Serializer};

type Typed = (String, Vec<u8>);
/// (thread, namespace, checkpoint).
type CheckpointKey = (String, String, String);

#[derive(Clone)]
struct Saved {
    checkpoint: Typed,
    metadata: Typed,
    parent: Option<String>,
}

#[derive(Clone)]
struct StoredWrite {
    task_id: String,
    channel: String,
    value: Typed,
    task_path: String,
}

#[derive(Default)]
struct Storage {
    /// Thread, namespace, checkpoint identifier.
    checkpoints: HashMap<String, HashMap<String, BTreeMap<String, Saved>>>,
    /// (thread, namespace, checkpoint) to (task, index) to write.
    writes: HashMap<CheckpointKey, BTreeMap<(String, i64), StoredWrite>>,
    /// (thread, namespace, channel, version) to value; `"empty"` for none.
    blobs: HashMap<(String, String, String, String), Typed>,
}

/// Keeps checkpoints until the process ends, with the layout of Python's
/// `InMemorySaver`: checkpoints without their channel values, one blob per
/// channel version, and writes by task and index, all serialized. For tests
/// and short-lived programs.
pub struct InMemorySaver {
    storage: Mutex<Storage>,
    serde: Arc<dyn Serializer>,
}

impl Default for InMemorySaver {
    fn default() -> Self {
        Self { storage: Mutex::default(), serde: Arc::new(JsonPlusSerializer) }
    }
}

impl fmt::Debug for InMemorySaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemorySaver").finish_non_exhaustive()
    }
}

impl InMemorySaver {
    /// Creates an empty saver.
    pub fn new() -> Self {
        Self::default()
    }

    /// Serializes with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    fn storage(&self) -> MutexGuard<'_, Storage> {
        self.storage.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn dump<T: serde::Serialize>(&self, value: &T) -> Result<Typed> {
        let value = serde_json::to_value(value)
            .map_err(|e| Error::Parse(format!("cannot serialize checkpoint: {e}")))?;
        self.serde.dumps_typed(&value)
    }

    fn load<T: serde::de::DeserializeOwned>(&self, typed: &Typed) -> Result<T> {
        serde_json::from_value(self.serde.loads_typed(&typed.0, &typed.1)?)
            .map_err(|e| Error::Parse(format!("stored checkpoint is not readable: {e}")))
    }

    fn tuple(
        &self,
        storage: &Storage,
        thread_id: &str,
        ns: &str,
        id: &str,
        saved: &Saved,
    ) -> Result<CheckpointTuple> {
        let mut checkpoint: Checkpoint = self.load(&saved.checkpoint)?;
        for (channel, version) in &checkpoint.channel_versions {
            let key = (thread_id.to_owned(), ns.to_owned(), channel.clone(), version.clone());
            if let Some((encoding, data)) = storage.blobs.get(&key)
                && encoding != "empty"
            {
                checkpoint
                    .channel_values
                    .insert(channel.clone(), self.serde.loads_typed(encoding, data)?);
            }
        }
        let config = |id: &str| CheckpointConfig {
            thread_id: thread_id.to_owned(),
            checkpoint_ns: Some(ns.to_owned()),
            checkpoint_id: Some(id.to_owned()),
        };
        let mut writes: Vec<(&(String, i64), &StoredWrite)> = storage
            .writes
            .get(&(thread_id.to_owned(), ns.to_owned(), id.to_owned()))
            .map(|writes| writes.iter().collect())
            .unwrap_or_default();
        writes.sort_by(|(ka, a), (kb, b)| {
            (&a.task_path, &ka.0, ka.1).cmp(&(&b.task_path, &kb.0, kb.1))
        });
        let pending_writes = writes
            .into_iter()
            .map(|(_, w)| -> Result<PendingWrite> {
                Ok((
                    w.task_id.clone(),
                    w.channel.clone(),
                    self.serde.loads_typed(&w.value.0, &w.value.1)?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(CheckpointTuple {
            config: config(id),
            checkpoint,
            metadata: self.load(&saved.metadata)?,
            parent_config: saved.parent.as_deref().map(config),
            pending_writes,
        })
    }
}

#[async_trait]
impl CheckpointSaver for InMemorySaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let storage = self.storage();
        let ns = config.ns();
        let Some(all) = storage.checkpoints.get(&config.thread_id).and_then(|t| t.get(ns)) else {
            return Ok(None);
        };
        let found = match &config.checkpoint_id {
            Some(id) => all.get_key_value(id),
            None => all.last_key_value(),
        };
        found.map(|(id, saved)| self.tuple(&storage, &config.thread_id, ns, id, saved)).transpose()
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        let storage = self.storage();
        let mut threads: Vec<&String> = match config {
            Some(config) => storage
                .checkpoints
                .get_key_value(&config.thread_id)
                .map(|(k, _)| k)
                .into_iter()
                .collect(),
            None => storage.checkpoints.keys().collect(),
        };
        threads.sort();
        let before = options.before.as_ref().and_then(|b| b.checkpoint_id.as_deref());
        let mut remaining = options.limit;
        let mut found = Vec::new();
        for thread_id in threads {
            let Some(namespaces) = storage.checkpoints.get(thread_id) else { continue };
            let mut names: Vec<&String> = namespaces.keys().collect();
            names.sort();
            for ns in names {
                if let Some(wanted) = config.and_then(|c| c.checkpoint_ns.as_deref())
                    && wanted != ns
                {
                    continue;
                }
                for (id, saved) in namespaces[ns].iter().rev() {
                    if config.and_then(|c| c.checkpoint_id.as_deref()).is_some_and(|w| w != id) {
                        continue;
                    }
                    if before.is_some_and(|before| id.as_str() >= before) {
                        continue;
                    }
                    if let Some(filter) = &options.filter {
                        let metadata: CheckpointMetadata = self.load(&saved.metadata)?;
                        if !metadata.matches(filter) {
                            continue;
                        }
                    }
                    match &mut remaining {
                        Some(0) => return Ok(found),
                        Some(left) => *left -= 1,
                        None => {}
                    }
                    found.push(self.tuple(&storage, thread_id, ns, id, saved)?);
                }
            }
        }
        Ok(found)
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let ns = config.ns().to_owned();
        let mut stored = checkpoint.clone();
        let values = std::mem::take(&mut stored.channel_values);
        let mut blobs = Vec::with_capacity(new_versions.len());
        for (channel, version) in new_versions {
            let typed = match values.get(channel) {
                Some(value) => self.serde.dumps_typed(value)?,
                None => ("empty".to_owned(), Vec::new()),
            };
            blobs.push((
                (config.thread_id.clone(), ns.clone(), channel.clone(), version.clone()),
                typed,
            ));
        }
        let saved = Saved {
            checkpoint: self.dump(&stored)?,
            metadata: self.dump(metadata)?,
            parent: config.checkpoint_id.clone(),
        };
        let mut storage = self.storage();
        storage.blobs.extend(blobs);
        storage
            .checkpoints
            .entry(config.thread_id.clone())
            .or_default()
            .entry(ns.clone())
            .or_default()
            .insert(checkpoint.id.clone(), saved);
        Ok(CheckpointConfig {
            thread_id: config.thread_id.clone(),
            checkpoint_ns: Some(ns),
            checkpoint_id: Some(checkpoint.id.clone()),
        })
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        let id = config
            .checkpoint_id
            .clone()
            .ok_or_else(|| Error::InvalidInput("writes need a checkpoint id".into()))?;
        let mut encoded = Vec::with_capacity(writes.len());
        for (idx, (channel, value)) in writes.iter().enumerate() {
            encoded.push((
                write_index(channel, idx),
                channel.clone(),
                self.serde.dumps_typed(value)?,
            ));
        }
        let mut storage = self.storage();
        let stored = storage
            .writes
            .entry((config.thread_id.clone(), config.ns().to_owned(), id))
            .or_default();
        for (idx, channel, value) in encoded {
            let key = (task_id.to_owned(), idx);
            if idx >= 0 && stored.contains_key(&key) {
                continue;
            }
            let write = StoredWrite {
                task_id: task_id.to_owned(),
                channel,
                value,
                task_path: task_path.to_owned(),
            };
            stored.insert(key, write);
        }
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let mut storage = self.storage();
        storage.checkpoints.remove(thread_id);
        storage.writes.retain(|key, _| key.0 != thread_id);
        storage.blobs.retain(|key, _| key.0 != thread_id);
        Ok(())
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes and the
    /// channel values no other checkpoint uses.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        if run_ids.is_empty() {
            return Ok(());
        }
        let mut storage = self.storage();
        let mut doomed = Vec::new();
        for (thread, namespaces) in &storage.checkpoints {
            for (ns, saved) in namespaces {
                for (id, entry) in saved {
                    let metadata: CheckpointMetadata = self.load(&entry.metadata)?;
                    if metadata.run_id.as_ref().is_some_and(|run| run_ids.contains(run)) {
                        doomed.push((thread.clone(), ns.clone(), id.clone()));
                    }
                }
            }
        }
        self.remove(&mut storage, &doomed)
    }

    /// Copies every checkpoint, write and channel value of a thread, in all
    /// namespaces, to another thread. A source without checkpoints copies
    /// nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        let mut storage = self.storage();
        let Some(namespaces) = storage.checkpoints.get(source_thread_id).cloned() else {
            return Ok(());
        };
        let target = storage.checkpoints.entry(target_thread_id.to_owned()).or_default();
        for (ns, saved) in namespaces {
            target.entry(ns).or_default().extend(saved);
        }
        let writes: Vec<_> = storage
            .writes
            .iter()
            .filter(|(key, _)| key.0 == source_thread_id)
            .map(|((_, ns, id), writes)| {
                ((target_thread_id.to_owned(), ns.clone(), id.clone()), writes.clone())
            })
            .collect();
        for (key, copied) in writes {
            storage.writes.entry(key).or_default().extend(copied);
        }
        let blobs: Vec<_> = storage
            .blobs
            .iter()
            .filter(|(key, _)| key.0 == source_thread_id)
            .map(|((_, ns, channel, version), blob)| {
                (
                    (target_thread_id.to_owned(), ns.clone(), channel.clone(), version.clone()),
                    blob.clone(),
                )
            })
            .collect();
        storage.blobs.extend(blobs);
        Ok(())
    }

    /// Python `PostgresSaver.prune`'s strategies: [`PruneStrategy::Delete`]
    /// deletes the threads; [`PruneStrategy::KeepLatest`] keeps the latest
    /// checkpoint of each namespace (see [`maintenance::keep_latest`]) with
    /// its writes and channel values, unsets the parent of a kept checkpoint
    /// whose parent goes, and refuses, pruning nothing, if a thread uses a
    /// `DeltaChannel`.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        let mut storage = self.storage();
        if strategy == PruneStrategy::Delete {
            for thread in thread_ids {
                storage.checkpoints.remove(thread);
            }
            storage.writes.retain(|key, _| !thread_ids.contains(&key.0));
            storage.blobs.retain(|key, _| !thread_ids.contains(&key.0));
            return Ok(());
        }
        let mut delta = Vec::new();
        let mut plans = Vec::new();
        for thread in thread_ids {
            let Some(namespaces) = storage.checkpoints.get(thread) else { continue };
            let mut stored = Vec::new();
            for (ns, saved) in namespaces {
                for (id, entry) in saved {
                    let checkpoint = self.tuple(&storage, thread, ns, id, entry)?;
                    if maintenance::uses_delta(&checkpoint.checkpoint, &checkpoint.metadata) {
                        delta.push(thread.clone());
                    }
                    stored.push(Stored::of(
                        ns,
                        &checkpoint.checkpoint,
                        &checkpoint.metadata,
                        entry.parent.as_deref(),
                    ));
                }
            }
            let plan = maintenance::keep_latest(&stored, |ns, id| {
                storage.writes.get(&(thread.clone(), ns.to_owned(), id.to_owned())).is_some_and(
                    |writes| writes.values().any(|write| write.channel == super::TASKS),
                )
            });
            plans.push((thread.clone(), stored, plan));
        }
        maintenance::refuse_delta(delta)?;
        for (thread, stored, plan) in plans {
            let doomed: Vec<_> = stored
                .iter()
                .filter(|c| !plan.keeps(&c.ns, &c.id))
                .map(|c| (thread.clone(), c.ns.clone(), c.id.clone()))
                .collect();
            self.remove(&mut storage, &doomed)?;
            for ns in &plan.calls {
                storage.writes.retain(|key, _| !(key.0 == thread && key.1 == *ns));
                storage.blobs.retain(|key, _| !(key.0 == thread && key.1 == *ns));
                if let Some(namespaces) = storage.checkpoints.get_mut(&thread) {
                    namespaces.remove(ns);
                }
            }
            // Python `PRUNE_PARENTS_SQL`.
            if let Some(namespaces) = storage.checkpoints.get_mut(&thread) {
                for saved in namespaces.values_mut() {
                    let ids: Vec<String> = saved.keys().cloned().collect();
                    for entry in saved.values_mut() {
                        if entry.parent.as_ref().is_some_and(|p| !ids.contains(p)) {
                            entry.parent = None;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl InMemorySaver {
    /// Deletes checkpoints with their writes, then the channel values that
    /// no checkpoint of their namespace uses any more.
    fn remove(&self, storage: &mut Storage, doomed: &[CheckpointKey]) -> Result<()> {
        let mut touched = std::collections::BTreeSet::new();
        for (thread, ns, id) in doomed {
            storage.writes.remove(&(thread.clone(), ns.clone(), id.clone()));
            if let Some(saved) = storage.checkpoints.get_mut(thread).and_then(|n| n.get_mut(ns)) {
                saved.remove(id);
                touched.insert((thread.clone(), ns.clone()));
            }
        }
        for (thread, ns) in touched {
            let mut used = std::collections::BTreeSet::new();
            if let Some(saved) = storage.checkpoints.get(&thread).and_then(|n| n.get(&ns)) {
                for entry in saved.values() {
                    let checkpoint: Checkpoint = self.load(&entry.checkpoint)?;
                    used.extend(checkpoint.channel_versions);
                }
            }
            storage.blobs.retain(|key, _| {
                key.0 != thread || key.1 != ns || used.contains(&(key.2.clone(), key.3.clone()))
            });
            if let Some(namespaces) = storage.checkpoints.get_mut(&thread) {
                namespaces.retain(|_, saved| !saved.is_empty());
                if namespaces.is_empty() {
                    storage.checkpoints.remove(&thread);
                }
            }
        }
        Ok(())
    }
}
