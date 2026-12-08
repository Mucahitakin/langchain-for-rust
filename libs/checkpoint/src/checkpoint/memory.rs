//! Checkpoints in memory. Python `langgraph.checkpoint.memory.InMemorySaver`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde_json::Value;

use super::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ListOptions, PendingWrite, write_index,
};
use crate::serializer::{JsonPlusSerializer, Serializer};

type Typed = (String, Vec<u8>);
/// (thread, namespace, checkpoint).
type CheckpointKey = (String, String, String);

struct Saved {
    checkpoint: Typed,
    metadata: Typed,
    parent: Option<String>,
}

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
}
