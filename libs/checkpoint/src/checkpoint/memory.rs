//! Checkpoints in memory.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use langchain_core::{Error, Result};

use super::{Checkpoint, CheckpointSaver, SavedCheckpoint, TaskProgress, ThreadKey};

/// Keeps checkpoints until the process ends. For tests and short-lived programs.
#[derive(Default)]
pub struct InMemorySaver(Mutex<HashMap<ThreadKey, Vec<SavedCheckpoint>>>);

impl InMemorySaver {
    /// Creates an empty saver.
    pub fn new() -> Self {
        Self::default()
    }

    fn threads(&self) -> MutexGuard<'_, HashMap<ThreadKey, Vec<SavedCheckpoint>>> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[async_trait]
impl CheckpointSaver for InMemorySaver {
    async fn put(&self, key: &ThreadKey, checkpoint: &Checkpoint) -> Result<()> {
        let saved = SavedCheckpoint { checkpoint: checkpoint.clone(), progress: BTreeMap::new() };
        self.threads().entry(key.clone()).or_default().push(saved);
        Ok(())
    }

    async fn put_progress(
        &self,
        key: &ThreadKey,
        checkpoint_id: &str,
        task_id: &str,
        progress: &TaskProgress,
    ) -> Result<()> {
        self.threads()
            .get_mut(key)
            .and_then(|all| all.iter_mut().rev().find(|s| s.checkpoint.id == checkpoint_id))
            .ok_or_else(|| Error::InvalidInput("no such checkpoint".into()))?
            .progress
            .insert(task_id.to_owned(), progress.clone());
        Ok(())
    }

    async fn get(&self, key: &ThreadKey, id: Option<&str>) -> Result<Option<SavedCheckpoint>> {
        let threads = self.threads();
        let found = threads
            .get(key)
            .and_then(|all| all.iter().rev().find(|s| id.is_none_or(|id| s.checkpoint.id == id)));
        Ok(found.cloned())
    }

    async fn list(&self, key: &ThreadKey, limit: usize) -> Result<Vec<SavedCheckpoint>> {
        let threads = self.threads();
        Ok(threads.get(key).into_iter().flat_map(|a| a.iter().rev()).take(limit).cloned().collect())
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        self.threads().retain(|key, _| key.thread_id != thread_id);
        Ok(())
    }
}
