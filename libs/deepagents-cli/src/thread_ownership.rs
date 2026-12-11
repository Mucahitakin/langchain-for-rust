//! Local thread reservations and fencing for checkpoint writers, Python's
//! `thread_ownership.py`: one client process reserves a thread through an
//! operating-system file lock beside `sessions.db`, and writes to a reserved
//! thread are refused unless they carry the current owner token.

use std::collections::HashMap;
use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use langgraph::checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ListOptions,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Python's `OWNER_KEY`, the run-config key of the owner token.
pub const OWNER_KEY: &str = "x-dcode-thread-owner";

/// A reservation this process holds, Python's `ThreadLease`.
#[derive(Debug)]
pub struct ThreadLease {
    /// The thread.
    pub thread_id: String,
    token: Mutex<String>,
    reservation: File,
    path: PathBuf,
}

static REGISTRY: Mutex<Option<HashMap<PathBuf, Arc<ThreadLease>>>> = Mutex::new(None);

fn with_registry<T>(f: impl FnOnce(&mut HashMap<PathBuf, Arc<ThreadLease>>) -> T) -> Option<T> {
    let mut guard = REGISTRY.lock().ok()?;
    Some(f(guard.get_or_insert_with(HashMap::new)))
}

/// Python's `_paths`: `<db>.owners/<sha256(thread)>`.
fn owner_path(thread_id: &str, db_path: &Path) -> std::io::Result<PathBuf> {
    let db = std::path::absolute(db_path)?;
    let name = db.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let directory = db.with_file_name(format!("{name}.owners"));
    std::fs::create_dir_all(&directory)?;
    let digest = Sha256::digest(thread_id.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Ok(directory.join(hex))
}

fn lock_path(path: &Path, suffix: &str) -> PathBuf {
    PathBuf::from(format!("{}.{suffix}", path.display()))
}

fn token_path(path: &Path) -> PathBuf {
    path.with_extension("owner")
}

/// Python's `_lock(...).acquire(timeout=0)`: `Ok(None)` when held elsewhere.
fn try_lock(path: &Path) -> std::io::Result<Option<File>> {
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(error)) => Err(error),
    }
}

fn new_token() -> String {
    uuid::Uuid::now_v7().simple().to_string()
}

fn ownership_error(message: impl Into<String>) -> Error {
    Error::Config(message.into())
}

impl ThreadLease {
    /// The current owner token.
    pub fn token(&self) -> String {
        self.token.lock().map(|t| t.clone()).unwrap_or_default()
    }

    /// Python's `rotate`: invalidates previous writers, keeping the
    /// reservation.
    ///
    /// # Errors
    ///
    /// When the lease was released or the token cannot be written.
    pub async fn rotate(self: &Arc<Self>) -> Result<()> {
        let gate = acquire_gate(&self.path).await?;
        let registered = with_registry(|r| r.get(&self.path).is_some_and(|l| Arc::ptr_eq(l, self)))
            .unwrap_or(false);
        let result = if registered {
            let token = new_token();
            std::fs::write(token_path(&self.path), &token)
                .map_err(|e| ownership_error(e.to_string()))
                .map(|()| {
                    if let Ok(mut slot) = self.token.lock() {
                        *slot = token;
                    }
                })
        } else {
            Err(ownership_error("Cannot rotate a released thread reservation."))
        };
        drop(gate);
        result
    }

    /// Python's `release`.
    pub fn release(self: &Arc<Self>) {
        with_registry(|r| {
            if r.get(&self.path).is_some_and(|l| Arc::ptr_eq(l, self)) {
                r.remove(&self.path);
            }
        });
        let _ = self.reservation.unlock();
    }
}

/// Python's `try_acquire`: reserves an unowned thread; `Ok(None)` when it
/// is occupied.
///
/// # Errors
///
/// When the lock files cannot be created.
pub fn try_acquire(thread_id: &str, db_path: &Path) -> std::io::Result<Option<Arc<ThreadLease>>> {
    let path = owner_path(thread_id, db_path)?;
    let Some(gate) = try_lock(&lock_path(&path, "writer"))? else { return Ok(None) };
    let lease = (|| -> std::io::Result<Option<Arc<ThreadLease>>> {
        let Some(reservation) = try_lock(&lock_path(&path, "client"))? else { return Ok(None) };
        let token = new_token();
        std::fs::write(token_path(&path), &token)?;
        let lease = Arc::new(ThreadLease {
            thread_id: thread_id.to_owned(),
            token: Mutex::new(token),
            reservation,
            path: path.clone(),
        });
        with_registry(|r| r.insert(path.clone(), Arc::clone(&lease)));
        Ok(Some(lease))
    })();
    let _ = gate.unlock();
    lease
}

/// Python's `ensure_owned`: this process's reservation, or a new one.
///
/// # Errors
///
/// Python's "Thread … is open elsewhere. Close it there to resume." when
/// another client owns the thread.
pub fn ensure_owned(
    thread_id: &str,
    db_path: &Path,
) -> std::result::Result<Arc<ThreadLease>, String> {
    if let Some(lease) = held_lease(thread_id, db_path) {
        return Ok(lease);
    }
    match try_acquire(thread_id, db_path) {
        Ok(Some(lease)) => Ok(lease),
        Ok(None) => Err(format!("Thread {thread_id} is open elsewhere. Close it there to resume.")),
        Err(error) => Err(error.to_string()),
    }
}

/// Python's `held_lease`.
pub fn held_lease(thread_id: &str, db_path: &Path) -> Option<Arc<ThreadLease>> {
    let path = owner_path(thread_id, db_path).ok()?;
    with_registry(|r| r.get(&path).cloned()).flatten()
}

/// Python's `release_all`.
pub fn release_all() {
    let leases: Vec<Arc<ThreadLease>> =
        with_registry(|r| r.values().cloned().collect()).unwrap_or_default();
    for lease in leases {
        lease.release();
    }
}

/// The writer gate of `path`, held until dropped (Python's
/// `_mutation_gate`, polling every 10 ms).
async fn acquire_gate(path: &Path) -> Result<File> {
    let gate_path = lock_path(path, "writer");
    loop {
        match try_lock(&gate_path) {
            Ok(Some(file)) => return Ok(file),
            Ok(None) => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
            Err(error) => return Err(ownership_error(error.to_string())),
        }
    }
}

/// Python's `_validate`.
fn validate(path: &Path, token: &str) -> Result<()> {
    let current = std::fs::read_to_string(token_path(path)).ok();
    if token.is_empty() || current.as_deref() != Some(token) {
        return Err(ownership_error("Thread ownership changed; this server cannot write to it."));
    }
    match try_lock(&lock_path(path, "client")) {
        Ok(None) => Ok(()),
        Ok(Some(file)) => {
            let _ = file.unlock();
            Err(ownership_error(
                "The thread's client exited or released ownership; refusing a stale write.",
            ))
        }
        Err(error) => Err(ownership_error(error.to_string())),
    }
}

/// Python's `writer_guard`: holds the gate and validates the token. Threads
/// no client ever reserved (no owner record) are written ungated.
async fn writer_guard(thread_id: &str, db_path: &Path) -> Result<Option<File>> {
    let path = owner_path(thread_id, db_path).map_err(|e| ownership_error(e.to_string()))?;
    if !token_path(&path).exists() {
        return Ok(None);
    }
    let gate = acquire_gate(&path).await?;
    let token = held_lease(thread_id, db_path).map(|l| l.token()).unwrap_or_default();
    validate(&path, &token)?;
    Ok(Some(gate))
}

/// Python's `owned_saver_class`: a saver that refuses mutations of threads
/// this process does not own.
pub struct OwnedSaver {
    inner: Arc<dyn CheckpointSaver>,
    db_path: PathBuf,
}

impl OwnedSaver {
    /// Fences `inner`, stored at `db_path`.
    pub fn new(inner: Arc<dyn CheckpointSaver>, db_path: PathBuf) -> Self {
        Self { inner, db_path }
    }
}

#[async_trait]
impl CheckpointSaver for OwnedSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        self.inner.get_tuple(config).await
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        self.inner.list(config, options).await
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let gate = writer_guard(&config.thread_id, &self.db_path).await?;
        let saved = self.inner.put(config, checkpoint, metadata, new_versions).await;
        drop(gate);
        saved
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        let gate = writer_guard(&config.thread_id, &self.db_path).await?;
        let saved = self.inner.put_writes(config, writes, task_id, task_path).await;
        drop(gate);
        saved
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        // Python reserves the thread for the delete: a thread any client
        // (this one included) holds is refused.
        let Some(lease) =
            try_acquire(thread_id, &self.db_path).map_err(|e| ownership_error(e.to_string()))?
        else {
            return Err(ownership_error(format!(
                "Thread {thread_id} is open elsewhere. Close it before deleting."
            )));
        };
        let result = async {
            let gate = writer_guard(thread_id, &self.db_path).await?;
            let deleted = self.inner.delete_thread(thread_id).await;
            drop(gate);
            deleted
        }
        .await;
        lease.release();
        result
    }

    async fn get_delta_channel_history(
        &self,
        config: &CheckpointConfig,
        channels: &[String],
    ) -> Result<std::collections::BTreeMap<String, langgraph::checkpoint::DeltaChannelHistory>>
    {
        self.inner.get_delta_channel_history(config, channels).await
    }

    fn get_next_version(&self, current: Option<&str>) -> String {
        self.inner.get_next_version(current)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn a_reserved_thread_is_occupied_until_released() {
        let dir = std::env::temp_dir().join(format!("dcode-owners-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("sessions.db");
        let lease = ensure_owned("t-1", &db).unwrap();
        // A second client (another handle) cannot take it.
        let path = owner_path("t-1", &db).unwrap();
        assert!(try_lock(&lock_path(&path, "client")).unwrap().is_none());
        assert!(Arc::ptr_eq(&ensure_owned("t-1", &db).unwrap(), &lease));
        validate(&path, &lease.token()).unwrap();
        assert!(validate(&path, "stale").is_err());
        lease.release();
        assert!(held_lease("t-1", &db).is_none());
        assert!(try_acquire("t-1", &db).unwrap().is_some());
        release_all();
        let _ = std::fs::remove_dir_all(&dir);
    }
}
