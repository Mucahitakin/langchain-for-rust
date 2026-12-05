//! Records of what was written to a vector store.

use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;

use crate::{Error, Result};

/// Which keys [`RecordManager::list_keys`] returns. Every set field must
/// match; an empty value lists every key.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ListKeysOptions {
    /// Only keys updated strictly before this time.
    pub before: Option<i64>,
    /// Only keys updated strictly after this time.
    pub after: Option<i64>,
    /// Only keys in one of these groups.
    pub group_ids: Option<Vec<String>>,
    /// At most this many keys.
    pub limit: Option<usize>,
}

/// Remembers which keys were written, when, and from which group (source),
/// so that [`index`](super::index) can skip unchanged documents and delete
/// stale ones.
///
/// Times are microseconds since the Unix epoch, taken from the record
/// manager's own clock so that every writer agrees on them. Each manager
/// keeps the records of one namespace, typically one per vector store
/// collection.
#[async_trait]
pub trait RecordManager: Send + Sync {
    /// Creates the tables or files the manager needs. Safe to call again.
    async fn create_schema(&self) -> Result<()>;

    /// The current time of the manager's clock. Successive calls return
    /// strictly increasing values.
    async fn get_time(&self) -> Result<i64>;

    /// Inserts or updates `keys`, marking them updated now. `group_ids`, if
    /// given, has one entry per key and replaces each key's group; without
    /// it the keys have no group.
    ///
    /// Fails with [`Error::InvalidInput`] if the clock is earlier than
    /// `time_at_least`, which means the clocks of two writers disagree and
    /// cleanup would be unsafe.
    async fn update(
        &self,
        keys: &[String],
        group_ids: Option<&[Option<String>]>,
        time_at_least: Option<i64>,
    ) -> Result<()>;

    /// Whether each key is recorded, in order.
    async fn exists(&self, keys: &[String]) -> Result<Vec<bool>>;

    /// Keys matching `options`, in unspecified order.
    async fn list_keys(&self, options: &ListKeysOptions) -> Result<Vec<String>>;

    /// Forgets `keys`. Unknown keys are ignored.
    async fn delete_keys(&self, keys: &[String]) -> Result<()>;
}

/// Checks the arguments of [`RecordManager::update`] that every
/// implementation shares.
pub fn check_update(
    keys: &[String],
    group_ids: Option<&[Option<String>]>,
    now: i64,
    time_at_least: Option<i64>,
) -> Result<()> {
    if let Some(groups) = group_ids
        && groups.len() != keys.len()
    {
        return Err(Error::InvalidInput(format!(
            "got {} group ids for {} keys",
            groups.len(),
            keys.len()
        )));
    }
    if time_at_least.is_some_and(|least| now < least) {
        return Err(Error::InvalidInput(
            "the record manager's clock is behind the requested time; clocks are out of sync"
                .into(),
        ));
    }
    Ok(())
}

/// Microseconds since the Unix epoch by the system clock.
pub fn system_time_micros() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| i64::try_from(elapsed.as_micros()).unwrap_or(i64::MAX))
}

#[derive(Debug, Clone)]
struct Record {
    group_id: Option<String>,
    updated_at: i64,
}

#[derive(Debug, Default)]
struct State {
    records: HashMap<String, Record>,
    last_time: i64,
}

/// A [`RecordManager`] in process memory, lost when the process ends.
#[derive(Debug)]
pub struct InMemoryRecordManager {
    namespace: String,
    state: Mutex<State>,
}

impl InMemoryRecordManager {
    /// Creates an empty manager for `namespace`.
    pub fn new(namespace: impl Into<String>) -> Self {
        Self { namespace: namespace.into(), state: Mutex::default() }
    }

    /// The namespace given to [`new`](Self::new).
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    /// Number of recorded keys.
    pub fn len(&self) -> usize {
        self.lock().records.len()
    }

    /// Whether no key is recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl State {
    /// The system clock, nudged forward so that it never repeats.
    fn tick(&mut self) -> i64 {
        self.last_time = system_time_micros().max(self.last_time.saturating_add(1));
        self.last_time
    }
}

#[async_trait]
impl RecordManager for InMemoryRecordManager {
    async fn create_schema(&self) -> Result<()> {
        Ok(())
    }

    async fn get_time(&self) -> Result<i64> {
        Ok(self.lock().tick())
    }

    async fn update(
        &self,
        keys: &[String],
        group_ids: Option<&[Option<String>]>,
        time_at_least: Option<i64>,
    ) -> Result<()> {
        let mut state = self.lock();
        let now = state.tick();
        check_update(keys, group_ids, now, time_at_least)?;
        for (index, key) in keys.iter().enumerate() {
            let group_id = group_ids.and_then(|groups| groups[index].clone());
            state.records.insert(key.clone(), Record { group_id, updated_at: now });
        }
        Ok(())
    }

    async fn exists(&self, keys: &[String]) -> Result<Vec<bool>> {
        let state = self.lock();
        Ok(keys.iter().map(|key| state.records.contains_key(key)).collect())
    }

    async fn list_keys(&self, options: &ListKeysOptions) -> Result<Vec<String>> {
        let groups: Option<HashSet<&str>> =
            options.group_ids.as_ref().map(|ids| ids.iter().map(String::as_str).collect());
        let state = self.lock();
        let mut keys: Vec<(&String, &Record)> = state
            .records
            .iter()
            .filter(|(_, record)| {
                options.before.is_none_or(|before| record.updated_at < before)
                    && options.after.is_none_or(|after| record.updated_at > after)
                    && groups.as_ref().is_none_or(|groups| {
                        record.group_id.as_deref().is_some_and(|g| groups.contains(g))
                    })
            })
            .collect();
        // Oldest first, so a limited listing returns a stable page.
        keys.sort_by(|a, b| a.1.updated_at.cmp(&b.1.updated_at).then(a.0.cmp(b.0)));
        Ok(keys
            .into_iter()
            .take(options.limit.unwrap_or(usize::MAX))
            .map(|(key, _)| key.clone())
            .collect())
    }

    async fn delete_keys(&self, keys: &[String]) -> Result<()> {
        let mut state = self.lock();
        for key in keys {
            state.records.remove(key);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn keys(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| (*n).to_owned()).collect()
    }

    #[tokio::test]
    async fn records_keys_with_groups_and_times() {
        let manager = InMemoryRecordManager::new("test");
        manager.create_schema().await.unwrap();
        let groups = [Some("s1".to_owned()), Some("s2".to_owned())];
        manager.update(&keys(&["a", "b"]), Some(&groups), None).await.unwrap();
        let middle = manager.get_time().await.unwrap();
        manager.update(&keys(&["c"]), None, Some(middle)).await.unwrap();

        assert_eq!(manager.exists(&keys(&["a", "x", "c"])).await.unwrap(), [true, false, true]);
        let before = ListKeysOptions { before: Some(middle), ..Default::default() };
        assert_eq!(manager.list_keys(&before).await.unwrap(), ["a", "b"]);
        let after = ListKeysOptions { after: Some(middle), ..Default::default() };
        assert_eq!(manager.list_keys(&after).await.unwrap(), ["c"]);
        let group = ListKeysOptions { group_ids: Some(vec!["s2".into()]), ..Default::default() };
        assert_eq!(manager.list_keys(&group).await.unwrap(), ["b"]);
        let limited = ListKeysOptions { limit: Some(1), ..Default::default() };
        assert_eq!(manager.list_keys(&limited).await.unwrap(), ["a"]);

        manager.delete_keys(&keys(&["a", "zz"])).await.unwrap();
        assert_eq!(manager.len(), 2);
    }

    #[tokio::test]
    async fn rejects_bad_updates() {
        let manager = InMemoryRecordManager::new("test");
        assert!(manager.update(&keys(&["a"]), Some(&[]), None).await.is_err());
        assert!(manager.update(&keys(&["a"]), None, Some(i64::MAX)).await.is_err());
        assert!(manager.is_empty());
        let t1 = manager.get_time().await.unwrap();
        assert!(manager.get_time().await.unwrap() > t1);
    }
}
