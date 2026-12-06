//! Background deletion of expired items. Python `start_ttl_sweeper` /
//! `stop_ttl_sweeper`.

use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::Store;

/// Interval used when neither the caller nor the store's
/// [`TtlConfig::sweep_interval`](super::TtlConfig::sweep_interval) gives one.
pub const DEFAULT_SWEEP_INTERVAL: Duration = Duration::from_secs(5 * 60);

/// A task calling [`Store::sweep`] periodically. Dropping it stops the task.
#[derive(Debug)]
pub struct TtlSweeper {
    stop: watch::Sender<bool>,
    task: Option<JoinHandle<()>>,
}

impl TtlSweeper {
    /// Starts sweeping `store` every `interval`, or every
    /// [`TtlConfig::sweep_interval`](super::TtlConfig::sweep_interval) of the
    /// store, or every five minutes. The first sweep comes after one
    /// interval. Errors of single sweeps are ignored and the next sweep runs
    /// as planned, as in Python.
    ///
    /// Like Python, a store without expiry settings
    /// ([`Store::ttl_config`] is `None`) gets a sweeper that does nothing.
    /// Fails outside a Tokio runtime.
    pub fn start(store: Arc<dyn Store>, interval: Option<Duration>) -> Result<Self> {
        let (stop, mut stopped) = watch::channel(false);
        let Some(config) = store.ttl_config() else { return Ok(Self { stop, task: None }) };
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| Error::Config("the TTL sweeper needs a Tokio runtime".into()))?;
        let every = interval.or(config.sweep_interval).unwrap_or(DEFAULT_SWEEP_INTERVAL);
        let task = runtime.spawn(async move {
            loop {
                tokio::select! {
                    _ = stopped.changed() => break,
                    () = tokio::time::sleep(every) => {
                        // A failed sweep is retried at the next interval.
                        let _ = store.sweep().await;
                    }
                }
            }
        });
        Ok(Self { stop, task: Some(task) })
    }

    /// Whether the task is still sweeping.
    pub fn is_running(&self) -> bool {
        self.task.as_ref().is_some_and(|t| !t.is_finished())
    }

    /// Stops the task and waits up to `timeout` (forever with `None`) for a
    /// sweep in progress to finish. Returns whether it stopped in time; if
    /// not, it is cancelled. Python `stop_ttl_sweeper`.
    pub async fn stop(mut self, timeout: Option<Duration>) -> bool {
        let _ = self.stop.send(true);
        let Some(mut task) = self.task.take() else { return true };
        match timeout {
            None => {
                let _ = (&mut task).await;
                true
            }
            Some(limit) => match tokio::time::timeout(limit, &mut task).await {
                Ok(_) => true,
                Err(_) => {
                    task.abort();
                    false
                }
            },
        }
    }
}

impl Drop for TtlSweeper {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
        if let Some(task) = &self.task {
            task.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::atomic::{AtomicU64, Ordering};

    use serde_json::json;

    use super::*;
    use crate::{InMemoryStore, PutOptions, StoreConfig, Ttl, TtlConfig};

    #[tokio::test(start_paused = true)]
    async fn sweeps_periodically_until_stopped() {
        let clock = Arc::new(AtomicU64::new(0));
        let time = Arc::clone(&clock);
        let config = StoreConfig::default()
            .with_ttl(TtlConfig::default().with_sweep_interval(Duration::from_secs(60)))
            .with_clock(move || time.load(Ordering::SeqCst));
        let store = Arc::new(InMemoryStore::with_config(config));
        let ns = vec!["s".to_owned()];
        let ttl = PutOptions { ttl: Ttl::After(Duration::from_millis(10)), ..Default::default() };
        store.put_with(&ns, "k", json!({}), ttl).await.unwrap();
        clock.store(100, Ordering::SeqCst);
        // Expired but not swept: still visible, as with Python's default.
        assert!(store.get_with(&ns, "k", Some(false)).await.unwrap().is_some());

        let sweeper = TtlSweeper::start(store.clone(), None).unwrap();
        assert!(sweeper.is_running());
        tokio::time::sleep(Duration::from_secs(61)).await;
        assert!(store.get(&ns, "k").await.unwrap().is_none());
        assert!(sweeper.stop(Some(Duration::from_secs(1))).await);
    }

    #[tokio::test]
    async fn stores_without_expiry_get_an_idle_sweeper() {
        struct NoTtl(InMemoryStore);
        #[async_trait::async_trait]
        impl Store for NoTtl {
            async fn put(&self, n: &[String], k: &str, v: serde_json::Value) -> Result<()> {
                self.0.put(n, k, v).await
            }
            async fn get(&self, n: &[String], k: &str) -> Result<Option<crate::Item>> {
                self.0.get(n, k).await
            }
            async fn delete(&self, n: &[String], k: &str) -> Result<()> {
                self.0.delete(n, k).await
            }
            async fn search(&self, p: &[String], l: usize, o: usize) -> Result<Vec<crate::Item>> {
                self.0.search(p, l, o).await
            }
        }
        let sweeper = TtlSweeper::start(Arc::new(NoTtl(InMemoryStore::new())), None).unwrap();
        assert!(!sweeper.is_running());
        assert!(sweeper.stop(None).await);
    }
}
