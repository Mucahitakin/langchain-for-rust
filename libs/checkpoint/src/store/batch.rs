//! Coalescing of concurrent calls into batches. Python
//! `langgraph.store.base.batch.AsyncBatchedBaseStore`.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use super::index::TtlConfig;
use super::{
    GetOp, Item, ListNamespacesOp, Op, OpResult, PutOp, PutOptions, SearchItem, SearchQuery, Store,
};

type Waiter = (Op, oneshot::Sender<Result<OpResult>>);

/// Wraps a store so that calls made while a batch is running are queued and
/// sent together as one [`Store::batch`], as Python's
/// `AsyncBatchedBaseStore` does. Identical reads in one batch share a result
/// and writes to one item collapse to the last, as in Python's
/// `_dedupe_ops`; then the wrapped store's `batch` decides (reads before
/// writes).
///
/// Every queued call waits for its batch; if the batch fails, every call in
/// it fails with the same error. [`Store::batch`] and [`Store::sweep`] on the
/// wrapper go straight to the wrapped store. Dropping the wrapper stops its
/// task; calls still queued then fail.
pub struct AsyncBatchedStore {
    inner: Arc<dyn Store>,
    queue: mpsc::UnboundedSender<Waiter>,
    task: JoinHandle<()>,
}

impl std::fmt::Debug for AsyncBatchedStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncBatchedStore").finish_non_exhaustive()
    }
}

impl AsyncBatchedStore {
    /// Starts the batching task. Fails outside a Tokio runtime.
    pub fn new(inner: Arc<dyn Store>) -> Result<Self> {
        let runtime = tokio::runtime::Handle::try_current()
            .map_err(|_| Error::Config("AsyncBatchedStore needs a Tokio runtime".into()))?;
        let (queue, mut receiver) = mpsc::unbounded_channel::<Waiter>();
        let store = Arc::clone(&inner);
        let task = runtime.spawn(async move {
            while let Some(first) = receiver.recv().await {
                let mut waiters = vec![first];
                while let Ok(next) = receiver.try_recv() {
                    waiters.push(next);
                }
                run(store.as_ref(), waiters).await;
            }
        });
        Ok(Self { inner, queue, task })
    }

    /// The wrapped store.
    pub fn inner(&self) -> &Arc<dyn Store> {
        &self.inner
    }

    async fn submit(&self, op: Op) -> Result<OpResult> {
        let (sender, receiver) = oneshot::channel();
        self.queue
            .send((op, sender))
            .map_err(|_| Error::Config("the batching task has stopped".into()))?;
        receiver.await.map_err(|_| Error::Config("the batching task has stopped".into()))?
    }
}

impl Drop for AsyncBatchedStore {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Python `_dedupe_ops`: the ops to run and, for each waiter, the index of
/// the op whose result it gets.
fn dedupe(ops: Vec<Op>) -> (Vec<Op>, Vec<usize>) {
    let mut unique: Vec<Op> = Vec::new();
    let mut listen = Vec::with_capacity(ops.len());
    for op in ops {
        let at = match &op {
            Op::Put(put) => unique.iter().position(
                |o| matches!(o, Op::Put(p) if p.namespace == put.namespace && p.key == put.key),
            ),
            read => unique.iter().position(|o| o == read),
        };
        match at {
            Some(at) => {
                if matches!(op, Op::Put(_)) {
                    unique[at] = op;
                }
                listen.push(at);
            }
            None => {
                listen.push(unique.len());
                unique.push(op);
            }
        }
    }
    (unique, listen)
}

async fn run(store: &dyn Store, waiters: Vec<Waiter>) {
    let (ops, senders): (Vec<Op>, Vec<_>) = waiters.into_iter().unzip();
    let (unique, listen) = dedupe(ops);
    match store.batch(unique).await {
        Ok(results) => {
            for (sender, at) in senders.into_iter().zip(listen) {
                let result = results.get(at).cloned().ok_or_else(|| {
                    Error::Parse("the store returned fewer results than operations".into())
                });
                let _ = sender.send(result);
            }
        }
        Err(error) => {
            for sender in senders {
                let _ = sender.send(Err(copy_error(&error)));
            }
        }
    }
}

/// The same error for every waiter of a failed batch.
fn copy_error(error: &Error) -> Error {
    match error {
        Error::InvalidInput(m) => Error::InvalidInput(m.clone()),
        Error::Config(m) => Error::Config(m.clone()),
        Error::Template(m) => Error::Template(m.clone()),
        Error::Parse(m) => Error::Parse(m.clone()),
        Error::Provider { provider, status, message, retryable, retry_after } => Error::Provider {
            provider: provider.clone(),
            status: *status,
            message: message.clone(),
            retryable: *retryable,
            retry_after: *retry_after,
        },
        Error::Transport { message, retryable } => {
            Error::Transport { message: message.clone(), retryable: *retryable }
        }
        Error::Timeout(d) => Error::Timeout(*d),
        Error::LimitExceeded(m) => Error::LimitExceeded(m.clone()),
        Error::Tool(m) => Error::Tool(m.clone()),
        Error::Interrupted => Error::Interrupted,
        Error::Handoff => Error::Handoff,
        other => Error::Transport { message: other.to_string(), retryable: other.is_retryable() },
    }
}

fn unexpected() -> Error {
    Error::Parse("the store returned a result of the wrong kind".into())
}

#[async_trait]
impl Store for AsyncBatchedStore {
    async fn put(&self, namespace: &[String], key: &str, value: Value) -> Result<()> {
        self.put_with(namespace, key, value, PutOptions::default()).await
    }

    async fn put_with(
        &self,
        namespace: &[String],
        key: &str,
        value: Value,
        options: PutOptions,
    ) -> Result<()> {
        super::validate_namespace(namespace)?;
        let op = PutOp {
            namespace: namespace.to_vec(),
            key: key.to_owned(),
            value: Some(value),
            index: options.index,
            ttl: options.ttl,
        };
        self.submit(Op::Put(op)).await.map(|_| ())
    }

    async fn get(&self, namespace: &[String], key: &str) -> Result<Option<Item>> {
        self.get_with(namespace, key, None).await
    }

    async fn get_with(
        &self,
        namespace: &[String],
        key: &str,
        refresh_ttl: Option<bool>,
    ) -> Result<Option<Item>> {
        super::validate_namespace_labels(namespace)?;
        let op = GetOp { namespace: namespace.to_vec(), key: key.to_owned(), refresh_ttl };
        match self.submit(Op::Get(op)).await? {
            OpResult::Item(item) => Ok(item),
            _ => Err(unexpected()),
        }
    }

    async fn delete(&self, namespace: &[String], key: &str) -> Result<()> {
        super::validate_namespace_labels(namespace)?;
        self.submit(Op::Put(PutOp::delete(namespace.to_vec(), key))).await.map(|_| ())
    }

    async fn search(&self, prefix: &[String], limit: usize, offset: usize) -> Result<Vec<Item>> {
        let query = SearchQuery { prefix: prefix.to_vec(), limit, offset, ..Default::default() };
        Ok(self.search_with(&query).await?.into_iter().map(|found| found.item).collect())
    }

    async fn search_with(&self, query: &SearchQuery) -> Result<Vec<SearchItem>> {
        super::validate_namespace_labels(&query.prefix)?;
        match self.submit(Op::Search(query.clone())).await? {
            OpResult::Items(items) => Ok(items),
            _ => Err(unexpected()),
        }
    }

    async fn list_namespaces(&self, op: &ListNamespacesOp) -> Result<Vec<Vec<String>>> {
        match self.submit(Op::ListNamespaces(op.clone())).await? {
            OpResult::Namespaces(namespaces) => Ok(namespaces),
            _ => Err(unexpected()),
        }
    }

    async fn batch(&self, ops: Vec<Op>) -> Result<Vec<OpResult>> {
        self.inner.batch(ops).await
    }

    fn supports_ttl(&self) -> bool {
        self.inner.supports_ttl()
    }

    fn ttl_config(&self) -> Option<TtlConfig> {
        self.inner.ttl_config()
    }

    async fn sweep(&self) -> Result<usize> {
        self.inner.sweep().await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::Mutex;

    use serde_json::json;

    use super::*;
    use crate::InMemoryStore;

    /// Records the size of every batch it is given.
    struct Counting {
        inner: InMemoryStore,
        batches: Mutex<Vec<usize>>,
    }

    #[async_trait]
    impl Store for Counting {
        async fn put(&self, n: &[String], k: &str, v: Value) -> Result<()> {
            self.inner.put(n, k, v).await
        }
        async fn get(&self, n: &[String], k: &str) -> Result<Option<Item>> {
            self.inner.get(n, k).await
        }
        async fn delete(&self, n: &[String], k: &str) -> Result<()> {
            self.inner.delete(n, k).await
        }
        async fn search(&self, p: &[String], l: usize, o: usize) -> Result<Vec<Item>> {
            self.inner.search(p, l, o).await
        }
        async fn batch(&self, ops: Vec<Op>) -> Result<Vec<OpResult>> {
            self.batches.lock().unwrap().push(ops.len());
            if ops.iter().any(|op| matches!(op, Op::Get(g) if g.key == "boom")) {
                return Err(Error::Transport { message: "boom".into(), retryable: true });
            }
            self.inner.batch(ops).await
        }
    }

    fn ns(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|p| (*p).to_owned()).collect()
    }

    #[tokio::test]
    async fn concurrent_calls_share_batches() {
        let counting =
            Arc::new(Counting { inner: InMemoryStore::new(), batches: Mutex::new(Vec::new()) });
        let store = AsyncBatchedStore::new(counting.clone()).unwrap();
        let (a_ns, bad_ns) = (ns(&["a"]), ns(&["a.b"]));
        let (search, list) = (SearchQuery::new(["a"]), ListNamespacesOp::new());
        store.put(&a_ns, "k", json!({"v": 1})).await.unwrap();
        let (a, b, c, d) = tokio::join!(
            store.get(&a_ns, "k"),
            store.get(&a_ns, "k"),
            store.search_with(&search),
            store.list_namespaces(&list),
        );
        assert_eq!(a.unwrap().unwrap().value, json!({"v": 1}));
        assert_eq!(b.unwrap().unwrap().value, json!({"v": 1}));
        assert_eq!(c.unwrap().len(), 1);
        assert_eq!(d.unwrap(), [ns(&["a"])]);
        // The first put ran alone; the four reads were one batch of three ops.
        assert_eq!(*counting.batches.lock().unwrap(), [1, 3]);

        let (x, y) = tokio::join!(
            store.put(&a_ns, "k", json!({"v": 2})),
            store.put(&a_ns, "k", json!({"v": 3})),
        );
        x.unwrap();
        y.unwrap();
        assert_eq!(store.get(&a_ns, "k").await.unwrap().unwrap().value, json!({"v": 3}));
        store.delete(&a_ns, "k").await.unwrap();
        assert!(store.get(&a_ns, "k").await.unwrap().is_none());

        let (ok, failed) = tokio::join!(store.get(&a_ns, "x"), store.get(&a_ns, "boom"));
        assert!(ok.unwrap_err().is_retryable());
        assert!(failed.unwrap_err().is_retryable());
        assert!(store.put(&bad_ns, "k", json!({})).await.is_err());
        assert!(store.batch(vec![]).await.unwrap().is_empty());
    }

    #[test]
    fn dedupe_matches_python() {
        let get = Op::Get(GetOp::new(["a"], "k"));
        let put = |v: i64| Op::Put(PutOp::put(["a"], "k", json!({"v": v})));
        let (unique, listen) = dedupe(vec![get.clone(), put(1), get.clone(), put(2)]);
        assert_eq!(unique, [get, put(2)]);
        assert_eq!(listen, [0, 1, 0, 1]);
    }
}
