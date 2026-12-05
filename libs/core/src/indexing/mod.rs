//! Keeping a vector store in sync with a set of documents.
//!
//! [`index`] writes documents to a [`VectorStore`] and records each one in a
//! [`RecordManager`] under a hash of its content and metadata. Running it
//! again with the same documents writes nothing; changed documents are
//! written anew, and with a [`Cleanup`] mode the versions they replace (or
//! documents no longer present) are deleted.

mod record_manager;

pub use record_manager::{
    InMemoryRecordManager, ListKeysOptions, RecordManager, check_update, system_time_micros,
};

use std::collections::HashSet;
use std::fmt::Write;
use std::sync::Arc;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::vectorstores::VectorStore;
use crate::{Document, Error, Result};

/// What [`index`] deletes besides nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cleanup {
    /// Deletes nothing; old versions of changed documents stay in the store.
    #[default]
    None,
    /// After each batch, deletes the documents of the batch's sources that
    /// were not written or confirmed in this run, such as old versions of
    /// changed documents. Needs a [source id](IndexOptions::with_source_id_key).
    /// Sources absent from the input are left alone.
    Incremental,
    /// After all batches, deletes every recorded document that was not
    /// written or confirmed in this run. Pass the complete document set,
    /// or documents of other sources are deleted.
    Full,
}

/// Finds the source of a document, for incremental cleanup.
pub type SourceIdFn = dyn Fn(&Document) -> Option<String> + Send + Sync;

/// Options of [`index`].
#[derive(Clone)]
pub struct IndexOptions {
    cleanup: Cleanup,
    source_id: Option<Arc<SourceIdFn>>,
    batch_size: usize,
    cleanup_batch_size: usize,
    force_update: bool,
}

impl Default for IndexOptions {
    fn default() -> Self {
        Self {
            cleanup: Cleanup::None,
            source_id: None,
            batch_size: 100,
            cleanup_batch_size: 1000,
            force_update: false,
        }
    }
}

impl IndexOptions {
    /// No cleanup, batches of 100, no source id.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the cleanup mode.
    #[must_use]
    pub fn with_cleanup(mut self, cleanup: Cleanup) -> Self {
        self.cleanup = cleanup;
        self
    }

    /// Reads each document's source from this metadata field. Strings are
    /// used as they are, other values as JSON text; a missing field means no
    /// source.
    #[must_use]
    pub fn with_source_id_key(mut self, key: impl Into<String>) -> Self {
        let key = key.into();
        self.source_id = Some(Arc::new(move |document: &Document| {
            document.metadata.get(&key).map(|value| match value {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            })
        }));
        self
    }

    /// Computes each document's source with a function.
    #[must_use]
    pub fn with_source_id_fn(
        mut self,
        source_id: impl Fn(&Document) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.source_id = Some(Arc::new(source_id));
        self
    }

    /// Writes this many documents at a time (at least 1). Duplicates are
    /// only detected within a batch.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// Deletes this many stale documents at a time in full cleanup (at
    /// least 1).
    #[must_use]
    pub fn with_cleanup_batch_size(mut self, cleanup_batch_size: usize) -> Self {
        self.cleanup_batch_size = cleanup_batch_size.max(1);
        self
    }

    /// Writes documents again even when they are already recorded, for
    /// example after changing the embedding model.
    #[must_use]
    pub fn with_force_update(mut self, force_update: bool) -> Self {
        self.force_update = force_update;
        self
    }
}

/// What [`index`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IndexResult {
    /// Documents written for the first time.
    pub num_added: usize,
    /// Recorded documents written again because of
    /// [`with_force_update`](IndexOptions::with_force_update).
    pub num_updated: usize,
    /// Recorded documents left as they were, including duplicates within a
    /// batch.
    pub num_skipped: usize,
    /// Documents deleted by cleanup.
    pub num_deleted: usize,
}

/// The identifier [`index`] gives a document: the hex SHA-256 of the SHA-256
/// of its text and the SHA-256 of its metadata as canonical JSON (object keys
/// sorted). The document's own `id` is not part of it.
pub fn document_hash(document: &Document) -> String {
    let content = Sha256::digest(document.page_content.as_bytes());
    let mut metadata_json = String::new();
    write_canonical_object(&document.metadata, &mut metadata_json);
    let metadata = Sha256::digest(metadata_json.as_bytes());
    let mut both = Sha256::new();
    both.update(content);
    both.update(metadata);
    hex(&both.finalize())
}

fn hex(bytes: &[u8]) -> String {
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// JSON with object keys sorted at every level, whatever map type
/// `serde_json` was built with.
fn write_canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => write_canonical_object(map, out),
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

fn write_canonical_object(map: &Map<String, Value>, out: &mut String) {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    out.push('{');
    for (index, (key, value)) in entries.into_iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str(&Value::String(key.clone()).to_string());
        out.push(':');
        write_canonical(value, out);
    }
    out.push('}');
}

/// Writes `documents` to `vector_store`, skipping those already recorded in
/// `record_manager`, and deletes stale ones as `options` says.
///
/// Each document is stored under its [`document_hash`], which replaces any
/// `id` it had, so the record manager and the store agree on identifiers.
/// The record manager and the vector store should be used together only:
/// writing to the store by other means is invisible to the record manager.
///
/// Steps, per batch of [`with_batch_size`](IndexOptions::with_batch_size)
/// documents: hash and remove duplicates; skip the recorded ones (unless
/// forced); add the rest to the store; record the whole batch with its
/// sources; for [`Cleanup::Incremental`], delete records of the batch's
/// sources older than the start of this run. After all batches,
/// [`Cleanup::Full`] deletes every record older than the start of the run.
/// If a step fails, running `index` again with the same input completes the
/// work.
pub async fn index(
    documents: impl IntoIterator<Item = Document>,
    record_manager: &dyn RecordManager,
    vector_store: &dyn VectorStore,
    options: &IndexOptions,
) -> Result<IndexResult> {
    if options.cleanup == Cleanup::Incremental && options.source_id.is_none() {
        return Err(Error::InvalidInput("incremental cleanup needs a source id key".into()));
    }
    let index_start = record_manager.get_time().await?;
    let mut result = IndexResult::default();
    let mut documents = documents.into_iter().peekable();

    while documents.peek().is_some() {
        let batch: Vec<Document> = documents.by_ref().take(options.batch_size).collect();
        let batch_len = batch.len();
        let mut seen = HashSet::new();
        let mut hashed: Vec<(String, Document)> = Vec::with_capacity(batch_len);
        for mut document in batch {
            let uid = document_hash(&document);
            if seen.insert(uid.clone()) {
                document.id = Some(uid.clone());
                hashed.push((uid, document));
            }
        }
        result.num_skipped += batch_len - hashed.len();

        let source_ids: Vec<Option<String>> = hashed
            .iter()
            .map(|(_, document)| options.source_id.as_ref().and_then(|f| f(document)))
            .collect();
        if options.cleanup == Cleanup::Incremental && source_ids.iter().any(Option::is_none) {
            return Err(Error::InvalidInput(
                "incremental cleanup needs a source id for every document".into(),
            ));
        }

        let uids: Vec<String> = hashed.iter().map(|(uid, _)| uid.clone()).collect();
        let exists = record_manager.exists(&uids).await?;
        if exists.len() != uids.len() {
            return Err(Error::Parse("the record manager answered for the wrong keys".into()));
        }
        let mut to_write = Vec::new();
        for ((_, document), recorded) in hashed.into_iter().zip(&exists) {
            match (*recorded, options.force_update) {
                (true, false) => result.num_skipped += 1,
                (true, true) => {
                    result.num_updated += 1;
                    to_write.push(document);
                }
                (false, _) => {
                    result.num_added += 1;
                    to_write.push(document);
                }
            }
        }
        if !to_write.is_empty() {
            vector_store.add_documents(to_write).await?;
        }
        record_manager.update(&uids, Some(&source_ids), Some(index_start)).await?;

        if options.cleanup == Cleanup::Incremental {
            let mut groups: Vec<String> = source_ids.into_iter().flatten().collect();
            groups.sort();
            groups.dedup();
            let stale = record_manager
                .list_keys(&ListKeysOptions {
                    before: Some(index_start),
                    group_ids: Some(groups),
                    ..ListKeysOptions::default()
                })
                .await?;
            result.num_deleted += delete(record_manager, vector_store, &stale).await?;
        }
    }

    if options.cleanup == Cleanup::Full {
        loop {
            let stale = record_manager
                .list_keys(&ListKeysOptions {
                    before: Some(index_start),
                    limit: Some(options.cleanup_batch_size),
                    ..ListKeysOptions::default()
                })
                .await?;
            if stale.is_empty() {
                break;
            }
            result.num_deleted += delete(record_manager, vector_store, &stale).await?;
        }
    }
    Ok(result)
}

/// Deletes from the store first, so a failure leaves the records to retry.
async fn delete(
    record_manager: &dyn RecordManager,
    vector_store: &dyn VectorStore,
    keys: &[String],
) -> Result<usize> {
    if keys.is_empty() {
        return Ok(0);
    }
    vector_store.delete(keys).await?;
    record_manager.delete_keys(keys).await?;
    Ok(keys.len())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::testing::HashEmbeddings;
    use crate::vectorstores::InMemoryVectorStore;

    fn doc(text: &str, source: &str) -> Document {
        Document::new(text).with_metadata("source", source)
    }

    fn setup() -> (InMemoryRecordManager, InMemoryVectorStore) {
        (
            InMemoryRecordManager::new("test"),
            InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(16))),
        )
    }

    fn counts(added: usize, updated: usize, skipped: usize, deleted: usize) -> IndexResult {
        IndexResult {
            num_added: added,
            num_updated: updated,
            num_skipped: skipped,
            num_deleted: deleted,
        }
    }

    #[test]
    fn hash_depends_on_text_and_metadata_not_key_order() {
        let a =
            Document::new("x").with_metadata("a", 1).with_metadata("b", json!({"y": 1, "x": 2}));
        let mut b = Document::new("x").with_id("other");
        b.metadata.insert("b".into(), json!({"x": 2, "y": 1}));
        b.metadata.insert("a".into(), json!(1));
        assert_eq!(document_hash(&a), document_hash(&b));
        assert_eq!(document_hash(&a).len(), 64);
        assert_ne!(document_hash(&a), document_hash(&Document::new("x")));
        assert_ne!(document_hash(&Document::new("x")), document_hash(&Document::new("y")));
    }

    #[tokio::test]
    async fn without_cleanup_skips_what_is_recorded() {
        let (records, store) = setup();
        let options = IndexOptions::new();
        let docs = || vec![doc("a", "1"), doc("b", "1"), doc("a", "1")];
        assert_eq!(index(docs(), &records, &store, &options).await.unwrap(), counts(2, 0, 1, 0));
        assert_eq!(index(docs(), &records, &store, &options).await.unwrap(), counts(0, 0, 3, 0));
        let forced = IndexOptions::new().with_force_update(true);
        assert_eq!(index(docs(), &records, &store, &forced).await.unwrap(), counts(0, 2, 1, 0));
        assert_eq!(store.len(), 2);
    }

    #[tokio::test]
    async fn incremental_cleanup_replaces_changed_sources_only() {
        let (records, store) = setup();
        let options = IndexOptions::new()
            .with_cleanup(Cleanup::Incremental)
            .with_source_id_key("source")
            .with_batch_size(2);
        let first = vec![doc("a1", "a"), doc("a2", "a"), doc("b1", "b")];
        assert_eq!(index(first, &records, &store, &options).await.unwrap(), counts(3, 0, 0, 0));
        // Source a changed; source b is not in this run and stays.
        let second = vec![doc("a1", "a"), doc("a3", "a")];
        assert_eq!(index(second, &records, &store, &options).await.unwrap(), counts(1, 0, 1, 1));
        assert_eq!(store.len(), 3);
        let found = store.similarity_search("a2", 3, None).await.unwrap();
        assert!(found.iter().all(|hit| hit.document.page_content != "a2"));

        assert!(index(vec![Document::new("x")], &records, &store, &options).await.is_err());
        let no_key = IndexOptions::new().with_cleanup(Cleanup::Incremental);
        assert!(index(Vec::new(), &records, &store, &no_key).await.is_err());
    }

    #[tokio::test]
    async fn full_cleanup_removes_everything_missing() {
        let (records, store) = setup();
        let options = IndexOptions::new().with_cleanup(Cleanup::Full).with_cleanup_batch_size(1);
        let first = vec![doc("a", "1"), doc("b", "2"), doc("c", "3")];
        assert_eq!(index(first, &records, &store, &options).await.unwrap(), counts(3, 0, 0, 0));
        let second = vec![doc("a", "1"), doc("d", "4")];
        assert_eq!(index(second, &records, &store, &options).await.unwrap(), counts(1, 0, 1, 2));
        assert_eq!(store.len(), 2);
        assert_eq!(records.len(), 2);
        assert_eq!(
            index(Vec::new(), &records, &store, &options).await.unwrap(),
            counts(0, 0, 0, 2)
        );
        assert!(store.is_empty());
    }
}
