//! Ranking by similarity and by how recently a document was used.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::{Document, Error, Result, Retriever, VectorStore};
use serde_json::Value;

/// The metadata field with the last time a document was returned.
pub const LAST_ACCESSED_AT: &str = "last_accessed_at";
/// The metadata field with the time a document was added.
pub const CREATED_AT: &str = "created_at";
/// The metadata field with a document's position in the memory stream.
pub const BUFFER_IDX: &str = "buffer_idx";

/// The current time as seconds since the Unix epoch.
pub fn now_timestamp() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Combines similarity with recency: each candidate scores
/// `(1 - decay_rate) ^ hours_since_last_access`, plus the metadata values
/// of `other_score_keys`, plus its similarity to the query.
/// Python's `TimeWeightedVectorStoreRetriever`.
///
/// Candidates are the `k` most recently added documents (scored with
/// `default_salience`, by default none) and the `search_k` (100) closest
/// documents in the vector store. The best `k` (4) are returned, and their
/// `last_accessed_at` is set to now.
///
/// Times are seconds since the Unix epoch, stored as numbers in the
/// metadata (Python stores `datetime` objects, and also reads numbers as
/// timestamps). The documents are kept in memory, as Python's
/// `memory_stream`; the vector store's score stands in for Python's
/// relevance score.
pub struct TimeWeightedVectorStoreRetriever {
    store: Arc<dyn VectorStore>,
    memory_stream: Mutex<Vec<Document>>,
    search_k: usize,
    decay_rate: f64,
    k: usize,
    other_score_keys: Vec<String>,
    default_salience: Option<f64>,
}

impl TimeWeightedVectorStoreRetriever {
    /// Searches `store`, with Python's defaults: decay rate 0.01, `k` 4,
    /// 100 search results.
    pub fn new(store: Arc<dyn VectorStore>) -> Self {
        Self {
            store,
            memory_stream: Mutex::default(),
            search_k: 100,
            decay_rate: 0.01,
            k: 4,
            other_score_keys: Vec::new(),
            default_salience: None,
        }
    }

    /// The exponential decay per hour. Python's `decay_rate`.
    #[must_use]
    pub fn with_decay_rate(mut self, decay_rate: f64) -> Self {
        self.decay_rate = decay_rate;
        self
    }

    /// How many documents to return. Python's `k`; 0 considers every
    /// document of the memory stream, as Python's `[-0:]` slice does.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// How many documents to fetch from the vector store. Python's
    /// `search_kwargs["k"]`.
    #[must_use]
    pub fn with_search_k(mut self, search_k: usize) -> Self {
        self.search_k = search_k;
        self
    }

    /// Metadata fields added to the score, such as `importance`.
    #[must_use]
    pub fn with_other_score_keys<S: Into<String>>(
        mut self,
        keys: impl IntoIterator<Item = S>,
    ) -> Self {
        self.other_score_keys = keys.into_iter().map(Into::into).collect();
        self
    }

    /// The similarity given to recent documents the search did not find.
    #[must_use]
    pub fn with_default_salience(mut self, salience: Option<f64>) -> Self {
        self.default_salience = salience;
        self
    }

    /// The documents added so far, with their current metadata.
    pub fn memory_stream(&self) -> Vec<Document> {
        self.memory_stream.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Adds documents now.
    pub async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        self.add_documents_at(documents, now_timestamp()).await
    }

    /// Adds documents at `current_time` (seconds since the epoch): sets
    /// `last_accessed_at` and `created_at` where missing, and `buffer_idx`.
    /// Python's `add_documents(..., current_time=...)`.
    pub async fn add_documents_at(
        &self,
        documents: Vec<Document>,
        current_time: f64,
    ) -> Result<Vec<String>> {
        let documents = {
            let mut stream = self.memory_stream.lock().unwrap_or_else(PoisonError::into_inner);
            let start = stream.len();
            let documents: Vec<Document> = documents
                .into_iter()
                .enumerate()
                .map(|(i, mut doc)| {
                    doc.metadata.entry(LAST_ACCESSED_AT).or_insert_with(|| current_time.into());
                    doc.metadata.entry(CREATED_AT).or_insert_with(|| current_time.into());
                    doc.metadata.insert(BUFFER_IDX.into(), (start + i).into());
                    doc
                })
                .collect();
            stream.extend(documents.iter().cloned());
            documents
        };
        self.store.add_documents(documents).await
    }

    /// Retrieves as if the current time were `current_time`.
    pub async fn retrieve_at(&self, query: &str, current_time: f64) -> Result<Vec<Document>> {
        let hits = self.store.similarity_search(query, self.search_k, None).await?;
        let mut stream = self.memory_stream.lock().unwrap_or_else(PoisonError::into_inner);
        let start = if self.k == 0 { 0 } else { stream.len().saturating_sub(self.k) };
        // Insertion-ordered map from buffer index to relevance.
        let mut candidates: Vec<(usize, Option<f64>)> = Vec::new();
        for doc in &stream[start..] {
            let index = buffer_index(doc)?;
            upsert(&mut candidates, index, self.default_salience);
        }
        for hit in hits {
            if let Some(value) = hit.document.metadata.get(BUFFER_IDX) {
                let index = index_of(value)?;
                if index >= stream.len() {
                    return Err(Error::InvalidInput("list index out of range".into()));
                }
                upsert(&mut candidates, index, Some(f64::from(hit.score)));
            }
        }
        let mut rescored = Vec::with_capacity(candidates.len());
        for (index, relevance) in candidates {
            let doc = stream
                .get(index)
                .ok_or_else(|| Error::InvalidInput("list index out of range".into()))?;
            rescored.push((index, self.combined_score(doc, relevance, current_time)?));
        }
        rescored.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut result = Vec::new();
        for (index, _) in rescored.into_iter().take(self.k) {
            if let Some(doc) = stream.get_mut(index) {
                doc.metadata.insert(LAST_ACCESSED_AT.into(), current_time.into());
                result.push(doc.clone());
            }
        }
        Ok(result)
    }

    fn combined_score(&self, doc: &Document, relevance: Option<f64>, now: f64) -> Result<f64> {
        let accessed = match doc.metadata.get(LAST_ACCESSED_AT) {
            None => now,
            Some(value) => value.as_f64().ok_or_else(|| {
                Error::InvalidInput(format!("{LAST_ACCESSED_AT} must be a timestamp, got {value}"))
            })?,
        };
        let hours_passed = (now - accessed) / 3600.0;
        let mut score = (1.0 - self.decay_rate).powf(hours_passed);
        for key in &self.other_score_keys {
            if let Some(value) = doc.metadata.get(key) {
                score += value.as_f64().ok_or_else(|| {
                    Error::InvalidInput(format!("score key {key} must be a number, got {value}"))
                })?;
            }
        }
        if let Some(relevance) = relevance {
            score += relevance;
        }
        Ok(score)
    }
}

fn upsert(candidates: &mut Vec<(usize, Option<f64>)>, index: usize, relevance: Option<f64>) {
    match candidates.iter_mut().find(|(i, _)| *i == index) {
        Some(slot) => slot.1 = relevance,
        None => candidates.push((index, relevance)),
    }
}

fn index_of(value: &Value) -> Result<usize> {
    value
        .as_u64()
        .and_then(|i| usize::try_from(i).ok())
        .ok_or_else(|| Error::InvalidInput(format!("{BUFFER_IDX} must be an index, got {value}")))
}

fn buffer_index(doc: &Document) -> Result<usize> {
    doc.metadata
        .get(BUFFER_IDX)
        .ok_or_else(|| Error::InvalidInput(format!("KeyError: '{BUFFER_IDX}'")))
        .and_then(index_of)
}

#[async_trait]
impl Retriever for TimeWeightedVectorStoreRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        self.retrieve_at(query, now_timestamp()).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::InMemoryVectorStore;
    use langchain_core::testing::HashEmbeddings;
    use serde_json::json;

    use super::*;

    fn store() -> Arc<InMemoryVectorStore> {
        Arc::new(InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(32))))
    }

    #[tokio::test]
    async fn adds_bookkeeping_metadata() {
        let retriever = TimeWeightedVectorStoreRetriever::new(store());
        retriever
            .add_documents_at(
                vec![Document::new("a"), Document::new("b").with_metadata(CREATED_AT, 5.0)],
                100.0,
            )
            .await
            .unwrap();
        let stream = retriever.memory_stream();
        assert_eq!(stream[0].metadata[LAST_ACCESSED_AT], json!(100.0));
        assert_eq!(stream[1].metadata[CREATED_AT], json!(5.0));
        assert_eq!(stream[1].metadata[BUFFER_IDX], json!(1));
    }

    #[tokio::test]
    async fn recent_documents_win_and_get_touched() {
        let retriever =
            TimeWeightedVectorStoreRetriever::new(store()).with_k(1).with_decay_rate(0.5);
        retriever.add_documents_at(vec![Document::new("old note")], 0.0).await.unwrap();
        retriever.add_documents_at(vec![Document::new("new note")], 36_000.0).await.unwrap();
        // Ten hours later the old note decays to 0.5^10; the new one is fresh
        // and also matches the query exactly.
        let found = retriever.retrieve_at("new note", 36_000.0).await.unwrap();
        assert_eq!(found[0].page_content, "new note");
        assert_eq!(retriever.memory_stream()[1].metadata[LAST_ACCESSED_AT], json!(36_000.0));
    }

    #[test]
    fn scores_like_python() {
        let retriever =
            TimeWeightedVectorStoreRetriever::new(store()).with_other_score_keys(["importance"]);
        let doc = Document::new("x")
            .with_metadata(LAST_ACCESSED_AT, 0.0)
            .with_metadata("importance", 0.25);
        let score = retriever.combined_score(&doc, Some(0.5), 7200.0).unwrap();
        assert!((score - (0.99f64.powf(2.0) + 0.75)).abs() < 1e-12);
        let fresh = Document::new("y");
        assert!((retriever.combined_score(&fresh, None, 7200.0).unwrap() - 1.0).abs() < 1e-12);
    }
}
