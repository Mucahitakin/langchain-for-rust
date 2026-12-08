//! Searching several vectors per document and returning the document.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::retrievers::{SearchType, VectorStoreRetriever};
use langchain_core::stores::KeyValueStore;
use langchain_core::{Document, Result, Retriever, VectorStore};
use serde_json::Value;

/// Searches a vector store of small pieces (chunks, summaries, hypothetical
/// questions) that carry the id of the document they stand for under
/// `id_key`, and returns those documents from a docstore. Python's
/// `MultiVectorRetriever`.
///
/// Ids are collected in the order the pieces were found, without repeats;
/// pieces without the key are skipped, and ids missing from the docstore
/// are left out. Searches return 4 pieces by default (Python's
/// `search_kwargs` default `k`). For a byte store, wrap it in an
/// [`EncoderBackedStore`](langchain_core::stores::EncoderBackedStore).
#[derive(Clone)]
pub struct MultiVectorRetriever {
    vector_store: Arc<dyn VectorStore>,
    doc_store: Arc<dyn KeyValueStore<Document>>,
    id_key: String,
    search_type: SearchType,
    k: usize,
}

impl MultiVectorRetriever {
    /// Searches `vector_store` and returns documents from `doc_store`, linked
    /// by the `doc_id` metadata field.
    pub fn new(
        vector_store: Arc<dyn VectorStore>,
        doc_store: Arc<dyn KeyValueStore<Document>>,
    ) -> Self {
        Self {
            vector_store,
            doc_store,
            id_key: "doc_id".into(),
            search_type: SearchType::Similarity,
            k: 4,
        }
    }

    /// The metadata field holding the document id. Python's `id_key`.
    #[must_use]
    pub fn with_id_key(mut self, key: impl Into<String>) -> Self {
        self.id_key = key.into();
        self
    }

    /// Similarity (the default), similarity with a score threshold, or
    /// maximal marginal relevance. Python's `search_type` with the matching
    /// `search_kwargs` (`score_threshold`, `fetch_k`, `lambda_mult`).
    #[must_use]
    pub fn with_search_type(mut self, search_type: SearchType) -> Self {
        self.search_type = search_type;
        self
    }

    /// How many pieces to search for. Python's `search_kwargs["k"]`.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// The vector store of pieces.
    pub fn vector_store(&self) -> &Arc<dyn VectorStore> {
        &self.vector_store
    }

    /// The docstore of full documents.
    pub fn doc_store(&self) -> &Arc<dyn KeyValueStore<Document>> {
        &self.doc_store
    }
}

fn key_text(value: &Value) -> String {
    value.as_str().map_or_else(|| value.to_string(), str::to_owned)
}

#[async_trait]
impl Retriever for MultiVectorRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let pieces = VectorStoreRetriever::new(self.vector_store.clone())
            .with_k(self.k)
            .with_search_type(self.search_type)
            .retrieve(query)
            .await?;
        let mut ids: Vec<String> = Vec::new();
        for piece in &pieces {
            if let Some(id) = piece.metadata.get(&self.id_key).map(key_text)
                && !ids.contains(&id)
            {
                ids.push(id);
            }
        }
        Ok(self.doc_store.mget(&ids).await?.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::InMemoryVectorStore;
    use langchain_core::stores::InMemoryStore;
    use langchain_core::testing::HashEmbeddings;

    use super::*;

    #[tokio::test]
    async fn returns_parents_of_matching_pieces() {
        let vectors = Arc::new(InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(32))));
        vectors
            .add_documents(vec![
                Document::new("summary of rust").with_metadata("doc_id", "r"),
                Document::new("rust ownership details").with_metadata("doc_id", "r"),
                Document::new("python lists").with_metadata("doc_id", "p"),
                Document::new("orphan"),
            ])
            .await
            .unwrap();
        let docs = Arc::new(InMemoryStore::new());
        docs.mset(vec![("r".into(), Document::new("RUST BOOK"))]).await.unwrap();
        let retriever = MultiVectorRetriever::new(vectors, docs).with_k(4);
        let found = retriever.retrieve("rust ownership details").await.unwrap();
        assert_eq!(found, vec![Document::new("RUST BOOK")]);
    }
}
