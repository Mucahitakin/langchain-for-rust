//! Searching small chunks and returning the larger documents they belong to.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::stores::KeyValueStore;
use langchain_core::{Document, Result, Retriever, VectorStore};
use langchain_text_splitters::TextSplitter;
use serde_json::Value;

/// The metadata field linking a child chunk to its parent by default.
pub const DEFAULT_PARENT_ID_KEY: &str = "doc_id";

/// Embeds small child chunks for precise search, but returns the parent
/// documents they were cut from, which carry more context.
///
/// [`add_documents`](Self::add_documents) optionally splits the documents
/// into parents with a parent splitter, stores each parent in a key-value
/// store (for example an
/// [`EncoderBackedStore`](langchain_core::stores::EncoderBackedStore) over a
/// [`LocalFileStore`](langchain_core::stores::LocalFileStore)), splits each
/// parent into children with the child splitter, and adds the children to
/// the vector store with the parent's id in their metadata.
/// [`retrieve`](Retriever::retrieve) searches the children and returns their
/// parents, in the order of the best child of each, without repeats.
///
/// Re-adding a parent under the same id replaces it in the key-value store,
/// but its old children stay in the vector store; delete them there first
/// if the text changed.
#[derive(Clone)]
pub struct ParentDocumentRetriever {
    vector_store: Arc<dyn VectorStore>,
    doc_store: Arc<dyn KeyValueStore<Document>>,
    child_splitter: Arc<dyn TextSplitter>,
    parent_splitter: Option<Arc<dyn TextSplitter>>,
    id_key: String,
    child_k: usize,
    k: usize,
}

impl ParentDocumentRetriever {
    /// Stores parents in `doc_store` and children, cut by `child_splitter`,
    /// in `vector_store`. Searches 20 children and returns up to 4 parents.
    pub fn new(
        vector_store: Arc<dyn VectorStore>,
        doc_store: Arc<dyn KeyValueStore<Document>>,
        child_splitter: Arc<dyn TextSplitter>,
    ) -> Self {
        Self {
            vector_store,
            doc_store,
            child_splitter,
            parent_splitter: None,
            id_key: DEFAULT_PARENT_ID_KEY.into(),
            child_k: 20,
            k: 4,
        }
    }

    /// Cuts the added documents into parents first, for documents too long
    /// to return whole.
    #[must_use]
    pub fn with_parent_splitter(mut self, splitter: Arc<dyn TextSplitter>) -> Self {
        self.parent_splitter = Some(splitter);
        self
    }

    /// The child metadata field holding the parent id.
    #[must_use]
    pub fn with_id_key(mut self, key: impl Into<String>) -> Self {
        self.id_key = key.into();
        self
    }

    /// How many children to fetch per search.
    #[must_use]
    pub fn with_child_k(mut self, child_k: usize) -> Self {
        self.child_k = child_k;
        self
    }

    /// Returns at most `k` parents.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Splits and stores documents, returning the parent ids. Without a
    /// parent splitter a document keeps its own id if it has one; other
    /// parents get random ids.
    pub async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let parents = match &self.parent_splitter {
            Some(splitter) => splitter.split_documents(&documents)?,
            None => documents,
        };
        let mut stored = Vec::with_capacity(parents.len());
        let mut children = Vec::new();
        for mut parent in parents {
            let id = parent.id.take().unwrap_or_else(random_id);
            parent.id = Some(id.clone());
            for mut child in self.child_splitter.split_documents(std::slice::from_ref(&parent))? {
                child.id = None;
                child.metadata.insert(self.id_key.clone(), Value::String(id.clone()));
                children.push(child);
            }
            stored.push((id, parent));
        }
        let ids: Vec<String> = stored.iter().map(|(id, _)| id.clone()).collect();
        // Parents first: a failure then leaves no child without its parent.
        self.doc_store.mset(stored).await?;
        if !children.is_empty() {
            self.vector_store.add_documents(children).await?;
        }
        Ok(ids)
    }
}

fn random_id() -> String {
    format!("{:032x}", fastrand::u128(..))
}

#[async_trait]
impl Retriever for ParentDocumentRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        if self.k == 0 {
            return Ok(Vec::new());
        }
        let hits = self.vector_store.similarity_search(query, self.child_k.max(1), None).await?;
        let mut seen = HashSet::new();
        let ids: Vec<String> = hits
            .iter()
            .filter_map(|hit| hit.document.metadata.get(&self.id_key)?.as_str())
            .filter(|id| seen.insert(*id))
            .take(self.k)
            .map(str::to_owned)
            .collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        Ok(self.doc_store.mget(&ids).await?.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::stores::{EncoderBackedStore, InMemoryByteStore, InMemoryStore};
    use langchain_core::testing::HashEmbeddings;
    use langchain_core::{Embeddings, InMemoryVectorStore};
    use langchain_text_splitters::{RecursiveCharacterTextSplitter, SplitterConfig};

    use super::*;

    fn splitter(size: usize) -> Arc<dyn TextSplitter> {
        Arc::new(RecursiveCharacterTextSplitter::new(SplitterConfig::new(size, 0).unwrap()))
    }

    fn vector_store() -> Arc<InMemoryVectorStore> {
        let embeddings: Arc<dyn Embeddings> = Arc::new(HashEmbeddings::new(128));
        Arc::new(InMemoryVectorStore::new(embeddings))
    }

    const RUST: &str = "Rust has ownership. The borrow checker enforces it. Cargo builds crates.";
    const PYTHON: &str = "Python has lists. Dictionaries map keys. Pip installs packages.";

    #[tokio::test]
    async fn returns_whole_parents_for_child_hits() {
        let children = vector_store();
        let doc_store = Arc::new(EncoderBackedStore::<_, Document>::new(InMemoryByteStore::new()));
        let retriever = ParentDocumentRetriever::new(children.clone(), doc_store, splitter(30));
        let ids = retriever
            .add_documents(vec![
                Document::new(RUST).with_id("rust").with_metadata("source", "r.md"),
                Document::new(PYTHON),
            ])
            .await
            .unwrap();
        assert_eq!(ids[0], "rust");
        assert_eq!(ids[1].len(), 32);
        assert!(children.len() > 2, "the parents were split into several children");

        let found = retriever.clone().with_k(1).retrieve("borrow checker").await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].page_content, RUST);
        assert_eq!(found[0].id.as_deref(), Some("rust"));
        assert_eq!(found[0].metadata["source"], "r.md");

        // Both parents, each once, even though several children match.
        let both = retriever.retrieve("has").await.unwrap();
        assert_eq!(both.len(), 2);
    }

    #[tokio::test]
    async fn splits_parents_first_when_asked() {
        let children = vector_store();
        let doc_store: Arc<InMemoryStore<Document>> = Arc::new(InMemoryStore::new());
        let retriever = ParentDocumentRetriever::new(children, doc_store.clone(), splitter(20))
            .with_parent_splitter(splitter(40))
            .with_id_key("parent");
        let ids = retriever.add_documents(vec![Document::new(RUST)]).await.unwrap();
        assert!(ids.len() >= 2);
        assert_eq!(doc_store.len(), ids.len());
        let found = retriever.retrieve("Cargo builds crates").await.unwrap();
        assert!(found[0].page_content.contains("Cargo"));
        assert!(found[0].page_content.len() <= 40);
        assert!(retriever.clone().with_k(0).retrieve("Cargo").await.unwrap().is_empty());
    }
}
