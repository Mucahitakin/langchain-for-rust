//! Finding documents for a query, and offering that to a model as a tool.

mod contextual_compression;
mod ensemble;

pub use contextual_compression::ContextualCompressionRetriever;
pub use ensemble::EnsembleRetriever;

use std::fmt::Write;
use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::tools::{Tool, ToolDefinition};
use crate::vectorstores::{Filter, VectorStore};
use crate::{Document, Error, Result};

/// Returns documents relevant to a query, most relevant first.
#[async_trait]
pub trait Retriever: Send + Sync {
    /// Finds documents for `query`.
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>>;
}

/// How a [`VectorStoreRetriever`] searches.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SearchType {
    /// The `k` closest documents.
    #[default]
    Similarity,
    /// The `k` closest documents that score at least the threshold.
    SimilarityScoreThreshold(f32),
    /// `k` documents picked by maximal marginal relevance among the `fetch_k`
    /// closest; see [`VectorStore::max_marginal_relevance_search`]. Needs a
    /// store that returns its vectors.
    Mmr {
        /// How many candidates to fetch before re-ranking, 20 is typical.
        fetch_k: usize,
        /// 0 for the most diverse results, 1 for the most relevant.
        lambda: f32,
    },
}

/// Searches a [`VectorStore`] by similarity, similarity with a score
/// threshold, or maximal marginal relevance.
#[derive(Clone)]
pub struct VectorStoreRetriever {
    store: Arc<dyn VectorStore>,
    k: usize,
    search_type: SearchType,
    filter: Option<Arc<Filter>>,
}

impl VectorStoreRetriever {
    /// Returns the 4 closest documents.
    pub fn new(store: Arc<dyn VectorStore>) -> Self {
        Self { store, k: 4, search_type: SearchType::Similarity, filter: None }
    }

    /// Returns at most `k` documents.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Sets how to search.
    #[must_use]
    pub fn with_search_type(mut self, search_type: SearchType) -> Self {
        self.search_type = search_type;
        self
    }

    /// Leaves out documents scoring below `threshold`; shorthand for
    /// [`SearchType::SimilarityScoreThreshold`].
    #[must_use]
    pub fn with_score_threshold(self, threshold: f32) -> Self {
        self.with_search_type(SearchType::SimilarityScoreThreshold(threshold))
    }

    /// Picks documents by maximal marginal relevance; shorthand for
    /// [`SearchType::Mmr`].
    #[must_use]
    pub fn with_mmr(self, fetch_k: usize, lambda: f32) -> Self {
        self.with_search_type(SearchType::Mmr { fetch_k, lambda })
    }

    /// Only considers documents for which `filter` is true.
    #[must_use]
    pub fn with_filter(
        mut self,
        filter: impl Fn(&Document) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.filter = Some(Arc::new(filter));
        self
    }
}

#[async_trait]
impl Retriever for VectorStoreRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let filter = self.filter.as_deref();
        let hits = match self.search_type {
            SearchType::Similarity => self.store.similarity_search(query, self.k, filter).await?,
            SearchType::SimilarityScoreThreshold(min) => self
                .store
                .similarity_search(query, self.k, filter)
                .await?
                .into_iter()
                .filter(|hit| hit.score >= min)
                .collect(),
            SearchType::Mmr { fetch_k, lambda } => {
                self.store
                    .max_marginal_relevance_search(query, self.k, fetch_k, lambda, filter)
                    .await?
            }
        };
        Ok(hits.into_iter().map(|hit| hit.document).collect())
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Query {
    /// What to look for.
    query: String,
}

/// A tool that lets a model search with a [`Retriever`].
///
/// The documents are shown to the model as they are. Text in them can try to
/// steer the model, so only retrieve from sources you trust, or check what the
/// agent does with tools that have effects.
pub struct RetrieverTool {
    definition: ToolDefinition,
    retriever: Arc<dyn Retriever>,
    metadata_keys: Vec<String>,
}

impl RetrieverTool {
    /// Also shows these metadata fields of each document, such as `source`.
    #[must_use]
    pub fn with_metadata<'a>(mut self, keys: impl IntoIterator<Item = &'a str>) -> Self {
        self.metadata_keys = keys.into_iter().map(str::to_owned).collect();
        self
    }
}

/// Creates a tool named `name` that searches with `retriever`. The description
/// tells the model what it can find there.
pub fn create_retriever_tool(
    retriever: Arc<dyn Retriever>,
    name: &str,
    description: &str,
) -> Result<RetrieverTool> {
    Ok(RetrieverTool {
        definition: ToolDefinition::of::<Query>(name, description)?,
        retriever,
        metadata_keys: Vec::new(),
    })
}

#[async_trait]
impl Tool for RetrieverTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value) -> Result<String> {
        let Query { query } = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let documents = self.retriever.retrieve(&query).await?;
        if documents.is_empty() {
            return Ok("nothing was found".into());
        }
        let mut text = String::new();
        for (number, document) in documents.iter().enumerate() {
            let _ = write!(text, "[{}]", number + 1);
            for key in &self.metadata_keys {
                if let Some(value) = document.metadata.get(key) {
                    let value = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
                    let _ = write!(text, " {key}: {value}");
                }
            }
            let _ = writeln!(text);
            let _ = writeln!(text, "{}", document.page_content.trim_end());
            let _ = writeln!(text);
        }
        Ok(text.trim_end().to_owned())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::testing::HashEmbeddings;
    use crate::vectorstores::InMemoryVectorStore;

    async fn store() -> Arc<InMemoryVectorStore> {
        let store = Arc::new(InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(16))));
        let doc = |text: &str, source: &str| {
            let mut document = Document::new(text);
            document.metadata.insert("source".into(), json!(source));
            document
        };
        store
            .add_documents(vec![doc("rust ownership", "a.md"), doc("python lists", "b.md")])
            .await
            .unwrap();
        store
    }

    #[tokio::test]
    async fn retrieves_and_formats_documents() {
        let retriever = VectorStoreRetriever::new(store().await).with_k(1);
        let found = retriever.retrieve("rust ownership").await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].page_content, "rust ownership");

        let tool = create_retriever_tool(Arc::new(retriever), "search_docs", "Searches the docs.")
            .unwrap()
            .with_metadata(["source"]);
        let text = tool.call(json!({"query": "rust ownership"})).await.unwrap();
        assert_eq!(text, "[1] source: a.md\nrust ownership");
        assert!(tool.call(json!({"q": "x"})).await.is_err());
    }

    #[tokio::test]
    async fn threshold_and_filter_narrow_results() {
        let only_b = VectorStoreRetriever::new(store().await)
            .with_filter(|doc| doc.metadata.get("source") == Some(&json!("b.md")));
        let found = only_b.retrieve("rust ownership").await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].page_content, "python lists");

        let strict = VectorStoreRetriever::new(store().await).with_score_threshold(1.1);
        assert!(strict.retrieve("rust ownership").await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn mmr_search_type_uses_the_store() {
        let mmr = VectorStoreRetriever::new(store().await).with_k(2).with_mmr(10, 0.5);
        let found = mmr.retrieve("rust ownership").await.unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].page_content, "rust ownership");
    }
}
