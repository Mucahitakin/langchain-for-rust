//! Retrieving broadly, then keeping what a compressor judges relevant.

use std::sync::Arc;

use async_trait::async_trait;

use super::Retriever;
use crate::documents::DocumentCompressor;
use crate::{Document, Result};

/// Asks a base [`Retriever`] for documents and passes them through a
/// [`DocumentCompressor`], typically a reranker.
///
/// The usual pattern is to let the base retriever return many candidates
/// (say 20 from a vector store) and the reranker keep the best few.
#[derive(Clone)]
pub struct ContextualCompressionRetriever {
    base: Arc<dyn Retriever>,
    compressor: Arc<dyn DocumentCompressor>,
}

impl ContextualCompressionRetriever {
    /// Compresses what `base` retrieves with `compressor`.
    pub fn new(base: Arc<dyn Retriever>, compressor: Arc<dyn DocumentCompressor>) -> Self {
        Self { base, compressor }
    }
}

#[async_trait]
impl Retriever for ContextualCompressionRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let documents = self.base.retrieve(query).await?;
        if documents.is_empty() {
            return Ok(documents);
        }
        self.compressor.compress(documents, query).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::json;

    use super::*;
    use crate::documents::{RELEVANCE_SCORE, RerankResult, Reranker};

    struct Fixed(Vec<&'static str>);

    #[async_trait]
    impl Retriever for Fixed {
        async fn retrieve(&self, _query: &str) -> Result<Vec<Document>> {
            Ok(self.0.iter().map(|text| Document::new(*text)).collect())
        }
    }

    /// Scores documents by their length, keeps the top two, and counts calls.
    #[derive(Default)]
    struct LongestFirst {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl Reranker for LongestFirst {
        async fn rerank(&self, _query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let mut ranking: Vec<_> = documents
                .iter()
                .enumerate()
                .map(|(index, text)| RerankResult { index, relevance_score: text.len() as f64 })
                .collect();
            ranking.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            ranking.truncate(2);
            Ok(ranking)
        }
    }

    /// A compressor that is not a reranker: drops documents mentioning "x".
    struct DropX;

    #[async_trait]
    impl DocumentCompressor for DropX {
        async fn compress(&self, documents: Vec<Document>, _query: &str) -> Result<Vec<Document>> {
            Ok(documents.into_iter().filter(|d| !d.page_content.contains('x')).collect())
        }
    }

    #[tokio::test]
    async fn keeps_what_the_compressor_ranks_highest() {
        let reranker = Arc::new(LongestFirst::default());
        let retriever = ContextualCompressionRetriever::new(
            Arc::new(Fixed(vec!["a", "ccc", "bb"])),
            reranker.clone(),
        );
        let found = retriever.retrieve("q").await.unwrap();
        let texts: Vec<_> = found.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["ccc", "bb"]);
        assert_eq!(found[0].metadata[RELEVANCE_SCORE], json!(3.0));

        let empty = ContextualCompressionRetriever::new(Arc::new(Fixed(vec![])), reranker.clone());
        assert!(empty.retrieve("q").await.unwrap().is_empty());
        assert_eq!(reranker.calls.load(Ordering::SeqCst), 1);

        let filtered =
            ContextualCompressionRetriever::new(Arc::new(Fixed(vec!["x1", "y"])), Arc::new(DropX));
        assert_eq!(filtered.retrieve("q").await.unwrap(), vec![Document::new("y")]);
    }
}
