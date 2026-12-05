//! Narrowing a list of retrieved documents down to those that matter for a
//! query, as rerankers do.

use async_trait::async_trait;

use super::Document;
use crate::{Error, Result};

/// Metadata key under which a [`Reranker`] stores each document's score.
pub const RELEVANCE_SCORE: &str = "relevance_score";

/// Shortens or reorders documents for a query, for example by reranking them
/// with a cross-encoder and keeping the best few.
///
/// Every [`Reranker`] is a compressor; implement this trait directly for
/// anything else, such as a filter or an extractor.
#[async_trait]
pub trait DocumentCompressor: Send + Sync {
    /// Returns the documents to keep for `query`, most relevant first.
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>>;
}

/// Where one document landed in a ranking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RerankResult {
    /// Position of the document in the list that was sent.
    pub index: usize,
    /// How relevant the document is; higher is more relevant. The scale
    /// depends on the provider, usually 0 to 1.
    pub relevance_score: f64,
}

/// Scores texts against a query, as the rerank endpoints of Cohere, Voyage AI
/// and Jina AI do.
///
/// A reranker is also a [`DocumentCompressor`]: it keeps the documents the
/// ranking returns, in its order, with the score in their metadata under
/// [`RELEVANCE_SCORE`]. An empty list is returned without asking the provider.
#[async_trait]
pub trait Reranker: Send + Sync {
    /// Ranks `documents` for `query`, most relevant first. The result may
    /// leave documents out, for example when only the top few were asked for.
    async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>>;
}

#[async_trait]
impl<T: Reranker + ?Sized> DocumentCompressor for T {
    async fn compress(&self, documents: Vec<Document>, query: &str) -> Result<Vec<Document>> {
        if documents.is_empty() {
            return Ok(documents);
        }
        let texts: Vec<&str> = documents.iter().map(|d| d.page_content.as_str()).collect();
        let ranking = self.rerank(query, &texts).await?;
        apply_ranking(documents, &ranking)
    }
}

/// Picks the ranked documents in ranking order and stores each score in the
/// metadata under [`RELEVANCE_SCORE`]. An index that is out of range or
/// repeated is an [`Error::Parse`], since the provider's reply is then wrong.
pub fn apply_ranking(documents: Vec<Document>, ranking: &[RerankResult]) -> Result<Vec<Document>> {
    let mut slots: Vec<Option<Document>> = documents.into_iter().map(Some).collect();
    ranking
        .iter()
        .map(|result| {
            let document = slots.get_mut(result.index).and_then(Option::take).ok_or_else(|| {
                Error::Parse(format!(
                    "the ranking names document {} twice or out of range",
                    result.index
                ))
            })?;
            Ok(document.with_metadata(RELEVANCE_SCORE, result.relevance_score))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    /// Ranks by how often the query occurs, keeping texts that contain it.
    struct CountingReranker;

    #[async_trait]
    impl Reranker for CountingReranker {
        async fn rerank(&self, query: &str, documents: &[&str]) -> Result<Vec<RerankResult>> {
            assert!(!documents.is_empty());
            let mut ranking: Vec<_> = documents
                .iter()
                .enumerate()
                .map(|(index, text)| RerankResult {
                    index,
                    relevance_score: text.matches(query).count() as f64,
                })
                .filter(|r| r.relevance_score > 0.0)
                .collect();
            ranking.sort_by(|a, b| b.relevance_score.total_cmp(&a.relevance_score));
            Ok(ranking)
        }
    }

    #[tokio::test]
    async fn rerankers_reorder_and_score_documents() {
        let documents = vec![
            Document::new("cat").with_id("1"),
            Document::new("dog dog").with_metadata("source", "b"),
            Document::new("dog"),
        ];
        let kept = CountingReranker.compress(documents, "dog").await.unwrap();
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].page_content, "dog dog");
        assert_eq!(kept[0].metadata["source"], json!("b"));
        assert_eq!(kept[0].metadata[RELEVANCE_SCORE], json!(2.0));
        assert_eq!(kept[1].metadata[RELEVANCE_SCORE], json!(1.0));
        assert!(CountingReranker.compress(Vec::new(), "dog").await.unwrap().is_empty());
    }

    #[test]
    fn a_wrong_ranking_is_an_error() {
        let docs = || vec![Document::new("a"), Document::new("b")];
        let at = |index| RerankResult { index, relevance_score: 0.5 };
        assert!(apply_ranking(docs(), &[at(2)]).is_err());
        assert!(apply_ranking(docs(), &[at(1), at(1)]).is_err());
        let kept = apply_ranking(docs(), &[at(1)]).unwrap();
        assert_eq!(kept[0].page_content, "b");
    }
}
