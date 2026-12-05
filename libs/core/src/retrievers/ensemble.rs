//! Merging the rankings of several retrievers.

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::try_join_all;

use super::Retriever;
use crate::{Document, Error, Result};

/// Runs several retrievers concurrently and merges their rankings with
/// weighted Reciprocal Rank Fusion.
///
/// A document at rank `r` (counting from 1) in the list of retriever `i`
/// earns `weight_i / (r + c)`; a document's score is the sum over the lists it
/// appears in, and the result is every document found, best score first.
/// Typical use pairs a keyword retriever (BM25) with a vector store
/// retriever.
///
/// Documents are the same when they share the metadata value under the
/// [id key](Self::with_id_key), if one is set; otherwise when they share
/// [`Document::id`], or, for documents without one, their text. The first
/// copy found is kept.
#[derive(Clone)]
pub struct EnsembleRetriever {
    retrievers: Vec<Arc<dyn Retriever>>,
    weights: Vec<f32>,
    c: f32,
    id_key: Option<String>,
}

impl EnsembleRetriever {
    /// Merges `retrievers` with equal weights and `c = 60`.
    pub fn new(retrievers: Vec<Arc<dyn Retriever>>) -> Self {
        let weights = vec![1.0; retrievers.len()];
        Self { retrievers, weights, c: 60.0, id_key: None }
    }

    /// Weighs each retriever's ranking; one finite, non-negative weight per
    /// retriever, in the same order.
    pub fn with_weights(mut self, weights: Vec<f32>) -> Result<Self> {
        if weights.len() != self.retrievers.len() {
            return Err(Error::InvalidInput(format!(
                "got {} weights for {} retrievers",
                weights.len(),
                self.retrievers.len()
            )));
        }
        if weights.iter().any(|w| !w.is_finite() || *w < 0.0) {
            return Err(Error::InvalidInput("weights must be finite and not negative".into()));
        }
        self.weights = weights;
        Ok(self)
    }

    /// Sets the constant added to each rank; larger values flatten the
    /// difference between top and lower ranks. Must be finite and not
    /// negative.
    pub fn with_c(mut self, c: f32) -> Result<Self> {
        if !c.is_finite() || c < 0.0 {
            return Err(Error::InvalidInput("c must be finite and not negative".into()));
        }
        self.c = c;
        Ok(self)
    }

    /// Identifies documents by this metadata field instead of their id or
    /// text.
    #[must_use]
    pub fn with_id_key(mut self, key: impl Into<String>) -> Self {
        self.id_key = Some(key.into());
        self
    }

    fn identity(&self, document: &Document) -> String {
        if let Some(value) = self.id_key.as_ref().and_then(|key| document.metadata.get(key)) {
            return format!("k:{value}");
        }
        match &document.id {
            Some(id) => format!("i:{id}"),
            None => format!("t:{}", document.page_content),
        }
    }

    /// Fuses ranked lists, one per retriever, as [`retrieve`](Retriever::retrieve)
    /// does.
    pub fn fuse(&self, rankings: Vec<Vec<Document>>) -> Vec<Document> {
        let mut position: HashMap<String, usize> = HashMap::new();
        let mut fused: Vec<(Document, f64)> = Vec::new();
        for (ranking, weight) in rankings.into_iter().zip(&self.weights) {
            for (rank, document) in ranking.into_iter().enumerate() {
                let score = f64::from(*weight) / (rank as f64 + 1.0 + f64::from(self.c));
                let identity = self.identity(&document);
                match position.get(&identity) {
                    Some(&at) => fused[at].1 += score,
                    None => {
                        position.insert(identity, fused.len());
                        fused.push((document, score));
                    }
                }
            }
        }
        // Stable, so ties keep the order of first appearance.
        fused.sort_by(|a, b| b.1.total_cmp(&a.1));
        fused.into_iter().map(|(document, _)| document).collect()
    }
}

#[async_trait]
impl Retriever for EnsembleRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let rankings =
            try_join_all(self.retrievers.iter().map(|retriever| retriever.retrieve(query))).await?;
        Ok(self.fuse(rankings))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    struct Fixed(Vec<Document>);

    #[async_trait]
    impl Retriever for Fixed {
        async fn retrieve(&self, _query: &str) -> Result<Vec<Document>> {
            Ok(self.0.clone())
        }
    }

    struct Failing;

    #[async_trait]
    impl Retriever for Failing {
        async fn retrieve(&self, _query: &str) -> Result<Vec<Document>> {
            Err(Error::Tool("down".into()))
        }
    }

    fn fixed(texts: &[&str]) -> Arc<dyn Retriever> {
        Arc::new(Fixed(texts.iter().map(|t| Document::new(*t)).collect()))
    }

    fn texts(documents: &[Document]) -> Vec<&str> {
        documents.iter().map(|d| d.page_content.as_str()).collect()
    }

    #[tokio::test]
    async fn fuses_rankings_and_removes_duplicates() {
        let ensemble = EnsembleRetriever::new(vec![fixed(&["a", "b", "c"]), fixed(&["c", "d"])]);
        // c: 1/63 + 1/61 beats a: 1/61.
        assert_eq!(texts(&ensemble.retrieve("q").await.unwrap()), ["c", "a", "b", "d"]);

        let weighted = EnsembleRetriever::new(vec![fixed(&["a", "b"]), fixed(&["b", "a"])])
            .with_weights(vec![1.0, 3.0])
            .unwrap();
        assert_eq!(texts(&weighted.retrieve("q").await.unwrap()), ["b", "a"]);
    }

    #[tokio::test]
    async fn identifies_documents_by_id_or_key() {
        let by_id = EnsembleRetriever::new(vec![
            Arc::new(Fixed(vec![Document::new("old text").with_id("1")])),
            Arc::new(Fixed(vec![Document::new("new text").with_id("1")])),
        ]);
        assert_eq!(texts(&by_id.retrieve("q").await.unwrap()), ["old text"]);

        let by_key = EnsembleRetriever::new(vec![
            Arc::new(Fixed(vec![Document::new("x").with_metadata("source", "s")])),
            Arc::new(Fixed(vec![Document::new("y").with_metadata("source", "s")])),
        ])
        .with_id_key("source");
        assert_eq!(by_key.retrieve("q").await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn rejects_bad_settings_and_propagates_errors() {
        let two = || EnsembleRetriever::new(vec![fixed(&["a"]), fixed(&["b"])]);
        assert!(two().with_weights(vec![1.0]).is_err());
        assert!(two().with_weights(vec![1.0, -1.0]).is_err());
        assert!(two().with_c(f32::NAN).is_err());
        let failing = EnsembleRetriever::new(vec![fixed(&["a"]), Arc::new(Failing)]);
        assert!(failing.retrieve("q").await.is_err());
        assert!(EnsembleRetriever::new(vec![]).retrieve("q").await.unwrap().is_empty());
    }
}
