//! Vector store interface.

use async_trait::async_trait;

use super::utils::{cosine_similarity, maximal_marginal_relevance};
use crate::{Document, Error, Result};

/// A predicate applied before ranking.
pub type Filter = dyn Fn(&Document) -> bool + Send + Sync;

/// A search hit.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredDocument {
    /// The document.
    pub document: Document,
    /// Similarity to the query, higher is closer. Most stores report cosine
    /// similarity; each store documents its own measure.
    pub score: f32,
}

/// A search hit together with the vector stored for it.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredVector {
    /// The document.
    pub document: Document,
    /// Similarity to the query, as in [`ScoredDocument::score`].
    pub score: f32,
    /// The stored embedding. Stores may return it normalized to unit length.
    pub vector: Vec<f32>,
}

/// The candidates of a search, with the query's embedding, as needed by
/// re-ranking methods such as maximal marginal relevance.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct VectorCandidates {
    /// The embedding of the query.
    pub query_vector: Vec<f32>,
    /// The hits, best first.
    pub hits: Vec<ScoredVector>,
}

/// Stores documents and finds similar ones.
#[async_trait]
pub trait VectorStore: Send + Sync {
    /// Embeds and stores documents, returning their identifiers. A document
    /// whose identifier already exists replaces the old one.
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>>;

    /// Removes documents; unknown identifiers are ignored.
    async fn delete(&self, ids: &[String]) -> Result<()>;

    /// Returns at most `k` documents closest to `query`, best first.
    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>>;

    /// Like [`similarity_search`](Self::similarity_search), but also returns
    /// the query's embedding and the stored vector of every hit.
    ///
    /// The default fails with [`Error::Config`]: stores that can return their
    /// vectors override it, which also enables
    /// [`max_marginal_relevance_search`](Self::max_marginal_relevance_search).
    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let _ = (query, k, filter);
        Err(Error::Config("this vector store does not return stored vectors".into()))
    }

    /// Returns at most `k` documents chosen by maximal marginal relevance
    /// among the `fetch_k` closest to `query`: each pick balances similarity
    /// to the query against similarity to the documents already picked.
    ///
    /// `lambda` is between 0 (most diverse) and 1 (most relevant); 0.5 is the
    /// usual choice. Scores are the cosine similarity of each document to the
    /// query. The default implementation uses
    /// [`similarity_search_with_vectors`](Self::similarity_search_with_vectors),
    /// so it fails on stores that do not return vectors.
    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        if !(0.0..=1.0).contains(&lambda) {
            return Err(Error::InvalidInput("lambda must be between 0 and 1".into()));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let candidates = self.similarity_search_with_vectors(query, fetch_k.max(k), filter).await?;
        Ok(mmr_select(candidates, k, lambda))
    }
}

/// Picks `k` of the candidates by maximal marginal relevance; scores become
/// the cosine similarity to the query.
pub(crate) fn mmr_select(
    candidates: VectorCandidates,
    k: usize,
    lambda: f32,
) -> Vec<ScoredDocument> {
    let VectorCandidates { query_vector, hits } = candidates;
    let vectors: Vec<&[f32]> = hits.iter().map(|hit| hit.vector.as_slice()).collect();
    let picked = maximal_marginal_relevance(&query_vector, &vectors, k, lambda);
    let mut slots: Vec<Option<ScoredVector>> = hits.into_iter().map(Some).collect();
    picked
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .map(|hit| ScoredDocument {
            score: cosine_similarity(&query_vector, &hit.vector),
            document: hit.document,
        })
        .collect()
}
