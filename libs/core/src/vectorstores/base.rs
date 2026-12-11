//! Vector store interface.

use async_trait::async_trait;

use super::utils::{cosine_similarity, maximal_marginal_relevance};
use serde_json::{Map, Value};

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

    /// Embeds and stores texts, LangChain's `add_texts`: each text becomes
    /// a document with the metadata and id at its position. As in Python,
    /// non-empty `metadatas` must have one entry per text, empty
    /// `metadatas` and `ids` count as none, and texts are paired with ids
    /// as `zip` pairs them: texts past the last id are not added.
    async fn add_texts(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
    ) -> Result<Vec<String>> {
        let metadatas = metadatas.filter(|m| !m.is_empty());
        if let Some(metadatas) = &metadatas
            && metadatas.len() != texts.len()
        {
            return Err(Error::InvalidInput(format!(
                "The number of metadatas must match the number of texts.Got {} metadatas and {} \
                 texts.",
                metadatas.len(),
                texts.len()
            )));
        }
        let ids = ids.filter(|i| !i.is_empty());
        let count = ids.as_ref().map_or(texts.len(), |ids| ids.len().min(texts.len()));
        let mut metadatas = metadatas.map(Vec::into_iter);
        let mut ids = ids.map(Vec::into_iter);
        let documents = texts
            .into_iter()
            .take(count)
            .map(|text| Document {
                id: ids.as_mut().and_then(Iterator::next),
                page_content: text,
                metadata: metadatas.as_mut().and_then(Iterator::next).unwrap_or_default(),
            })
            .collect();
        self.add_documents(documents).await
    }

    /// The stored documents with these identifiers, LangChain's
    /// `get_by_ids`. Unknown identifiers are skipped, and the order of the
    /// result may differ from that of `ids`. The default fails, as
    /// Python's `NotImplementedError` for stores without it.
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let _ = ids;
        Err(Error::Config("this vector store does not yet support get_by_ids".into()))
    }

    /// Returns at most `k` documents closest to `embedding`, best first,
    /// LangChain's `similarity_search_by_vector`. The default fails.
    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let _ = (embedding, k, filter);
        Err(Error::Config("this vector store does not support search by vector".into()))
    }

    /// Like [`similarity_search`](Self::similarity_search), with the
    /// store's own filter for this query only, as Python's
    /// `similarity_search(query, k, filter=...)` passes it on: a Qdrant
    /// `Filter`, a Pinecone metadata filter, a Weaviate `where` filter, a
    /// MongoDB MQL filter, ... as JSON. Each store documents the form it
    /// takes. The default fails for stores without native filters.
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        let _ = (query, k, filter);
        Err(Error::Config("this vector store does not take native filters".into()))
    }

    /// The relevance score in `[0, 1]` of a [`ScoredDocument::score`],
    /// LangChain's `_select_relevance_score_fn`. The default keeps the
    /// score, which suits stores that report a similarity in `[0, 1]`.
    fn relevance_score(&self, score: f32) -> f32 {
        score
    }

    /// Documents with relevance scores in `[0, 1]` (see
    /// [`relevance_score`](Self::relevance_score)), LangChain's
    /// `similarity_search_with_relevance_scores`: with a
    /// `score_threshold`, only those scoring at least that much. (LangChain
    /// also warns about scores outside `[0, 1]` and empty results; core
    /// does not log.)
    async fn similarity_search_with_relevance_scores(
        &self,
        query: &str,
        k: usize,
        score_threshold: Option<f32>,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.similarity_search(query, k, filter).await?;
        let mut out: Vec<ScoredDocument> = hits
            .into_iter()
            .map(|hit| ScoredDocument { score: self.relevance_score(hit.score), ..hit })
            .collect();
        if let Some(threshold) = score_threshold {
            out.retain(|h| h.score >= threshold);
        }
        Ok(out)
    }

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
