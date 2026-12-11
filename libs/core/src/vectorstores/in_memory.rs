//! Exact search over a contiguous buffer.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::sync::{Arc, PoisonError, RwLock};

use async_trait::async_trait;

use super::{Filter, ScoredDocument, ScoredVector, VectorCandidates, VectorStore};
use crate::{Document, Embeddings, Error, Result};

#[derive(Default)]
struct Rows {
    dimension: usize,
    /// Unit vectors, one after another, so a search is a linear scan.
    vectors: Vec<f32>,
    documents: Vec<Document>,
    ids: Vec<String>,
    position: HashMap<String, usize>,
    next_id: u64,
}

/// An exact, in-process vector store using cosine similarity.
pub struct InMemoryVectorStore {
    embeddings: Arc<dyn Embeddings>,
    rows: RwLock<Rows>,
}

impl InMemoryVectorStore {
    /// Creates an empty store. The first vector fixes the dimension.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self { embeddings, rows: RwLock::default() }
    }

    /// Number of stored documents.
    pub fn len(&self) -> usize {
        self.rows.read().unwrap_or_else(PoisonError::into_inner).documents.len()
    }

    /// Whether the store is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Stores documents with vectors computed elsewhere. Nothing is stored if
    /// any vector is invalid.
    pub fn add_vectors(
        &self,
        documents: Vec<Document>,
        mut vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        if documents.len() != vectors.len() {
            return Err(Error::InvalidInput(format!(
                "got {} vectors for {} documents",
                vectors.len(),
                documents.len()
            )));
        }
        vectors.iter_mut().try_for_each(|v| normalize(v))?;

        let mut rows = self.rows.write().unwrap_or_else(PoisonError::into_inner);
        let Some(first) = vectors.first() else { return Ok(Vec::new()) };
        let dimension = if rows.documents.is_empty() { first.len() } else { rows.dimension };
        if let Some(bad) = vectors.iter().find(|v| v.len() != dimension) {
            return Err(dimension_error(dimension, bad.len()));
        }
        rows.dimension = dimension;
        rows.vectors.reserve(dimension * vectors.len());
        Ok(documents.into_iter().zip(vectors).map(|(d, v)| rows.upsert(d, &v)).collect())
    }

    /// Searches with a vector computed elsewhere.
    pub fn search_by_vector(
        &self,
        query: Vec<f32>,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.scan(query, k, filter, |rows, hit| ScoredDocument {
            document: rows.documents[hit.row].clone(),
            score: hit.score,
        })
    }

    /// Searches with a vector computed elsewhere and also returns the stored
    /// vectors, normalized to unit length.
    pub fn search_by_vector_with_vectors(
        &self,
        query: Vec<f32>,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredVector>> {
        self.scan(query, k, filter, |rows, hit| {
            let start = hit.row * rows.dimension;
            ScoredVector {
                document: rows.documents[hit.row].clone(),
                score: hit.score,
                vector: rows.vectors[start..start + rows.dimension].to_vec(),
            }
        })
    }

    /// Finds the `k` best rows and turns each into an output with `emit`.
    fn scan<T>(
        &self,
        mut query: Vec<f32>,
        k: usize,
        filter: Option<&Filter>,
        emit: impl Fn(&Rows, Hit) -> T,
    ) -> Result<Vec<T>> {
        normalize(&mut query)?;
        let rows = self.rows.read().unwrap_or_else(PoisonError::into_inner);
        if rows.documents.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        if query.len() != rows.dimension {
            return Err(dimension_error(rows.dimension, query.len()));
        }

        // Keeps the k best seen so far with the worst of them on top.
        let k = k.min(rows.documents.len());
        let mut best = BinaryHeap::with_capacity(k + 1);
        for (row, vector) in rows.vectors.chunks_exact(rows.dimension).enumerate() {
            if filter.is_some_and(|keep| !keep(&rows.documents[row])) {
                continue;
            }
            let hit = Reverse(Hit { score: dot(&query, vector), row });
            if best.len() < k {
                best.push(hit);
            } else if best.peek().is_some_and(|worst| hit.0 > worst.0) {
                best.pop();
                best.push(hit);
            }
        }
        Ok(best.into_sorted_vec().into_iter().map(|Reverse(hit)| emit(&rows, hit)).collect())
    }
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors)
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let mut rows = self.rows.write().unwrap_or_else(PoisonError::into_inner);
        ids.iter().for_each(|id| rows.remove(id));
        Ok(())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let vector = self.embeddings.embed_query(query).await?;
        self.search_by_vector(vector, k, filter)
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.search_by_vector_with_vectors(query_vector.clone(), k, filter)?;
        Ok(VectorCandidates { query_vector, hits })
    }
    async fn get_by_ids(&self, ids: &[String]) -> Result<Vec<Document>> {
        let rows = self.rows.read().unwrap_or_else(PoisonError::into_inner);
        Ok(ids
            .iter()
            .filter_map(|id| rows.position.get(id).map(|&row| rows.documents[row].clone()))
            .collect())
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        self.search_by_vector(embedding.to_vec(), k, filter)
    }
}

impl Rows {
    fn upsert(&mut self, mut document: Document, vector: &[f32]) -> String {
        let id = document.id.take().unwrap_or_else(|| self.fresh_id());
        document.id = Some(id.clone());
        if let Some(&row) = self.position.get(&id) {
            let start = row * self.dimension;
            self.vectors[start..start + self.dimension].copy_from_slice(vector);
            self.documents[row] = document;
        } else {
            self.position.insert(id.clone(), self.documents.len());
            self.vectors.extend_from_slice(vector);
            self.documents.push(document);
            self.ids.push(id.clone());
        }
        id
    }

    fn fresh_id(&mut self) -> String {
        loop {
            let id = format!("doc-{}", self.next_id);
            self.next_id += 1;
            if !self.position.contains_key(&id) {
                return id;
            }
        }
    }

    /// Moves the last row into the gap, so removal does not shift the buffer.
    fn remove(&mut self, id: &str) {
        let Some(row) = self.position.remove(id) else { return };
        let last = self.documents.len() - 1;
        let d = self.dimension;
        self.vectors.copy_within(last * d.., row * d);
        self.vectors.truncate(last * d);
        self.documents.swap_remove(row);
        self.ids.swap_remove(row);
        if let Some(moved) = self.ids.get(row) {
            self.position.insert(moved.clone(), row);
        }
    }
}

#[derive(PartialEq)]
struct Hit {
    score: f32,
    row: usize,
}

impl Eq for Hit {}

impl PartialOrd for Hit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Hit {
    /// Ties go to the earlier row, so results are deterministic.
    fn cmp(&self, other: &Self) -> Ordering {
        self.score.total_cmp(&other.score).then(other.row.cmp(&self.row))
    }
}

fn dimension_error(expected: usize, got: usize) -> Error {
    Error::InvalidInput(format!("expected a vector of {expected} dimensions, got {got}"))
}

fn normalize(vector: &mut [f32]) -> Result<()> {
    let norm = vector.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    if vector.is_empty() || !norm.is_finite() {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    if norm > 0.0 {
        vector.iter_mut().for_each(|x| *x = (f64::from(*x) / norm) as f32);
    }
    Ok(())
}

/// Dot product with independent lanes so the compiler can vectorize it.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    const LANES: usize = 16;
    let (a_lanes, a_rest) = a.as_chunks::<LANES>();
    let (b_lanes, b_rest) = b.as_chunks::<LANES>();
    let mut sums = [0.0f32; LANES];
    for (x, y) in a_lanes.iter().zip(b_lanes) {
        for i in 0..LANES {
            sums[i] += x[i] * y[i];
        }
    }
    let rest: f32 = a_rest.iter().zip(b_rest).map(|(x, y)| x * y).sum();
    sums.iter().sum::<f32>() + rest
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::HashEmbeddings;

    fn store() -> InMemoryVectorStore {
        InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(8)))
    }

    fn doc(id: &str) -> Document {
        Document::new(id).with_id(id)
    }

    fn ids(hits: &[ScoredDocument]) -> Vec<&str> {
        hits.iter().map(|h| h.document.page_content.as_str()).collect()
    }

    #[test]
    fn matches_a_full_sort() {
        let mut rng = fastrand::Rng::with_seed(7);
        let mut vector = || (0..37).map(|_| rng.f32() - 0.5).collect::<Vec<_>>();
        let vectors: Vec<_> = (0..500).map(|_| vector()).collect();
        let query = vector();
        let store = store();
        let docs = (0..500).map(|i| doc(&i.to_string())).collect();
        store.add_vectors(docs, vectors.clone()).unwrap();

        let mut q = query.clone();
        normalize(&mut q).unwrap();
        let mut expected: Vec<(f32, usize)> = vectors
            .into_iter()
            .enumerate()
            .map(|(i, mut v)| {
                normalize(&mut v).unwrap();
                (dot(&q, &v), i)
            })
            .collect();
        expected.sort_by(|a, b| b.0.total_cmp(&a.0));
        let expected: Vec<String> = expected[..10].iter().map(|(_, i)| i.to_string()).collect();
        assert_eq!(ids(&store.search_by_vector(query, 10, None).unwrap()), expected);
    }

    #[tokio::test]
    async fn upserts_deletes_and_filters() {
        let store = store();
        let axes = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
        store.add_vectors(vec![doc("a"), doc("b"), doc("c")], axes).unwrap();
        let search = |f: Option<&Filter>| store.search_by_vector(vec![1.0, 0.1], 9, f).unwrap();
        assert_eq!(ids(&search(None)), ["a", "c", "b"]);
        assert_eq!(ids(&search(Some(&|d| d.page_content != "a"))), ["c", "b"]);

        store.delete(&["a".into(), "missing".into()]).await.unwrap();
        assert_eq!(ids(&search(None)), ["c", "b"]);
        store.add_vectors(vec![doc("c")], vec![vec![-1.0, 0.0]]).unwrap();
        assert_eq!(ids(&search(None)), ["b", "c"]);
        store.delete(&["b".into(), "c".into()]).await.unwrap();
        assert!(store.is_empty());
    }

    #[tokio::test]
    async fn gets_by_ids_adds_texts_and_thresholds() {
        let store = store();
        let ids = store
            .add_texts(vec!["a".into(), "b".into()], None, Some(vec!["x".into(), "y".into()]))
            .await
            .unwrap();
        assert_eq!(ids, ["x", "y"]);
        let found = store.get_by_ids(&["y".into(), "zz".into()]).await.unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].page_content, "b");
        // As Python: empty metadatas count as none, non-empty ones must
        // match, and texts past the last id are left out (`zip`).
        assert_eq!(store.add_texts(vec!["a".into()], Some(vec![]), None).await.unwrap().len(), 1);
        let error =
            store.add_texts(vec!["a".into()], Some(vec![serde_json::Map::new(); 2]), None).await;
        assert!(error.unwrap_err().to_string().contains("texts.Got 2 metadatas and 1 texts."));
        let short = store.add_texts(vec!["a".into(), "b".into()], None, Some(vec!["z".into()]));
        assert_eq!(short.await.unwrap(), ["z"]);
        let hits = store.similarity_search_with_relevance_scores("a", 2, Some(2.0), None).await;
        assert!(hits.unwrap().is_empty());
    }

    #[tokio::test]
    async fn mmr_skips_near_duplicates() {
        let store = InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(64)));
        store
            .add_documents(vec![
                doc("rust ownership borrow"),
                doc("rust ownership borrow checker"),
                doc("rust cargo crates"),
            ])
            .await
            .unwrap();
        let plain = store.similarity_search("rust ownership", 2, None).await.unwrap();
        assert_eq!(ids(&plain), ["rust ownership borrow", "rust ownership borrow checker"]);
        let diverse =
            store.max_marginal_relevance_search("rust ownership", 2, 3, 0.3, None).await.unwrap();
        assert_eq!(ids(&diverse), ["rust ownership borrow", "rust cargo crates"]);
        assert!(store.max_marginal_relevance_search("x", 2, 3, 1.5, None).await.is_err());

        let found = store.similarity_search_with_vectors("rust", 1, None).await.unwrap();
        assert_eq!(found.hits.len(), 1);
        assert_eq!(found.hits[0].vector.len(), 64);
        assert_eq!(found.query_vector.len(), 64);
    }

    #[test]
    fn rejects_bad_vectors_without_partial_writes() {
        let store = store();
        assert!(
            store.add_vectors(vec![doc("a"), doc("b")], vec![vec![1.0], vec![1.0, 2.0]]).is_err()
        );
        assert!(store.add_vectors(vec![doc("a")], vec![vec![f32::NAN]]).is_err());
        assert!(store.add_vectors(vec![doc("a")], vec![]).is_err());
        assert!(store.is_empty());
    }
}
