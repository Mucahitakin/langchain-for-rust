//! Okapi BM25 keyword search, in process.

use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Document, Error, Result, Retriever};
use serde_json::{Map, Value};

/// Splits text into terms.
pub type Tokenizer = dyn Fn(&str) -> Vec<String> + Send + Sync;

/// The default tokenizer: lowercases and splits on every character that is
/// not a Unicode letter or digit.
pub fn default_tokenizer(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// A keyword retriever ranking documents with Okapi BM25.
///
/// The index is built once from the documents and kept in memory. A
/// document's score is the sum over query terms (repeats count) of
/// `idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))`, with
/// `idf = ln(1 + (n - df + 0.5) / (df + 0.5))`, which is never negative.
/// Documents sharing no term with the query are not returned, so fewer
/// than `k` may come back. Ties keep the documents' original order.
#[derive(Clone)]
pub struct Bm25Retriever {
    documents: Vec<Document>,
    /// Term to `(document, term frequency)`, documents ascending.
    postings: HashMap<String, Vec<(u32, u32)>>,
    lengths: Vec<u32>,
    average_length: f64,
    tokenizer: Arc<Tokenizer>,
    k: usize,
    k1: f64,
    b: f64,
}

impl fmt::Debug for Bm25Retriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Bm25Retriever")
            .field("documents", &self.documents.len())
            .field("terms", &self.postings.len())
            .field("k", &self.k)
            .field("k1", &self.k1)
            .field("b", &self.b)
            .finish_non_exhaustive()
    }
}

impl Bm25Retriever {
    /// Indexes documents with the [`default_tokenizer`]. Returns the 4 best
    /// with `k1 = 1.5` and `b = 0.75`.
    pub fn from_documents(documents: Vec<Document>) -> Self {
        Self::from_documents_with_tokenizer(documents, Arc::new(default_tokenizer))
    }

    /// Indexes documents, splitting their text and the queries with
    /// `tokenizer`.
    pub fn from_documents_with_tokenizer(
        documents: Vec<Document>,
        tokenizer: Arc<Tokenizer>,
    ) -> Self {
        let mut postings: HashMap<String, Vec<(u32, u32)>> = HashMap::new();
        let mut lengths = Vec::with_capacity(documents.len());
        for (index, document) in documents.iter().enumerate() {
            let terms = tokenizer(&document.page_content);
            lengths.push(u32::try_from(terms.len()).unwrap_or(u32::MAX));
            let mut counts: HashMap<String, u32> = HashMap::new();
            for term in terms {
                *counts.entry(term).or_default() += 1;
            }
            let index = u32::try_from(index).unwrap_or(u32::MAX);
            for (term, count) in counts {
                postings.entry(term).or_default().push((index, count));
            }
        }
        let total: f64 = lengths.iter().map(|&l| f64::from(l)).sum();
        let average_length = if lengths.is_empty() { 0.0 } else { total / lengths.len() as f64 };
        Self { documents, postings, lengths, average_length, tokenizer, k: 4, k1: 1.5, b: 0.75 }
    }

    /// Indexes texts, with optional metadata per text. Fails if `metadatas`
    /// has a different length.
    pub fn from_texts(
        texts: impl IntoIterator<Item = impl Into<String>>,
        metadatas: Option<Vec<Map<String, Value>>>,
    ) -> Result<Self> {
        let mut documents: Vec<Document> = texts.into_iter().map(Document::new).collect();
        if let Some(metadatas) = metadatas {
            if metadatas.len() != documents.len() {
                return Err(Error::InvalidInput(format!(
                    "got {} metadata maps for {} texts",
                    metadatas.len(),
                    documents.len()
                )));
            }
            for (document, metadata) in documents.iter_mut().zip(metadatas) {
                document.metadata = metadata;
            }
        }
        Ok(Self::from_documents(documents))
    }

    /// Returns at most `k` documents.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Sets term-frequency saturation `k1` (finite, at least 0; 1.2 to 2 is
    /// usual) and length normalization `b` (0 to 1).
    pub fn with_params(mut self, k1: f64, b: f64) -> Result<Self> {
        if !k1.is_finite() || k1 < 0.0 || !(0.0..=1.0).contains(&b) {
            return Err(Error::InvalidInput("k1 must be at least 0 and b between 0 and 1".into()));
        }
        self.k1 = k1;
        self.b = b;
        Ok(self)
    }

    /// Number of indexed documents.
    pub fn len(&self) -> usize {
        self.documents.len()
    }

    /// Whether no document is indexed.
    pub fn is_empty(&self) -> bool {
        self.documents.is_empty()
    }

    /// The BM25 score of every document for `query`, in document order.
    pub fn scores(&self, query: &str) -> Vec<f64> {
        let mut scores = vec![0.0; self.documents.len()];
        let n = self.documents.len() as f64;
        for term in (self.tokenizer)(query) {
            let Some(postings) = self.postings.get(&term) else { continue };
            let df = postings.len() as f64;
            let idf = (1.0 + (n - df + 0.5) / (df + 0.5)).ln();
            for &(document, tf) in postings {
                let index = document as usize;
                let (Some(score), Some(&length)) = (scores.get_mut(index), self.lengths.get(index))
                else {
                    continue;
                };
                let tf = f64::from(tf);
                let norm = if self.average_length > 0.0 {
                    1.0 - self.b + self.b * f64::from(length) / self.average_length
                } else {
                    1.0
                };
                *score += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * norm);
            }
        }
        scores
    }

    /// The best `k` documents with their scores, best first.
    pub fn search(&self, query: &str) -> Vec<(Document, f64)> {
        let mut ranked: Vec<(usize, f64)> =
            self.scores(query).into_iter().enumerate().filter(|(_, s)| *s > 0.0).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        ranked
            .into_iter()
            .take(self.k)
            .filter_map(|(index, score)| self.documents.get(index).map(|d| (d.clone(), score)))
            .collect()
    }
}

#[async_trait]
impl Retriever for Bm25Retriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        Ok(self.search(query).into_iter().map(|(document, _)| document).collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn corpus() -> Bm25Retriever {
        Bm25Retriever::from_texts(
            [
                "The cat sat on the mat",
                "Dogs and cats are pets",
                "Rust ownership and borrowing explained",
                "The borrow checker in Rust, the Rust compiler",
            ],
            None,
        )
        .unwrap()
    }

    fn texts(documents: &[Document]) -> Vec<&str> {
        documents.iter().map(|d| d.page_content.as_str()).collect()
    }

    #[tokio::test]
    async fn ranks_by_term_relevance() {
        let retriever = corpus();
        let found = retriever.retrieve("rust compiler").await.unwrap();
        assert_eq!(
            texts(&found),
            [
                "The borrow checker in Rust, the Rust compiler",
                "Rust ownership and borrowing explained"
            ]
        );
        // Case is ignored and unrelated documents are left out.
        assert_eq!(texts(&retriever.retrieve("CAT").await.unwrap()), ["The cat sat on the mat"]);
        assert!(retriever.retrieve("python").await.unwrap().is_empty());
        assert_eq!(retriever.clone().with_k(1).retrieve("rust").await.unwrap().len(), 1);
    }

    #[test]
    fn matches_hand_computed_scores() {
        // Two documents, "a a b" and "b": n = 2, avg length 2.
        let retriever = Bm25Retriever::from_texts(["a a b", "b"], None).unwrap();
        let scores = retriever.scores("a");
        let idf = (1.0f64 + (2.0 - 1.0 + 0.5) / 1.5).ln();
        let expected = idf * 2.0 * 2.5 / (2.0 + 1.5 * (0.25 + 0.75 * 3.0 / 2.0));
        assert!((scores[0] - expected).abs() < 1e-12);
        assert_eq!(scores[1], 0.0);
        // b = 0 ignores length.
        let flat = retriever.with_params(1.5, 0.0).unwrap();
        let b_scores = flat.scores("b");
        assert!((b_scores[0] - b_scores[1]).abs() < 1e-12);
    }

    #[test]
    fn accepts_metadata_tokenizers_and_rejects_bad_input() {
        let with_meta = Bm25Retriever::from_texts(["x"], Some(vec![Map::new()])).unwrap();
        assert_eq!(with_meta.len(), 1);
        assert!(Bm25Retriever::from_texts(["x"], Some(vec![])).is_err());
        assert!(corpus().with_params(-1.0, 0.5).is_err());
        assert!(corpus().with_params(1.0, 1.5).is_err());

        let docs = vec![Document::new("a-b").with_metadata("n", json!(1))];
        let whole_words = Bm25Retriever::from_documents_with_tokenizer(
            docs,
            Arc::new(|text: &str| text.split_whitespace().map(str::to_owned).collect()),
        );
        assert_eq!(whole_words.search("a-b").len(), 1);
        assert!(whole_words.search("a").is_empty());
        assert!(Bm25Retriever::from_documents(Vec::new()).search("a").is_empty());
    }
}
