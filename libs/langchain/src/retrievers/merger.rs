//! Interleaving what several retrievers find.

use std::sync::Arc;

use async_trait::async_trait;
use futures::future::try_join_all;
use langchain_core::{Document, Result, Retriever};

/// Runs several retrievers concurrently and interleaves their results: the
/// first document of each, then the second of each, and so on. Duplicates
/// are kept. Python's `MergerRetriever` (also known as `LOTR`).
#[derive(Clone)]
pub struct MergerRetriever {
    retrievers: Vec<Arc<dyn Retriever>>,
}

impl MergerRetriever {
    /// Merges `retrievers`, in this order.
    pub fn new(retrievers: Vec<Arc<dyn Retriever>>) -> Self {
        Self { retrievers }
    }
}

#[async_trait]
impl Retriever for MergerRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let results = try_join_all(self.retrievers.iter().map(|r| r.retrieve(query))).await?;
        let longest = results.iter().map(Vec::len).max().unwrap_or(0);
        let mut iters: Vec<_> = results.into_iter().map(Vec::into_iter).collect();
        let mut merged = Vec::new();
        for _ in 0..longest {
            for docs in &mut iters {
                if let Some(doc) = docs.next() {
                    merged.push(doc);
                }
            }
        }
        Ok(merged)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    struct Fixed(Vec<&'static str>);

    #[async_trait]
    impl Retriever for Fixed {
        async fn retrieve(&self, _query: &str) -> Result<Vec<Document>> {
            Ok(self.0.iter().map(|t| Document::new(*t)).collect())
        }
    }

    #[tokio::test]
    async fn interleaves_results() {
        let merger = MergerRetriever::new(vec![
            Arc::new(Fixed(vec!["a1", "a2", "a3"])),
            Arc::new(Fixed(vec!["b1"])),
            Arc::new(Fixed(vec!["c1", "a2"])),
        ]);
        let texts: Vec<_> =
            merger.retrieve("q").await.unwrap().into_iter().map(|d| d.page_content).collect();
        assert_eq!(texts, ["a1", "b1", "c1", "a2", "a2", "a3"]);
        assert!(MergerRetriever::new(vec![]).retrieve("q").await.unwrap().is_empty());
    }
}
