//! `langchain.document_transformers`: the transformers of
//! `langchain_community.document_transformers` as
//! [`DocumentTransformer`]s, for a
//! [`DocumentCompressorPipeline`](crate::retrievers::document_compressors::DocumentCompressorPipeline).
//!
//! Each type wraps the community one (reachable through `Deref` and
//! `From`): Rust lets this crate implement its trait only for its own types
//! while every text splitter gets it too.

use std::ops::Deref;

use async_trait::async_trait;
use langchain_community::document_transformers as community;
use langchain_core::{Document, Result};

pub use community::BeautifulSoupOptions;

use crate::retrievers::document_compressors::DocumentTransformer;

/// `LongContextReorder`: the most relevant documents at both ends.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongContextReorder(pub community::LongContextReorder);

impl LongContextReorder {
    /// A reorderer.
    pub fn new() -> Self {
        Self::default()
    }
}

impl Deref for LongContextReorder {
    type Target = community::LongContextReorder;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl From<community::LongContextReorder> for LongContextReorder {
    fn from(inner: community::LongContextReorder) -> Self {
        Self(inner)
    }
}

#[async_trait]
impl DocumentTransformer for LongContextReorder {
    async fn transform_documents(&self, documents: Vec<Document>) -> Result<Vec<Document>> {
        Ok(self.0.transform_documents(documents))
    }
}

/// `BeautifulSoupTransformer` with the given arguments of
/// `transform_documents` (Python's defaults unless set). Python's
/// `atransform_documents` raises `NotImplementedError`; here the call does
/// what `transform_documents` does.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BeautifulSoupTransformer {
    /// The community transformer.
    pub inner: community::BeautifulSoupTransformer,
    /// The arguments of each call.
    pub options: BeautifulSoupOptions,
}

impl BeautifulSoupTransformer {
    /// A transformer with Python's default arguments.
    pub fn new() -> Self {
        Self::default()
    }

    /// A transformer called with `options`.
    #[must_use]
    pub fn with_options(mut self, options: BeautifulSoupOptions) -> Self {
        self.options = options;
        self
    }
}

impl Deref for BeautifulSoupTransformer {
    type Target = community::BeautifulSoupTransformer;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl From<community::BeautifulSoupTransformer> for BeautifulSoupTransformer {
    fn from(inner: community::BeautifulSoupTransformer) -> Self {
        Self { inner, options: BeautifulSoupOptions::default() }
    }
}

#[async_trait]
impl DocumentTransformer for BeautifulSoupTransformer {
    async fn transform_documents(&self, documents: Vec<Document>) -> Result<Vec<Document>> {
        Ok(self.inner.transform_documents_with(documents, &self.options))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn transform_through_the_trait() {
        let documents: Vec<Document> = (0..5).map(|i| Document::new(i.to_string())).collect();
        let reordered =
            DocumentTransformer::transform_documents(&LongContextReorder::new(), documents)
                .await
                .unwrap();
        let order: Vec<&str> = reordered.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(order, ["0", "2", "4", "3", "1"]);

        let html = vec![Document::new("<div><p>a</p><script>x</script><span>b</span></div>")];
        let cleaned =
            DocumentTransformer::transform_documents(&BeautifulSoupTransformer::new(), html)
                .await
                .unwrap();
        assert_eq!(cleaned[0].page_content, "a b");
        let options =
            BeautifulSoupOptions { tags_to_extract: vec!["span".into()], ..Default::default() };
        let html = vec![Document::new("<div><p>a</p><span>b</span></div>")];
        let only_span = BeautifulSoupTransformer::new().with_options(options);
        assert_eq!(
            DocumentTransformer::transform_documents(&only_span, html).await.unwrap()[0]
                .page_content,
            "b"
        );
    }
}
