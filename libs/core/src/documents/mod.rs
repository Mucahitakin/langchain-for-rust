//! Text with metadata, and compressors that narrow documents down for a query.

mod compressor;

pub use compressor::{DocumentCompressor, RELEVANCE_SCORE, RerankResult, Reranker, apply_ranking};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A piece of text plus arbitrary JSON metadata.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Document {
    /// Stable identifier; a vector store assigns one if absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// The text.
    pub page_content: String,
    /// Arbitrary metadata, for example the source path.
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

impl Document {
    /// Creates a document without metadata.
    pub fn new(page_content: impl Into<String>) -> Self {
        Self { page_content: page_content.into(), ..Self::default() }
    }

    /// Sets the identifier.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.id = Some(id.into());
        self
    }

    /// Adds one metadata entry.
    #[must_use]
    pub fn with_metadata(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }
}
