//! Rerankers, one module per integration. Each module is behind the feature
//! of the same name.
//!
//! Each type here is a `langchain_core::Reranker`, and so a
//! `DocumentCompressor` to use in a `ContextualCompressionRetriever`.

#[cfg(feature = "jina")]
pub mod jina;
#[cfg(feature = "voyageai")]
pub mod voyageai;

#[cfg(feature = "jina")]
pub use jina::JinaRerank;
#[cfg(feature = "voyageai")]
pub use voyageai::VoyageRerank;
