//! Qdrant vector store.
//!
//! [`QdrantVectorStore`] talks to one collection through Qdrant's REST API:
//! a local server (`http://localhost:6333`), a self-hosted cluster or Qdrant
//! Cloud (`https://xyz.cloud.qdrant.io:6333` with an API key).
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_core::VectorStore;
//! use langchain_core::testing::HashEmbeddings;
//! use langchain_qdrant::{Distance, QdrantFilter, QdrantVectorStore};
//!
//! let store = QdrantVectorStore::new("http://localhost:6333", "docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_distance(Distance::Cosine)
//!     .with_filter(QdrantFilter::new().eq("lang", "en"));
//! store.add_documents(vec![langchain_core::Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Each point's payload holds the document text under `page_content` and
//! its metadata under `metadata` (both keys configurable), as in
//! langchain-qdrant, so payload filters address metadata as
//! `metadata.<key>`. Found documents carry `_id` and `_collection_name` in
//! their metadata, as Python's `_document_from_point` adds them.
//!
//! [`RetrievalMode`] selects dense, sparse ([`SparseEmbeddings`]) or hybrid
//! (reciprocal rank fusion) search, as langchain-qdrant's `retrieval_mode`.

mod filter;
mod store;
mod translator;

pub use filter::QdrantFilter;
pub use langchain_http::HttpConfig;
pub use store::{
    DEFAULT_SPARSE_VECTOR_NAME, Distance, QdrantVectorStore, RetrievalMode, SparseEmbeddings,
    SparseVector,
};
pub use translator::QdrantTranslator;

/// Environment variable read by [`QdrantVectorStore::from_env`] for the URL.
pub const URL_VARIABLE: &str = "QDRANT_URL";

/// Environment variable read by [`QdrantVectorStore::from_env`] for the
/// optional API key.
pub const API_KEY_VARIABLE: &str = "QDRANT_API_KEY";

/// Payload key that holds the document text by default.
pub const DEFAULT_CONTENT_KEY: &str = "page_content";

/// Payload key that holds the document metadata by default.
pub const DEFAULT_METADATA_KEY: &str = "metadata";
