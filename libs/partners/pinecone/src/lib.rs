//! Pinecone vector store.
//!
//! [`PineconeVectorStore`] talks to one index through its data plane REST API
//! (version [`API_VERSION`]). Find the index host in the Pinecone console or
//! in the `host` field of `GET https://api.pinecone.io/indexes/{name}`, or let
//! [`PineconeVectorStore::from_index_name`] look it up.

mod metadata;
mod store;
mod translator;

pub use langchain_http::HttpConfig;
pub use store::{DistanceStrategy, PineconeVectorStore, SparseEmbeddings, SparseValues};
pub use translator::PineconeTranslator;

/// Data plane API version sent in `X-Pinecone-Api-Version`.
pub const API_VERSION: &str = "2026-07";

/// Control plane endpoint used by [`PineconeVectorStore::from_index_name`].
pub const CONTROL_PLANE_URL: &str = "https://api.pinecone.io";

/// Environment variable read by [`PineconeVectorStore::from_env`].
pub const API_KEY_VARIABLE: &str = "PINECONE_API_KEY";

/// Metadata key that holds the document text unless changed with
/// [`PineconeVectorStore::with_text_key`].
pub const DEFAULT_TEXT_KEY: &str = "text";
