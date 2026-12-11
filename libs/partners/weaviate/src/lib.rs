//! Weaviate vector store, like `@langchain/weaviate`.
//!
//! [`WeaviateVectorStore`] keeps documents in one collection of a Weaviate
//! server (`http://localhost:8080`) or of Weaviate Cloud (with an API key),
//! with vectors computed by your [`Embeddings`](langchain_core::Embeddings).
//! It writes through the REST batch API and searches with GraphQL
//! `nearVector` queries, built with every name checked and every string
//! escaped.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_core::{Document, SecretString, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//! use langchain_weaviate::{WeaviateFilter, WeaviateVectorStore};
//!
//! let key = SecretString::from_env("WEAVIATE_API_KEY")?;
//! let store = WeaviateVectorStore::cloud("https://demo.weaviate.cloud", &key, "Docs", Arc::new(HashEmbeddings::new(8)))?
//!     .with_filter(WeaviateFilter::new().eq("lang", "en"))?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

mod filter;
mod graphql;
mod store;
mod translator;

pub use filter::{WeaviateFilter, WeaviateValue};
pub use langchain_http::HttpConfig;
pub use store::{DEFAULT_HYBRID_ALPHA, WeaviateDistance, WeaviateVectorStore};
pub use translator::WeaviateTranslator;

/// Environment variable read by [`WeaviateVectorStore::from_env`] for the
/// URL.
pub const URL_VARIABLE: &str = "WEAVIATE_URL";

/// Environment variable read by [`WeaviateVectorStore::from_env`] for the
/// optional API key.
pub const API_KEY_VARIABLE: &str = "WEAVIATE_API_KEY";

/// Property that holds the document text by default.
pub const DEFAULT_TEXT_KEY: &str = "text";
