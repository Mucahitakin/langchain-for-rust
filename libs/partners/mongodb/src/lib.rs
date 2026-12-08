//! MongoDB Atlas Vector Search, like `@langchain/mongodb`.
//!
//! [`MongoDBAtlasVectorSearch`] stores documents with their embeddings in a
//! MongoDB collection and searches them with the `$vectorSearch`
//! aggregation stage, on Atlas or on MongoDB 8.2+ with search. It uses the
//! official driver, with TLS through rustls.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use langchain_core::{Document, SecretString, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//! use langchain_mongodb::{MongoDBAtlasVectorSearch, MongoFilter, MongoSimilarity};
//!
//! let uri = SecretString::from_env("MONGODB_ATLAS_URI")?;
//! let store = MongoDBAtlasVectorSearch::connect(&uri, "app", "docs", Arc::new(HashEmbeddings::new(8)))
//!     .await?
//!     .with_filter(MongoFilter::new().eq("lang", "en"))?;
//! store.create_vector_search_index(8, MongoSimilarity::Cosine, &["lang"]).await?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```

mod filter;
mod store;
mod translator;

pub use filter::MongoFilter;
/// The BSON types of the driver, for MQL filters and pipeline stages.
pub use mongodb::bson;
pub use store::{MongoDBAtlasVectorSearch, MongoSimilarity, SCORE_FIELD};
pub use translator::MongoDBStructuredQueryTranslator;

/// Environment variable read by [`MongoDBAtlasVectorSearch::from_env`].
pub const URI_VARIABLE: &str = "MONGODB_ATLAS_URI";

/// Name of the vector search index used by default.
pub const DEFAULT_INDEX_NAME: &str = "default";

/// Field that holds the document text by default.
pub const DEFAULT_TEXT_KEY: &str = "text";

/// Field that holds the embedding by default.
pub const DEFAULT_EMBEDDING_KEY: &str = "embedding";
