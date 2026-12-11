//! MongoDB Atlas Vector Search, like `@langchain/mongodb`.
//!
//! [`MongoDBAtlasVectorSearch`] stores documents with their embeddings in a
//! MongoDB collection and searches them with the `$vectorSearch`
//! aggregation stage, on Atlas or on MongoDB 8.2+ with search. It uses the
//! official driver, with TLS through rustls.
//!
//! Also: [`MongoDBChatMessageHistory`], the reply caches [`MongoDBCache`] and
//! [`MongoDBAtlasSemanticCache`], and the Atlas Search retrievers
//! [`MongoDBAtlasFullTextSearchRetriever`] and
//! [`MongoDBAtlasHybridSearchRetriever`] (with their pipeline stages in
//! [`retrievers`]). With [`AutoEmbeddings`] the `autoEmbed` index embeds
//! the text on the server ([`MongoDBAtlasVectorSearch::with_auto_embeddings`]).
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

mod cache;
mod connect;
mod embeddings;
mod filter;
mod history;
pub mod retrievers;
mod store;
mod translator;

pub use cache::{LlmString, MongoDBAtlasSemanticCache, MongoDBCache};
pub use embeddings::AutoEmbeddings;
pub use filter::MongoFilter;
pub use history::{
    DEFAULT_COLLECTION_NAME, DEFAULT_DBNAME, DEFAULT_HISTORY_KEY, DEFAULT_SESSION_ID_KEY,
    MongoDBChatMessageHistory, MongoHistoryOptions,
};
/// The BSON types of the driver, for MQL filters and pipeline stages.
pub use mongodb::bson;
pub use retrievers::{MongoDBAtlasFullTextSearchRetriever, MongoDBAtlasHybridSearchRetriever};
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
