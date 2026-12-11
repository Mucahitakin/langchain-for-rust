//! Redis integrations: a vector store on the Redis Query Engine
//! (RediSearch), a chat message history, a byte store and a model cache.
//!
//! - [`RedisVectorStore`]: documents and vectors, searched by the server.
//! - [`RedisChatMessageHistory`]: the messages of a session in a list, with
//!   an optional TTL.
//! - [`RedisByteStore`]: a `ByteStore` on Redis strings; key listing uses
//!   `SCAN`, never `KEYS`.
//! - [`RedisCache`]: a `ChatCache` for `langchain_core::Cached`, with an
//!   optional TTL.
//! - [`RedisSemanticCache`]: a semantic `ChatCache` on the search module,
//!   langchain-redis's `RedisSemanticCache`.
//!
//! The history, store and cache work with any Redis-compatible server; the
//! vector store needs the search module. Connections use RESP2, TLS through
//! rustls for `rediss://` URLs, and errors never contain the URL or password.
//!
//! [`RedisVectorStore`] keeps one document per key, as a hash or a JSON
//! document, in a search index with a vector field and optional TAG and
//! NUMERIC metadata fields for pre-filtering. It needs Redis 8, Redis Stack
//! or another server with the search module (and the JSON module for
//! [`StorageType::Json`]).
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::sync::Arc;
//! use std::time::Duration;
//! use langchain_core::{Document, VectorStore};
//! use langchain_core::testing::HashEmbeddings;
//! use langchain_redis::{MetadataField, RedisConfig, RedisFilter, RedisVectorStore};
//!
//! let config = RedisConfig::new("docs", 8)
//!     .with_metadata_field(MetadataField::Tag("lang".into()))
//!     .with_ttl(Duration::from_secs(3600));
//! let url = langchain_core::SecretString::from_env("REDIS_URL")?;
//! let store = RedisVectorStore::connect(&url, Arc::new(HashEmbeddings::new(8)), config)
//!     .await?
//!     .with_filter(&RedisFilter::new().tag("lang", "en"))?;
//! store.create_index().await?;
//! store.add_documents(vec![Document::new("hello").with_metadata("lang", "en")]).await?;
//! let hits = store.similarity_search("hello", 4, None).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Values reach Redis as command arguments, and the query vector as a query
//! parameter; tag values inside filters are escaped with [`escape_tag`], and
//! field names are limited to identifiers, so no value can change a query.

mod byte_store;
mod cache;
mod connection;
mod history;
mod query;
mod semantic_cache;
mod store;
mod translator;

pub use byte_store::RedisByteStore;
pub use cache::{DEFAULT_CACHE_PREFIX, RedisCache};
pub use history::{DEFAULT_HISTORY_PREFIX, RedisChatMessageHistory};

pub use query::{RedisFilter, escape_tag};
pub use semantic_cache::{
    DEFAULT_DISTANCE_THRESHOLD, DEFAULT_SEMANTIC_CACHE_NAME, DEFAULT_SEMANTIC_CACHE_PREFIX,
    LLM_STRING_HASH_FIELD, LlmString, RedisSemanticCache, RedisSemanticCacheOptions,
};
pub use store::{
    MetadataField, RedisConfig, RedisDistance, RedisVectorStore, StorageType, VectorAlgorithm,
};
pub use translator::RedisTranslator;
