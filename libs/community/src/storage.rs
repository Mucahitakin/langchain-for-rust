//! Key-value stores, one per integration, each behind the feature of the
//! same name. They implement `langchain_core::stores::ByteStore`.
//!
//! | Feature         | Type                 | Storage                    |
//! |-----------------|----------------------|----------------------------|
//! | `upstash-redis` | `UpstashRedisStore`  | Upstash Redis strings      |
//!
//! The Redis store is `RedisByteStore` in `langchain-redis`.

#[cfg(feature = "upstash-redis")]
pub use crate::upstash_redis::UpstashRedisStore;
