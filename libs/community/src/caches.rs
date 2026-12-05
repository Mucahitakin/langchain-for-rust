//! Caches of model replies, one per integration, each behind the feature of
//! the same name. They implement `langchain_core::caches::ChatCache`, for
//! `langchain_core::Cached`.
//!
//! | Feature         | Type                 | Storage                    |
//! |-----------------|----------------------|----------------------------|
//! | `upstash-redis` | `UpstashRedisCache`  | Upstash Redis strings      |
//!
//! The Redis cache is `RedisCache` in `langchain-redis`.

#[cfg(feature = "upstash-redis")]
pub use crate::upstash_redis::UpstashRedisCache;
