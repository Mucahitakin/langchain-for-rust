//! Durable checkpoints, long-term memory and node caches in Redis. Python
//! packages `langgraph-checkpoint-redis` (`RedisSaver`, `ShallowRedisSaver`,
//! `RedisStore`, and their async variants) and `langgraph.cache.redis`
//! (`RedisCache`).
//!
//! | Type                 | Python              | Keys                                    |
//! |----------------------|---------------------|-----------------------------------------|
//! | [`RedisSaver`]       | `RedisSaver`        | `checkpoint:*`, `checkpoint_latest:*`, `checkpoint_write:*`, `write_keys_zset:*`, `checkpoint_index:*`, `checkpoint_namespaces:*` |
//! | [`ShallowRedisSaver`]| `ShallowRedisSaver` | `checkpoint:{thread}:{ns}`, `checkpoint_write:*`, `write_registry:*`, `checkpoint_namespaces:*` |
//! | [`RedisStore`]       | `RedisStore`        | `store:*`, `store_vectors:*`            |
//! | [`RedisCache`]       | `RedisCache`        | `langgraph:cache:*`                     |
//!
//! Rust has only async methods, so each type covers Python's sync and async
//! classes. Documents are Redis hashes rather than RedisJSON documents and
//! the bookkeeping uses sorted sets and sets instead of RediSearch indexes,
//! so any Redis 6.2 or later works (Redis Stack is not required). Writes that
//! touch several keys run as Lua scripts and are atomic; the savers and the
//! store therefore need a single Redis server, not a cluster.
//!
//! The savers follow Python's checkpoint model and key names: a checkpoint
//! is stored whole, with its channel values, serialized with a
//! [`Serializer`](langgraph_checkpoint::Serializer) (MessagePack by
//! default), its metadata as JSON, and each write of a task under its own
//! key. Checkpoints are listed newest (largest identifier) first; metadata
//! filters may use any key. Checkpoints and task progress written by
//! earlier versions of this crate are converted when read, see
//! [`RedisSaver`].
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use langchain_core::SecretString;
//! use langgraph_checkpoint::StoreConfig;
//! use langgraph_checkpoint_redis::{RedisCache, RedisSaver, RedisStore};
//!
//! let url = SecretString::new("redis://localhost:6379");
//! let saver = RedisSaver::connect(&url).await?;
//! let store = RedisStore::connect(&url, StoreConfig::default()).await?;
//! let cache = RedisCache::connect(&url).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Identifiers in keys are written as in Python, except that `\` and `:` in
//! them are escaped with `\` so that no two threads share a key; the empty
//! namespace is written `__empty__`, as in Python. Data is not encrypted at
//! rest by this crate; protect the server like the conversations themselves,
//! and use `rediss://` URLs when it is not on the same machine.
//!
//! # Testing
//!
//! The tests that need a server read its URL from `LANGGRAPH_TEST_REDIS_URL`
//! and pass without running when it is unset. `docker-compose.yml` in this
//! crate starts a suitable server.

mod cache;
mod connection;
mod saver;
mod store;

pub use cache::{DEFAULT_CACHE_PREFIX, RedisCache};
pub use redis::aio::ConnectionManager;
pub use saver::{RedisSaver, ShallowRedisSaver};
pub use store::RedisStore;

/// Python's placeholder for an empty identifier in keys
/// (`to_storage_safe_str("")`).
pub const EMPTY_ID_SENTINEL: &str = "__empty__";

/// An identifier as it appears in keys: Python's storage-safe form, with `\`
/// and `:` escaped.
fn safe(id: &str) -> String {
    if id.is_empty() {
        return EMPTY_ID_SENTINEL.to_owned();
    }
    let mut out = String::with_capacity(id.len());
    for c in id.chars() {
        if matches!(c, '\\' | ':') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Reverses [`safe`] for one segment.
fn unsafe_id(segment: &str) -> String {
    if segment == EMPTY_ID_SENTINEL {
        return String::new();
    }
    let mut out = String::with_capacity(segment.len());
    let mut chars = segment.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(next) = chars.next() {
                out.push(next);
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Splits `text` at its first `:` that is not escaped.
fn split_safe(text: &str) -> Option<(&str, &str)> {
    let mut escaped = false;
    for (i, c) in text.char_indices() {
        match c {
            _ if escaped => escaped = false,
            '\\' => escaped = true,
            ':' => return Some((&text[..i], &text[i + 1..])),
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_escaped_and_split() {
        assert_eq!(safe(""), "__empty__");
        assert_eq!(safe(r"a:b\c"), r"a\:b\\c");
        assert_eq!(unsafe_id(&safe(r"a:b\c")), r"a:b\c");
        assert_eq!(unsafe_id("__empty__"), "");
        let joined = format!("{}:{}", safe("x:y"), safe("k:"));
        assert_eq!(split_safe(&joined), Some((r"x\:y", r"k\:")));
        assert_eq!(split_safe(r"a\:b"), None);
    }
}
