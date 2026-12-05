//! The history, byte store and cache against the server named by
//! `LANGCHAIN_TEST_REDIS_URL` (any Redis-compatible server). Skipped when
//! unset.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use futures::TryStreamExt;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::stores::KeyValueStore;
use langchain_core::{AiMessage, ChatRequest, Message, SecretString};
use langchain_redis::{RedisByteStore, RedisCache, RedisChatMessageHistory};

const URL_VAR: &str = "LANGCHAIN_TEST_REDIS_URL";

fn url() -> Option<SecretString> {
    let url = std::env::var(URL_VAR).ok();
    if url.is_none() {
        eprintln!("skipped: set {URL_VAR} to run the Redis tests");
    }
    url.map(SecretString::new)
}

fn unique(name: &str) -> String {
    format!("lc_test_{name}_{}_{}", std::process::id(), fastrand::u32(..))
}

#[tokio::test]
async fn history_appends_expires_and_clears() {
    let Some(url) = url() else { return };
    let base = RedisChatMessageHistory::connect(&url, "unused")
        .await
        .unwrap()
        .with_key_prefix(unique("history"))
        .with_ttl(Duration::from_secs(60));
    let history = base.session("a").unwrap();
    let other = base.session("b").unwrap();
    history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
    history.add_message(Message::human("again")).await.unwrap();
    other.add_message(Message::human("other")).await.unwrap();
    let texts: Vec<String> =
        history.get_messages().await.unwrap().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "hello", "again"]);
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    history.clear().await.unwrap();
    other.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    assert!(base.session("").is_err());
}

#[tokio::test]
async fn byte_store_round_trips_and_scans() {
    let Some(url) = url() else { return };
    let store = RedisByteStore::connect(&url)
        .await
        .unwrap()
        .with_namespace(unique("store"))
        .with_ttl(Duration::from_secs(60));
    let pairs: Vec<(String, Vec<u8>)> =
        (0..1200).map(|i| (format!("k*{i}"), vec![u8::try_from(i % 256).unwrap()])).collect();
    store.mset(pairs).await.unwrap();
    store.mset(vec![("other".into(), b"x".to_vec())]).await.unwrap();
    let got = store.mget(&["k*1".into(), "missing".into()]).await.unwrap();
    assert_eq!(got, [Some(vec![1]), None]);
    let keys: Vec<String> =
        store.yield_keys(Some("k*")).await.unwrap().try_collect().await.unwrap();
    let mut keys = keys;
    keys.sort();
    keys.dedup();
    assert_eq!(keys.len(), 1200);
    assert!(keys.iter().all(|k| k.starts_with("k*")));
    let all: Vec<String> = store.yield_keys(None).await.unwrap().try_collect().await.unwrap();
    assert!(all.len() >= 1201);
    store.mdelete(&all).await.unwrap();
    assert_eq!(store.mget(&["other".into()]).await.unwrap(), [None]);
}

#[tokio::test]
async fn cache_stores_and_clears() {
    let Some(url) = url() else { return };
    let cache = RedisCache::connect(&url)
        .await
        .unwrap()
        .with_prefix(unique("cache"))
        .unwrap()
        .with_ttl(Duration::from_secs(60));
    let key = CacheKey::new("model", &ChatRequest::new(vec![Message::human("q")]));
    assert!(cache.lookup(&key).await.unwrap().is_none());
    cache.update(&key, &AiMessage::new("answer")).await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap().unwrap().text(), "answer");
    let other = CacheKey::new("other-model", &ChatRequest::new(vec![Message::human("q")]));
    assert!(cache.lookup(&other).await.unwrap().is_none());
    cache.clear().await.unwrap();
    assert!(cache.lookup(&key).await.unwrap().is_none());
}
