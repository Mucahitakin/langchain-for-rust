//! The semantic cache against the server named by `LANGCHAIN_TEST_REDIS_URL`
//! (Redis 8 or Redis Stack, with search). Skipped when unset.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::SecretString;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::language_models::ChatRequest;
use langchain_core::messages::{AiMessage, Message};
use langchain_core::testing::HashEmbeddings;
use langchain_redis::{RedisSemanticCache, RedisSemanticCacheOptions};

const URL_VAR: &str = "LANGCHAIN_TEST_REDIS_URL";

#[tokio::test]
async fn hits_the_same_prompt_of_the_same_model_only() {
    let Some(url) = std::env::var(URL_VAR).ok() else {
        eprintln!("skipped: set {URL_VAR} to run the Redis tests");
        return;
    };
    let options = RedisSemanticCacheOptions {
        name: Some(format!("lc_semantic_{}", std::process::id())),
        ..Default::default()
    };
    let cache = RedisSemanticCache::connect(
        &SecretString::new(url),
        Arc::new(HashEmbeddings::new(8)),
        options,
    )
    .await
    .unwrap();
    let key = CacheKey::new("m", &ChatRequest::new(vec![Message::human("hi")]));
    let other_model = CacheKey::new("n", &ChatRequest::new(vec![Message::human("hi")]));
    cache.clear().await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap(), None);
    cache.update(&key, &AiMessage::new("hello")).await.unwrap();
    cache.update(&key, &AiMessage::new("hello again")).await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap(), Some(AiMessage::new("hello again")));
    assert_eq!(cache.lookup(&other_model).await.unwrap(), None);
    cache.clear().await.unwrap();
    assert_eq!(cache.lookup(&key).await.unwrap(), None);
}
