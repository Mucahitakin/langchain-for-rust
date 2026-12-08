//! The server named by `LANGGRAPH_TEST_REDIS_URL`, and unique key prefixes.

#![allow(clippy::unwrap_used, dead_code)]

use std::sync::atomic::{AtomicU32, Ordering};

use langchain_core::SecretString;

/// Names the test server.
pub const URL_VAR: &str = "LANGGRAPH_TEST_REDIS_URL";

/// The URL, or `None` after printing a note when no server is configured.
pub fn url() -> Option<SecretString> {
    let url = std::env::var(URL_VAR).ok().filter(|url| !url.trim().is_empty());
    if url.is_none() {
        eprintln!("skipped: set {URL_VAR} to run the Redis tests");
    }
    url.map(SecretString::new)
}

/// A prefix no other test uses.
pub fn unique(name: &str) -> String {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    format!(
        "lgtest{}-{}-{}-{name}:",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::SeqCst),
        langgraph_checkpoint::now_ms() % 1_000_000
    )
}

/// Deletes every key starting with `prefix` (which has no glob characters).
pub async fn delete_prefixed(url: &SecretString, prefix: &str) {
    let client = redis::Client::open(url.expose().trim()).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    let mut cursor = 0_u64;
    loop {
        let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(format!("{prefix}*"))
            .arg("COUNT")
            .arg(500)
            .query_async(&mut connection)
            .await
            .unwrap();
        if !keys.is_empty() {
            let _: () = redis::cmd("DEL").arg(&keys).query_async(&mut connection).await.unwrap();
        }
        if next == 0 {
            return;
        }
        cursor = next;
    }
}

/// Every key containing `text`.
pub async fn keys_containing(url: &SecretString, text: &str) -> Vec<String> {
    let client = redis::Client::open(url.expose().trim()).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    let mut found = Vec::new();
    let mut cursor = 0_u64;
    loop {
        let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
            .arg(cursor)
            .arg("MATCH")
            .arg(format!("*{text}*"))
            .arg("COUNT")
            .arg(500)
            .query_async(&mut connection)
            .await
            .unwrap();
        found.extend(keys);
        if next == 0 {
            return found;
        }
        cursor = next;
    }
}
