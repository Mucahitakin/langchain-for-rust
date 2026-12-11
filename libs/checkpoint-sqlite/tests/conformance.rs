//! Every saver and every node cache must behave the same.

#![allow(clippy::unwrap_used)]

use langgraph_checkpoint::*;
use langgraph_checkpoint_sqlite::{SqliteCache, SqliteSaver};

include!("../../checkpoint/tests/common/saver_checks.rs");
include!("../../checkpoint/tests/common/cache_checks.rs");
include!("../../checkpoint/tests/common/maintenance_checks.rs");

#[tokio::test]
async fn copies_deletes_runs_and_prunes() {
    check_maintenance(&SqliteSaver::in_memory().unwrap(), "").await;
}

#[tokio::test]
async fn savers_agree() {
    check_saver(&InMemorySaver::new(), "").await;
    check_saver(&SqliteSaver::in_memory().unwrap(), "").await;
}

#[tokio::test]
async fn survives_reopening_the_file() {
    let path = std::env::temp_dir().join(format!("langgraph-test-{}.db", std::process::id()));
    let config = CheckpointConfig::new("t");
    let saver = SqliteSaver::open(&path).unwrap();
    let checkpoint = checkpoint_with(serde_json::json!({"a": 1}));
    let meta = metadata(Source::Input, -1, "");
    let saved = saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
    saver.put_writes(&saved, &[("a".into(), serde_json::json!(2))], "task", "~p").await.unwrap();
    drop(saver);
    let saver = SqliteSaver::open(&path).unwrap();
    let tuple = saver.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint, checkpoint);
    assert_eq!(tuple.metadata, meta);
    assert_eq!(tuple.pending_writes, [("task".into(), "a".into(), serde_json::json!(2))]);
    drop(saver);
    for suffix in ["", "-wal", "-shm"] {
        let mut file = path.clone().into_os_string();
        file.push(suffix);
        let _ = std::fs::remove_file(file);
    }
}

#[tokio::test]
async fn caches_agree() {
    check_cache(&InMemoryCache::new(), false).await;
    check_cache(&SqliteCache::in_memory().unwrap(), false).await;
}

#[tokio::test]
async fn cache_shares_a_file_and_survives_reopening() {
    use std::collections::HashMap;

    let path = std::env::temp_dir().join(format!("langgraph-cache-{}.db", std::process::id()));
    let saver = SqliteSaver::open(&path).unwrap();
    let cache = SqliteCache::open(&path).unwrap();
    let key = (vec!["n".to_owned()], "k".to_owned());
    cache.set(HashMap::from([(key.clone(), (serde_json::json!({"v": 1}), None))])).await.unwrap();
    drop((saver, cache));
    let cache = SqliteCache::open(&path).unwrap();
    assert_eq!(
        cache.get(std::slice::from_ref(&key)).await.unwrap()[&key],
        serde_json::json!({"v": 1})
    );
    drop(cache);
    for suffix in ["", "-wal", "-shm"] {
        let mut file = path.clone().into_os_string();
        file.push(suffix);
        let _ = std::fs::remove_file(file);
    }
}
