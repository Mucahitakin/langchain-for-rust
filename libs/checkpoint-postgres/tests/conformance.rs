//! The PostgreSQL saver must behave like the in-memory one. Runs only when
//! `LANGGRAPH_TEST_POSTGRES_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use common::TestDb;
use langgraph_checkpoint::*;
use langgraph_checkpoint_postgres::PostgresSaver;
use serde_json::json;

fn checkpoint(id: &str) -> Checkpoint {
    Checkpoint {
        id: id.into(),
        parent_id: None,
        step: 1,
        source: Source::Loop,
        state: json!({"text": "ğ'; DROP TABLE langgraph_checkpoints; --", "n": 1.5, "big": u64::MAX}),
        tasks: vec![Task { id: "t".into(), node: "n".into(), arg: Some(json!(1)) }],
        joins: Default::default(),
        created_at_ms: 1,
    }
}

async fn check(saver: &dyn CheckpointSaver) {
    let key = ThreadKey::root("a' OR '1'='1").unwrap();
    let child = ThreadKey { namespace: "|n".into(), ..key.clone() };
    let other = ThreadKey::root("b").unwrap();
    assert!(saver.get(&key, None).await.unwrap().is_none());
    // Identifiers are deliberately not in alphabetical order.
    for id in ["2", "1"] {
        saver.put(&key, &checkpoint(id)).await.unwrap();
    }
    saver.put(&child, &checkpoint("c")).await.unwrap();
    saver.put(&other, &checkpoint("o")).await.unwrap();

    let progress = TaskProgress { answers: vec![json!("x")], ..Default::default() };
    for value in [&TaskProgress::default(), &progress] {
        saver.put_progress(&key, "2", "t", value).await.unwrap();
    }
    let latest = saver.get(&key, None).await.unwrap().unwrap();
    assert_eq!((latest.checkpoint, latest.progress.len()), (checkpoint("1"), 0));
    assert_eq!(saver.get(&key, Some("2")).await.unwrap().unwrap().progress["t"], progress);
    assert!(saver.get(&key, Some("o")).await.unwrap().is_none());
    let listed = saver.list(&key, 10).await.unwrap();
    assert_eq!(listed.iter().map(|s| s.checkpoint.id.as_str()).collect::<Vec<_>>(), ["1", "2"]);
    assert_eq!(saver.list(&key, 1).await.unwrap().len(), 1);
    assert!(saver.list(&key, 0).await.unwrap().is_empty());

    saver.delete_thread(&key.thread_id).await.unwrap();
    assert!(saver.get(&key, None).await.unwrap().is_none());
    assert!(saver.get(&child, None).await.unwrap().is_none());
    assert!(saver.get(&other, None).await.unwrap().is_some());
}

#[tokio::test]
async fn savers_agree() {
    check(&InMemorySaver::new()).await;
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    saver.setup().await.unwrap(); // idempotent
    check(&saver).await;
    db.drop_schema().await;
}

#[tokio::test]
async fn history_pages_and_limits() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let key = ThreadKey::root("history").unwrap();
    for i in 0..5 {
        saver.put(&key, &checkpoint(&format!("c{i}"))).await.unwrap();
    }
    let ids = |found: Vec<SavedCheckpoint>| {
        found.into_iter().map(|s| s.checkpoint.id).collect::<Vec<_>>()
    };
    assert_eq!(ids(saver.list_before(&key, Some("c3"), 2).await.unwrap()), ["c2", "c1"]);
    assert_eq!(ids(saver.list_before(&key, Some("c1"), 10).await.unwrap()), ["c0"]);
    assert!(saver.list_before(&key, Some("missing"), 10).await.unwrap().is_empty());

    // Duplicate identifiers, oversize keys and NUL are refused.
    assert!(saver.put(&key, &checkpoint("c0")).await.is_err());
    let long = ThreadKey { thread_id: "x".repeat(256), namespace: String::new() };
    assert!(saver.put(&long, &checkpoint("z")).await.is_err());
    assert!(saver.get(&long, None).await.unwrap().is_none());
    let mut nul = checkpoint("nul");
    nul.state = json!("a\u{0}b");
    assert!(matches!(saver.put(&key, &nul).await, Err(langchain_core::Error::InvalidInput(_))));
    db.drop_schema().await;
}

#[tokio::test]
async fn survives_a_new_pool() {
    let Some(db) = TestDb::new().await else { return };
    let key = ThreadKey::root("t").unwrap();
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    saver.put(&key, &checkpoint("1")).await.unwrap();
    let again = PostgresSaver::from_pool(db.pool.clone());
    assert!(again.get(&key, None).await.unwrap().is_some());
    db.drop_schema().await;
}
