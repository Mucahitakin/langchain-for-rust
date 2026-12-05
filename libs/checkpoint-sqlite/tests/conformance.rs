//! Every saver must behave the same.

#![allow(clippy::unwrap_used)]

use langgraph_checkpoint::*;
use langgraph_checkpoint_sqlite::SqliteSaver;
use serde_json::json;

fn checkpoint(id: &str) -> Checkpoint {
    Checkpoint {
        id: id.into(),
        parent_id: None,
        step: 1,
        source: Source::Loop,
        state: json!({"text": "ğ'; DROP TABLE checkpoints; --"}),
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

    saver.delete_thread(&key.thread_id).await.unwrap();
    assert!(saver.get(&key, None).await.unwrap().is_none());
    assert!(saver.get(&child, None).await.unwrap().is_none());
    assert!(saver.get(&other, None).await.unwrap().is_some());
}

#[tokio::test]
async fn savers_agree() {
    check(&InMemorySaver::new()).await;
    check(&SqliteSaver::in_memory().unwrap()).await;
}

#[tokio::test]
async fn survives_reopening_the_file() {
    let path = std::env::temp_dir().join(format!("langgraph-test-{}.db", std::process::id()));
    let key = ThreadKey::root("t").unwrap();
    let saver = SqliteSaver::open(&path).unwrap();
    saver.put(&key, &checkpoint("1")).await.unwrap();
    drop(saver);
    let saver = SqliteSaver::open(&path).unwrap();
    assert!(saver.get(&key, None).await.unwrap().is_some());
    drop(saver);
    std::fs::remove_file(&path).unwrap();
}
