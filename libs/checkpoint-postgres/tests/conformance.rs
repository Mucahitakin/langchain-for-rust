//! The PostgreSQL saver must behave like the in-memory one. Runs only when
//! `LANGGRAPH_TEST_POSTGRES_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use common::TestDb;
use langgraph_checkpoint::*;
use langgraph_checkpoint_postgres::PostgresSaver;
use serde_json::json;

include!("../../checkpoint/tests/common/saver_checks.rs");
include!("../../checkpoint/tests/common/maintenance_checks.rs");

#[tokio::test]
async fn copies_deletes_runs_and_prunes() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    check_maintenance(&saver, "pg-").await;
    db.drop_schema().await;
}

#[tokio::test]
async fn savers_agree() {
    check_saver(&InMemorySaver::new(), "").await;
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    saver.setup().await.unwrap(); // idempotent
    check_saver(&saver, "pg-").await;
    db.drop_schema().await;
}

#[tokio::test]
async fn setup_runs_once_when_started_together() {
    let Some(db) = TestDb::new().await else { return };
    let savers: Vec<PostgresSaver> =
        (0..4).map(|_| PostgresSaver::from_pool(db.pool.clone())).collect();
    let results = futures::future::join_all(savers.iter().map(PostgresSaver::setup)).await;
    assert!(results.iter().all(Result::is_ok), "{results:?}");
    let client = db.pool.get().await.unwrap();
    let versions: Vec<i32> = client
        .query("SELECT v FROM checkpoint_migrations ORDER BY v", &[])
        .await
        .unwrap()
        .iter()
        .map(|row| row.get(0))
        .collect();
    assert_eq!(versions, (0..10).collect::<Vec<_>>());
    drop(client);
    db.drop_schema().await;
}

#[tokio::test]
async fn input_is_checked() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let config = CheckpointConfig::new("checks");
    let checkpoint = checkpoint_with(json!({"a": 1}));
    let meta = metadata(Source::Input, -1, "");

    // Oversize keys are refused when writing and find nothing when reading.
    let long = CheckpointConfig::new("x".repeat(256));
    let refused = saver.put(&long, &checkpoint, &meta, &checkpoint.channel_versions).await;
    assert!(matches!(refused, Err(langchain_core::Error::InvalidInput(_))));
    assert!(saver.get_tuple(&long).await.unwrap().is_none());
    assert!(saver.list(Some(&long), &ListOptions::default()).await.unwrap().is_empty());

    // JSONB cannot hold NUL: metadata with it is refused, text channel
    // values with it are stored as blobs instead of inline.
    let mut nul_meta = meta.clone();
    nul_meta.extra.insert("user".into(), json!("a\u{0}b"));
    let refused = saver.put(&config, &checkpoint, &nul_meta, &checkpoint.channel_versions).await;
    assert!(matches!(refused, Err(langchain_core::Error::InvalidInput(_))));
    let text = checkpoint_with(json!({"t": "a\u{0}b"}));
    let saved = saver.put(&config, &text, &meta, &text.channel_versions).await.unwrap();
    assert_eq!(saver.get_tuple(&saved).await.unwrap().unwrap().checkpoint, text);
    let nul_channel = saver.put_writes(&saved, &[("a\u{0}".into(), json!(1))], "t", "").await;
    assert!(matches!(nul_channel, Err(langchain_core::Error::InvalidInput(_))));
    let no_id = saver.put_writes(&config, &[("a".into(), json!(1))], "t", "").await;
    assert!(no_id.is_err());
    db.drop_schema().await;
}

#[tokio::test]
async fn survives_a_new_pool() {
    let Some(db) = TestDb::new().await else { return };
    let config = CheckpointConfig::new("t");
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let checkpoint = checkpoint_with(json!({"a": {"nested": [1, 2]}}));
    let meta = metadata(Source::Input, -1, "");
    let saved = saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
    saver.put_writes(&saved, &[("a".into(), json!(2))], "task", "~p").await.unwrap();
    let again = PostgresSaver::from_pool(db.pool.clone());
    let tuple = again.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint, checkpoint);
    assert_eq!(tuple.metadata, meta);
    assert_eq!(tuple.pending_writes, [("task".into(), "a".into(), json!(2))]);
    db.drop_schema().await;
}
