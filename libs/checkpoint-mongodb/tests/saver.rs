//! The MongoDB saver must behave like the in-memory one, keep Python's
//! layout and read data of earlier versions. Runs only when
//! `LANGGRAPH_TEST_MONGODB_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::TestDb;
use futures::TryStreamExt;
use langchain_core::{Error, SecretString};
use langgraph_checkpoint::checkpoint::legacy;
use langgraph_checkpoint::*;
use langgraph_checkpoint_mongodb::bson::spec::BinarySubtype;
use langgraph_checkpoint_mongodb::bson::{Binary, Bson, Document, doc};
use langgraph_checkpoint_mongodb::{MongoDBSaver, MongoDBSaverOptions};
use serde_json::json;

include!("../../checkpoint/tests/common/saver_checks.rs");
include!("../../checkpoint/tests/common/maintenance_checks.rs");

#[tokio::test]
async fn copies_deletes_runs_and_prunes() {
    let Some(db) = TestDb::new().await else { return };
    check_maintenance(&saver(&db).await, "").await;
    db.drop_database().await;
}

fn options(db: &TestDb) -> MongoDBSaverOptions {
    MongoDBSaverOptions::default().with_db_name(&db.name)
}

async fn saver(db: &TestDb) -> MongoDBSaver {
    let saver = MongoDBSaver::new(&db.client, options(db));
    saver.setup().await.unwrap();
    saver
}

fn binary(bytes: Vec<u8>) -> Bson {
    Bson::Binary(Binary { subtype: BinarySubtype::Generic, bytes })
}

/// `[type, bytes]` as Python's `dumps_metadata` stores a value.
fn typed(value: serde_json::Value) -> Bson {
    let (kind, bytes) = JsonPlusSerializer.dumps_typed(&value).unwrap();
    Bson::Array(vec![Bson::String(kind), binary(bytes)])
}

fn filter(value: serde_json::Value) -> ListOptions {
    ListOptions { filter: value.as_object().cloned(), ..ListOptions::default() }
}

#[tokio::test]
async fn savers_agree() {
    check_saver(&InMemorySaver::new(), "").await;
    let Some(db) = TestDb::new().await else { return };
    let saver = saver(&db).await;
    saver.setup().await.unwrap(); // idempotent
    check_saver(&saver, "").await;
    let json = MongoDBSaver::new(&db.client, options(&db)).with_serde(Arc::new(JsonSerializer));
    check_saver(&json, "json-").await;
    db.drop_database().await;
}

#[tokio::test]
async fn layout_and_indexes_match_python() {
    let Some(db) = TestDb::new().await else { return };
    let saver = MongoDBSaver::new(&db.client, options(&db).with_ttl(Duration::from_secs(3600)));
    saver.setup().await.unwrap();
    let config = CheckpointConfig {
        checkpoint_ns: Some("sub".into()),
        ..CheckpointConfig::new("t").with_checkpoint_id("parent")
    };
    let checkpoint = checkpoint_with(json!({"a": 1}));
    let mut meta = metadata(Source::Loop, 2, "x");
    meta.extra.insert("nested".into(), json!({"k": [1]}));
    let saved = saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
    let writes = [("a".to_owned(), json!(2)), (INTERRUPT.to_owned(), json!(null))];
    saver.put_writes(&saved, &writes, "task", "~p").await.unwrap();

    let database = db.database();
    let stored = database
        .collection::<Document>("checkpoints")
        .find_one(doc! {"thread_id": "t"})
        .await
        .unwrap()
        .unwrap();
    assert_eq!(stored.get_str("checkpoint_ns").unwrap(), "sub");
    assert_eq!(stored.get_str("checkpoint_id").unwrap(), checkpoint.id);
    assert_eq!(stored.get_str("parent_checkpoint_id").unwrap(), "parent");
    assert_eq!(stored.get_str("type").unwrap(), "msgpack");
    let bytes = stored.get_binary_generic("checkpoint").unwrap();
    let read: Checkpoint =
        serde_json::from_value(JsonPlusSerializer.loads_typed("msgpack", bytes).unwrap()).unwrap();
    assert_eq!(read, checkpoint, "channel values are stored in the checkpoint");
    assert!(stored.get_datetime("created_at").is_ok());
    let stored_meta = stored.get_document("metadata").unwrap();
    assert_eq!(stored_meta.get("source"), Some(&typed(json!("loop"))));
    assert_eq!(stored_meta.get("step"), Some(&typed(json!(2))));
    assert_eq!(stored_meta.get_document("parents").unwrap(), &Document::new());
    assert_eq!(stored_meta.get_document("nested").unwrap(), &doc! {"k": typed(json!([1]))});

    let written: Vec<Document> = database
        .collection::<Document>("checkpoint_writes")
        .find(doc! {"thread_id": "t"})
        .sort(doc! {"idx": 1})
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    assert_eq!(written.len(), 2);
    assert_eq!(written[0].get_i64("idx").unwrap(), -3);
    assert_eq!(written[0].get_str("channel").unwrap(), INTERRUPT);
    assert_eq!(written[0].get_str("type").unwrap(), "null");
    assert_eq!(written[1].get_i64("idx").unwrap(), 0);
    assert_eq!(written[1].get_str("channel").unwrap(), "a");
    for write in &written {
        assert_eq!(write.get_str("checkpoint_ns").unwrap(), "sub");
        assert_eq!(write.get_str("checkpoint_id").unwrap(), checkpoint.id);
        assert_eq!(write.get_str("task_id").unwrap(), "task");
        assert_eq!(write.get_str("task_path").unwrap(), "~p");
        assert!(write.get_binary_generic("value").is_ok());
        assert!(write.get_datetime("created_at").is_ok());
    }

    for collection in ["checkpoints", "checkpoint_writes"] {
        let indexes = database
            .collection::<Document>(collection)
            .list_indexes()
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        let ttl = indexes.iter().find(|i| i.keys == doc! {"created_at": 1}).unwrap();
        assert_eq!(ttl.options.as_ref().unwrap().expire_after, Some(Duration::from_secs(3600)));
        let unique = indexes
            .iter()
            .find(|i| i.keys.get("thread_id").is_some() && i.keys.get("checkpoint_id").is_some())
            .unwrap();
        assert_eq!(unique.options.as_ref().unwrap().unique, Some(true));
    }
    assert!(
        !database.list_collection_names().await.unwrap().contains(&"checkpoint_sequences".into())
    );
    db.drop_database().await;
}

#[tokio::test]
async fn metadata_filters_are_queries() {
    let Some(db) = TestDb::new().await else { return };
    let saver = saver(&db).await;
    let config = CheckpointConfig::new("f");
    let mut ids = Vec::new();
    for (step, user) in [(0, "ann"), (1, "bob"), (2, "ann")] {
        let mut meta = metadata(Source::Loop, step, "");
        meta.extra.insert("user".into(), json!(user));
        meta.extra.insert("nested".into(), json!({"user": user, "n": step}));
        let checkpoint = checkpoint_with(json!({"s": step}));
        saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
        ids.push(checkpoint.id);
    }
    let found = |listed: Vec<CheckpointTuple>| {
        listed.into_iter().map(|t| t.checkpoint.id).collect::<Vec<_>>()
    };
    let anns = saver.list(Some(&config), &filter(json!({"user": "ann"}))).await.unwrap();
    assert_eq!(found(anns), [ids[2].clone(), ids[0].clone()]);
    let nested = filter(json!({"nested": {"user": "bob", "n": 1}}));
    assert_eq!(found(saver.list(Some(&config), &nested).await.unwrap()), [ids[1].clone()]);
    let limited = ListOptions { limit: Some(1), ..filter(json!({"user": "ann"})) };
    assert_eq!(found(saver.list(Some(&config), &limited).await.unwrap()), [ids[2].clone()]);
    let before = ListOptions {
        before: Some(config.clone().with_checkpoint_id(ids[2].clone())),
        ..filter(json!({"user": "ann"}))
    };
    assert_eq!(found(saver.list(Some(&config), &before).await.unwrap()), [ids[0].clone()]);
    // The query Python sends finds the same checkpoints.
    let raw = db
        .database()
        .collection::<Document>("checkpoints")
        .count_documents(
            doc! {"metadata.user": typed(json!("ann")), "metadata.step": typed(json!(2))},
        )
        .await
        .unwrap();
    assert_eq!(raw, 1);
    // Operators cannot be smuggled in.
    let bad = saver.list(Some(&config), &filter(json!({"$where": "1"}))).await;
    assert!(matches!(bad, Err(Error::InvalidInput(_))), "{bad:?}");
    db.drop_database().await;
}

/// A JSON value as the earlier versions stored it: binary JSON.
fn old_json(value: &serde_json::Value) -> Bson {
    binary(serde_json::to_vec(value).unwrap())
}

#[tokio::test]
async fn checkpoints_of_earlier_versions_are_read() {
    let Some(db) = TestDb::new().await else { return };
    let saver = saver(&db).await;
    let database = db.database();
    let (first, second) = ("0193a1b2c3d4-0000000000000001", "0193a1b2c3d5-00000000000000ff");
    let old_first = json!({
        "id": first, "parent_id": null, "step": -1, "source": "input",
        "state": {"n": 0}, "tasks": [{"id": "old-a", "node": "a"}], "joins": {},
        "created_at_ms": 1_734_000_000_000_u64,
    });
    let old_second = json!({
        "id": second, "parent_id": first, "step": 0, "source": "loop",
        "state": {"n": 1}, "tasks": [{"id": "old-b", "node": "b"}], "joins": {},
        "created_at_ms": 1_734_000_000_001_u64,
    });
    let checkpoints = database.collection::<Document>("checkpoints");
    for (seq, (old, parent)) in
        [(&old_first, Bson::Null), (&old_second, Bson::from(first))].into_iter().enumerate()
    {
        checkpoints
            .insert_one(doc! {
                "thread_id": "old", "checkpoint_ns": "",
                "checkpoint_id": old["id"].as_str().unwrap(),
                "parent_checkpoint_id": parent, "type": "json",
                "checkpoint": old_json(old), "seq": i64::try_from(seq).unwrap() + 1,
            })
            .await
            .unwrap();
    }
    let progress = json!({"answers": ["yes"], "interrupts": [], "result": null, "error": null});
    database
        .collection::<Document>("checkpoint_writes")
        .insert_one(doc! {
            "thread_id": "old", "checkpoint_ns": "", "checkpoint_id": second,
            "task_id": "old-b", "idx": 0_i64, "type": "json", "value": old_json(&progress),
        })
        .await
        .unwrap();

    let config = CheckpointConfig::new("old");
    let latest = saver.get_tuple(&config).await.unwrap().unwrap();
    let expected =
        legacy::upgrade(&old_second, &[("old-b".to_owned(), progress.clone())].into(), "").unwrap();
    assert_eq!(latest.config.checkpoint_id.as_deref(), Some(second));
    let mut converted = expected.checkpoint.clone();
    converted.channel_versions = latest.checkpoint.channel_versions.clone();
    assert_eq!(latest.checkpoint, converted);
    assert_eq!(
        converted.channel_versions.keys().collect::<Vec<_>>(),
        expected.checkpoint.channel_versions.keys().collect::<Vec<_>>()
    );
    let again = saver.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(again, latest, "reading twice gives the same checkpoint");
    let n_version = &latest.checkpoint.channel_versions["n"];
    assert!(saver.get_next_version(Some(n_version)) > *n_version);
    assert_eq!(latest.checkpoint.channel_values["n"], json!(1));
    assert_eq!(latest.metadata.source, Some(Source::Loop));
    assert_eq!(latest.metadata.step, Some(0));
    assert_eq!(latest.parent_config, Some(config.clone().with_checkpoint_id(first)));
    let task = &expected.writes[0].task_id;
    assert_eq!(latest.progress()[task].answers, [json!("yes")]);
    assert_eq!(latest.pending_writes.len(), expected.writes.len());

    let listed = saver.list(Some(&config), &ListOptions::default()).await.unwrap();
    let ids: Vec<&str> = listed.iter().map(|t| t.checkpoint.id.as_str()).collect();
    assert_eq!(ids, [second, first]);
    assert!(listed[1].pending_writes.is_empty());
    let loops = saver.list(Some(&config), &filter(json!({"source": "loop"}))).await.unwrap();
    assert_eq!(loops.iter().map(|t| t.checkpoint.id.as_str()).collect::<Vec<_>>(), [second]);
    let inputs = saver.list(Some(&config), &filter(json!({"step": -1}))).await.unwrap();
    assert_eq!(inputs.iter().map(|t| t.checkpoint.id.as_str()).collect::<Vec<_>>(), [first]);

    // Going on from an old checkpoint: new writes join the converted ones,
    // a special write replaces the converted one.
    saver
        .put_writes(&latest.config, &[(RESUME.to_owned(), json!(["again"]))], task, "")
        .await
        .unwrap();
    saver.put_writes(&latest.config, &[("n".to_owned(), json!(5))], "new", "").await.unwrap();
    let resumed = saver.get_tuple(&latest.config).await.unwrap().unwrap();
    assert_eq!(resumed.progress()[task].answers, [json!("again")]);
    assert!(resumed.pending_writes.contains(&("new".into(), "n".into(), json!(5))));

    // New checkpoints sort after old ones.
    let next = checkpoint_with(json!({"n": 2}));
    let meta = metadata(Source::Loop, 1, "");
    saver.put(&latest.config, &next, &meta, &next.channel_versions).await.unwrap();
    let newest = saver.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(newest.checkpoint, next);
    assert_eq!(newest.parent_config, Some(latest.config.clone()));
    assert_eq!(saver.list(Some(&config), &ListOptions::default()).await.unwrap().len(), 3);

    saver.delete_thread("old").await.unwrap();
    assert!(saver.list(Some(&config), &ListOptions::default()).await.unwrap().is_empty());
    let left = database.collection::<Document>("checkpoint_writes").count_documents(doc! {}).await;
    assert_eq!(left.unwrap(), 0);
    db.drop_database().await;
}

#[tokio::test]
async fn connects_with_a_uri() {
    let Ok(url) = std::env::var(common::URL_VAR) else { return };
    if url.trim().is_empty() {
        return;
    }
    let saver = MongoDBSaver::connect(&SecretString::new(url.trim())).await.unwrap();
    let config = CheckpointConfig::new(format!("connect-{}", std::process::id()));
    let checkpoint = Checkpoint::empty();
    let meta = CheckpointMetadata::default();
    saver.put(&config, &checkpoint, &meta, &ChannelVersions::new()).await.unwrap();
    assert!(saver.get_tuple(&config).await.unwrap().is_some());
    saver.delete_thread(&config.thread_id).await.unwrap();
    let bad = MongoDBSaver::connect(&SecretString::new("mongodb://user:hunter2@[bad")).await;
    let message = bad.unwrap_err().to_string();
    assert!(!message.contains("hunter2"), "{message}");
}
