//! The saver uses Python's tables, reads rows Python wrote, prunes like
//! Python and converts the tables of earlier versions of this crate. Runs
//! only when `LANGGRAPH_TEST_POSTGRES_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use common::TestDb;
use langgraph_checkpoint::checkpoint::progress::scheduled_tasks;
use langgraph_checkpoint::*;
use langgraph_checkpoint_postgres::PostgresSaver;
use serde_json::{Value, json};

fn checkpoint_with(values: Value) -> Checkpoint {
    let mut checkpoint = Checkpoint::empty();
    checkpoint.channel_values = values.as_object().cloned().unwrap_or_default();
    checkpoint.channel_versions =
        checkpoint.channel_values.keys().map(|k| (k.clone(), next_version(None))).collect();
    checkpoint
}

fn meta(source: Source, step: i64) -> CheckpointMetadata {
    CheckpointMetadata {
        source: Some(source),
        step: Some(step),
        parents: Some(Default::default()),
        ..CheckpointMetadata::default()
    }
}

fn filter(f: Value) -> ListOptions {
    ListOptions { filter: f.as_object().cloned(), ..ListOptions::default() }
}

#[tokio::test]
async fn rows_are_laid_out_like_python() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let config = CheckpointConfig::new("t");
    let checkpoint = checkpoint_with(json!({"s": "ğ", "n": 1, "d": {"k": [1]}}));
    let mut metadata = meta(Source::Input, -1);
    metadata.extra.insert("user".into(), json!("ğ"));
    metadata.extra.insert("nested".into(), json!({"k": [1, 2], "x": 1}));
    metadata.extra.insert("flag".into(), json!(true));
    let saved =
        saver.put(&config, &checkpoint, &metadata, &checkpoint.channel_versions).await.unwrap();
    saver.put_writes(&saved, &[(INTERRUPT.into(), json!([1]))], "task", "~p").await.unwrap();

    let client = db.pool.get().await.unwrap();
    // Primitives stay in the checkpoint document, the rest are blobs.
    let row = client
        .query_one("SELECT type, checkpoint, metadata, parent_checkpoint_id FROM checkpoints", &[])
        .await
        .unwrap();
    assert_eq!(row.get::<_, Option<String>>(0), None);
    let document: Value = row.get(1);
    assert_eq!(document["channel_values"], json!({"s": "ğ", "n": 1}));
    assert_eq!(document["channel_versions"], json!(checkpoint.channel_versions));
    assert_eq!(document["v"], json!(CHECKPOINT_VERSION));
    assert_eq!(row.get::<_, Value>(2), metadata.to_value());
    assert_eq!(row.get::<_, Option<String>>(3), None);
    let blobs = client
        .query("SELECT channel, version, type, blob FROM checkpoint_blobs", &[])
        .await
        .unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].get::<_, String>(0), "d");
    assert_eq!(blobs[0].get::<_, String>(1), checkpoint.channel_versions["d"]);
    assert_eq!(blobs[0].get::<_, String>(2), "msgpack");
    let blob: Vec<u8> = blobs[0].get(3);
    assert_eq!(JsonPlusSerializer.loads_typed("msgpack", &blob).unwrap(), json!({"k": [1]}));
    let write = client
        .query_one("SELECT idx, channel, type, task_path FROM checkpoint_writes", &[])
        .await
        .unwrap();
    assert_eq!(write.get::<_, i32>(0), -3);
    assert_eq!(write.get::<_, String>(1), INTERRUPT);
    assert_eq!(write.get::<_, String>(2), "msgpack");
    assert_eq!(write.get::<_, String>(3), "~p");
    // Python's tables and indexes, and no other.
    let tables: Vec<String> = client
        .query(
            "SELECT tablename::text FROM pg_tables WHERE schemaname = current_schema() ORDER BY 1",
            &[],
        )
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert_eq!(
        tables,
        ["checkpoint_blobs", "checkpoint_migrations", "checkpoint_writes", "checkpoints"]
    );
    let indexes: i64 = client
        .query_one(
            "SELECT count(*) FROM pg_indexes WHERE schemaname = current_schema()
             AND indexname IN ('checkpoints_thread_id_idx', 'checkpoint_blobs_thread_id_idx',
                               'checkpoint_writes_thread_id_idx')",
            &[],
        )
        .await
        .unwrap()
        .get(0);
    assert_eq!(indexes, 3);

    // Filters are Python's `metadata @> filter`: containment, so a nested
    // object matches a part of it and a missing key never matches null.
    for (wanted, found) in [
        (json!({"user": "ğ", "step": -1}), 1),
        (json!({"nested": {"k": [1, 2]}}), 1),
        (json!({"nested": {"k": [2]}}), 1),
        (json!({"flag": true, "source": "input"}), 1),
        (json!({"flag": false}), 0),
        (json!({"missing": null}), 0),
        (json!({"user": "a') OR 1=1 --"}), 0),
        (json!({}), 1),
    ] {
        assert_eq!(
            saver.list(None, &filter(wanted.clone())).await.unwrap().len(),
            found,
            "{wanted}"
        );
    }
    drop(client);
    db.drop_schema().await;
}

#[tokio::test]
async fn reads_python_rows_before_format_4() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let client = db.pool.get().await.unwrap();
    // Two checkpoints of format 3 as Python wrote them: the pending sends
    // are writes of the parent to `__pregel_tasks`.
    let parent = json!({
        "v": 3, "id": "1ef-1", "ts": "2024-07-31T12:34:56+00:00", "pending_sends": [],
        "channel_values": {"n": 1}, "channel_versions": {"n": "00000000000000000000000000000002.1"},
        "versions_seen": {},
    });
    let child = json!({
        "v": 3, "id": "1ef-2", "ts": "2024-07-31T12:34:57+00:00", "pending_sends": [],
        "channel_values": {"n": 2}, "channel_versions": {"n": "00000000000000000000000000000003.1"},
        "versions_seen": {},
    });
    for (id, parent_id, document) in [("1ef-1", None, &parent), ("1ef-2", Some("1ef-1"), &child)] {
        client
            .execute(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id,
                     parent_checkpoint_id, checkpoint, metadata)
                 VALUES ('py', '', $1, $2, $3, '{\"source\": \"loop\", \"step\": 1}')",
                &[&id, &parent_id, document],
            )
            .await
            .unwrap();
    }
    for (task, send) in [("a", json!({"node": "x", "arg": 1})), ("b", json!({"node": "y"}))] {
        let (kind, blob) = JsonPlusSerializer.dumps_typed(&send).unwrap();
        client
            .execute(
                "INSERT INTO checkpoint_writes
                     (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, blob)
                 VALUES ('py', '', '1ef-1', $1, 0, $2, $3, $4)",
                &[&task, &TASKS, &kind, &blob],
            )
            .await
            .unwrap();
    }
    let tuple = saver.get_tuple(&CheckpointConfig::new("py")).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint.id, "1ef-2");
    assert_eq!(
        tuple.checkpoint.channel_values[TASKS],
        json!([{"node": "x", "arg": 1}, {"node": "y"}])
    );
    assert_eq!(tuple.checkpoint.channel_versions[TASKS], "00000000000000000000000000000003.1");
    assert_eq!(tuple.metadata.source, Some(Source::Loop));
    let listed = saver.list(None, &ListOptions::default()).await.unwrap();
    assert_eq!(listed[0], tuple);
    assert!(!listed[1].checkpoint.channel_values.contains_key(TASKS));

    // Pruning keeps the parent the latest checkpoint reads its sends from.
    saver.prune(&["py".to_owned()], PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(saver.list(None, &ListOptions::default()).await.unwrap().len(), 2);
    drop(client);
    db.drop_schema().await;
}

async fn count(db: &TestDb, sql: &str) -> i64 {
    db.pool.get().await.unwrap().query_one(sql, &[]).await.unwrap().get(0)
}

#[tokio::test]
async fn prune_keeps_the_latest_like_python() {
    let Some(db) = TestDb::new().await else { return };
    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let root = CheckpointConfig::new("p");

    // Root: three checkpoints; `m` is a blob, at version 1 for the first two
    // and version 2 for the third.
    let c1 = checkpoint_with(json!({"m": {"v": 1}, "n": 1}));
    let s1 = saver.put(&root, &c1, &meta(Source::Input, -1), &c1.channel_versions).await.unwrap();
    saver.put_writes(&s1, &[("x".into(), json!(1))], "t1", "").await.unwrap();
    let mut c2 = c1.clone();
    c2.id = uuid6(0);
    c2.channel_values.insert("n".into(), json!(2));
    let n2 = saver.get_next_version(Some(&c1.channel_versions["n"]));
    c2.channel_versions.insert("n".into(), n2.clone());
    let s2 =
        saver.put(&s1, &c2, &meta(Source::Loop, 0), &[("n".to_owned(), n2)].into()).await.unwrap();
    let mut c3 = c2.clone();
    c3.id = uuid6(0);
    c3.channel_values.insert("m".into(), json!({"v": 2}));
    let m2 = saver.get_next_version(Some(&c2.channel_versions["m"]));
    c3.channel_versions.insert("m".into(), m2.clone());
    let s3 =
        saver.put(&s2, &c3, &meta(Source::Loop, 1), &[("m".to_owned(), m2)].into()).await.unwrap();
    saver.put_writes(&s3, &[("y".into(), json!(2))], "t3", "").await.unwrap();

    // A subgraph call started from the first root checkpoint, one started
    // from the latest, and a subgraph with its own lasting state.
    let mut from_first = meta(Source::Loop, 0);
    from_first.parents = Some([(String::new(), c1.id.clone())].into());
    let mut from_latest = meta(Source::Loop, 0);
    from_latest.parents = Some([(String::new(), c3.id.clone())].into());
    for (ns, metadata, times) in
        [("call:1", &from_first, 2), ("call:2", &from_latest, 2), ("lasting", &from_first, 3)]
    {
        let config = CheckpointConfig { checkpoint_ns: Some(ns.into()), ..root.clone() };
        let mut parent = config.clone();
        for _ in 0..times {
            let c = checkpoint_with(json!({"s": {"ns": ns}}));
            parent = saver.put(&parent, &c, metadata, &c.channel_versions).await.unwrap();
        }
    }
    let other = CheckpointConfig::new("other");
    for _ in 0..2 {
        let c = checkpoint_with(json!({"o": [1]}));
        saver.put(&other, &c, &meta(Source::Loop, 0), &c.channel_versions).await.unwrap();
    }

    saver.prune(&[], PruneStrategy::KeepLatest).await.unwrap();
    saver.prune(&["p".to_owned()], PruneStrategy::KeepLatest).await.unwrap();

    let all = CheckpointConfig { checkpoint_ns: None, ..root.clone() };
    let mut left: Vec<(String, String)> = saver
        .list(Some(&all), &ListOptions::default())
        .await
        .unwrap()
        .into_iter()
        .map(|t| (t.config.ns().to_owned(), t.checkpoint.id))
        .collect();
    left.sort();
    let namespaces: Vec<&str> = left.iter().map(|(ns, _)| ns.as_str()).collect();
    assert_eq!(namespaces, ["", "call:2", "lasting"]);
    assert_eq!(left[0].1, c3.id);
    let latest = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(latest.checkpoint, c3);
    assert_eq!(latest.parent_config, None);
    assert_eq!(latest.pending_writes, [("t3".into(), "y".into(), json!(2))]);
    // Writes and blobs of deleted checkpoints are gone; `n`'s inline values
    // needed none, `m` at version 1 is freed.
    assert_eq!(count(&db, "SELECT count(*) FROM checkpoint_writes WHERE thread_id = 'p'").await, 1);
    assert_eq!(
        count(
            &db,
            "SELECT count(*) FROM checkpoint_blobs WHERE thread_id = 'p' AND checkpoint_ns = ''"
        )
        .await,
        1
    );
    assert_eq!(
        count(&db, "SELECT count(*) FROM checkpoint_blobs WHERE thread_id = 'p' AND checkpoint_ns = 'call:1'")
            .await,
        0
    );
    assert_eq!(
        count(&db, "SELECT count(*) FROM checkpoint_blobs WHERE thread_id = 'p' AND checkpoint_ns = 'lasting'")
            .await,
        1
    );
    // Other threads are untouched; pruning again changes nothing.
    assert_eq!(saver.list(Some(&other), &ListOptions::default()).await.unwrap().len(), 2);
    saver.prune(&["p".to_owned()], PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(saver.list(Some(&all), &ListOptions::default()).await.unwrap().len(), 3);

    // `Delete` removes everything of the threads.
    saver.prune(&["p".to_owned(), "other".to_owned()], PruneStrategy::Delete).await.unwrap();
    assert!(saver.list(None, &ListOptions::default()).await.unwrap().is_empty());
    for table in ["checkpoints", "checkpoint_blobs", "checkpoint_writes"] {
        assert_eq!(count(&db, &format!("SELECT count(*) FROM {table}")).await, 0, "{table}");
    }
    db.drop_schema().await;
}

/// The tables of earlier versions of this crate.
const OLD_SCHEMA: &str = "
CREATE TABLE langgraph_migrations (
    component TEXT NOT NULL,
    version INTEGER NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (component, version)
);
CREATE TABLE langgraph_checkpoints (
    seq BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id TEXT NOT NULL CHECK (octet_length(thread_id) BETWEEN 1 AND 255),
    namespace TEXT NOT NULL CHECK (octet_length(namespace) <= 1500),
    id TEXT NOT NULL CHECK (octet_length(id) <= 255),
    body JSONB NOT NULL,
    UNIQUE (thread_id, namespace, id)
);
CREATE INDEX langgraph_checkpoints_latest
    ON langgraph_checkpoints (thread_id, namespace, seq DESC);
CREATE TABLE langgraph_progress (
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL CHECK (octet_length(task_id) <= 255),
    body JSONB NOT NULL,
    PRIMARY KEY (thread_id, namespace, checkpoint_id, task_id)
);
INSERT INTO langgraph_migrations (component, version) VALUES ('checkpoints', 1), ('store', 1);";

#[tokio::test]
async fn old_tables_are_converted() {
    let Some(db) = TestDb::new().await else { return };
    let client = db.pool.get().await.unwrap();
    client.batch_execute(OLD_SCHEMA).await.unwrap();
    let first = json!({
        "id": "0190-0", "parent_id": null, "step": 0, "source": "input",
        "state": {"n": 0}, "tasks": [], "joins": {}, "created_at_ms": 1,
    });
    let second = json!({
        "id": "0190-1", "parent_id": "0190-0", "step": 2, "source": "loop",
        "state": {"n": 1, "m": {"k": [1]}}, "tasks": [{"id": "x", "node": "a"}], "joins": {},
        "created_at_ms": 1_722_429_296_789_u64,
    });
    for (ns, id, body) in
        [("", "0190-0", &first), ("", "0190-1", &second), ("sub", "0190-0", &first)]
    {
        client
            .execute(
                "INSERT INTO langgraph_checkpoints (thread_id, namespace, id, body)
                 VALUES ('t', $1, $2, $3)",
                &[&ns, &id, body],
            )
            .await
            .unwrap();
    }
    let progress = json!({"answers": ["ok"], "interrupts": [], "result": null, "error": null});
    client
        .execute("INSERT INTO langgraph_progress VALUES ('t', '', '0190-1', 'x', $1)", &[&progress])
        .await
        .unwrap();

    let saver = PostgresSaver::from_pool(db.pool.clone());
    saver.setup().await.unwrap();
    let config = CheckpointConfig::new("t");
    let tuple = saver.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint.id, "0190-1");
    assert_eq!(tuple.checkpoint.ts, "2024-07-31T12:34:56.789000+00:00");
    assert_eq!(tuple.checkpoint.channel_values["n"], json!(1));
    assert_eq!(tuple.checkpoint.channel_values["m"], json!({"k": [1]}));
    assert_eq!(tuple.parent_config, Some(config.clone().with_checkpoint_id("0190-0")));
    assert_eq!((tuple.metadata.step, tuple.metadata.source), (Some(2), Some(Source::Loop)));
    let tasks = scheduled_tasks(&tuple.checkpoint.channel_values, "0190-1", "", 2);
    assert_eq!(tasks.len(), 1);
    assert_eq!(tuple.progress()[&tasks[0].id].answers, [json!("ok")]);

    let listed = saver.list(Some(&config), &ListOptions::default()).await.unwrap();
    assert_eq!(listed.len(), 2);
    assert_eq!(listed[1].checkpoint.channel_values["n"], json!(0));
    assert_eq!(listed[1].metadata.source, Some(Source::Input));
    assert_eq!(listed[1].parent_config, None);
    let sub = CheckpointConfig { checkpoint_ns: Some("sub".into()), ..config.clone() };
    assert!(saver.get_tuple(&sub).await.unwrap().is_some());

    // The old tables and their migration entry are gone; the store's stays.
    for table in ["langgraph_checkpoints", "langgraph_progress"] {
        let row = client.query_one("SELECT to_regclass($1) IS NULL", &[&table]).await.unwrap();
        assert!(row.get::<_, bool>(0), "{table}");
    }
    let components: Vec<String> = client
        .query("SELECT component FROM langgraph_migrations", &[])
        .await
        .unwrap()
        .iter()
        .map(|r| r.get(0))
        .collect();
    assert_eq!(components, ["store"]);
    // Running setup again changes nothing.
    saver.setup().await.unwrap();
    assert_eq!(saver.list(None, &ListOptions::default()).await.unwrap().len(), 3);
    drop(client);
    db.drop_schema().await;
}
