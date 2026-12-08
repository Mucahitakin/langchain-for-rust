//! The saver uses Python's tables and converts files of earlier versions.

#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

use langgraph_checkpoint::checkpoint::progress::scheduled_tasks;
use langgraph_checkpoint::*;
use langgraph_checkpoint_sqlite::SqliteSaver;
use rusqlite::Connection;
use serde_json::json;

/// A file in the temporary directory, removed with its WAL files on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("langgraph-{name}-{}.db", std::process::id())))
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        for suffix in ["", "-wal", "-shm"] {
            let mut file = self.0.clone().into_os_string();
            file.push(suffix);
            let _ = std::fs::remove_file(file);
        }
    }
}

/// The tables of earlier versions of this crate.
const OLD_SCHEMA: &str = "
CREATE TABLE checkpoints (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    id TEXT NOT NULL,
    body TEXT NOT NULL,
    UNIQUE (thread_id, namespace, id)
);
CREATE INDEX checkpoints_latest ON checkpoints (thread_id, namespace, seq);
CREATE TABLE progress (
    thread_id TEXT NOT NULL,
    namespace TEXT NOT NULL,
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (thread_id, namespace, checkpoint_id, task_id)
) WITHOUT ROWID;";

#[tokio::test]
async fn old_files_are_converted() {
    let file = TempFile::new("legacy");
    {
        let old = Connection::open(&file.0).unwrap();
        old.execute_batch(OLD_SCHEMA).unwrap();
        let first = json!({
            "id": "0190-0", "parent_id": null, "step": 0, "source": "input",
            "state": {"n": 0}, "tasks": [], "joins": {}, "created_at_ms": 1,
        });
        let second = json!({
            "id": "0190-1", "parent_id": "0190-0", "step": 2, "source": "loop",
            "state": {"n": 1}, "tasks": [{"id": "x", "node": "a"}], "joins": {},
            "created_at_ms": 1_722_429_296_789_u64,
        });
        for (id, body) in [("0190-0", first), ("0190-1", second)] {
            old.execute(
                "INSERT INTO checkpoints (thread_id, namespace, id, body) VALUES ('t', '', ?1, ?2)",
                [id, &body.to_string()],
            )
            .unwrap();
        }
        let progress = json!({"answers": ["ok"], "interrupts": [], "result": null, "error": null});
        old.execute(
            "INSERT INTO progress VALUES ('t', '', '0190-1', 'x', ?1)",
            [progress.to_string()],
        )
        .unwrap();
    }

    let saver = SqliteSaver::open(&file.0).unwrap();
    let config = CheckpointConfig::new("t");
    let tuple = saver.get_tuple(&config).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint.id, "0190-1");
    assert_eq!(tuple.checkpoint.ts, "2024-07-31T12:34:56.789000+00:00");
    assert_eq!(tuple.checkpoint.channel_values["n"], json!(1));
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
    drop(saver);

    // Only Python's tables are left, and reopening changes nothing.
    let raw = Connection::open(&file.0).unwrap();
    let tables: Vec<String> = raw
        .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
        .unwrap()
        .query_map([], |row| row.get(0))
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap();
    assert_eq!(tables, ["checkpoints", "writes"]);
    drop(raw);
    let saver = SqliteSaver::open(&file.0).unwrap();
    assert_eq!(saver.list(None, &ListOptions::default()).await.unwrap().len(), 2);
}

#[tokio::test]
async fn rows_are_laid_out_like_python() {
    let file = TempFile::new("layout");
    let saver = SqliteSaver::open(&file.0).unwrap();
    let config = CheckpointConfig::new("t");
    let mut checkpoint = Checkpoint::empty();
    checkpoint.channel_values.insert("a".into(), json!("ğ"));
    checkpoint.channel_versions.insert("a".into(), next_version(None));
    let mut meta =
        CheckpointMetadata { source: Some(Source::Input), step: Some(-1), ..Default::default() };
    meta.extra.insert("user".into(), json!("ğ"));
    meta.extra.insert("nested".into(), json!({"k": [1, 2]}));
    meta.extra.insert("flag".into(), json!(true));
    let saved = saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
    saver.put_writes(&saved, &[(INTERRUPT.into(), json!([1]))], "task", "").await.unwrap();

    let raw = Connection::open(&file.0).unwrap();
    let (kind, metadata): (String, Vec<u8>) = raw
        .query_row("SELECT type, metadata FROM checkpoints", [], |row| {
            Ok((row.get(0)?, row.get(1)?))
        })
        .unwrap();
    assert_eq!(kind, "msgpack");
    let metadata: serde_json::Value = serde_json::from_slice(&metadata).unwrap();
    assert_eq!(metadata["user"], json!("ğ"));
    let (idx, channel, kind): (i64, String, String) = raw
        .query_row("SELECT idx, channel, type FROM writes", [], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        })
        .unwrap();
    assert_eq!((idx, channel.as_str(), kind.as_str()), (-3, INTERRUPT, "msgpack"));
    drop(raw);

    // Filters on every kind of value, as Python's `json_extract` query.
    let filter = |f: serde_json::Value| ListOptions {
        filter: f.as_object().cloned(),
        ..ListOptions::default()
    };
    for (wanted, found) in [
        (json!({"user": "ğ", "step": -1}), 1),
        (json!({"nested": {"k": [1, 2]}}), 1),
        (json!({"flag": true}), 1),
        (json!({"flag": false}), 0),
        (json!({"missing": null}), 1),
        (json!({"user": null}), 0),
    ] {
        assert_eq!(
            saver.list(None, &filter(wanted.clone())).await.unwrap().len(),
            found,
            "{wanted}"
        );
    }
    assert!(saver.list(None, &filter(json!({"a') OR 1=1 --": 1}))).await.is_err());

    // Another serializer is used for new data; MessagePack stays readable.
    let json_saver =
        SqliteSaver::open(&file.0).unwrap().with_serde(std::sync::Arc::new(JsonSerializer));
    let mut next = checkpoint.clone();
    next.id = uuid6(0);
    json_saver.put(&saved, &next, &meta, &ChannelVersions::new()).await.unwrap();
    assert_eq!(json_saver.list(Some(&config), &ListOptions::default()).await.unwrap().len(), 2);
}
