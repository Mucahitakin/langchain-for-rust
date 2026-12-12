//! The Redis savers must behave like the in-memory one and keep Python's
//! keys. Runs only when `LANGGRAPH_TEST_REDIS_URL` is set.

#![allow(clippy::unwrap_used)]

mod common;

use std::time::Duration;

use langgraph_checkpoint::*;
use langgraph_checkpoint_redis::{RedisCache, RedisSaver, ShallowRedisSaver};
use serde_json::json;

include!("../../checkpoint/tests/common/saver_checks.rs");
include!("../../checkpoint/tests/common/cache_checks.rs");
include!("../../checkpoint/tests/common/maintenance_checks.rs");

#[tokio::test]
async fn copies_deletes_runs_and_prunes() {
    let Some(url) = common::url() else { return };
    let saver = RedisSaver::connect(&url).await.unwrap();
    let prefix = common::unique("maint").replace(':', "");
    check_copy_thread(&saver, &prefix).await;
    check_delete_for_runs(&saver, &prefix).await;
    // Python `RedisSaver.prune` keeps parents and does not check for
    // DeltaChannels.
    check_prune(&saver, &prefix, false).await;
}

#[tokio::test]
async fn shallow_saver_copies_and_deletes_runs() {
    use serde_json::json;
    let Some(url) = common::url() else { return };
    let saver = ShallowRedisSaver::connect(&url).await.unwrap();
    let prefix = common::unique("shallow-maint").replace(':', "");
    let (src, dst) = (format!("{prefix}src"), format!("{prefix}dst"));
    let first = with_run(&saver, &src, "run-a", "", None).await;
    let latest = with_run(&saver, &src, "run-b", "", Some(&first)).await;
    let _ = with_run(&saver, &src, "run-a", "child:1", None).await;
    saver.put_writes(&latest, &[("ch".into(), json!(1))], "task", "~p").await.unwrap();
    saver.copy_thread(&src, &dst).await.unwrap();
    let copied = saver.get_tuple(&CheckpointConfig::new(dst.as_str())).await.unwrap().unwrap();
    assert_eq!(copied.checkpoint.id, latest.checkpoint_id.clone().unwrap());
    assert_eq!(copied.pending_writes, [("task".into(), "ch".into(), json!(1))]);
    assert_eq!(listed(&saver, &dst, "child:1").await.len(), 1);
    saver.delete_for_runs(&["run-a".into()]).await.unwrap();
    assert!(listed(&saver, &src, "child:1").await.is_empty());
    assert_eq!(run_ids(&listed(&saver, &src, "").await), ["run-b"]);
    saver.delete_for_runs(&["run-b".into()]).await.unwrap();
    assert!(listed(&saver, &src, "").await.is_empty());
    for thread in [src, dst] {
        saver.delete_thread(&thread).await.unwrap();
    }
    assert!(common::keys_containing(&url, &prefix).await.is_empty());
}

/// Runs a raw command on the test server.
async fn raw<T: redis::FromRedisValue>(url: &langchain_core::SecretString, cmd: &redis::Cmd) -> T {
    let client = redis::Client::open(url.expose().trim()).unwrap();
    let mut connection = client.get_multiplexed_async_connection().await.unwrap();
    cmd.query_async(&mut connection).await.unwrap()
}

/// Puts a checkpoint with values `values` after `parent`.
async fn put(
    saver: &dyn CheckpointSaver,
    config: &CheckpointConfig,
    values: serde_json::Value,
    step: i64,
) -> CheckpointConfig {
    let checkpoint = checkpoint_with(values);
    let meta = metadata(Source::Loop, step, "");
    saver.put(config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap()
}

#[tokio::test]
async fn savers_agree() {
    check_saver(&InMemorySaver::new(), "").await;
    let Some(url) = common::url() else { return };
    let saver = RedisSaver::connect(&url).await.unwrap();
    let prefix = common::unique("saver").replace(':', "");
    check_saver(&saver, &prefix).await;
    // Deleting the threads left nothing behind.
    assert!(common::keys_containing(&url, &prefix).await.is_empty());
}

#[tokio::test]
async fn shallow_savers_agree() {
    let Some(url) = common::url() else { return };
    let saver = ShallowRedisSaver::connect(&url).await.unwrap();
    let prefix = common::unique("shallow").replace(':', "");
    check_saver_with(&saver, &prefix, true).await;
    assert!(common::keys_containing(&url, &prefix).await.is_empty());
}

#[tokio::test]
async fn keys_and_fields_match_python() {
    let Some(url) = common::url() else { return };
    let saver = RedisSaver::connect(&url).await.unwrap();
    let thread = common::unique("layout").replace(':', "");
    let root = CheckpointConfig::new(&thread);
    let first = put(&saver, &root, json!({"a": 1}), -1).await;
    let second = put(&saver, &first, json!({"a": 2}), 0).await;
    let id = second.checkpoint_id.clone().unwrap();
    saver
        .put_writes(&second, &[("a".into(), json!(3)), (ERROR.into(), json!("e"))], "task", "~p")
        .await
        .unwrap();
    let mut keys = common::keys_containing(&url, &thread).await;
    keys.sort();
    let base = format!("{thread}:__empty__");
    let mut expected = vec![
        format!("checkpoint:{base}:{}", first.checkpoint_id.as_ref().unwrap()),
        format!("checkpoint:{base}:{id}"),
        format!("checkpoint_index:{base}"),
        format!("checkpoint_latest:{base}"),
        format!("checkpoint_namespaces:{thread}"),
        format!("checkpoint_write:{base}:{id}:task:-1"),
        format!("checkpoint_write:{base}:{id}:task:0"),
        format!("write_keys_zset:{base}:{id}"),
    ];
    expected.sort();
    assert_eq!(keys, expected);
    let hash: std::collections::HashMap<String, Vec<u8>> =
        raw(&url, redis::cmd("HGETALL").arg(format!("checkpoint:{base}:{id}"))).await;
    let field = |name: &str| String::from_utf8_lossy(&hash[name]).into_owned();
    assert_eq!(field("thread_id"), thread);
    assert_eq!(field("checkpoint_ns"), "");
    assert_eq!(field("checkpoint_id"), id);
    assert_eq!(&field("parent_checkpoint_id"), first.checkpoint_id.as_ref().unwrap());
    assert_eq!((field("source").as_str(), field("step").as_str()), ("loop", "0"));
    assert_eq!(field("type"), "msgpack");
    assert_eq!(field("has_writes"), "true");
    let meta: serde_json::Value = serde_json::from_slice(&hash["metadata"]).unwrap();
    assert_eq!(meta["source"], "loop");
    let ts: u64 = field("checkpoint_ts").parse().unwrap();
    assert!(ts.abs_diff(now_ms()) < 60_000);
    let latest: String =
        raw(&url, redis::cmd("GET").arg(format!("checkpoint_latest:{base}"))).await;
    assert_eq!(latest, format!("checkpoint:{base}:{id}"));
    let write: std::collections::HashMap<String, Vec<u8>> =
        raw(&url, redis::cmd("HGETALL").arg(format!("checkpoint_write:{base}:{id}:task:-1"))).await;
    let write_field = |name: &str| String::from_utf8_lossy(&write[name]).into_owned();
    assert_eq!(write_field("channel"), ERROR);
    assert_eq!(write_field("idx"), "-1");
    assert_eq!(write_field("task_path"), "~p");
    assert_eq!(write_field("type"), "msgpack");
    saver.delete_thread(&thread).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

#[tokio::test]
async fn prune_keeps_the_latest_of_each_namespace() {
    let Some(url) = common::url() else { return };
    let saver = RedisSaver::connect(&url).await.unwrap();
    let thread = common::unique("prune").replace(':', "");
    let root = CheckpointConfig::new(&thread);
    let child = CheckpointConfig { checkpoint_ns: Some("sub".into()), ..root.clone() };
    let mut last = root.clone();
    for step in 0..3 {
        last = put(&saver, &last, json!({"n": step}), step).await;
        saver.put_writes(&last, &[("n".into(), json!(step))], "t", "").await.unwrap();
    }
    let child_first = put(&saver, &child, json!({"c": 1}), 0).await;
    let child_last = put(&saver, &child_first, json!({"c": 2}), 1).await;
    let any_ns = CheckpointConfig { checkpoint_ns: None, ..root.clone() };
    assert_eq!(saver.list(Some(&any_ns), &ListOptions::default()).await.unwrap().len(), 5);

    saver.prune(std::slice::from_ref(&thread), PruneStrategy::KeepLatest).await.unwrap();
    let listed = saver.list(Some(&any_ns), &ListOptions::default()).await.unwrap();
    let mut ids: Vec<_> = listed.iter().map(|t| t.config.clone()).collect();
    ids.sort_by(|a, b| a.checkpoint_id.cmp(&b.checkpoint_id));
    let mut expected = vec![last.clone(), child_last.clone()];
    expected.sort_by(|a, b| a.checkpoint_id.cmp(&b.checkpoint_id));
    assert_eq!(ids, expected);
    let latest = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(latest.config, last);
    assert_eq!(latest.pending_writes, [("t".into(), "n".into(), json!(2))]);
    let keys = common::keys_containing(&url, &thread).await;
    assert_eq!(keys.iter().filter(|k| k.starts_with("checkpoint_write:")).count(), 1, "{keys:?}");
    assert_eq!(keys.iter().filter(|k| k.starts_with("write_keys_zset:")).count(), 1, "{keys:?}");

    saver.prune(std::slice::from_ref(&thread), PruneStrategy::Delete).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());

    // Shallow savers: keeping the latest changes nothing.
    let shallow = ShallowRedisSaver::connect(&url).await.unwrap();
    put(&shallow, &root, json!({"a": 1}), 0).await;
    shallow.prune(std::slice::from_ref(&thread), PruneStrategy::KeepLatest).await.unwrap();
    assert!(shallow.get_tuple(&root).await.unwrap().is_some());
    shallow.prune(std::slice::from_ref(&thread), PruneStrategy::Delete).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

#[tokio::test]
async fn shallow_saver_keeps_only_the_latest() {
    let Some(url) = common::url() else { return };
    let saver = ShallowRedisSaver::connect(&url).await.unwrap();
    let thread = common::unique("shallow").replace(':', "");
    let root = CheckpointConfig::new(&thread);
    // Writes may come before their checkpoint (Python's interrupt flow).
    let early = checkpoint_with(json!({"a": 0}));
    let early_config = root.clone().with_checkpoint_id(early.id.clone());
    saver.put_writes(&early_config, &[(INTERRUPT.into(), json!([1]))], "t0", "").await.unwrap();
    let first = saver
        .put(&root, &early, &metadata(Source::Input, -1, ""), &early.channel_versions)
        .await
        .unwrap();
    assert_eq!(saver.get_tuple(&root).await.unwrap().unwrap().pending_writes.len(), 1);
    let second = put(&saver, &first, json!({"a": 1}), 0).await;
    saver.put_writes(&second, &[("a".into(), json!(2))], "t1", "").await.unwrap();
    let tuple = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(tuple.config, second);
    assert_eq!(tuple.parent_config, None);
    assert_eq!(tuple.pending_writes, [("t1".into(), "a".into(), json!(2))]);
    assert!(saver.get_tuple(&first).await.unwrap().is_none());
    // The parent's writes are kept, older ones are deleted.
    let write_keys = || async {
        let mut keys: Vec<String> = common::keys_containing(&url, &thread)
            .await
            .into_iter()
            .filter(|k| k.starts_with("checkpoint_write:"))
            .collect();
        keys.sort();
        keys
    };
    assert_eq!(write_keys().await.len(), 2);
    let third = put(&saver, &second, json!({"a": 3}), 1).await;
    let keys = write_keys().await;
    assert_eq!(keys.len(), 1, "{keys:?}");
    assert!(keys[0].contains(second.checkpoint_id.as_ref().unwrap()));
    assert!(saver.get_tuple(&third).await.unwrap().unwrap().pending_writes.is_empty());
    saver.delete_thread(&thread).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

#[tokio::test]
async fn keys_expire_after_the_ttl() {
    let Some(url) = common::url() else { return };
    let ttl = TtlConfig::default().with_default_ttl(Duration::from_secs(1));
    let thread = common::unique("ttl").replace(':', "");
    let root = CheckpointConfig::new(&thread);
    let saver = RedisSaver::connect(&url).await.unwrap().with_ttl(ttl);
    let shallow = ShallowRedisSaver::connect(&url).await.unwrap().with_ttl(ttl);
    let child = CheckpointConfig { checkpoint_ns: Some("s".into()), ..root.clone() };
    let saved = put(&saver, &root, json!({"a": 1}), 0).await;
    saver.put_writes(&saved, &[("a".into(), json!(1))], "t", "").await.unwrap();
    let saved = put(&shallow, &child, json!({"a": 1}), 0).await;
    shallow.put_writes(&saved, &[("a".into(), json!(1))], "t", "").await.unwrap();
    for key in common::keys_containing(&url, &thread).await {
        let left: i64 = raw(&url, redis::cmd("PTTL").arg(&key)).await;
        assert!(left > 0, "{key} has no TTL");
    }
    assert!(saver.get_tuple(&root).await.unwrap().is_some());
    tokio::time::sleep(Duration::from_millis(2200)).await;
    assert!(saver.get_tuple(&root).await.unwrap().is_none());
    assert!(shallow.get_tuple(&child).await.unwrap().is_none());
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

/// Writes keys as earlier versions of this crate did.
async fn write_old_layout(url: &langchain_core::SecretString, thread: &str) {
    let base = format!("{thread}:__empty__");
    let doc = |id: &str, parent: Option<&str>, step: i64, n: i64| {
        json!({
            "id": id, "parent_id": parent, "step": step, "source": "loop",
            "state": {"n": n},
            "tasks": [{"id": "old-task", "node": "a"}],
            "joins": {},
            "created_at_ms": 1_722_429_296_789_u64,
        })
        .to_string()
    };
    for (seq, id, parent, n) in [(1, "0000-1", None, 1), (2, "0000-2", Some("0000-1"), 2)] {
        let key = format!("checkpoint:{base}:{id}");
        let _: () = raw(
            url,
            redis::cmd("HSET")
                .arg(&key)
                .arg(&["thread_id", thread, "checkpoint_ns", "", "checkpoint_id", id])
                .arg(&["parent_checkpoint_id", parent.unwrap_or(""), "checkpoint_ts", "1"])
                .arg(&["source", "loop", "step", &seq.to_string(), "type", "json"])
                .arg("checkpoint")
                .arg(doc(id, parent, seq, n))
                .arg(&["seq", &seq.to_string(), "has_writes", "false"]),
        )
        .await;
        let _: () =
            raw(url, redis::cmd("ZADD").arg(format!("checkpoint_history:{base}")).arg(seq).arg(id))
                .await;
    }
    let _: () = raw(
        url,
        redis::cmd("SET")
            .arg(format!("checkpoint_latest:{base}"))
            .arg(format!("checkpoint:{base}:0000-2")),
    )
    .await;
    let _: () = raw(
        url,
        redis::cmd("SADD").arg(format!("checkpoint_namespaces:{thread}")).arg("__empty__"),
    )
    .await;
    let progress = json!({"answers": ["ok"], "interrupts": [], "result": null, "error": null});
    let write = format!("checkpoint_write:{base}:0000-2:old-task");
    let _: () = raw(
        url,
        redis::cmd("HSET")
            .arg(&write)
            .arg(&["thread_id", thread, "checkpoint_ns", "", "checkpoint_id", "0000-2"])
            .arg(&["task_id", "old-task", "task_path", "", "idx", "0", "type", "json"])
            .arg("blob")
            .arg(progress.to_string()),
    )
    .await;
    let _: () = raw(
        url,
        redis::cmd("ZADD").arg(format!("write_keys_zset:{base}:0000-2")).arg(0).arg(&write),
    )
    .await;
}

#[tokio::test]
async fn old_layout_is_read_and_deleted() {
    let Some(url) = common::url() else { return };
    let saver = RedisSaver::connect(&url).await.unwrap();
    let thread = common::unique("legacy").replace(':', "");
    write_old_layout(&url, &thread).await;
    let root = CheckpointConfig::new(&thread);

    let latest = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(latest.config.checkpoint_id.as_deref(), Some("0000-2"));
    assert_eq!(latest.parent_config.as_ref().unwrap().checkpoint_id.as_deref(), Some("0000-1"));
    assert_eq!((latest.metadata.source, latest.metadata.step), (Some(Source::Loop), Some(2)));
    assert_eq!(latest.checkpoint.ts, "2024-07-31T12:34:56.789000+00:00");
    let progress = latest.progress();
    assert_eq!(progress.len(), 1);
    assert_eq!(progress.values().next().unwrap().answers, [json!("ok")]);
    assert!(!progress.contains_key("old-task"), "tasks get the identifiers graphs derive");
    let listed = saver.list(Some(&root), &ListOptions::default()).await.unwrap();
    let ids: Vec<_> = listed.iter().map(|t| t.checkpoint.id.as_str()).collect();
    assert_eq!(ids, ["0000-2", "0000-1"]);
    let filter = json!({"step": 1}).as_object().cloned();
    let found =
        saver.list(Some(&root), &ListOptions { filter, ..ListOptions::default() }).await.unwrap();
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].checkpoint.id, "0000-1");
    assert!(
        saver
            .list(None, &ListOptions::default())
            .await
            .unwrap()
            .iter()
            .any(|t| t.config.thread_id == thread)
    );

    // New writes to an old checkpoint and new checkpoints after it.
    let task = progress.keys().next().unwrap().clone();
    saver.put_writes(&latest.config, &[("x".into(), json!(1))], &task, "").await.unwrap();
    let again = saver.get_tuple(&latest.config).await.unwrap().unwrap();
    assert!(again.pending_writes.contains(&(task.clone(), "x".into(), json!(1))));
    assert_eq!(again.progress()[&task].answers, [json!("ok")]);
    let newer = put(&saver, &latest.config, json!({"n": 3}), 3).await;
    let tuple = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(tuple.config, newer);
    assert_eq!(tuple.parent_config, Some(latest.config.clone()));
    assert_eq!(saver.list(Some(&root), &ListOptions::default()).await.unwrap().len(), 3);

    saver.delete_thread(&thread).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

#[tokio::test]
async fn old_shallow_layout_is_read_and_replaced() {
    let Some(url) = common::url() else { return };
    let saver = ShallowRedisSaver::connect(&url).await.unwrap();
    let thread = common::unique("legacyshallow").replace(':', "");
    let base = format!("{thread}:__empty__");
    let registry = format!("write_keys_zset:{base}:0000-1");
    let document = json!({
        "id": "0000-1", "step": 0, "source": "loop", "state": {"n": 1},
        "tasks": [{"id": "old", "node": "a"}], "joins": {}, "created_at_ms": 0,
    });
    let _: () = raw(
        &url,
        redis::cmd("HSET")
            .arg(format!("checkpoint:{base}"))
            .arg(&["thread_id", thread.as_str(), "checkpoint_ns", "", "checkpoint_id", "0000-1"])
            .arg(&["type", "json", "write_registry", registry.as_str(), "has_writes", "true"])
            .arg("checkpoint")
            .arg(document.to_string()),
    )
    .await;
    let _: () = raw(
        &url,
        redis::cmd("SADD").arg(format!("checkpoint_namespaces:{thread}")).arg("__empty__"),
    )
    .await;
    let write = format!("checkpoint_write:{base}:0000-1:old");
    let _: () = raw(
        &url,
        redis::cmd("HSET")
            .arg(&write)
            .arg(&["thread_id", thread.as_str(), "checkpoint_ns", "", "checkpoint_id", "0000-1"])
            .arg(&["task_id", "old", "idx", "0", "type", "json", "blob"])
            .arg(json!({"answers": [5]}).to_string()),
    )
    .await;
    let _: () = raw(&url, redis::cmd("ZADD").arg(&registry).arg(0).arg(&write)).await;

    let root = CheckpointConfig::new(&thread);
    let tuple = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(tuple.checkpoint.id, "0000-1");
    assert_eq!(tuple.checkpoint.channel_values["n"], json!(1));
    assert_eq!(tuple.progress().values().next().unwrap().answers, [json!(5)]);
    assert_eq!(saver.list(Some(&root), &ListOptions::default()).await.unwrap().len(), 1);

    // A new checkpoint replaces it and its old progress.
    put(&saver, &tuple.config, json!({"n": 2}), 1).await;
    let keys = common::keys_containing(&url, &thread).await;
    assert!(!keys.contains(&write) && !keys.contains(&registry), "{keys:?}");
    assert_eq!(
        saver.get_tuple(&root).await.unwrap().unwrap().checkpoint.channel_values["n"],
        json!(2)
    );
    saver.delete_thread(&thread).await.unwrap();
    assert!(common::keys_containing(&url, &thread).await.is_empty());
}

#[tokio::test]
async fn redis_cache_like_python() {
    check_cache(&InMemoryCache::new(), false).await;
    let Some(url) = common::url() else { return };
    let prefix = common::unique("cache");
    let cache = RedisCache::connect(&url).await.unwrap().with_prefix(&prefix);
    check_cache(&cache, true).await;
    assert!(common::keys_containing(&url, &prefix).await.is_empty());

    // Python's layout: "{prefix}{ns joined by ':'}:{key}" holding
    // "{encoding}:{bytes}", MessagePack by default.
    let python = RedisCache::connect(&url).await.unwrap();
    let key = (vec!["n1".to_owned(), "n2".to_owned()], prefix.clone());
    let redis_key = format!("langgraph:cache:n1:n2:{prefix}");
    python
        .set(std::collections::HashMap::from([(key.clone(), (json!({"a": 1}), None))]))
        .await
        .unwrap();
    let stored: Vec<u8> = raw(&url, redis::cmd("GET").arg(&redis_key)).await;
    assert_eq!(stored, b"msgpack:\x81\xa1a\x01");
    // Entries written as JSON by earlier versions are still read.
    let _: () = raw(&url, redis::cmd("SET").arg(&redis_key).arg(r#"json:{"a":2}"#)).await;
    assert_eq!(python.get(std::slice::from_ref(&key)).await.unwrap()[&key], json!({"a": 2}));
    // Undecodable entries are skipped, as in Python.
    let _: () = raw(&url, redis::cmd("SET").arg(&redis_key).arg("garbage")).await;
    assert!(python.get(std::slice::from_ref(&key)).await.unwrap().is_empty());
    python.clear(Some(std::slice::from_ref(&key.0))).await.unwrap();
}

#[tokio::test]
async fn non_finite_floats_are_stored_as_null() {
    let Some(url) = common::url() else { return };
    let thread = common::unique("floats").replace(':', "");
    let root = CheckpointConfig::new(&thread);
    let floats = json!([{"$python_float": "NaN"}, {"$python_float": "-Infinity"}, 1.5]);
    let nulls = json!([null, null, 1.5]);
    let (full, shallow) =
        (RedisSaver::connect(&url).await.unwrap(), ShallowRedisSaver::connect(&url).await.unwrap());
    let savers: [(&dyn CheckpointSaver, String); 2] = [
        (&full, format!("checkpoint:{thread}:__empty__:")),
        (&shallow, format!("checkpoint:{thread}:__empty__")),
    ];
    for (saver, key) in savers {
        let checkpoint = checkpoint_with(json!({"a": floats}));
        let mut meta = metadata(Source::Loop, 0, "");
        meta.extra.insert("score".into(), floats.clone());
        let config =
            saver.put(&root, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
        let writes =
            [("a".into(), floats.clone()), ("b".into(), json!({"$python_float": "Infinity"}))];
        saver.put_writes(&config, &writes, "task", "").await.unwrap();
        let tuple = saver.get_tuple(&root).await.unwrap().unwrap();
        assert_eq!(tuple.checkpoint.channel_values["a"], nulls);
        assert_eq!(tuple.metadata.extra["score"], nulls);
        assert_eq!(tuple.pending_writes[0].2, nulls);
        assert_eq!(tuple.pending_writes[1].2, json!(null));
        let key = common::keys_containing(&url, &thread)
            .await
            .into_iter()
            .find(|found| found.starts_with(&key))
            .unwrap();
        let stored: String = raw(&url, redis::cmd("HGET").arg(key).arg("metadata")).await;
        assert!(stored.contains("\"score\":[null,null,1.5]"), "{stored}");
        saver.delete_thread(&thread).await.unwrap();
    }
}
