// Python's `langgraph.checkpoint.conformance` checks of `copy_thread`,
// `delete_for_runs` and `prune`. Included by the saver tests; needs
// `saver_checks.rs` included first. Thread identifiers get `prefix`.

/// Python conformance `_setup_source_thread` / `_setup_thread`: `n`
/// checkpoints in a chain per namespace, step `i`, value `{"step": i}`.
#[allow(dead_code)]
async fn chain(
    saver: &dyn CheckpointSaver,
    thread: &str,
    namespaces: &[&str],
    n: i64,
) -> Vec<CheckpointConfig> {
    let mut stored = Vec::new();
    for ns in namespaces {
        let mut parent: Option<CheckpointConfig> = None;
        for i in 0..n {
            let mut config = CheckpointConfig::new(thread);
            config.checkpoint_ns = Some((*ns).to_owned());
            config.checkpoint_id = parent.as_ref().and_then(|p| p.checkpoint_id.clone());
            let checkpoint = checkpoint_with(serde_json::json!({ "step": i }));
            let saved = saver
                .put(
                    &config,
                    &checkpoint,
                    &metadata(Source::Loop, i, ""),
                    &checkpoint.channel_versions,
                )
                .await
                .unwrap();
            parent = Some(saved.clone());
            stored.push(saved);
        }
    }
    stored
}

#[allow(dead_code)]
async fn listed(saver: &dyn CheckpointSaver, thread: &str, ns: &str) -> Vec<CheckpointTuple> {
    let mut config = CheckpointConfig::new(thread);
    config.checkpoint_ns = Some(ns.to_owned());
    saver.list(Some(&config), &ListOptions::default()).await.unwrap()
}

#[allow(dead_code)]
fn ids(tuples: &[CheckpointTuple]) -> Vec<String> {
    tuples.iter().map(|t| t.checkpoint.id.clone()).collect()
}

#[allow(dead_code)]
async fn with_run(
    saver: &dyn CheckpointSaver,
    thread: &str,
    run: &str,
    ns: &str,
    parent: Option<&CheckpointConfig>,
) -> CheckpointConfig {
    let mut config = CheckpointConfig::new(thread);
    config.checkpoint_ns = Some(ns.to_owned());
    config.checkpoint_id = parent.and_then(|p| p.checkpoint_id.clone());
    let checkpoint = Checkpoint::empty();
    let metadata =
        CheckpointMetadata { run_id: Some(run.to_owned()), ..CheckpointMetadata::default() };
    saver.put(&config, &checkpoint, &metadata, &ChannelVersions::new()).await.unwrap()
}

#[allow(dead_code)]
fn run_ids(tuples: &[CheckpointTuple]) -> Vec<String> {
    tuples.iter().filter_map(|t| t.metadata.run_id.clone()).collect()
}

/// Python `test_copy_thread.py`.
#[allow(dead_code)]
async fn check_copy_thread(saver: &dyn CheckpointSaver, prefix: &str) {
    use serde_json::json;
    let (src, dst) = (format!("{prefix}copy-src"), format!("{prefix}copy-dst"));
    let stored = chain(saver, &src, &["", "child:1"], 3).await;
    saver.put_writes(&stored[2], &[("ch".into(), json!("write_val"))], "task-1", "").await.unwrap();
    saver.copy_thread(&src, &dst).await.unwrap();
    for ns in ["", "child:1"] {
        let (from, to) = (listed(saver, &src, ns).await, listed(saver, &dst, ns).await);
        assert_eq!(to.len(), 3, "{ns}");
        // Same checkpoints, newest first, same values, metadata and parents.
        assert_eq!(ids(&from), ids(&to));
        for (a, b) in from.iter().zip(&to) {
            assert_eq!(a.checkpoint.channel_values, b.checkpoint.channel_values);
            assert_eq!(a.metadata, b.metadata);
            assert_eq!(
                a.parent_config.as_ref().map(|p| &p.checkpoint_id),
                b.parent_config.as_ref().map(|p| &p.checkpoint_id)
            );
            assert_eq!(b.config.thread_id, dst);
        }
    }
    let latest = saver.get_tuple(&CheckpointConfig::new(dst.as_str())).await.unwrap().unwrap();
    assert_eq!(latest.pending_writes, [("task-1".into(), "ch".into(), json!("write_val"))]);
    // The source is unchanged, and a missing source copies nothing.
    assert_eq!(listed(saver, &src, "").await.len(), 3);
    let (none, empty) = (format!("{prefix}copy-none"), format!("{prefix}copy-empty"));
    saver.copy_thread(&none, &empty).await.unwrap();
    assert!(listed(saver, &empty, "").await.is_empty());
}

/// Python `test_delete_for_runs.py`.
#[allow(dead_code)]
async fn check_delete_for_runs(saver: &dyn CheckpointSaver, prefix: &str) {
    use serde_json::json;
    let thread = format!("{prefix}runs");
    let first = with_run(saver, &thread, "run-1", "", None).await;
    let second = with_run(saver, &thread, "run-2", "", Some(&first)).await;
    let third = with_run(saver, &thread, "run-3", "", Some(&second)).await;
    let _ = with_run(saver, &thread, "run-1", "child:1", None).await;
    saver.put_writes(&first, &[("ch".into(), json!("val"))], "task-1", "").await.unwrap();
    saver.delete_for_runs(&[]).await.unwrap();
    saver.delete_for_runs(&["run-missing".into()]).await.unwrap();
    assert_eq!(listed(saver, &thread, "").await.len(), 3);
    saver.delete_for_runs(&["run-1".into(), "run-2".into()]).await.unwrap();
    assert_eq!(run_ids(&listed(saver, &thread, "").await), ["run-3"]);
    assert!(listed(saver, &thread, "child:1").await.is_empty());
    assert!(saver.get_tuple(&first).await.unwrap().is_none());
    assert!(saver.get_tuple(&third).await.unwrap().is_some());
}

/// Python `test_prune.py`; with `postgres_rules`, also `PostgresSaver`'s:
/// kept checkpoints lose deleted parents, and `keep_latest` refuses threads
/// with a `DeltaChannel`.
#[allow(dead_code)]
async fn check_prune(saver: &dyn CheckpointSaver, prefix: &str, postgres_rules: bool) {
    use serde_json::json;
    let (one, two) = (format!("{prefix}prune-1"), format!("{prefix}prune-2"));
    let first = chain(saver, &one, &["", "child:1"], 3).await;
    let second = chain(saver, &two, &[""], 2).await;
    saver.put_writes(&first[2], &[("ch".into(), json!("val"))], "task-1", "").await.unwrap();
    saver.prune(&[], PruneStrategy::KeepLatest).await.unwrap();
    saver.prune(&[format!("{prefix}prune-none")], PruneStrategy::KeepLatest).await.unwrap();
    let before = ids(&listed(saver, &two, "").await);
    saver.prune(std::slice::from_ref(&one), PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(ids(&listed(saver, &two, "").await), before, "other threads stay");
    for (ns, head) in [("", &first[2]), ("child:1", &first[5])] {
        let left = listed(saver, &one, ns).await;
        assert_eq!(left.len(), 1, "{ns}");
        assert_eq!(left[0].config.checkpoint_id, head.checkpoint_id);
        if postgres_rules {
            // Its parent is gone, so it has none.
            assert_eq!(left[0].parent_config, None);
        }
    }
    let latest = saver.get_tuple(&CheckpointConfig::new(one.as_str())).await.unwrap().unwrap();
    assert_eq!(latest.pending_writes, [("task-1".into(), "ch".into(), json!("val"))]);
    assert_eq!(latest.checkpoint.channel_values["step"], json!(2));
    saver.prune(&[one.clone(), two.clone()], PruneStrategy::KeepLatest).await.unwrap();
    assert_eq!(ids(&listed(saver, &two, "").await), [second[1].checkpoint_id.clone().unwrap()]);
    saver.prune(std::slice::from_ref(&one), PruneStrategy::Delete).await.unwrap();
    assert!(listed(saver, &one, "").await.is_empty());
    assert!(listed(saver, &one, "child:1").await.is_empty());

    if !postgres_rules {
        return;
    }
    // A thread with a DeltaChannel is refused, and nothing is pruned.
    let delta = format!("{prefix}prune-delta");
    let _ = chain(saver, &delta, &[""], 2).await;
    let mut config = CheckpointConfig::new(delta.as_str());
    config.checkpoint_id = listed(saver, &delta, "").await[0].config.checkpoint_id.clone();
    let mut checkpoint = checkpoint_with(json!({ "items": { "__delta_snapshot__": [1] } }));
    checkpoint.id = uuid6(-1);
    let mut meta = metadata(Source::Loop, 2, "");
    meta.extra.insert("counters_since_delta_snapshot".into(), json!({"items": [0, 1]}));
    saver.put(&config, &checkpoint, &meta, &checkpoint.channel_versions).await.unwrap();
    let error =
        saver.prune(&[two.clone(), delta.clone()], PruneStrategy::KeepLatest).await.unwrap_err();
    assert!(
        error.to_string().ends_with(&format!(
            "keep_latest can't prune threads that use a DeltaChannel: {delta}"
        )),
        "{error}"
    );
    assert_eq!(listed(saver, &delta, "").await.len(), 3);
    saver.prune(&[two, delta.clone()], PruneStrategy::Delete).await.unwrap();
    assert!(listed(saver, &delta, "").await.is_empty());
}

/// All three, with `PostgresSaver`'s `prune` rules.
#[allow(dead_code)]
async fn check_maintenance(saver: &dyn CheckpointSaver, prefix: &str) {
    check_copy_thread(saver, prefix).await;
    check_delete_for_runs(saver, prefix).await;
    check_prune(saver, prefix, true).await;
}
