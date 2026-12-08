// Checks every checkpoint saver must pass, with Python LangGraph's
// `BaseCheckpointSaver` semantics. Included by the saver tests of the
// SQLite, PostgreSQL, MongoDB and Redis crates.

/// A checkpoint with these channel values, versions `1` for each.
#[allow(dead_code)]
fn checkpoint_with(values: serde_json::Value) -> Checkpoint {
    let mut checkpoint = Checkpoint::empty();
    checkpoint.channel_values = values.as_object().cloned().unwrap_or_default();
    checkpoint.channel_versions = checkpoint
        .channel_values
        .keys()
        .map(|k| (k.clone(), next_version(None)))
        .collect();
    checkpoint
}

#[allow(dead_code)]
fn metadata(source: Source, step: i64, tag: &str) -> CheckpointMetadata {
    let mut metadata = CheckpointMetadata {
        source: Some(source),
        step: Some(step),
        parents: Some(Default::default()),
        ..CheckpointMetadata::default()
    };
    metadata.extra.insert("tag".into(), tag.into());
    metadata
}

/// Puts, reads, lists and deletes like Python's savers. Thread identifiers
/// get `prefix` so that runs against a shared server do not meet. `shallow`
/// savers keep only the latest checkpoint of each thread and namespace.
#[allow(dead_code)]
async fn check_saver_with(saver: &dyn CheckpointSaver, prefix: &str, shallow: bool) {
    use serde_json::json;

    let thread = format!("{prefix}a' OR '1'='1:*");
    let root = CheckpointConfig::new(thread.clone());
    let child = CheckpointConfig { checkpoint_ns: Some("n:1|x".into()), ..root.clone() };
    let other = CheckpointConfig::new(format!("{prefix}b"));
    assert!(saver.get_tuple(&root).await.unwrap().is_none());
    assert!(saver.list(Some(&root), &ListOptions::default()).await.unwrap().is_empty());

    // First checkpoint: every channel is new.
    let tricky = json!({
        "text": "ğ'; DROP TABLE checkpoints; --",
        "n": 1.5,
        "big": u64::MAX,
        "neg": -3,
        "list": [null, true, {"k": "v"}],
    });
    let first = checkpoint_with(tricky.clone());
    let first_config = saver
        .put(&root, &first, &metadata(Source::Input, -1, prefix), &first.channel_versions)
        .await
        .unwrap();
    assert_eq!(first_config.checkpoint_id.as_deref(), Some(first.id.as_str()));
    assert_eq!(first_config.ns(), "");

    // Second checkpoint: only `n` changes and `big` is gone.
    let mut second = first.clone();
    second.id = uuid6(0);
    second.channel_values.insert("n".into(), json!(2));
    second.channel_values.remove("big");
    let n_version = saver.get_next_version(Some(&first.channel_versions["n"]));
    assert!(n_version > first.channel_versions["n"]);
    second.channel_versions.insert("n".into(), n_version.clone());
    let big_version = saver.get_next_version(Some(&first.channel_versions["big"]));
    second.channel_versions.insert("big".into(), big_version.clone());
    second.versions_seen.insert("node".into(), first.channel_versions.clone());
    second.updated_channels = Some(vec!["big".into(), "n".into()]);
    let new_versions: ChannelVersions =
        [("n".to_owned(), n_version), ("big".to_owned(), big_version)].into();
    let mut loop_meta = metadata(Source::Loop, 0, prefix);
    loop_meta.run_id = Some("run-1".into());
    loop_meta.extra.insert("score".into(), json!(3));
    let second_config = saver.put(&first_config, &second, &loop_meta, &new_versions).await.unwrap();

    let child_checkpoint = checkpoint_with(json!({"c": 1}));
    saver
        .put(&child, &child_checkpoint, &metadata(Source::Loop, 0, prefix), &child_checkpoint.channel_versions)
        .await
        .unwrap();
    let other_checkpoint = checkpoint_with(json!({"o": 1}));
    saver
        .put(&other, &other_checkpoint, &metadata(Source::Input, -1, prefix), &other_checkpoint.channel_versions)
        .await
        .unwrap();

    let latest = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(latest.config, second_config);
    assert_eq!(latest.checkpoint, second);
    assert_eq!(latest.metadata, loop_meta);
    assert!(latest.pending_writes.is_empty());
    if !shallow {
        assert_eq!(latest.parent_config.as_ref(), Some(&first_config));
        let older = saver.get_tuple(&first_config).await.unwrap().unwrap();
        assert_eq!(older.checkpoint, first);
        assert_eq!(older.checkpoint.channel_values["big"], json!(u64::MAX));
        assert_eq!(older.parent_config, None);
    }
    assert!(saver.get_tuple(&root.clone().with_checkpoint_id(other_checkpoint.id.clone())).await.unwrap().is_none());
    assert_eq!(
        saver.get_tuple(&child).await.unwrap().unwrap().checkpoint.channel_values["c"],
        json!(1)
    );

    // Writes: regular ones keep their first value, special ones are
    // replaced; they come back by task path, task and index.
    let writes = |pairs: &[(&str, serde_json::Value)]| -> Vec<(String, serde_json::Value)> {
        pairs.iter().map(|(c, v)| ((*c).to_owned(), v.clone())).collect()
    };
    saver.put_writes(&second_config, &writes(&[("x", json!(1)), ("y", json!(null))]), "t2", "~b").await.unwrap();
    saver.put_writes(&second_config, &writes(&[("x", json!(9)), (INTERRUPT, json!([1]))]), "t2", "~b").await.unwrap();
    saver.put_writes(&second_config, &writes(&[(INTERRUPT, json!([2])), (ERROR, json!("e"))]), "t2", "~b").await.unwrap();
    saver.put_writes(&second_config, &writes(&[("z", json!("ğ"))]), "t1", "~a").await.unwrap();
    let pending = saver.get_tuple(&root).await.unwrap().unwrap().pending_writes;
    let expected: Vec<PendingWrite> = vec![
        ("t1".into(), "z".into(), json!("ğ")),
        ("t2".into(), ERROR.into(), json!("e")),
        ("t2".into(), INTERRUPT.into(), json!([2])),
        ("t2".into(), "x".into(), json!(1)),
        ("t2".into(), "y".into(), json!(null)),
    ];
    let mut sorted = pending.clone();
    sorted.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    assert_eq!(sorted, expected, "writes of the latest checkpoint");
    assert_eq!(pending[0].0, "t1", "writes are ordered by task path");
    if !shallow {
        assert!(saver.get_tuple(&first_config).await.unwrap().unwrap().pending_writes.is_empty());
    }

    // Listing.
    let all = ListOptions::default();
    let listed = saver.list(Some(&root), &all).await.unwrap();
    let ids: Vec<&str> = listed.iter().map(|t| t.checkpoint.id.as_str()).collect();
    if shallow {
        assert_eq!(ids, [second.id.as_str()]);
    } else {
        assert_eq!(ids, [second.id.as_str(), first.id.as_str()]);
        assert_eq!(listed[0].pending_writes.len(), 5);
        assert_eq!(saver.list(Some(&root), &ListOptions::limit(1)).await.unwrap().len(), 1);
        let before = ListOptions { before: Some(second_config.clone()), ..ListOptions::default() };
        let older = saver.list(Some(&root), &before).await.unwrap();
        assert_eq!(older.iter().map(|t| t.checkpoint.id.as_str()).collect::<Vec<_>>(), [first.id.as_str()]);
        let filter = |f: serde_json::Value| ListOptions { filter: f.as_object().cloned(), ..ListOptions::default() };
        let loops = saver.list(Some(&root), &filter(json!({"source": "loop", "step": 0}))).await.unwrap();
        assert_eq!(loops.iter().map(|t| t.checkpoint.id.as_str()).collect::<Vec<_>>(), [second.id.as_str()]);
        assert_eq!(saver.list(Some(&root), &filter(json!({"run_id": "run-1", "score": 3}))).await.unwrap().len(), 1);
        assert!(saver.list(Some(&root), &filter(json!({"source": "update"}))).await.unwrap().is_empty());
        // Every namespace of the thread, then every thread.
        let any_ns = CheckpointConfig { checkpoint_ns: None, ..root.clone() };
        assert_eq!(saver.list(Some(&any_ns), &all).await.unwrap().len(), 3);
        let tagged = saver.list(None, &filter(json!({"tag": prefix, "source": "input"}))).await.unwrap();
        let threads: std::collections::BTreeSet<&str> = tagged.iter().map(|t| t.config.thread_id.as_str()).collect();
        assert!(threads.contains(thread.as_str()) && threads.contains(other.thread_id.as_str()));
    }
    assert!(saver.list(Some(&root), &ListOptions::limit(0)).await.unwrap().is_empty());

    // Putting the same identifier again replaces it.
    let mut again = second.clone();
    again.channel_values.insert("text".into(), json!("changed"));
    let text_version = saver.get_next_version(Some(&second.channel_versions["text"]));
    again.channel_versions.insert("text".into(), text_version.clone());
    saver.put(&first_config, &again, &loop_meta, &[("text".to_owned(), text_version)].into()).await.unwrap();
    let replaced = saver.get_tuple(&root).await.unwrap().unwrap();
    assert_eq!(replaced.checkpoint.channel_values["text"], json!("changed"));
    if !shallow {
        assert_eq!(saver.list(Some(&root), &all).await.unwrap().len(), 2);
    }

    saver.delete_thread(&thread).await.unwrap();
    saver.delete_thread("never-used").await.unwrap();
    assert!(saver.get_tuple(&root).await.unwrap().is_none());
    assert!(saver.get_tuple(&first_config).await.unwrap().is_none());
    assert!(saver.list(Some(&root), &all).await.unwrap().is_empty());
    assert!(saver.get_tuple(&child).await.unwrap().is_none());
    assert!(saver.get_tuple(&other).await.unwrap().is_some());
    saver.delete_thread(&other.thread_id).await.unwrap();
}

/// [`check_saver_with`] for savers that keep every checkpoint.
#[allow(dead_code)]
async fn check_saver(saver: &dyn CheckpointSaver, prefix: &str) {
    check_saver_with(saver, prefix, false).await;
}
