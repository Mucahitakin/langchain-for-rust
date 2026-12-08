// Checks every node cache must pass, with Python LangGraph's `BaseCache`
// semantics. Included by the cache tests of this crate and of the SQLite and
// Redis crates. Uses the real clock: Redis expires entries by itself.

/// Runs the shared checks. `clears_children` says whether clearing a
/// namespace also clears the namespaces under it (Python's `RedisCache`
/// matches by prefix; the in-memory and SQLite caches match exactly).
#[allow(dead_code)]
async fn check_cache(cache: &dyn Cache, clears_children: bool) {
    use std::collections::HashMap;
    use std::time::Duration;

    use serde_json::json;

    let key = |ns: &[&str], key: &str| -> FullKey {
        (ns.iter().map(|s| (*s).to_owned()).collect(), key.to_owned())
    };
    let space = |ns: &[&str]| -> Namespace { ns.iter().map(|s| (*s).to_owned()).collect() };
    assert!(cache.get(&[]).await.unwrap().is_empty());
    assert!(cache.get(&[key(&["a"], "missing")]).await.unwrap().is_empty());

    let tricky = json!({"text": "ğ'; DROP TABLE cache; --", "big": u64::MAX, "f": 1.5});
    cache
        .set(HashMap::from([
            (key(&["a"], "1"), (tricky.clone(), None)),
            (key(&["a"], "2"), (json!([1, 2]), Some(Duration::from_secs(60)))),
            (key(&["a", "b"], "1"), (json!("child"), None)),
            (key(&["a*"], "1"), (json!(null), None)),
            (key(&["x:y"], "k:*"), (json!(true), None)),
            (key(&[], "root"), (json!(0), None)),
        ]))
        .await
        .unwrap();
    let all = [
        key(&["a"], "1"),
        key(&["a"], "2"),
        key(&["a", "b"], "1"),
        key(&["a*"], "1"),
        key(&["x:y"], "k:*"),
        key(&[], "root"),
        key(&["a"], "missing"),
    ];
    let found = cache.get(&all).await.unwrap();
    assert_eq!(found.len(), 6, "{found:?}");
    assert_eq!(found[&key(&["a"], "1")], tricky);
    assert_eq!(found[&key(&["a"], "2")], json!([1, 2]));
    assert_eq!(found[&key(&["a*"], "1")], json!(null));
    assert_eq!(found[&key(&["x:y"], "k:*")], json!(true));

    // A later write replaces the value.
    cache.set(HashMap::from([(key(&["a"], "1"), (json!({"v": 2}), None))])).await.unwrap();
    assert_eq!(cache.get(&[key(&["a"], "1")]).await.unwrap()[&key(&["a"], "1")], json!({"v": 2}));

    // Expired entries are never returned.
    cache
        .set(HashMap::from([(key(&["t"], "short"), (json!(1), Some(Duration::from_millis(300))))]))
        .await
        .unwrap();
    assert_eq!(cache.get(&[key(&["t"], "short")]).await.unwrap().len(), 1);
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert!(cache.get(&[key(&["t"], "short")]).await.unwrap().is_empty());

    // Clearing a namespace leaves the others ("a*" is not a pattern).
    cache.clear(Some(&[space(&["a"])])).await.unwrap();
    let found = cache.get(&all).await.unwrap();
    assert!(!found.contains_key(&key(&["a"], "1")) && !found.contains_key(&key(&["a"], "2")));
    assert_eq!(found.contains_key(&key(&["a", "b"], "1")), !clears_children);
    assert!(found.contains_key(&key(&["a*"], "1")));
    assert!(found.contains_key(&key(&["x:y"], "k:*")));

    cache.clear(None).await.unwrap();
    assert!(cache.get(&all).await.unwrap().is_empty());
}
