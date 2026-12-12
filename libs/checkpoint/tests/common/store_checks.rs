// Checks every store must pass, with Python LangGraph's store semantics.
// Included by the store conformance tests of this crate and of the
// PostgreSQL and SQLite crates; the including file defines
// `each(config, check)`, which runs `check` on every store under test with a
// clock starting at 1000 ms.

fn ns(parts: &[&str]) -> Vec<String> {
    parts.iter().map(|p| (*p).to_owned()).collect()
}

fn keys(found: &[SearchItem]) -> Vec<&str> {
    found.iter().map(|f| f.item.key.as_str()).collect()
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn indexed() -> StoreConfig {
    let embeddings = Arc::new(HashEmbeddings::new(256));
    StoreConfig::default().with_index(IndexConfig::new(embeddings).with_fields(["text"]))
}

fn expiring(omit_expired: bool) -> StoreConfig {
    StoreConfig::default().with_ttl(
        TtlConfig::default()
            .with_default_ttl(Duration::from_millis(100))
            .with_omit_expired(omit_expired),
    )
}

#[tokio::test]
async fn put_get_delete_and_prefix_isolation() {
    each(StoreConfig::default, async |store, clock| {
        let tricky = json!({"text": "ğ'; DROP TABLE langgraph_store_items; --"});
        for (namespace, key) in [
            (ns(&["a"]), "1"),
            (ns(&["a", "x"]), "2"),
            (ns(&["ab"]), "3"),
            (ns(&["%"]), "4"),
            (ns(&["a_"]), "5"),
            (ns(&["a\u{1}"]), "6"),
        ] {
            store.put(&namespace, key, tricky.clone()).await.unwrap();
        }
        let item = store.get(&ns(&["a"]), "1").await.unwrap().unwrap();
        assert_eq!((item.value, item.created_at_ms), (tricky.clone(), 1000));
        let found = |prefix: Vec<String>| async move {
            let items = store.search(&prefix, 10, 0).await.unwrap();
            items.into_iter().map(|i| i.key).collect::<Vec<_>>()
        };
        assert_eq!(found(ns(&["a"])).await, ["1", "2"]);
        assert_eq!(found(ns(&["%"])).await, ["4"]);
        assert_eq!(found(ns(&["a_"])).await, ["5"]);
        assert_eq!(found(ns(&["a", "x"])).await, ["2"]);
        assert_eq!(found(ns(&[])).await.len(), 6);
        assert!(found(ns(&["a", "x", "y"])).await.is_empty());

        clock.store(2000, Ordering::SeqCst);
        store.put(&ns(&["a"]), "1", json!({"v": 2})).await.unwrap();
        let item = store.get(&ns(&["a"]), "1").await.unwrap().unwrap();
        assert_eq!(
            (item.value, item.created_at_ms, item.updated_at_ms),
            (json!({"v": 2}), 1000, 2000)
        );
        // Most recently updated first, as Python's persistent stores.
        assert_eq!(found(ns(&["a"])).await, ["1", "2"]);
        clock.store(3000, Ordering::SeqCst);
        store.put(&ns(&["a", "x"]), "2", json!({})).await.unwrap();
        assert_eq!(found(ns(&["a"])).await, ["2", "1"]);

        store.delete(&ns(&["a"]), "1").await.unwrap();
        store.delete(&ns(&["a"]), "missing").await.unwrap();
        assert!(store.get(&ns(&["a"]), "1").await.unwrap().is_none());
        assert!(store.get(&ns(&["ab"]), "3").await.unwrap().is_some());
    })
    .await;
}

#[tokio::test]
async fn namespaces_and_values_are_validated_like_python() {
    each(StoreConfig::default, async |store, _| {
        for bad in [ns(&[]), ns(&["a.b"]), ns(&[""]), ns(&["a\u{0}"]), ns(&["langgraph"])] {
            assert!(store.put(&bad, "k", json!({})).await.is_err(), "{bad:?}");
        }
        assert!(store.put(&ns(&["ok"]), "k", json!("not an object")).await.is_err());
        assert!(store.put(&ns(&["ok"]), "k", json!([1])).await.is_err());
        assert!(store.get(&ns(&["a.b"]), "k").await.is_err());
        assert!(store.delete(&ns(&[""]), "k").await.is_err());
        assert!(store.search_with(&SearchQuery::new(["a.b"])).await.is_err());
        // Reads may use the root "langgraph" label; only writes may not.
        assert!(store.get(&ns(&["langgraph"]), "k").await.unwrap().is_none());
        let bad_op = SearchQuery::new(["ok"]).filter(object(json!({"a": {"$in": [1]}})));
        assert!(store.search_with(&bad_op).await.is_err());
        assert!(store.list_namespaces(&ListNamespacesOp::new().prefix(["a.b"])).await.is_err());
    })
    .await;
}

#[tokio::test]
async fn keys_sort_by_bytes() {
    each(StoreConfig::default, async |store, _| {
        for key in ["b", "B", "a", "é", "Z"] {
            store.put(&ns(&["k"]), key, json!({})).await.unwrap();
        }
        let items = store.search(&ns(&["k"]), 10, 0).await.unwrap();
        let got: Vec<_> = items.iter().map(|i| i.key.as_str()).collect();
        assert_eq!(got, ["B", "Z", "a", "b", "é"]);
    })
    .await;
}

/// A NUL character in a filter is a character like any other, except to
/// PostgreSQL, which refuses it.
async fn nul_filters_match(store: &dyn Store) {
    store.put(&ns(&["nul"]), "k", json!({"kind": "a"})).await.unwrap();
    let query = |filter: Value| SearchQuery::new(["nul"]).filter(object(filter));
    let equal = store.search_with(&query(json!({"kind": "a\u{0}"}))).await.unwrap();
    assert!(equal.is_empty());
    let other = store.search_with(&query(json!({"kind": {"$ne": "a\u{0}"}}))).await.unwrap();
    assert_eq!(keys(&other), ["k"]);
}

#[tokio::test]
async fn filter_and_pagination() {
    each(StoreConfig::default, async |store, _| {
        for i in 0..6 {
            let kind = if i % 2 == 0 { "even" } else { "odd" };
            let value =
                json!({"kind": kind, "i": i, "meta": {"n": i, "tag": "t"}, "list": [i, "x"]});
            store.put(&ns(&["n"]), &format!("k{i}"), value).await.unwrap();
        }
        store.put(&ns(&["n"]), "zfloat", json!({"kind": "odd", "i": 1.5})).await.unwrap();
        // Python stores accept only mappings: a scalar value is refused.
        assert!(store.put(&ns(&["n"]), "scalar", json!("even")).await.is_err());
        let page = store.search(&ns(&["n"]), 2, 1).await.unwrap();
        assert_eq!(page.iter().map(|i| i.key.as_str()).collect::<Vec<_>>(), ["k1", "k2"]);

        let search = |filter: Value| async move {
            let query = SearchQuery::new(["n"]).filter(object(filter));
            let found = store.search_with(&query).await.unwrap();
            found.into_iter().map(|f| f.item.key).collect::<Vec<_>>()
        };
        assert_eq!(search(json!({"kind": "even"})).await, ["k0", "k2", "k4"]);
        let query = SearchQuery::new(["n"]).filter(object(json!({"kind": "even"})));
        let found = store.search_with(&query.offset(1).limit(1)).await.unwrap();
        assert_eq!((keys(&found), found[0].score), (vec!["k2"], None));
        assert_eq!(search(json!({"kind": "even", "i": 4})).await, ["k4"]);
        // Numbers compare by value, as in Python and JSONB.
        assert_eq!(search(json!({"i": 1.0})).await, ["k1"]);
        assert_eq!(search(json!({"i": {"$gt": 1, "$lte": 3}})).await, ["k2", "k3", "zfloat"]);
        assert_eq!(search(json!({"i": {"$gte": 4}})).await, ["k4", "k5"]);
        assert_eq!(search(json!({"i": {"$lt": 1}})).await, ["k0"]);
        assert_eq!(search(json!({"kind": {"$ne": "odd"}})).await, ["k0", "k2", "k4"]);
        assert_eq!(
            search(json!({"kind": {"$eq": "odd"}, "i": {"$ne": 1}})).await,
            ["k3", "k5", "zfloat"]
        );
        // A missing field is null: it differs from everything else.
        assert_eq!(search(json!({"meta": {"$ne": null}})).await.len(), 6);
        assert_eq!(search(json!({"meta": null})).await, ["zfloat"]);
        // Nested objects match partially; arrays element by element.
        assert_eq!(search(json!({"meta": {"n": 2}})).await, ["k2"]);
        assert_eq!(search(json!({"meta": {"tag": "t", "n": {"$gt": 3}}})).await, ["k4", "k5"]);
        assert_eq!(search(json!({"list": [3, "x"]})).await, ["k3"]);
        assert!(search(json!({"list": [3]})).await.is_empty());
        assert!(search(json!({"meta": {"$eq": {"n": 2}}})).await.is_empty());
        assert!(store.search_with(&SearchQuery::new(["n"]).limit(0)).await.unwrap().is_empty());
        let paged = SearchQuery::new(["n"]).filter(object(json!({"i": {"$gt": 0}}))).offset(2);
        assert_eq!(keys(&store.search_with(&paged.limit(2)).await.unwrap()), ["k3", "k4"]);
        // 1 and 1.0 are equal (Python `==`, JSONB); booleans are not numbers.
        store.put(&ns(&["eq"]), "int", json!({"i": 1})).await.unwrap();
        store.put(&ns(&["eq"]), "flt", json!({"i": 1.0})).await.unwrap();
        let one = SearchQuery::new(["eq"]).filter(object(json!({"i": 1})));
        assert_eq!(keys(&store.search_with(&one).await.unwrap()), ["flt", "int"]);
        let yes = SearchQuery::new(["eq"]).filter(object(json!({"i": true})));
        assert!(store.search_with(&yes).await.unwrap().is_empty());
    })
    .await;
}

#[tokio::test]
async fn semantic_search_ranks_by_similarity() {
    each(indexed, async |store, _| {
        let text = |t: &str| json!({"text": t});
        let animals = ns(&["docs"]);
        store.put(&animals, "dog", text("dogs bark loudly at night")).await.unwrap();
        store.put(&animals, "cat", text("cats purr softly on the mat")).await.unwrap();
        store.put(&animals, "stock", text("the stock market fell sharply")).await.unwrap();
        let off = PutOptions { index: Indexing::Off, ..Default::default() };
        store.put_with(&animals, "hidden", text("cats purr softly"), off).await.unwrap();
        let other =
            PutOptions { index: Indexing::Fields(vec!["title".into()]), ..Default::default() };
        let value = json!({"title": "cats purr", "text": "unrelated"});
        store.put_with(&animals, "titled", value, other).await.unwrap();
        store.put(&ns(&["docsx"]), "cat", text("cats purr softly on the mat")).await.unwrap();

        let query = SearchQuery::new(["docs"]).query("cats purr softly");
        let found = store.search_with(&query).await.unwrap();
        // "titled" embeds only its title, which shares more of its words with the query.
        assert_eq!(keys(&found)[..2], ["titled", "cat"]);
        assert_eq!(keys(&found).last(), Some(&"hidden"));
        assert_eq!(found.len(), 5);
        assert!(found[0].score.unwrap() > found[2].score.unwrap());
        assert!(found[..4].iter().all(|f| f.score.is_some()));
        assert_eq!(found[4].score, None);

        let page = store.search_with(&query.clone().offset(1).limit(1)).await.unwrap();
        assert_eq!(keys(&page), ["cat"]);
        let stock = object(json!({"text": "the stock market fell sharply"}));
        let filtered = store.search_with(&query.clone().filter(stock)).await.unwrap();
        assert_eq!(keys(&filtered), ["stock"]);
        let plain = store.search_with(&SearchQuery::new(["docs"])).await.unwrap();
        assert!(plain.iter().all(|f| f.score.is_none()));

        // Each array element is embedded separately; the best one counts.
        let many =
            PutOptions { index: Indexing::Fields(vec!["parts[*].t".into()]), ..Default::default() };
        let value = json!({"parts": [{"t": "the stock market"}, {"t": "cats purr softly"}]});
        store.put_with(&ns(&["multi"]), "m", value, many).await.unwrap();
        store.put(&ns(&["multi"]), "n", text("dogs bark")).await.unwrap();
        let multi = SearchQuery::new(["multi"]).query("cats purr softly");
        let found = store.search_with(&multi).await.unwrap();
        assert_eq!(keys(&found), ["m", "n"]);
        assert!((found[0].score.unwrap() - 1.0).abs() < 1e-4);
    })
    .await;
}

#[tokio::test]
async fn embedding_dimensions_are_checked() {
    let config = || {
        let embeddings = Arc::new(HashEmbeddings::new(8));
        StoreConfig::default().with_index(IndexConfig::new(embeddings).with_dims(16))
    };
    each(config, async |store, _| {
        assert!(store.put(&ns(&["d"]), "k", json!({"a": "b"})).await.is_err());
        let off = PutOptions { index: Indexing::Off, ..Default::default() };
        store.put_with(&ns(&["d"]), "k", json!({"a": "b"}), off).await.unwrap();
        assert!(store.search_with(&SearchQuery::new(["d"]).query("b")).await.is_err());
    })
    .await;
}

#[tokio::test]
async fn query_without_index_is_unranked() {
    each(StoreConfig::default, async |store, _| {
        store.put(&ns(&["d"]), "b", json!({"t": "x"})).await.unwrap();
        store.put(&ns(&["d"]), "a", json!({"t": "y"})).await.unwrap();
        let found = store.search_with(&SearchQuery::new(["d"]).query("x")).await.unwrap();
        assert_eq!(keys(&found), ["a", "b"]);
        assert!(found.iter().all(|f| f.score.is_none()));
    })
    .await;
}

#[tokio::test]
async fn ttl_expires_and_refreshes_on_read() {
    each(
        || expiring(true),
        async |store, clock| {
            assert!(store.supports_ttl());
            assert!(store.ttl_config().unwrap().omit_expired);
            let at = |ms: u64| clock.store(ms, Ordering::SeqCst);
            let space = ns(&["t"]);
            let put = |key: &'static str, ttl: Ttl| {
                let space = space.clone();
                async move {
                    let options = PutOptions { ttl, ..Default::default() };
                    store.put_with(&space, key, json!({"k": key}), options).await.unwrap();
                }
            };
            put("a", Ttl::Default).await;
            put("b", Ttl::Never).await;
            put("c", Ttl::After(Duration::from_millis(10))).await;

            at(1050);
            assert!(store.get(&space, "c").await.unwrap().is_none());
            assert!(store.get(&space, "a").await.unwrap().is_some()); // now expires at 1150
            assert!(store.get_with(&space, "a", Some(false)).await.unwrap().is_some());
            at(1140);
            let query = SearchQuery::new(["t"]);
            assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["a", "b"]); // 1240
            at(1230);
            let unrefreshed = query.clone().refresh_ttl(false);
            assert_eq!(keys(&store.search_with(&unrefreshed).await.unwrap()), ["a", "b"]);
            at(1245);
            assert!(store.get(&space, "a").await.unwrap().is_none());
            assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["b"]);
            // Reads no longer delete, so the sweep finds "a" and "c".
            assert_eq!(store.sweep().await.unwrap(), 2);
            assert_eq!(store.sweep().await.unwrap(), 0);
            assert!(store.get(&space, "a").await.unwrap().is_none());
            assert_eq!(keys(&store.search_with(&query).await.unwrap()), ["b"]);

            // A rewrite keeps the creation time and sets the new expiry.
            at(1300);
            put("d", Ttl::After(Duration::from_millis(5))).await;
            at(1400);
            put("d", Ttl::Never).await;
            let d = store.get(&space, "d").await.unwrap().unwrap();
            assert_eq!((d.created_at_ms, d.updated_at_ms), (1300, 1400));
            put("b", Ttl::Never).await;
            assert_eq!(store.get(&space, "b").await.unwrap().unwrap().created_at_ms, 1000);
            at(100_000);
            assert!(store.get(&space, "d").await.unwrap().is_some());
            assert_eq!(store.sweep().await.unwrap(), 0);
        },
    )
    .await;
}

#[tokio::test]
async fn expired_items_stay_until_swept_by_default() {
    each(
        || expiring(false),
        async |store, clock| {
            let space = ns(&["t"]);
            store.put(&space, "a", json!({})).await.unwrap();
            store.put(&space, "b", json!({})).await.unwrap();
            clock.store(1200, Ordering::SeqCst);
            // Python's default (omit_expired = false): still visible, and a
            // refreshing read renews the item.
            assert!(store.get_with(&space, "a", Some(false)).await.unwrap().is_some());
            let unrefreshed = SearchQuery::new(["t"]).refresh_ttl(false);
            assert_eq!(store.search_with(&unrefreshed).await.unwrap().len(), 2);
            assert!(store.get(&space, "a").await.unwrap().is_some()); // renewed to 1300
            let op = ListNamespacesOp::new();
            assert_eq!(store.list_namespaces(&op).await.unwrap(), [ns(&["t"])]);
            clock.store(1250, Ordering::SeqCst);
            assert_eq!(store.sweep().await.unwrap(), 1);
            assert!(store.get(&space, "b").await.unwrap().is_none());
            assert!(store.get(&space, "a").await.unwrap().is_some());
        },
    )
    .await;
}

#[tokio::test]
async fn reads_do_not_refresh_when_disabled() {
    let config = || {
        let ttl = TtlConfig::default()
            .with_default_ttl(Duration::from_millis(100))
            .with_refresh_on_read(false)
            .with_omit_expired(true);
        StoreConfig::default().with_ttl(ttl)
    };
    each(config, async |store, clock| {
        store.put(&ns(&["t"]), "a", json!({})).await.unwrap();
        store.put(&ns(&["t"]), "b", json!({})).await.unwrap();
        clock.store(1050, Ordering::SeqCst);
        assert!(store.get(&ns(&["t"]), "a").await.unwrap().is_some());
        // An explicit refresh overrides the store's setting.
        assert!(store.get_with(&ns(&["t"]), "b", Some(true)).await.unwrap().is_some());
        clock.store(1100, Ordering::SeqCst);
        assert!(store.get(&ns(&["t"]), "a").await.unwrap().is_none());
        assert!(store.get(&ns(&["t"]), "b").await.unwrap().is_some());
        let refreshed = SearchQuery::new(["t"]).refresh_ttl(true);
        assert_eq!(keys(&store.search_with(&refreshed).await.unwrap()), ["b"]);
        clock.store(1190, Ordering::SeqCst);
        assert!(store.get(&ns(&["t"]), "b").await.unwrap().is_some());
    })
    .await;
}

#[tokio::test]
async fn list_namespaces_like_python() {
    each(StoreConfig::default, async |store, _| {
        for namespace in [
            ns(&["a", "b", "c"]),
            ns(&["a", "b", "d", "e"]),
            ns(&["a", "b", "d", "i"]),
            ns(&["a", "b", "f"]),
            ns(&["a", "c", "f"]),
            ns(&["b", "a", "f"]),
            ns(&["users", "123"]),
            ns(&["users", "456", "settings"]),
            ns(&["admin", "users", "789"]),
        ] {
            store.put(&namespace, "k", json!({})).await.unwrap();
            store.put(&namespace, "k2", json!({})).await.unwrap();
        }
        let list = |op: ListNamespacesOp| async move { store.list_namespaces(&op).await.unwrap() };
        assert_eq!(list(ListNamespacesOp::new()).await.len(), 9);
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["a", "b"])).await,
            [
                ns(&["a", "b", "c"]),
                ns(&["a", "b", "d", "e"]),
                ns(&["a", "b", "d", "i"]),
                ns(&["a", "b", "f"]),
            ]
        );
        assert_eq!(
            list(ListNamespacesOp::new().suffix(["f"])).await,
            [ns(&["a", "b", "f"]), ns(&["a", "c", "f"]), ns(&["b", "a", "f"]),]
        );
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["a"]).suffix(["f"])).await,
            [ns(&["a", "b", "f"]), ns(&["a", "c", "f"]),]
        );
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["a", "*", "f"])).await,
            [ns(&["a", "b", "f"]), ns(&["a", "c", "f"]),]
        );
        assert_eq!(list(ListNamespacesOp::new().suffix(["*", "f"])).await.len(), 3);
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["*", "users"])).await,
            [ns(&["admin", "users", "789"])]
        );
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["a"]).max_depth(2)).await,
            [ns(&["a", "b"]), ns(&["a", "c"]),]
        );
        assert_eq!(
            list(ListNamespacesOp::new().max_depth(1)).await,
            [ns(&["a"]), ns(&["admin"]), ns(&["b"]), ns(&["users"]),]
        );
        assert_eq!(
            list(ListNamespacesOp::new().max_depth(1).offset(1).limit(2)).await,
            [ns(&["admin"]), ns(&["b"]),]
        );
        assert!(list(ListNamespacesOp::new().prefix(["zz"])).await.is_empty());
        assert!(list(ListNamespacesOp::new().prefix(["a", "b", "c", "d"])).await.is_empty());
        // Deleting every item of a namespace removes it from the listing.
        for key in ["k", "k2"] {
            store.delete(&ns(&["users", "123"]), key).await.unwrap();
        }
        assert_eq!(
            list(ListNamespacesOp::new().prefix(["users"])).await,
            [ns(&["users", "456", "settings"])]
        );
    })
    .await;
}

#[tokio::test]
async fn expired_namespaces_are_omitted_when_asked() {
    each(
        || expiring(true),
        async |store, clock| {
            store.put(&ns(&["gone"]), "k", json!({})).await.unwrap();
            let never = PutOptions { ttl: Ttl::Never, ..Default::default() };
            store.put_with(&ns(&["kept"]), "k", json!({}), never).await.unwrap();
            clock.store(5000, Ordering::SeqCst);
            let listed = store.list_namespaces(&ListNamespacesOp::new()).await.unwrap();
            assert_eq!(listed, [ns(&["kept"])]);
        },
    )
    .await;
}

#[tokio::test]
async fn batch_like_python() {
    each(indexed, async |store, clock| {
        store.put(&ns(&["b"]), "k", json!({"v": 1})).await.unwrap();
        clock.store(2000, Ordering::SeqCst);
        let results = store
            .batch(vec![
                Op::Put(PutOp::put(["b"], "k", json!({"v": 2}))),
                Op::Get(GetOp::new(["b"], "k")),
                Op::Put(PutOp {
                    index: Indexing::Fields(vec!["text".into()]),
                    ..PutOp::put(["b"], "k", json!({"v": 3, "text": "cats"}))
                }),
                Op::Put(PutOp::put(["b"], "gone", json!({}))),
                Op::Put(PutOp::delete(["b"], "gone")),
                Op::Search(SearchQuery::new(["b"])),
                Op::ListNamespaces(ListNamespacesOp::new()),
            ])
            .await
            .unwrap();
        assert_eq!(results.len(), 7);
        let OpResult::Item(Some(item)) = &results[1] else { panic!("{results:?}") };
        assert_eq!(item.value, json!({"v": 1}));
        let OpResult::Items(found) = &results[5] else { panic!("{results:?}") };
        assert_eq!(keys(found), ["k"]);
        assert_eq!(results[6], OpResult::Namespaces(vec![ns(&["b"])]));
        assert!(
            results.iter().enumerate().all(|(i, r)| [1, 5, 6].contains(&i) || *r == OpResult::Done)
        );
        let k = store.get(&ns(&["b"]), "k").await.unwrap().unwrap();
        assert_eq!(
            (k.value, k.created_at_ms, k.updated_at_ms),
            (json!({"v": 3, "text": "cats"}), 1000, 2000)
        );
        assert!(store.get(&ns(&["b"]), "gone").await.unwrap().is_none());
        let ranked = SearchQuery::new(["b"]).query("cats");
        assert!(store.search_with(&ranked).await.unwrap()[0].score.is_some());
        assert!(store.batch(vec![Op::Get(GetOp::new(["a.b"], "k"))]).await.is_err());
        assert!(store.batch(Vec::new()).await.unwrap().is_empty());
    })
    .await;
}
