//! Wire format against a local mock server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use langchain_weaviate::{HttpConfig, WeaviateDistance, WeaviateFilter, WeaviateVectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "wcd-secret-key-0123456789";
const ID_A: &str = "550e8400-e29b-41d4-a716-446655440000";
const ID_B: &str = "6ba7b810-9dad-41d1-80b4-00c04fd430c8";

async fn mount(server: &MockServer, verb: &str, route: &str, reply: ResponseTemplate) {
    Mock::given(method(verb))
        .and(path(route))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(reply)
        .mount(server)
        .await;
}

fn json_reply(body: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(body)
}

/// A server whose class exists (with `lang` and `year` properties) or not,
/// and whose GraphQL endpoint returns `objects`.
async fn server(exists: bool, objects: Value) -> MockServer {
    let server = MockServer::start().await;
    let schema = if exists {
        json_reply(json!({"class": "Docs", "properties": [
            {"name": "text", "dataType": ["text"]},
            {"name": "lang", "dataType": ["text"]},
            {"name": "year", "dataType": ["int"]},
            {"name": "nested", "dataType": ["object"]},
            {"name": "ref", "dataType": ["Other"]}
        ]}))
    } else {
        ResponseTemplate::new(404)
    };
    mount(&server, "GET", "/v1/schema/Docs", schema).await;
    mount(&server, "POST", "/v1/schema", json_reply(json!({"class": "Docs"}))).await;
    mount(&server, "POST", "/v1/batch/objects", json_reply(json!([]))).await;
    mount(&server, "POST", "/v1/graphql", json_reply(json!({"data": {"Get": {"Docs": objects}}})))
        .await;
    server
}

fn store(server: &MockServer) -> WeaviateVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    WeaviateVectorStore::with_config(
        config,
        Some(&KEY.into()),
        "Docs",
        Arc::new(HashEmbeddings::new(4)),
    )
    .unwrap()
}

async fn bodies(server: &MockServer, verb: &str, route: &str) -> Vec<Value> {
    let all = server.received_requests().await.unwrap();
    all.iter()
        .filter(|r| r.url.path() == route && r.method.as_str() == verb)
        .map(|r| r.body_json().unwrap())
        .collect()
}

async fn queries(server: &MockServer) -> Vec<String> {
    bodies(server, "POST", "/v1/graphql")
        .await
        .into_iter()
        .map(|b| b["query"].as_str().unwrap().to_owned())
        .collect()
}

fn object(id: &str, distance: f32, text: &str, lang: &str, vector: Option<Value>) -> Value {
    // Hybrid scores arrive as strings.
    let score = format!("{}", 1.0 - distance);
    let mut additional = json!({"id": id, "distance": distance, "score": score});
    if let Some(vector) = vector {
        additional["vector"] = vector;
    }
    json!({"text": text, "lang": lang, "year": null, "_additional": additional})
}

#[tokio::test]
async fn creates_the_class_and_batches_objects() {
    let server = server(false, json!([])).await;
    let store = store(&server).with_distance(WeaviateDistance::Dot).with_tenant("acme").unwrap();
    let ids = store
        .add_documents(vec![
            Document::new("hello")
                .with_id(ID_A.to_uppercase())
                .with_metadata("lang", "en")
                .with_metadata("skip", Value::Null),
            Document::new("fresh").with_metadata("tags", json!(["a", "b"])),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], ID_A, "ids are lowercased");
    assert_eq!(ids[1].len(), 36);

    let created = bodies(&server, "POST", "/v1/schema").await;
    assert_eq!(
        created,
        [json!({
            "class": "Docs",
            "vectorizer": "none",
            "vectorIndexConfig": {"distance": "dot"},
            "properties": [{"name": "text", "dataType": ["text"]}],
            "multiTenancyConfig": {"enabled": true, "autoTenantCreation": true}
        })]
    );
    let batch = bodies(&server, "POST", "/v1/batch/objects").await;
    let objects = batch[0]["objects"].as_array().unwrap();
    assert_eq!(objects[0]["class"], "Docs");
    assert_eq!(objects[0]["id"], ID_A);
    assert_eq!(objects[0]["tenant"], "acme");
    assert_eq!(objects[0]["properties"], json!({"text": "hello", "lang": "en"}));
    assert_eq!(objects[0]["vector"].as_array().unwrap().len(), 4);
    assert_eq!(objects[1]["properties"]["tags"], json!(["a", "b"]));

    // Properties written here are asked for in searches.
    store.similarity_search("q", 1, None).await.unwrap();
    let query = &queries(&server).await[0];
    assert!(query.contains("{text lang tags _additional{id score}}"), "{query}");
    assert!(query.contains(r#"tenant:"acme""#), "{query}");
}

#[tokio::test]
async fn refuses_bad_documents_before_embedding() {
    let server = server(true, json!([])).await;
    let store = store(&server);
    let bad = [
        Document::new("x").with_id("doc-1"),
        Document::new("x").with_metadata("bad key", 1),
        Document::new("x").with_metadata("id", 1),
        Document::new("x").with_metadata("text", "clash"),
        Document::new("x").with_metadata("n", json!({"deep": 1})),
        Document::new("x").with_metadata("n", json!([])),
    ];
    for document in bad {
        let error = store.add_documents(vec![document]).await;
        assert!(matches!(error, Err(Error::InvalidInput(_))), "{error:?}");
    }
    let error = store
        .add_vectors(vec![Document::new("a"), Document::new("b")], vec![vec![1.0], vec![1.0, 2.0]])
        .await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    let error = store.add_vectors(vec![Document::new("a")], vec![vec![f32::NAN]]).await;
    assert!(matches!(error, Err(Error::InvalidInput(_))));
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn reports_per_object_batch_errors_without_the_key() {
    let server = server(true, json!([])).await;
    Mock::given(method("POST"))
        .and(path("/v1/batch/objects"))
        .respond_with(json_reply(json!([
            {"id": ID_A, "result": {}},
            {"id": ID_B, "result": {"errors": {"error": [{"message": format!("bad vector, key {KEY}")}]}}}
        ])))
        .with_priority(1)
        .mount(&server)
        .await;
    let error = store(&server)
        .add_vectors(
            vec![Document::new("a").with_id(ID_A), Document::new("b").with_id(ID_B)],
            vec![vec![1.0], vec![2.0]],
        )
        .await
        .unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("bad vector") && text.contains(ID_B), "{text}");
    assert!(!text.contains(KEY), "{text}");
}

#[tokio::test]
async fn searches_with_where_filters_and_closures() {
    let objects =
        json!([object(ID_A, 0.1, "hello", "en", None), object(ID_B, 0.4, "hallo", "de", None),]);
    let server = server(true, objects).await;
    let store = store(&server)
        .with_filter(WeaviateFilter::new().contains_any("lang", ["en", "de"]).gte("year", 2020))
        .unwrap();
    let hits = store.similarity_search("hello", 1, None).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].document.id.as_deref(), Some(ID_A));
    assert_eq!(hits[0].document.page_content, "hello");
    assert_eq!(hits[0].document.metadata, json!({"lang": "en"}).as_object().unwrap().clone());
    assert!((hits[0].score - 0.9).abs() < 1e-6);

    let german = |d: &Document| d.metadata["lang"] == "de";
    let hits = store.similarity_search("hello", 1, Some(&german)).await.unwrap();
    assert_eq!(hits[0].document.id.as_deref(), Some(ID_B));

    let sent = queries(&server).await;
    let query = &sent[0];
    // langchain-weaviate searches with hybrid queries.
    assert!(query.starts_with(r#"{Get{Docs(hybrid:{query:"hello",vector:["#), "{query}");
    assert!(query.contains(",alpha:0.7},limit:1,"), "{query}");
    assert!(query.contains("},limit:1,where:{operator:And,operands:["), "{query}");
    assert!(
        query.contains(r#"{path:["lang"],operator:ContainsAny,valueTextArray:["en","de"]}"#),
        "{query}"
    );
    assert!(query.contains(r#"{path:["year"],operator:GreaterThanEqual,valueInt:2020}"#));
    // Object and reference properties need sub-selections, so they are left out.
    assert!(query.ends_with("{text lang year _additional{id score}}}}"), "{query}");
    assert!(sent[1].contains("limit:4"), "closure filters over-fetch");
}

#[tokio::test]
async fn user_strings_cannot_change_the_query() {
    let server = server(true, json!([])).await;
    let attack = r#"en"}){Secret{key}} #"#;
    let store = store(&server)
        .with_filter(WeaviateFilter::new().eq("lang", attack))
        .unwrap()
        .with_tenant("t-1")
        .unwrap();
    store.similarity_search("q", 2, None).await.unwrap();
    let query = &queries(&server).await[0];
    assert!(query.contains(r#"valueText:"en\"}){Secret{key}} #""#), "{query}");
    // Names that could break out are refused up front.
    assert!(WeaviateFilter::new().eq(r#"lang"]}){x}"#, 1).to_graphql().is_err());
    assert!(store.clone().with_tenant("a\"b").is_err());
    assert!(store.clone().with_attributes(["ok", "x{y}"]).is_err());
    assert!(store.clone().with_text_key("a b").is_err());
}

#[tokio::test]
async fn returns_vectors_for_mmr_and_honours_attributes() {
    let objects = json!([
        object(ID_A, 0.0, "a", "en", Some(json!([1.0, 0.0, 0.0, 0.0]))),
        object(ID_B, 0.001, "b", "en", Some(json!([1.0, 0.01, 0.0, 0.0]))),
        object(
            "00000000-0000-4000-8000-000000000003",
            1.0,
            "c",
            "en",
            Some(json!([0.0, 1.0, 0.0, 0.0]))
        ),
    ]);
    let server = server(true, objects).await;
    let store = store(&server).with_attributes(["lang"]).unwrap();
    let found = store.similarity_search_with_vectors("a", 3, None).await.unwrap();
    assert_eq!(found.hits.len(), 3);
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("a", 2, 3, 0.1, None).await.unwrap();
    let ids: Vec<_> = picked.iter().map(|d| d.document.id.clone().unwrap()).collect();
    assert_eq!(ids, [ID_A, "00000000-0000-4000-8000-000000000003"]);
    let query = &queries(&server).await[0];
    assert!(query.ends_with("{text lang _additional{id score vector}}}}"), "{query}");
    assert!(query.starts_with("{Get{Docs(hybrid:{vector:["), "MMR sends no text: {query}");
}

#[tokio::test]
async fn native_filters_near_vector_and_relevance() {
    let server = server(true, json!([object(ID_A, 0.25, "a", "en", None)])).await;
    let store = store(&server).with_alpha(0.5).unwrap();
    let native = json!({"operator": "And", "operands": [
        {"path": ["lang"], "operator": "Equal", "valueText": "en\"}"},
        {"path": ["year"], "operator": "GreaterThan", "valueInt": 2020}
    ]});
    let hits = store.similarity_search_with_native_filter("q", 1, &native).await.unwrap();
    assert!((hits[0].score - 0.75).abs() < 1e-6);
    let query = &queries(&server).await[0];
    assert!(query.contains(",alpha:0.5},"), "{query}");
    assert!(
        query.contains(concat!(
            r#"where:{operator:And,operands:[{path:["lang"],operator:Equal,valueText:"en\"}"},"#,
            r#"{path:["year"],operator:GreaterThan,valueInt:2020}]}"#
        )),
        "{query}"
    );
    let bad = json!({"operator": "Equal){x}"});
    assert!(store.similarity_search_with_native_filter("q", 1, &bad).await.is_err());
    assert!(store.clone().with_alpha(1.5).is_err());

    // langchain-weaviate's sigmoid normalizer.
    let expected = 1.0 - 1.0 / (1.0 + 0.75f32.exp());
    let scored = store.similarity_search_with_relevance_scores("q", 1, None, None).await.unwrap();
    assert!((scored[0].score - expected).abs() < 1e-6);

    let near = self::store(&server).with_near_vector_search();
    let hits = near.similarity_search_by_vector(&[1.0, 0.0, 0.0, 0.0], 1, None).await.unwrap();
    assert!((hits[0].score - 0.75).abs() < 1e-6, "cosine 1 - distance");
    let sent = queries(&server).await;
    assert!(sent.last().unwrap().starts_with("{Get{Docs(nearVector:{vector:["));
}

#[tokio::test]
async fn graphql_errors_are_reported_without_the_key() {
    let server = server(true, json!([])).await;
    Mock::given(method("POST"))
        .and(path("/v1/graphql"))
        .respond_with(json_reply(json!({
            "data": {"Get": {"Docs": null}},
            "errors": [{"message": format!("vector lengths don't match, token {KEY}")}]
        })))
        .with_priority(1)
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 2, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, Error::Provider { .. }), "{text}");
    assert!(text.contains("lengths don't match") && !text.contains(KEY), "{text}");
}

#[tokio::test]
async fn http_errors_hide_the_key() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_json(json!({"error": [{"message": format!("bad key {KEY}")}]})),
        )
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 2, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{text}");
    assert!(!text.contains(KEY), "{text}");
}

#[tokio::test]
async fn deletes_uuids_and_ignores_unknown_ones() {
    let server = server(true, json!([])).await;
    Mock::given(method("DELETE"))
        .and(path_regex(format!("^/v1/objects/Docs/{ID_A}$")))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path_regex(format!("^/v1/objects/Docs/{ID_B}$")))
        .respond_with(ResponseTemplate::new(404))
        .mount(&server)
        .await;
    let store = store(&server).with_tenant("acme").unwrap();
    store.delete(&[ID_A.into(), "not-a-uuid".into(), ID_B.to_uppercase()]).await.unwrap();
    let all = server.received_requests().await.unwrap();
    let deletes: Vec<_> = all.iter().filter(|r| r.method.as_str() == "DELETE").collect();
    assert_eq!(deletes.len(), 2);
    assert_eq!(deletes[0].url.path(), format!("/v1/objects/Docs/{ID_A}"));
    assert_eq!(deletes[0].url.query(), Some("tenant=acme"));
    assert_eq!(deletes[1].url.path(), format!("/v1/objects/Docs/{ID_B}"));
}

#[tokio::test]
async fn deletes_the_collection() {
    let server = server(true, json!([])).await;
    mount(&server, "DELETE", "/v1/schema/Docs", ResponseTemplate::new(200)).await;
    store(&server).delete_collection().await.unwrap();
}

#[test]
fn rejects_bad_settings() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    for class in ["docs", "Do cs", "D-x", "", "Docs{"] {
        assert!(
            WeaviateVectorStore::new("http://localhost:8080", class, embeddings.clone()).is_err()
        );
    }
    assert!(
        WeaviateVectorStore::new("http://weaviate.example.com", "Docs", embeddings.clone())
            .is_err()
    );
    let store = WeaviateVectorStore::new("http://localhost:8080", "Docs", embeddings).unwrap();
    assert!(store.clone().with_tenant("").is_err());
    assert!(store.with_filter(WeaviateFilter::new().gt("x", f64::INFINITY)).is_err());
}

#[tokio::test]
async fn structured_filters_travel_with_queries() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(true, json!([])).await;
    let filter: FilterDirective = Operation::new(
        Operator::And,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::Gte, "year", 2020).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("hello", 1, None).await.unwrap();
    let sent = queries(&server).await;
    assert!(
        sent[0].contains(concat!(
            r#"where:{operator:And,operands:[{path:["lang"],operator:Equal,valueText:"en"},"#,
            r#"{path:["year"],operator:GreaterThanEqual,valueInt:2020}]}"#
        )),
        "{}",
        sent[0]
    );
}
