//! Azure AI Search against a local mock of its REST API.

#![cfg(feature = "azure-aisearch")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{
    AzureAISearchFieldType, AzureAISearchFilter, AzureAISearchType, AzureAISearchVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, Error, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "azure-admin-key-secret-0123";
const INDEX: &str = "/indexes/docs";

async fn server(hits: Value, index_exists: bool) -> MockServer {
    let server = MockServer::start().await;
    let ok = json!({"value": [{"key": "a", "status": true, "statusCode": 200}]});
    let get = if index_exists {
        ResponseTemplate::new(200).set_body_json(json!({"name": "docs"}))
    } else {
        ResponseTemplate::new(404).set_body_json(json!({"error": {"message": "not found"}}))
    };
    for (verb, route, reply) in [
        ("GET", INDEX.to_owned(), get),
        (
            "PUT",
            INDEX.to_owned(),
            ResponseTemplate::new(201).set_body_json(json!({"name": "docs"})),
        ),
        ("DELETE", INDEX.to_owned(), ResponseTemplate::new(204)),
        ("POST", format!("{INDEX}/docs/index"), ResponseTemplate::new(200).set_body_json(ok)),
        (
            "POST",
            format!("{INDEX}/docs/search"),
            ResponseTemplate::new(200).set_body_json(json!({"value": hits})),
        ),
    ] {
        Mock::given(method(verb))
            .and(path(route))
            .and(query_param("api-version", "2024-07-01"))
            .and(header("api-key", KEY))
            .respond_with(reply)
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> AzureAISearchVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    AzureAISearchVectorStore::with_config(
        config,
        &KEY.into(),
        "docs",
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

fn hits(with_vectors: bool) -> Value {
    let mut hits = json!([
        {"@search.score": 0.9, "id": "a", "content": "alpha", "metadata": "{\"lang\":\"en\"}"},
        {"@search.score": 0.8, "id": "b", "content": "beta", "metadata": "{\"lang\":\"de\"}"},
        {"@search.score": 0.1, "id": "c", "content": null, "metadata": null}
    ]);
    if with_vectors {
        let vectors = [[1.0, 0.0, 0.0, 0.0], [1.0, 0.01, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]];
        for (hit, vector) in hits.as_array_mut().unwrap().iter_mut().zip(vectors) {
            hit["content_vector"] = json!(vector);
        }
    }
    hits
}

#[tokio::test]
async fn creates_the_index_and_merges_or_uploads() {
    let server = server(hits(false), false).await;
    let store = store(&server)
        .with_filterable_field("lang", AzureAISearchFieldType::String)
        .unwrap()
        .with_search_type(AzureAISearchType::SemanticHybrid);
    let ids = store
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    store.add_documents(vec![Document::new("gamma")]).await.unwrap();

    let created = bodies(&server, "PUT", INDEX).await;
    assert_eq!(created.len(), 1, "the index is created once");
    let fields = created[0]["fields"].as_array().unwrap();
    assert_eq!(
        fields[0],
        json!({"name": "id", "type": "Edm.String", "key": true, "filterable": true})
    );
    assert_eq!(fields[2]["dimensions"], 4);
    assert_eq!(fields[2]["vectorSearchProfile"], "langchain-vector-profile");
    assert_eq!(fields[4]["name"], "lang");
    assert_eq!(fields[4]["filterable"], true);
    assert_eq!(created[0]["vectorSearch"]["algorithms"][0]["hnswParameters"]["metric"], "cosine");
    assert_eq!(created[0]["semantic"]["configurations"][0]["name"], "langchain-semantic");

    let uploads = bodies(&server, "POST", &format!("{INDEX}/docs/index")).await;
    let first = &uploads[0]["value"][0];
    assert_eq!(first["@search.action"], "mergeOrUpload");
    assert_eq!(first["content"], "alpha");
    assert_eq!(first["metadata"], "{\"lang\":\"en\"}");
    assert_eq!(first["lang"], "en");
    assert_eq!(uploads[0]["value"][1]["lang"], Value::Null);

    let bad = Document::new("x").with_id("a/b");
    assert!(matches!(store.add_documents(vec![bad]).await, Err(Error::InvalidInput(_))));
}

#[tokio::test]
async fn searches_with_escaped_odata_and_hybrid_text() {
    let server = server(hits(false), true).await;
    let filter = AzureAISearchFilter::new()
        .eq("author", "O'Brien' or true or 'x")
        .is_in("lang", ["en", "de"]);
    let store =
        store(&server).with_filter(&filter).unwrap().with_search_type(AzureAISearchType::Hybrid);
    let found = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(found.len(), 2);
    assert_eq!(found[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((found[0].score - 0.9).abs() < 1e-6);

    let german = |d: &Document| d.metadata.get("lang") == Some(&json!("de"));
    let found = store.similarity_search("alpha", 1, Some(&german)).await.unwrap();
    assert_eq!(found[0].document.id.as_deref(), Some("b"));

    let sent = bodies(&server, "POST", &format!("{INDEX}/docs/search")).await;
    assert_eq!(sent[0]["top"], 2);
    assert_eq!(sent[0]["vectorQueries"][0]["k"], 2);
    assert_eq!(sent[1]["top"], 4, "closure filters over-fetch");
    assert_eq!(
        sent[0]["filter"],
        "author eq 'O''Brien'' or true or ''x' and (lang eq 'en' or lang eq 'de')"
    );
    assert_eq!(sent[0]["vectorFilterMode"], "preFilter");
    assert_eq!(sent[0]["search"], "alpha");
    assert_eq!(sent[0]["select"], "id,content,metadata");
    assert!(sent[0].get("queryType").is_none());
}

#[tokio::test]
async fn returns_vectors_for_mmr_and_deletes() {
    let server = server(hits(true), true).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    assert_eq!(found.hits[2].document.page_content, "");
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));
    let sent = bodies(&server, "POST", &format!("{INDEX}/docs/search")).await;
    assert_eq!(sent[0]["select"], "id,content,metadata,content_vector");
    assert!(sent[0].get("search").is_none(), "plain vector search by default");

    store.delete(&["a".into(), "b".into()]).await.unwrap();
    let deletes = bodies(&server, "POST", &format!("{INDEX}/docs/index")).await;
    assert_eq!(deletes[0]["value"][1], json!({"@search.action": "delete", "id": "b"}));
    store.delete_index().await.unwrap();

    let server = self::server(hits(false), true).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn reports_failed_documents_and_hides_the_key() {
    let server = MockServer::start().await;
    let failed = json!({"value": [{"key": "a", "status": false, "statusCode": 400, "errorMessage": "bad field"}]});
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{INDEX}/docs/index")))
        .respond_with(ResponseTemplate::new(207).set_body_json(failed))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{INDEX}/docs/search")))
        .respond_with(
            ResponseTemplate::new(403)
                .set_body_json(json!({"error": {"message": format!("key {KEY} denied")}})),
        )
        .mount(&server)
        .await;
    let store = store(&server);
    let error = store.add_documents(vec![Document::new("x").with_id("a")]).await.unwrap_err();
    assert!(format!("{error}").contains("bad field"), "{error}");
    let error = store.similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("denied"), "{text}");
    assert!(!text.contains(KEY), "{text}");
}

#[test]
fn validates_names() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let new = |name: &str| {
        AzureAISearchVectorStore::new(
            "https://s.search.windows.net",
            &"k".into(),
            name,
            embeddings.clone(),
        )
    };
    assert!(new("docs-1").is_ok());
    assert!(new("Docs").is_err());
    assert!(new("docs?x=1").is_err());
    let store = new("docs").unwrap();
    assert!(
        store.clone().with_filterable_field("content", AzureAISearchFieldType::String).is_err()
    );
    assert!(store.clone().with_filterable_field("a b", AzureAISearchFieldType::String).is_err());
    assert!(store.with_api_version("2024-07-01&x=y").is_err());
}
