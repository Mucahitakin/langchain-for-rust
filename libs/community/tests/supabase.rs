//! Supabase against a local mock of PostgREST.

#![cfg(feature = "supabase")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::vectorstores::{SupabaseFilter, SupabaseVectorStore};
use langchain_core::testing::HashEmbeddings;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Document, VectorStore};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "eyJ-service-role-secret-0123";

async fn server(rows: Value) -> MockServer {
    let server = MockServer::start().await;
    for (verb, route, reply) in [
        ("POST", "/rest/v1/kb", ResponseTemplate::new(201)),
        ("POST", "/rest/v1/rpc/match_kb", ResponseTemplate::new(200).set_body_json(rows)),
        ("DELETE", "/rest/v1/kb", ResponseTemplate::new(204)),
    ] {
        Mock::given(method(verb))
            .and(path(route))
            .and(header("apikey", KEY))
            .and(header("authorization", format!("Bearer {KEY}").as_str()))
            .respond_with(reply)
            .mount(&server)
            .await;
    }
    server
}

fn store(server: &MockServer) -> SupabaseVectorStore {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    SupabaseVectorStore::with_config(config, &KEY.into(), Arc::new(HashEmbeddings::new(4)))
        .unwrap()
        .with_table("kb")
        .unwrap()
        .with_query_name("match_kb")
        .unwrap()
}

fn rows(with_vectors: bool) -> Value {
    let mut rows = json!([
        {"id": "a", "content": "alpha", "metadata": {"lang": "en"}, "similarity": 0.95},
        {"id": "b", "content": "beta", "metadata": {"lang": "de"}, "similarity": 0.9},
        {"id": 3, "content": null, "metadata": null, "similarity": 0.1}
    ]);
    if with_vectors {
        // pgvector's text form and a JSON array are both accepted.
        rows[0]["embedding"] = json!("[1,0,0,0]");
        rows[1]["embedding"] = json!([1.0, 0.01, 0.0, 0.0]);
        rows[2]["embedding"] = json!([0.0, 1.0, 0.0, 0.0]);
    }
    rows
}

#[tokio::test]
async fn upserts_rows_on_id() {
    let server = server(rows(false)).await;
    let ids = store(&server)
        .add_documents(vec![
            Document::new("alpha").with_id("a").with_metadata("lang", "en"),
            Document::new("beta"),
        ])
        .await
        .unwrap();
    assert_eq!(ids[0], "a");
    assert_eq!(ids[1].len(), 36);
    let requests = server.received_requests().await.unwrap();
    let insert = &requests[0];
    assert_eq!(insert.url.query(), Some("on_conflict=id"));
    let prefer = insert.headers.get("prefer").unwrap().to_str().unwrap();
    assert_eq!(prefer, "resolution=merge-duplicates,return=minimal");
    let body: Value = insert.body_json().unwrap();
    assert_eq!(body[0]["content"], "alpha");
    assert_eq!(body[0]["metadata"], json!({"lang": "en"}));
    assert_eq!(body[0]["embedding"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn calls_the_match_function_with_filters() {
    let server = server(rows(false)).await;
    let store = store(&server).with_filter(SupabaseFilter::new().eq("lang", "en'); --"));
    let hits = store.similarity_search("alpha", 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].document, Document::new("alpha").with_id("a").with_metadata("lang", "en"));
    assert!((hits[0].score - 0.95).abs() < 1e-6);

    let numeric = |d: &Document| d.id.as_deref() == Some("3");
    let hits = store.similarity_search("alpha", 1, Some(&numeric)).await.unwrap();
    assert_eq!(hits[0].document.page_content, "");

    let requests = server.received_requests().await.unwrap();
    let sent: Vec<Value> = requests.iter().map(|r| r.body_json().unwrap()).collect();
    assert_eq!(sent[0]["match_count"], 2);
    assert_eq!(sent[1]["match_count"], 4, "closure filters over-fetch");
    assert_eq!(sent[0]["filter"], json!({"lang": "en'); --"}), "filters travel as JSON");
    assert_eq!(sent[0]["query_embedding"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn returns_embeddings_for_mmr() {
    let server = server(rows(true)).await;
    let store = store(&server);
    let found = store.similarity_search_with_vectors("alpha", 3, None).await.unwrap();
    assert_eq!(found.hits[0].vector, [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(found.hits[1].vector, [1.0, 0.01, 0.0, 0.0]);
    let picked = store.max_marginal_relevance_search("alpha", 2, 3, 0.1, None).await.unwrap();
    assert_ne!(picked[1].document.id.as_deref(), Some("b"));

    let server = self::server(rows(false)).await;
    assert!(self::store(&server).similarity_search_with_vectors("a", 2, None).await.is_err());
}

#[tokio::test]
async fn deletes_with_a_quoted_in_list() {
    let server = server(rows(false)).await;
    store(&server).delete(&["a".into(), "b\",c)".into()]).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let query = requests[0].url.query().unwrap();
    assert_eq!(query, "id=in.%28%22a%22%2C%22b%5C%22%2Cc%29%22%29");
    let decoded: Vec<(String, String)> = requests[0].url.query_pairs().into_owned().collect();
    assert_eq!(decoded[0].1, "in.(\"a\",\"b\\\",c)\")");
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = MockServer::start().await;
    let body = json!({"code": "42883", "message": format!("function missing; key {KEY}")});
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(404).set_body_json(body))
        .mount(&server)
        .await;
    let error = store(&server).similarity_search("q", 1, None).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("function missing"), "{text}");
    assert!(!text.contains(KEY), "{text}");
}

#[test]
fn validates_names() {
    let embeddings = Arc::new(HashEmbeddings::new(2));
    let store = SupabaseVectorStore::new("https://x.supabase.co", &"k".into(), embeddings).unwrap();
    assert!(store.clone().with_table("kb?select=*").is_err());
    assert!(store.clone().with_table("../auth").is_err());
    assert!(store.with_query_name("Match").is_err());
}

#[tokio::test]
async fn structured_filters_travel_as_a_postgrest_and_parameter() {
    use langchain_core::structured_query::{
        Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    };

    let server = server(rows(false)).await;
    let filter: FilterDirective = Operation::new(
        Operator::Or,
        vec![
            Comparison::new(Comparator::Eq, "lang", "en").into(),
            Comparison::new(Comparator::Gt, "year", 2020).into(),
        ],
    )
    .into();
    let filtered = Arc::new(store(&server)).with_structured_filter(&filter).unwrap();
    filtered.similarity_search("alpha", 2, None).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let and: Vec<String> = requests[0]
        .url
        .query_pairs()
        .filter(|(name, _)| name == "and")
        .map(|(_, value)| value.into_owned())
        .collect();
    assert_eq!(and, ["(or(metadata->>lang.eq.en,metadata->year.gt.2020))"]);
    assert_eq!(requests[0].body_json::<Value>().unwrap()["match_count"], 2);
}
