//! The Elasticsearch retriever against a local mock of the search API.

#![cfg(feature = "elasticsearch")]
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_community::HttpConfig;
use langchain_community::retrievers::{ElasticContent, ElasticsearchRetriever};
use langchain_community::vectorstores::ElasticAuth;
use langchain_core::{Document, Retriever, SecretString};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn hits() -> Value {
    json!({"hits": {"hits": [
        {"_index": "a", "_id": "1", "_score": 2.0, "_source": {"text": "one", "tag": "x"}},
        {"_index": "b", "_id": "2", "_score": 1.0, "_source": {"body": "two"}}
    ]}})
}

#[tokio::test]
async fn runs_the_body_on_the_indices_and_maps_hits() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/a,b/_search"))
        .and(header("authorization", "ApiKey k-123"))
        .and(body_json(json!({"query": {"match": {"text": "tokio"}}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(hits()))
        .mount(&server)
        .await;
    let fields = BTreeMap::from([("a".to_owned(), "text".to_owned()), ("b".into(), "body".into())]);
    let retriever = ElasticsearchRetriever::with_config(
        HttpConfig::new(server.uri()),
        Some(ElasticAuth::ApiKey(SecretString::new("k-123"))),
        ["a", "b"],
        Arc::new(|q: &str| json!({"query": {"match": {"text": q}}})),
        ElasticContent::Fields(fields),
    )
    .unwrap();
    let docs = retriever.retrieve("tokio").await.unwrap();
    assert_eq!(docs.len(), 2);
    assert_eq!(docs[0].page_content, "one");
    assert_eq!(
        Value::Object(docs[0].metadata.clone()),
        json!({"_index": "a", "_id": "1", "_score": 2.0, "_source": {"tag": "x"}})
    );
    assert_eq!(docs[1].page_content, "two");

    // One field for every index fails on a hit without it.
    let single = ElasticsearchRetriever::with_config(
        HttpConfig::new(server.uri()),
        Some(ElasticAuth::ApiKey(SecretString::new("k-123"))),
        ["a", "b"],
        Arc::new(|q: &str| json!({"query": {"match": {"text": q}}})),
        ElasticContent::Field("text".into()),
    )
    .unwrap();
    assert!(single.retrieve("tokio").await.is_err());

    let mapped = ElasticsearchRetriever::with_config(
        HttpConfig::new(server.uri()),
        Some(ElasticAuth::ApiKey(SecretString::new("k-123"))),
        ["a", "b"],
        Arc::new(|q: &str| json!({"query": {"match": {"text": q}}})),
        ElasticContent::Mapper(Arc::new(|hit| {
            Ok(Document::new(hit["_id"].as_str().unwrap_or_default()))
        })),
    )
    .unwrap();
    let ids: Vec<String> =
        mapped.retrieve("tokio").await.unwrap().into_iter().map(|d| d.page_content).collect();
    assert_eq!(ids, ["1", "2"]);
}
