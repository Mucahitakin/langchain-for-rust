//! `BigQueryVectorStore` against a mocked BigQuery REST API.

#![cfg(feature = "bigquery")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_community::vectorstores::bigquery::{
    BigQueryConfig, BigQueryFilter, BigQueryVectorStore,
};
use langchain_core::testing::HashEmbeddings;
use langchain_http::{HttpConfig, StaticToken};
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, method, path, path_regex};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn store(server: &MockServer) -> BigQueryVectorStore {
    Mock::given(method("GET"))
        .and(path_regex(r"^/bigquery/v2/projects/p/datasets/[a-z_]+$"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path("/bigquery/v2/projects/p/datasets/d/tables"))
        .respond_with(
            ResponseTemplate::new(409).set_body_json(json!({"error": {"message": "exists"}})),
        )
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/bigquery/v2/projects/p/datasets/d/tables/t"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "numRows": "3",
            "schema": {"fields": [
                {"name": "doc_id", "type": "STRING", "mode": "NULLABLE"},
                {"name": "content", "type": "STRING", "mode": "NULLABLE"},
                {"name": "embedding", "type": "FLOAT", "mode": "REPEATED"},
                {"name": "year", "type": "INTEGER", "mode": "NULLABLE"},
            ]},
        })))
        .mount(server)
        .await;
    let mut config = BigQueryConfig::new("p", "d", "t", "US");
    config.embedding_dimension = Some(2);
    let token = Arc::new(StaticToken::new("test-token".into()));
    BigQueryVectorStore::with_http(
        Arc::new(HashEmbeddings::new(2)),
        config,
        HttpConfig::new(server.uri()),
        token,
    )
    .await
    .unwrap()
}

fn rows() -> Value {
    json!({
        "jobComplete": true,
        "jobReference": {"jobId": "j1", "location": "US"},
        "schema": {"fields": [
            {"name": "doc_id", "type": "STRING"},
            {"name": "content", "type": "STRING"},
            {"name": "embedding", "type": "FLOAT", "mode": "REPEATED"},
            {"name": "year", "type": "INTEGER"},
            {"name": "row_num", "type": "INTEGER"},
            {"name": "score", "type": "FLOAT"},
        ]},
        "rows": [
            {"f": [{"v": "a"}, {"v": "apples"}, {"v": [{"v": "1"}, {"v": "0"}]}, {"v": "2020"}, {"v": "0"}, {"v": "0.25"}]},
            {"f": [{"v": "b"}, {"v": "cars"}, {"v": [{"v": "0"}, {"v": "1"}]}, {"v": "2024"}, {"v": "0"}, {"v": "1.5"}]},
        ],
    })
}

#[tokio::test]
async fn searches_with_typed_filter_parameters() {
    let server = MockServer::start().await;
    let store = store(&server).await;
    Mock::given(method("POST"))
        .and(path("/bigquery/v2/projects/p/queries"))
        .and(body_string_contains("VECTOR_SEARCH"))
        .and(body_string_contains("`year` = @filter_0"))
        .and(body_string_contains("\"type\":\"INT64\""))
        .and(body_string_contains("distance_type => \\\"EUCLIDEAN\\\""))
        .respond_with(ResponseTemplate::new(200).set_body_json(rows()))
        .mount(&server)
        .await;
    let filter = BigQueryFilter::Dict(json!({"year": 2020}).as_object().unwrap().clone());
    let hits = store.similarity_search_with_score("apples", Some(&filter), 2, None).await.unwrap();
    assert_eq!(hits.len(), 2);
    assert_eq!(hits[0].0.page_content, "apples");
    assert_eq!(hits[0].1, 0.25);
    assert_eq!(hits[0].0.metadata["doc_id"], "a");
    assert_eq!(hits[0].0.metadata["year"], 2020);
    assert_eq!(hits[0].0.metadata["score"], 0.25);
    assert!(hits[0].0.metadata.get("embedding").is_none());

    let bad = BigQueryFilter::Dict(json!({"year": "x"}).as_object().unwrap().clone());
    let error = store.similarity_search_with_score("a", Some(&bad), 2, None).await.unwrap_err();
    assert!(error.to_string().contains("Invalid value for filter column: year"));
    let unknown = BigQueryFilter::Dict(json!({"nope": 1}).as_object().unwrap().clone());
    assert!(store.similarity_search_with_score("a", Some(&unknown), 2, None).await.is_err());
    let raw = BigQueryFilter::Sql("year > 1".into());
    let error = store.similarity_search_with_score("a", Some(&raw), 2, None).await.unwrap_err();
    assert!(error.to_string().contains("allow_raw_sql_filters"));
}

#[tokio::test]
async fn adds_through_a_load_job_and_deletes() {
    let server = MockServer::start().await;
    let store = store(&server).await;
    Mock::given(method("POST"))
        .and(path("/upload/bigquery/v2/projects/p/jobs"))
        .and(body_string_contains("NEWLINE_DELIMITED_JSON"))
        .and(body_string_contains("\"content\":\"hello\""))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "jobReference": {"jobId": "load1", "location": "US"},
            "status": {"state": "DONE"},
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/bigquery/v2/projects/p/queries"))
        .and(body_string_contains("DELETE FROM `p.d.t`"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"jobComplete": true})))
        .mount(&server)
        .await;
    let metadata = json!({"year": 2021}).as_object().unwrap().clone();
    let ids = store
        .add_texts_with_embeddings(vec!["hello".into()], vec![vec![0.5, 0.5]], Some(vec![metadata]))
        .await
        .unwrap();
    assert_eq!(ids[0].len(), 32);
    assert!(store.delete_ids(&ids).await.unwrap());
    assert!(store.delete_ids(&[]).await.unwrap());
}

#[tokio::test]
async fn serves_the_table_through_a_vertex_feature_store() {
    use langchain_community::vectorstores::vertex_fs::{VertexFSConfig, VertexFSVectorStore};
    use std::time::Duration;
    let server = MockServer::start().await;
    let bq = Arc::new(store(&server).await);
    let vertex = MockServer::start().await;
    let parent = "/v1/projects/p/locations/US";
    let online = "projects/p/locations/US/featureOnlineStores/d";
    Mock::given(method("GET"))
        .and(path(format!("{parent}/featureOnlineStores")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&vertex)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("{parent}/featureOnlineStores")))
        .and(body_string_contains("\"optimized\":{}"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"name": "op1", "done": true})),
        )
        .mount(&vertex)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/{online}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"name": online})))
        .mount(&vertex)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/{online}/featureViews/t")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "bigQuerySource": {"uri": "bq://p.d.t"},
        })))
        .mount(&vertex)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/{online}/featureViews/t:searchNearestEntities")))
        .and(body_string_contains("\"returnFullEntity\":true"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"nearestNeighbors": {"neighbors": [
                {"entityId": "a", "distance": 0.5, "entityKeyValues": {"keyValues": {"features": [
                    {"name": "content", "value": {"stringValue": "apples"}},
                    {"name": "embedding", "value": {"doubleArrayValue": {"values": [1.0, 0.0]}}},
                    {"name": "year", "value": {"int64Value": "2020"}},
                ]}}},
                {"entityId": "b", "distance": 0.7, "entityKeyValues": {"keyValues": {"features": [
                    {"name": "content", "value": {"stringValue": "bikes"}},
                    {"name": "year", "value": {"int64Value": "2021"}},
                ]}}},
            ]}}),
        ))
        .mount(&vertex)
        .await;
    let token = Arc::new(StaticToken::new("test-token".into()));
    let store = VertexFSVectorStore::with_http(
        Arc::clone(&bq),
        VertexFSConfig::default(),
        HttpConfig::new(vertex.uri()),
        Some(HttpConfig::new(vertex.uri())),
        token,
        Duration::from_millis(1),
    )
    .await
    .unwrap();
    let filter = json!({"year": 2020}).as_object().cloned();
    let hits = store.similarity_search_with_score("fruit", filter.as_ref(), 2).await.unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].0.page_content, "apples");
    assert_eq!(hits[0].0.id.as_deref(), Some("a"));
    assert_eq!(hits[0].0.metadata["year"], 2020);
    assert_eq!(hits[0].1, 0.5);
    // A new store of the base fields; the keyword arguments override them.
    let copy = store.to_bq_vector_store(None, |c| c.allow_raw_sql_filters = true).await.unwrap();
    assert_eq!(copy.full_table_id(), bq.full_table_id());
    assert_eq!(copy.config().embedding_dimension, Some(2));
    assert_eq!(copy.config().temp_dataset_name.as_deref(), Some("d_temp"));
    assert!(copy.config().allow_raw_sql_filters);
    assert!(store.get_documents(None, None).await.is_err());
}
