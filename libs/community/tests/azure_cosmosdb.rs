//! `AzureCosmosDBNoSqlVectorSearch` against a mocked Cosmos DB gateway.

#![cfg(feature = "azure-cosmosdb")]
#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use langchain_community::vectorstores::azure_cosmos_db_no_sql::{
    AzureCosmosDBNoSqlVectorSearch, AzureCosmosDBNoSqlVectorStoreRetriever, CosmosClient,
    CosmosCredential, CosmosNoSqlConfig, CosmosSearchOptions, CosmosSearchType, FullTextRankFilter,
};
use langchain_core::SecretString;
use langchain_core::testing::HashEmbeddings;
use langchain_http::HttpConfig;
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, header, header_exists, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const DOCS: &str = "/dbs/db/colls/c/docs";

async fn store(
    server: &MockServer,
    charges: Arc<Mutex<Vec<f64>>>,
) -> AzureCosmosDBNoSqlVectorSearch {
    Mock::given(method("GET"))
        .and(path("/"))
        .respond_with(ResponseTemplate::new(200).set_body_json(
            json!({"userConsistencyPolicy": {"defaultConsistencyLevel": "Session"}}),
        ))
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/dbs/db"))
        .and(header_exists("authorization"))
        .and(header_exists("x-ms-date"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "db"})))
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/dbs/db/colls/c"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "c"})))
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path("/dbs/db/colls/c/pkranges"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"PartitionKeyRanges": [
            {"id": "1", "minInclusive": "7F", "maxExclusive": "FF"},
            {"id": "0", "minInclusive": "", "maxExclusive": "7F"},
        ]})))
        .mount(server)
        .await;
    // Without a plan the gateway refuses the cross-partition query.
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-documentdb-isquery", "true"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("x-ms-substatus", "1004")
                .set_body_json(json!({"code": "BadRequest", "message": "needs a query plan"})),
        )
        .with_priority(10)
        .mount(server)
        .await;
    let client = CosmosClient::with_http_config(
        HttpConfig::new(server.uri()),
        CosmosCredential::Key(SecretString::new("a2V5")),
    )
    .await
    .unwrap();
    let mut config = CosmosNoSqlConfig::new(
        json!({"vectorEmbeddings": [{"path": "/embedding", "dataType": "float32", "distanceFunction": "cosine", "dimensions": 2}]}),
        json!({"vectorIndexes": [{"path": "/embedding", "type": "flat"}], "fullTextIndexes": [{"path": "/text"}]}),
        json!("/id"),
        "text",
        "embedding",
    );
    config.database_name = "db".into();
    config.container_name = "c".into();
    config.request_charge_callback =
        Some(Arc::new(move |event| charges.lock().unwrap().push(event.request_charge)));
    AzureCosmosDBNoSqlVectorSearch::new(client, Arc::new(HashEmbeddings::new(2)), config)
        .await
        .unwrap()
}

fn page(items: Value) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("x-ms-request-charge", "2.5")
        .insert_header("x-ms-session-token", "0:-1#10")
        .insert_header("x-ms-alt-content-path", "dbs/db/colls/c")
        .set_body_json(json!({"Documents": items}))
}

#[tokio::test]
async fn vector_search_merges_partitions_with_the_query_plan() {
    let server = MockServer::start().await;
    let charges = Arc::new(Mutex::new(Vec::new()));
    let store = store(&server, charges.clone()).await;
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-cosmos-is-query-plan-request", "True"))
        .and(body_string_contains("ORDER BY VectorDistance(c[@embeddingKey], @embeddings)"))
        .and(body_string_contains("SELECT TOP @limit c.id, c[@textKey] as text, c[@metadataKey] as metadata, VectorDistance(c[@embeddingKey], @embeddings) as VectorScore FROM c"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "queryInfo": {
                "top": 2, "orderBy": ["Descending"], "hasNonStreamingOrderBy": true,
                "rewrittenQuery": "SELECT TOP 2 c._rid, [{\"item\": VectorDistance(c.embedding, @embeddings)}] AS orderByItems, {} AS payload FROM c WHERE ({documentdb-formattableorderbyquery-filter})",
            },
            "queryRanges": [{"min": "", "max": "FF", "isMinInclusive": true, "isMaxInclusive": false}],
        })))
        .with_priority(1)
        .mount(&server)
        .await;
    for (range, items) in [
        (
            "0",
            json!([
                {"orderByItems": [{"item": 0.9}], "payload": {"id": "a", "text": "apples", "metadata": {"k": 1}, "VectorScore": 0.9}},
                {"orderByItems": [{"item": 0.2}], "payload": {"id": "b", "text": "bikes", "metadata": {}, "VectorScore": 0.2}},
            ]),
        ),
        (
            "1",
            json!([
                {"orderByItems": [{"item": 0.7}], "payload": {"id": "c", "text": "cars", "metadata": {}, "VectorScore": 0.7}},
            ]),
        ),
    ] {
        Mock::given(method("POST"))
            .and(path(DOCS))
            .and(header("x-ms-documentdb-partitionkeyrangeid", range))
            .and(body_string_contains("WHERE (true)"))
            .respond_with(page(items))
            .with_priority(1)
            .mount(&server)
            .await;
    }
    let options = CosmosSearchOptions { k: 2, ..CosmosSearchOptions::default() };
    let hits = store.similarity_search_with_options("fruit", &options).await.unwrap();
    let ids: Vec<&str> = hits.iter().map(|(d, _)| d.metadata["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["a", "c"]);
    assert_eq!(hits[0].0.page_content, "apples");
    assert_eq!(hits[0].0.metadata["k"], 1);
    assert_eq!(hits[0].1, 0.9);
    assert_eq!(*charges.lock().unwrap(), vec![5.0]);

    let threshold = CosmosSearchOptions {
        k: 2,
        search_type: Some(CosmosSearchType::VectorScoreThreshold),
        threshold: Some(0.8),
        ..CosmosSearchOptions::default()
    };
    let hits = store.similarity_search_with_options("fruit", &threshold).await.unwrap();
    assert_eq!(hits.len(), 1);
}

#[tokio::test]
async fn hybrid_search_fuses_component_ranks() {
    let server = MockServer::start().await;
    let store = store(&server, Arc::new(Mutex::new(Vec::new()))).await;
    let rid = |n: u8| {
        use base64::Engine as _;
        base64::engine::general_purpose::STANDARD
            .encode([0, 0, 0, 0, 0, 0, 0, 0, n, 0, 0, 0, 0, 0, 0, 0])
    };
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-cosmos-is-query-plan-request", "True"))
        .and(body_string_contains("ORDER BY RANK RRF(FullTextScore(c[@text], @text_term_0, @text_term_1), VectorDistance(c[@embeddingKey], @embeddings))"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "queryInfo": null,
            "queryRanges": [{"min": "", "max": "FF", "isMinInclusive": true, "isMaxInclusive": false}],
            "hybridSearchQueryInfo": {
                "globalStatisticsQuery": "SELECT COUNT(1) AS documentCount, [] AS fullTextStatistics FROM c",
                "componentQueryInfos": [
                    {"orderBy": ["Descending"], "hasNonStreamingOrderBy": true, "orderByExpressions": ["x"], "rewrittenQuery": "COMPONENT0 {documentdb-formattablehybridsearchquery-totaldocumentcount}"},
                    {"orderBy": ["Descending"], "hasNonStreamingOrderBy": true, "orderByExpressions": ["y"], "rewrittenQuery": "COMPONENT1"},
                ],
                "skip": 0, "take": 2, "requiresGlobalStatistics": true,
            },
        })))
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(body_string_contains("documentCount"))
        .and(header_exists("x-ms-documentdb-partitionkeyrangeid"))
        .respond_with(page(json!([{"documentCount": 2, "fullTextStatistics": []}])))
        .with_priority(1)
        .mount(&server)
        .await;
    let doc = |n: u8, id: &str, scores: [f64; 2]| {
        json!({
            "_rid": rid(n),
            "payload": {"componentScores": scores, "payload": {"id": id, "text": id, "VectorScore": scores[1]}},
        })
    };
    for (component, range, items) in [
        ("COMPONENT0 4", "0", json!([doc(1, "a", [0.9, 0.1]), doc(2, "b", [0.1, 0.8])])),
        ("COMPONENT0 4", "1", json!([])),
        ("COMPONENT1", "0", json!([doc(2, "b", [0.1, 0.8]), doc(1, "a", [0.9, 0.1])])),
        ("COMPONENT1", "1", json!([doc(3, "c", [0.5, 0.5])])),
    ] {
        Mock::given(method("POST"))
            .and(path(DOCS))
            .and(header("x-ms-documentdb-partitionkeyrangeid", range))
            .and(body_string_contains(component))
            .respond_with(page(items))
            .with_priority(1)
            .mount(&server)
            .await;
    }
    let options = CosmosSearchOptions {
        k: 2,
        search_type: Some(CosmosSearchType::Hybrid),
        full_text_rank_filter: Some(vec![FullTextRankFilter {
            search_field: "text".into(),
            search_text: "red apple".into(),
        }]),
        ..CosmosSearchOptions::default()
    };
    let hits = store.similarity_search_with_options("fruit", &options).await.unwrap();
    let ids: Vec<&str> = hits.iter().map(|(d, _)| d.metadata["id"].as_str().unwrap()).collect();
    // a and b tie on RRF (1/61 + 1/63); the larger resource id wins.
    assert_eq!(ids, ["b", "a"]);
}

#[tokio::test]
async fn adds_in_transactional_batches_and_deletes() {
    let server = MockServer::start().await;
    let store = store(&server, Arc::new(Mutex::new(Vec::new()))).await;
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-cosmos-is-batch-request", "True"))
        .and(header("x-ms-documentdb-partitionkey", "[\"x1\"]"))
        .and(body_string_contains("\"operationType\":\"Create\""))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([{"statusCode": 201}])))
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/dbs/db/colls/c/docs/x1"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let ids = store.add_texts(vec!["hello".into()], None, Some(vec!["x1".into()])).await.unwrap();
    assert_eq!(ids, ["x1"]);
    assert!(store.delete_ids(&ids, None).await.unwrap());
    assert!(store.add_texts(vec![], None, None).await.is_err());
}

#[tokio::test]
async fn repairs_a_partition_split_and_retrieves() {
    use langchain_core::retrievers::Retriever;
    let server = MockServer::start().await;
    let store = Arc::new(store(&server, Arc::new(Mutex::new(Vec::new()))).await);
    // The routing map is read once, then refreshed after the split.
    Mock::given(method("GET"))
        .and(path("/dbs/db/colls/c/pkranges"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"PartitionKeyRanges": [
            {"id": "0", "minInclusive": "", "maxExclusive": "7F"},
            {"id": "1", "minInclusive": "7F", "maxExclusive": "FF"},
        ]})))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/dbs/db/colls/c/pkranges"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"PartitionKeyRanges": [
            {"id": "0", "minInclusive": "", "maxExclusive": "7F"},
            {"id": "1", "minInclusive": "7F", "maxExclusive": "FF"},
            {"id": "2", "minInclusive": "7F", "maxExclusive": "BF", "parents": ["1"]},
            {"id": "3", "minInclusive": "BF", "maxExclusive": "FF", "parents": ["1"]},
        ]})))
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-cosmos-is-query-plan-request", "True"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "queryInfo": {
                "top": 2, "orderBy": ["Descending"], "hasNonStreamingOrderBy": true,
                "rewrittenQuery": "SELECT TOP 2 c._rid, [] AS orderByItems, {} AS payload FROM c WHERE ({documentdb-formattableorderbyquery-filter})",
            },
            "queryRanges": [{"min": "", "max": "FF", "isMinInclusive": true, "isMaxInclusive": false}],
        })))
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(DOCS))
        .and(header("x-ms-documentdb-partitionkeyrangeid", "1"))
        .respond_with(
            ResponseTemplate::new(410)
                .insert_header("x-ms-substatus", "1002")
                .set_body_json(json!({"code": "Gone", "message": "split"})),
        )
        .with_priority(1)
        .mount(&server)
        .await;
    for (range, id, score) in [("0", "a", 0.9), ("2", "b", 0.8), ("3", "c", 0.1)] {
        Mock::given(method("POST"))
            .and(path(DOCS))
            .and(header("x-ms-documentdb-partitionkeyrangeid", range))
            .respond_with(page(json!([{"orderByItems": [{"item": score}], "payload": {"id": id, "text": id, "metadata": {}, "VectorScore": score}}])))
            .with_priority(1)
            .mount(&server)
            .await;
    }
    let retriever =
        Arc::clone(&store).as_retriever("vector", 2, CosmosSearchOptions::default()).unwrap();
    let documents = retriever.retrieve("q").await.unwrap();
    let ids: Vec<&str> = documents.iter().map(|d| d.metadata["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["a", "b"]);
    // The query plan of the next search carries the session token.
    retriever.retrieve("q").await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let plans: Vec<_> = requests
        .iter()
        .filter(|r| r.headers.contains_key("x-ms-cosmos-is-query-plan-request"))
        .collect();
    assert!(plans[0].headers.get("x-ms-session-token").is_none());
    assert_eq!(plans[1].headers.get("x-ms-session-token").unwrap(), "0:-1#10");
    assert!(
        AzureCosmosDBNoSqlVectorStoreRetriever::new(
            store,
            "mmr",
            5,
            CosmosSearchOptions::default()
        )
        .is_err()
    );
}
