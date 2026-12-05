//! Voyage AI against a local server.

#![cfg(feature = "voyageai")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::document_compressors::VoyageRerank;
use langchain_community::embeddings::VoyageEmbeddings;
use langchain_core::documents::{RELEVANCE_SCORE, Reranker};
use langchain_core::*;
use serde_json::json;
use wiremock::ResponseTemplate;

#[tokio::test]
async fn embeds_with_input_types_and_dimension() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    let embeddings =
        VoyageEmbeddings::with_config("voyage-3.5", &KEY.into(), HttpConfig::new(server.uri()))
            .unwrap()
            .with_output_dimension(512);
    check_embeddings(&embeddings, &server, "voyage-3.5").await;
    let document = sent(&server, 0).await;
    assert_eq!(document["input_type"], "document");
    assert_eq!(document["output_dimension"], 512);
    assert_eq!(sent(&server, 1).await["input_type"], "query");

    let batched = embeddings.with_batch_size(2);
    let texts: Vec<String> = ["a", "bb", "ccc"].map(String::from).to_vec();
    let vectors = batched.embed_documents(&texts).await.unwrap();
    // Each batch numbers its own inputs from 0.
    assert_eq!(vectors, vec![vec![0.0, 1.0], vec![1.0, 2.0], vec![0.0, 3.0]]);
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
}

#[tokio::test]
async fn reranks_with_scores() {
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "object": "list", "model": "rerank-2.5", "usage": {"total_tokens": 9},
        "data": [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.1}]
    }));
    let server = serve("/rerank", Some(KEY), reply).await;
    let reranker = VoyageRerank::with_config(&KEY.into(), HttpConfig::new(server.uri()))
        .unwrap()
        .with_top_k(Some(2));
    let kept = reranker.compress(vec![Document::new("a"), Document::new("b")], "q").await.unwrap();
    let texts: Vec<_> = kept.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(texts, ["b", "a"]);
    assert_eq!(kept[0].metadata[RELEVANCE_SCORE], json!(0.8));
    assert_eq!(
        sent(&server, 0).await,
        json!({"query": "q", "documents": ["a", "b"], "model": "rerank-2.5", "top_k": 2})
    );
}

#[tokio::test]
async fn errors_hide_the_key() {
    let failure =
        ResponseTemplate::new(401).set_body_json(json!({"detail": format!("bad key {KEY}")}));
    let server = serve("/embeddings", None, failure.clone()).await;
    wiremock::Mock::given(wiremock::matchers::path("/rerank"))
        .respond_with(failure)
        .mount(&server)
        .await;
    let config = || HttpConfig::new(server.uri());
    let embeddings = VoyageEmbeddings::with_config("m", &KEY.into(), config()).unwrap();
    let reranker = VoyageRerank::with_config(&KEY.into(), config()).unwrap();
    for error in [
        embeddings.embed_query("x").await.unwrap_err(),
        reranker.rerank("q", &["a"]).await.unwrap_err(),
    ] {
        assert!(
            matches!(&error, Error::Provider { provider, status: Some(401), .. } if provider == "voyageai"),
            "{error:?}"
        );
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(KEY), "{shown}");
    }
}
