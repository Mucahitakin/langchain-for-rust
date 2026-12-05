//! Jina AI against a local server.

#![cfg(feature = "jina")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::document_compressors::JinaRerank;
use langchain_community::embeddings::JinaEmbeddings;
use langchain_core::documents::{RELEVANCE_SCORE, Reranker};
use langchain_core::*;
use serde_json::json;
use wiremock::ResponseTemplate;

fn embeddings(server: &wiremock::MockServer) -> JinaEmbeddings {
    JinaEmbeddings::with_config("jina-embeddings-v3", &KEY.into(), HttpConfig::new(server.uri()))
        .unwrap()
}

#[tokio::test]
async fn embeds_with_retrieval_tasks() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    let embeddings = embeddings(&server).with_dimensions(256).with_late_chunking(true);
    check_embeddings(&embeddings, &server, "jina-embeddings-v3").await;
    let document = sent(&server, 0).await;
    assert_eq!(document["task"], "retrieval.passage");
    assert_eq!(document["dimensions"], 256);
    assert_eq!(document["late_chunking"], true);
    assert_eq!(document["embedding_type"], "float");
    assert_eq!(sent(&server, 1).await["task"], "retrieval.query");
}

#[tokio::test]
async fn sends_a_fixed_task_or_none() {
    let server = serve_embeddings("/embeddings", Some(KEY)).await;
    embeddings(&server).with_task("text-matching").embed_query("x").await.unwrap();
    assert_eq!(sent(&server, 0).await["task"], "text-matching");
    embeddings(&server).without_task().embed_documents(&["x".into()]).await.unwrap();
    assert!(sent(&server, 1).await.get("task").is_none());
}

#[tokio::test]
async fn reranks_with_scores() {
    let reply = ResponseTemplate::new(200).set_body_json(json!({
        "model": "jina-reranker-v2-base-multilingual", "usage": {"total_tokens": 9},
        "results": [{"index": 2, "relevance_score": 0.7}, {"index": 1, "relevance_score": 0.3}]
    }));
    let server = serve("/rerank", Some(KEY), reply).await;
    let reranker = JinaRerank::with_config(&KEY.into(), HttpConfig::new(server.uri())).unwrap();
    let docs = vec![Document::new("a"), Document::new("b"), Document::new("c")];
    let kept = reranker.compress(docs, "q").await.unwrap();
    let texts: Vec<_> = kept.iter().map(|d| d.page_content.as_str()).collect();
    assert_eq!(texts, ["c", "b"]);
    assert_eq!(kept[1].metadata[RELEVANCE_SCORE], json!(0.3));
    assert_eq!(
        sent(&server, 0).await,
        json!({"model": "jina-reranker-v2-base-multilingual", "query": "q",
               "documents": ["a", "b", "c"], "top_n": 3, "return_documents": false})
    );
}

#[tokio::test]
async fn errors_hide_the_key() {
    let failure = unauthorized();
    let server = serve("/embeddings", None, failure.clone()).await;
    wiremock::Mock::given(wiremock::matchers::path("/rerank"))
        .respond_with(failure)
        .mount(&server)
        .await;
    let reranker = JinaRerank::with_config(&KEY.into(), HttpConfig::new(server.uri())).unwrap();
    for error in [
        embeddings(&server).embed_query("x").await.unwrap_err(),
        reranker.rerank("q", &["a"]).await.unwrap_err(),
    ] {
        assert!(
            matches!(&error, Error::Provider { provider, status: Some(401), .. } if provider == "jina"),
            "{error:?}"
        );
        let shown = format!("{error} {error:?}");
        assert!(!shown.contains(KEY), "{shown}");
    }
}
