//! The arXiv retriever against a local mock of the arXiv API.

#![cfg(feature = "arxiv")]
#![allow(clippy::unwrap_used)]

use langchain_community::HttpConfig;
use langchain_community::retrievers::ArxivRetriever;
use langchain_core::Retriever;
use langchain_core::utils::RetryPolicy;
use wiremock::matchers::{method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn config(server: &MockServer) -> HttpConfig {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    config
}

const FEED: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>arXiv Query</title>
  <entry>
<id>http://arxiv.org/abs/2005.11401v4</id>
<updated>2021-04-12T15:42:15Z</updated>
<published>2020-05-22T17:26:55Z</published>
<title>Retrieval-Augmented Generation for
  Knowledge-Intensive NLP Tasks</title>
<summary>Large pre-trained language models have been shown to store factual knowledge.</summary>
<author><name>Patrick Lewis</name></author>
<author><name>Ethan Perez</name></author>
<link href="http://arxiv.org/abs/2005.11401v4" rel="alternate" type="text/html"/>
<link title="pdf" href="http://arxiv.org/pdf/2005.11401v4" rel="related" type="application/pdf"/>
<arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
<category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
<id>http://arxiv.org/abs/2312.10997v5</id>
<published>2023-12-18T07:47:33Z</published>
<title>Second</title>
<summary>Another abstract.</summary>
<author><name>Yunfan Gao</name></author>
  </entry>
</feed>"#;

#[tokio::test]
async fn searches_and_parses_the_feed() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/query"))
        .and(query_param("search_query", "all:retrieval augmented"))
        .and(query_param("max_results", "2"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/atom+xml")
                .set_body_string(FEED),
        )
        .mount(&server)
        .await;
    let retriever = ArxivRetriever::with_config(config(&server)).unwrap().with_max_results(2);
    let documents = retriever.retrieve("retrieval augmented").await.unwrap();
    assert_eq!(documents.len(), 2);
    let first = &documents[0];
    assert_eq!(
        first.metadata["title"],
        "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
    );
    assert_eq!(first.metadata["authors"][1], "Ethan Perez");
    assert_eq!(first.metadata["published"], "2020-05-22T17:26:55Z");
    assert_eq!(first.metadata["pdf_url"], "http://arxiv.org/pdf/2005.11401v4");
    assert!(first.page_content.starts_with("Large pre-trained"));
    assert_eq!(documents[1].metadata["title"], "Second");
}

#[tokio::test]
async fn fetches_ids_and_reports_http_errors() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/query"))
        .and(query_param("id_list", "2005.11401"))
        .respond_with(ResponseTemplate::new(200).set_body_string(FEED))
        .mount(&server)
        .await;
    // `max_results` also bounds what is returned.
    let retriever = ArxivRetriever::with_config(config(&server)).unwrap().with_max_results(1);
    assert_eq!(retriever.retrieve("2005.11401").await.unwrap().len(), 1);
    let error = retriever.retrieve("nothing mounted").await.unwrap_err();
    assert!(error.to_string().contains("404"), "{error}");
}
