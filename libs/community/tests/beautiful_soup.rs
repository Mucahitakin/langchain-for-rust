//! `BeautifulSoupTransformer` and the `AsyncHtmlLoader` metadata against
//! Python's: `tests/data/beautiful_soup_reference.json` holds the output of
//! langchain_community's transformer and `_build_metadata`, run with
//! Beautiful Soup and `html.parser` on the documents of `langchain-soup`'s
//! reference (see its `_about`).

#![cfg(feature = "beautiful-soup")]
#![allow(clippy::unwrap_used)]

use langchain_community::document_transformers::{BeautifulSoupOptions, BeautifulSoupTransformer};
use langchain_core::Document;
use serde_json::Value;

fn strings(value: &Value) -> Vec<String> {
    value.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_owned()).collect()
}

fn options(value: &Value) -> BeautifulSoupOptions {
    let mut options = BeautifulSoupOptions::default();
    let object = value.as_object().unwrap();
    if let Some(tags) = object.get("unwanted_tags") {
        options.unwanted_tags = strings(tags);
    }
    if let Some(tags) = object.get("tags_to_extract") {
        options.tags_to_extract = strings(tags);
    }
    if let Some(classes) = object.get("unwanted_classnames") {
        options.unwanted_classnames = strings(classes);
    }
    if let Some(remove) = object.get("remove_lines") {
        options.remove_lines = remove.as_bool().unwrap();
    }
    if let Some(remove) = object.get("remove_comments") {
        options.remove_comments = remove.as_bool().unwrap();
    }
    options
}

#[test]
fn transforms_like_python() {
    let reference: Value =
        serde_json::from_str(include_str!("data/beautiful_soup_reference.json")).unwrap();
    let all_options: Vec<BeautifulSoupOptions> =
        reference["options"].as_array().unwrap().iter().map(options).collect();
    let transformer = BeautifulSoupTransformer::new();
    let mut failures = Vec::new();
    let cases = reference["cases"].as_array().unwrap();
    for (i, case) in cases.iter().enumerate() {
        let html = case["html"].as_str().unwrap();
        for (j, options) in all_options.iter().enumerate() {
            let got = transformer
                .transform_documents_with(vec![Document::new(html)], options)
                .remove(0)
                .page_content;
            let want = case["transformed"][j].as_str().unwrap();
            if got != want {
                failures.push(format!(
                    "case {i}, options {j}: {html:?}\n  got  {got:?}\n  want {want:?}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} differ:\n{}",
        failures.len(),
        cases.len() * all_options.len(),
        failures[..failures.len().min(10)].join("\n")
    );
}

#[cfg(feature = "async-html")]
#[tokio::test]
async fn builds_metadata_like_python() {
    use langchain_community::document_loaders::AsyncHtmlLoader;
    use langchain_core::BaseLoader;
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let reference: Value =
        serde_json::from_str(include_str!("data/beautiful_soup_reference.json")).unwrap();
    let cases = reference["cases"].as_array().unwrap();
    let server = MockServer::start().await;
    for (i, case) in cases.iter().enumerate() {
        Mock::given(path(format!("/{i}")))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                case["html"].as_str().unwrap().as_bytes().to_vec(),
                "text/html; charset=utf-8",
            ))
            .mount(&server)
            .await;
    }
    let urls: Vec<String> = (0..cases.len()).map(|i| format!("{}/{i}", server.uri())).collect();
    let documents =
        AsyncHtmlLoader::new(urls.clone()).with_requests_per_second(16).load().await.unwrap();
    let mut failures = Vec::new();
    for ((case, document), url) in cases.iter().zip(&documents).zip(&urls) {
        let mut want = case["metadata"].as_object().unwrap().clone();
        want.insert("source".into(), Value::from(url.as_str()));
        assert_eq!(document.page_content, case["html"].as_str().unwrap());
        if document.metadata != want {
            failures.push(format!(
                "{:?}\n  got  {:?}\n  want {want:?}",
                case["html"], document.metadata
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} differ:\n{}",
        failures.len(),
        failures[..failures.len().min(10)].join("\n")
    );
}
