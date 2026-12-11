//! The requests tools against a local server.

#![cfg(feature = "requests")]
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use langchain_community::tools::requests::DANGEROUS_REQUESTS_ERROR;
use langchain_community::tools::{
    GenericRequestsWrapper, RequestsGetTool, RequestsToolkit, ResponseContentType,
};
use langchain_core::Error;
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn the_tools_need_the_dangerous_requests_opt_in() {
    let wrapper = GenericRequestsWrapper::new().unwrap();
    let error = RequestsGetTool::new(wrapper.clone(), false).unwrap_err();
    assert!(matches!(&error, Error::Config(m) if m == DANGEROUS_REQUESTS_ERROR), "{error}");
    assert!(RequestsToolkit::new(wrapper.clone(), false).get_tools().is_err());
    let tools = RequestsToolkit::new(wrapper, true).get_tools().unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(
        names,
        ["requests_get", "requests_post", "requests_patch", "requests_put", "requests_delete"]
    );
    assert_eq!(tools[0].definition().parameters["required"], json!(["url"]));
    assert_eq!(tools[1].definition().parameters["required"], json!(["text"]));
}

#[tokio::test]
async fn sends_requests_and_returns_the_body_whatever_the_status() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/missing"))
        .and(header("x-team", "a"))
        .respond_with(ResponseTemplate::new(404).set_body_string("not here"))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/items"))
        .and(body_json(json!({"name": "x"})))
        .and(header("content-type", "application/json"))
        .respond_with(ResponseTemplate::new(201).set_body_string("{\"id\": 1}"))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/items/1"))
        .respond_with(ResponseTemplate::new(204))
        .mount(&server)
        .await;
    let headers = BTreeMap::from([("x-team".to_owned(), "a".to_owned())]);
    let wrapper = GenericRequestsWrapper::new().unwrap().with_headers(&headers).unwrap();
    let tools = RequestsToolkit::new(wrapper.clone(), true).get_tools().unwrap();
    let base = server.uri();

    // Quotes around the URL are stripped, as `_clean_url` does.
    let got = tools[0].call(json!({"url": format!("'{base}/missing'")})).await.unwrap();
    assert_eq!(got, "not here");
    let text = json!({"url": format!("{base}/items"), "data": {"name": "x"}}).to_string();
    assert_eq!(tools[1].call(json!({"text": text})).await.unwrap(), "{\"id\": 1}");
    assert_eq!(tools[4].call(json!({"url": format!("{base}/items/1")})).await.unwrap(), "");

    // The JSON wrapper returns the parsed body as JSON.
    let json_tools =
        RequestsToolkit::new(wrapper.with_response_content_type(ResponseContentType::Json), true)
            .get_tools()
            .unwrap();
    let got: Value =
        serde_json::from_str(&json_tools[1].call(json!({"text": text})).await.unwrap()).unwrap();
    assert_eq!(got, json!({"id": 1}));
}

#[tokio::test]
async fn bad_input_of_a_data_request_is_the_answer() {
    let tools =
        RequestsToolkit::new(GenericRequestsWrapper::new().unwrap(), true).get_tools().unwrap();
    let post = &tools[1];
    let missing = post.call(json!({"text": "{\"url\": \"http://127.0.0.1:1\"}"})).await.unwrap();
    assert_eq!(missing, "KeyError('data')");
    let broken = post.call(json!({"text": "not json"})).await.unwrap();
    assert!(broken.starts_with("JSONDecodeError("), "{broken}");
    // A failed GET is an error the model sees.
    let error = tools[0].call(json!({"url": "http://127.0.0.1:1/"})).await.unwrap_err();
    assert!(matches!(error, Error::Tool(_)), "{error}");
}
