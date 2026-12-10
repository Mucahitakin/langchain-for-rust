//! Replicate against a local server.

#![cfg(feature = "replicate")]
#![allow(clippy::unwrap_used)]

mod common;

use std::time::Duration;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::Replicate;
use langchain_core::language_models::collect_stream;
use langchain_core::*;
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const CREATE: &str = "/models/meta/llama-3-8b/predictions";

fn model(server: &MockServer, name: &str) -> Replicate {
    Replicate::with_config(name, &KEY.into(), HttpConfig::new(server.uri()))
        .unwrap()
        .with_poll_interval(Duration::from_millis(10))
}

fn prediction(status: &str, output: Value) -> Value {
    json!({
        "id": "pred123", "status": status, "output": output, "error": null,
        "urls": {"get": "https://api.replicate.com/v1/predictions/pred123"},
        "metrics": {"input_token_count": 7, "output_token_count": 3}
    })
}

#[tokio::test]
async fn waits_for_the_prediction() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(CREATE))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(header("prefer", "wait=60"))
        .respond_with(
            ResponseTemplate::new(201).set_body_json(prediction("succeeded", json!(["Hel", "lo"]))),
        )
        .mount(&server)
        .await;
    let model = model(&server, "meta/llama-3-8b").with_input("top_p", json!(0.9));
    assert_eq!(model.provider(), "replicate");
    let mut request = ChatRequest::new(vec![Message::system("Be brief"), Message::human("Hi")])
        .with_max_tokens(20);
    request.temperature = Some(0.5);
    request.stop = vec!["\n\n".into(), "END".into()];
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "Hello");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(reply.usage.unwrap().total(), 10);
    // Usage callbacks read the model from `model_name`.
    assert_eq!(reply.response_metadata["model_name"], "meta/llama-3-8b");
    let body = sent(&server, 0).await;
    assert_eq!(
        body,
        json!({"input": {
            "prompt": "System: Be brief\n\nHuman: Hi\n\nAI:", "top_p": 0.9, "max_tokens": 20,
            "temperature": 0.5, "stop_sequences": "\n\n,END"
        }})
    );
}

#[tokio::test]
async fn polls_versions_until_done() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/predictions"))
        .respond_with(ResponseTemplate::new(201).set_body_json(prediction("starting", Value::Null)))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/predictions/pred123"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(prediction("processing", Value::Null)),
        )
        .up_to_n_times(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/predictions/pred123"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(prediction("succeeded", json!("Done"))),
        )
        .mount(&server)
        .await;
    let model = model(&server, "owner/model:abc123").with_system_prompt_key("system_prompt");
    let request = ChatRequest::new(vec![Message::system("Be brief"), Message::human("Hi")]);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "Done");
    let body = sent(&server, 0).await;
    assert_eq!(body["version"], "abc123");
    assert_eq!(body["input"], json!({"prompt": "Hi", "system_prompt": "Be brief"}));
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
}

#[tokio::test]
async fn cancels_at_the_time_limit() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(CREATE))
        .respond_with(
            ResponseTemplate::new(201).set_body_json(prediction("processing", Value::Null)),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/predictions/pred123"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(prediction("processing", Value::Null)),
        )
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/predictions/pred123/cancel"))
        .respond_with(ResponseTemplate::new(200).set_body_json(prediction("canceled", Value::Null)))
        .expect(1)
        .mount(&server)
        .await;
    let model = model(&server, "meta/llama-3-8b")
        .with_timeout(Duration::from_millis(100))
        .with_wait(Duration::ZERO);
    let error = model.generate(&ask("Hi")).await.unwrap_err();
    assert!(matches!(error, Error::Timeout(_)), "{error}");
    let create = &server.received_requests().await.unwrap()[0];
    assert!(create.headers.get("prefer").is_none());
}

fn sse(events: &[(&str, &str)]) -> ResponseTemplate {
    let body: String = events.iter().map(|(e, d)| format!("event: {e}\ndata: {d}\n\n")).collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

async fn stream_server(stream_host: &str) -> MockServer {
    let server = MockServer::start().await;
    let stream_url = format!("http://{stream_host}:{}/v1/stream/pred123", server.address().port());
    let mut created = prediction("starting", Value::Null);
    created["urls"]["stream"] = stream_url.into();
    Mock::given(method("POST"))
        .and(path(CREATE))
        .respond_with(ResponseTemplate::new(201).set_body_json(created))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/stream/pred123"))
        .and(header("accept", "text/event-stream"))
        .respond_with(sse(&[("output", "Hel"), ("output", "lo"), ("output", ""), ("done", "{}")]))
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn streams_server_sent_events() {
    let server = stream_server("127.0.0.1").await;
    let stream = model(&server, "meta/llama-3-8b").stream(&ask("Hi")).await.unwrap();
    let reply = collect_stream(stream).await.unwrap();
    assert_eq!(reply.text(), "Hello");
    assert_eq!(reply.id.as_deref(), Some("pred123"));
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(reply.response_metadata["model_name"], "meta/llama-3-8b");
    let requests = server.received_requests().await.unwrap();
    let create: Value = requests[0].body_json().unwrap();
    assert_eq!(create["stream"], true);
    assert!(requests[0].headers.get("prefer").is_none());
    // The stream is on the API's own host, so it gets the token.
    assert_eq!(requests[1].headers["authorization"], format!("Bearer {KEY}").as_str());
}

#[tokio::test]
async fn the_token_never_goes_to_another_stream_host() {
    let server = stream_server("localhost").await;
    let stream = model(&server, "meta/llama-3-8b").stream(&ask("Hi")).await.unwrap();
    assert_eq!(collect_stream(stream).await.unwrap().text(), "Hello");
    let requests = server.received_requests().await.unwrap();
    assert!(requests[1].headers.get("authorization").is_none());
}

#[tokio::test]
async fn stream_errors_and_failed_predictions_are_errors() {
    let server = MockServer::start().await;
    let mut created = prediction("starting", Value::Null);
    created["urls"]["stream"] = format!("{}/s", server.uri()).into();
    Mock::given(method("POST"))
        .and(path(CREATE))
        .respond_with(ResponseTemplate::new(201).set_body_json(created))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/s"))
        .respond_with(sse(&[
            ("output", "Hi"),
            ("error", r#"{"detail": "out of memory"}"#),
            ("done", r#"{"reason": "error"}"#),
        ]))
        .mount(&server)
        .await;
    let streaming = model(&server, "meta/llama-3-8b");
    let results: Vec<_> =
        futures::StreamExt::collect(streaming.stream(&ask("Hi")).await.unwrap()).await;
    let error = results.into_iter().find_map(Result::err).unwrap();
    assert!(error.to_string().contains("out of memory"), "{error}");

    let server = MockServer::start().await;
    let mut failed = prediction("failed", Value::Null);
    failed["error"] = "CUDA error".into();
    Mock::given(method("POST"))
        .and(path(CREATE))
        .respond_with(ResponseTemplate::new(201).set_body_json(failed))
        .mount(&server)
        .await;
    let error = model(&server, "meta/llama-3-8b").generate(&ask("Hi")).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, .. } if provider == "replicate"));
    assert!(error.to_string().contains("CUDA error"));
}

#[tokio::test]
async fn errors_hide_the_token_and_tools_are_refused() {
    let server = serve(CREATE, None, unauthorized()).await;
    let model = model(&server, "meta/llama-3-8b");
    check_error_hides_key(&model, "replicate").await;
    let error = model.generate(&ask("Hi").with_tools(vec![tool()])).await.unwrap_err();
    assert!(matches!(error, Error::InvalidInput(_)));
    assert!(Replicate::new("meta/../x", &KEY.into()).is_err());
    assert!(Replicate::new("no-owner", &KEY.into()).is_err());
}
