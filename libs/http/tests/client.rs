//! Client behaviour against a local server.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use futures::StreamExt;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString};
use langchain_http::{HttpClient, HttpConfig, MultipartPart};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn client(server: &MockServer, change: impl FnOnce(&mut HttpConfig)) -> HttpClient {
    let mut config = HttpConfig::new(server.uri());
    config.retry.base_delay = Duration::from_millis(1);
    change(&mut config);
    HttpClient::new("test", config)
        .unwrap()
        .with_secret("authorization", "Bearer ", &SecretString::new("sk-secret"))
        .unwrap()
}

async fn serve(response: ResponseTemplate, expected_calls: u64) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(path("/x")).respond_with(response).expect(expected_calls).mount(&server).await;
    server
}

#[tokio::test]
async fn retries_transient_failures() {
    let server = MockServer::start().await;
    Mock::given(path("/x"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(2)
        .mount(&server)
        .await;
    Mock::given(path("/x"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
        .mount(&server)
        .await;
    let reply: Value = client(&server, |_| {}).post_json("/x", &json!({})).await.unwrap();
    assert_eq!(reply["ok"], true);
}

#[tokio::test]
async fn does_not_retry_client_errors_and_hides_the_key() {
    let body = json!({"error": {"message": "bad key sk-secret"}});
    let server = serve(ResponseTemplate::new(401).set_body_json(body), 1).await;
    let error = client(&server, |_| {}).post_json::<Value>("/x", &json!({})).await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(401), retryable: false, .. }));
    assert!(
        error.to_string().contains("[REDACTED]") && !format!("{error:?}").contains("sk-secret")
    );
}

#[tokio::test]
async fn does_not_follow_redirects() {
    let other = MockServer::start().await;
    let response = ResponseTemplate::new(307).insert_header("location", other.uri().as_str());
    let server = serve(response, 1).await;
    assert!(client(&server, |_| {}).post_json::<Value>("/x", &json!({})).await.is_err());
    assert!(other.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn bounds_size_and_time() {
    let server = serve(ResponseTemplate::new(200).set_body_string("x".repeat(2000)), 1).await;
    let small = client(&server, |c| c.max_response_bytes = 1000);
    let error = small.post_json::<Value>("/x", &json!({})).await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)));

    let slow = ResponseTemplate::new(200).set_delay(Duration::from_secs(30));
    let server = serve(slow, 1).await;
    let hasty = client(&server, |c| {
        c.timeout = Duration::from_millis(300);
        c.retry = RetryPolicy::none();
    });
    let error = hasty.post_json::<Value>("/x", &json!({})).await.unwrap_err();
    assert!(matches!(error, Error::Timeout(_)));
}

#[tokio::test]
async fn streams_the_body() {
    let server = serve(ResponseTemplate::new(200).set_body_string("abc"), 1).await;
    let mut stream = client(&server, |_| {}).post_stream("/x", &json!({})).await.unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap(), "abc");
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn get_sends_the_key_and_retries() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/x"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(2)
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/x"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
        .expect(1)
        .mount(&server)
        .await;
    let reply: Value = client(&server, |_| {}).get_json("/x").await.unwrap();
    assert_eq!(reply["ok"], true);
    let requests = server.received_requests().await.unwrap();
    assert!(requests.iter().all(|r| r.body.is_empty() && !r.headers.contains_key("content-type")));
}

#[tokio::test]
async fn get_hides_the_key_in_errors() {
    let body = json!({"error": {"message": "bad key sk-secret"}});
    let server = serve(ResponseTemplate::new(401).set_body_json(body), 1).await;
    let error = client(&server, |_| {}).get_json::<Value>("/x").await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(401), retryable: false, .. }));
    assert!(
        error.to_string().contains("[REDACTED]") && !format!("{error:?}").contains("sk-secret")
    );
}

#[tokio::test]
async fn get_bounds_size_and_time() {
    let server = serve(ResponseTemplate::new(200).set_body_string("x".repeat(2000)), 1).await;
    let small = client(&server, |c| c.max_response_bytes = 1000);
    let error = small.get_json::<Value>("/x").await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)));

    let slow = ResponseTemplate::new(200).set_delay(Duration::from_secs(30));
    let server = serve(slow, 1).await;
    let hasty = client(&server, |c| {
        c.timeout = Duration::from_millis(300);
        c.retry = RetryPolicy::none();
    });
    let error = hasty.get_json::<Value>("/x").await.unwrap_err();
    assert!(matches!(error, Error::Timeout(_)));
}

#[test]
fn rejects_plain_http_to_other_machines() {
    assert!(HttpClient::new("test", HttpConfig::new("http://api.example.com")).is_err());
    let mut config = HttpConfig::new("http://api.example.com");
    config.allow_insecure_http = true;
    assert!(HttpClient::new("test", config).is_ok());
}

struct Counting(std::sync::atomic::AtomicUsize);

#[async_trait::async_trait]
impl langchain_http::TokenSource for Counting {
    async fn token(&self) -> langchain_core::Result<SecretString> {
        let n = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(SecretString::new(format!("tok-secret-{n}")))
    }
}

#[tokio::test]
async fn token_sources_are_asked_per_request_and_hidden_in_errors() {
    let server = MockServer::start().await;
    Mock::given(path("/x"))
        .and(header("authorization", "Bearer tok-secret-1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": true})))
        .mount(&server)
        .await;
    Mock::given(path("/x"))
        .respond_with(ResponseTemplate::new(401).set_body_string("bad token tok-secret-0"))
        .mount(&server)
        .await;
    let source = std::sync::Arc::new(Counting(0.into()));
    let http = HttpClient::new("test", HttpConfig::new(server.uri())).unwrap().with_token_source(
        "authorization",
        "Bearer ",
        source,
    );
    let error = http.get_json::<Value>("/x").await.unwrap_err();
    let shown = format!("{error} {error:?}");
    assert!(shown.contains("[REDACTED]") && !shown.contains("tok-secret"), "{shown}");
    let reply: Value = http.get_json("/x").await.unwrap();
    assert_eq!(reply["ok"], true);
}

#[tokio::test]
async fn posts_forms_and_redacts_their_secrets() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(header("content-type", "application/x-www-form-urlencoded"))
        .and(wiremock::matchers::body_string("grant_type=a%3Ab&key=k+1%26"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"ok": 1})))
        .mount(&server)
        .await;
    Mock::given(path("/bad"))
        .respond_with(ResponseTemplate::new(400).set_body_string("unknown key k 1&"))
        .mount(&server)
        .await;
    let http = HttpClient::new("test", HttpConfig::new(server.uri()))
        .unwrap()
        .with_redacted(&SecretString::new("k 1&"));
    let reply: Value =
        http.post_form("/token", &[("grant_type", "a:b"), ("key", "k 1&")]).await.unwrap();
    assert_eq!(reply["ok"], 1);
    let error = http.post_form::<Value>("/bad", &[("key", "k 1&")]).await.unwrap_err();
    assert!(!error.to_string().contains("k 1&"), "{error}");
}

#[tokio::test]
async fn streams_get_responses() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/events"))
        .respond_with(ResponseTemplate::new(200).set_body_raw("data: hi\n\n", "text/event-stream"))
        .mount(&server)
        .await;
    let http = client(&server, |_| {});
    let bytes: Vec<_> = http.get_stream("/events").await.unwrap().collect().await;
    let body: Vec<u8> = bytes.into_iter().flat_map(|b| b.unwrap().to_vec()).collect();
    assert_eq!(body, b"data: hi\n\n");
}

#[tokio::test]
async fn put_and_delete_send_their_methods_and_accept_empty_bodies() {
    let server = MockServer::start().await;
    Mock::given(method("PUT"))
        .and(path("/r"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"put": true})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/r"))
        .respond_with(ResponseTemplate::new(204))
        .expect(1)
        .mount(&server)
        .await;
    let client = client(&server, |_| {});
    let reply: Value = client.put_json("/r", &json!({"a": 1})).await.unwrap();
    assert_eq!(reply["put"], true);
    let reply: Option<Value> = client.delete_json("/r").await.unwrap();
    assert!(reply.is_none());
}

#[tokio::test]
async fn posts_raw_bytes_with_their_content_type() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/_bulk"))
        .and(header("content-type", "application/x-ndjson"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"errors": false})))
        .expect(1)
        .mount(&server)
        .await;
    let client = client(&server, |_| {});
    let body = String::from("{\"index\":{}}\n{\"a\":1}\n");
    let reply: Value = client.post_bytes("/_bulk", "application/x-ndjson", body).await.unwrap();
    assert_eq!(reply["errors"], false);
    let sent = server.received_requests().await.unwrap();
    assert_eq!(sent[0].body, b"{\"index\":{}}\n{\"a\":1}\n");
}

#[tokio::test]
async fn sends_raw_requests_and_returns_headers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/form"))
        .and(header("content-type", "application/x-www-form-urlencoded"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-result", "done")
                .set_body_raw("<html>ok</html>", "text/html"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/bad"))
        .respond_with(ResponseTemplate::new(403).set_body_string("denied sk-secret"))
        .mount(&server)
        .await;
    let client = client(&server, |c| c.retry = RetryPolicy::none());
    let reply = client
        .send_raw("POST", "/form", Some(("application/x-www-form-urlencoded", "q=a".into())))
        .await
        .unwrap();
    assert_eq!(reply.status, 200);
    assert_eq!(reply.header("X-Result"), Some("done"));
    assert_eq!(&reply.body[..], b"<html>ok</html>");
    assert_eq!(server.received_requests().await.unwrap()[0].body, b"q=a");

    let error = client.send_raw("GET", "/bad", None).await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(403), .. }), "{error:?}");
    assert!(!error.to_string().contains("sk-secret"), "{error}");
    assert!(client.send_raw("BAD METHOD", "/x", None).await.is_err());

    let big = serve(ResponseTemplate::new(200).set_body_string("x".repeat(2000)), 1).await;
    let small = client_for(&big, 1000);
    assert!(matches!(small.send_raw("POST", "/x", None).await, Err(Error::LimitExceeded(_))));
}

#[tokio::test]
async fn posts_multipart_bodies_and_resends_them_on_retry() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/upload"))
        .respond_with(ResponseTemplate::new(503))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/upload"))
        .and(header("authorization", "Bearer sk-secret"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"text": "hi"})))
        .mount(&server)
        .await;
    let parts = [
        MultipartPart::text("model", "whisper-1"),
        MultipartPart::file("file", "a\r\nb\".mp3", "audio/mpeg", vec![0u8, 1, 2]),
    ];
    let reply: Value = client(&server, |_| {}).post_multipart("/upload", &parts).await.unwrap();
    assert_eq!(reply["text"], "hi");
    let sent = server.received_requests().await.unwrap();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[0].body, sent[1].body, "a retry sends the same body");
    let content_type = sent[1].headers.get("content-type").unwrap().to_str().unwrap();
    let boundary = content_type.strip_prefix("multipart/form-data; boundary=").unwrap();
    let body = &sent[1].body;
    let text = String::from_utf8_lossy(body);
    assert!(text.starts_with(&format!("--{boundary}\r\n")), "{text}");
    assert!(text.contains("name=\"model\"\r\n\r\nwhisper-1\r\n"), "{text}");
    assert!(text.contains("name=\"file\"; filename=\"a__b_.mp3\"\r\ncontent-type: audio/mpeg"));
    assert!(body.windows(5).any(|w| w == b"\x00\x01\x02\r\n"));
    assert!(text.ends_with(&format!("--{boundary}--\r\n")));
}

fn client_for(server: &MockServer, max: usize) -> HttpClient {
    client(server, |c| c.max_response_bytes = max)
}

#[tokio::test]
async fn openai_context_length_codes_classify_as_context_overflow() {
    let body = json!({"error": {
        "message": "This model's maximum context length is 8192 tokens.",
        "type": "invalid_request_error",
        "code": "context_length_exceeded"
    }});
    let server = serve(ResponseTemplate::new(400).set_body_json(body), 1).await;
    let error = client(&server, |_| {}).post_json::<Value>("/x", &json!({})).await.unwrap_err();
    assert!(error.to_string().contains("(context_length_exceeded)"), "{error}");
    assert_eq!(error.model_error_kind(), Some(langchain_core::ModelErrorKind::ContextOverflow));
}
