//! Requests to the E2B API and to `envd`, against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, SandboxBackend};
use langchain_core::{Error, SecretString};
use langchain_e2b::{E2BConfig, E2BProvider, EnvResolver, GetOrCreate};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const KEY: &str = "e2b-secret-key-123";
const TOKEN: &str = "envd-token-456";
const ID: &str = "sbx1";

fn config(server: &MockServer) -> E2BConfig {
    let mut config = E2BConfig::new(SecretString::new(KEY));
    config.api_url = Some(server.uri());
    config.sandbox_url = Some(server.uri());
    config
}

fn sandbox() -> Value {
    json!({
        "sandboxID": ID,
        "templateID": "base",
        "clientID": "c",
        "envdVersion": "0.5.0",
        "envdAccessToken": TOKEN,
    })
}

/// A Connect stream: enveloped JSON messages and the end of the stream.
fn stream(events: &[Value], end: Value) -> Vec<u8> {
    let mut body = Vec::new();
    let frames = events.iter().map(|event| (0u8, json!({"event": event})));
    for (flags, message) in frames.chain([(2u8, end)]) {
        let bytes = serde_json::to_vec(&message).unwrap();
        body.push(flags);
        body.extend((bytes.len() as u32).to_be_bytes());
        body.extend(bytes);
    }
    body
}

fn unwrap_envelope(request: &Request) -> Value {
    assert_eq!(request.body[0], 0);
    serde_json::from_slice(&request.body[5..]).unwrap()
}

async fn created(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path("/v2/sandboxes"))
        .and(header("x-api-key", KEY))
        .and(body_json(json!({
            "templateID": "base",
            "timeout": 1800,
            "metadata": {},
            "envVars": {},
        })))
        .respond_with(ResponseTemplate::new(201).set_body_json(sandbox()))
        .expect(1)
        .mount(server)
        .await;
}

async fn process(server: &MockServer, reply: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path("/process.Process/Start"))
        .and(header("content-type", "application/connect+json"))
        .and(header("connect-protocol-version", "1"))
        .and(header("e2b-sandbox-id", ID))
        .and(header("e2b-sandbox-port", "49983"))
        .and(header("x-access-token", TOKEN))
        .and(header("keepalive-ping-interval", "50"))
        .respond_with(reply)
        .mount(server)
        .await;
}

fn no_env() -> EnvResolver {
    Arc::new(|_| None)
}

#[tokio::test]
async fn creates_sandboxes_and_runs_commands_through_envd() {
    let server = MockServer::start().await;
    created(&server).await;
    let body = stream(
        &[
            json!({"start": {"pid": 12}}),
            json!({"data": {"stdout": STANDARD.encode("hello\n")}}),
            json!({"keepalive": {}}),
            json!({"data": {"stderr": STANDARD.encode("warn")}}),
            json!({"end": {"exitCode": 3, "exited": true, "status": "exit status 3"}}),
        ],
        json!({}),
    );
    process(&server, ResponseTemplate::new(200).set_body_raw(body, "application/connect+json"))
        .await;

    let provider = E2BProvider::with_config(config(&server)).with_env_resolver(no_env());
    let backend = provider.get_or_create(GetOrCreate::default()).await.unwrap();
    assert_eq!(backend.id(), ID);
    let response = backend.execute("make test", Some(Duration::from_secs(90))).await.unwrap();
    assert_eq!(response.output, "hello\n\nwarn");
    assert_eq!(response.exit_code, Some(3));

    let requests = server.received_requests().await.unwrap();
    let start = requests.iter().find(|r| r.url.path() == "/process.Process/Start").unwrap();
    assert_eq!(start.headers.get("connect-timeout-ms").unwrap(), "90000");
    assert_eq!(
        unwrap_envelope(start),
        json!({
            "process": {
                "cmd": "/bin/bash",
                "args": ["-l", "-c", "make test"],
                "envs": {},
                "cwd": "/home/user",
            },
            "stdin": false,
        })
    );
}

#[tokio::test]
async fn timeouts_and_sandbox_errors_become_results() {
    let server = MockServer::start().await;
    let late = stream(
        &[json!({"start": {"pid": 1}})],
        json!({"error": {"code": "deadline_exceeded", "message": "too slow"}}),
    );
    process(&server, ResponseTemplate::new(200).set_body_raw(late, "application/connect+json"))
        .await;
    let info: langchain_e2b::SandboxInfo = serde_json::from_value(sandbox()).unwrap();
    let runner = langchain_e2b::E2B::new(config(&server)).unwrap().runner(&info).unwrap();
    let response = runner.execute("sleep 9", Some(Duration::from_secs(2))).await.unwrap();
    assert_eq!(response.exit_code, Some(124));
    assert_eq!(response.output, "Command timed out after 2 seconds");

    // A stream that does not end in time is cut locally.
    let server = MockServer::start().await;
    process(&server, ResponseTemplate::new(200).set_delay(Duration::from_secs(10))).await;
    let runner = langchain_e2b::E2B::new(config(&server)).unwrap().runner(&info).unwrap();
    let started = Instant::now();
    let response = runner.execute("sleep 9", Some(Duration::from_millis(300))).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(response.output, "Command timed out after 0.3 seconds");

    let server = MockServer::start().await;
    process(
        &server,
        ResponseTemplate::new(502).set_body_json(json!({"code": "unavailable", "message": "gone"})),
    )
    .await;
    let runner = langchain_e2b::E2B::new(config(&server)).unwrap().runner(&info).unwrap();
    let response = runner.execute("true", None).await.unwrap();
    assert_eq!(response.exit_code, Some(1));
    assert!(response.output.starts_with("Error executing command (SandboxException):"));
    assert!(!response.output.contains(TOKEN));
}

#[tokio::test]
async fn files_are_checked_with_stat_then_moved() {
    let server = MockServer::start().await;
    let stat = |p: &str, reply: ResponseTemplate| {
        Mock::given(method("POST"))
            .and(path("/filesystem.Filesystem/Stat"))
            .and(header("x-access-token", TOKEN))
            .and(body_json(json!({"path": p})))
            .respond_with(reply)
    };
    let file = json!({"entry": {"name": "a.txt", "type": "FILE_TYPE_FILE", "path": "/w/a.txt"}});
    let dir = json!({"entry": {"name": "w", "type": "FILE_TYPE_DIRECTORY", "path": "/w"}});
    let missing = ResponseTemplate::new(404).set_body_json(json!({"code": "not_found"}));
    stat("/w/a.txt", ResponseTemplate::new(200).set_body_json(file)).mount(&server).await;
    stat("/w", ResponseTemplate::new(200).set_body_json(dir)).mount(&server).await;
    stat("/new.txt", missing.clone()).mount(&server).await;
    stat("/gone", missing).mount(&server).await;
    Mock::given(method("GET"))
        .and(path("/files"))
        .and(query_param("path", "/w/a.txt"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(b"content".to_vec()))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/files"))
        .and(query_param("path", "/new.txt"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!([{"name": "new.txt", "type": "file", "path": "/new.txt"}])),
        )
        .expect(1)
        .mount(&server)
        .await;

    let info: langchain_e2b::SandboxInfo = serde_json::from_value(sandbox()).unwrap();
    let backend = langchain_e2b::E2B::new(config(&server))
        .unwrap()
        .runner(&info)
        .unwrap()
        .into_backend()
        .unwrap();
    let paths = ["/w/a.txt", "/w", "/gone"].map(|p| VirtualPath::parse(p).unwrap());
    let read = backend.download_files(&paths).await.unwrap();
    assert_eq!(read[0].content.as_deref(), Some(&b"content"[..]));
    assert_eq!(read[1].error, Some(FileOperationError::IsDirectory));
    assert_eq!(read[2].error, Some(FileOperationError::FileNotFound));

    let files = vec![
        (VirtualPath::parse("/new.txt").unwrap(), b"new".to_vec()),
        (VirtualPath::parse("/w").unwrap(), b"x".to_vec()),
    ];
    let written = backend.upload_files(files).await.unwrap();
    assert_eq!(written[0].error, None);
    assert_eq!(written[1].error, Some(FileOperationError::IsDirectory));

    let requests = server.received_requests().await.unwrap();
    let upload = requests.iter().find(|r| r.method.as_str() == "POST" && r.url.path() == "/files");
    let text = String::from_utf8_lossy(&upload.unwrap().body).into_owned();
    assert!(text.contains("name=\"file\"; filename=\"/new.txt\""), "{text}");
}

#[tokio::test]
async fn connects_kills_and_reports_missing_sandboxes() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/sandboxes/{ID}/connect")))
        .and(body_json(json!({"timeout": 600})))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path(format!("/sandboxes/{ID}")))
        .respond_with(ResponseTemplate::new(204))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/sandboxes/nope"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "not found"})))
        .mount(&server)
        .await;
    let provider = E2BProvider::with_config(config(&server));
    let args = GetOrCreate {
        sandbox_id: Some(ID.into()),
        timeout: Some(Duration::from_secs(600)),
        ..Default::default()
    };
    provider.get_or_create(args).await.unwrap();
    provider.delete(ID).await.unwrap();
    let error = provider.delete("nope").await.unwrap_err();
    assert!(error.to_string().contains("sandbox not found: nope"), "{error}");
}

#[tokio::test]
async fn credentials_and_timeouts_are_checked() {
    let provider = E2BProvider::new().with_env_resolver(no_env());
    let error = provider.get_or_create(GetOrCreate::default()).await.err().unwrap();
    assert!(matches!(error, Error::Config(_)));
    assert!(error.to_string().contains("DEEPAGENTS_CODE_E2B_API_KEY"));

    let resolve: EnvResolver = Arc::new(|name| match name {
        "E2B_API_KEY" => Some(KEY.into()),
        "E2B_SANDBOX_TIMEOUT" => Some("soon".into()),
        _ => None,
    });
    let provider = E2BProvider::new().with_env_resolver(resolve);
    let error = provider.get_or_create(GetOrCreate::default()).await.err().unwrap();
    assert!(error.to_string().contains("timeout must be an integer number of seconds"));

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/sandboxes"))
        .respond_with(
            ResponseTemplate::new(401).set_body_json(json!({"message": format!("bad {KEY}")})),
        )
        .mount(&server)
        .await;
    let provider = E2BProvider::with_config(config(&server));
    let error = provider.get_or_create(GetOrCreate::default()).await.err().unwrap();
    assert!(matches!(error, Error::Provider { status: Some(401), .. }));
    assert!(!error.to_string().contains(KEY));
}
