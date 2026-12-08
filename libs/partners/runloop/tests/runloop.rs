//! Requests to the Runloop API, against a local server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, SandboxBackend};
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, SecretString};
use langchain_runloop::{EnvResolver, GetOrCreate, HttpConfig, Runloop, RunloopProvider};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, body_partial_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "rl-secret-key-123";
const DEVBOX: &str = "dbx_1";

fn client(server: &MockServer) -> Runloop {
    let mut config = HttpConfig::new(server.uri());
    config.retry = RetryPolicy::none();
    Runloop::with_config(SecretString::new(KEY), config)
        .unwrap()
        .with_check_interval(Duration::from_millis(10))
        .with_wait_timeout(Duration::from_secs(5))
}

async fn started(server: &MockServer, execution: Value) {
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/execute_async")))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(execution))
        .expect(1)
        .mount(server)
        .await;
}

fn wait_path() -> String {
    format!("/v1/devboxes/{DEVBOX}/executions/ex_1/wait_for_status")
}

#[tokio::test]
async fn runs_commands_and_long_polls_until_they_complete() {
    let server = MockServer::start().await;
    started(&server, json!({"execution_id": "ex_1", "status": "running"})).await;
    // The first long poll ends without a change.
    Mock::given(method("POST"))
        .and(path(wait_path()))
        .and(body_json(json!({"statuses": ["completed"], "timeout_seconds": 25})))
        .respond_with(ResponseTemplate::new(408).set_body_json(json!({"message": "timeout"})))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(wait_path()))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "execution_id": "ex_1",
            "status": "completed",
            "exit_status": 2,
            "stdout": "out",
            "stderr": "err",
        })))
        .with_priority(2)
        .mount(&server)
        .await;

    let runner = client(&server).runner(DEVBOX);
    let response = runner.execute("make", None).await.unwrap();
    assert_eq!(response.output, "out\nerr");
    assert_eq!(response.exit_code, Some(2));
    let requests = server.received_requests().await.unwrap();
    let body: Value = requests[0].body_json().unwrap();
    assert_eq!(body, json!({"command": "make"}));
}

#[tokio::test]
async fn reads_the_whole_output_when_the_api_cut_it() {
    let server = MockServer::start().await;
    started(
        &server,
        json!({
            "execution_id": "ex_1",
            "status": "completed",
            "exit_status": 0,
            "stdout": "tail only",
            "stdout_truncated": true,
            "stderr": "",
        }),
    )
    .await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/executions/ex_1/stream_stdout_updates")))
        .and(header("accept", "text/event-stream"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            "data: {\"output\": \"first \", \"offset\": 6}\n\ndata: {\"output\": \"second\"}\n\n",
            "text/event-stream",
        ))
        .mount(&server)
        .await;
    let runner = client(&server).runner(DEVBOX);
    let response = runner.execute("cat big", None).await.unwrap();
    assert_eq!(response.output, "first second");
    assert!(!response.truncated);
    server.verify().await;

    let small = client(&server).runner(DEVBOX).with_max_output_bytes(4);
    let response = small.execute("cat big", None).await.unwrap();
    assert_eq!(response.output, "firs");
    assert!(response.truncated);
    server.reset().await;
}

#[tokio::test]
async fn commands_that_take_too_long_are_killed() {
    let server = MockServer::start().await;
    started(&server, json!({"execution_id": "ex_1", "status": "running"})).await;
    Mock::given(method("POST"))
        .and(path(wait_path()))
        .and(body_partial_json(json!({"timeout_seconds": 1})))
        .respond_with(ResponseTemplate::new(408).set_delay(Duration::from_millis(200)))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/executions/ex_1/kill")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    let runner = client(&server).runner(DEVBOX);
    let started = Instant::now();
    let response = runner.execute("sleep 99", Some(Duration::from_secs(1))).await.unwrap();
    assert!(started.elapsed() < Duration::from_secs(4));
    assert_eq!(response.exit_code, Some(124));
    assert_eq!(response.output, "Command timed out after 1 seconds");
}

#[tokio::test]
async fn files_use_upload_and_download_requests() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/upload_file")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/download_file")))
        .and(header("accept", "application/octet-stream"))
        .and(body_json(json!({"path": "/home/user/a.bin"})))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![1u8, 2, 250]))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/download_file")))
        .and(body_json(json!({"path": "/missing"})))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "no file"})))
        .mount(&server)
        .await;

    let backend = client(&server).runner(DEVBOX).into_backend().unwrap();
    let file = VirtualPath::parse("/home/user/a.bin").unwrap();
    let uploaded = backend.upload_files(vec![(file.clone(), b"hi".to_vec())]).await.unwrap();
    assert_eq!(uploaded[0].error, None);
    let missing = VirtualPath::parse("/missing").unwrap();
    let downloaded = backend.download_files(&[file, missing]).await.unwrap();
    assert_eq!(downloaded[0].content.as_deref(), Some(&[1u8, 2, 250][..]));
    assert_eq!(downloaded[1].error, Some(FileOperationError::FileNotFound));

    let requests = server.received_requests().await.unwrap();
    let text = String::from_utf8_lossy(&requests[0].body);
    assert!(text.contains("name=\"path\"\r\n\r\n/home/user/a.bin"), "{text}");
    assert!(text.contains("name=\"file\"; filename=\"upload\""), "{text}");
}

fn no_env() -> EnvResolver {
    Arc::new(|_| None)
}

async fn running_devbox(server: &MockServer, create: Value) {
    Mock::given(method("POST"))
        .and(path("/v1/devboxes"))
        .and(body_json(create))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": DEVBOX, "status": "provisioning"})),
        )
        .expect(1)
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/wait_for_status")))
        .and(body_partial_json(json!({"statuses": ["running", "failure", "shutdown"]})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"id": DEVBOX, "status": "running"})),
        )
        .mount(server)
        .await;
}

#[tokio::test]
async fn the_provider_builds_missing_blueprints_and_boots_from_them() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/blueprints"))
        .and(query_param("name", "agent-box"))
        .and(query_param("limit", "100"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "blueprints": [{"id": "bp_0", "name": "other", "status": "build_complete"}],
            "has_more": false,
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/blueprints"))
        .and(body_json(json!({"name": "agent-box", "dockerfile": "FROM python:3\n"})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": "bp_1", "name": "agent-box", "status": "building"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/blueprints/bp_1"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(
                json!({"id": "bp_1", "name": "agent-box", "status": "build_complete"}),
            ),
        )
        .mount(&server)
        .await;
    running_devbox(&server, json!({"blueprint_name": "agent-box"})).await;

    let resolve: EnvResolver =
        Arc::new(|name| (name == "RUNLOOP_SANDBOX_BLUEPRINT_NAME").then(|| "agent-box".into()));
    let provider = RunloopProvider::from_client(client(&server)).with_env_resolver(resolve);
    let backend = provider.get_or_create(GetOrCreate::default()).await.unwrap();
    assert_eq!(backend.id(), DEVBOX);

    Mock::given(method("POST"))
        .and(path(format!("/v1/devboxes/{DEVBOX}/shutdown")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": DEVBOX})))
        .expect(1)
        .mount(&server)
        .await;
    provider.delete(DEVBOX).await.unwrap();
}

#[tokio::test]
async fn the_provider_reports_blueprints_that_are_not_ready_and_bad_keys() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/blueprints"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "blueprints": [{"id": "bp_1", "name": "box", "status": "failed"}],
            "has_more": false,
        })))
        .mount(&server)
        .await;
    let provider = RunloopProvider::from_client(client(&server)).with_env_resolver(no_env());
    let args = GetOrCreate { snapshot: Some("box".into()), ..Default::default() };
    let error = provider.get_or_create(args).await.err().unwrap().to_string();
    assert!(error.contains("Failed to create Runloop devbox from 'box'"), "{error}");
    assert!(error.contains("Blueprint 'box' exists but its last build failed"), "{error}");

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/devboxes"))
        .respond_with(
            ResponseTemplate::new(401).set_body_json(json!({"message": format!("bad {KEY}")})),
        )
        .mount(&server)
        .await;
    let provider = RunloopProvider::from_client(client(&server)).with_env_resolver(no_env());
    let error = provider.get_or_create(GetOrCreate::default()).await.err().unwrap();
    assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{error:?}");
    assert!(error.to_string().contains("Runloop rejected the credentials"));
    assert!(!error.to_string().contains(KEY));
}

#[tokio::test]
async fn the_provider_boots_by_blueprint_id_and_attaches_to_devboxes() {
    let server = MockServer::start().await;
    running_devbox(&server, json!({"blueprint_id": "bp_9"})).await;
    let resolve: EnvResolver =
        Arc::new(|name| (name == "RUNLOOP_SANDBOX_BLUEPRINT_ID").then(|| "bp_9".into()));
    let provider = RunloopProvider::from_client(client(&server)).with_env_resolver(resolve);
    provider.get_or_create(GetOrCreate::default()).await.unwrap();

    let attach = GetOrCreate { sandbox_id: Some(DEVBOX.into()), ..Default::default() };
    let backend = provider.get_or_create(attach).await.unwrap();
    assert_eq!(backend.id(), DEVBOX);

    let missing = GetOrCreate { sandbox_id: Some("nope".into()), ..Default::default() };
    Mock::given(method("POST"))
        .and(path("/v1/devboxes/nope/wait_for_status"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "not found"})))
        .mount(&server)
        .await;
    let error = provider.get_or_create(missing).await.err().unwrap();
    assert!(matches!(error, Error::Provider { status: Some(404), .. }), "{error:?}");
}

#[test]
fn needs_a_key() {
    assert!(matches!(Runloop::new(SecretString::new(" ")), Err(Error::Config(_))));
}
