//! Requests to the Daytona API and its toolbox, against a local server.

#![allow(clippy::unwrap_used)]

use std::time::{Duration, Instant};

use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, SandboxBackend};
use langchain_core::{Error, SecretString};
use langchain_daytona::{CreateSandboxParams, Daytona, DaytonaConfig, PollingStrategy};
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, method, path, path_regex, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "dtn-secret-key-123";
const ID: &str = "sbx-1";

fn client(server: &MockServer) -> Daytona {
    let mut config = DaytonaConfig::new(SecretString::new(KEY));
    config.http.base_url = format!("{}/api", server.uri());
    config.target = Some("eu".into());
    Daytona::new(config)
        .unwrap()
        .with_check_interval(Duration::from_millis(10))
        .with_snapshot_poll_interval(Duration::from_millis(10))
}

fn sandbox(server: &MockServer, state: &str) -> Value {
    json!({
        "id": ID,
        "name": "box",
        "state": state,
        "toolboxProxyUrl": format!("{}/toolbox", server.uri()),
        "labels": {"code-toolbox-language": "python"},
    })
}

#[tokio::test]
async fn creates_waits_stops_and_deletes_sandboxes() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/sandbox"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .and(header("x-daytona-sdk-version", "0.190.0"))
        .and(body_partial_json(json!({
            "snapshot": "snap",
            "target": "eu",
            "labels": {"code-toolbox-language": "python", "team": "a"},
            "env": {"A": "1"},
            "volumes": [],
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox(&server, "creating")))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/api/sandbox/{ID}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox(&server, "starting")))
        .up_to_n_times(2)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/api/sandbox/{ID}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox(&server, "started")))
        .up_to_n_times(1)
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/api/sandbox/{ID}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox(&server, "stopped")))
        .with_priority(3)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/api/sandbox/{ID}/stop")))
        .and(query_param("force", "false"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path(format!("/api/sandbox/{ID}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;

    let daytona = client(&server);
    let params = CreateSandboxParams {
        snapshot: Some("snap".into()),
        env_vars: [("A".to_owned(), "1".to_owned())].into(),
        labels: [("team".to_owned(), "a".to_owned())].into(),
        ..CreateSandboxParams::default()
    };
    let info = daytona.create(&params).await.unwrap();
    assert_eq!(info.id, ID);
    assert_eq!(info.state.as_deref(), Some("started"));
    daytona.stop(ID, false, None).await.unwrap();
    daytona.delete(ID).await.unwrap();
}

#[tokio::test]
async fn reports_sandboxes_that_fail_to_start_and_api_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/sandbox"))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox(&server, "creating")))
        .mount(&server)
        .await;
    let mut failed = sandbox(&server, "build_failed");
    failed["errorReason"] = json!("bad image");
    Mock::given(method("GET"))
        .and(path(format!("/api/sandbox/{ID}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(failed))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/sandbox/missing"))
        .respond_with(
            ResponseTemplate::new(401)
                .set_body_json(json!({"message": format!("bad key {KEY}"), "statusCode": 401})),
        )
        .mount(&server)
        .await;

    let daytona = client(&server);
    let error = daytona.create(&CreateSandboxParams::default()).await.unwrap_err();
    assert!(error.to_string().contains("failed to start with state: build_failed"), "{error}");
    assert!(error.to_string().contains("bad image"));

    let error = daytona.get("missing").await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{error:?}");
    assert!(!error.to_string().contains(KEY));

    let bad = CreateSandboxParams { language: Some("cobol".into()), ..Default::default() };
    assert!(matches!(daytona.create(&bad).await, Err(Error::InvalidInput(_))));
}

#[test]
fn needs_credentials() {
    let mut config = DaytonaConfig::new(SecretString::new(""));
    assert!(matches!(Daytona::new(config.clone()), Err(Error::Config(_))));
    config.jwt_token = Some(SecretString::new("jwt"));
    let error = Daytona::new(config.clone()).err().unwrap();
    assert!(error.to_string().contains("DAYTONA_ORGANIZATION_ID"));
    config.organization_id = Some("org".into());
    assert!(Daytona::new(config).is_ok());
}

/// Mounts the session routes of the toolbox; the command exits with `exit`
/// once `polls` checks have seen it running (never if `exit` is `None`).
async fn toolbox(server: &MockServer, polls: u64, exit: Option<i32>, logs: Value) {
    Mock::given(method("POST"))
        .and(path(format!("/toolbox/{ID}/process/session")))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(ResponseTemplate::new(200))
        .mount(server)
        .await;
    Mock::given(method("POST"))
        .and(path_regex(format!("^/toolbox/{ID}/process/session/[0-9a-f-]+/exec$")))
        .and(body_partial_json(json!({"runAsync": true})))
        .respond_with(ResponseTemplate::new(202).set_body_json(json!({"cmdId": "cmd-1"})))
        .mount(server)
        .await;
    let status = format!("^/toolbox/{ID}/process/session/[0-9a-f-]+/command/cmd-1$");
    if polls > 0 {
        Mock::given(method("GET"))
            .and(path_regex(status.as_str()))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!({"id": "cmd-1", "command": "x"})),
            )
            .up_to_n_times(polls)
            .with_priority(1)
            .mount(server)
            .await;
    }
    Mock::given(method("GET"))
        .and(path_regex(status.as_str()))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"id": "cmd-1", "command": "x", "exitCode": exit})),
        )
        .with_priority(2)
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path_regex(format!("^/toolbox/{ID}/process/session/[0-9a-f-]+/command/cmd-1/logs$")))
        .and(header("x-daytona-sdk-version", "0.190.0"))
        .respond_with(ResponseTemplate::new(200).set_body_json(logs))
        .mount(server)
        .await;
    Mock::given(method("DELETE"))
        .and(path_regex(format!("^/toolbox/{ID}/process/session/[0-9a-f-]+$")))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(server)
        .await;
}

async fn runner(server: &MockServer) -> langchain_daytona::DaytonaRunner {
    let daytona = client(server);
    let info: langchain_daytona::SandboxInfo =
        serde_json::from_value(sandbox(server, "started")).unwrap();
    daytona
        .runner(&info)
        .await
        .unwrap()
        .with_polling(PollingStrategy::fixed(Duration::from_millis(10)))
}

#[tokio::test]
async fn runs_commands_in_a_session_and_deletes_it() {
    let server = MockServer::start().await;
    let logs = json!({"output": "", "stdout": "hello\n", "stderr": "  careful \n"});
    toolbox(&server, 2, Some(3), logs).await;
    let runner = runner(&server).await;
    let response = runner.execute("echo hello", None).await.unwrap();
    assert_eq!(response.output, "hello\n\n<stderr>careful</stderr>");
    assert_eq!(response.exit_code, Some(3));
    assert!(!response.truncated);

    let requests = server.received_requests().await.unwrap();
    let exec = requests.iter().find(|r| r.url.path().ends_with("/exec")).unwrap();
    let body: Value = exec.body_json().unwrap();
    assert_eq!(body["command"], "echo hello");
    // The same session is created, used and deleted.
    let created: Value = requests[0].body_json().unwrap();
    let session = created["sessionId"].as_str().unwrap();
    assert!(exec.url.path().contains(session));
}

#[tokio::test]
async fn limits_output() {
    let server = MockServer::start().await;
    toolbox(&server, 0, Some(0), json!({"stdout": "x".repeat(500), "stderr": ""})).await;
    let runner = runner(&server).await.with_max_output_bytes(100);
    let response = runner.execute("yes", None).await.unwrap();
    assert_eq!(response.output.len(), 100);
    assert!(response.truncated);
}

#[tokio::test]
async fn commands_that_take_too_long_end_with_124_and_partial_output() {
    let server = MockServer::start().await;
    toolbox(&server, 0, None, json!({"stdout": "partial", "stderr": ""})).await;
    let runner = runner(&server).await;
    let started = Instant::now();
    let response = runner.execute("sleep 100", Some(Duration::from_millis(1500))).await.unwrap();
    assert!(started.elapsed() >= Duration::from_millis(1500));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(response.exit_code, Some(124));
    assert_eq!(response.output, "Command timed out after 1.5 seconds\npartial");
}

#[tokio::test]
async fn api_errors_while_running_are_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/toolbox/{ID}/process/session")))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({"message": "down"})))
        .mount(&server)
        .await;
    // The session may exist anyway, so it is deleted.
    Mock::given(method("DELETE"))
        .and(path_regex(format!("^/toolbox/{ID}/process/session/[0-9a-f-]+$")))
        .respond_with(ResponseTemplate::new(404))
        .expect(1)
        .mount(&server)
        .await;
    let runner = runner(&server).await;
    let error = runner.execute("true", None).await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(500), .. }), "{error:?}");
}

#[tokio::test]
async fn files_move_through_the_file_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/toolbox/{ID}/files/bulk-upload")))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/toolbox/{ID}/files/download")))
        .and(query_param("path", "/data/a b.bin"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![0u8, 255, 7]))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/toolbox/{ID}/files/download")))
        .and(query_param("path", "/missing"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "not found"})))
        .mount(&server)
        .await;

    let backend = runner(&server).await.into_backend().unwrap();
    let files = vec![
        (VirtualPath::parse("/data/a b.bin").unwrap(), vec![0u8, 255, 7]),
        (VirtualPath::parse("/b.txt").unwrap(), b"bee".to_vec()),
    ];
    let uploaded = backend.upload_files(files).await.unwrap();
    assert!(uploaded.iter().all(|file| file.error.is_none()));
    let paths =
        [VirtualPath::parse("/data/a b.bin").unwrap(), VirtualPath::parse("/missing").unwrap()];
    let downloaded = backend.download_files(&paths).await.unwrap();
    assert_eq!(downloaded[0].content.as_deref(), Some(&[0u8, 255, 7][..]));
    assert_eq!(downloaded[1].error, Some(FileOperationError::FileNotFound));
    assert_eq!(backend.id(), ID);

    let requests = server.received_requests().await.unwrap();
    let upload = requests.iter().find(|r| r.url.path().ends_with("/bulk-upload")).unwrap();
    let text = String::from_utf8_lossy(&upload.body);
    assert!(text.contains("name=\"files[0].path\"\r\n\r\n/data/a b.bin"), "{text}");
    assert!(text.contains("name=\"files[1].file\"; filename=\"/b.txt\""), "{text}");
    assert!(text.contains("bee"));
    let content_type = upload.headers.get("content-type").unwrap().to_str().unwrap();
    assert!(content_type.starts_with("multipart/form-data; boundary="));
}

#[tokio::test]
async fn failed_uploads_are_reported_per_file() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/toolbox/{ID}/files/bulk-upload")))
        .respond_with(ResponseTemplate::new(403).set_body_json(json!({"message": "denied"})))
        .mount(&server)
        .await;
    let backend = runner(&server).await.into_backend().unwrap();
    let files = vec![(VirtualPath::parse("/etc/x").unwrap(), b"x".to_vec())];
    let uploaded = backend.upload_files(files).await.unwrap();
    assert_eq!(uploaded[0].error, Some(FileOperationError::PermissionDenied));
}

fn snapshot(state: &str) -> Value {
    json!({"id": "snap-id", "name": "my-snap", "imageName": "python:3", "state": state})
}

#[tokio::test]
async fn finds_snapshots_by_name_and_none_when_missing() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/snapshots/my-snap"))
        .and(header("authorization", format!("Bearer {KEY}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(snapshot("inactive")))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/snapshots/missing"))
        .respond_with(
            ResponseTemplate::new(404)
                .set_body_json(json!({"message": "Snapshot not found", "statusCode": 404})),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/snapshots/broken"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({"message": "boom"})))
        .mount(&server)
        .await;

    let daytona = client(&server);
    let found = daytona.get_snapshot("my-snap").await.unwrap().unwrap();
    assert_eq!(found.name, "my-snap");
    assert_eq!(found.id, "snap-id");
    assert_eq!(found.state.as_deref(), Some("inactive"));
    assert_eq!(found.image_name.as_deref(), Some("python:3"));
    assert!(daytona.get_snapshot("missing").await.unwrap().is_none());
    let error = daytona.get_snapshot("broken").await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(500), .. }), "{error:?}");
    assert!(error.to_string().contains("Failed to get snapshot: boom"), "{error}");
    assert!(matches!(daytona.get_snapshot("").await, Err(Error::InvalidInput(_))));
}

#[tokio::test]
async fn creates_snapshots_from_an_image_and_waits_until_active() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/snapshots"))
        .and(body_partial_json(json!({
            "name": "my-snap",
            "imageName": "python:3",
            "regionId": "eu",
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(snapshot("pending")))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/snapshots/snap-id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(snapshot("building")))
        .up_to_n_times(2)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/snapshots/snap-id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(snapshot("active")))
        .with_priority(2)
        .expect(1)
        .mount(&server)
        .await;

    let built = client(&server).create_snapshot("my-snap", "python:3").await.unwrap();
    assert_eq!(built.name, "my-snap");
    assert_eq!(built.state.as_deref(), Some("active"));
}

#[tokio::test]
async fn snapshots_that_fail_to_build_are_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/snapshots"))
        .respond_with(ResponseTemplate::new(200).set_body_json(snapshot("pulling")))
        .mount(&server)
        .await;
    let mut failed = snapshot("build_failed");
    failed["errorReason"] = json!("image not found");
    Mock::given(method("GET"))
        .and(path("/api/snapshots/snap-id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(failed))
        .mount(&server)
        .await;

    let error = client(&server).create_snapshot("my-snap", "nope:1").await.unwrap_err();
    assert!(
        error.to_string().contains(
            "Failed to create snapshot: Failed to create snapshot my-snap, reason: image not found"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn snapshot_creation_requests_that_fail_are_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/snapshots"))
        .respond_with(
            ResponseTemplate::new(409).set_body_json(json!({"message": "already exists"})),
        )
        .mount(&server)
        .await;
    let daytona = client(&server);
    let error = daytona.create_snapshot("my-snap", "python:3").await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(409), .. }), "{error:?}");
    assert!(error.to_string().contains("Failed to create snapshot: already exists"), "{error}");
    assert!(matches!(daytona.create_snapshot("", "python:3").await, Err(Error::InvalidInput(_))));
}
