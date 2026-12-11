//! Requests to the Vercel Sandbox API, against a local server.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::io::Read as _;
use std::sync::Arc;
use std::time::Duration;

use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, FileTransfer, SandboxBackend};
use langchain_core::SecretString;
use langchain_vercel_sandbox::{
    EnvLookup, Vercel, VercelCredentials, VercelProvider, VercelRunner,
};
use serde_json::{Value, json};
use wiremock::matchers::{body_json, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TOKEN: &str = "vercel-secret";
const SB: &str = "sbx_1";

fn credentials() -> VercelCredentials {
    VercelCredentials {
        token: SecretString::new(TOKEN),
        project_id: "prj".into(),
        team_id: "team_1".into(),
    }
}

fn client(server: &MockServer) -> Vercel {
    Vercel::with_config(credentials(), Vercel::default_config(&server.uri())).unwrap()
}

fn sandbox(status: &str) -> Value {
    json!({"sandbox": {
        "id": SB, "memory": 2048, "vcpus": 1, "region": "iad1", "runtime": "python3.13",
        "timeout": 1_800_000, "status": status, "requestedAt": 1, "createdAt": 1,
        "cwd": "/vercel/sandbox", "updatedAt": 1
    }, "routes": []})
}

fn command(exit: Option<i32>) -> Value {
    json!({"command": {
        "id": "cmd_1", "name": "bash", "args": ["-lc", "x"], "cwd": "/vercel/sandbox",
        "sandboxId": SB, "exitCode": exit, "startedAt": 1
    }})
}

async fn started(server: &MockServer) {
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/cmd")))
        .and(query_param("teamId", "team_1"))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .respond_with(ResponseTemplate::new(200).set_body_json(command(None)))
        .mount(server)
        .await;
}

async fn finished(server: &MockServer, exit: i32, delay: Duration) {
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}/cmd/cmd_1")))
        .and(query_param("wait", "true"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(command(Some(exit))).set_delay(delay),
        )
        .mount(server)
        .await;
}

async fn logs(server: &MockServer, body: &str) {
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}/cmd/cmd_1/logs")))
        .and(header("accept", "text/event-stream"))
        .respond_with(ResponseTemplate::new(200).set_body_string(body))
        .mount(server)
        .await;
}

#[tokio::test]
async fn runs_commands_and_reads_their_logs() {
    let server = MockServer::start().await;
    started(&server).await;
    finished(&server, 3, Duration::ZERO).await;
    logs(
        &server,
        "{\"stream\":\"stdout\",\"data\":\"hello \"}\n\nnot json\n{\"stream\":\"stderr\",\"data\":\"  oops \\n\"}\n{\"stream\":\"stdout\",\"data\":\"world\"}\n",
    )
    .await;
    let runner = VercelRunner::new(client(&server), SB);
    let response = runner.execute("echo hi", None).await.unwrap();
    assert_eq!(response.output, "hello world\n<stderr>oops</stderr>");
    assert_eq!(response.exit_code, Some(3));
    assert!(!response.truncated);
    let requests = server.received_requests().await.unwrap();
    let body: Value = requests[0].body_json().unwrap();
    assert_eq!(
        body,
        json!({"command": "bash", "args": ["-lc", "echo hi"], "env": {}, "sudo": false})
    );
    // Standard output and standard error are each read from the log.
    let log_reads = requests.iter().filter(|r| r.url.path().ends_with("/logs")).count();
    assert_eq!(log_reads, 2);
}

#[tokio::test]
async fn kills_commands_that_run_out_of_time() {
    let server = MockServer::start().await;
    started(&server).await;
    finished(&server, 0, Duration::from_secs(5)).await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/cmd/cmd_1/kill")))
        .and(body_json(json!({"signal": 15})))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "gone"})))
        .expect(1)
        .mount(&server)
        .await;
    let runner = VercelRunner::new(client(&server), SB);
    let response = runner.execute("sleep 99", Some(Duration::from_millis(200))).await.unwrap();
    assert_eq!(response.output, "Command timed out after 0.2 seconds");
    assert_eq!(response.exit_code, Some(124));
}

#[tokio::test]
async fn keeps_the_exit_code_when_logs_fail_and_truncates_long_output() {
    let server = MockServer::start().await;
    started(&server).await;
    finished(&server, 7, Duration::ZERO).await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}/cmd/cmd_1/logs")))
        .respond_with(ResponseTemplate::new(500).set_body_string("down"))
        .mount(&server)
        .await;
    let runner = VercelRunner::new(client(&server), SB);
    let response = runner.execute("x", None).await.unwrap();
    assert_eq!(response.output, "<output unavailable: failed to fetch command logs>");
    assert_eq!(response.exit_code, Some(7));

    let server = MockServer::start().await;
    started(&server).await;
    finished(&server, 0, Duration::ZERO).await;
    let line = json!({"stream": "stdout", "data": "é".repeat(100_005)}).to_string();
    logs(&server, &format!("{line}\n")).await;
    let response = VercelRunner::new(client(&server), SB).execute("x", None).await.unwrap();
    assert!(response.truncated);
    assert_eq!(
        response.output,
        format!("{}\n\n... Output truncated at 100000 bytes.", "é".repeat(100_000))
    );
}

fn untar(gz: &[u8]) -> HashMap<String, Vec<u8>> {
    let mut raw = Vec::new();
    flate2::read::GzDecoder::new(gz).read_to_end(&mut raw).unwrap();
    let mut files = HashMap::new();
    let mut at = 0;
    while at + 512 <= raw.len() && raw[at] != 0 {
        let block = &raw[at..at + 512];
        let end = block[..100].iter().position(|b| *b == 0).unwrap_or(100);
        let name = String::from_utf8(block[..end].to_vec()).unwrap();
        let size_text = std::str::from_utf8(&block[124..136]).unwrap().trim_end_matches('\0');
        let size = usize::from_str_radix(size_text, 8).unwrap();
        files.insert(name, raw[at + 512..at + 512 + size].to_vec());
        at += 512 + size.div_ceil(512) * 512;
    }
    files
}

#[tokio::test]
async fn uploads_one_archive_and_reads_files() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/fs/write")))
        .and(query_param("teamId", "team_1"))
        .and(header("x-cwd", "/"))
        .and(header("content-type", "application/gzip"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/fs/read")))
        .and(body_json(json!({"path": "/vercel/sandbox/a.txt"})))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(b"content".to_vec()))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/fs/read")))
        .and(body_json(json!({"path": "/gone"})))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "not found"})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/fs/read")))
        .and(body_json(json!({"path": "/etc/shadow"})))
        .respond_with(
            ResponseTemplate::new(403).set_body_json(json!({"message": "Permission denied"})),
        )
        .mount(&server)
        .await;
    let runner = VercelRunner::new(client(&server), SB);
    let results = runner
        .upload(vec![
            ("/vercel/sandbox/a.txt".into(), b"one".to_vec()),
            ("rel".into(), b"x".to_vec()),
            ("/tmp/b.bin".into(), vec![0, 1, 2]),
        ])
        .await
        .unwrap();
    assert_eq!(results, vec![None, Some(FileOperationError::InvalidPath), None]);
    let requests = server.received_requests().await.unwrap();
    let files = untar(&requests[0].body);
    assert_eq!(files["vercel/sandbox/a.txt"], b"one");
    assert_eq!(files["tmp/b.bin"], vec![0, 1, 2]);

    let backend = runner.into_backend().unwrap();
    let paths: Vec<VirtualPath> = ["/vercel/sandbox/a.txt", "/gone", "/etc/shadow"]
        .iter()
        .map(|p| VirtualPath::parse(p).unwrap())
        .collect();
    let downloaded = backend.download_files(&paths).await.unwrap();
    assert_eq!(downloaded[0].content.as_deref(), Some(b"content".as_slice()));
    assert_eq!(downloaded[1].error, Some(FileOperationError::Failed));
    assert_eq!(downloaded[2].error, Some(FileOperationError::PermissionDenied));
}

#[tokio::test]
async fn a_failed_archive_fails_every_file_of_it() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/fs/write")))
        .respond_with(ResponseTemplate::new(403).set_body_json(json!({"message": "Forbidden"})))
        .mount(&server)
        .await;
    let runner = VercelRunner::new(client(&server), SB);
    let results = runner
        .upload(vec![
            ("/a".into(), b"1".to_vec()),
            ("b".into(), b"2".to_vec()),
            ("/c".into(), b"3".to_vec()),
        ])
        .await
        .unwrap();
    assert_eq!(
        results,
        vec![
            Some(FileOperationError::PermissionDenied),
            Some(FileOperationError::InvalidPath),
            Some(FileOperationError::PermissionDenied)
        ]
    );
}

fn env(pairs: &[(&str, &str)]) -> EnvLookup {
    let map: HashMap<String, String> =
        pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
    Arc::new(move |name: &str| map.get(name).cloned())
}

fn server_env() -> EnvLookup {
    env(&[("VERCEL_TOKEN", TOKEN), ("VERCEL_PROJECT_ID", "prj"), ("VERCEL_TEAM_ID", "team_1")])
}

fn provider(server: &MockServer) -> VercelProvider {
    VercelProvider::with_env(server_env(), server_env())
        .unwrap()
        .with_config(Vercel::default_config(&server.uri()))
        .with_poll_interval(Duration::from_millis(5))
}

#[tokio::test]
async fn provider_creates_and_waits_for_a_sandbox() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/sandboxes"))
        .and(query_param("teamId", "team_1"))
        .and(body_json(json!({"projectId": "prj", "timeout": 1_800_000, "runtime": "python3.13"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("pending")))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("running")))
        .mount(&server)
        .await;
    let backend = provider(&server).get_or_create(None, Duration::from_secs(5)).await.unwrap();
    assert_eq!(backend.id(), SB);
}

#[tokio::test]
async fn provider_stops_a_sandbox_that_does_not_start() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/sandboxes"))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("pending")))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("pending")))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/stop")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("stopping")))
        .expect(1)
        .mount(&server)
        .await;
    let error =
        provider(&server).get_or_create(None, Duration::from_millis(50)).await.err().unwrap();
    assert!(
        error.to_string().contains(
            "Vercel sandbox sbx_1 failed to start within 0.05 seconds; current status is 'pending'"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn provider_reports_terminal_states_and_connection_failures() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("stopped")))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let error =
        provider(&server).get_or_create(Some(SB), Duration::from_secs(1)).await.err().unwrap();
    assert!(
        error.to_string().contains("Vercel sandbox sbx_1 is in terminal state 'stopped'"),
        "{error}"
    );
    let error = provider(&server)
        .get_or_create(Some("missing"), Duration::from_secs(1))
        .await
        .err()
        .unwrap();
    assert!(error.to_string().contains("Failed to connect to existing Vercel sandbox."), "{error}");
    assert!(!error.to_string().contains(TOKEN));
}

#[tokio::test]
async fn provider_deletes_by_stopping() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path(format!("/v1/sandboxes/{SB}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("running")))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/v1/sandboxes/{SB}/stop")))
        .respond_with(ResponseTemplate::new(200).set_body_json(sandbox("stopping")))
        .expect(1)
        .mount(&server)
        .await;
    provider(&server).delete(SB).await.unwrap();
    let error = provider(&server).delete("nope").await.unwrap_err();
    assert!(error.to_string().contains("Failed to stop Vercel sandbox."));
}

#[test]
fn provider_validates_workspace_credentials() {
    // A partial workspace override fails closed.
    let workspace = env(&[("DEEPAGENTS_CODE_VERCEL_TOKEN", "other")]);
    let error = VercelProvider::with_env(workspace, env(&[])).unwrap_err();
    assert!(
        error.to_string().contains(
            "The workspace Vercel configuration is incomplete: VERCEL_PROJECT_ID, VERCEL_TEAM_ID \
             not set."
        ),
        "{error}"
    );
    // A workspace token completed by the server's ids is a mix.
    let workspace = env(&[
        ("DEEPAGENTS_CODE_VERCEL_TOKEN", "other"),
        ("VERCEL_PROJECT_ID", "prj"),
        ("VERCEL_TEAM_ID", "team_1"),
    ]);
    let error = VercelProvider::with_env(workspace, server_env()).unwrap_err();
    assert!(
        error.to_string().contains(
            "The Vercel configuration mixes workspace and server credentials: \
             VERCEL_PROJECT_ID, VERCEL_TEAM_ID inherited from the server."
        ),
        "{error}"
    );
    // Same as the server: delegated.
    assert!(VercelProvider::with_env(server_env(), server_env()).is_ok());
}
