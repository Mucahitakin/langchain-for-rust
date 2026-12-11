//! Requests to the Databricks sandbox API, against a local server.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use base64::Engine;
use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, FileTransfer, SandboxBackend};
use langchain_core::SecretString;
use langchain_core::tools::Tool;
use langchain_databricks::{
    DatabricksAuth, DatabricksConfig, DatabricksRunner, DatabricksSandboxSession, SessionOptions,
    WorkspaceClient,
};
use serde_json::{Value, json};
use wiremock::matchers::{
    body_partial_json, body_string_contains, header, method, path, query_param,
};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const TOKEN: &str = "dapi-secret";
const NAME: &str = "sandboxes/sb-1";
const EXEC: &str = "/api/2.0/sandbox-exec/sandboxes/sb-1/exec-sync";

fn client(server: &MockServer) -> WorkspaceClient {
    let mut config =
        DatabricksConfig::new(&server.uri(), DatabricksAuth::Token(SecretString::new(TOKEN)));
    config.workspace_id = Some("123".into());
    WorkspaceClient::new(config).unwrap()
}

fn done(stdout: &str, stderr: &str, exit: i32) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "command_id": "c1",
        "exit_code": exit,
        "status": "EXECUTE_COMMAND_STATUS_COMPLETED",
        "stdout": stdout,
        "stderr": stderr,
    }))
}

fn bodies(requests: &[Request]) -> Vec<Value> {
    requests.iter().filter(|r| r.url.path() == EXEC).map(|r| r.body_json().unwrap()).collect()
}

#[tokio::test]
async fn executes_through_a_login_shell() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(header("authorization", format!("Bearer {TOKEN}").as_str()))
        .and(header("x-databricks-workspace-id", "123"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "exit_code": 3, "status": "EXECUTE_COMMAND_STATUS_COMPLETED",
            "stdout": "out\n", "stderr": "err\n", "truncated": true,
        })))
        .mount(&server)
        .await;
    let runner = DatabricksRunner::new(client(&server), NAME);
    let response = runner.execute("echo hi", Some(Duration::from_secs(30))).await.unwrap();
    assert_eq!(response.output, "out\nerr\n");
    assert_eq!(response.exit_code, Some(3));
    assert!(response.truncated);
    let response = runner.execute("ls", None).await.unwrap();
    assert_eq!(response.exit_code, Some(3));
    let sent = bodies(&server.received_requests().await.unwrap());
    assert_eq!(
        sent[0],
        json!({"args": ["-lc", "echo hi"], "cmd": "/bin/bash", "execution_timeout": "30s"})
    );
    assert_eq!(sent[1], json!({"args": ["-lc", "ls"], "cmd": "/bin/bash"}));
    assert_eq!(runner.id(), NAME);
}

#[tokio::test]
async fn uploads_base64_chunks_through_the_environment() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(body_partial_json(json!({"envs": {"DBX_PATH": "/denied/a"}})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "exit_code": 1, "status": "EXECUTE_COMMAND_STATUS_COMPLETED",
            "stderr": "/bin/bash: /denied/a: Permission denied",
        })))
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST")).and(path(EXEC)).respond_with(done("", "", 0)).mount(&server).await;
    let runner = DatabricksRunner::new(client(&server), NAME);
    // 100,000 bytes encode to more than one 120 KiB chunk of base64.
    let big: Vec<u8> = (0..100_000u32).map(|i| (i % 251) as u8).collect();
    let results = runner
        .upload(vec![
            ("/home/a.txt".into(), b"hello".to_vec()),
            ("relative".into(), b"x".to_vec()),
            ("/denied/a".into(), b"x".to_vec()),
            ("/home/big".into(), big.clone()),
            ("/home/empty".into(), Vec::new()),
        ])
        .await
        .unwrap();
    assert_eq!(
        results,
        vec![
            None,
            Some(FileOperationError::InvalidPath),
            Some(FileOperationError::PermissionDenied),
            None,
            None
        ]
    );
    let sent = bodies(&server.received_requests().await.unwrap());
    let first = &sent[0];
    assert_eq!(first["envs"]["DBX_B64"], "aGVsbG8=");
    assert_eq!(
        first["args"][1],
        "set -e -o pipefail; mkdir -p \"$(dirname \"$DBX_PATH\")\"; printf %s \"$DBX_B64\" | \
         base64 -d > \"$DBX_PATH\""
    );
    let big_calls: Vec<&Value> =
        sent.iter().filter(|b| b["envs"]["DBX_PATH"] == "/home/big").collect();
    assert_eq!(big_calls.len(), 2);
    assert_eq!(
        big_calls[1]["args"][1],
        "set -e -o pipefail; printf %s \"$DBX_B64\" | base64 -d >> \"$DBX_PATH\""
    );
    let joined = format!(
        "{}{}",
        big_calls[0]["envs"]["DBX_B64"].as_str().unwrap(),
        big_calls[1]["envs"]["DBX_B64"].as_str().unwrap()
    );
    assert_eq!(base64::engine::general_purpose::STANDARD.decode(joined).unwrap(), big);
    let empty = sent.iter().find(|b| b["envs"]["DBX_PATH"] == "/home/empty").unwrap();
    assert_eq!(empty["envs"]["DBX_B64"], "");
}

#[tokio::test]
async fn downloads_after_classifying_and_reads_byte_ranges() {
    let server = MockServer::start().await;
    let classify = |p: &str, answer: &str| {
        Mock::given(method("POST"))
            .and(path(EXEC))
            .and(body_string_contains("echo MISSING"))
            .and(body_partial_json(json!({"envs": {"DBX_PATH": p}})))
            .respond_with(done(&format!("{answer}\n"), "", 0))
    };
    classify("/missing", "MISSING").mount(&server).await;
    classify("/dir", "ISDIR").mount(&server).await;
    classify("/secret", "NOREAD").mount(&server).await;
    classify("/big", "OK").mount(&server).await;
    classify("/small", "OK").mount(&server).await;
    let chunk = vec![7u8; 300 * 1024];
    let encoded = base64::engine::general_purpose::STANDARD.encode(&chunk);
    // `base64` wraps lines at 76 characters.
    let wrapped: String = encoded
        .as_bytes()
        .chunks(76)
        .map(|c| format!("{}\n", std::str::from_utf8(c).unwrap()))
        .collect();
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(body_partial_json(json!({"envs": {"DBX_PATH": "/big", "DBX_OFF": "0"}})))
        .respond_with(done(&wrapped, "", 0))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(body_partial_json(
            json!({"envs": {"DBX_PATH": "/big", "DBX_OFF": "307200", "DBX_LEN": "307200"}}),
        ))
        .respond_with(done("YWI=\n", "", 0))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(body_partial_json(json!({"envs": {"DBX_PATH": "/small", "DBX_OFF": "0"}})))
        .respond_with(done("aGk=\n", "", 0))
        .mount(&server)
        .await;
    let backend = DatabricksRunner::new(client(&server), NAME).into_backend().unwrap();
    let paths: Vec<VirtualPath> = ["/missing", "/dir", "/secret", "/big", "/small"]
        .iter()
        .map(|p| VirtualPath::parse(p).unwrap())
        .collect();
    let results = backend.download_files(&paths).await.unwrap();
    assert_eq!(results[0].error, Some(FileOperationError::FileNotFound));
    assert_eq!(results[1].error, Some(FileOperationError::IsDirectory));
    assert_eq!(results[2].error, Some(FileOperationError::PermissionDenied));
    let mut expected = chunk;
    expected.extend_from_slice(b"ab");
    assert_eq!(results[3].content.as_deref(), Some(expected.as_slice()));
    assert_eq!(results[4].content.as_deref(), Some(b"hi".as_slice()));
}

#[tokio::test]
async fn session_creates_waits_and_deletes_what_it_created() {
    let server = MockServer::start().await;
    // Missing at first, then pending, then running.
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/lc-test"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({
            "error_code": "NOT_FOUND", "message": "no sandbox"
        })))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/lc-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name": "sandboxes/lc-test", "status": {"state": "SANDBOX_STATE_PENDING"}
        })))
        .up_to_n_times(1)
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/lc-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name": "sandboxes/lc-test", "status": {"state": "SANDBOX_STATE_RUNNING"}
        })))
        .with_priority(3)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/2.0/sandboxes"))
        .and(query_param("sandbox_id", "lc-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "name": "sandboxes/lc-test", "status": {"state": "SANDBOX_STATE_PENDING"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/api/2.0/sandboxes/lc-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    let options = SessionOptions {
        sandbox_id: Some("lc-test".into()),
        poll_interval: Duration::from_millis(5),
        ..SessionOptions::default()
    };
    let mut session = DatabricksSandboxSession::new(client(&server), options);
    assert_eq!(session.name(), "sandboxes/lc-test");
    let tool = session.start().await.unwrap();
    assert_eq!(tool.sandbox_name(), "sandboxes/lc-test");
    session.close().await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let create = requests.iter().find(|r| r.method.as_str() == "POST").unwrap();
    assert_eq!(
        create.body_json::<Value>().unwrap(),
        json!({"spec": {"compute": {"inactivity_timeout": "900s"}}})
    );
}

#[tokio::test]
async fn session_starts_a_stopped_sandbox_and_leaves_it_on_close() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/mine"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": {"state": "SANDBOX_STATE_STOPPED"}
        })))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/mine"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": {"state": "SANDBOX_STATE_RUNNING"}
        })))
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/2.0/sandboxes/mine/start"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let options = SessionOptions {
        sandbox_id: Some("mine".into()),
        poll_interval: Duration::from_millis(5),
        ..SessionOptions::default()
    };
    let mut session = DatabricksSandboxSession::new(client(&server), options);
    let backend = session.start_backend().await.unwrap();
    assert_eq!(backend.id(), "sandboxes/mine");
    session.close().await.unwrap();
}

#[tokio::test]
async fn session_times_out_and_deletes_a_sandbox_it_created() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/slow"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "gone"})))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/2.0/sandboxes/slow"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": {"state": "SANDBOX_STATE_PENDING"}
        })))
        .with_priority(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/2.0/sandboxes"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/api/2.0/sandboxes/slow"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "gone"})))
        .expect(1)
        .mount(&server)
        .await;
    let options = SessionOptions {
        sandbox_id: Some("slow".into()),
        poll_interval: Duration::from_millis(5),
        ready_timeout: Duration::from_millis(50),
        ..SessionOptions::default()
    };
    let mut session = DatabricksSandboxSession::new(client(&server), options);
    let error = session.start().await.unwrap_err();
    assert!(
        error.to_string().contains(
            "sandbox sandboxes/slow did not reach SandboxState.SANDBOX_STATE_RUNNING within 0s"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn session_without_create_if_missing_fails() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({"message": "gone"})))
        .mount(&server)
        .await;
    let options = SessionOptions { create_if_missing: false, ..SessionOptions::default() };
    let mut session = DatabricksSandboxSession::new(client(&server), options);
    assert!(session.name().starts_with("sandboxes/lc-"));
    assert!(session.start().await.is_err());
}

#[tokio::test]
async fn the_tool_reports_truncation_status_and_exit_code() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "EXECUTE_COMMAND_STATUS_TIMED_OUT", "stdout": "partial", "truncated": true,
        })))
        .up_to_n_times(1)
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .respond_with(done("x", "y", 2))
        .mount(&server)
        .await;
    let tool = langchain_databricks::DatabricksSandboxTool::new(
        client(&server),
        NAME.into(),
        Some(Duration::from_secs(5)),
    )
    .unwrap();
    assert_eq!(tool.definition().name, "databricks_sandbox");
    let out = tool.call(json!({"command": "sleep 99"})).await.unwrap();
    assert_eq!(
        out,
        "partial\n[output truncated]\n[status: ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_TIMED_OUT]"
    );
    let out = tool.call(json!({"command": "false"})).await.unwrap();
    assert_eq!(out, "xy\n[exit code: 2]");
    let sent = bodies(&server.received_requests().await.unwrap());
    assert_eq!(sent[0]["execution_timeout"], "5s");
}

#[tokio::test]
async fn oauth_m2m_exchanges_client_credentials() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/oidc/v1/token"))
        .and(header("authorization", "Basic aWQ6c2VjcmV0"))
        .and(body_string_contains("grant_type=client_credentials"))
        .and(body_string_contains("scope=all-apis"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "tok-1", "expires_in": 3600, "token_type": "Bearer"
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(EXEC))
        .and(header("authorization", "Bearer tok-1"))
        .respond_with(done("ok", "", 0))
        .expect(2)
        .mount(&server)
        .await;
    let config = DatabricksConfig::new(
        &server.uri(),
        DatabricksAuth::OAuthM2m {
            client_id: "id".into(),
            client_secret: SecretString::new("secret"),
        },
    );
    let runner = DatabricksRunner::new(WorkspaceClient::new(config).unwrap(), NAME);
    assert_eq!(runner.execute("a", None).await.unwrap().output, "ok");
    assert_eq!(runner.execute("b", None).await.unwrap().output, "ok");
}
