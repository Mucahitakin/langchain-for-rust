//! Requests to the AgentCore data plane, against a local server.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, FileTransfer, SandboxBackend};
use langchain_agentcore_codeinterpreter::eventstream::encode;
use langchain_agentcore_codeinterpreter::{
    AgentCoreProvider, AgentCoreRunner, AwsCredentials, CodeInterpreter, EnvLookup, HttpConfig,
};
use langchain_core::SecretString;
use serde_json::{Value, json};
use wiremock::matchers::{body_partial_json, header, header_exists, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SESSION: &str = "sess-1";
const ID: &str = "aws.codeinterpreter.v1";

fn credentials() -> AwsCredentials {
    AwsCredentials::new("AKIDEXAMPLE", SecretString::new("secret"))
}

fn config(server: &MockServer) -> HttpConfig {
    HttpConfig::new(server.uri())
}

fn interpreter(server: &MockServer) -> CodeInterpreter {
    let ci = CodeInterpreter::with_config("us-west-2", credentials(), Some("x"), config(server))
        .unwrap();
    ci.attach(ID, SESSION);
    ci
}

fn result(content: Value, exit: Option<i32>) -> Vec<u8> {
    let mut result = json!({"content": content, "isError": false});
    if let Some(code) = exit {
        result["structuredContent"] = json!({"exitCode": code});
    }
    encode(
        &[
            (":event-type", "result"),
            (":message-type", "event"),
            (":content-type", "application/json"),
        ],
        result.to_string().as_bytes(),
    )
}

fn stream(bytes: Vec<u8>) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "application/vnd.amazon.eventstream")
        .set_body_bytes(bytes)
}

async fn on_command(server: &MockServer, command: &str, reply: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path(format!("/code-interpreters/{ID}/tools/invoke")))
        .and(header("x-amzn-code-interpreter-session-id", SESSION))
        .and(body_partial_json(
            json!({"name": "executeCommand", "arguments": {"command": command}}),
        ))
        .respond_with(reply)
        .mount(server)
        .await;
}

fn text(output: &str, exit: i32) -> ResponseTemplate {
    stream(result(json!([{"type": "text", "text": output}]), Some(exit)))
}

#[tokio::test]
async fn executes_commands_signed_and_with_time_limits() {
    let server = MockServer::start().await;
    on_command(&server, "echo hi", text("hi\r\nthere", 0)).await;
    on_command(
        &server,
        "timeout -k 5 1s sh -c 'sleep 9'",
        text("", 124).set_delay(Duration::from_millis(1100)),
    )
    .await;
    let runner = AgentCoreRunner::new(interpreter(&server), Some("/work/"));
    let response = runner.execute("echo hi", None).await.unwrap();
    assert_eq!(response.output, "hi\nthere");
    assert_eq!(response.exit_code, Some(0));
    let response = runner.execute("sleep 9", Some(Duration::from_secs(1))).await.unwrap();
    assert_eq!(response.output, "Command timed out after 1 seconds.");
    assert_eq!(response.exit_code, Some(124));
    let request = &server.received_requests().await.unwrap()[0];
    let auth = request.headers.get("authorization").unwrap().to_str().unwrap();
    assert!(auth.starts_with("AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/"), "{auth}");
    assert!(auth.contains("/us-west-2/bedrock-agentcore/aws4_request"), "{auth}");
    let agent = request.headers.get("user-agent").unwrap().to_str().unwrap();
    assert!(agent.contains("(integration_source=x)"), "{agent}");
}

#[tokio::test]
async fn reports_expired_sessions_and_other_failures_as_output() {
    let server = MockServer::start().await;
    on_command(
        &server,
        "a",
        ResponseTemplate::new(404).set_body_json(json!({"message": "Session not found"})),
    )
    .await;
    let exception = encode(
        &[(":message-type", "exception"), (":exception-type", "throttlingException")],
        br#"{"message":"slow down"}"#,
    );
    on_command(&server, "b", stream(exception)).await;
    let runner = AgentCoreRunner::new(interpreter(&server), Some("/w"));
    let response = runner.execute("a", None).await.unwrap();
    assert_eq!(
        response.output,
        "Error: AgentCore session has expired. Start a new session to continue."
    );
    assert_eq!(response.exit_code, Some(1));
    let response = runner.execute("b", None).await.unwrap();
    assert!(response.output.starts_with("Error executing command: "), "{}", response.output);
    assert!(response.output.contains("slow down"));
    assert_eq!(response.exit_code, Some(1));
}

#[tokio::test]
async fn moves_files_relative_to_the_working_directory() {
    let server = MockServer::start().await;
    on_command(&server, "pwd", text("/home/user\n", 0)).await;
    Mock::given(method("POST"))
        .and(path(format!("/code-interpreters/{ID}/tools/invoke")))
        .and(body_partial_json(json!({"name": "writeFiles"})))
        .respond_with(stream(result(json!([{"type": "text", "text": "ok"}]), None)))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path(format!("/code-interpreters/{ID}/tools/invoke")))
        .and(body_partial_json(json!({"name": "readFiles", "arguments": {"paths": ["a.txt"]}})))
        .respond_with(stream(result(
            json!([{"type": "resource", "resource": {"uri": "file:///a.txt", "text": "hello"}}]),
            None,
        )))
        .mount(&server)
        .await;
    let runner = AgentCoreRunner::new(interpreter(&server), None);
    let backend = runner.clone().into_backend().await.unwrap();
    assert_eq!(runner.cwd().await.unwrap(), "/home/user");
    let errors = runner
        .upload(vec![
            ("/home/user/a.txt".into(), b"hello".to_vec()),
            ("/b.bin".into(), vec![0xff, 0]),
        ])
        .await
        .unwrap();
    assert_eq!(errors, vec![None, None]);
    let requests = server.received_requests().await.unwrap();
    let write: Value = requests
        .iter()
        .map(|r| r.body_json::<Value>().unwrap())
        .find(|b| b["name"] == "writeFiles")
        .unwrap();
    assert_eq!(
        write["arguments"]["content"],
        json!([{"path": "a.txt", "text": "hello"}, {"path": "b.bin", "blob": "/wA="}])
    );
    let downloaded =
        backend.download_files(&[VirtualPath::parse("/a.txt").unwrap()]).await.unwrap();
    assert_eq!(downloaded[0].content.as_deref(), Some(b"hello".as_slice()));
}

#[tokio::test]
async fn failed_reads_and_writes_map_to_python_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(body_partial_json(json!({"name": "writeFiles"})))
        .respond_with(stream(encode(
            &[(":event-type", "result"), (":message-type", "event")],
            br#"{"content":[{"type":"text","text":"disk full"}],"isError":true}"#,
        )))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(body_partial_json(json!({"name": "readFiles"})))
        .respond_with(
            ResponseTemplate::new(400).set_body_json(json!({"message": "Session x is not active"})),
        )
        .mount(&server)
        .await;
    let runner = AgentCoreRunner::new(interpreter(&server), Some("/w"));
    let errors = runner.upload(vec![("/w/a".into(), b"x".to_vec())]).await.unwrap();
    assert_eq!(errors, vec![Some(FileOperationError::PermissionDenied)]);
    let results = runner.download(vec!["/w/a".into(), "/w/b".into()]).await.unwrap();
    assert_eq!(
        results,
        vec![Err(FileOperationError::PermissionDenied), Err(FileOperationError::PermissionDenied)]
    );
}

fn env(pairs: &[(&str, &str)]) -> EnvLookup {
    let map: HashMap<String, String> =
        pairs.iter().map(|(k, v)| ((*k).into(), (*v).into())).collect();
    Arc::new(move |name: &str| map.get(name).cloned())
}

#[tokio::test]
async fn provider_starts_and_stops_sessions() {
    let server = MockServer::start().await;
    Mock::given(method("PUT"))
        .and(path(format!("/code-interpreters/{ID}/sessions/start")))
        .and(body_partial_json(json!({"sessionTimeoutSeconds": 900})))
        .and(header_exists("authorization"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "codeInterpreterIdentifier": ID, "sessionId": SESSION, "createdAt": "2026-01-01T00:00:00Z"
        })))
        .expect(1)
        .mount(&server)
        .await;
    on_command(&server, "pwd", text("/tmp", 0)).await;
    Mock::given(method("PUT"))
        .and(path(format!("/code-interpreters/{ID}/sessions/stop")))
        .and(query_param("sessionId", SESSION))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({})))
        .expect(1)
        .mount(&server)
        .await;
    let workspace = env(&[
        ("AWS_REGION", "eu-west-1"),
        ("DEEPAGENTS_CODE_AWS_ACCESS_KEY_ID", "AKID"),
        ("AWS_SECRET_ACCESS_KEY", "s"),
    ]);
    let provider = AgentCoreProvider::with_env(None, workspace, env(&[]))
        .await
        .unwrap()
        .with_config(config(&server));
    assert_eq!(provider.region(), "eu-west-1");
    let backend = provider.get_or_create(None).await.unwrap();
    assert_eq!(backend.id(), SESSION);
    provider.delete(SESSION).await;
    provider.delete("unknown").await;
    let start: Value = server.received_requests().await.unwrap()[0].body_json().unwrap();
    assert!(start["name"].as_str().unwrap().starts_with("code-session-"));
    assert_eq!(start["clientToken"].as_str().unwrap().len(), 36);
    let error = provider.get_or_create(Some("old")).await.err().unwrap();
    assert!(error.to_string().contains(
        "AgentCore does not support reconnecting to existing sessions. Remove the --sandbox-id \
         option."
    ));
}

const NO_IMDS: (&str, &str) = ("AWS_EC2_METADATA_DISABLED", "true");

#[tokio::test]
async fn provider_validates_credentials() {
    let check = |pairs: &'static [(&'static str, &'static str)]| async move {
        AgentCoreProvider::with_env(None, env(pairs), env(&[NO_IMDS])).await
    };
    let error = check(&[("AWS_ACCESS_KEY_ID", "a"), NO_IMDS]).await.unwrap_err();
    assert!(error.to_string().contains(
        "The workspace AWS configuration is incomplete: AWS_SECRET_ACCESS_KEY is not set."
    ));
    let error = check(&[("AWS_SESSION_TOKEN", "t"), NO_IMDS]).await.unwrap_err();
    assert!(error.to_string().contains("AWS_SESSION_TOKEN is set without AWS_ACCESS_KEY_ID"));
    let error = check(&[NO_IMDS]).await.unwrap_err();
    assert!(error.to_string().contains("AWS credentials not found."), "{error}");
    // A profile the workspace pins that does not exist is not replaced by
    // the server's credentials.
    let error = check(&[("AWS_PROFILE", "missing"), NO_IMDS]).await.unwrap_err();
    assert!(
        error.to_string().contains(
            "The workspace AWS configuration is invalid: The config profile (missing) could not \
             be found. This workspace scoped its sandbox to specific AWS credentials \
             (profile_name)"
        ),
        "{error}"
    );
    let provider =
        check(&[("AWS_ACCESS_KEY_ID", "a"), ("AWS_SECRET_ACCESS_KEY", "b")]).await.unwrap();
    assert_eq!(provider.region(), "us-west-2");
}
