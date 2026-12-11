//! Calls to the OpenShell gateway, against an in-process gRPC server.

#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use deepagents::VirtualPath;
use deepagents::backends::{CommandRunner, FileOperationError, FileTransfer, SandboxBackend};
use langchain_nvidia_openshell::proto::{
    CreateSandboxRequest, DeleteSandboxRequest, DeleteSandboxResponse, ExecData, ExecExit,
    ExecPayload, ExecSandboxEvent, ExecSandboxRequest, GetSandboxRequest, ObjectMeta, Sandbox,
    SandboxPhase, SandboxResponse, SandboxStatus,
};
use langchain_nvidia_openshell::{
    ClientCredentialsAuth, ClusterOptions, OpenShellClient, OpenShellProvider, OpenShellRunner,
    SandboxRef, StaticBearer,
};
use serde_json::json;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codegen::{BoxFuture, Context, Poll, Service, http};
use tonic::server::{Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::{Request, Response, Status};
use tonic_prost::ProstCodec;
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Handler<Req, Resp> = Arc<dyn Fn(Request<Req>) -> Result<Resp, Status> + Send + Sync>;

struct Unary<Req, Resp>(Handler<Req, Resp>);

impl<Req: Send + 'static, Resp: Send + 'static> UnaryService<Req> for Unary<Req, Resp> {
    type Response = Resp;
    type Future = BoxFuture<Response<Resp>, Status>;

    fn call(&mut self, request: Request<Req>) -> Self::Future {
        let out = (self.0)(request).map(Response::new);
        Box::pin(async move { out })
    }
}

type EventStream = tokio_stream::Iter<std::vec::IntoIter<Result<ExecSandboxEvent, Status>>>;

struct Exec(Handler<ExecSandboxRequest, Vec<ExecSandboxEvent>>);

impl ServerStreamingService<ExecSandboxRequest> for Exec {
    type Response = ExecSandboxEvent;
    type ResponseStream = EventStream;
    type Future = BoxFuture<Response<EventStream>, Status>;

    fn call(&mut self, request: Request<ExecSandboxRequest>) -> Self::Future {
        let out = (self.0)(request).map(|events| {
            Response::new(tokio_stream::iter(events.into_iter().map(Ok).collect::<Vec<_>>()))
        });
        Box::pin(async move { out })
    }
}

/// What the fake gateway saw and what it answers.
#[derive(Default)]
struct State {
    /// Phases `GetSandbox` reports for the new sandbox, in turn; the last
    /// one repeats.
    phases: Vec<SandboxPhase>,
    gets: usize,
    deleted: Vec<(String, bool)>,
    execs: Vec<ExecSandboxRequest>,
    authorization: Vec<String>,
    files: HashMap<String, Vec<u8>>,
}

#[derive(Clone)]
struct Gateway(Arc<Mutex<State>>);

impl NamedService for Gateway {
    const NAME: &'static str = "openshell.v1.OpenShell";
}

fn sandbox(phase: SandboxPhase) -> Sandbox {
    Sandbox {
        metadata: Some(ObjectMeta {
            id: "sb-id".into(),
            name: "sb-name".into(),
            labels: HashMap::new(),
            workspace: "ws".into(),
        }),
        status: Some(SandboxStatus { phase: phase as i32 }),
    }
}

fn out(data: &[u8]) -> ExecSandboxEvent {
    ExecSandboxEvent { payload: Some(ExecPayload::Stdout(ExecData { data: data.to_vec() })) }
}

fn err(data: &[u8]) -> ExecSandboxEvent {
    ExecSandboxEvent { payload: Some(ExecPayload::Stderr(ExecData { data: data.to_vec() })) }
}

fn exit(code: i32) -> ExecSandboxEvent {
    ExecSandboxEvent { payload: Some(ExecPayload::Exit(ExecExit { exit_code: code })) }
}

/// Runs the upload and download programs against an in-memory file system.
fn run(state: &mut State, request: &ExecSandboxRequest) -> Result<Vec<ExecSandboxEvent>, Status> {
    use base64::Engine;
    let engine = base64::engine::general_purpose::STANDARD;
    let argv: Vec<&str> = request.command.iter().map(String::as_str).collect();
    match argv.as_slice() {
        ["python3", "-c", program, path, mode] if program.contains("b64decode") => {
            if path.starts_with("/etc/") {
                return Ok(vec![err(b"PermissionError: [Errno 13] Permission denied"), exit(1)]);
            }
            let data = engine.decode(&request.stdin).unwrap();
            let file = state.files.entry((*path).to_owned()).or_default();
            if *mode == "wb" {
                file.clear();
            }
            file.extend(data);
            Ok(vec![exit(0)])
        }
        ["python3", "-c", _, path, offset, size] => {
            if *path == "/dir" {
                return Ok(vec![err(b"error: is a directory\n"), exit(2)]);
            }
            let Some(file) = state.files.get(*path) else {
                return Ok(vec![err(b"FileNotFoundError: No such file or directory"), exit(1)]);
            };
            let start = offset.parse::<usize>().unwrap().min(file.len());
            let end = (start + size.parse::<usize>().unwrap()).min(file.len());
            Ok(vec![out(engine.encode(&file[start..end]).as_bytes()), exit(0)])
        }
        ["bash", "-c", "echo hi"] => Ok(vec![out(b"hi"), err(b"warn"), exit(3)]),
        ["bash", "-c", "big"] => Ok(vec![out("é".repeat(10).as_bytes()), exit(0)]),
        ["bash", "-c", "slow"] => Err(Status::deadline_exceeded("Deadline Exceeded")),
        ["bash", "-c", "no-exit"] => Ok(vec![out(b"x")]),
        ["bash", "-s"] => Ok(vec![out(&request.stdin), exit(0)]),
        other => Err(Status::invalid_argument(format!("unexpected {other:?}"))),
    }
}

impl Gateway {
    fn handle(
        &self,
        request: http::Request<tonic::body::Body>,
    ) -> BoxFuture<http::Response<tonic::body::Body>, Infallible> {
        let state = self.0.clone();
        if let Some(value) = request.headers().get("authorization") {
            state.lock().unwrap().authorization.push(value.to_str().unwrap().to_owned());
        }
        match request.uri().path() {
            "/openshell.v1.OpenShell/CreateSandbox" => {
                let handler: Handler<CreateSandboxRequest, SandboxResponse> = Arc::new(|request| {
                    let request = request.into_inner();
                    assert_eq!(request.workspace_scope.unwrap().workspace.as_deref(), Some("ws"));
                    assert!(request.spec.is_some());
                    Ok(SandboxResponse {
                        sandbox: Some(sandbox(SandboxPhase::Provisioning)),
                        service_urls: HashMap::new(),
                    })
                });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).unary(Unary(handler), request).await)
                })
            }
            "/openshell.v1.OpenShell/GetSandbox" => {
                let handler: Handler<GetSandboxRequest, SandboxResponse> =
                    Arc::new(move |request| {
                        let request = request.into_inner();
                        if request.name != "sb-name" {
                            return Err(Status::not_found("sandbox not found"));
                        }
                        let mut state = state.lock().unwrap();
                        let phase = state
                            .phases
                            .get(state.gets)
                            .or(state.phases.last())
                            .copied()
                            .unwrap_or(SandboxPhase::Ready);
                        state.gets += 1;
                        Ok(SandboxResponse {
                            sandbox: Some(sandbox(phase)),
                            service_urls: HashMap::new(),
                        })
                    });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).unary(Unary(handler), request).await)
                })
            }
            "/openshell.v1.OpenShell/DeleteSandbox" => {
                let handler: Handler<DeleteSandboxRequest, DeleteSandboxResponse> =
                    Arc::new(move |request| {
                        let request = request.into_inner();
                        state.lock().unwrap().deleted.push((request.name, request.allow_missing));
                        Ok(DeleteSandboxResponse { outcome: 1, sandbox_id: "sb-id".into() })
                    });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).unary(Unary(handler), request).await)
                })
            }
            "/openshell.v1.OpenShell/ExecSandbox" => {
                let handler: Handler<ExecSandboxRequest, Vec<ExecSandboxEvent>> =
                    Arc::new(move |request| {
                        let request = request.into_inner();
                        let mut state = state.lock().unwrap();
                        state.execs.push(request.clone());
                        run(&mut state, &request)
                    });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default())
                        .server_streaming(Exec(handler), request)
                        .await)
                })
            }
            _ => Box::pin(async move { Ok(Status::unimplemented("").into_http()) }),
        }
    }
}

impl Service<http::Request<tonic::body::Body>> for Gateway {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<tonic::body::Body>) -> Self::Future {
        self.handle(request)
    }
}

async fn serve(state: State) -> (String, Arc<Mutex<State>>) {
    let state = Arc::new(Mutex::new(state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    let gateway = Gateway(state.clone());
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(gateway)
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    (address, state)
}

fn client(address: &str) -> OpenShellClient {
    let bearer: langchain_nvidia_openshell::TokenProvider = Arc::new(StaticBearer::new("tok"));
    OpenShellClient::new(address, None, Some(bearer), Duration::from_secs(5)).unwrap()
}

fn sandbox_ref() -> SandboxRef {
    SandboxRef {
        id: "sb-id".into(),
        name: "sb-name".into(),
        workspace: "ws".into(),
        phase: SandboxPhase::Ready,
    }
}

#[tokio::test]
async fn executes_commands_like_python() {
    let (address, state) = serve(State::default()).await;
    let runner = OpenShellRunner::new(client(&address), sandbox_ref());
    let response = runner.execute("echo hi", None).await.unwrap();
    assert_eq!(response.output, "hi\nwarn");
    assert_eq!(response.exit_code, Some(3));
    assert!(!response.truncated);
    let response = runner.execute("a\nb", Some(Duration::from_secs(7))).await.unwrap();
    assert_eq!(response.output, "a\nb");
    let response = runner.execute("", None).await.unwrap();
    assert_eq!(
        (response.output.as_str(), response.exit_code),
        ("error: command must not be empty", Some(2))
    );
    let response = runner.execute("slow", None).await.unwrap();
    // As Python prints the first line of a gRPC error: no "deadline" in it,
    // so the exit code is 1.
    assert_eq!(
        response.output,
        "error: GatewayError: <_MultiThreadedRendezvous of RPC that terminated with:"
    );
    assert_eq!(response.exit_code, Some(1));
    let response = runner.execute("no-exit", None).await.unwrap();
    assert_eq!(
        response.output,
        "error: SandboxError: ExecSandbox stream ended without an exit event"
    );
    assert_eq!(response.exit_code, Some(1));
    let small = runner.clone().with_limits(5, 1, 1).unwrap();
    let response = small.execute("big", None).await.unwrap();
    assert_eq!(response.output, "éé");
    assert!(response.truncated);

    let state = state.lock().unwrap();
    let first = &state.execs[0];
    assert_eq!(first.sandbox, "sb-name");
    assert_eq!(first.workspace_scope.as_ref().unwrap().workspace.as_deref(), Some("ws"));
    assert_eq!(first.execution_timeout.unwrap().seconds, 1800);
    assert_eq!(state.execs[1].command, ["bash", "-s"]);
    assert_eq!(state.execs[1].stdin, b"a\nb");
    assert_eq!(state.execs[1].execution_timeout.unwrap().seconds, 7);
    assert!(state.authorization.iter().all(|a| a == "Bearer tok"));
}

#[tokio::test]
async fn moves_files_in_chunks() {
    let (address, state) = serve(State::default()).await;
    let runner =
        OpenShellRunner::new(client(&address), sandbox_ref()).with_limits(1 << 20, 4, 4).unwrap();
    let errors = runner
        .upload(vec![
            ("/a/b.bin".into(), b"0123456789".to_vec()),
            ("rel".into(), b"x".to_vec()),
            ("/etc/x".into(), b"x".to_vec()),
            ("/empty".into(), Vec::new()),
        ])
        .await
        .unwrap();
    assert_eq!(
        errors,
        vec![
            None,
            Some(FileOperationError::InvalidPath),
            Some(FileOperationError::PermissionDenied),
            None
        ]
    );
    assert_eq!(state.lock().unwrap().files["/a/b.bin"], b"0123456789");
    let modes: Vec<String> =
        state.lock().unwrap().execs.iter().take(3).map(|e| e.command[4].clone()).collect();
    assert_eq!(modes, ["wb", "ab", "ab"]);

    let backend = runner.into_backend().unwrap();
    let paths: Vec<VirtualPath> = ["/a/b.bin", "/missing", "/dir", "/empty"]
        .iter()
        .map(|p| VirtualPath::parse(p).unwrap())
        .collect();
    let downloaded = backend.download_files(&paths).await.unwrap();
    assert_eq!(downloaded[0].content.as_deref(), Some(b"0123456789".as_slice()));
    assert_eq!(downloaded[1].error, Some(FileOperationError::FileNotFound));
    assert_eq!(downloaded[2].error, Some(FileOperationError::IsDirectory));
    assert_eq!(downloaded[3].content.as_deref(), Some(b"".as_slice()));
}

#[tokio::test]
async fn provider_creates_waits_attaches_and_deletes() {
    let phases = vec![SandboxPhase::Provisioning, SandboxPhase::Ready];
    let (address, state) = serve(State { phases, ..State::default() }).await;
    let provider = OpenShellProvider::with_client(client(&address), "ws")
        .with_poll_interval(Duration::from_millis(5));
    let backend = provider.get_or_create(None, Duration::from_secs(5)).await.unwrap();
    assert_eq!(backend.id(), "sb-id");
    provider.delete("sb-id").await.unwrap();
    provider.delete("other").await.unwrap();
    assert_eq!(
        state.lock().unwrap().deleted,
        [("sb-name".to_owned(), true), ("other".to_owned(), true)]
    );

    let backend = provider.get_or_create(Some("sb-name"), Duration::from_secs(5)).await.unwrap();
    assert_eq!(backend.id(), "sb-id");
    let error = provider.get_or_create(Some("gone"), Duration::from_secs(5)).await.err().unwrap();
    assert!(error.to_string().contains("sandbox not found: gone"), "{error}");
}

#[tokio::test]
async fn provider_deletes_a_sandbox_that_does_not_get_ready() {
    let (address, state) =
        serve(State { phases: vec![SandboxPhase::Error], ..State::default() }).await;
    let provider = OpenShellProvider::with_client(client(&address), "ws")
        .with_poll_interval(Duration::from_millis(5));
    let error = provider.get_or_create(None, Duration::from_secs(3)).await.err().unwrap();
    assert!(
        error
            .to_string()
            .contains("OpenShell sandbox sb-name did not become ready within 3 seconds."),
        "{error}"
    );
    assert_eq!(state.lock().unwrap().deleted, [("sb-name".to_owned(), true)]);
}

#[tokio::test]
async fn reads_gateways_registered_by_the_cli() {
    let (address, state) = serve(State::default()).await;
    let home = std::env::temp_dir().join(format!("openshell-test-{}", std::process::id()));
    let dir = home.join("openshell").join("gateways").join("local");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("metadata.json"),
        format!(r#"{{"gateway_endpoint": "http://{address}", "auth_mode": "oidc"}}"#),
    )
    .unwrap();
    std::fs::write(dir.join("oidc_token.json"), r#"{"access_token": "cli-token"}"#).unwrap();
    std::fs::write(home.join("openshell").join("active_gateway"), "local\n").unwrap();
    let client = OpenShellClient::from_config_home(&home, None, Duration::from_secs(5)).unwrap();
    client.get("sb-name", "ws").await.unwrap();
    assert_eq!(state.lock().unwrap().authorization, ["Bearer cli-token"]);

    std::fs::write(dir.join("oidc_token.json"), r#"{"access_token": "t", "expires_at": 1}"#)
        .unwrap();
    let options = ClusterOptions { auto_refresh: false, ..ClusterOptions::default() };
    let client =
        OpenShellClient::from_config_home_with(&home, None, Duration::from_secs(5), options)
            .unwrap();
    let error = client.get("sb-name", "ws").await.unwrap_err();
    assert!(error.to_string().contains("OIDC token for gateway 'local' has expired."), "{error}");
    let error =
        OpenShellClient::from_config_home(&home, Some("nope"), Duration::from_secs(5)).unwrap_err();
    assert!(error.to_string().contains("gateway 'nope' not found"));
    std::fs::remove_dir_all(&home).unwrap();
}

fn gateway_home(
    name: &str,
    metadata: serde_json::Value,
    token: Option<serde_json::Value>,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let home = std::env::temp_dir().join(format!("openshell-{name}-{}", std::process::id()));
    let dir = home.join("openshell").join("gateways").join("gw");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("metadata.json"), metadata.to_string()).unwrap();
    if let Some(token) = token {
        std::fs::write(dir.join("oidc_token.json"), token.to_string()).unwrap();
    }
    (home, dir)
}

async fn discovery(idp: &MockServer) {
    Mock::given(method("GET"))
        .and(path("/.well-known/openid-configuration"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": idp.uri(), "token_endpoint": format!("{}/token", idp.uri())
        })))
        .expect(1)
        .mount(idp)
        .await;
}

#[tokio::test]
async fn refreshes_expired_oidc_tokens_and_writes_them_back() {
    let (address, state) = serve(State::default()).await;
    let idp = MockServer::start().await;
    discovery(&idp).await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(body_string_contains(
            "grant_type=refresh_token&refresh_token=r1&client_id=openshell-cli",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "fresh", "expires_in": 3600, "refresh_token": "r2"
        })))
        .expect(1)
        .mount(&idp)
        .await;
    let (home, dir) = gateway_home(
        "refresh",
        json!({"gateway_endpoint": format!("http://{address}"), "auth_mode": "oidc"}),
        Some(
            json!({"access_token": "old", "expires_at": 1, "refresh_token": "r1", "issuer": format!("{}/", idp.uri())}),
        ),
    );
    let client =
        OpenShellClient::from_config_home(&home, Some("gw"), Duration::from_secs(5)).unwrap();
    client.get("sb-name", "ws").await.unwrap();
    client.get("sb-name", "ws").await.unwrap();
    assert_eq!(state.lock().unwrap().authorization, ["Bearer fresh", "Bearer fresh"]);
    let written: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("oidc_token.json")).unwrap())
            .unwrap();
    assert_eq!(written["refresh_token"], "r2");
    assert_eq!(written["client_id"], "openshell-cli");
    assert!(written["expires_at"].as_i64().unwrap() > 1);

    // A rejected refresh asks to log in again.
    let idp = MockServer::start().await;
    discovery(&idp).await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": "invalid_grant"})))
        .mount(&idp)
        .await;
    let (home, _) = gateway_home(
        "rejected",
        json!({"gateway_endpoint": format!("http://{address}"), "auth_mode": "oidc"}),
        Some(
            json!({"access_token": "old", "expires_at": 1, "refresh_token": "r1", "issuer": idp.uri()}),
        ),
    );
    let client =
        OpenShellClient::from_config_home(&home, Some("gw"), Duration::from_secs(5)).unwrap();
    let error = client.get("sb-name", "ws").await.unwrap_err();
    assert!(
        error.to_string().contains(
            "OIDC token refresh failed for gateway 'gw': HTTP 400: {\"error\":\"invalid_grant\"}. \
             Re-authenticate with: openshell gateway login"
        ),
        "{error}"
    );
}

#[tokio::test]
async fn uses_oauth_client_credentials() {
    let (address, state) = serve(State::default()).await;
    let idp = MockServer::start().await;
    discovery(&idp).await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .and(body_string_contains(
            "grant_type=client_credentials&client_id=cid&client_secret=s%26cret&scope=a+b&audience=gw-api",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "cc-token", "expires_in": 600
        })))
        .expect(1)
        .mount(&idp)
        .await;
    let (home, _) = gateway_home(
        "cc",
        json!({
            "gateway_endpoint": format!("http://{address}"), "auth_mode": "oidc",
            "oidc_issuer": idp.uri(), "oidc_client_id": "cid", "oidc_scopes": "a b",
            "oidc_audience": "gw-api"
        }),
        None,
    );
    let options = ClusterOptions {
        client_credentials: Some(ClientCredentialsAuth::new("s&cret").unwrap()),
        ..ClusterOptions::default()
    };
    let client =
        OpenShellClient::from_config_home_with(&home, Some("gw"), Duration::from_secs(5), options)
            .unwrap();
    client.get("sb-name", "ws").await.unwrap();
    client.get("sb-name", "ws").await.unwrap();
    assert_eq!(state.lock().unwrap().authorization, ["Bearer cc-token", "Bearer cc-token"]);

    let error = OpenShellClient::with_client_credentials(
        "gateway.example:443",
        None,
        ClientCredentialsAuth::new("x").unwrap(),
        Duration::from_secs(5),
    )
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("OAuth client credentials require TLS for non-loopback gateway endpoints")
    );
    let (home, _) = gateway_home("plain", json!({"gateway_endpoint": "http://127.0.0.1:1"}), None);
    let options = ClusterOptions {
        client_credentials: Some(ClientCredentialsAuth::new("x").unwrap()),
        ..ClusterOptions::default()
    };
    let error =
        OpenShellClient::from_config_home_with(&home, Some("gw"), Duration::from_secs(5), options)
            .unwrap_err();
    assert!(error.to_string().contains("gateway 'gw' is not configured for OIDC"));
}
