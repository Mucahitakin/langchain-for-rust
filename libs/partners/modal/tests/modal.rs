//! Calls to Modal's control plane and command router, against an
//! in-process gRPC server that plays both.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine;
use deepagents::backends::{CommandRunner, FileOperationError, SandboxBackend};
use langchain_modal::proto::{self, generic_status};
use langchain_modal::{EnvLookup, FS_TOOLS_PATH, ModalProvider, ModalRunner, ModalSandbox};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::codegen::{BoxFuture, Context, Poll, Service, http};
use tonic::server::{
    ClientStreamingService, Grpc, NamedService, ServerStreamingService, UnaryService,
};
use tonic::{Request, Response, Status, Streaming};
use tonic_prost::ProstCodec;

const SANDBOX_ID: &str = "sb-abcdefghijABCDEFGHIJ01";

/// One started command.
#[derive(Default, Clone)]
struct Exec {
    args: Vec<String>,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    exit: Option<proto::ExitStatus>,
    /// `TaskExecWait` hangs.
    hang: bool,
}

/// What the fake Modal saw and what it answers.
#[derive(Default)]
struct State {
    address: String,
    builder_version: String,
    /// Calls by method, with their headers.
    calls: Vec<(String, http::HeaderMap)>,
    apps: Vec<proto::AppGetOrCreateRequest>,
    images: Vec<proto::ImageGetOrCreateRequest>,
    sandboxes: Vec<proto::SandboxCreateRequest>,
    sandboxes_v2: Vec<proto::SandboxCreateV2Request>,
    fail_create_once: bool,
    sandbox_result: Option<proto::GenericResult>,
    ready_failures: usize,
    /// JWTs handed out, in turn; the last one repeats.
    jwts: Vec<String>,
    jwt_index: usize,
    /// JWTs the router refuses.
    rejected_jwts: Vec<String>,
    execs: HashMap<String, Exec>,
    files: HashMap<String, Vec<u8>>,
    terminated: Vec<String>,
}

#[derive(Clone)]
struct Fake(Arc<Mutex<State>>);

impl NamedService for Fake {
    const NAME: &'static str = "modal.client.ModalClient";
}

type Reply<T> = BoxFuture<Response<T>, Status>;

type UnaryFn<Req, Resp> = Box<dyn FnMut(Req) -> BoxFuture<Resp, Status> + Send>;

struct Unary<Req, Resp>(UnaryFn<Req, Resp>);

impl<Req, Resp> UnaryService<Req> for Unary<Req, Resp>
where
    Req: Send + 'static,
    Resp: Send + 'static,
{
    type Response = Resp;
    type Future = Reply<Resp>;

    fn call(&mut self, request: Request<Req>) -> Self::Future {
        let future = (self.0)(request.into_inner());
        Box::pin(async move { future.await.map(Response::new) })
    }
}

type ItemStream<T> = tokio_stream::Iter<std::vec::IntoIter<Result<T, Status>>>;

type StreamFn<Req, Resp> = Box<dyn FnMut(Req) -> Result<Vec<Resp>, Status> + Send>;

struct ServerStream<Req, Resp>(StreamFn<Req, Resp>);

impl<Req, Resp> ServerStreamingService<Req> for ServerStream<Req, Resp>
where
    Req: Send + 'static,
    Resp: Send + 'static,
{
    type Response = Resp;
    type ResponseStream = ItemStream<Resp>;
    type Future = Reply<ItemStream<Resp>>;

    fn call(&mut self, request: Request<Req>) -> Self::Future {
        let out = (self.0)(request.into_inner()).map(|items| {
            Response::new(tokio_stream::iter(items.into_iter().map(Ok).collect::<Vec<_>>()))
        });
        Box::pin(async move { out })
    }
}

struct Stdin(Arc<Mutex<State>>);

impl ClientStreamingService<proto::StdinWriteStreamRequest> for Stdin {
    type Response = proto::StdinWriteStreamResponse;
    type Future = Reply<proto::StdinWriteStreamResponse>;

    fn call(
        &mut self,
        request: Request<Streaming<proto::StdinWriteStreamRequest>>,
    ) -> Self::Future {
        let state = self.0.clone();
        Box::pin(async move {
            let mut stream = request.into_inner();
            let mut exec_id = String::new();
            let mut data = Vec::new();
            let mut ended = false;
            while let Some(message) = stream.message().await? {
                match message.payload.unwrap() {
                    proto::StdinPayload::Start(start) => {
                        assert_eq!(start.offset, 0);
                        exec_id = start.exec_id;
                    }
                    proto::StdinPayload::Data(chunk) => data.extend(chunk),
                    proto::StdinPayload::End(_) => ended = true,
                }
            }
            assert!(ended);
            let mut state = state.lock().unwrap();
            let exec = state.execs.get(&exec_id).cloned().unwrap();
            let command: serde_json::Value = serde_json::from_str(&exec.args[1]).unwrap();
            let path = command["WriteFile"]["path"].as_str().unwrap().to_owned();
            let exec_state = if path.starts_with("/ro/") {
                Exec {
                    stderr:
                        br#"{"error_kind": "PermissionDenied", "message": "Permission denied"}"#
                            .to_vec(),
                    exit: Some(proto::ExitStatus::Code(1)),
                    ..exec
                }
            } else {
                state.files.insert(path, data);
                Exec { exit: Some(proto::ExitStatus::Code(0)), ..exec }
            };
            state.execs.insert(exec_id, exec_state);
            Ok(Response::new(proto::StdinWriteStreamResponse {}))
        })
    }
}

fn jwt(exp: u64) -> String {
    let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    format!("h.{}.s", engine.encode(format!(r#"{{"exp":{exp}}}"#)))
}

/// Starts a command: what it prints and how it exits.
fn start(state: &mut State, request: proto::TaskExecStartRequest) {
    let args = request.command_args.clone();
    let argv: Vec<&str> = args.iter().map(String::as_str).collect();
    let code = |code| Some(proto::ExitStatus::Code(code));
    let exec = match argv.as_slice() {
        ["echo", "ready"] => {
            assert_eq!(request.timeout_secs, Some(5));
            if state.ready_failures > 0 {
                state.ready_failures -= 1;
                Exec { exit: code(1), ..Exec::default() }
            } else {
                Exec { stdout: b"ready\n".to_vec(), exit: code(0), ..Exec::default() }
            }
        }
        ["bash", "-c", "echo hi"] => {
            assert_eq!(request.timeout_secs, Some(1800));
            Exec {
                stdout: b"hi\n".to_vec(),
                stderr: b"warn".to_vec(),
                exit: code(3),
                ..Exec::default()
            }
        }
        ["bash", "-c", "only-err"] => {
            Exec { stderr: b"e".to_vec(), exit: code(0), ..Exec::default() }
        }
        ["bash", "-c", "killed"] => {
            Exec { exit: Some(proto::ExitStatus::Signal(9)), ..Exec::default() }
        }
        ["bash", "-c", "sleep"] => {
            assert_eq!(request.timeout_secs, Some(1));
            Exec { hang: true, ..Exec::default() }
        }
        [tool, command] if *tool == FS_TOOLS_PATH => {
            assert_eq!(request.timeout_secs, None);
            let parsed: serde_json::Value = serde_json::from_str(command).unwrap();
            if let Some(path) = parsed["ReadFile"]["path"].as_str() {
                let error = |kind: &str, message: &str| Exec {
                    stderr: format!(r#"{{"error_kind": "{kind}", "message": "{message}"}}"#)
                        .into_bytes(),
                    exit: code(1),
                    ..Exec::default()
                };
                match path {
                    "/dir" => error("IsDirectory", "Is a directory"),
                    "/secret" => error("PermissionDenied", "Permission denied"),
                    "/big" => error("FileTooLarge", "File too large"),
                    _ => match state.files.get(path) {
                        Some(data) => {
                            Exec { stdout: data.clone(), exit: code(0), ..Exec::default() }
                        }
                        None => error("NotFound", "No such file or directory"),
                    },
                }
            } else {
                // The exit comes once stdin is closed.
                Exec::default()
            }
        }
        other => panic!("unexpected command {other:?}"),
    };
    state.execs.insert(request.exec_id, Exec { args, ..exec });
}

impl Fake {
    fn router_auth(&self, headers: &http::HeaderMap) -> Result<(), Status> {
        let state = self.0.lock().unwrap();
        let value = headers.get("authorization").unwrap().to_str().unwrap();
        let token = value.strip_prefix("Bearer ").unwrap();
        if state.rejected_jwts.iter().any(|j| j == token) {
            return Err(Status::unauthenticated("token expired"));
        }
        Ok(())
    }

    fn access(&self) -> proto::CommandRouterAccessResponse {
        let mut state = self.0.lock().unwrap();
        let index = state.jwt_index.min(state.jwts.len() - 1);
        state.jwt_index += 1;
        proto::CommandRouterAccessResponse {
            jwt: state.jwts[index].clone(),
            url: format!("http://{}", state.address),
        }
    }

    fn handle(
        &self,
        request: http::Request<tonic::body::Body>,
    ) -> BoxFuture<http::Response<tonic::body::Body>, Infallible> {
        let path = request.uri().path().to_owned();
        let headers = request.headers().clone();
        self.0.lock().unwrap().calls.push((path.clone(), headers.clone()));
        let method = path.rsplit('/').next().unwrap_or_default().to_owned();
        let fake = self.clone();
        let state = self.0.clone();
        macro_rules! unary {
            (|$req:ident: $Req:ty| -> $Resp:ty $body:block) => {{
                let handler: UnaryFn<$Req, $Resp> =
                    Box::new(move |$req: $Req| -> BoxFuture<$Resp, Status> {
                        let result: Result<$Resp, Status> = $body;
                        Box::pin(async move { result })
                    });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::<$Resp, $Req>::default())
                        .unary(Unary(handler), request)
                        .await)
                })
            }};
        }
        if path.starts_with("/modal.task_command_router.TaskCommandRouter/")
            && let Err(status) = fake.router_auth(&headers)
        {
            return Box::pin(async move { Ok(status.into_http()) });
        }
        match method.as_str() {
            "AppGetOrCreate" => unary!(|req: proto::AppGetOrCreateRequest| -> proto::AppGetOrCreateResponse {
                state.lock().unwrap().apps.push(req);
                Ok(proto::AppGetOrCreateResponse { app_id: "ap-1".into() })
            }),
            "EnvironmentGetOrCreate" => unary!(|req: proto::EnvironmentGetOrCreateRequest| -> proto::EnvironmentGetOrCreateResponse {
                assert_eq!(req.deployment_name, "");
                let version = state.lock().unwrap().builder_version.clone();
                Ok(proto::EnvironmentGetOrCreateResponse {
                    environment_id: "en-1".into(),
                    metadata: Some(proto::EnvironmentMetadata {
                        name: "main".into(),
                        settings: Some(proto::EnvironmentSettings { image_builder_version: version, webhook_suffix: String::new() }),
                    }),
                })
            }),
            "ImageGetOrCreate" => unary!(|req: proto::ImageGetOrCreateRequest| -> proto::ImageGetOrCreateResponse {
                state.lock().unwrap().images.push(req);
                Ok(proto::ImageGetOrCreateResponse { image_id: "im-1".into(), result: None })
            }),
            "ImageJoinStreaming" => {
                let handler: StreamFn<proto::ImageJoinStreamingRequest, proto::ImageJoinStreamingResponse> = Box::new(|req: proto::ImageJoinStreamingRequest| {
                    assert_eq!((req.image_id.as_str(), req.timeout), ("im-1", 55.0));
                    Ok(vec![
                        proto::ImageJoinStreamingResponse { result: None, entry_id: "1".into(), eof: false },
                        proto::ImageJoinStreamingResponse {
                            result: Some(proto::GenericResult { status: generic_status::SUCCESS, ..Default::default() }),
                            entry_id: "2".into(),
                            eof: true,
                        },
                    ])
                });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).server_streaming(ServerStream(handler), request).await)
                })
            }
            "SandboxCreate" => unary!(|req: proto::SandboxCreateRequest| -> proto::SandboxCreateResponse {
                let mut state = state.lock().unwrap();
                if state.fail_create_once {
                    state.fail_create_once = false;
                    Err(Status::unavailable("try again"))
                } else {
                    state.sandboxes.push(req);
                    Ok(proto::SandboxCreateResponse { sandbox_id: SANDBOX_ID.into(), metadata: None })
                }
            }),
            "SandboxCreateV2" => {
                let access = self.access();
                unary!(|req: proto::SandboxCreateV2Request| -> proto::SandboxCreateV2Response {
                    state.lock().unwrap().sandboxes_v2.push(req);
                    Ok(proto::SandboxCreateV2Response {
                        sandbox_id: "sb-v2-created".into(),
                        task_id: "ta-1".into(),
                        metadata: None,
                        command_router_access: Some(access.clone()),
                    })
                })
            }
            "SandboxWait" | "SandboxWaitV2" => unary!(|req: proto::SandboxWaitRequest| -> proto::SandboxWaitResponse {
                assert_eq!(req.timeout, 0.0);
                Ok(proto::SandboxWaitResponse { result: state.lock().unwrap().sandbox_result.clone(), metadata: None })
            }),
            "SandboxTerminate" | "SandboxTerminateV2" => unary!(|req: proto::SandboxTerminateRequest| -> proto::SandboxTerminateResponse {
                state.lock().unwrap().terminated.push(req.sandbox_id);
                Ok(proto::SandboxTerminateResponse::default())
            }),
            "SandboxGetTaskId" | "SandboxGetTaskIdV2" => unary!(|_req: proto::SandboxGetTaskIdRequest| -> proto::SandboxGetTaskIdResponse {
                Ok(proto::SandboxGetTaskIdResponse { task_id: Some("ta-1".into()), task_result: None })
            }),
            "TaskGetCommandRouterAccess" => unary!(|req: proto::TaskGetCommandRouterAccessRequest| -> proto::CommandRouterAccessResponse {
                assert_eq!(req.task_id, "ta-1");
                Ok(fake.access())
            }),
            "SandboxGetCommandRouterAccess" => unary!(|req: proto::SandboxGetCommandRouterAccessRequest| -> proto::CommandRouterAccessResponse {
                assert_eq!(req.target, Some(proto::RouterTarget::SandboxId("sb-v2".into())));
                Ok(fake.access())
            }),
            "AuthTokenGet" => unary!(|_req: proto::AuthTokenGetRequest| -> proto::AuthTokenGetResponse {
                Ok(proto::AuthTokenGetResponse { token: jwt(4_000_000_000) })
            }),
            "TaskExecStart" => unary!(|req: proto::TaskExecStartRequest| -> proto::TaskExecStartResponse {
                assert_eq!((req.stdout_config, req.stderr_config), (1, 1));
                start(&mut state.lock().unwrap(), req);
                Ok(proto::TaskExecStartResponse {})
            }),
            "TaskExecWait" | "TaskExecPoll" => {
                let wait = method == "TaskExecWait";
                let handler: UnaryFn<proto::TaskExecRef, proto::TaskExecExit> = Box::new(move |req: proto::TaskExecRef| -> BoxFuture<proto::TaskExecExit, Status> {
                    let exec = state.lock().unwrap().execs.get(&req.exec_id).cloned().unwrap();
                    Box::pin(async move {
                        if exec.hang && wait {
                            tokio::time::sleep(Duration::from_secs(30)).await;
                        }
                        Ok(proto::TaskExecExit { exit_status: exec.exit })
                    })
                });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).unary(Unary(handler), request).await)
                })
            }
            "TaskExecStdioRead" => {
                let handler: StreamFn<proto::TaskExecStdioReadRequest, proto::TaskExecStdioReadResponse> = Box::new(move |req: proto::TaskExecStdioReadRequest| {
                    let exec = state.lock().unwrap().execs.get(&req.exec_id).cloned().unwrap();
                    let data = if req.file_descriptor == proto::FD_STDOUT { exec.stdout } else { exec.stderr };
                    let rest = &data[usize::try_from(req.offset).unwrap()..];
                    // Two messages, to exercise reassembly.
                    let (a, b) = rest.split_at(rest.len() / 2);
                    Ok([a, b]
                        .into_iter()
                        .filter(|part| !part.is_empty())
                        .map(|part| proto::TaskExecStdioReadResponse { data: part.to_vec() })
                        .collect())
                });
                Box::pin(async move {
                    Ok(Grpc::new(ProstCodec::default()).server_streaming(ServerStream(handler), request).await)
                })
            }
            "TaskExecStdinWriteStream" => Box::pin(async move {
                Ok(Grpc::new(ProstCodec::default()).client_streaming(Stdin(state), request).await)
            }),
            _ => Box::pin(async move { Ok(Status::unimplemented(path).into_http()) }),
        }
    }
}

impl Service<http::Request<tonic::body::Body>> for Fake {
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

/// The same fake under the command router's service name.
#[derive(Clone)]
struct RouterFake(Fake);

impl NamedService for RouterFake {
    const NAME: &'static str = "modal.task_command_router.TaskCommandRouter";
}

impl Service<http::Request<tonic::body::Body>> for RouterFake {
    type Response = http::Response<tonic::body::Body>;
    type Error = Infallible;
    type Future = BoxFuture<Self::Response, Self::Error>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: http::Request<tonic::body::Body>) -> Self::Future {
        self.0.handle(request)
    }
}

async fn serve(mut state: State) -> Arc<Mutex<State>> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    state.address = listener.local_addr().unwrap().to_string();
    if state.builder_version.is_empty() {
        state.builder_version = "2025.06".into();
    }
    if state.jwts.is_empty() {
        state.jwts = vec![jwt(4_000_000_000)];
    }
    let state = Arc::new(Mutex::new(state));
    let fake = Fake(state.clone());
    tokio::spawn(async move {
        tonic::transport::Server::builder()
            .add_service(fake.clone())
            .add_service(RouterFake(fake))
            .serve_with_incoming(TcpListenerStream::new(listener))
            .await
            .unwrap();
    });
    state
}

fn env(vars: Vec<(&str, String)>) -> EnvLookup {
    let vars: HashMap<String, String> = vars.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
    Arc::new(move |name: &str| vars.get(name).cloned())
}

/// The server's environment: the fake as the API, no config file.
fn server_env(state: &Arc<Mutex<State>>, extra: Vec<(&str, String)>) -> EnvLookup {
    let address = state.lock().unwrap().address.clone();
    let mut vars = vec![
        ("MODAL_SERVER_URL", format!("http://{address}")),
        (
            "MODAL_CONFIG_PATH",
            std::env::temp_dir().join("no-such-modal.toml").display().to_string(),
        ),
    ];
    vars.extend(extra);
    env(vars)
}

fn tokens() -> EnvLookup {
    env(vec![
        ("MODAL_TOKEN_ID", "ak-1".into()),
        ("DEEPAGENTS_CODE_MODAL_TOKEN_SECRET", "as-1".into()),
    ])
}

fn calls(state: &Arc<Mutex<State>>, method: &str) -> Vec<http::HeaderMap> {
    state
        .lock()
        .unwrap()
        .calls
        .iter()
        .filter(|(path, _)| path.rsplit('/').next() == Some(method))
        .map(|(_, headers)| headers.clone())
        .collect()
}

fn header<'a>(headers: &'a http::HeaderMap, name: &str) -> &'a str {
    headers.get(name).map_or("", |v| v.to_str().unwrap())
}

#[tokio::test]
async fn creates_sandboxes_runs_commands_and_moves_files() {
    let state = serve(State {
        fail_create_once: true,
        ready_failures: 1,
        jwts: vec!["not-a-jwt".into(), jwt(4_000_000_000)],
        rejected_jwts: vec!["not-a-jwt".into()],
        ..State::default()
    })
    .await;
    let provider = ModalProvider::with_env(tokens(), server_env(&state, vec![]))
        .await
        .unwrap()
        .with_poll_interval(Duration::from_millis(10));
    let backend = provider.get_or_create(None, Duration::from_secs(180)).await.unwrap();
    assert_eq!(backend.id(), SANDBOX_ID);
    {
        let state = state.lock().unwrap();
        assert_eq!(
            state.apps,
            [proto::AppGetOrCreateRequest {
                app_name: "deepagents-sandbox".into(),
                environment_name: String::new(),
                object_creation_type: proto::OBJECT_CREATION_TYPE_CREATE_IF_MISSING,
            }]
        );
        let image = &state.images[0];
        assert_eq!(
            (image.app_id.as_str(), image.namespace, image.builder_version.as_str()),
            ("ap-1", 3, "2025.06")
        );
        let definition = image.image.as_ref().unwrap();
        assert_eq!(definition.dockerfile_commands[0], "FROM python:3.13.3-slim-bookworm");
        assert_eq!(definition.dockerfile_commands.len(), 6);
        assert!(definition.gpu_config.is_some() && definition.context_files.is_empty());
        let created = state.sandboxes[0].definition.as_ref().unwrap();
        assert_eq!(state.sandboxes[0].app_id, "ap-1");
        assert_eq!(
            (created.image_id.as_str(), created.workdir.as_deref(), created.timeout_secs),
            ("im-1", Some("/workspace"), 300)
        );
        assert!(created.entrypoint_args.is_empty() && created.open_ports.is_some());
        assert_eq!(
            created.network_access.as_ref().unwrap().network_access_type,
            proto::NETWORK_ACCESS_OPEN
        );
    }
    // Client metadata on control plane calls.
    let app = &calls(&state, "AppGetOrCreate")[0];
    assert_eq!(header(app, "x-modal-token-id"), "ak-1");
    assert_eq!(header(app, "x-modal-token-secret"), "as-1");
    assert_eq!(header(app, "x-modal-client-version"), "1.5.5");
    assert_eq!(header(app, "x-modal-client-type"), "1");
    assert_eq!(header(app, "x-modal-host"), "127.0.0.1");
    assert_eq!(header(app, "x-retry-attempt"), "0");
    // The unavailable create was retried with the same idempotency key.
    let creates = calls(&state, "SandboxCreate");
    assert_eq!(creates.len(), 2);
    assert_eq!(header(&creates[1], "x-retry-attempt"), "1");
    assert_eq!(header(&creates[0], "x-idempotency-key"), header(&creates[1], "x-idempotency-key"));
    assert!(!header(&creates[1], "x-retry-delay").is_empty());
    // The rejected JWT was refreshed once and the call repeated.
    assert_eq!(calls(&state, "TaskGetCommandRouterAccess").len(), 2);
    let starts = calls(&state, "TaskExecStart");
    assert_eq!(header(&starts[0], "authorization"), "Bearer not-a-jwt");
    assert!(header(&starts[1], "authorization").starts_with("Bearer h."));
    // `echo ready` failed once, then succeeded.
    assert_eq!(starts.len(), 3);

    let response = backend.execute("echo hi", None).await.unwrap();
    assert_eq!((response.output.as_str(), response.exit_code), ("hi\n\nwarn", Some(3)));
    let response = backend.execute("only-err", None).await.unwrap();
    assert_eq!((response.output.as_str(), response.exit_code), ("e", Some(0)));
    let response = backend.execute("killed", None).await.unwrap();
    assert_eq!((response.output.as_str(), response.exit_code), ("", Some(137)));
    let response = backend.execute("sleep", Some(Duration::from_secs(1))).await.unwrap();
    assert_eq!(
        (response.output.as_str(), response.exit_code, response.truncated),
        ("", Some(-1), false)
    );

    let client = provider.client();
    let runner = ModalRunner::new(ModalSandbox::from_id(client, SANDBOX_ID).await.unwrap());
    assert_eq!(runner.id(), SANDBOX_ID);
    let transfer = runner.file_transfer().unwrap();
    let uploaded = transfer
        .upload(vec![
            ("/a/b.txt".into(), b"payload".to_vec()),
            ("rel.txt".into(), b"x".to_vec()),
            ("/ro/x".into(), b"x".to_vec()),
        ])
        .await
        .unwrap();
    assert_eq!(
        uploaded,
        [None, Some(FileOperationError::InvalidPath), Some(FileOperationError::PermissionDenied)]
    );
    assert_eq!(state.lock().unwrap().files["/a/b.txt"], b"payload");
    let downloaded = transfer
        .download(vec![
            "/a/b.txt".into(),
            "/missing".into(),
            "/dir".into(),
            "/secret".into(),
            "x".into(),
        ])
        .await
        .unwrap();
    assert_eq!(
        downloaded,
        [
            Ok(b"payload".to_vec()),
            Err(FileOperationError::FileNotFound),
            Err(FileOperationError::IsDirectory),
            Err(FileOperationError::PermissionDenied),
            Err(FileOperationError::InvalidPath),
        ]
    );
    // Other tool errors fail the whole call, as in Python.
    let error = transfer.download(vec!["/big".into()]).await.unwrap_err();
    assert!(
        error.to_string().contains("SandboxFilesystemFileTooLargeError: File too large: /big"),
        "{error}"
    );

    provider.delete(SANDBOX_ID).await.unwrap();
    assert_eq!(state.lock().unwrap().terminated, [SANDBOX_ID]);
}

#[tokio::test]
async fn reports_configuration_and_startup_errors() {
    let state = serve(State::default()).await;
    let error = ModalProvider::with_env(
        env(vec![("MODAL_TOKEN_ID", "ak".into())]),
        server_env(&state, vec![]),
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains(
        "The workspace Modal configuration is incomplete: MODAL_TOKEN_SECRET is not set. Set \
         MODAL_TOKEN_ID and MODAL_TOKEN_SECRET together, or unset both to fall back to default \
         Modal authentication."
    ));
    let error = ModalProvider::with_env(env(vec![]), server_env(&state, vec![])).await.unwrap_err();
    assert!(
        error.to_string().contains("AuthError: Token missing. Could not authenticate client."),
        "{error}"
    );

    // Without workspace tokens, the server's configuration is used.
    let server = server_env(
        &state,
        vec![("MODAL_TOKEN_ID", "sk".into()), ("MODAL_TOKEN_SECRET", "ss".into())],
    );
    let provider = ModalProvider::with_env(env(vec![]), server)
        .await
        .unwrap()
        .with_poll_interval(Duration::from_millis(1));
    assert_eq!(header(&calls(&state, "AppGetOrCreate")[0], "x-modal-token-id"), "sk");

    state.lock().unwrap().sandbox_result = Some(proto::GenericResult {
        status: generic_status::FAILURE,
        exitcode: 1,
        ..Default::default()
    });
    let error = provider.get_or_create(None, Duration::from_secs(180)).await.err().unwrap();
    assert!(error.to_string().contains("Modal sandbox terminated unexpectedly during startup"));

    {
        let mut state = state.lock().unwrap();
        state.sandbox_result = None;
        state.ready_failures = 10;
    }
    let error = provider.get_or_create(None, Duration::from_secs(4)).await.err().unwrap();
    assert!(
        error.to_string().ends_with("Modal sandbox failed to start within 4 seconds."),
        "{error}"
    );
    assert_eq!(state.lock().unwrap().terminated, [SANDBOX_ID]);
    // The image was built once for the client.
    assert_eq!(state.lock().unwrap().images.len(), 1);
}

#[tokio::test]
async fn reaches_v2_sandboxes_with_the_auth_token() {
    let state = serve(State { builder_version: "2024.10".into(), ..State::default() }).await;
    let provider = ModalProvider::with_env(tokens(), server_env(&state, vec![])).await.unwrap();
    let sandbox = ModalSandbox::from_id(provider.client(), "sb-v2").await.unwrap();
    assert!(sandbox.is_v2());
    let runner = ModalRunner::new(sandbox);
    let response = runner.execute("echo hi", None).await.unwrap();
    assert_eq!(response.exit_code, Some(3));
    let token = jwt(4_000_000_000);
    for method in ["SandboxWaitV2", "SandboxGetTaskIdV2", "SandboxGetCommandRouterAccess"] {
        let seen = calls(&state, method);
        assert_eq!(seen.len(), 1, "{method}");
        assert_eq!(header(&seen[0], "x-modal-auth-token"), token);
    }
    // The token was fetched once and reused.
    assert_eq!(calls(&state, "AuthTokenGet").len(), 1);
    provider.delete("sb-v2").await.unwrap();
    assert_eq!(calls(&state, "SandboxTerminateV2").len(), 1);
}

/// An HTTP `CONNECT` proxy that records the targets it tunnels to.
async fn connect_proxy() -> (String, Arc<Mutex<Vec<String>>>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let targets = Arc::new(Mutex::new(Vec::new()));
    let seen = targets.clone();
    tokio::spawn(async move {
        loop {
            let (mut client, _) = listener.accept().await.unwrap();
            let seen = seen.clone();
            tokio::spawn(async move {
                let mut head = Vec::new();
                while !head.ends_with(b"\r\n\r\n") {
                    head.push(client.read_u8().await.unwrap());
                }
                let head = String::from_utf8(head).unwrap();
                let target = head.split(' ').nth(1).unwrap().to_owned();
                assert!(head.starts_with("CONNECT "), "{head}");
                assert!(head.contains(&format!("\r\nHost: {target}\r\n")), "{head}");
                seen.lock().unwrap().push(target.clone());
                let mut upstream = tokio::net::TcpStream::connect(target).await.unwrap();
                client.write_all(b"HTTP/1.1 200 Connection established\r\n\r\n").await.unwrap();
                let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
            });
        }
    });
    (url, targets)
}

#[tokio::test]
async fn creates_v2_sandboxes_when_opted_in_and_goes_through_the_proxy() {
    let state = serve(State::default()).await;
    let address = state.lock().unwrap().address.clone();
    let (proxy, targets) = connect_proxy().await;
    let extra = vec![("MODAL_SANDBOX_V2", "1".to_owned()), ("HTTP_PROXY", proxy)];
    let provider = ModalProvider::with_env(tokens(), server_env(&state, extra))
        .await
        .unwrap()
        .with_poll_interval(Duration::from_millis(10));
    let backend = provider.get_or_create(None, Duration::from_secs(60)).await.unwrap();
    assert_eq!(backend.id(), "sb-v2-created");
    let response = backend.execute("echo hi", None).await.unwrap();
    assert_eq!(response.exit_code, Some(3));

    let token = jwt(4_000_000_000);
    let created = calls(&state, "SandboxCreateV2");
    assert_eq!(created.len(), 1);
    assert_eq!(header(&created[0], "x-modal-auth-token"), token);
    {
        let state = state.lock().unwrap();
        assert!(state.sandboxes.is_empty());
        let request = &state.sandboxes_v2[0];
        assert_eq!(request.app_id, "ap-1");
        let definition = request.definition.as_ref().unwrap();
        assert_eq!(definition.workdir.as_deref(), Some("/workspace"));
    }
    // The task and router access came with the sandbox.
    for method in
        ["SandboxGetTaskIdV2", "SandboxGetCommandRouterAccess", "TaskGetCommandRouterAccess"]
    {
        assert!(calls(&state, method).is_empty(), "{method}");
    }
    // Control plane and command router both went through the proxy.
    let targets = targets.lock().unwrap().clone();
    assert!(targets.len() >= 2, "{targets:?}");
    assert!(targets.iter().all(|t| *t == address), "{targets:?}");

    // `system-release-machine`, with the release of this system.
    let platform = header(&created[0], "x-modal-platform").to_owned();
    let parts: Vec<&str> = platform.split('-').collect();
    assert_eq!(parts.len(), 3, "{platform}");
    assert!(!parts[1].is_empty(), "{platform}");
}
