//! The worker-side command router, like
//! `modal._utils.task_command_router_client.TaskCommandRouterClient`: it
//! starts commands, streams their output and stdin, and waits for them,
//! authenticated with a JWT that is refreshed on `UNAUTHENTICATED`.

use std::time::{Duration, Instant};

use tokio::sync::Mutex;
use tonic::client::Grpc;
use tonic::codegen::http::uri::PathAndQuery;
use tonic::metadata::MetadataValue;
use tonic::transport::Channel;
use tonic::{Code, Request, Status};
use tonic_prost::ProstCodec;

use crate::client::{ModalClient, Retry, endpoint, jwt_exp, now, secs, with_retries};
use crate::error::{ModalError, ModalResult, from_status, is_retryable, plain};
use crate::proto;
use crate::transport::Tls;

/// Bytes per stdin message (`STREAMING_STDIN_CHUNK_SIZE`).
pub(crate) const STDIN_CHUNK_SIZE: usize = 256 * 1024;

/// A call's failure before conversion: a gRPC status, or a client-side
/// timeout (`asyncio.TimeoutError`).
enum CallError {
    Status(Status),
    Timeout,
}

impl CallError {
    fn convert(self) -> ModalError {
        match self {
            Self::Status(status) => from_status(&status),
            // `ConnectionError(str(asyncio.TimeoutError()))`.
            Self::Timeout => ModalError::new("ConnectionError", ""),
        }
    }
}

/// `fetch_command_router_access`: router URL and JWT of a V1 task.
pub(crate) async fn fetch_access(
    client: &ModalClient,
    task_id: &str,
) -> ModalResult<proto::CommandRouterAccessResponse> {
    client
        .unary(
            "/modal.client.ModalClient/TaskGetCommandRouterAccess",
            proto::TaskGetCommandRouterAccessRequest { task_id: task_id.to_owned() },
            Some(Retry::default()),
            vec![],
        )
        .await
}

/// `fetch_command_router_access_v2`: by sandbox when known, else by task.
pub(crate) async fn fetch_access_v2(
    client: &ModalClient,
    sandbox_id: Option<&str>,
    task_id: &str,
) -> ModalResult<proto::CommandRouterAccessResponse> {
    let target = match sandbox_id {
        Some(id) => proto::RouterTarget::SandboxId(id.to_owned()),
        None => proto::RouterTarget::TaskId(task_id.to_owned()),
    };
    let metadata = client.auth_metadata().await?;
    client
        .unary(
            "/modal.client.ModalClient/SandboxGetCommandRouterAccess",
            proto::SandboxGetCommandRouterAccessRequest { target: Some(target) },
            Some(Retry::default()),
            metadata,
        )
        .await
}

/// A connected command router of one task.
pub(crate) struct CommandRouter {
    client: ModalClient,
    channel: Channel,
    task_id: String,
    sandbox_id: Option<String>,
    server_url: String,
    jwt: std::sync::Mutex<(String, Option<f64>)>,
    refresh: Mutex<()>,
}

impl CommandRouter {
    /// `TaskCommandRouterClient._connect`: plain `http` only when the API is
    /// on this machine (tests), with the long retry budget of
    /// `_connect_channel`.
    pub(crate) async fn connect(
        client: &ModalClient,
        task_id: &str,
        url: &str,
        jwt: &str,
        sandbox_id: Option<&str>,
    ) -> ModalResult<Self> {
        let scheme = url.split_once("://").map_or("", |(scheme, _)| scheme);
        let allowed = scheme == "https" || (scheme == "http" && client.is_localhost());
        if !allowed {
            return Err(plain("ValueError", format!("Task router URL must be https, got: {url}")));
        }
        let tls = if scheme == "https" && client.is_localhost() {
            // Local end-to-end testing.
            tracing::warn!(
                "Using insecure TLS for task command router because server client points to localhost"
            );
            Tls::Insecure
        } else {
            Tls::System
        };
        let (endpoint, connector, _) = endpoint(client.config(), url, tls)?;
        let channel = with_retries(34, 1.0, 10.0, 10.0, 310.0, || {
            let endpoint = endpoint.clone();
            let connector = connector.clone();
            async move {
                endpoint
                    .connect_with_connector(connector)
                    .await
                    .map_err(|e| ModalError::new("OSError", e.to_string()))
            }
        })
        .await?;
        Ok(Self {
            client: client.clone(),
            channel,
            task_id: task_id.to_owned(),
            sandbox_id: sandbox_id.map(str::to_owned),
            server_url: url.to_owned(),
            jwt: std::sync::Mutex::new((jwt.to_owned(), jwt_exp(jwt))),
            refresh: Mutex::new(()),
        })
    }

    fn is_v2(&self) -> bool {
        self.sandbox_id.is_some()
            || (self.task_id.starts_with("ta-") && self.task_id.ends_with('V'))
    }

    fn jwt(&self) -> String {
        self.jwt.lock().map(|jwt| jwt.0.clone()).unwrap_or_default()
    }

    fn authorized<T>(&self, message: T) -> Request<T> {
        let mut request = Request::new(message);
        if let Ok(value) = MetadataValue::try_from(format!("Bearer {}", self.jwt())) {
            request.metadata_mut().insert("authorization", value);
        }
        request
    }

    /// `_refresh_jwt`: a new JWT, unless another call just got one.
    async fn refresh_jwt(&self) -> ModalResult<()> {
        let _guard = self.refresh.lock().await;
        let exp = self.jwt.lock().map(|jwt| jwt.1).unwrap_or(None);
        if exp.is_some_and(|exp| exp - now() > 30.0) {
            tracing::debug!(task = %self.task_id, "skipping JWT refresh");
            return Ok(());
        }
        let access = if self.is_v2() {
            fetch_access_v2(&self.client, self.sandbox_id.as_deref(), &self.task_id).await?
        } else {
            fetch_access(&self.client, &self.task_id).await?
        };
        if access.url != self.server_url {
            tracing::warn!("Task router URL changed during session");
        }
        if let Ok(mut jwt) = self.jwt.lock() {
            *jwt = (access.jwt.clone(), jwt_exp(&access.jwt));
        }
        Ok(())
    }

    async fn unary_once<Req, Resp>(
        &self,
        method: &'static str,
        message: Req,
        timeout: Option<Duration>,
    ) -> Result<Resp, CallError>
    where
        Req: prost::Message + 'static,
        Resp: prost::Message + Default + 'static,
    {
        let mut grpc = Grpc::new(self.channel.clone());
        let request = self.authorized(message);
        let future = async {
            grpc.ready().await.map_err(|e| Status::unavailable(e.to_string()))?;
            grpc.unary(
                request,
                PathAndQuery::from_static(method),
                ProstCodec::<Req, Resp>::default(),
            )
            .await
        };
        let result = match timeout {
            Some(limit) => {
                tokio::time::timeout(limit, future).await.map_err(|_| CallError::Timeout)?
            }
            None => future.await,
        };
        result.map(tonic::Response::into_inner).map_err(CallError::Status)
    }

    /// `_call_with_auth_retry`: once more with a new JWT on
    /// `UNAUTHENTICATED`.
    async fn with_auth<Req, Resp>(
        &self,
        method: &'static str,
        message: &Req,
        timeout: Option<Duration>,
    ) -> Result<Resp, CallError>
    where
        Req: prost::Message + Clone + 'static,
        Resp: prost::Message + Default + 'static,
    {
        match self.unary_once(method, message.clone(), timeout).await {
            Err(CallError::Status(status)) if status.code() == Code::Unauthenticated => {
                if let Err(error) = self.refresh_jwt().await {
                    tracing::debug!(%error, "JWT refresh failed");
                    return Err(CallError::Status(Status::new(
                        Code::Unauthenticated,
                        error.message,
                    )));
                }
                self.unary_once(method, message.clone(), timeout).await
            }
            other => other,
        }
    }

    /// `call_with_retries_on_transient_errors` around `_call_with_auth_retry`.
    async fn call<Req, Resp>(
        &self,
        method: &'static str,
        message: Req,
        policy: TransientRetry,
    ) -> Result<Resp, CallError>
    where
        Req: prost::Message + Clone + 'static,
        Resp: prost::Message + Default + 'static,
    {
        let mut delay = policy.base_delay;
        let mut retries: u32 = 0;
        loop {
            let error = match self.with_auth(method, &message, policy.call_timeout).await {
                Ok(response) => return Ok(response),
                Err(error) => error,
            };
            let can_retry = policy.max_retries.is_none_or(|max| retries < max);
            match &error {
                CallError::Status(status) if !is_retryable(status.code()) || !can_retry => {
                    return Err(error);
                }
                CallError::Timeout if !can_retry => return Err(error),
                _ => {}
            }
            tracing::debug!(method, delay, "retrying router call");
            tokio::time::sleep(secs(delay)).await;
            delay *= policy.delay_factor;
            retries += 1;
        }
    }

    /// `exec_start`.
    pub(crate) async fn exec_start(&self, request: proto::TaskExecStartRequest) -> ModalResult<()> {
        let _: proto::TaskExecStartResponse = self
            .call(
                "/modal.task_command_router.TaskCommandRouter/TaskExecStart",
                request,
                TransientRetry::default(),
            )
            .await
            .map_err(CallError::convert)?;
        Ok(())
    }

    /// `exec_wait`: the exit status, waiting 60 seconds per call and retrying
    /// every second until the command exits or `deadline` passes
    /// (`ExecTimeoutError`).
    pub(crate) async fn exec_wait(
        &self,
        exec_id: &str,
        deadline: Option<Instant>,
    ) -> ModalResult<proto::TaskExecExit> {
        self.exit_call(
            "TaskExecWait",
            "waiting",
            exec_id,
            deadline,
            TransientRetry {
                base_delay: 1.0,
                delay_factor: 1.0,
                max_retries: None,
                call_timeout: Some(Duration::from_secs(60)),
            },
        )
        .await
    }

    /// `exec_poll`: the exit status if the command has finished.
    pub(crate) async fn exec_poll(
        &self,
        exec_id: &str,
        deadline: Option<Instant>,
    ) -> ModalResult<proto::TaskExecExit> {
        self.exit_call("TaskExecPoll", "polling", exec_id, deadline, TransientRetry::default())
            .await
    }

    async fn exit_call(
        &self,
        rpc: &'static str,
        verb: &str,
        exec_id: &str,
        deadline: Option<Instant>,
        policy: TransientRetry,
    ) -> ModalResult<proto::TaskExecExit> {
        let timed_out = || {
            ModalError::new(
                "ExecTimeoutError",
                format!("Deadline exceeded while {verb} for exec {exec_id}"),
            )
        };
        let remaining = match deadline {
            Some(deadline) => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(timed_out());
                }
                Some(remaining)
            }
            None => None,
        };
        let method = if rpc == "TaskExecWait" {
            "/modal.task_command_router.TaskCommandRouter/TaskExecWait"
        } else {
            "/modal.task_command_router.TaskCommandRouter/TaskExecPoll"
        };
        let request =
            proto::TaskExecRef { task_id: self.task_id.clone(), exec_id: exec_id.to_owned() };
        let call = self.call::<_, proto::TaskExecExit>(method, request, policy);
        let result = match remaining {
            Some(limit) => tokio::time::timeout(limit, call).await.map_err(|_| timed_out())?,
            None => call.await,
        };
        result.map_err(CallError::convert)
    }

    /// `exec_stdin_status`.
    async fn exec_stdin_status(&self, exec_id: &str) -> ModalResult<proto::StdinStatusResponse> {
        self.call(
            "/modal.task_command_router.TaskCommandRouter/TaskExecStdinStatus",
            proto::TaskExecRef { task_id: self.task_id.clone(), exec_id: exec_id.to_owned() },
            TransientRetry::default(),
        )
        .await
        .map_err(CallError::convert)
    }

    /// All output of one stream of a command, like reading
    /// `_stdio_stream_from_sandbox_exec_command_router` to the end: transient
    /// failures resume from the offset reached, and a passed `deadline` ends
    /// the output early without an error.
    pub(crate) async fn read_stdio(
        &self,
        exec_id: &str,
        file_descriptor: i32,
        deadline: Option<Instant>,
    ) -> ModalResult<Vec<u8>> {
        let mut output = Vec::new();
        match self.stream_stdio(exec_id, file_descriptor, deadline, &mut output).await {
            Ok(()) => Ok(output),
            Err(error) if error.kind == "ExecTimeoutError" => {
                tracing::debug!(exec = exec_id, "Deadline exceeded while streaming stdio");
                Ok(output)
            }
            Err(error) => Err(error),
        }
    }

    /// `_stream_stdio_with_retries` for exec output.
    async fn stream_stdio(
        &self,
        exec_id: &str,
        file_descriptor: i32,
        deadline: Option<Instant>,
        output: &mut Vec<u8>,
    ) -> ModalResult<()> {
        const BASE_DELAY: f64 = 0.01;
        let mut delay = BASE_DELAY;
        let mut retries_left: u32 = 10;
        let mut did_auth_retry = false;
        loop {
            let remaining = deadline.map(|d| d.saturating_duration_since(Instant::now()));
            let request = proto::TaskExecStdioReadRequest {
                task_id: self.task_id.clone(),
                exec_id: exec_id.to_owned(),
                offset: output.len() as u64,
                file_descriptor,
            };
            let attempt = async {
                let mut grpc = Grpc::new(self.channel.clone());
                grpc.ready().await.map_err(|e| Status::unavailable(e.to_string()))?;
                let path = PathAndQuery::from_static(
                    "/modal.task_command_router.TaskCommandRouter/TaskExecStdioRead",
                );
                let codec = ProstCodec::<
                    proto::TaskExecStdioReadRequest,
                    proto::TaskExecStdioReadResponse,
                >::default();
                let mut stream = grpc
                    .server_streaming(self.authorized(request), path, codec)
                    .await?
                    .into_inner();
                while let Some(item) = stream.message().await? {
                    if item.data.is_empty() {
                        return Ok(Err(plain(
                            "ValueError",
                            "Received empty message streaming stdio from sandbox.",
                        )));
                    }
                    did_auth_retry = false;
                    delay = BASE_DELAY;
                    output.extend_from_slice(&item.data);
                }
                Ok::<_, Status>(Ok(()))
            };
            let result = match remaining {
                Some(limit) => match tokio::time::timeout(limit, attempt).await {
                    Ok(result) => result.map_err(CallError::Status),
                    Err(_) => Err(CallError::Timeout),
                },
                None => attempt.await.map_err(CallError::Status),
            };
            let error = match result {
                Ok(done) => return done,
                Err(error) => error,
            };
            if let CallError::Status(status) = &error
                && status.code() == Code::Unauthenticated
                && !did_auth_retry
            {
                self.refresh_jwt().await?;
                did_auth_retry = true;
                continue;
            }
            let retry = match &error {
                CallError::Status(status) => retries_left > 0 && is_retryable(status.code()),
                CallError::Timeout => retries_left > 0,
            };
            if !retry {
                return Err(error.convert());
            }
            if deadline
                .is_some_and(|d| d.saturating_duration_since(Instant::now()).as_secs_f64() <= delay)
            {
                return Err(ModalError::new(
                    "ExecTimeoutError",
                    format!("Deadline exceeded while streaming stdio for exec {exec_id}"),
                ));
            }
            tokio::time::sleep(secs(delay)).await;
            delay *= 2.0;
            retries_left -= 1;
        }
    }

    /// `exec_stdin_write_stream`: sends `data` to the command's stdin and
    /// closes it, resuming from the offset the router reports after a
    /// transient failure (up to 9 times). Returns the bytes sent.
    pub(crate) async fn write_stdin(&self, exec_id: &str, data: &[u8]) -> ModalResult<usize> {
        let mut offset: usize = 0;
        let mut attempt = 0;
        loop {
            let error = match self.write_stdin_once(exec_id, offset, data).await {
                Ok(()) => return Ok(data.len()),
                Err(error) => error,
            };
            let resumable = matches!(
                error.kind,
                "AuthError" | "InternalError" | "ServiceError" | "ConnectionError" | "OSError"
            );
            if !resumable {
                return Err(error);
            }
            attempt += 1;
            if attempt > 9 {
                return Err(error);
            }
            let status = self.exec_stdin_status(exec_id).await?;
            if status.closed {
                // The whole source was read into the stream before it broke.
                if status.num_bytes_written == data.len() as u64 {
                    tracing::debug!("exec_stdin_write_stream completed but response was lost");
                    return Ok(data.len());
                }
                return Err(error);
            }
            offset =
                usize::try_from(status.num_bytes_written).unwrap_or(usize::MAX).min(data.len());
            tracing::debug!(offset, "exec_stdin_write_stream resuming");
        }
    }

    /// `_exec_stdin_write_stream`: Start, the data in chunks, then End.
    async fn write_stdin_once(&self, exec_id: &str, offset: usize, data: &[u8]) -> ModalResult<()> {
        let mut messages = vec![proto::StdinWriteStreamRequest {
            payload: Some(proto::StdinPayload::Start(proto::StdinWriteStreamStart {
                task_id: self.task_id.clone(),
                exec_id: exec_id.to_owned(),
                offset: offset as u64,
            })),
        }];
        messages.extend(data[offset..].chunks(STDIN_CHUNK_SIZE).map(|chunk| {
            proto::StdinWriteStreamRequest {
                payload: Some(proto::StdinPayload::Data(chunk.to_vec())),
            }
        }));
        messages.push(proto::StdinWriteStreamRequest {
            payload: Some(proto::StdinPayload::End(proto::StdinWriteStreamEnd {})),
        });
        let mut grpc = Grpc::new(self.channel.clone());
        grpc.ready().await.map_err(|e| from_status(&Status::unavailable(e.to_string())))?;
        let path = PathAndQuery::from_static(
            "/modal.task_command_router.TaskCommandRouter/TaskExecStdinWriteStream",
        );
        let codec =
            ProstCodec::<proto::StdinWriteStreamRequest, proto::StdinWriteStreamResponse>::default(
            );
        grpc.client_streaming(self.authorized(tokio_stream::iter(messages)), path, codec)
            .await
            .map(drop)
            .map_err(|status| from_status(&status))
    }
}

/// Parameters of `call_with_retries_on_transient_errors`.
#[derive(Clone, Copy)]
struct TransientRetry {
    base_delay: f64,
    delay_factor: f64,
    max_retries: Option<u32>,
    call_timeout: Option<Duration>,
}

impl Default for TransientRetry {
    fn default() -> Self {
        Self { base_delay: 0.01, delay_factor: 2.0, max_retries: Some(10), call_timeout: None }
    }
}
