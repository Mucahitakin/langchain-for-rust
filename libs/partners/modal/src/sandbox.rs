//! One Modal sandbox (`modal.Sandbox` with its `filesystem` and the
//! `ContainerProcess` of `exec`), and [`ModalRunner`], the port of
//! `ModalSandbox` of Python's `langchain-modal`.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::Result;
use tokio::sync::OnceCell;

use crate::client::{ModalClient, Retry};
use crate::error::{ModalError, ModalResult, plain};
use crate::image::default_image;
use crate::proto::{self, generic_status};
use crate::router::{CommandRouter, fetch_access, fetch_access_v2};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on a Modal
/// sandbox. Make one with [`ModalRunner::into_backend`] or
/// [`ModalProvider::get_or_create`](crate::ModalProvider::get_or_create).
pub type ModalBackend = BaseSandbox<ModalRunner>;

/// Default time limit of a command: 30 minutes (`ModalSandbox._default_timeout`).
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The file tool every Modal sandbox has (`_SANDBOX_FS_TOOLS_PATH`).
pub const FS_TOOLS_PATH: &str = "/__modal/.bin/modal-sandbox-fs-tools";

const V1_ID_ALPHABET: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

/// `_is_v1_sandbox_id`: `sb-` and 22 letters or digits. Other ids are V2.
pub fn is_v1_sandbox_id(sandbox_id: &str) -> bool {
    sandbox_id.strip_prefix("sb-").is_some_and(|suffix| {
        suffix.chars().count() == 22 && suffix.chars().all(|c| V1_ID_ALPHABET.contains(c))
    })
}

/// `_result_returncode`.
fn result_returncode(result: Option<&proto::GenericResult>) -> Option<i32> {
    let result = result.filter(|r| r.status != generic_status::UNSPECIFIED)?;
    Some(match result.status {
        generic_status::TIMEOUT => 124,
        generic_status::TERMINATED => 137,
        _ => result.exitcode,
    })
}

/// Options of `Sandbox.create` this crate sets.
#[derive(Clone, Debug)]
pub struct CreateOptions {
    /// Working directory of the sandbox and its commands.
    pub workdir: Option<String>,
    /// Lifetime in seconds (300 by default, as in Python).
    pub timeout_secs: u32,
}

impl Default for CreateOptions {
    fn default() -> Self {
        Self { workdir: None, timeout_secs: 300 }
    }
}

struct SandboxInner {
    client: ModalClient,
    id: String,
    is_v2: bool,
    result: Mutex<Option<proto::GenericResult>>,
    task_id: Mutex<Option<String>>,
    /// Router access returned by `SandboxCreateV2`, used once.
    seeded_access: Mutex<Option<proto::CommandRouterAccessResponse>>,
    router: OnceCell<Arc<CommandRouter>>,
}

/// A handle on a sandbox, like `modal.Sandbox`.
#[derive(Clone)]
pub struct ModalSandbox {
    inner: Arc<SandboxInner>,
}

impl fmt::Debug for ModalSandbox {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalSandbox").field("id", &self.inner.id).finish_non_exhaustive()
    }
}

impl ModalSandbox {
    fn hydrated(client: &ModalClient, id: String, result: Option<proto::GenericResult>) -> Self {
        let is_v2 = !is_v1_sandbox_id(&id);
        Self {
            inner: Arc::new(SandboxInner {
                client: client.clone(),
                id,
                is_v2,
                result: Mutex::new(result.filter(|r| r.status != generic_status::UNSPECIFIED)),
                task_id: Mutex::new(None),
                seeded_access: Mutex::new(None),
                router: OnceCell::new(),
            }),
        }
    }

    /// `Sandbox.create(app=..., ...)` with the default image
    /// (`Image.debian_slim()`), built first when needed.
    pub async fn create(
        client: &ModalClient,
        app_id: &str,
        options: CreateOptions,
    ) -> ModalResult<Self> {
        if let Some(workdir) = &options.workdir
            && !workdir.starts_with('/')
        {
            return Err(ModalError::new(
                "InvalidError",
                format!("workdir must be an absolute path, got: {workdir}"),
            ));
        }
        let image_id = default_image(client, app_id).await?;
        let config = client.config();
        let definition = proto::SandboxDefinition {
            entrypoint_args: Vec::new(),
            mount_ids: Vec::new(),
            image_id,
            secret_ids: Vec::new(),
            resources: Some(proto::Resources {
                gpu_config: Some(proto::GpuConfig::default()),
                ..proto::Resources::default()
            }),
            timeout_secs: options.timeout_secs,
            workdir: options.workdir,
            runtime_debug: config.flag("function_runtime_debug"),
            open_ports: Some(proto::PortSpecs::default()),
            network_access: Some(proto::NetworkAccess {
                network_access_type: proto::NETWORK_ACCESS_OPEN,
                ..proto::NetworkAccess::default()
            }),
            enable_snapshot: false,
            cloud_provider_str: String::new(),
            runtime: config.get("function_runtime"),
            verbose: false,
            name: None,
            idle_timeout_secs: None,
            worker_id: config.get("worker_id").unwrap_or_default(),
            custom_domain: String::new(),
            include_oidc_identity_token: false,
            inbound_cidr_allowlist: Vec::new(),
        };
        // The V2 backend when opted in; GPUs, network file systems and PTYs,
        // which it lacks, are never requested here.
        if config.optional_flag("sandbox_v2") == Some(true) {
            return Self::create_v2(client, app_id, definition).await;
        }
        let request = proto::SandboxCreateRequest {
            app_id: app_id.to_owned(),
            definition: Some(definition),
            environment_name: String::new(),
            tags: Vec::new(),
        };
        let response: proto::SandboxCreateResponse = client
            .unary(
                "/modal.client.ModalClient/SandboxCreate",
                request,
                Some(Retry::default()),
                vec![],
            )
            .await?;
        let result = response.metadata.and_then(|m| m.result);
        Ok(Self::hydrated(client, response.sandbox_id, result))
    }

    /// `Sandbox._experimental_create`: `SandboxCreateV2` with the auth
    /// token, keeping the task and router access it returns.
    async fn create_v2(
        client: &ModalClient,
        app_id: &str,
        definition: proto::SandboxDefinition,
    ) -> ModalResult<Self> {
        let request = proto::SandboxCreateV2Request {
            app_id: app_id.to_owned(),
            definition: Some(definition),
            tags: Vec::new(),
        };
        let metadata = client.auth_metadata().await?;
        let response: proto::SandboxCreateV2Response = client
            .unary(
                "/modal.client.ModalClient/SandboxCreateV2",
                request,
                Some(Retry::default()),
                metadata,
            )
            .await?;
        let result = response.metadata.and_then(|m| m.result);
        let mut sandbox = Self::hydrated(client, response.sandbox_id, result);
        if let Some(inner) = Arc::get_mut(&mut sandbox.inner) {
            inner.is_v2 = true;
            if !response.task_id.is_empty() {
                inner.task_id = Mutex::new(Some(response.task_id));
            }
            inner.seeded_access = Mutex::new(response.command_router_access);
        }
        Ok(sandbox)
    }

    /// `Sandbox.from_id`: attaches to a sandbox and reads its result.
    pub async fn from_id(client: &ModalClient, sandbox_id: &str) -> ModalResult<Self> {
        let sandbox = Self::hydrated(client, sandbox_id.to_owned(), None);
        sandbox.poll().await?;
        Ok(sandbox)
    }

    /// The sandbox id (`object_id`).
    pub fn id(&self) -> &str {
        &self.inner.id
    }

    /// Whether this is a V2 sandbox.
    pub fn is_v2(&self) -> bool {
        self.inner.is_v2
    }

    fn client(&self) -> &ModalClient {
        &self.inner.client
    }

    /// The `x-modal-auth-token` of V2 calls.
    async fn v2_metadata(&self) -> ModalResult<Vec<(String, String)>> {
        if self.inner.is_v2 { self.client().auth_metadata().await } else { Ok(Vec::new()) }
    }

    fn method(&self, v1: &'static str, v2: &'static str) -> &'static str {
        if self.inner.is_v2 { v2 } else { v1 }
    }

    /// `Sandbox.poll`: `None` while running, else the exit code.
    pub async fn poll(&self) -> ModalResult<Option<i32>> {
        let request = proto::SandboxWaitRequest { sandbox_id: self.inner.id.clone(), timeout: 0.0 };
        let metadata = self.v2_metadata().await?;
        let method = self.method(
            "/modal.client.ModalClient/SandboxWait",
            "/modal.client.ModalClient/SandboxWaitV2",
        );
        let response: proto::SandboxWaitResponse =
            self.client().unary(method, request, Some(Retry::default()), metadata).await?;
        let mut result =
            self.inner.result.lock().map_err(|_| plain("RuntimeError", "lock poisoned"))?;
        if let Some(r) = response.result.filter(|r| r.status != generic_status::UNSPECIFIED) {
            *result = Some(r);
        }
        Ok(result_returncode(result.as_ref()))
    }

    /// `Sandbox.returncode`.
    pub fn returncode(&self) -> Option<i32> {
        self.inner.result.lock().ok().and_then(|r| result_returncode(r.as_ref()))
    }

    /// `Sandbox.terminate()`.
    pub async fn terminate(&self) -> ModalResult<()> {
        let request = proto::SandboxTerminateRequest { sandbox_id: self.inner.id.clone() };
        let metadata = self.v2_metadata().await?;
        let method = self.method(
            "/modal.client.ModalClient/SandboxTerminate",
            "/modal.client.ModalClient/SandboxTerminateV2",
        );
        let _: proto::SandboxTerminateResponse =
            self.client().unary(method, request, Some(Retry::default()), metadata).await?;
        Ok(())
    }

    /// `_get_task_id`: waits (polling every half second) until the sandbox
    /// is scheduled.
    async fn task_id(&self, raise_if_task_complete: bool) -> ModalResult<String> {
        loop {
            if let Some(id) = self.inner.task_id.lock().ok().and_then(|t| t.clone()) {
                return Ok(id);
            }
            let request = proto::SandboxGetTaskIdRequest {
                sandbox_id: self.inner.id.clone(),
                ..proto::SandboxGetTaskIdRequest::default()
            };
            let metadata = self.v2_metadata().await?;
            let method = self.method(
                "/modal.client.ModalClient/SandboxGetTaskId",
                "/modal.client.ModalClient/SandboxGetTaskIdV2",
            );
            let response: proto::SandboxGetTaskIdResponse =
                self.client().unary(method, request, Some(Retry::default()), metadata).await?;
            let task_id = response.task_id.unwrap_or_default();
            if task_id.is_empty() {
                if raise_if_task_complete && let Some(result) = response.task_result {
                    let message = if result.exception.is_empty() {
                        "Sandbox already finished".to_owned()
                    } else {
                        result.exception
                    };
                    return Err(ModalError::new("ConflictError", message));
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }
            if let Ok(mut slot) = self.inner.task_id.lock() {
                *slot = Some(task_id.clone());
            }
            return Ok(task_id);
        }
    }

    /// `_get_command_router_client`.
    async fn router(&self, task_id: &str) -> ModalResult<Arc<CommandRouter>> {
        self.inner
            .router
            .get_or_try_init(|| async {
                let connected = async {
                    let client = self.client();
                    if self.inner.is_v2 {
                        // The seeded access is consumed, so a failed connect
                        // falls back to the authoritative RPC on retry.
                        let seeded =
                            self.inner.seeded_access.lock().ok().and_then(|mut a| a.take());
                        let access = match seeded {
                            Some(access) => access,
                            None => fetch_access_v2(client, Some(&self.inner.id), task_id).await?,
                        };
                        CommandRouter::connect(
                            client,
                            task_id,
                            &access.url,
                            &access.jwt,
                            Some(&self.inner.id),
                        )
                        .await
                    } else {
                        let access = fetch_access(client, task_id).await?;
                        CommandRouter::connect(client, task_id, &access.url, &access.jwt, None)
                            .await
                    }
                }
                .await;
                match connected {
                    Ok(router) => Ok(Arc::new(router)),
                    Err(error) if error.kind == "ConflictError" => {
                        Err(ModalError { kind: "NotFoundError", ..error })
                    }
                    Err(error) => Err(error),
                }
            })
            .await
            .cloned()
    }

    /// `Sandbox.exec(*args, timeout=...)`: starts a command. `timeout` is in
    /// seconds; `Some(0)` and `None` mean no limit.
    pub async fn exec(&self, args: &[&str], timeout: Option<u32>) -> ModalResult<ContainerProcess> {
        let task_id = self.task_id(true).await?;
        let router = self.router(&task_id).await?;
        let exec_id = uuid::Uuid::new_v4().to_string();
        let request = proto::TaskExecStartRequest {
            task_id: task_id.clone(),
            exec_id: exec_id.clone(),
            command_args: args.iter().map(|a| (*a).to_owned()).collect(),
            stdout_config: proto::STDOUT_CONFIG_PIPE,
            stderr_config: proto::STDERR_CONFIG_PIPE,
            timeout_secs: timeout,
            workdir: None,
            secret_ids: Vec::new(),
            runtime_debug: self.client().config().flag("function_runtime_debug"),
            container_id: String::new(),
            env: HashMap::new(),
        };
        router.exec_start(request).await?;
        let deadline =
            timeout.filter(|t| *t > 0).map(|t| Instant::now() + Duration::from_secs(u64::from(t)));
        Ok(ContainerProcess { router, exec_id, deadline, returncode: None })
    }

    /// `Sandbox.filesystem.read_bytes`.
    pub async fn read_bytes(&self, remote_path: &str) -> ModalResult<Vec<u8>> {
        validate_absolute(remote_path, "read_bytes")?;
        let command = fs_command("ReadFile", remote_path);
        let (stdout, stderr, returncode) = translate_exec_errors(async {
            let process = self.exec(&[FS_TOOLS_PATH, &command], None).await?;
            let (stdout, stderr, returncode) = tokio::join!(
                process.read_stdout(),
                process.read_stderr(),
                process.router.exec_wait(&process.exec_id, None)
            );
            Ok((stdout?, stderr?, exit_code(returncode?)?))
        })
        .await?;
        if returncode != 0 {
            return Err(fs_error(FsOp::Read, returncode, &stderr, remote_path));
        }
        Ok(stdout)
    }

    /// `Sandbox.filesystem.write_bytes`: the parent directories are created.
    pub async fn write_bytes(&self, data: &[u8], remote_path: &str) -> ModalResult<()> {
        validate_absolute(remote_path, "write_bytes")?;
        let command = fs_command("WriteFile", remote_path);
        let (stderr, returncode) = translate_exec_errors(async {
            let mut process = self.exec(&[FS_TOOLS_PATH, &command], None).await?;
            if let Err(error) = process.router.write_stdin(&process.exec_id, data).await {
                // The tool exits early on errors and the worker reports the
                // dropped stdin as a conflict.
                if !error.is("ConflictError") || process.poll().await?.is_none() {
                    return Err(error);
                }
            }
            let (stderr, returncode) = tokio::join!(
                process.read_stderr(),
                process.router.exec_wait(&process.exec_id, None)
            );
            Ok((stderr?, exit_code(returncode?)?))
        })
        .await?;
        if returncode != 0 {
            return Err(fs_error(FsOp::Write, returncode, &stderr, remote_path));
        }
        Ok(())
    }
}

/// A command started with [`ModalSandbox::exec`], like `ContainerProcess`.
pub struct ContainerProcess {
    router: Arc<CommandRouter>,
    exec_id: String,
    deadline: Option<Instant>,
    returncode: Option<i32>,
}

impl fmt::Debug for ContainerProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ContainerProcess(process_id={:?})", self.exec_id)
    }
}

/// The exit code of an exit status: the code, or 128 plus the signal.
fn exit_code(exit: proto::TaskExecExit) -> ModalResult<i32> {
    match exit.exit_status {
        Some(proto::ExitStatus::Code(code)) => Ok(code),
        Some(proto::ExitStatus::Signal(signal)) => Ok(128 + signal),
        None => Err(ModalError::new("InvalidError", "Unexpected exit status")),
    }
}

impl ContainerProcess {
    /// `wait()`: the exit code, or -1 when the time limit passed first.
    pub async fn wait(&mut self) -> ModalResult<i32> {
        if let Some(code) = self.returncode {
            return Ok(code);
        }
        let code = match self.router.exec_wait(&self.exec_id, self.deadline).await {
            Ok(exit) => match exit_code(exit) {
                Ok(code) => code,
                Err(error) => {
                    self.returncode = Some(-1);
                    return Err(error);
                }
            },
            Err(error) if error.kind == "ExecTimeoutError" => {
                tracing::debug!(exec = %self.exec_id, "did not complete within deadline");
                -1
            }
            Err(error) => return Err(error),
        };
        self.returncode = Some(code);
        Ok(code)
    }

    /// `poll()`: `None` while running.
    pub async fn poll(&mut self) -> ModalResult<Option<i32>> {
        if let Some(code) = self.returncode {
            return Ok(Some(code));
        }
        match self.router.exec_poll(&self.exec_id, self.deadline).await {
            Ok(exit) if exit.exit_status.is_none() => Ok(None),
            Ok(exit) => {
                let code = exit_code(exit)?;
                self.returncode = Some(code);
                Ok(Some(code))
            }
            Err(error) if error.kind == "ExecTimeoutError" => {
                self.returncode = Some(-1);
                Ok(Some(-1))
            }
            Err(error) => {
                tracing::warn!(
                    "ContainerProcess poll for {} failed: {}",
                    self.exec_id,
                    error.message
                );
                Err(error)
            }
        }
    }

    /// All of stdout (`stdout.read()` with `text=False`).
    pub async fn read_stdout(&self) -> ModalResult<Vec<u8>> {
        self.router.read_stdio(&self.exec_id, proto::FD_STDOUT, self.deadline).await
    }

    /// All of stderr.
    pub async fn read_stderr(&self) -> ModalResult<Vec<u8>> {
        self.router.read_stdio(&self.exec_id, proto::FD_STDERR, self.deadline).await
    }
}

/// Strict UTF-8 decoding of a text stream, as Python's incremental decoder.
fn decode(bytes: Vec<u8>) -> ModalResult<String> {
    String::from_utf8(bytes).map_err(|error| {
        let utf8 = error.utf8_error();
        let position = utf8.valid_up_to();
        let byte = error.as_bytes().get(position).copied().unwrap_or_default();
        let reason = if utf8.error_len().is_some() {
            "invalid start byte"
        } else {
            "unexpected end of data"
        };
        plain(
            "UnicodeDecodeError",
            format!(
                "'utf-8' codec can't decode byte 0x{byte:02x} in position {position}: {reason}"
            ),
        )
    })
}

/// `json.dumps` of a string, as Python writes it (ASCII only).
fn py_json_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7f => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// The JSON command of the file tool, like `make_read_file_command`.
pub(crate) fn fs_command(operation: &str, path: &str) -> String {
    format!("{{\"{operation}\": {{\"path\": {}}}}}", py_json_string(path))
}

fn validate_absolute(path: &str, operation: &str) -> ModalResult<()> {
    if path.starts_with('/') {
        Ok(())
    } else {
        Err(ModalError::new(
            "InvalidError",
            format!(
                "Sandbox.filesystem.{operation}() currently only supports absolute remote_path values"
            ),
        ))
    }
}

/// `translate_exec_errors`: errors of the sandbox's control plane become
/// "unavailable", other Modal errors a generic one.
async fn translate_exec_errors<T>(
    work: impl std::future::Future<Output = ModalResult<T>>,
) -> ModalResult<T> {
    work.await.map_err(|error| {
        if matches!(error.kind, "NotFoundError" | "ServiceError" | "ConnectionError") {
            tracing::debug!(%error, "Sandbox filesystem control-plane error");
            ModalError::new(
                "NotFoundError",
                "The Sandbox is unavailable. This Sandbox may have already shut down.",
            )
        } else if error.is_modal() {
            tracing::debug!(%error, "Unexpected sandbox filesystem exec error");
            let suffix = match support_code(&error.message) {
                Some(code) => format!("please contact support@modal.com (Error code: {code})"),
                None => "please contact support@modal.com".to_owned(),
            };
            ModalError::new(
                "SandboxFilesystemError",
                format!("An unexpected error occurred, {suffix}"),
            )
        } else {
            error
        }
    })
}

/// `Error code: XXXXXXXX` in a message.
fn support_code(message: &str) -> Option<String> {
    let (_, rest) = message.split_once("Error code:")?;
    let code: String = rest.trim_start().chars().take(8).collect();
    (code.len() == 8 && code.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()))
        .then_some(code)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FsOp {
    Read,
    Write,
}

/// `raise_read_file_error` and `raise_write_file_error`: the JSON error the
/// tool prints on stderr, else the exit code.
fn fs_error(op: FsOp, returncode: i32, stderr: &[u8], path: &str) -> ModalError {
    let text = String::from_utf8_lossy(stderr).trim().to_owned();
    let payload: Option<(String, String)> =
        serde_json::from_str::<serde_json::Value>(&text).ok().and_then(|value| {
            let kind = value.get("error_kind")?.as_str()?.to_owned();
            let message = value.get("message")?.as_str()?.to_owned();
            (!message.trim().is_empty()).then_some((kind, message))
        });
    let Some((kind, message)) = payload else {
        if !text.is_empty() {
            tracing::debug!("Unstructured modal-sandbox-fs-tools stderr: {text}");
        }
        return ModalError::new(
            "SandboxFilesystemError",
            format!("Operation on '{path}' failed with exit code {returncode}"),
        );
    };
    let class = match (op, kind.as_str()) {
        (FsOp::Read, "NotFound") => "SandboxFilesystemNotFoundError",
        (FsOp::Read, "FileTooLarge") => "SandboxFilesystemFileTooLargeError",
        (FsOp::Write, "NotDirectory" | "AlreadyExists") => "SandboxFilesystemNotADirectoryError",
        (_, "IsDirectory") => "SandboxFilesystemIsADirectoryError",
        (_, "PermissionDenied") => "SandboxFilesystemPermissionError",
        _ => return ModalError::new("SandboxFilesystemError", message),
    };
    ModalError::new(class, format!("{message}: {path}"))
}

/// Runs commands in a Modal sandbox and moves its files, like
/// `langchain_modal.ModalSandbox`.
#[derive(Clone)]
pub struct ModalRunner {
    sandbox: ModalSandbox,
    default_timeout: Duration,
}

impl fmt::Debug for ModalRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalRunner").field("id", &self.sandbox.id()).finish_non_exhaustive()
    }
}

impl ModalRunner {
    /// Wraps an existing sandbox.
    pub fn new(sandbox: ModalSandbox) -> Self {
        Self { sandbox, default_timeout: DEFAULT_TIMEOUT }
    }

    /// The sandbox.
    pub fn sandbox(&self) -> &ModalSandbox {
        &self.sandbox
    }

    /// Turns the runner into a backend rooted at `/`.
    pub fn into_backend(self) -> Result<ModalBackend> {
        BaseSandbox::new(self, "/")
    }

    async fn run(&self, command: &str, timeout: Option<Duration>) -> ModalResult<ExecuteResponse> {
        let timeout = timeout.unwrap_or(self.default_timeout);
        // Python passes whole seconds; 0 means no limit there, so a limit
        // below one second is rounded up.
        let secs = u32::try_from(timeout.as_secs()).unwrap_or(u32::MAX);
        let secs = if secs == 0 && !timeout.is_zero() { 1 } else { secs };
        let mut process = self.sandbox.exec(&["bash", "-c", command], Some(secs)).await?;
        let returncode = process.wait().await?;
        let stdout = decode(process.read_stdout().await?)?;
        let stderr = decode(process.read_stderr().await?)?;
        let mut output = stdout;
        if !stderr.is_empty() {
            if output.is_empty() {
                output = stderr;
            } else {
                output.push('\n');
                output.push_str(&stderr);
            }
        }
        Ok(ExecuteResponse { output, exit_code: Some(returncode), truncated: false })
    }
}

#[async_trait]
impl CommandRunner for ModalRunner {
    fn id(&self) -> &str {
        self.sandbox.id()
    }

    /// `bash -c <command>` with the limit (30 minutes by default); stderr
    /// follows stdout after a newline. A command still running at the limit
    /// has exit code -1.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        Ok(self.run(command, timeout).await?)
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

#[async_trait]
impl FileTransfer for ModalRunner {
    /// `_write_file` for each file. Errors other than missing parents,
    /// permissions and directories fail the whole call, as in Python.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let mut results = Vec::with_capacity(files.len());
        for (path, content) in files {
            if !path.starts_with('/') {
                results.push(Some(FileOperationError::InvalidPath));
                continue;
            }
            results.push(match self.sandbox.write_bytes(&content, &path).await {
                Ok(()) => None,
                Err(error) => Some(match error.kind {
                    "SandboxFilesystemPermissionError" => FileOperationError::PermissionDenied,
                    "SandboxFilesystemNotADirectoryError" => FileOperationError::FileNotFound,
                    "SandboxFilesystemIsADirectoryError" => FileOperationError::IsDirectory,
                    _ => return Err(error.into()),
                }),
            });
        }
        Ok(results)
    }

    /// `_read_file` for each path.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let mut results = Vec::with_capacity(paths.len());
        for path in paths {
            if !path.starts_with('/') {
                results.push(Err(FileOperationError::InvalidPath));
                continue;
            }
            results.push(match self.sandbox.read_bytes(&path).await {
                Ok(content) => Ok(content),
                Err(error) => Err(match error.kind {
                    "SandboxFilesystemNotFoundError" | "SandboxFilesystemNotADirectoryError" => {
                        FileOperationError::FileNotFound
                    }
                    "SandboxFilesystemPermissionError" => FileOperationError::PermissionDenied,
                    "SandboxFilesystemIsADirectoryError" => FileOperationError::IsDirectory,
                    _ => return Err(error.into()),
                }),
            });
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_v1_ids_from_v2_ids() {
        assert!(is_v1_sandbox_id("sb-abcdefghijABCDEFGHIJ01"));
        assert!(!is_v1_sandbox_id("sb-abcdefghijABCDEFGHIJ0"));
        assert!(!is_v1_sandbox_id("sb-abcdefghijABCDEFGHIJ0_"));
        assert!(!is_v1_sandbox_id("sbx-1"));
    }

    #[test]
    fn writes_commands_like_python_json() {
        assert_eq!(fs_command("ReadFile", "/a b"), r#"{"ReadFile": {"path": "/a b"}}"#);
        assert_eq!(
            fs_command("WriteFile", "/\u{e9}\"\n\u{1f600}"),
            r#"{"WriteFile": {"path": "/\u00e9\"\n\ud83d\ude00"}}"#
        );
    }

    #[test]
    fn maps_tool_errors() {
        let error = fs_error(
            FsOp::Read,
            1,
            br#"{"error_kind": "NotFound", "message": "No such file"}"#,
            "/x",
        );
        assert_eq!(
            (error.kind, error.message.as_str()),
            ("SandboxFilesystemNotFoundError", "No such file: /x")
        );
        let error =
            fs_error(FsOp::Write, 1, br#"{"error_kind": "AlreadyExists", "message": "m"}"#, "/x");
        assert_eq!(error.kind, "SandboxFilesystemNotADirectoryError");
        let error =
            fs_error(FsOp::Read, 1, br#"{"error_kind": "AlreadyExists", "message": "m"}"#, "/x");
        assert_eq!((error.kind, error.message.as_str()), ("SandboxFilesystemError", "m"));
        let error = fs_error(FsOp::Write, 7, b"boom", "/x");
        assert_eq!(error.message, "Operation on '/x' failed with exit code 7");
        assert_eq!(support_code("x Error code: AB12CD34."), Some("AB12CD34".to_owned()));
        assert!(
            decode(vec![b'a', 0xff]).is_err_and(|e| e.message.contains("byte 0xff in position 1"))
        );
    }

    #[test]
    fn maps_results_to_exit_codes() {
        let result =
            |status, exitcode| proto::GenericResult { status, exitcode, ..Default::default() };
        assert_eq!(result_returncode(None), None);
        assert_eq!(result_returncode(Some(&result(generic_status::UNSPECIFIED, 3))), None);
        assert_eq!(result_returncode(Some(&result(generic_status::TIMEOUT, 0))), Some(124));
        assert_eq!(result_returncode(Some(&result(generic_status::TERMINATED, 0))), Some(137));
        assert_eq!(result_returncode(Some(&result(generic_status::FAILURE, 2))), Some(2));
    }
}
