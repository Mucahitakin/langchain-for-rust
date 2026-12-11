//! Commands and files of one sandbox, like `OpenShellSandbox` of Python's
//! `langchain-nvidia-openshell`.

use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::{Error, Result};

use crate::client::{ExecRequest, ExecResult, OpenShellClient, SandboxRef};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on an
/// OpenShell sandbox. Make one with [`OpenShellRunner::into_backend`].
pub type OpenShellSandbox = BaseSandbox<OpenShellRunner>;

/// Time limit of a command by default: 30 minutes.
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30 * 60);
/// Most output returned, in bytes: 1 MiB.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 1 << 20;
/// Raw bytes per upload call.
pub const DEFAULT_MAX_UPLOAD_CHUNK_BYTES: usize = 512 * 1024;
/// Raw bytes per download call.
pub const DEFAULT_MAX_DOWNLOAD_CHUNK_BYTES: usize = 512 * 1024;

const TIMEOUT_EXIT_CODE: i32 = 124;
const PRECONDITION_EXIT_CODE: i32 = 2;

/// Writes base64 from standard input to `argv[1]` with mode `argv[2]`.
const UPLOAD_BOOTSTRAP: &str = "import base64,os,sys;\
data=base64.b64decode(sys.stdin.buffer.read());\
p=sys.argv[1];\
m=sys.argv[2];\
d=os.path.dirname(p);\
(os.makedirs(d,exist_ok=True) if d else None);\
open(p,m).write(data)";

/// Prints the base64 of `argv[3]` bytes of `argv[1]` from offset `argv[2]`.
const DOWNLOAD_BOOTSTRAP: &str = "import base64,os,sys;\
p=sys.argv[1];\
os.path.isdir(p) and (sys.stderr.write('error: is a directory\\n'),\
sys.exit(2));\
f=open(p,'rb');\
f.seek(int(sys.argv[2]));\
data=f.read(int(sys.argv[3]));\
sys.stdout.buffer.write(base64.b64encode(data))";

/// Runs commands with `ExecSandbox` and moves files through small Python
/// programs run in the sandbox, base64 over standard input and output.
#[derive(Debug, Clone)]
pub struct OpenShellRunner {
    client: OpenShellClient,
    sandbox: SandboxRef,
    timeout: Option<Duration>,
    shell: Vec<String>,
    max_output_bytes: usize,
    max_upload_chunk_bytes: usize,
    max_download_chunk_bytes: usize,
}

/// Maps error text to a file error; unknown text is `PermissionDenied`, as
/// OpenShell sandboxes are policy-enforced.
pub(crate) fn classify_fs_error(text: &str) -> FileOperationError {
    let lowered = text.to_lowercase();
    if lowered.contains("no such file") || lowered.contains("file not found") {
        FileOperationError::FileNotFound
    } else if lowered.contains("is a directory") {
        FileOperationError::IsDirectory
    } else if lowered.contains("invalid") && lowered.contains("path") {
        FileOperationError::InvalidPath
    } else {
        FileOperationError::PermissionDenied
    }
}

/// The first line of an error, like `_format_exception`.
fn format_error(error: &Error) -> String {
    let text = crate::client::python_error_text(error);
    text.lines().next().unwrap_or_default().trim().to_owned()
}

/// Output for an error of the call itself, like `_exception_to_response`.
fn error_response(error: &Error) -> ExecuteResponse {
    let message = format_error(error);
    let lowered = message.to_lowercase();
    let timed_out = lowered.contains("timeout")
        || lowered.contains("timed out")
        || lowered.contains("deadline");
    ExecuteResponse {
        output: format!("error: {message}"),
        exit_code: Some(if timed_out { TIMEOUT_EXIT_CODE } else { 1 }),
        truncated: false,
    }
}

/// Cuts text to at most `max` bytes at a character boundary.
fn truncate(text: &str, max: usize) -> &str {
    let mut end = max.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

impl OpenShellRunner {
    /// Wraps a sandbox, with Python's defaults: `bash -c`, a 30 minute time
    /// limit and 1 MiB of output.
    pub fn new(client: OpenShellClient, sandbox: SandboxRef) -> Self {
        Self {
            client,
            sandbox,
            timeout: Some(DEFAULT_TIMEOUT),
            shell: vec!["bash".into(), "-c".into()],
            max_output_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            max_upload_chunk_bytes: DEFAULT_MAX_UPLOAD_CHUNK_BYTES,
            max_download_chunk_bytes: DEFAULT_MAX_DOWNLOAD_CHUNK_BYTES,
        }
    }

    /// Sets the default time limit; `None` or zero for none.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout.filter(|t| !t.is_zero());
        self
    }

    /// Sets the shell prefix (`bash -c` by default); must not be empty.
    pub fn with_shell(mut self, shell: Vec<String>) -> Result<Self> {
        if shell.is_empty() {
            return Err(Error::InvalidInput("`shell` must contain at least one element".into()));
        }
        self.shell = shell;
        Ok(self)
    }

    /// Sets the output cap and the chunk sizes; all must be positive.
    pub fn with_limits(
        mut self,
        output: usize,
        upload_chunk: usize,
        download_chunk: usize,
    ) -> Result<Self> {
        for (name, value) in [
            ("max_output_bytes", output),
            ("max_upload_chunk_bytes", upload_chunk),
            ("max_download_chunk_bytes", download_chunk),
        ] {
            if value == 0 {
                return Err(Error::InvalidInput(format!("`{name}` must be positive")));
            }
        }
        self.max_output_bytes = output;
        self.max_upload_chunk_bytes = upload_chunk;
        self.max_download_chunk_bytes = download_chunk;
        Ok(self)
    }

    /// The sandbox.
    pub fn sandbox(&self) -> &SandboxRef {
        &self.sandbox
    }

    /// The backend for agents, with `/` of the file tools at `/` of the
    /// sandbox.
    pub fn into_backend(self) -> Result<OpenShellSandbox> {
        BaseSandbox::new(self, "/")
    }

    fn resolve_timeout(&self, timeout: Option<Duration>) -> Option<u64> {
        let effective = match timeout {
            Some(t) => Some(t),
            None => self.timeout,
        };
        effective.filter(|t| !t.is_zero()).map(|t| t.as_secs_f64().ceil() as u64)
    }

    async fn exec(
        &self,
        command: Vec<String>,
        stdin: Option<Vec<u8>>,
        timeout: Option<u64>,
    ) -> Result<ExecResult> {
        let request = ExecRequest { command, workdir: None, stdin, timeout_seconds: timeout };
        self.client.exec(&self.sandbox.name, &self.sandbox.workspace, request).await
    }

    /// The argument vector and standard input of a shell command; a command
    /// of several lines goes through standard input of `bash -s`.
    fn shell_invocation(&self, command: &str) -> (Vec<String>, Option<Vec<u8>>) {
        let mut argv = self.shell.clone();
        if command.contains('\n') && self.shell.len() >= 2 && self.shell[1] == "-c" {
            argv[1] = "-s".into();
            return (argv, Some(command.as_bytes().to_vec()));
        }
        argv.push(command.to_owned());
        (argv, None)
    }

    fn response(&self, stdout: &str, stderr: &str, exit_code: i32) -> ExecuteResponse {
        let output = if !stdout.is_empty() && !stderr.is_empty() {
            let joiner = if stdout.ends_with('\n') { "" } else { "\n" };
            format!("{stdout}{joiner}{stderr}")
        } else if stdout.is_empty() {
            stderr.to_owned()
        } else {
            stdout.to_owned()
        };
        let truncated = output.len() > self.max_output_bytes;
        let output =
            if truncated { truncate(&output, self.max_output_bytes).to_owned() } else { output };
        ExecuteResponse { output, exit_code: Some(exit_code), truncated }
    }

    async fn upload_chunk(
        &self,
        path: &str,
        content: &[u8],
        append: bool,
    ) -> Option<FileOperationError> {
        let stdin = base64::engine::general_purpose::STANDARD.encode(content).into_bytes();
        let mode = if append { "ab" } else { "wb" };
        let command = ["python3", "-c", UPLOAD_BOOTSTRAP, path, mode].map(str::to_owned).to_vec();
        match self.exec(command, Some(stdin), self.resolve_timeout(None)).await {
            Ok(result) if result.exit_code == 0 => None,
            Ok(result) => Some(classify_fs_error(&result.stderr)),
            Err(error) => Some(classify_fs_error(&format_error(&error))),
        }
    }

    async fn upload_one(&self, path: &str, content: &[u8]) -> Option<FileOperationError> {
        if !path.starts_with('/') {
            return Some(FileOperationError::InvalidPath);
        }
        if content.len() <= self.max_upload_chunk_bytes {
            return self.upload_chunk(path, content, false).await;
        }
        for (i, chunk) in content.chunks(self.max_upload_chunk_bytes).enumerate() {
            if let Some(error) = self.upload_chunk(path, chunk, i > 0).await {
                return Some(error);
            }
        }
        None
    }

    async fn download_chunk(
        &self,
        path: &str,
        offset: usize,
    ) -> std::result::Result<Vec<u8>, FileOperationError> {
        let command = vec![
            "python3".to_owned(),
            "-c".to_owned(),
            DOWNLOAD_BOOTSTRAP.to_owned(),
            path.to_owned(),
            offset.to_string(),
            self.max_download_chunk_bytes.to_string(),
        ];
        match self.exec(command, None, self.resolve_timeout(None)).await {
            Ok(result) if result.exit_code == 0 => base64::engine::general_purpose::STANDARD
                .decode(result.stdout.trim().as_bytes())
                .map_err(|error| {
                    tracing::warn!(%error, "decode_failed: {path}");
                    FileOperationError::Failed
                }),
            Ok(result) => Err(classify_fs_error(&result.stderr)),
            Err(error) => {
                tracing::warn!(%error, "download_failed: {path}");
                Err(FileOperationError::Failed)
            }
        }
    }

    async fn download_one(&self, path: &str) -> std::result::Result<Vec<u8>, FileOperationError> {
        if !path.starts_with('/') {
            return Err(FileOperationError::InvalidPath);
        }
        let mut content = Vec::new();
        loop {
            let chunk = self.download_chunk(path, content.len()).await?;
            let last = chunk.len() < self.max_download_chunk_bytes;
            content.extend_from_slice(&chunk);
            if last {
                return Ok(content);
            }
        }
    }
}

#[async_trait]
impl CommandRunner for OpenShellRunner {
    fn id(&self) -> &str {
        &self.sandbox.id
    }

    /// Runs `command` with the shell. Output is standard output then
    /// standard error, capped at the output limit. An empty command gives
    /// exit code 2; a failed call gives `error: ...` with exit code 124 for
    /// a deadline and 1 otherwise.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        if command.is_empty() {
            return Ok(ExecuteResponse {
                output: "error: command must not be empty".into(),
                exit_code: Some(PRECONDITION_EXIT_CODE),
                truncated: false,
            });
        }
        let (argv, stdin) = self.shell_invocation(command);
        Ok(match self.exec(argv, stdin, self.resolve_timeout(timeout)).await {
            Ok(result) => self.response(&result.stdout, &result.stderr, result.exit_code),
            Err(error) => error_response(&error),
        })
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

#[async_trait]
impl FileTransfer for OpenShellRunner {
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let mut results = Vec::with_capacity(files.len());
        for (path, content) in &files {
            results.push(self.upload_one(path, content).await);
        }
        Ok(results)
    }

    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let mut results = Vec::with_capacity(paths.len());
        for path in &paths {
            results.push(self.download_one(path).await);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_like_python() {
        assert_eq!(
            classify_fs_error("No such file or directory"),
            FileOperationError::FileNotFound
        );
        assert_eq!(classify_fs_error("error: is a directory"), FileOperationError::IsDirectory);
        assert_eq!(classify_fs_error("Invalid path"), FileOperationError::InvalidPath);
        assert_eq!(classify_fs_error("landlock"), FileOperationError::PermissionDenied);
        assert_eq!(truncate("aé", 2), "a");
    }
}
