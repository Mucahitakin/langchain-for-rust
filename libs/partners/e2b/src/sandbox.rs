//! Commands and files through `envd`, the daemon inside a sandbox.

use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::{STANDARD, URL_SAFE};
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, MultipartPart};
use serde_json::{Value, json};

use crate::DEFAULT_WORKDIR;
use crate::client::{PROVIDER, encode};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on an E2B
/// sandbox, like `E2BSandbox` of Python's `langchain-e2b`. Make one with
/// [`E2BRunner::into_backend`] or
/// [`E2BProvider::get_or_create`](crate::E2BProvider::get_or_create).
pub type E2BSandbox = BaseSandbox<E2BRunner>;

/// Exit code of a command that ran out of time, as in Python.
const TIMEOUT_EXIT_CODE: i32 = 124;
/// Seconds between keepalive messages `envd` sends on a command stream.
const KEEPALIVE_SECONDS: &str = "50";
/// Flag of the last envelope of a Connect stream.
const END_STREAM: u8 = 0x02;

/// Runs commands in an E2B sandbox and moves its files.
#[derive(Clone)]
pub struct E2BRunner {
    id: String,
    process: HttpClient,
    files: HttpClient,
    user: Option<String>,
    workdir: String,
    timeout: Duration,
    max_output_bytes: usize,
}

impl fmt::Debug for E2BRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("E2BRunner")
            .field("id", &self.id)
            .field("workdir", &self.workdir)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// How a command stream ended.
enum Outcome {
    Exited { stdout: Vec<u8>, stderr: Vec<u8>, exit_code: i32 },
    TimedOut,
    Failed { kind: &'static str, message: String },
}

/// The name of the exception the Python SDK raises for a Connect error code.
fn exception(code: &str) -> &'static str {
    match code {
        "invalid_argument" => "InvalidArgumentException",
        "unauthenticated" => "AuthenticationException",
        "not_found" => "NotFoundException",
        "resource_exhausted" => "RateLimitException",
        _ => "SandboxException",
    }
}

fn decode_bytes(value: &Value) -> Vec<u8> {
    let text = value.as_str().unwrap_or_default();
    STANDARD.decode(text).or_else(|_| URL_SAFE.decode(text)).unwrap_or_default()
}

/// Reads the envelopes of a Connect server stream with the JSON codec.
fn parse_stream(mut body: &[u8], keep: usize) -> Result<Outcome> {
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let mut exit_code = None;
    let malformed = || Error::Parse("malformed envd process stream".into());
    while !body.is_empty() {
        let (head, rest) = body.split_at_checked(5).ok_or_else(malformed)?;
        let length = u32::from_be_bytes([head[1], head[2], head[3], head[4]]);
        let length = usize::try_from(length).map_err(|_| malformed())?;
        let (payload, rest) = rest.split_at_checked(length).ok_or_else(malformed)?;
        body = rest;
        let message: Value = serde_json::from_slice(payload)
            .map_err(|e| Error::Parse(format!("unexpected envd message: {e}")))?;
        if head[0] & END_STREAM != 0 {
            let Some(error) = message.get("error") else { break };
            let code = error.get("code").and_then(Value::as_str).unwrap_or("unknown");
            let text = error.get("message").and_then(Value::as_str).unwrap_or_default();
            return Ok(match code {
                "deadline_exceeded" | "canceled" => Outcome::TimedOut,
                code => Outcome::Failed { kind: exception(code), message: text.to_owned() },
            });
        }
        let Some(event) = message.get("event") else { continue };
        if let Some(data) = event.get("data") {
            for (name, sink) in [("stdout", &mut stdout), ("stderr", &mut stderr)] {
                if let Some(chunk) = data.get(name) {
                    let chunk = decode_bytes(chunk);
                    let room = keep.saturating_sub(sink.len());
                    sink.extend_from_slice(&chunk[..chunk.len().min(room)]);
                }
            }
        } else if let Some(end) = event.get("end") {
            // Protobuf JSON leaves out zero values.
            let code = end.get("exitCode").and_then(Value::as_i64).unwrap_or(0);
            exit_code = Some(i32::try_from(code).unwrap_or(-1));
        }
    }
    match exit_code {
        Some(exit_code) => Ok(Outcome::Exited { stdout, stderr, exit_code }),
        None => Err(Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            message: "Command ended without an end event".into(),
            retryable: false,
            retry_after: None,
        }),
    }
}

/// One Connect envelope around a JSON message.
fn envelope(message: &Value) -> Result<Vec<u8>> {
    let json = serde_json::to_vec(message).map_err(|e| Error::InvalidInput(e.to_string()))?;
    let length = u32::try_from(json.len())
        .map_err(|_| Error::InvalidInput("the command is too long".into()))?;
    let mut body = Vec::with_capacity(json.len() + 5);
    body.push(0);
    body.extend_from_slice(&length.to_be_bytes());
    body.extend_from_slice(&json);
    Ok(body)
}

/// Seconds as Python prints an `int` or `float` of them.
fn seconds(duration: Duration) -> String {
    if duration.subsec_nanos() == 0 {
        duration.as_secs().to_string()
    } else {
        format!("{}", duration.as_secs_f64())
    }
}

/// The file error for a failed request of `envd`, or `None` for errors that
/// fail the whole operation, as their exceptions do in Python.
fn file_error(error: &Error) -> Option<FileOperationError> {
    match error {
        Error::Provider { status: Some(404), .. } => Some(FileOperationError::FileNotFound),
        Error::Provider { status: Some(400), .. } => Some(FileOperationError::InvalidPath),
        Error::Provider { status: Some(403), .. } => Some(FileOperationError::PermissionDenied),
        _ => None,
    }
}

impl E2BRunner {
    pub(crate) fn new(
        id: String,
        process: HttpClient,
        files: HttpClient,
        user: Option<String>,
    ) -> Self {
        Self {
            id,
            process,
            files,
            user,
            workdir: DEFAULT_WORKDIR.into(),
            timeout: Duration::from_secs(30 * 60),
            max_output_bytes: 100_000,
        }
    }

    /// Sets the directory commands run in; [`DEFAULT_WORKDIR`] by default.
    #[must_use]
    pub fn with_workdir(mut self, workdir: impl Into<String>) -> Self {
        self.workdir = workdir.into();
        self
    }

    /// Sets the time limit of commands that name none; 30 minutes by
    /// default. Zero means no limit, as in Python.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Runs commands and file operations as `user` instead of the default
    /// user of the sandbox.
    #[must_use]
    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    /// Sets how much output a command returns; 100,000 bytes by default.
    #[must_use]
    pub fn with_max_output_bytes(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes;
        self
    }

    /// The backend for agents, with `/` of the file tools at `/` of the
    /// sandbox, as in Python.
    pub fn into_backend(self) -> Result<E2BSandbox> {
        BaseSandbox::new(self, "/")
    }

    /// Adds `Authorization: Basic <user>:` when a user is set, as the SDK.
    fn as_user(&self, client: HttpClient) -> Result<HttpClient> {
        match &self.user {
            Some(user) => {
                let encoded = STANDARD.encode(format!("{user}:"));
                client.with_header("authorization", &format!("Basic {encoded}"))
            }
            None => Ok(client),
        }
    }

    fn files_query(&self, path: &str) -> String {
        let mut query = format!("/files?path={}", encode(path));
        if let Some(user) = &self.user {
            query.push_str(&format!("&username={}", encode(user)));
        }
        query
    }

    async fn run(&self, command: &str, timeout: Duration) -> Result<Outcome> {
        let mut client = self
            .as_user(self.process.clone())?
            .with_header("connect-protocol-version", "1")?
            .with_header("keepalive-ping-interval", KEEPALIVE_SECONDS)?;
        if !timeout.is_zero() {
            let ms = timeout.as_millis().max(1).to_string();
            client = client.with_header("connect-timeout-ms", &ms)?;
        }
        let request = json!({
            "process": {
                "cmd": "/bin/bash",
                "args": ["-l", "-c", command],
                "envs": {},
                "cwd": self.workdir,
            },
            "stdin": false,
        });
        let body = envelope(&request)?;
        let call = client.send_raw(
            "POST",
            "/process.Process/Start",
            Some(("application/connect+json", body.into())),
        );
        let response = if timeout.is_zero() {
            call.await
        } else {
            match tokio::time::timeout(timeout, call).await {
                Ok(response) => response,
                Err(_) => return Ok(Outcome::TimedOut),
            }
        };
        match response {
            Ok(response) => parse_stream(&response.body, self.max_output_bytes.saturating_add(1)),
            Err(Error::Timeout(_)) => Ok(Outcome::TimedOut),
            Err(error) => {
                Ok(Outcome::Failed { kind: "SandboxException", message: error.to_string() })
            }
        }
    }

    /// Whether `path` names a directory; errors as [`file_error`] maps them.
    async fn is_dir(&self, path: &str) -> Result<std::result::Result<bool, FileOperationError>> {
        let client =
            self.as_user(self.files.clone())?.with_header("connect-protocol-version", "1")?;
        match client.post_json::<Value>("/filesystem.Filesystem/Stat", &json!({"path": path})).await
        {
            Ok(stat) => Ok(Ok(stat["entry"]["type"] == "FILE_TYPE_DIRECTORY")),
            Err(error) => match file_error(&error) {
                Some(kind) => Ok(Err(kind)),
                None => Err(error),
            },
        }
    }

    async fn read_file(
        &self,
        path: &str,
    ) -> Result<std::result::Result<Vec<u8>, FileOperationError>> {
        if !path.starts_with('/') {
            return Ok(Err(FileOperationError::InvalidPath));
        }
        match self.is_dir(path).await? {
            Ok(true) => return Ok(Err(FileOperationError::IsDirectory)),
            Ok(false) => {}
            Err(kind) => return Ok(Err(kind)),
        }
        match self.files.get_bytes(&self.files_query(path)).await {
            Ok(bytes) => Ok(Ok(bytes.to_vec())),
            Err(error) => match file_error(&error) {
                Some(kind) => Ok(Err(kind)),
                None => Err(error),
            },
        }
    }

    async fn write_file(&self, path: &str, content: Vec<u8>) -> Result<Option<FileOperationError>> {
        if !path.starts_with('/') {
            return Ok(Some(FileOperationError::InvalidPath));
        }
        match self.is_dir(path).await? {
            Ok(true) => return Ok(Some(FileOperationError::IsDirectory)),
            Ok(false) | Err(FileOperationError::FileNotFound) => {}
            Err(kind) => return Ok(Some(kind)),
        }
        let parts = [MultipartPart::file("file", path, "application/octet-stream", content)];
        match self.files.post_multipart::<Value>(&self.files_query(path), &parts).await {
            Ok(_) => Ok(None),
            Err(error) => match file_error(&error) {
                Some(kind) => Ok(Some(kind)),
                None => Err(error),
            },
        }
    }
}

#[async_trait]
impl CommandRunner for E2BRunner {
    fn id(&self) -> &str {
        &self.id
    }

    /// Runs `bash -l -c <command>` in the working directory. A non-zero exit
    /// code is a normal result; a timeout yields exit code 124 and other
    /// sandbox errors exit code 1 with the error as output, as in Python.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let timeout = timeout.unwrap_or(self.timeout);
        let (output, exit_code) = match self.run(command, timeout).await? {
            Outcome::Exited { stdout, stderr, exit_code } => {
                let mut output = String::from_utf8_lossy(&stdout).into_owned();
                let stderr = String::from_utf8_lossy(&stderr);
                if !stderr.is_empty() {
                    if !output.is_empty() {
                        output.push('\n');
                    }
                    output.push_str(&stderr);
                }
                (output, exit_code)
            }
            Outcome::TimedOut => {
                (format!("Command timed out after {} seconds", seconds(timeout)), TIMEOUT_EXIT_CODE)
            }
            Outcome::Failed { kind, message } => {
                (format!("Error executing command ({kind}): {message}"), 1)
            }
        };
        let truncated = output.len() > self.max_output_bytes;
        let mut output = output;
        if truncated {
            output.truncate(output.floor_char_boundary(self.max_output_bytes));
        }
        Ok(ExecuteResponse { output, exit_code: Some(exit_code), truncated })
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

#[async_trait]
impl FileTransfer for E2BRunner {
    /// Writes every file with its own request, after checking that the path
    /// is not a directory, as Python does.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let mut results = Vec::with_capacity(files.len());
        for (path, content) in files {
            results.push(self.write_file(&path, content).await?);
        }
        Ok(results)
    }

    /// Reads every file with its own request, after checking that the path
    /// is not a directory, as Python does.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let mut results = Vec::with_capacity(paths.len());
        for path in paths {
            results.push(self.read_file(&path).await?);
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;

    fn frame(flags: u8, message: &Value) -> Vec<u8> {
        let mut bytes = envelope(message).unwrap();
        bytes[0] = flags;
        bytes
    }

    #[test]
    fn reads_process_streams() {
        let mut body = frame(0, &json!({"event": {"start": {"pid": 7}}}));
        body.extend(frame(0, &json!({"event": {"data": {"stdout": STANDARD.encode("hé")}}})));
        body.extend(frame(0, &json!({"event": {"keepalive": {}}})));
        body.extend(frame(0, &json!({"event": {"data": {"stderr": STANDARD.encode("oops")}}})));
        body.extend(frame(
            0,
            &json!({"event": {"end": {"exited": true, "status": "exit status 0"}}}),
        ));
        body.extend(frame(END_STREAM, &json!({})));
        let Outcome::Exited { stdout, stderr, exit_code } = parse_stream(&body, 100).unwrap()
        else {
            panic!("not exited");
        };
        assert_eq!((stdout, stderr, exit_code), ("hé".into(), b"oops".to_vec(), 0));

        let late = frame(END_STREAM, &json!({"error": {"code": "deadline_exceeded"}}));
        assert!(matches!(parse_stream(&late, 100).unwrap(), Outcome::TimedOut));
        let missing = frame(END_STREAM, &json!({"error": {"code": "not_found", "message": "x"}}));
        assert!(matches!(
            parse_stream(&missing, 100).unwrap(),
            Outcome::Failed { kind: "NotFoundException", .. }
        ));
        assert!(parse_stream(&frame(END_STREAM, &json!({})), 100).is_err());
        assert!(parse_stream(&[0, 0, 0], 100).is_err());
    }
}
