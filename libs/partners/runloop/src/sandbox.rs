//! Commands and files of one devbox.

use std::fmt;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use futures::StreamExt;
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, MultipartPart, decode_sse};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::client::LONG_POLL_SECONDS;
use crate::util::{encode, limit, seconds};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on a Runloop
/// devbox, like `RunloopSandbox` of Python's `langchain-runloop`. Make one
/// with [`RunloopRunner::into_backend`] or
/// [`RunloopProvider::get_or_create`](crate::RunloopProvider::get_or_create).
pub type RunloopSandbox = BaseSandbox<RunloopRunner>;

/// Exit code of a command that ran out of time, as `timeout(1)` reports.
const TIMEOUT_EXIT_CODE: i32 = 124;

/// Runs commands in a devbox and moves its files.
#[derive(Clone)]
pub struct RunloopRunner {
    id: String,
    http: HttpClient,
    timeout: Duration,
    max_output_bytes: usize,
}

impl fmt::Debug for RunloopRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunloopRunner")
            .field("id", &self.id)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

/// An execution as the API describes it.
#[derive(Deserialize)]
struct Execution {
    execution_id: String,
    #[serde(default)]
    status: String,
    #[serde(default)]
    exit_status: Option<i32>,
    #[serde(default)]
    stdout: Option<String>,
    #[serde(default)]
    stderr: Option<String>,
    #[serde(default)]
    stdout_truncated: Option<bool>,
    #[serde(default)]
    stderr_truncated: Option<bool>,
}

#[derive(Deserialize)]
struct Chunk {
    #[serde(default)]
    output: String,
}

impl RunloopRunner {
    pub(crate) fn new(id: String, http: HttpClient) -> Self {
        Self { id, http, timeout: Duration::from_secs(30 * 60), max_output_bytes: 100_000 }
    }

    /// Sets the time limit of commands that name none; 30 minutes by
    /// default.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets how much output a command returns; 100,000 bytes by default.
    #[must_use]
    pub fn with_max_output_bytes(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes;
        self
    }

    /// The backend for agents, with `/` of the file tools at `/` of the
    /// devbox, as in Python.
    pub fn into_backend(self) -> Result<RunloopSandbox> {
        BaseSandbox::new(self, "/")
    }

    fn execution_path(&self, execution: &str, rest: &str) -> String {
        format!("/v1/devboxes/{}/executions/{}/{rest}", encode(&self.id), encode(execution))
    }

    /// Waits until the execution completes; `None` if `deadline` passes first.
    async fn wait(&self, execution: Execution, deadline: Instant) -> Result<Option<Execution>> {
        if execution.status == "completed" {
            return Ok(Some(execution));
        }
        let path = self.execution_path(&execution.execution_id, "wait_for_status");
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            let hold = left.as_secs().clamp(1, LONG_POLL_SECONDS);
            let body = json!({"statuses": ["completed"], "timeout_seconds": hold});
            let poll = self.http.post_json::<Execution>(&path, &body);
            match tokio::time::timeout(left, poll).await {
                Err(_) => return Ok(None),
                Ok(Ok(current)) if current.status == "completed" => return Ok(Some(current)),
                // The API answers 408 when the status did not change in time.
                Ok(Ok(_) | Err(Error::Provider { status: Some(408), .. })) => {}
                Ok(Err(error)) => return Err(error),
            }
        }
    }

    /// The whole output of a stream when the API cut it short, as
    /// `ExecutionResult.stdout()` of Python reads it; at most `max` bytes.
    async fn full_output(&self, execution: &str, stream: &str, max: usize) -> Result<String> {
        let client = self.http.clone().with_header("accept", "text/event-stream")?;
        let path = self.execution_path(execution, stream);
        let mut events = decode_sse(client.get_stream(&path).await?, client.max_response_bytes());
        let mut output = String::new();
        while let Some(event) = events.next().await {
            let event = event?;
            if event.data.trim().is_empty() {
                continue;
            }
            let chunk: Chunk = serde_json::from_str(&event.data)
                .map_err(|e| Error::Parse(format!("unexpected runloop log chunk: {e}")))?;
            output.push_str(&chunk.output);
            if output.len() > max {
                break;
            }
        }
        Ok(output)
    }

    async fn stream_output(
        &self,
        execution: &Execution,
        text: Option<&String>,
        truncated: Option<bool>,
        stream: &str,
    ) -> Result<String> {
        if truncated == Some(true) {
            // One byte more than the limit, so that cutting it is noticed.
            let max = self.max_output_bytes.saturating_add(1);
            return self.full_output(&execution.execution_id, stream, max).await;
        }
        Ok(text.cloned().unwrap_or_default())
    }
}

#[async_trait]
impl CommandRunner for RunloopRunner {
    fn id(&self) -> &str {
        &self.id
    }

    /// Starts the command with `execute_async` and long-polls until it
    /// completes. Unlike Python, where the timeout bounds only the first
    /// request, the timeout bounds the whole command: when it passes, the
    /// command is killed and the result has exit code 124.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let timeout = timeout.unwrap_or(self.timeout);
        let deadline = Instant::now() + timeout;
        let path = format!("/v1/devboxes/{}/execute_async", encode(&self.id));
        let body = json!({"command": command});
        let start = self.http.post_json::<Execution>(&path, &body);
        let execution =
            tokio::time::timeout(timeout, start).await.unwrap_or(Err(Error::Timeout(timeout)))?;
        let id = execution.execution_id.clone();
        let Some(done) = self.wait(execution, deadline).await? else {
            let kill_path = self.execution_path(&id, "kill");
            let empty = json!({});
            let kill = self.http.post_json::<Value>(&kill_path, &empty);
            if let Err(error) = tokio::time::timeout(Duration::from_secs(5), kill)
                .await
                .unwrap_or(Err(Error::Timeout(Duration::from_secs(5))))
            {
                tracing::warn!(%error, devbox = %self.id, "could not kill a timed-out command");
            }
            return Ok(ExecuteResponse {
                output: format!("Command timed out after {} seconds", seconds(timeout)),
                exit_code: Some(TIMEOUT_EXIT_CODE),
                truncated: false,
            });
        };
        let mut output = self
            .stream_output(
                &done,
                done.stdout.as_ref(),
                done.stdout_truncated,
                "stream_stdout_updates",
            )
            .await?;
        let stderr = self
            .stream_output(
                &done,
                done.stderr.as_ref(),
                done.stderr_truncated,
                "stream_stderr_updates",
            )
            .await?;
        if !stderr.is_empty() {
            if !output.is_empty() {
                output.push('\n');
            }
            output.push_str(&stderr);
        }
        let (output, truncated) = limit(output, self.max_output_bytes);
        Ok(ExecuteResponse { output, exit_code: done.exit_status, truncated })
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

/// The file error for a failed request of the file API, or `None` if the
/// devbox could not be reached.
fn file_error(error: &Error) -> Option<FileOperationError> {
    match error {
        Error::Provider { status: Some(403), .. } => Some(FileOperationError::PermissionDenied),
        Error::Provider { status: Some(404), .. } => Some(FileOperationError::FileNotFound),
        Error::Provider { .. } => Some(FileOperationError::Failed),
        _ => None,
    }
}

#[async_trait]
impl FileTransfer for RunloopRunner {
    /// Uploads every file with its own `upload_file` request.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let route = format!("/v1/devboxes/{}/upload_file", encode(&self.id));
        let mut results = Vec::with_capacity(files.len());
        for (path, content) in files {
            // Bytes without a name go out as `upload`, as with the Python client.
            let parts = [
                MultipartPart::text("path", path),
                MultipartPart::file("file", "upload", "application/octet-stream", content),
            ];
            match self.http.post_multipart::<Value>(&route, &parts).await {
                Ok(_) => results.push(None),
                Err(error) => match file_error(&error) {
                    Some(kind) => results.push(Some(kind)),
                    None => return Err(error),
                },
            }
        }
        Ok(results)
    }

    /// Downloads every file with its own `download_file` request.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let route = format!("/v1/devboxes/{}/download_file", encode(&self.id));
        let client = self.http.clone().with_header("accept", "application/octet-stream")?;
        let mut results = Vec::with_capacity(paths.len());
        for path in paths {
            let body = serde_json::to_vec(&json!({"path": path}))
                .map_err(|e| Error::InvalidInput(e.to_string()))?;
            match client.send_raw("POST", &route, Some(("application/json", body.into()))).await {
                Ok(response) => results.push(Ok(response.body.to_vec())),
                Err(error) => match file_error(&error) {
                    Some(kind) => results.push(Err(kind)),
                    None => return Err(error),
                },
            }
        }
        Ok(results)
    }
}
