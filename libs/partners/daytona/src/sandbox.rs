//! Commands and files through the toolbox API of one sandbox.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::{Error, Result};
use langchain_http::{HttpClient, MultipartPart};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::util::{encode, limit, seconds, uuid4};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on a Daytona
/// sandbox, like `DaytonaSandbox` of Python's `langchain-daytona`: commands
/// run through the toolbox API and file content moves through its file
/// API. Make one with [`DaytonaRunner::into_backend`].
pub type DaytonaSandbox = BaseSandbox<DaytonaRunner>;

/// Smallest time worth starting a bounded request with; the Daytona SDK
/// rounds shorter request timeouts up to one second.
const MIN_REQUEST: Duration = Duration::from_secs(1);
/// Time for reading partial output and deleting the session after a timeout.
const CLEANUP_GRACE: Duration = Duration::from_secs(2);
/// Longest cleanup request.
const CLEANUP_REQUEST: Duration = Duration::from_secs(1);
/// Exit code of a command that ran out of time, as `timeout(1)` reports.
const TIMEOUT_EXIT_CODE: i32 = 124;

/// The delay between checks of a running command, given the time since it
/// started; like `sync_polling_interval` of the Python class.
#[derive(Clone)]
pub struct PollingStrategy(Arc<dyn Fn(Duration) -> Duration + Send + Sync>);

impl PollingStrategy {
    /// The same delay every time.
    pub fn fixed(delay: Duration) -> Self {
        Self(Arc::new(move |_| delay))
    }

    /// A delay computed from the time since the command started.
    pub fn from_fn(delay: impl Fn(Duration) -> Duration + Send + Sync + 'static) -> Self {
        Self(Arc::new(delay))
    }

    fn delay(&self, elapsed: Duration) -> Duration {
        (self.0)(elapsed)
    }
}

impl fmt::Debug for PollingStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PollingStrategy")
    }
}

/// Runs commands in a Daytona sandbox and moves its files.
///
/// Every command runs in a new toolbox session that is deleted afterwards. A
/// command that runs out of time yields exit code 124 and the output seen so
/// far, as in Python.
#[derive(Clone)]
pub struct DaytonaRunner {
    id: String,
    toolbox: HttpClient,
    timeout: Duration,
    polling: PollingStrategy,
    max_output_bytes: usize,
}

impl fmt::Debug for DaytonaRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DaytonaRunner")
            .field("id", &self.id)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Started {
    cmd_id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Status {
    #[serde(default)]
    exit_code: Option<i32>,
}

/// Output of a command.
#[derive(Default, Deserialize)]
struct Logs {
    #[serde(default)]
    stdout: Option<String>,
    #[serde(default)]
    stderr: Option<String>,
}

impl Logs {
    /// Standard output, then standard error inside `<stderr>` tags, as
    /// `_format_logs` of Python does.
    fn format(&self) -> String {
        let mut output = self.stdout.clone().unwrap_or_default();
        if let Some(stderr) = self.stderr.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            output.push_str(&format!("\n<stderr>{stderr}</stderr>"));
        }
        output
    }
}

/// Seconds left before `deadline`, or `None` without one.
fn remaining(deadline: Option<Instant>) -> Option<Duration> {
    deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()))
}

/// Whether there is time for another bounded request.
fn has_budget(deadline: Option<Instant>) -> bool {
    remaining(deadline).is_none_or(|left| left >= MIN_REQUEST)
}

async fn sleep_until(deadline: Option<Instant>) {
    if let Some(left) = remaining(deadline).filter(|left| !left.is_zero()) {
        tokio::time::sleep(left).await;
    }
}

/// Runs `request` for at most `limit`.
async fn within<T>(limit: Option<Duration>, request: impl Future<Output = Result<T>>) -> Result<T> {
    match limit {
        None => request.await,
        Some(limit) => {
            tokio::time::timeout(limit, request).await.unwrap_or(Err(Error::Timeout(limit)))
        }
    }
}

impl DaytonaRunner {
    /// A runner for the sandbox `id` whose toolbox `toolbox` reaches; get one
    /// from [`Daytona::runner`](crate::Daytona::runner).
    pub(crate) fn new(id: String, toolbox: HttpClient) -> Self {
        Self {
            id,
            toolbox,
            timeout: Duration::from_secs(30 * 60),
            polling: PollingStrategy::fixed(Duration::from_millis(100)),
            max_output_bytes: 100_000,
        }
    }

    /// Sets the time limit of commands that name none; 30 minutes by
    /// default. Zero waits without limit, as in Python.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets the delay between checks of a running command; 100 ms by default.
    #[must_use]
    pub fn with_polling(mut self, polling: PollingStrategy) -> Self {
        self.polling = polling;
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
    pub fn into_backend(self) -> Result<DaytonaSandbox> {
        BaseSandbox::new(self, "/")
    }

    fn finish(&self, output: String, exit_code: i32) -> ExecuteResponse {
        let (output, truncated) = limit(output, self.max_output_bytes);
        ExecuteResponse { output, exit_code: Some(exit_code), truncated }
    }

    async fn run(
        &self,
        session: &str,
        command: &str,
        timeout: Duration,
        started: Instant,
        deadline: Option<Instant>,
    ) -> Result<(ExecuteResponse, Option<Instant>)> {
        let s = encode(session);
        // A request that timed out may still have created the session, so
        // the caller deletes it in any case.
        let created = within(
            remaining(deadline),
            self.toolbox.post_json::<Value>("/process/session", &json!({"sessionId": session})),
        )
        .await;
        match created {
            Ok(_) => {}
            Err(Error::Timeout(_)) if deadline.is_some() => {
                return Ok(self.timed_out(session, None, timeout, None).await);
            }
            Err(error) => return Err(error),
        }

        if !has_budget(deadline) {
            sleep_until(deadline).await;
            return Ok(self.timed_out(session, None, timeout, None).await);
        }
        let body = json!({"command": command, "runAsync": true});
        let path = format!("/process/session/{s}/exec");
        let cmd_id = match within(
            remaining(deadline),
            self.toolbox.post_json::<Started>(&path, &body),
        )
        .await
        {
            Ok(started) => started.cmd_id,
            Err(Error::Timeout(_)) if deadline.is_some() => {
                return Ok(self.timed_out(session, None, timeout, None).await);
            }
            Err(error) => return Err(error),
        };

        let Some(exit_code) = self.wait_for_exit(&s, &cmd_id, started, deadline).await? else {
            return Ok(self.timed_out(session, Some(&cmd_id), timeout, None).await);
        };
        if !has_budget(deadline) {
            sleep_until(deadline).await;
            return Ok(self.timed_out(session, Some(&cmd_id), timeout, None).await);
        }
        let logs = match within(remaining(deadline), self.logs(&s, &cmd_id)).await {
            Ok(logs) => logs,
            Err(Error::Timeout(_)) if deadline.is_some() => {
                return Ok(self.timed_out(session, Some(&cmd_id), timeout, None).await);
            }
            Err(error) => return Err(error),
        };
        if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
            return Ok(self.timed_out(session, Some(&cmd_id), timeout, Some(logs)).await);
        }
        Ok((self.finish(logs.format(), exit_code), None))
    }

    /// Polls until the command exits; `None` when the deadline passes first.
    async fn wait_for_exit(
        &self,
        session: &str,
        cmd_id: &str,
        started: Instant,
        deadline: Option<Instant>,
    ) -> Result<Option<i32>> {
        let path = format!("/process/session/{session}/command/{}", encode(cmd_id));
        loop {
            if !has_budget(deadline) {
                sleep_until(deadline).await;
                return Ok(None);
            }
            let status =
                match within(remaining(deadline), self.toolbox.get_json::<Status>(&path)).await {
                    Ok(status) => status,
                    Err(Error::Timeout(_)) if deadline.is_some() => {
                        sleep_until(deadline).await;
                        return Ok(None);
                    }
                    Err(error) => return Err(error),
                };
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Ok(None);
            }
            if let Some(code) = status.exit_code {
                return Ok(Some(code));
            }
            let mut delay = self.polling.delay(started.elapsed());
            if let Some(left) = remaining(deadline) {
                if left < MIN_REQUEST {
                    sleep_until(deadline).await;
                    return Ok(None);
                }
                delay = delay.min(left);
            }
            tokio::time::sleep(delay).await;
        }
    }

    async fn logs(&self, session: &str, cmd_id: &str) -> Result<Logs> {
        let path = format!("/process/session/{session}/command/{}/logs", encode(cmd_id));
        let response = self.toolbox.send_raw("GET", &path, None).await?;
        // Older toolboxes answer with the combined output as plain text.
        Ok(serde_json::from_slice(&response.body).unwrap_or_else(|_| Logs {
            stdout: Some(String::from_utf8_lossy(&response.body).into_owned()),
            stderr: None,
        }))
    }

    /// The answer for a command that ran out of time, with whatever output
    /// can be read within the cleanup grace, and the end of that grace.
    async fn timed_out(
        &self,
        session: &str,
        cmd_id: Option<&str>,
        timeout: Duration,
        partial: Option<Logs>,
    ) -> (ExecuteResponse, Option<Instant>) {
        let grace = Instant::now() + CLEANUP_GRACE;
        let mut output = format!("Command timed out after {} seconds", seconds(timeout));
        let mut logs = partial;
        if let (None, Some(cmd_id), Some(limit)) = (&logs, cmd_id, cleanup_request(grace)) {
            match within(Some(limit), self.logs(&encode(session), cmd_id)).await {
                Ok(read) => logs = Some(read),
                Err(error) => {
                    tracing::warn!(%error, "Could not read partial output after timeout");
                }
            }
        }
        if let Some(partial) = logs.map(|logs| logs.format()).filter(|text| !text.is_empty()) {
            output.push('\n');
            output.push_str(&partial);
        }
        (self.finish(output, TIMEOUT_EXIT_CODE), Some(grace))
    }

    async fn delete_session(&self, session: &str, grace: Instant) {
        let Some(limit) = cleanup_request(grace) else {
            tracing::warn!(session, "Skipping session deletion: cleanup grace exhausted");
            return;
        };
        let path = format!("/process/session/{}", encode(session));
        if let Err(error) = within(Some(limit), self.toolbox.send_raw("DELETE", &path, None)).await
        {
            tracing::warn!(session, %error, "Could not delete session");
        }
    }
}

/// The time one cleanup request may take, if any is left of the grace.
fn cleanup_request(grace: Instant) -> Option<Duration> {
    let left = grace.saturating_duration_since(Instant::now());
    (left >= MIN_REQUEST).then(|| left.min(CLEANUP_REQUEST))
}

#[async_trait]
impl CommandRunner for DaytonaRunner {
    fn id(&self) -> &str {
        &self.id
    }

    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let timeout = timeout.unwrap_or(self.timeout);
        let started = Instant::now();
        let deadline = (!timeout.is_zero()).then(|| started + timeout);
        if !has_budget(deadline) {
            sleep_until(deadline).await;
            let output = format!("Command timed out after {} seconds", seconds(timeout));
            return Ok(self.finish(output, TIMEOUT_EXIT_CODE));
        }
        let session = uuid4();
        let result = self.run(&session, command, timeout, started, deadline).await;
        let grace = match &result {
            Ok((_, Some(grace))) => *grace,
            _ => Instant::now() + CLEANUP_GRACE,
        };
        self.delete_session(&session, grace).await;
        result.map(|(response, _)| response)
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

/// The file error for a failed request of the file API.
fn file_error(error: &Error) -> Option<FileOperationError> {
    match error {
        Error::Provider { status: Some(403), .. } => Some(FileOperationError::PermissionDenied),
        Error::Provider { status: Some(404), .. } => Some(FileOperationError::FileNotFound),
        Error::Provider { status: Some(400), .. } => Some(FileOperationError::InvalidPath),
        Error::Provider { .. } => Some(FileOperationError::Failed),
        _ => None,
    }
}

#[async_trait]
impl FileTransfer for DaytonaRunner {
    /// Sends all files in one `bulk-upload` request, as Python does.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let count = files.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut parts = Vec::with_capacity(count * 2);
        for (index, (path, content)) in files.into_iter().enumerate() {
            parts.push(MultipartPart::text(&format!("files[{index}].path"), path.clone()));
            parts.push(MultipartPart::file(
                &format!("files[{index}].file"),
                &path,
                "application/octet-stream",
                content,
            ));
        }
        match self.toolbox.post_multipart::<Value>("/files/bulk-upload", &parts).await {
            Ok(_) => Ok(vec![None; count]),
            Err(error) => match file_error(&error) {
                Some(kind) => Ok(vec![Some(kind); count]),
                None => Err(error),
            },
        }
    }

    /// Reads every file with its own request. A file that cannot be read is
    /// reported as missing, as Python's bulk download does.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>> {
        let mut results = Vec::with_capacity(paths.len());
        for path in paths {
            let request = format!("/files/download?path={}", encode(&path));
            match self.toolbox.get_bytes(&request).await {
                Ok(bytes) => results.push(Ok(bytes.to_vec())),
                Err(error) if file_error(&error).is_some() => {
                    results.push(Err(FileOperationError::FileNotFound));
                }
                Err(error) => return Err(error),
            }
        }
        Ok(results)
    }
}
