//! Commands and files of one sandbox, like `VercelSandbox` of Python's
//! `langchain-vercel-sandbox`.

use std::fmt;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::{Error, Result};

use crate::client::Vercel;
use crate::util::seconds;

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) on a Vercel
/// sandbox. Make one with [`VercelRunner::into_backend`] or
/// [`VercelProvider::get_or_create`](crate::VercelProvider::get_or_create).
pub type VercelSandbox = BaseSandbox<VercelRunner>;

/// Most characters of output returned, as Python's `MAX_OUTPUT_BYTES`.
pub const MAX_OUTPUT_BYTES: usize = 100_000;

/// Exit code of a command that ran out of time, as `timeout(1)` reports.
const TIMEOUT_EXIT_CODE: i32 = 124;

/// Runs commands in a sandbox and moves its files.
#[derive(Clone)]
pub struct VercelRunner {
    client: Vercel,
    id: String,
    timeout: Duration,
}

impl fmt::Debug for VercelRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelRunner")
            .field("id", &self.id)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl VercelRunner {
    /// A runner for the sandbox `id`.
    pub fn new(client: Vercel, id: impl Into<String>) -> Self {
        Self { client, id: id.into(), timeout: Duration::from_secs(30 * 60) }
    }

    /// Sets the time limit of commands that name none; 30 minutes by
    /// default, and zero waits without limit.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The backend for agents, with `/` of the file tools at `/` of the
    /// sandbox, as in Python.
    pub fn into_backend(self) -> Result<VercelSandbox> {
        BaseSandbox::new(self, "/")
    }

    async fn outputs(&self, command: &str) -> Result<(String, String)> {
        let stdout = self.client.command_output(&self.id, command, "stdout").await?;
        let stderr = self.client.command_output(&self.id, command, "stderr").await?;
        Ok((stdout, stderr))
    }
}

/// Cuts text to at most `max` characters, as Python slices a `str`.
fn cut_chars(text: &mut String, max: usize) -> bool {
    match text.char_indices().nth(max) {
        Some((at, _)) => {
            text.truncate(at);
            true
        }
        None => false,
    }
}

#[async_trait]
impl CommandRunner for VercelRunner {
    fn id(&self) -> &str {
        &self.id
    }

    /// Runs `bash -lc <command>` detached and waits for it. When the time
    /// limit passes, the command is killed and the result has exit code 124.
    /// Standard error, stripped, follows in `<stderr>` tags.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let timeout = timeout.unwrap_or(self.timeout);
        let started = Instant::now();
        let cmd = self.client.run_command(&self.id, "bash", &["-lc", command], None).await?;
        let finished = if timeout.is_zero() {
            Some(self.client.wait_command(&self.id, &cmd.id).await?)
        } else {
            let remaining = timeout.saturating_sub(started.elapsed());
            match tokio::time::timeout(remaining, self.client.wait_command(&self.id, &cmd.id)).await
            {
                Ok(result) => Some(result?),
                Err(_) => None,
            }
        };
        let Some(finished) = finished else {
            if let Err(error) = self.client.kill_command(&self.id, &cmd.id, 15).await {
                tracing::warn!(
                    %error,
                    sandbox = %self.id,
                    "Failed to kill timed-out command in Vercel sandbox; the command may still \
                     be running and incurring cost."
                );
            }
            return Ok(ExecuteResponse {
                output: format!("Command timed out after {} seconds", seconds(timeout)),
                exit_code: Some(TIMEOUT_EXIT_CODE),
                truncated: false,
            });
        };
        // The logs are fetched again over the network; a failure must not
        // lose the exit code of a command that already ran.
        let (mut output, stderr) = match self.outputs(&cmd.id).await {
            Ok(outputs) => outputs,
            Err(error) => {
                tracing::warn!(
                    %error,
                    sandbox = %self.id,
                    "Failed to fetch output for completed command in Vercel sandbox; returning \
                     the exit code without output."
                );
                return Ok(ExecuteResponse {
                    output: "<output unavailable: failed to fetch command logs>".into(),
                    exit_code: finished.exit_code,
                    truncated: false,
                });
            }
        };
        let stderr = stderr.trim();
        if !stderr.is_empty() {
            output.push_str(&format!("\n<stderr>{stderr}</stderr>"));
        }
        let truncated = cut_chars(&mut output, MAX_OUTPUT_BYTES);
        if truncated {
            output.push_str(&format!("\n\n... Output truncated at {MAX_OUTPUT_BYTES} bytes."));
        }
        Ok(ExecuteResponse { output, exit_code: finished.exit_code, truncated })
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

/// The file error for a failure of the file API, like Python's
/// `_map_file_error`. Python passes unrecognized messages through as text;
/// here they are [`FileOperationError::Failed`].
pub(crate) fn map_file_error(error: &Error) -> FileOperationError {
    let message = error.to_string().to_lowercase();
    if ["permission", "forbidden", "access denied"].iter().any(|n| message.contains(n)) {
        FileOperationError::PermissionDenied
    } else if message.contains("is a directory") {
        FileOperationError::IsDirectory
    } else if message.contains("invalid path") {
        FileOperationError::InvalidPath
    } else if message.contains("no such file") {
        FileOperationError::FileNotFound
    } else {
        FileOperationError::Failed
    }
}

#[async_trait]
impl FileTransfer for VercelRunner {
    /// Writes all files with absolute paths in one `fs/write` request; when
    /// it fails, each of them gets the same error.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let mut results: Vec<Option<FileOperationError>> = files
            .iter()
            .map(|(path, _)| (!path.starts_with('/')).then_some(FileOperationError::InvalidPath))
            .collect();
        let batch: Vec<(&str, &[u8])> = files
            .iter()
            .filter(|(path, _)| path.starts_with('/'))
            .map(|(path, content)| (path.as_str(), content.as_slice()))
            .collect();
        if batch.is_empty() {
            return Ok(results);
        }
        if let Err(error) = self.client.write_files(&self.id, &batch).await {
            let kind = map_file_error(&error);
            for (result, (path, _)) in results.iter_mut().zip(&files) {
                if path.starts_with('/') {
                    *result = Some(kind);
                }
            }
        }
        Ok(results)
    }

    /// Reads each file with `fs/read`. A 404 means the sandbox itself is
    /// gone, which Python reports as `sandbox not found`; here it is
    /// [`FileOperationError::Failed`].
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
            results.push(match self.client.read_file(&self.id, &path).await {
                Ok(Some(content)) => Ok(content),
                Ok(None) => Err(FileOperationError::Failed),
                Err(error) => Err(map_file_error(&error)),
            });
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuts_characters_not_bytes() {
        let mut text = "ééé".to_owned();
        assert!(cut_chars(&mut text, 2));
        assert_eq!(text, "éé");
        let mut text = "ab".to_owned();
        assert!(!cut_chars(&mut text, 2));
    }

    #[test]
    fn maps_file_errors_by_message() {
        let error = |m: &str| Error::Tool(m.into());
        assert_eq!(map_file_error(&error("403 Forbidden")), FileOperationError::PermissionDenied);
        assert_eq!(map_file_error(&error("Is a directory")), FileOperationError::IsDirectory);
        assert_eq!(map_file_error(&error("invalid path x")), FileOperationError::InvalidPath);
        assert_eq!(map_file_error(&error("No such file")), FileOperationError::FileNotFound);
        assert_eq!(map_file_error(&error("boom")), FileOperationError::Failed);
    }
}
