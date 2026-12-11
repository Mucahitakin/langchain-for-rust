//! Commands and files of one running sandbox, like `DatabricksSandbox` of
//! Python's `databricks-langchain`.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use deepagents::backends::{
    BaseSandbox, CommandRunner, ExecuteResponse, FileOperationError, FileTransfer,
};
use langchain_core::Result;

use crate::client::{ExecuteCommandStatus, ExecuteCommandSyncResponse, WorkspaceClient};

/// A [`SandboxBackend`](deepagents::backends::SandboxBackend) over an
/// existing, running Databricks sandbox. Make one with
/// [`DatabricksRunner::into_backend`].
pub type DatabricksSandbox = BaseSandbox<DatabricksRunner>;

/// `exec-sync` runs without a shell, so every command goes through a login
/// shell for a `PATH` and the usual tools.
pub(crate) const SHELL: &str = "/bin/bash";
pub(crate) const SHELL_ARG: &str = "-lc";

/// Base64 characters per upload command: under the kernel's 128 KiB limit of
/// one environment value, and a multiple of 4.
const UPLOAD_B64_CHUNK: usize = 120 * 1024;
/// Raw bytes per download command: base64 of it stays under the 512 KiB
/// capture cap, and it is a multiple of 3.
const DOWNLOAD_RAW_CHUNK: usize = 300 * 1024;

/// Runs commands in a sandbox through `exec-sync` and moves files as base64
/// through commands, since the API's own file calls are not used by Python.
#[derive(Clone)]
pub struct DatabricksRunner {
    client: WorkspaceClient,
    name: String,
}

impl fmt::Debug for DatabricksRunner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DatabricksRunner").field("name", &self.name).finish_non_exhaustive()
    }
}

impl DatabricksRunner {
    /// Binds to a running sandbox by resource name (`sandboxes/{id}`).
    pub fn new(client: WorkspaceClient, name: impl Into<String>) -> Self {
        Self { client, name: name.into() }
    }

    /// The backend for agents, with `/` of the file tools at `/` of the
    /// sandbox, as in Python.
    pub fn into_backend(self) -> Result<DatabricksSandbox> {
        BaseSandbox::new(self, "/")
    }

    async fn exec(
        &self,
        command: &str,
        timeout: Option<Duration>,
        envs: Option<&BTreeMap<String, String>>,
    ) -> Result<ExecuteCommandSyncResponse> {
        let args = [SHELL_ARG.to_owned(), command.to_owned()];
        self.client.execute_command_sync(&self.name, SHELL, &args, envs, timeout).await
    }

    async fn upload_one(&self, path: &str, content: &[u8]) -> Option<FileOperationError> {
        if !path.starts_with('/') {
            return Some(FileOperationError::InvalidPath);
        }
        let encoded = base64::engine::general_purpose::STANDARD.encode(content);
        let pieces: Vec<&str> = if encoded.is_empty() {
            vec![""]
        } else {
            encoded
                .as_bytes()
                .chunks(UPLOAD_B64_CHUNK)
                .map(|chunk| std::str::from_utf8(chunk).unwrap_or_default())
                .collect()
        };
        for (index, piece) in pieces.into_iter().enumerate() {
            // The first chunk creates parent directories and truncates.
            let redirect = if index == 0 { ">" } else { ">>" };
            let mkdir = if index == 0 { "mkdir -p \"$(dirname \"$DBX_PATH\")\"; " } else { "" };
            let script = format!(
                "set -e -o pipefail; {mkdir}printf %s \"$DBX_B64\" | base64 -d {redirect} \
                 \"$DBX_PATH\""
            );
            let envs = BTreeMap::from([
                ("DBX_PATH".to_owned(), path.to_owned()),
                ("DBX_B64".to_owned(), piece.to_owned()),
            ]);
            match self.exec(&script, None, Some(&envs)).await {
                Ok(response) if completed(&response) => {}
                Ok(response) => return Some(file_error(&response)),
                Err(error) => {
                    tracing::debug!(%error, path, "Databricks upload failed");
                    return Some(FileOperationError::Failed);
                }
            }
        }
        None
    }

    /// A file error for a download, or `None` to go ahead.
    async fn classify(&self, path: &str) -> Result<Option<FileOperationError>> {
        let script = "if [ ! -e \"$DBX_PATH\" ]; then echo MISSING; elif [ -d \"$DBX_PATH\" ]; \
                      then echo ISDIR; elif [ ! -r \"$DBX_PATH\" ]; then echo NOREAD; else echo \
                      OK; fi";
        let envs = BTreeMap::from([("DBX_PATH".to_owned(), path.to_owned())]);
        let response = self.exec(script, None, Some(&envs)).await?;
        Ok(match response.stdout.as_deref().unwrap_or_default().trim() {
            "MISSING" => Some(FileOperationError::FileNotFound),
            "ISDIR" => Some(FileOperationError::IsDirectory),
            "NOREAD" => Some(FileOperationError::PermissionDenied),
            _ => None,
        })
    }

    async fn read_chunks(&self, path: &str) -> std::result::Result<Vec<u8>, FileOperationError> {
        let mut buffer = Vec::new();
        let mut offset = 0usize;
        loop {
            let script = "set -e -o pipefail; dd if=\"$DBX_PATH\" iflag=skip_bytes,count_bytes \
                          bs=65536 skip=\"$DBX_OFF\" count=\"$DBX_LEN\" status=none | base64";
            let envs = BTreeMap::from([
                ("DBX_PATH".to_owned(), path.to_owned()),
                ("DBX_OFF".to_owned(), offset.to_string()),
                ("DBX_LEN".to_owned(), DOWNLOAD_RAW_CHUNK.to_string()),
            ]);
            let response = match self.exec(script, None, Some(&envs)).await {
                Ok(response) => response,
                Err(error) => {
                    tracing::debug!(%error, path, "Databricks download failed");
                    return Err(FileOperationError::Failed);
                }
            };
            if !completed(&response) {
                return Err(file_error(&response));
            }
            // `base64` wraps its output; the line breaks are not data.
            let text: String = response
                .stdout
                .unwrap_or_default()
                .chars()
                .filter(|c| !c.is_ascii_whitespace())
                .collect();
            let chunk = base64::engine::general_purpose::STANDARD
                .decode(text)
                .map_err(|_| FileOperationError::Failed)?;
            let short = chunk.len() < DOWNLOAD_RAW_CHUNK;
            buffer.extend_from_slice(&chunk);
            if short {
                return Ok(buffer);
            }
            offset += DOWNLOAD_RAW_CHUNK;
        }
    }
}

/// Whether a command completed with exit code 0.
fn completed(response: &ExecuteCommandSyncResponse) -> bool {
    response.status == Some(ExecuteCommandStatus::Completed) && response.exit_code == Some(0)
}

/// The file error a failed command reports, like Python's `_file_error`;
/// anything unrecognized is [`FileOperationError::Failed`].
fn file_error(response: &ExecuteCommandSyncResponse) -> FileOperationError {
    let detail = format!(
        "{}{}",
        response.stderr.as_deref().unwrap_or_default(),
        response.stdout.as_deref().unwrap_or_default()
    )
    .to_lowercase();
    if detail.contains("no such file") {
        FileOperationError::FileNotFound
    } else if detail.contains("permission denied") {
        FileOperationError::PermissionDenied
    } else if detail.contains("directory") {
        FileOperationError::IsDirectory
    } else {
        FileOperationError::Failed
    }
}

#[async_trait]
impl CommandRunner for DatabricksRunner {
    fn id(&self) -> &str {
        &self.name
    }

    /// Runs the command with `/bin/bash -lc`. The output is standard output
    /// followed directly by standard error; `timeout` becomes the API's
    /// `execution_timeout`, and without one the API's own limit applies.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        // Python sends whole seconds.
        let timeout = timeout.map(|t| Duration::from_secs(t.as_secs()));
        let response = self.exec(command, timeout, None).await?;
        let output = format!(
            "{}{}",
            response.stdout.as_deref().unwrap_or_default(),
            response.stderr.as_deref().unwrap_or_default()
        );
        Ok(ExecuteResponse {
            output,
            exit_code: response.exit_code,
            truncated: response.truncated.unwrap_or(false),
        })
    }

    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        Some(self)
    }
}

#[async_trait]
impl FileTransfer for DatabricksRunner {
    /// Writes each file as base64 chunks passed in an environment variable.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>> {
        let mut results = Vec::with_capacity(files.len());
        for (path, content) in files {
            results.push(self.upload_one(&path, &content).await);
        }
        Ok(results)
    }

    /// Checks each file, then reads it in byte ranges as base64.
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
            if let Some(error) = self.classify(&path).await? {
                results.push(Err(error));
                continue;
            }
            results.push(self.read_chunks(&path).await);
        }
        Ok(results)
    }
}
