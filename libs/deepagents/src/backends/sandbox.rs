//! Backends that can run commands.

use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use langchain::agents::AgentUpdate;
use langchain::{Error, Result};
use serde::{Deserialize, Serialize};

use super::base::{Backend, Entry, Run};
use crate::VirtualPath;
use crate::execute::ExecuteResponse;

/// Why one file of [`SandboxBackend::upload_files`] or
/// [`SandboxBackend::download_files`] failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum FileOperationError {
    /// There is no such file.
    FileNotFound,
    /// The system denied access.
    PermissionDenied,
    /// The path names a directory.
    IsDirectory,
    /// The path cannot be used here.
    InvalidPath,
    /// Anything else, such as a file that is too large.
    Failed,
}

impl FileOperationError {
    /// Classifies an error of a backend.
    pub fn of(error: &Error) -> Self {
        let text = error.to_string();
        if text.contains("no such file") || text.contains("there is no file") {
            Self::FileNotFound
        } else if text.contains("denied") {
            Self::PermissionDenied
        } else if text.contains("directory") {
            Self::IsDirectory
        } else if text.contains("path") {
            Self::InvalidPath
        } else {
            Self::Failed
        }
    }
}

/// Outcome of uploading one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileUploadResponse {
    /// The file.
    pub path: VirtualPath,
    /// Why it failed, if it did.
    pub error: Option<FileOperationError>,
}

/// Outcome of downloading one file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileDownloadResponse {
    /// The file.
    pub path: VirtualPath,
    /// Its content, if it could be read.
    pub content: Option<Vec<u8>>,
    /// Why it failed, if it did.
    pub error: Option<FileOperationError>,
}

/// A backend that can also run shell commands, such as a container. Agents
/// with one get the `execute` tool.
///
/// Implementations must return `Some(self)` from [`Backend::as_sandbox`].
/// Paths of commands are those of the sandbox; the file tools see the files
/// through [`VirtualPath`]s, which the backend maps to its own paths.
#[async_trait]
pub trait SandboxBackend: Backend {
    /// Identifies the sandbox, for example a container id.
    fn id(&self) -> &str;

    /// Runs a command and waits for it, at most `timeout` or a default of the
    /// sandbox. Implementations must limit time and output.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse>;

    /// Writes files, replacing existing ones. Fails as a whole only if the
    /// sandbox cannot be reached.
    async fn upload_files(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
    ) -> Result<Vec<FileUploadResponse>>;

    /// Reads files.
    async fn download_files(&self, paths: &[VirtualPath]) -> Result<Vec<FileDownloadResponse>>;

    /// Whether each command needs approval by a person. False by default: as
    /// in Python Deep Agents, `execute` runs freely unless approval is asked
    /// for, here or with
    /// [`approve_tools`](crate::DeepAgentBuilder::approve_tools)`(["execute"])`,
    /// Python's `interrupt_on`.
    fn commands_need_approval(&self) -> bool {
        false
    }
}

/// Runs shell commands somewhere, the only thing a sandbox provider has to
/// implement for [`BaseSandbox`].
#[async_trait]
pub trait CommandRunner: Send + Sync {
    /// Identifies the sandbox.
    fn id(&self) -> &str;

    /// Runs a command with a POSIX shell and waits for it, at most `timeout`
    /// or a default. Implementations must limit time and output.
    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse>;

    /// The provider's own file API, if it has one. [`BaseSandbox`] then moves
    /// file content with it instead of through base64 in shell commands, as
    /// the provider packages of Python Deep Agents do. `None` by default.
    fn file_transfer(&self) -> Option<&dyn FileTransfer> {
        None
    }
}

/// Moves whole files in and out of a sandbox through a provider's file API.
/// Paths are absolute paths of the sandbox.
#[async_trait]
pub trait FileTransfer: Send + Sync {
    /// Writes files, creating missing parent directories and replacing
    /// existing files. Returns one entry per file, in order: `None` if it was
    /// written. Fails as a whole only if the sandbox cannot be reached.
    async fn upload(
        &self,
        files: Vec<(String, Vec<u8>)>,
    ) -> Result<Vec<Option<FileOperationError>>>;

    /// Reads files. Returns one entry per path, in order. Fails as a whole
    /// only if the sandbox cannot be reached.
    async fn download(
        &self,
        paths: Vec<String>,
    ) -> Result<Vec<std::result::Result<Vec<u8>, FileOperationError>>>;
}

/// The text shown to the model for a failed file transfer.
fn transfer_error(error: FileOperationError) -> Error {
    Error::Tool(
        match error {
            FileOperationError::FileNotFound => "there is no such file",
            FileOperationError::PermissionDenied => "permission denied",
            FileOperationError::IsDirectory => "this is a directory",
            FileOperationError::InvalidPath => "the path cannot be used here",
            _ => "the sandbox could not transfer the file",
        }
        .into(),
    )
}

/// Quotes text for a POSIX shell, so that it is taken literally.
pub fn shell_quote(text: &str) -> String {
    format!("'{}'", text.replace('\'', r"'\''"))
}

/// Base64 characters per command by default, below the length limit of one
/// argument (128 KiB on Linux).
const CHUNK: usize = 96 * 1024;
/// Separates directories from files in the output of `list`.
const SEPARATOR: &str = "////";

/// A full [`SandboxBackend`] made from a [`CommandRunner`]: the file operations
/// are shell scripts run with `execute`.
///
/// The sandbox needs a POSIX shell with `find`, `head`, `base64`, `mkdir`,
/// `mv`, and `rm`. Paths and content never become part of a script unquoted:
/// paths are single-quoted and content travels as base64. Links inside the
/// sandbox are followed, so the root is a convenience, not a boundary; the
/// boundary is the sandbox itself.
pub struct BaseSandbox<R> {
    runner: R,
    root: String,
    max_file_bytes: usize,
    approve: bool,
    chunk: usize,
}

impl<R: CommandRunner> BaseSandbox<R> {
    /// Maps `/` of the file tools to `root`, an absolute directory of the
    /// sandbox such as `/home/user`.
    pub fn new(runner: R, root: &str) -> Result<Self> {
        let root = match root.trim_end_matches('/') {
            "" => "/",
            trimmed => trimmed,
        };
        if root.starts_with('-') || root.chars().any(char::is_control) {
            return Err(Error::Config(format!("`{root}` cannot be the root of a sandbox")));
        }
        Ok(Self {
            runner,
            root: root.to_owned(),
            max_file_bytes: 10 * 1024 * 1024,
            approve: false,
            chunk: CHUNK,
        })
    }

    /// Sets the largest file that is read or written. The default is 10 MiB.
    #[must_use]
    pub fn with_max_file_bytes(mut self, bytes: usize) -> Self {
        self.max_file_bytes = bytes;
        self
    }

    /// Sets how many characters of base64 one command carries when writing a
    /// file; 96 KiB by default. Lower it for shells with shorter command lines
    /// (Windows allows about 32,000 characters, MSYS shells started from
    /// Windows far fewer).
    #[must_use]
    pub fn with_max_chunk_chars(mut self, chars: usize) -> Self {
        // A multiple of 4, so that every piece is valid base64.
        self.chunk = (chars / 4).max(1) * 4;
        self
    }

    /// Requires approval by a person for every command. Commands run without
    /// approval by default, as in Python Deep Agents; ask for it unless the
    /// sandbox is isolated and holds no secrets, since the model can be steered
    /// by text it reads.
    #[must_use]
    pub fn with_command_approval(mut self) -> Self {
        self.approve = true;
        self
    }

    /// Runs commands without approval, the default.
    #[must_use]
    pub fn without_command_approval(mut self) -> Self {
        self.approve = false;
        self
    }

    /// The runner.
    pub fn runner(&self) -> &R {
        &self.runner
    }

    /// The path in the sandbox.
    fn host(&self, path: &VirtualPath) -> String {
        match (self.root.as_str(), path.as_str()) {
            ("/", path) => path.to_owned(),
            (root, "/") => root.to_owned(),
            (root, path) => format!("{root}{path}"),
        }
    }

    /// The path for the file tools, if the sandbox path is below the root.
    fn virtual_path(&self, line: &str) -> Option<VirtualPath> {
        let line = line.trim_end_matches('\r');
        let rest = if self.root == "/" { line } else { line.strip_prefix(&self.root)? };
        if !rest.is_empty() && !rest.starts_with('/') {
            return None;
        }
        VirtualPath::parse(rest).ok()
    }

    async fn script(&self, script: &str) -> Result<ExecuteResponse> {
        self.runner.execute(script, None).await
    }

    fn failure(response: &ExecuteResponse) -> Error {
        let line = response.output.lines().next().unwrap_or_default();
        Error::Tool(match response.exit_code {
            Some(2) => "there is no such file".into(),
            Some(3) => "this is a directory".into(),
            Some(5) => "the file is too large".into(),
            Some(17) => "the file already exists".into(),
            Some(code) => format!("the sandbox command failed with exit code {code}: {line}"),
            None => format!("the sandbox command did not finish: {line}"),
        })
    }

    /// Reads a file, or `None` if it does not exist.
    pub async fn read_raw(&self, path: &VirtualPath) -> Result<Option<Vec<u8>>> {
        let p = shell_quote(&self.host(path));
        let max = self.max_file_bytes;
        if let Some(transfer) = self.runner.file_transfer() {
            // The checks run in the sandbox so that a missing file reads as
            // `None` whatever error the file API reports for it.
            let script = format!(
                "p={p}; if [ -d \"$p\" ]; then exit 3; fi; if [ ! -f \"$p\" ]; then exit 2; fi; \
                 if [ $(wc -c < \"$p\") -gt {max} ]; then exit 5; fi"
            );
            let response = self.script(&script).await?;
            match response.exit_code {
                Some(0) => {}
                Some(2) => return Ok(None),
                _ => return Err(Self::failure(&response)),
            }
            let mut results = transfer.download(vec![self.host(path)]).await?;
            return match results.pop() {
                Some(Ok(content)) if content.len() > max => {
                    Err(Error::Tool("the file is too large".into()))
                }
                Some(Ok(content)) => Ok(Some(content)),
                Some(Err(FileOperationError::FileNotFound)) => Ok(None),
                Some(Err(error)) => Err(transfer_error(error)),
                None => Err(Error::Tool("the sandbox returned no file".into())),
            };
        }
        let script = format!(
            "p={p}; if [ -d \"$p\" ]; then exit 3; fi; if [ ! -f \"$p\" ]; then exit 2; fi; \
             if [ $(wc -c < \"$p\") -gt {max} ]; then exit 5; fi; base64 < \"$p\""
        );
        let response = self.script(&script).await?;
        match response.exit_code {
            Some(0) if !response.truncated => {}
            Some(0) => return Err(Error::Tool("the file is too large to read".into())),
            Some(2) => return Ok(None),
            _ => return Err(Self::failure(&response)),
        }
        let text: String = response.output.split_whitespace().collect();
        base64::engine::general_purpose::STANDARD
            .decode(text)
            .map(Some)
            .map_err(|_| Error::Tool("the sandbox returned something that is not base64".into()))
    }

    /// Writes a file; fails if it exists and `replace` is false.
    pub async fn write_raw(&self, path: &VirtualPath, content: &[u8], replace: bool) -> Result<()> {
        if path == &VirtualPath::root() {
            return Err(Error::Tool("the path names no file".into()));
        }
        if content.len() > self.max_file_bytes {
            return Err(Error::Tool(format!("more than {} bytes", self.max_file_bytes)));
        }
        let target = self.host(path);
        if let Some(transfer) = self.runner.file_transfer() {
            // Like `_write_preflight` of Python's `BaseSandbox`: the checks and
            // the parent directories, then the content through the file API.
            let p = shell_quote(&target);
            let exists = if replace { "" } else { "if [ -e \"$p\" ]; then exit 17; fi; " };
            let script = format!(
                "p={p}; if [ -d \"$p\" ]; then exit 3; fi; {exists}mkdir -p \"$(dirname \"$p\")\""
            );
            let response = self.script(&script).await?;
            if response.exit_code != Some(0) {
                return Err(Self::failure(&response));
            }
            let mut results = transfer.upload(vec![(target, content.to_vec())]).await?;
            return match results.pop() {
                Some(None) => Ok(()),
                Some(Some(error)) => Err(transfer_error(error)),
                None => Err(Error::Tool("the sandbox did not confirm the write".into())),
            };
        }
        let temporary = format!("{target}.part-{:016x}", fastrand::u64(..));
        let (p, t) = (shell_quote(&target), shell_quote(&temporary));
        let exists = if replace { "" } else { "if [ -e \"$p\" ]; then exit 17; fi; " };
        let encoded = base64::engine::general_purpose::STANDARD.encode(content);
        let chunks: Vec<&str> = if encoded.is_empty() {
            vec![""]
        } else {
            // Base64 is ASCII, so every index is a character boundary.
            encoded
                .as_bytes()
                .chunks(self.chunk)
                .filter_map(|c| std::str::from_utf8(c).ok())
                .collect()
        };
        let last = chunks.len() - 1;
        for (index, chunk) in chunks.iter().enumerate() {
            let mut script = format!("p={p}; t={t}; ");
            if index == 0 {
                script.push_str(&format!(
                    "if [ -d \"$p\" ]; then exit 3; fi; {exists}mkdir -p \"$(dirname \"$p\")\" || exit 1; \
                     printf '%s' '{chunk}' | base64 -d > \"$t\" || exit 1; "
                ));
            } else {
                script
                    .push_str(&format!("printf '%s' '{chunk}' | base64 -d >> \"$t\" || exit 1; "));
            }
            if index == last {
                script.push_str(&format!("{exists}mv -f \"$t\" \"$p\""));
            }
            let response = self.script(&script).await?;
            if response.exit_code != Some(0) {
                let _ = self.script(&format!("rm -f {t}")).await;
                return Err(Self::failure(&response));
            }
        }
        Ok(())
    }

    async fn lines(&self, script: &str) -> Result<Vec<String>> {
        let response = self.script(script).await?;
        if response.truncated {
            return Err(Error::Tool("the directory is too large to search".into()));
        }
        if response.exit_code != Some(0) {
            return Err(Self::failure(&response));
        }
        Ok(response.output.lines().map(str::to_owned).collect())
    }
}

#[async_trait]
impl<R: CommandRunner> Backend for BaseSandbox<R> {
    async fn list(&self, dir: &VirtualPath, _: Run<'_>) -> Result<Vec<Entry>> {
        let d = shell_quote(&self.host(dir));
        let find = "find \"$d\" -mindepth 1 -maxdepth 1 -type";
        let script = format!(
            "d={d}; if [ ! -d \"$d\" ]; then exit 0; fi; {find} d; echo '{SEPARATOR}'; {find} f"
        );
        let mut is_dir = true;
        let mut entries = Vec::new();
        for line in self.lines(&script).await? {
            if line.trim_end_matches('\r') == SEPARATOR {
                is_dir = false;
                continue;
            }
            if let Some(path) = self.virtual_path(&line).filter(|path| path != dir) {
                entries.push(Entry { path, is_dir });
            }
        }
        entries.sort();
        Ok(entries)
    }

    async fn files(&self, dir: &VirtualPath, limit: usize, _: Run<'_>) -> Result<Vec<VirtualPath>> {
        let d = shell_quote(&self.host(dir));
        let more = limit.saturating_add(1);
        let script = format!(
            "d={d}; if [ -f \"$d\" ]; then printf '%s\\n' \"$d\"; exit 0; fi; \
             if [ ! -d \"$d\" ]; then exit 0; fi; find \"$d\" -type f | head -n {more}"
        );
        let mut found: Vec<VirtualPath> =
            self.lines(&script).await?.iter().filter_map(|line| self.virtual_path(line)).collect();
        found.sort();
        found.truncate(limit);
        Ok(found)
    }

    async fn read(&self, path: &VirtualPath, _: Run<'_>) -> Result<Option<String>> {
        let Some(bytes) = self.read_raw(path).await? else { return Ok(None) };
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|_| Error::Tool("this is not a UTF-8 text file".into()))
    }

    async fn read_bytes(&self, path: &VirtualPath, _: Run<'_>) -> Result<Option<Vec<u8>>> {
        self.read_raw(path).await
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, content.as_bytes(), replace).await?;
        Ok(AgentUpdate::default())
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        _: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.write_raw(path, &content, replace).await?;
        Ok(AgentUpdate::default())
    }

    async fn delete(&self, path: &VirtualPath, _: Run<'_>) -> Result<AgentUpdate> {
        if path == &VirtualPath::root() {
            return Err(Error::Tool("the top directory cannot be deleted".into()));
        }
        let p = shell_quote(&self.host(path));
        let script =
            format!("p={p}; if [ ! -e \"$p\" ] && [ ! -L \"$p\" ]; then exit 2; fi; rm -rf \"$p\"");
        let response = self.script(&script).await?;
        if response.exit_code != Some(0) {
            return Err(Self::failure(&response));
        }
        Ok(AgentUpdate::default())
    }

    fn as_sandbox(&self) -> Option<&dyn SandboxBackend> {
        Some(self)
    }
}

#[async_trait]
impl<R: CommandRunner> SandboxBackend for BaseSandbox<R> {
    fn id(&self) -> &str {
        self.runner.id()
    }

    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        self.runner.execute(command, timeout).await
    }

    async fn upload_files(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
    ) -> Result<Vec<FileUploadResponse>> {
        if let Some(transfer) = self.runner.file_transfer() {
            let (paths, files): (Vec<VirtualPath>, Vec<(String, Vec<u8>)>) = files
                .into_iter()
                .map(|(path, content)| {
                    let host = self.host(&path);
                    (path, (host, content))
                })
                .unzip();
            let errors = transfer.upload(files).await?;
            return Ok(paths
                .into_iter()
                .enumerate()
                .map(|(index, path)| FileUploadResponse {
                    path,
                    error: errors.get(index).copied().unwrap_or(Some(FileOperationError::Failed)),
                })
                .collect());
        }
        let mut responses = Vec::with_capacity(files.len());
        for (path, content) in files {
            let error = self.write_raw(&path, &content, true).await.err();
            responses.push(FileUploadResponse {
                path,
                error: error.as_ref().map(FileOperationError::of),
            });
        }
        Ok(responses)
    }

    async fn download_files(&self, paths: &[VirtualPath]) -> Result<Vec<FileDownloadResponse>> {
        if let Some(transfer) = self.runner.file_transfer() {
            let mut results =
                transfer.download(paths.iter().map(|path| self.host(path)).collect()).await?;
            results.resize(paths.len(), Err(FileOperationError::Failed));
            return Ok(paths
                .iter()
                .zip(results)
                .map(|(path, result)| match result {
                    Ok(content) => FileDownloadResponse {
                        path: path.clone(),
                        content: Some(content),
                        error: None,
                    },
                    Err(error) => FileDownloadResponse {
                        path: path.clone(),
                        content: None,
                        error: Some(error),
                    },
                })
                .collect());
        }
        let mut responses = Vec::with_capacity(paths.len());
        for path in paths {
            let response = match self.read_raw(path).await {
                Ok(Some(content)) => {
                    FileDownloadResponse { path: path.clone(), content: Some(content), error: None }
                }
                Ok(None) => FileDownloadResponse {
                    path: path.clone(),
                    content: None,
                    error: Some(FileOperationError::FileNotFound),
                },
                Err(error) => FileDownloadResponse {
                    path: path.clone(),
                    content: None,
                    error: Some(FileOperationError::of(&error)),
                },
            };
            responses.push(response);
        }
        Ok(responses)
    }

    fn commands_need_approval(&self) -> bool {
        self.approve
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quoting_keeps_text_literal() {
        assert_eq!(shell_quote("a b"), "'a b'");
        assert_eq!(shell_quote("it's $(x)"), r"'it'\''s $(x)'");
    }
}
