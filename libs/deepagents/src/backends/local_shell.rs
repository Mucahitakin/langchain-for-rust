//! Files and commands on the host.

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use langchain::Result;
use langchain::agents::AgentUpdate;

use super::base::{Backend, Entry, Run};
use super::filesystem::FilesystemBackend;
use super::sandbox::{
    FileDownloadResponse, FileOperationError, FileUploadResponse, SandboxBackend,
};
use crate::VirtualPath;
use crate::execute::{ExecuteResponse, UnsandboxedShell};

/// A [`FilesystemBackend`] whose agent can also run shell commands on the host.
///
/// # Warning
///
/// **This is not a sandbox.** Commands run with all the rights of the current
/// user: they can read and change any file, including secrets outside the
/// directory, use the network, and use unlimited CPU, memory, and disk. Their
/// effects cannot be undone. The file tools stay inside the directory; commands
/// do not. Text the agent reads can steer it into running harmful commands.
///
/// Every command needs approval by a person (see
/// [`approve_by_interrupt`](crate::DeepAgentBuilder::approve_by_interrupt)),
/// and only a few environment variables are passed on unless you ask for more.
/// Use it only in development environments that you can afford to lose.
///
/// Commands run in the directory with `cmd.exe` on Windows and `/bin/sh`
/// elsewhere, for 120 seconds by default, keeping 100,000 bytes of output. A
/// command that takes too long is stopped together with the programs it
/// started.
#[derive(Clone)]
pub struct LocalShellBackend {
    files: FilesystemBackend,
    shell: UnsandboxedShell,
    id: String,
}

impl LocalShellBackend {
    /// Opens an existing directory, which is also where commands run.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let files = FilesystemBackend::new(root.as_ref())?;
        let shell = UnsandboxedShell::new(root.as_ref());
        Ok(Self { files, shell, id: format!("local-{:016x}", fastrand::u64(..)) })
    }

    /// Sets the default time limit of a command.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.shell = self.shell.with_timeout(timeout);
        self
    }

    /// Sets how much output of a command is kept.
    #[must_use]
    pub fn with_max_output_bytes(mut self, bytes: usize) -> Self {
        self.shell = self.shell.with_max_output_bytes(bytes);
        self
    }

    /// Passes the whole environment on, including any secrets in it.
    #[must_use]
    pub fn inherit_env(mut self) -> Self {
        self.shell = self.shell.inherit_env();
        self
    }

    /// Also passes these variables of this process on.
    #[must_use]
    pub fn allow_env<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        self.shell = self.shell.allow_env(names);
        self
    }

    /// Sets a variable for every command.
    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.shell = self.shell.env(name, value);
        self
    }

    /// Sets the largest file the file tools read or write. The default is 10 MiB.
    #[must_use]
    pub fn with_max_file_bytes(mut self, bytes: u64) -> Self {
        self.files = self.files.with_max_file_bytes(bytes);
        self
    }

    /// The shell that runs the commands.
    pub fn shell(&self) -> &UnsandboxedShell {
        &self.shell
    }
}

#[async_trait]
impl Backend for LocalShellBackend {
    async fn list(&self, dir: &VirtualPath, run: Run<'_>) -> Result<Vec<Entry>> {
        self.files.list(dir, run).await
    }

    async fn files(
        &self,
        dir: &VirtualPath,
        limit: usize,
        run: Run<'_>,
    ) -> Result<Vec<VirtualPath>> {
        self.files.files(dir, limit, run).await
    }

    async fn read(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<String>> {
        self.files.read(path, run).await
    }

    async fn read_bytes(&self, path: &VirtualPath, run: Run<'_>) -> Result<Option<Vec<u8>>> {
        self.files.read_bytes(path, run).await
    }

    async fn write(
        &self,
        path: &VirtualPath,
        content: String,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.files.write(path, content, replace, run).await
    }

    async fn write_bytes(
        &self,
        path: &VirtualPath,
        content: Vec<u8>,
        replace: bool,
        run: Run<'_>,
    ) -> Result<AgentUpdate> {
        self.files.write_bytes(path, content, replace, run).await
    }

    async fn delete(&self, path: &VirtualPath, run: Run<'_>) -> Result<AgentUpdate> {
        self.files.delete(path, run).await
    }

    fn as_sandbox(&self) -> Option<&dyn SandboxBackend> {
        Some(self)
    }
}

#[async_trait]
impl SandboxBackend for LocalShellBackend {
    fn id(&self) -> &str {
        &self.id
    }

    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        self.shell.run(command, timeout).await
    }

    async fn upload_files(
        &self,
        files: Vec<(VirtualPath, Vec<u8>)>,
    ) -> Result<Vec<FileUploadResponse>> {
        let mut responses = Vec::with_capacity(files.len());
        for (path, content) in files {
            let error = self.files.write_raw(&path, content, true).await.err();
            let error = error.as_ref().map(FileOperationError::of);
            responses.push(FileUploadResponse { path, error });
        }
        Ok(responses)
    }

    async fn download_files(&self, paths: &[VirtualPath]) -> Result<Vec<FileDownloadResponse>> {
        let mut responses = Vec::with_capacity(paths.len());
        for path in paths {
            let (content, error) = match self.files.read_raw(path).await {
                Ok(Some(content)) => (Some(content), None),
                Ok(None) => (None, Some(FileOperationError::FileNotFound)),
                Err(error) => (None, Some(FileOperationError::of(&error))),
            };
            responses.push(FileDownloadResponse { path: path.clone(), content, error });
        }
        Ok(responses)
    }
}
