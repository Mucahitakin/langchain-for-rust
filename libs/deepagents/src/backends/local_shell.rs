//! Files and commands on the host.

use std::path::Path;
use std::time::Duration;

use async_trait::async_trait;
use langchain::Result;
use langchain::agents::AgentUpdate;

use super::base::{Backend, Entry, Run};
use super::filesystem::FilesystemBackend;
use super::protocol::{
    EditResult, GlobResult, GrepOptions, GrepResult, LsResult, ReadResult, WriteResult,
};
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
/// As in Python Deep Agents, commands run without approval unless you ask for
/// it, with [`with_command_approval`](Self::with_command_approval) or
/// [`approve_tools`](crate::DeepAgentBuilder::approve_tools)`(["execute"])`
/// (Python's `interrupt_on`). As with Python's default `inherit_env=False`,
/// commands get only the variables set with [`env`](Self::env) (on Windows
/// too: Python adds no `SystemRoot`, so programs needing it fail) unless you
/// ask for more with [`allow_env`](Self::allow_env) or
/// [`inherit_env`](Self::inherit_env). Use it only in development
/// environments that you can afford to lose.
///
/// Python's security warning applies unchanged. The agent gets **both** direct
/// file access and unrestricted shell execution on your machine.
///
/// Appropriate uses:
///
/// - local development tools, such as coding assistants;
/// - personal development environments where you trust the agent's code;
/// - CI/CD pipelines with proper secret management.
///
/// Inappropriate uses:
///
/// - production environments, such as web servers, APIs, and multi-tenant
///   systems;
/// - processing untrusted user input or running untrusted code.
///
/// Use [`StateBackend`](super::StateBackend), [`StoreBackend`](super::StoreBackend),
/// or a sandboxed [`SandboxBackend`] in production.
///
/// Risks:
///
/// - the agent can run **arbitrary shell commands** with your user's rights;
/// - it can read **any accessible file**, including secrets such as API keys,
///   credentials, `.env` files, and SSH keys;
/// - together with network tools, secrets can be sent out (SSRF);
/// - changes to files and the effects of commands are **permanent**;
/// - it can install packages, change system files, and start processes;
/// - there is **no process isolation** and there are **no resource limits**.
///
/// Recommended safeguards, since the shell can get around every file
/// restriction:
///
/// 1. **Require approval** of every operation by a person, with
///    [`with_command_approval`](Self::with_command_approval) and
///    [`approve_tools`](crate::DeepAgentBuilder::approve_tools) (Python's
///    human-in-the-loop middleware). This is strongly recommended as the
///    primary safeguard.
/// 2. Run it only in dedicated development environments, never on shared or
///    production systems.
/// 3. Never expose it to untrusted users or let it run untrusted code.
/// 4. Where production needs to run code, use a backend that isolates it, such
///    as a container or a virtual machine.
///
/// The directory boundary and [`Permissions`](crate::Permissions) give **no**
/// protection once commands can run, since commands can reach any path.
///
/// Commands run in the directory with `cmd.exe` on Windows and `/bin/sh`
/// elsewhere, for 120 seconds by default, keeping 100,000 bytes of output. A
/// command that takes too long is stopped together with the programs it
/// started. Results read as those of Python's `LocalShellBackend`; see
/// [`UnsandboxedShell::run_like_python`].
#[derive(Clone)]
pub struct LocalShellBackend {
    files: FilesystemBackend,
    shell: UnsandboxedShell,
    id: String,
    approve: bool,
}

impl LocalShellBackend {
    /// Opens an existing directory, which is also where commands run.
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let files = FilesystemBackend::new(root.as_ref())?;
        let shell = UnsandboxedShell::new(root.as_ref());
        let id = format!("local-{:016x}", fastrand::u64(..));
        Ok(Self { files, shell, id, approve: false })
    }

    /// Requires approval by a person for every command; see
    /// [`approve_by_interrupt`](crate::DeepAgentBuilder::approve_by_interrupt).
    #[must_use]
    pub fn with_command_approval(mut self) -> Self {
        self.approve = true;
        self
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

    /// Python's `virtual_mode`; see [`FilesystemBackend::with_virtual_mode`].
    #[must_use]
    pub fn with_virtual_mode(mut self, virtual_mode: bool) -> Self {
        self.files = self.files.with_virtual_mode(virtual_mode);
        self
    }

    /// Sets the largest file `grep` searches. The default is 10 MiB.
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

    fn real_path(&self, path: &VirtualPath) -> Result<VirtualPath> {
        self.files.real_path(path)
    }

    async fn ls(&self, path: &str, run: Run<'_>) -> Result<LsResult> {
        self.files.ls(path, run).await
    }

    async fn read_file(
        &self,
        path: &str,
        offset: i64,
        limit: i64,
        run: Run<'_>,
    ) -> Result<ReadResult> {
        self.files.read_file(path, offset, limit, run).await
    }

    async fn write_file(&self, path: &str, content: String, run: Run<'_>) -> Result<WriteResult> {
        self.files.write_file(path, content, run).await
    }

    async fn edit(
        &self,
        path: &str,
        old: &str,
        new: &str,
        replace_all: bool,
        run: Run<'_>,
    ) -> Result<EditResult> {
        self.files.edit(path, old, new, replace_all, run).await
    }

    async fn grep(
        &self,
        pattern: &str,
        path: Option<&str>,
        glob: Option<&str>,
        options: GrepOptions,
        run: Run<'_>,
    ) -> Result<GrepResult> {
        self.files.grep(pattern, path, glob, options, run).await
    }

    async fn glob(&self, pattern: &str, path: Option<&str>, run: Run<'_>) -> Result<GlobResult> {
        self.files.glob(pattern, path, run).await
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
        self.shell.run_like_python(command, timeout).await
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

    fn commands_need_approval(&self) -> bool {
        self.approve
    }
}
