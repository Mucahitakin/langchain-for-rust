//! Where the commands of a [`Shell`](super::Shell) run, Python's execution
//! policies (`langchain.agents.middleware._execution`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use langchain_core::{Error, Result};
use serde_json::Value;

/// Name prefix of the temporary workspaces a shell creates. Docker does not
/// mount such workspaces.
pub(super) const SHELL_TEMP_PREFIX: &str = "langchain-shell-";

/// Limits every policy has, Python's `BaseExecutionPolicy` fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Limits {
    pub(super) command_timeout: Duration,
    pub(super) startup_timeout: Duration,
    pub(super) termination_timeout: Duration,
    pub(super) max_output_lines: usize,
    pub(super) max_output_bytes: Option<usize>,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            command_timeout: Duration::from_secs(30),
            startup_timeout: Duration::from_secs(30),
            termination_timeout: Duration::from_secs(10),
            max_output_lines: 100,
            max_output_bytes: None,
        }
    }
}

/// The setters of [`Limits`] on a policy.
macro_rules! limit_setters {
    () => {
        /// Sets how long one command may run before the session is restarted
        /// (30 seconds by default, Python's `command_timeout`).
        #[must_use]
        pub fn command_timeout(mut self, timeout: Duration) -> Self {
            self.limits.command_timeout = timeout;
            self
        }

        /// Sets how long each startup command may run (30 seconds by default,
        /// Python's `startup_timeout`).
        #[must_use]
        pub fn startup_timeout(mut self, timeout: Duration) -> Self {
            self.limits.startup_timeout = timeout;
            self
        }

        /// Sets how long a stopping shell may take to exit after `exit` before it
        /// is killed (10 seconds by default, Python's `termination_timeout`).
        #[must_use]
        pub fn termination_timeout(mut self, timeout: Duration) -> Self {
            self.limits.termination_timeout = timeout;
            self
        }

        /// Sets how many lines of output of a command are kept (100 by default,
        /// must be positive; Python's `max_output_lines`).
        #[must_use]
        pub fn max_output_lines(mut self, lines: usize) -> Self {
            self.limits.max_output_lines = lines;
            self
        }

        /// Sets how many bytes of output of a command are kept; lines past the
        /// limit are dropped whole (no limit by default, Python's
        /// `max_output_bytes`).
        #[must_use]
        pub fn max_output_bytes(mut self, bytes: impl Into<Option<usize>>) -> Self {
            self.limits.max_output_bytes = bytes.into();
            self
        }
    };
}

/// Runs the shell directly on this computer, Python's `HostExecutionPolicy`.
/// **Not a sandbox**: commands can do anything the current user can.
///
/// Optional CPU-time and memory limits (`RLIMIT_CPU` and `RLIMIT_AS`) are set
/// before the shell starts, on Unix with the shell's `ulimit` (memory rounded
/// down to whole KiB) and therefore for everything the shell starts. They are
/// not available on Windows, where setting them is an error, as in Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostExecutionPolicy {
    pub(super) limits: Limits,
    cpu_time_seconds: Option<u64>,
    memory_bytes: Option<u64>,
    create_process_group: bool,
}

impl Default for HostExecutionPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl HostExecutionPolicy {
    /// Python's defaults: no resource limits, a process group of its own.
    pub fn new() -> Self {
        Self {
            limits: Limits::default(),
            cpu_time_seconds: None,
            memory_bytes: None,
            create_process_group: true,
        }
    }

    limit_setters!();

    /// Limits the CPU time of the shell and of each program it starts.
    #[must_use]
    pub fn cpu_time_seconds(mut self, seconds: u64) -> Self {
        self.cpu_time_seconds = Some(seconds);
        self
    }

    /// Limits the address space of the shell and of each program it starts.
    #[must_use]
    pub fn memory_bytes(mut self, bytes: u64) -> Self {
        self.memory_bytes = Some(bytes);
        self
    }

    /// Whether the shell gets a process group of its own on Unix, so that a
    /// stop or timeout ends everything it started (on by default). Without it,
    /// only the shell itself is killed. Windows always ends the whole tree.
    #[must_use]
    pub fn create_process_group(mut self, create: bool) -> Self {
        self.create_process_group = create;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.cpu_time_seconds == Some(0) {
            return Err(Error::Config("cpu_time_seconds must be positive if provided.".into()));
        }
        if self.memory_bytes == Some(0) {
            return Err(Error::Config("memory_bytes must be positive if provided.".into()));
        }
        if cfg!(not(unix)) && (self.cpu_time_seconds.is_some() || self.memory_bytes.is_some()) {
            return Err(Error::Config(
                "HostExecutionPolicy cpu/memory limits need a POSIX platform. Either remove the \
                 limits or run on a POSIX platform."
                    .into(),
            ));
        }
        Ok(())
    }

    /// The `ulimit` commands for the limits, if any.
    fn ulimit_script(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(seconds) = self.cpu_time_seconds {
            parts.push(format!("ulimit -t {seconds}"));
        }
        if let Some(bytes) = self.memory_bytes {
            parts.push(format!("ulimit -v {}", (bytes / 1024).max(1)));
        }
        if parts.is_empty() {
            return None;
        }
        parts.push("exec \"$@\"".into());
        Some(parts.join(" && "))
    }
}

/// Which sandbox of the Codex CLI to use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CodexPlatform {
    /// `linux` on Linux, `macos` on macOS; an error elsewhere.
    #[default]
    Auto,
    /// Seatbelt.
    MacOs,
    /// Landlock and seccomp.
    Linux,
}

/// Runs the shell inside the sandbox of the Codex CLI (`codex sandbox
/// <platform> [-c key=value]... -- <shell>`), Python's
/// `CodexSandboxExecutionPolicy`. Commands run on this computer within the
/// restrictions of the CLI's profile; configure them with
/// [`config_override`](Self::config_override). No resource limits of its own.
/// Starting fails if the CLI is not on `PATH` or the platform is not supported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexSandboxExecutionPolicy {
    pub(super) limits: Limits,
    binary: String,
    platform: CodexPlatform,
    config_overrides: BTreeMap<String, Value>,
}

impl Default for CodexSandboxExecutionPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl CodexSandboxExecutionPolicy {
    /// The `codex` binary, the platform detected.
    pub fn new() -> Self {
        Self {
            limits: Limits::default(),
            binary: "codex".into(),
            platform: CodexPlatform::Auto,
            config_overrides: BTreeMap::new(),
        }
    }

    limit_setters!();

    /// Sets the CLI program, found on `PATH` unless it is a path.
    #[must_use]
    pub fn binary(mut self, binary: impl Into<String>) -> Self {
        self.binary = binary.into();
        self
    }

    /// Sets the sandbox platform.
    #[must_use]
    pub fn platform(mut self, platform: CodexPlatform) -> Self {
        self.platform = platform;
        self
    }

    /// Adds a `-c key=<value as JSON>` option. Options are passed sorted by key.
    #[must_use]
    pub fn config_override(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.config_overrides.insert(key.into(), value.into());
        self
    }

    fn platform_arg(&self) -> Result<&'static str> {
        match self.platform {
            CodexPlatform::MacOs => Ok("macos"),
            CodexPlatform::Linux => Ok("linux"),
            CodexPlatform::Auto if cfg!(target_os = "linux") => Ok("linux"),
            CodexPlatform::Auto if cfg!(target_os = "macos") => Ok("macos"),
            CodexPlatform::Auto => Err(Error::Tool(
                "Codex sandbox policy could not determine a supported platform; set 'platform' \
                 explicitly."
                    .into(),
            )),
        }
    }

    /// The arguments after the binary.
    pub(super) fn args(&self, shell: &[String]) -> Result<Vec<String>> {
        let mut args = vec!["sandbox".to_owned(), self.platform_arg()?.to_owned()];
        for (key, value) in &self.config_overrides {
            args.push("-c".into());
            args.push(format!("{key}={}", python_json(value)));
        }
        args.push("--".into());
        args.extend(shell.iter().cloned());
        Ok(args)
    }
}

/// Runs the shell in a new Docker container (`docker run -i --rm ...`),
/// Python's `DockerExecutionPolicy`: one container per session, removed when
/// it ends, without network by default.
///
/// The workspace is mounted at the same path (on Windows `C:\x` becomes
/// `/c/x`) and is the working directory, unless it is a temporary one created
/// by the shell, in which case nothing is mounted and the working directory is
/// `/`. Only variables set with [`Shell::env`](super::Shell::env) reach the
/// container (as `-e`); the `docker` CLI itself gets the environment of this
/// process, so that it finds its daemon and configuration. The default image
/// is `python:3.12-alpine3.19`, which has no bash: as in Python, the default
/// shell `/bin/bash` fails in it, so give
/// [`shell_command(["/bin/sh"])`](super::Shell::shell_command) or an image with
/// bash.
///
/// How safe this is depends on the Docker daemon (rootless mode, `AppArmor` or
/// `SELinux`) and on what [`extra_run_arg`](Self::extra_run_arg) adds. A
/// command still running when its session is killed may keep its container
/// alive until it finishes, as in Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DockerExecutionPolicy {
    pub(super) limits: Limits,
    binary: String,
    image: String,
    remove_container_on_exit: bool,
    network_enabled: bool,
    extra_run_args: Vec<String>,
    memory_bytes: Option<u64>,
    cpus: Option<String>,
    read_only_rootfs: bool,
    user: Option<String>,
}

impl Default for DockerExecutionPolicy {
    fn default() -> Self {
        Self::new()
    }
}

impl DockerExecutionPolicy {
    /// Python's defaults: `docker`, `python:3.12-alpine3.19`, `--rm`, no
    /// network.
    pub fn new() -> Self {
        Self {
            limits: Limits::default(),
            binary: "docker".into(),
            image: "python:3.12-alpine3.19".into(),
            remove_container_on_exit: true,
            network_enabled: false,
            extra_run_args: Vec::new(),
            memory_bytes: None,
            cpus: None,
            read_only_rootfs: false,
            user: None,
        }
    }

    limit_setters!();

    /// Sets the CLI program, found on `PATH` unless it is a path.
    #[must_use]
    pub fn binary(mut self, binary: impl Into<String>) -> Self {
        self.binary = binary.into();
        self
    }

    /// Sets the image.
    #[must_use]
    pub fn image(mut self, image: impl Into<String>) -> Self {
        self.image = image.into();
        self
    }

    /// Whether the container is removed when it stops (`--rm`, on by default).
    #[must_use]
    pub fn remove_container_on_exit(mut self, remove: bool) -> Self {
        self.remove_container_on_exit = remove;
        self
    }

    /// Whether the container has a network (off by default: `--network none`).
    #[must_use]
    pub fn network_enabled(mut self, enabled: bool) -> Self {
        self.network_enabled = enabled;
        self
    }

    /// Adds an argument to `docker run`, before the image. Review these: they
    /// can add volumes or capabilities.
    #[must_use]
    pub fn extra_run_arg(mut self, arg: impl Into<String>) -> Self {
        self.extra_run_args.push(arg.into());
        self
    }

    /// Limits the container's memory (`--memory <bytes>`).
    #[must_use]
    pub fn memory_bytes(mut self, bytes: u64) -> Self {
        self.memory_bytes = Some(bytes);
        self
    }

    /// Limits the container's CPUs (`--cpus`, such as `"1.5"`).
    #[must_use]
    pub fn cpus(mut self, cpus: impl Into<String>) -> Self {
        self.cpus = Some(cpus.into());
        self
    }

    /// Makes the container's root file system read-only (`--read-only`).
    #[must_use]
    pub fn read_only_rootfs(mut self, read_only: bool) -> Self {
        self.read_only_rootfs = read_only;
        self
    }

    /// Runs as this user (`--user`, such as `"1000:1000"`).
    #[must_use]
    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    fn validate(&self) -> Result<()> {
        let bad = |message: &str| Err(Error::Config(message.to_owned()));
        if self.memory_bytes == Some(0) {
            return bad("memory_bytes must be positive if provided.");
        }
        if self.cpus.as_deref().is_some_and(|cpus| cpus.trim().is_empty()) {
            return bad("cpus must be a non-empty string when provided.");
        }
        if self.user.as_deref().is_some_and(|user| user.trim().is_empty()) {
            return bad("user must be a non-empty string when provided.");
        }
        let plain = |value: &str| !value.chars().any(|c| c.is_control() || c.is_whitespace());
        if self.image.is_empty() || self.image.starts_with('-') || !plain(&self.image) {
            return Err(Error::Config(format!("bad Docker image: {:?}", self.image)));
        }
        for value in self.cpus.iter().chain(&self.user) {
            if !plain(value.trim()) || value.trim().starts_with('-') {
                return Err(Error::Config(format!("bad Docker option value: {value:?}")));
            }
        }
        if self.extra_run_args.iter().any(|arg| arg.contains('\0')) {
            return bad("extra_run_args must not contain NUL characters.");
        }
        Ok(())
    }

    /// The arguments after the binary, Python's `_build_command`, for a
    /// workspace on a host of the given kind.
    pub(super) fn args(
        &self,
        workspace: &Path,
        env: &BTreeMap<String, String>,
        shell: &[String],
        windows_host: bool,
    ) -> Result<Vec<String>> {
        let mut args: Vec<String> = vec!["run".into(), "-i".into()];
        if self.remove_container_on_exit {
            args.push("--rm".into());
        }
        if !self.network_enabled {
            args.extend(["--network".into(), "none".into()]);
        }
        if let Some(bytes) = self.memory_bytes {
            args.extend(["--memory".into(), bytes.to_string()]);
        }
        if should_mount(workspace) {
            let host = workspace.to_str().ok_or_else(|| {
                Error::Config(format!("the workspace path is not UTF-8: {}", workspace.display()))
            })?;
            let target = container_path(host, windows_host)?;
            args.extend(["-v".into(), format!("{host}:{target}"), "-w".into(), target]);
        } else {
            args.extend(["-w".into(), "/".into()]);
        }
        if self.read_only_rootfs {
            args.push("--read-only".into());
        }
        for (key, value) in env {
            if key.is_empty() || key.contains(['=', '\0']) || value.contains('\0') {
                return Err(Error::Config(format!("bad environment variable: {key:?}")));
            }
            args.extend(["-e".into(), format!("{key}={value}")]);
        }
        if let Some(cpus) = &self.cpus {
            args.extend(["--cpus".into(), cpus.clone()]);
        }
        if let Some(user) = &self.user {
            args.extend(["--user".into(), user.clone()]);
        }
        args.extend(self.extra_run_args.iter().cloned());
        args.push(self.image.clone());
        args.extend(shell.iter().cloned());
        Ok(args)
    }
}

/// Python's `_should_mount_workspace`: everything but the shell's own
/// temporary workspaces.
fn should_mount(workspace: &Path) -> bool {
    !workspace
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with(SHELL_TEMP_PREFIX))
}

/// Where a host directory is mounted: the same path, or `/c/x` for `C:\x`.
/// Paths that would make the `-v` value ambiguous are refused.
fn container_path(host: &str, windows_host: bool) -> Result<String> {
    let refuse = || Err(Error::Config(format!("cannot mount the workspace {host:?} in Docker")));
    if host.contains(['\0', '\n', '\r']) {
        return refuse();
    }
    if !windows_host {
        if !host.starts_with('/') || host.contains(':') {
            return refuse();
        }
        return Ok(host.to_owned());
    }
    let path = host.strip_prefix(r"\\?\").unwrap_or(host);
    let mut chars = path.chars();
    let (Some(drive), Some(':')) = (chars.next(), chars.next()) else { return refuse() };
    let rest: String = chars.collect();
    if !drive.is_ascii_alphabetic() || rest.contains(':') || !rest.starts_with(['\\', '/']) {
        return refuse();
    }
    let rest = rest.replace('\\', "/");
    let rest = rest.trim_end_matches('/');
    Ok(format!("/{}{rest}", drive.to_ascii_lowercase()))
}

/// Where the commands of a [`Shell`](super::Shell) run, Python's
/// `execution_policy`. Each policy also carries the time and output limits.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutionPolicy {
    /// Directly on this computer. **Not a sandbox.** The default.
    Host(HostExecutionPolicy),
    /// In a Docker container.
    Docker(DockerExecutionPolicy),
    /// In the sandbox of the Codex CLI.
    CodexSandbox(CodexSandboxExecutionPolicy),
}

impl Default for ExecutionPolicy {
    fn default() -> Self {
        Self::Host(HostExecutionPolicy::new())
    }
}

impl From<HostExecutionPolicy> for ExecutionPolicy {
    fn from(policy: HostExecutionPolicy) -> Self {
        Self::Host(policy)
    }
}

impl From<DockerExecutionPolicy> for ExecutionPolicy {
    fn from(policy: DockerExecutionPolicy) -> Self {
        Self::Docker(policy)
    }
}

impl From<CodexSandboxExecutionPolicy> for ExecutionPolicy {
    fn from(policy: CodexSandboxExecutionPolicy) -> Self {
        Self::CodexSandbox(policy)
    }
}

/// How the process that runs the shell is started.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Launch {
    pub(super) program: PathBuf,
    pub(super) args: Vec<String>,
    /// Whether the program gets the environment of this process instead of the
    /// shell's.
    pub(super) host_env: bool,
    pub(super) process_group: bool,
}

impl ExecutionPolicy {
    pub(super) fn limits(&self) -> &Limits {
        match self {
            Self::Host(policy) => &policy.limits,
            Self::Docker(policy) => &policy.limits,
            Self::CodexSandbox(policy) => &policy.limits,
        }
    }

    pub(super) fn limits_mut(&mut self) -> &mut Limits {
        match self {
            Self::Host(policy) => &mut policy.limits,
            Self::Docker(policy) => &mut policy.limits,
            Self::CodexSandbox(policy) => &mut policy.limits,
        }
    }

    /// Python's `__post_init__` checks.
    pub(super) fn validate(&self) -> Result<()> {
        if self.limits().max_output_lines == 0 {
            return Err(Error::Config("max_output_lines must be positive.".into()));
        }
        match self {
            Self::Host(policy) => policy.validate(),
            Self::Docker(policy) => policy.validate(),
            Self::CodexSandbox(policy) => {
                if policy.binary.is_empty() {
                    return Err(Error::Config("the Codex binary must not be empty".into()));
                }
                Ok(())
            }
        }
    }

    /// The default shell when none is given: Python's `("/bin/bash",)`
    /// whatever the policy and platform (on Windows it is not found, and
    /// the session fails to start as Python's `FileNotFoundError` makes it).
    pub(super) fn default_shell(&self) -> Vec<String> {
        vec!["/bin/bash".into()]
    }

    /// How to start a shell, Python's `spawn`.
    pub(super) fn launch(
        &self,
        workspace: &Path,
        env: &BTreeMap<String, String>,
        shell: &[String],
    ) -> Result<Launch> {
        self.validate()?;
        let Some((program, args)) = shell.split_first() else {
            return Err(Error::Config("Shell command must contain at least one argument.".into()));
        };
        Ok(match self {
            Self::Host(policy) => match policy.ulimit_script() {
                Some(script) if cfg!(unix) => {
                    let mut all = vec!["-c".to_owned(), script, "langchain-shell".to_owned()];
                    all.extend(shell.iter().cloned());
                    Launch {
                        program: "/bin/sh".into(),
                        args: all,
                        host_env: false,
                        process_group: policy.create_process_group,
                    }
                }
                _ => Launch {
                    program: program.into(),
                    args: args.to_vec(),
                    host_env: false,
                    process_group: policy.create_process_group,
                },
            },
            Self::Docker(policy) => {
                let binary = which(&policy.binary).ok_or_else(|| {
                    Error::Tool(format!(
                        "Docker execution policy requires the '{}' CLI to be installed and \
                         available on PATH.",
                        policy.binary
                    ))
                })?;
                Launch {
                    program: binary,
                    args: policy.args(workspace, env, shell, cfg!(windows))?,
                    host_env: true,
                    process_group: true,
                }
            }
            Self::CodexSandbox(policy) => {
                let binary = which(&policy.binary).ok_or_else(|| {
                    Error::Tool(format!(
                        "Codex sandbox policy requires the '{}' CLI to be installed and \
                         available on PATH.",
                        policy.binary
                    ))
                })?;
                Launch {
                    program: binary,
                    args: policy.args(shell)?,
                    host_env: false,
                    process_group: true,
                }
            }
        })
    }
}

/// `cmd.exe` on Windows, otherwise bash without start-up files, or `sh`.
#[cfg(test)]
pub(super) fn host_shell() -> Vec<String> {
    if cfg!(windows) {
        let program = std::env::var("ComSpec").unwrap_or_else(|_| {
            let system = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
            format!(r"{system}\System32\cmd.exe")
        });
        // Without echo or prompt, and without AutoRun commands.
        vec![program, "/Q".into(), "/D".into()]
    } else if Path::new("/bin/bash").exists() {
        vec!["/bin/bash".into(), "--noprofile".into(), "--norc".into()]
    } else {
        vec!["/bin/sh".into()]
    }
}

/// Python's `shutil.which`: a program on `PATH` (with `PATHEXT` on Windows),
/// or the path itself if it has a directory part.
pub(super) fn which(program: &str) -> Option<PathBuf> {
    if program.is_empty() {
        return None;
    }
    let extensions: Vec<String> = if cfg!(windows) {
        let pathext = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        let mut all = vec![String::new()];
        all.extend(pathext.split(';').filter(|e| !e.is_empty()).map(str::to_owned));
        all
    } else {
        vec![String::new()]
    };
    let candidates = |base: PathBuf| {
        extensions.iter().map(move |ext| {
            let mut path = base.clone().into_os_string();
            path.push(ext);
            PathBuf::from(path)
        })
    };
    if program.contains(['/', '\\']) {
        return candidates(PathBuf::from(program)).find(|path| executable(path));
    }
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .filter(|dir| !dir.as_os_str().is_empty())
        .flat_map(|dir| candidates(dir.join(program)))
        .find(|path| executable(path))
}

#[cfg(unix)]
fn executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    path.metadata().is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

#[cfg(not(unix))]
fn executable(path: &Path) -> bool {
    path.is_file()
}

/// A value as Python's `json.dumps` writes it: `", "` and `": "` between
/// items, non-ASCII escaped.
pub(super) fn python_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => out.push_str(&number.to_string()),
        Value::String(text) => write_string(text, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_string(key, out);
                out.push_str(": ");
                write_json(item, out);
            }
            out.push('}');
        }
    }
}

fn write_string(text: &str, out: &mut String) {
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
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn docker_arguments_follow_python() {
        let shell = strings(&["/bin/sh"]);
        let env = BTreeMap::from([("A".to_owned(), "1 2".to_owned())]);
        let temp = std::env::temp_dir().join(format!("{SHELL_TEMP_PREFIX}abc"));
        let args = DockerExecutionPolicy::new().args(&temp, &env, &shell, false).unwrap();
        assert_eq!(
            args,
            strings(&[
                "run",
                "-i",
                "--rm",
                "--network",
                "none",
                "-w",
                "/",
                "-e",
                "A=1 2",
                "python:3.12-alpine3.19",
                "/bin/sh"
            ])
        );
        let policy = DockerExecutionPolicy::new()
            .image("debian:bookworm-slim")
            .remove_container_on_exit(false)
            .network_enabled(true)
            .memory_bytes(1 << 28)
            .cpus("1.5")
            .user("1000:1000")
            .read_only_rootfs(true)
            .extra_run_arg("--pids-limit=64");
        let args = policy.args(Path::new("/work/dir"), &BTreeMap::new(), &shell, false).unwrap();
        assert_eq!(
            args,
            strings(&[
                "run",
                "-i",
                "--memory",
                "268435456",
                "-v",
                "/work/dir:/work/dir",
                "-w",
                "/work/dir",
                "--read-only",
                "--cpus",
                "1.5",
                "--user",
                "1000:1000",
                "--pids-limit=64",
                "debian:bookworm-slim",
                "/bin/sh"
            ])
        );
        let windows = policy.args(Path::new(r"C:\Users\me\work"), &BTreeMap::new(), &shell, true);
        let windows = windows.unwrap();
        assert!(
            windows.windows(2).any(|w| w == strings(&["-v", r"C:\Users\me\work:/c/Users/me/work"]))
        );
        assert!(windows.windows(2).any(|w| w == strings(&["-w", "/c/Users/me/work"])));
    }

    #[test]
    fn docker_values_are_checked() {
        let shell = strings(&["/bin/sh"]);
        let none = BTreeMap::new();
        for policy in [
            DockerExecutionPolicy::new().image("--privileged"),
            DockerExecutionPolicy::new().image("alpine latest"),
            DockerExecutionPolicy::new().image(""),
            DockerExecutionPolicy::new().cpus(" "),
            DockerExecutionPolicy::new().user(""),
            DockerExecutionPolicy::new().memory_bytes(0),
        ] {
            assert!(ExecutionPolicy::from(policy).validate().is_err());
        }
        let policy = DockerExecutionPolicy::new();
        assert!(policy.args(Path::new("/a:b"), &none, &shell, false).is_err());
        assert!(policy.args(Path::new("relative"), &none, &shell, false).is_err());
        assert!(policy.args(Path::new(r"\\server\share"), &none, &shell, true).is_err());
        let bad_env = BTreeMap::from([("A=B".to_owned(), "x".to_owned())]);
        assert!(policy.args(Path::new("/w"), &bad_env, &shell, false).is_err());
        let zero_lines = DockerExecutionPolicy::new().max_output_lines(0);
        assert!(ExecutionPolicy::from(zero_lines).validate().is_err());
    }

    #[test]
    fn codex_arguments_follow_python() {
        let policy = CodexSandboxExecutionPolicy::new()
            .platform(CodexPlatform::Linux)
            .config_override("sandbox_permissions", json!(["disk-full-read-access"]))
            .config_override("a", json!({"x": 1, "y": "é"}));
        let args = policy.args(&strings(&["/bin/bash"])).unwrap();
        assert_eq!(
            args,
            strings(&[
                "sandbox",
                "linux",
                "-c",
                r#"a={"x": 1, "y": "\u00e9"}"#,
                "-c",
                r#"sandbox_permissions=["disk-full-read-access"]"#,
                "--",
                "/bin/bash"
            ])
        );
        let auto = CodexSandboxExecutionPolicy::new().args(&strings(&["sh"]));
        if cfg!(any(target_os = "linux", target_os = "macos")) {
            assert!(auto.is_ok());
        } else {
            assert!(auto.unwrap_err().to_string().contains("set 'platform' explicitly"));
        }
        let missing =
            ExecutionPolicy::from(CodexSandboxExecutionPolicy::new().binary("no-such-codex-cli-x"));
        let error =
            missing.launch(Path::new("."), &BTreeMap::new(), &strings(&["sh"])).unwrap_err();
        assert!(error.to_string().contains("'no-such-codex-cli-x' CLI"), "{error}");
    }

    #[test]
    fn host_limits_use_ulimit_on_unix_and_fail_elsewhere() {
        let policy =
            HostExecutionPolicy::new().cpu_time_seconds(5).memory_bytes(10 * 1024 * 1024 + 5);
        assert_eq!(
            policy.ulimit_script().unwrap(),
            "ulimit -t 5 && ulimit -v 10240 && exec \"$@\""
        );
        let policy = ExecutionPolicy::from(policy);
        let launched = policy.launch(Path::new("."), &BTreeMap::new(), &strings(&["/bin/bash"]));
        if cfg!(unix) {
            let launch = launched.unwrap();
            assert_eq!(launch.program, PathBuf::from("/bin/sh"));
            assert_eq!(launch.args[2..], strings(&["langchain-shell", "/bin/bash"]));
        } else {
            assert!(launched.unwrap_err().to_string().contains("POSIX"));
        }
        assert!(
            ExecutionPolicy::from(HostExecutionPolicy::new().cpu_time_seconds(0))
                .validate()
                .is_err()
        );
        let plain = ExecutionPolicy::default();
        let launch =
            plain.launch(Path::new("."), &BTreeMap::new(), &strings(&["x", "-y"])).unwrap();
        assert_eq!((launch.program, launch.args), (PathBuf::from("x"), strings(&["-y"])));
    }

    #[test]
    fn python_json_matches_json_dumps() {
        assert_eq!(python_json(&json!([1, true, null, "a\"b\n"])), r#"[1, true, null, "a\"b\n"]"#);
        assert_eq!(python_json(&json!("😀")), r#""\ud83d\ude00""#);
    }
}
