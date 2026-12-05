//! Running commands on this machine.
//!
//! [`UnsandboxedShell`] is the engine of
//! [`LocalShellBackend`](crate::backends::LocalShellBackend). Commands reach
//! the model through the `execute` tool, which exists only when the backend is
//! a [`SandboxBackend`](crate::backends::SandboxBackend).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use langchain::{Error, Result};
use tokio::io::{AsyncRead, AsyncReadExt};
use tokio::process::Command;

use crate::backends::CommandRunner;

/// Result of a command.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecuteResponse {
    /// Standard output followed by standard error.
    pub output: String,
    /// Exit code, if the command ended by itself.
    pub exit_code: Option<i32>,
    /// Whether output was left out because there was too much.
    pub truncated: bool,
}

/// Runs commands directly on this machine.
///
/// **This is not a sandbox.** A command can do everything the current user can:
/// read any file, use the network, and hide processes. Use it only with a
/// person approving each command, or inside a container. File permissions do not
/// apply to commands.
#[derive(Debug, Clone)]
pub struct UnsandboxedShell {
    dir: PathBuf,
    timeout: Duration,
    max_output_bytes: usize,
    inherit_env: bool,
    allowed_env: Vec<String>,
    env: BTreeMap<String, String>,
}

/// Enough to find and start programs, but no credentials.
const ENVIRONMENT: [&str; 12] = [
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "TMPDIR",
    "TEMP",
    "TMP",
    "SystemRoot",
    "SystemDrive",
    "ComSpec",
    "PATHEXT",
    "USERPROFILE",
];

impl UnsandboxedShell {
    /// Runs commands in `dir`, for at most two minutes each, keeping at most
    /// 100,000 bytes of output.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            timeout: Duration::from_secs(120),
            max_output_bytes: 100_000,
            inherit_env: false,
            allowed_env: ENVIRONMENT.map(str::to_owned).to_vec(),
            env: BTreeMap::new(),
        }
    }

    /// Sets the longest time a command may take when the call names none.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Sets how much output is kept.
    #[must_use]
    pub fn with_max_output_bytes(mut self, bytes: usize) -> Self {
        self.max_output_bytes = bytes;
        self
    }

    /// Passes the whole environment of this process on, including any secrets
    /// in it. By default only a few variables needed to start programs are.
    #[must_use]
    pub fn inherit_env(mut self) -> Self {
        self.inherit_env = true;
        self
    }

    /// Also passes these variables of this process on.
    #[must_use]
    pub fn allow_env<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        self.allowed_env.extend(names.into_iter().map(str::to_owned));
        self
    }

    /// Sets a variable for every command.
    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.insert(name.into(), value.into());
        self
    }

    /// The default time limit.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    fn environment(&self) -> Vec<(OsString, OsString)> {
        let mut all: Vec<(OsString, OsString)> = if self.inherit_env {
            std::env::vars_os().collect()
        } else {
            let value = |key: &String| Some((key.into(), std::env::var_os(key)?));
            self.allowed_env.iter().filter_map(value).collect()
        };
        all.extend(self.env.iter().map(|(key, value)| (key.into(), value.into())));
        all
    }

    /// Runs a command and waits for it, at most `timeout` or the default. A
    /// command that takes too long is stopped with everything it started; its
    /// output so far is returned without an exit code.
    pub async fn run(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        let failed = |e: std::io::Error| Error::Tool(format!("the command failed: {}", e.kind()));
        let timeout = timeout.unwrap_or(self.timeout);
        let mut child = shell(command)
            .current_dir(&self.dir)
            .env_clear()
            .envs(self.environment())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(failed)?;
        // Dropped before the child, whose programs could not be found afterwards.
        let mut tree = KillTree(child.id());
        let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
        let (mut output, mut errors) = (Vec::new(), Vec::new());
        let max = self.max_output_bytes;
        let run = async {
            tokio::try_join!(
                capture(stdout, max, &mut output),
                capture(stderr, max, &mut errors),
                child.wait(),
            )
        };
        let finished = tokio::time::timeout(timeout, run).await;
        let (mut truncated, code, note) = match finished {
            Ok(result) => {
                let (out_cut, err_cut, status) = result.map_err(failed)?;
                tree.0 = None;
                (out_cut || err_cut, status.code(), None)
            }
            Err(_) => {
                let note = format!(
                    "[the command took longer than {} seconds and was stopped]",
                    timeout.as_secs_f64()
                );
                (false, None, Some(note))
            }
        };
        output.extend(errors);
        let mut output = String::from_utf8_lossy(&output).into_owned();
        if output.len() > max {
            output.truncate(output.floor_char_boundary(max));
            truncated = true;
        }
        if let Some(note) = note {
            if !output.is_empty() && !output.ends_with('\n') {
                output.push('\n');
            }
            output.push_str(&note);
        }
        Ok(ExecuteResponse { output, exit_code: code, truncated })
    }
}

#[async_trait]
impl CommandRunner for UnsandboxedShell {
    fn id(&self) -> &str {
        "local"
    }

    async fn execute(&self, command: &str, timeout: Option<Duration>) -> Result<ExecuteResponse> {
        self.run(command, timeout).await
    }
}

#[cfg(windows)]
fn shell(command: &str) -> Command {
    let mut shell = Command::new("cmd.exe");
    // `cmd` has its own quoting rules; pass the text on unchanged.
    shell.raw_arg("/D /S /C \"").raw_arg(command).raw_arg("\"");
    shell
}

#[cfg(not(windows))]
fn shell(command: &str) -> Command {
    let mut shell = Command::new("/bin/sh");
    // A group of its own, so that everything it starts can be stopped.
    shell.arg("-c").arg(command).process_group(0);
    shell
}

/// Stops a command and the programs it started, unless it ended by itself.
struct KillTree(Option<u32>);

impl Drop for KillTree {
    fn drop(&mut self) {
        let Some(id) = self.0 else { return };
        let mut kill = if cfg!(windows) {
            let system = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
            let program = PathBuf::from(system).join("System32/taskkill.exe");
            let mut kill = std::process::Command::new(program);
            kill.args(["/F", "/T", "/PID", &id.to_string()]);
            kill
        } else {
            let mut kill = std::process::Command::new("/bin/kill");
            kill.args(["-KILL", "--", &format!("-{id}")]);
            kill
        };
        // If this fails, the shell itself is still stopped by `kill_on_drop`.
        let _ = kill.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).status();
    }
}

/// Keeps the beginning and reads the rest, so that the command is not blocked.
/// Returns whether anything was left out.
async fn capture(
    stream: Option<impl AsyncRead + Unpin>,
    max: usize,
    kept: &mut Vec<u8>,
) -> std::io::Result<bool> {
    let mut cut = false;
    if let Some(mut stream) = stream {
        let mut buffer = [0; 8192];
        loop {
            let read = stream.read(&mut buffer).await?;
            if read == 0 {
                break;
            }
            let room = max.saturating_sub(kept.len());
            cut |= read > room;
            kept.extend_from_slice(&buffer[..read.min(room)]);
        }
    }
    Ok(cut)
}
