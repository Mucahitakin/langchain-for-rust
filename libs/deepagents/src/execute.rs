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

/// What Windows itself needs in the environment of a program: without
/// `SystemRoot`, `cmd.exe` cannot load system libraries and fails to start.
/// Elsewhere nothing is needed.
const PLATFORM_ENVIRONMENT: &[&str] = if cfg!(windows) { &["SystemRoot"] } else { &[] };

impl UnsandboxedShell {
    /// Runs commands in `dir`, for at most two minutes each, keeping at most
    /// 100,000 bytes of output.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            timeout: Duration::from_secs(120),
            max_output_bytes: 100_000,
            inherit_env: false,
            allowed_env: PLATFORM_ENVIRONMENT.iter().map(|name| (*name).to_owned()).collect(),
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
    /// in it, Python's `inherit_env=True`. By default commands get only the
    /// variables set with [`env`](Self::env), as with Python's default
    /// `inherit_env=False` (`env={}`): no `PATH` or `HOME`; `/bin/sh` then
    /// uses a default `PATH` of its own. On Windows `SystemRoot` is passed on
    /// as well, since Windows programs cannot start without it.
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
        let timeout = timeout.unwrap_or(self.timeout);
        let ran = self
            .spawn(command, timeout, self.max_output_bytes)
            .await
            .map_err(|e| Error::Tool(format!("the command failed: {}", e.kind())))?;
        let (mut truncated, code, note) = if ran.timed_out {
            let note = format!(
                "[the command took longer than {} seconds and was stopped]",
                timeout.as_secs_f64()
            );
            (false, None, Some(note))
        } else {
            (ran.cut, ran.code, None)
        };
        let mut output = ran.stdout;
        output.extend(ran.stderr);
        let max = self.max_output_bytes;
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

    /// Runs a command the way Python's `LocalShellBackend.execute` does and
    /// reports it in the same words: standard error lines prefixed with
    /// `[stderr] `, `<no output>` when there is none, `Exit code: N` after a
    /// failure, and exit code 124 with an explanation after a timeout.
    pub async fn run_like_python(
        &self,
        command: &str,
        timeout: Option<Duration>,
    ) -> Result<ExecuteResponse> {
        if command.is_empty() {
            return Ok(ExecuteResponse {
                output: "Error: Command must be a non-empty string.".into(),
                exit_code: Some(1),
                truncated: false,
            });
        }
        let effective = timeout.unwrap_or(self.timeout);
        if effective.is_zero() {
            return Err(Error::InvalidInput(format!(
                "timeout must be positive, got {}",
                seconds(effective)
            )));
        }
        let ran =
            match self.spawn(command, effective, self.max_output_bytes.saturating_mul(2)).await {
                Ok(ran) => ran,
                // Python reports the exception by its class and text.
                Err(error) => {
                    return Ok(ExecuteResponse {
                        output: format!(
                            "Error executing command ({}): {}",
                            python_exception(&error),
                            python_os_error_text(&error)
                        ),
                        exit_code: Some(1),
                        truncated: false,
                    });
                }
            };
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).replace("\r\n", "\n");
        let (stdout, stderr) = (text(&ran.stdout), text(&ran.stderr));
        if ran.timed_out {
            let secs = seconds(effective);
            let mut message = if timeout.is_some() {
                format!(
                    "Error: Command timed out after {secs} seconds (custom timeout). The command \
                     may be stuck or require more time."
                )
            } else {
                format!(
                    "Error: Command timed out after {secs} seconds. For long-running commands, \
                     re-run using the timeout parameter."
                )
            };
            let mut truncated = false;
            if !stdout.is_empty() || !stderr.is_empty() {
                let (partial, cut) = self.combine(&stdout, &stderr, ran.cut);
                truncated = cut;
                message = format!("{message}\n\nOutput before the timeout:\n{partial}");
            }
            return Ok(ExecuteResponse { output: message, exit_code: Some(124), truncated });
        }
        let (mut output, truncated) = self.combine(&stdout, &stderr, ran.cut);
        // Python's `returncode`: `-N` for a command stopped by signal `N`.
        let code = ran.code.or(ran.signal.map(|signal| -signal)).unwrap_or(-1);
        if code != 0 {
            output = format!("{}\n\nExit code: {code}", output.trim_end());
        }
        Ok(ExecuteResponse { output, exit_code: Some(code), truncated })
    }

    /// Python's `LocalShellBackend._combine_output`.
    fn combine(&self, stdout: &str, stderr: &str, cut: bool) -> (String, bool) {
        let mut parts: Vec<String> = Vec::new();
        if !stdout.is_empty() {
            parts.push(stdout.to_owned());
        }
        if !stderr.is_empty() {
            parts.extend(stderr.trim().split('\n').map(|line| format!("[stderr] {line}")));
        }
        let output = if parts.is_empty() { "<no output>".to_owned() } else { parts.join("\n") };
        let max = self.max_output_bytes;
        if output.len() > max || cut {
            let kept = &output[..output.floor_char_boundary(max)];
            return (format!("{kept}\n\n... Output truncated at {max} bytes."), true);
        }
        (output, false)
    }

    /// Starts a command and waits for it, at most `timeout`.
    async fn spawn(&self, command: &str, timeout: Duration, max: usize) -> std::io::Result<Ran> {
        let mut child = shell(command)
            .current_dir(&self.dir)
            .env_clear()
            .envs(self.environment())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        // Dropped before the child, whose programs could not be found afterwards.
        let mut tree = KillTree(child.id());
        let (stdout, stderr) = (child.stdout.take(), child.stderr.take());
        let (mut output, mut errors) = (Vec::new(), Vec::new());
        let run = async {
            tokio::try_join!(
                capture(stdout, max, &mut output),
                capture(stderr, max, &mut errors),
                child.wait(),
            )
        };
        let finished = tokio::time::timeout(timeout, run).await;
        let (cut, code, signal, timed_out) = match finished {
            Ok(result) => {
                let (out_cut, err_cut, status) = result?;
                tree.0 = None;
                (out_cut || err_cut, status.code(), exit_signal(status), false)
            }
            Err(_) => (false, None, None, true),
        };
        Ok(Ran { stdout: output, stderr: errors, code, signal, cut, timed_out })
    }
}

/// What a command printed and how it ended.
struct Ran {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    code: Option<i32>,
    /// The signal that stopped it, if one did.
    signal: Option<i32>,
    /// Whether output was left out.
    cut: bool,
    timed_out: bool,
}

/// The signal that ended a process.
#[cfg(unix)]
fn exit_signal(status: std::process::ExitStatus) -> Option<i32> {
    use std::os::unix::process::ExitStatusExt;
    status.signal()
}

/// Windows has no signals.
#[cfg(not(unix))]
fn exit_signal(_: std::process::ExitStatus) -> Option<i32> {
    None
}

/// The class of the exception Python raises for an operating system error,
/// as `OSError` picks its subclass from `errno`.
fn python_exception(error: &std::io::Error) -> &'static str {
    use std::io::ErrorKind;
    match error.kind() {
        ErrorKind::NotFound => "FileNotFoundError",
        ErrorKind::PermissionDenied => "PermissionError",
        ErrorKind::AlreadyExists => "FileExistsError",
        ErrorKind::NotADirectory => "NotADirectoryError",
        ErrorKind::IsADirectory => "IsADirectoryError",
        ErrorKind::Interrupted => "InterruptedError",
        ErrorKind::TimedOut => "TimeoutError",
        ErrorKind::WouldBlock => "BlockingIOError",
        ErrorKind::BrokenPipe => "BrokenPipeError",
        ErrorKind::ConnectionRefused => "ConnectionRefusedError",
        ErrorKind::ConnectionReset => "ConnectionResetError",
        ErrorKind::ConnectionAborted => "ConnectionAbortedError",
        ErrorKind::OutOfMemory => "MemoryError",
        _ => "OSError",
    }
}

/// The text of an operating system error as Python's `str(OSError)` writes
/// it: `[Errno N] text`, or `[WinError N] text` on Windows, without the
/// trailing period Windows puts there. The file name Python may add is not
/// known here.
fn python_os_error_text(error: &std::io::Error) -> String {
    let Some(code) = error.raw_os_error() else { return error.to_string() };
    let text = error.to_string();
    let suffix = format!(" (os error {code})");
    let text = text.strip_suffix(&suffix).unwrap_or(&text);
    if cfg!(windows) {
        format!(
            "[WinError {code}] {}",
            text.trim_end_matches(|c: char| c == '.' || c.is_whitespace())
        )
    } else {
        format!("[Errno {code}] {text}")
    }
}

/// Seconds as Python prints an `int` or a `float`.
fn seconds(duration: Duration) -> String {
    if duration.subsec_nanos() == 0 {
        duration.as_secs().to_string()
    } else {
        duration.as_secs_f64().to_string()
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
    // One argument, so that no spaces are added around the command.
    shell.raw_arg(format!("/D /S /C \"{command}\""));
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_read_like_python_exceptions() {
        use std::io::{Error as IoError, ErrorKind};
        assert_eq!(python_exception(&IoError::from(ErrorKind::NotFound)), "FileNotFoundError");
        assert_eq!(
            python_exception(&IoError::from(ErrorKind::PermissionDenied)),
            "PermissionError"
        );
        assert_eq!(python_exception(&IoError::from(ErrorKind::InvalidInput)), "OSError");
        let missing = IoError::from_raw_os_error(2);
        let text = python_os_error_text(&missing);
        if cfg!(windows) {
            // The text is in the language of the system.
            assert!(text.starts_with("[WinError 2] ") && !text.ends_with('.'), "{text}");
            assert!(!text.contains("os error"), "{text}");
        } else {
            assert!(text.starts_with("[Errno 2] ") && !text.contains("os error"), "{text}");
        }
        assert_eq!(python_os_error_text(&IoError::other("boom")), "boom");
    }

    #[tokio::test]
    async fn commands_that_cannot_start_are_reported_like_python() {
        let missing = std::env::temp_dir().join(format!("missing-{:x}", fastrand::u64(..)));
        let shell = UnsandboxedShell::new(missing);
        let response = shell.run_like_python("echo hi", None).await.unwrap();
        assert_eq!(response.exit_code, Some(1));
        assert!(response.output.starts_with("Error executing command ("), "{}", response.output);
        assert!(response.output.contains("Error): ["), "{}", response.output);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn commands_stopped_by_a_signal_exit_with_its_negative_like_python() {
        let shell = UnsandboxedShell::new(std::env::temp_dir());
        let response = shell.run_like_python("kill -9 $$", None).await.unwrap();
        assert_eq!(response.exit_code, Some(-9));
        assert!(response.output.ends_with("\n\nExit code: -9"), "{}", response.output);
    }
}
