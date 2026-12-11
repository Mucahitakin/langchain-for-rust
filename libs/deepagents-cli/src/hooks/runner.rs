//! Running one command handler, Python's `deepagents_code.hooks.runner`
//! and `hooks.env`.

use std::path::Path;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, Command};

use super::config::{HooksSource, LegacyAdapter, legacy_payload};
use super::models::HookDiagnostic;
use super::wire::{WireOutput, validate_wire_output};

/// Python's `MAX_HOOK_OUTPUT_BYTES`.
pub const MAX_HOOK_OUTPUT_BYTES: usize = 100_000;
const READ_CHUNK_BYTES: usize = 8192;
const BLOCKING_EXIT_CODE: i32 = 2;
const TERMINATE_WAIT: Duration = Duration::from_secs(2);
const SECRET_NAME_MARKERS: [&str; 5] = ["KEY", "TOKEN", "SECRET", "PASSWORD", "APIKEY"];

/// The outcome of one handler, Python's `HandlerResult`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct HandlerResult {
    /// The handler id, `Event:group:index`.
    pub handler_id: String,
    /// Validated JSON output.
    pub output: Option<WireOutput>,
    /// Diagnostics.
    pub diagnostics: Vec<HookDiagnostic>,
    /// Stdout that is not JSON, stripped.
    pub plain_output: Option<String>,
    /// Whether a `PreToolUse` failure of this handler denies the call.
    pub deny_on_error: bool,
}

/// What to launch.
#[derive(Debug, Clone)]
pub struct Launch<'a> {
    /// Handler id.
    pub id: &'a str,
    /// Shell command.
    pub command: &'a str,
    /// Direct argv, run without a shell.
    pub argv: Option<&'a [String]>,
    /// The handler's own timeout.
    pub timeout: Option<f64>,
    /// The in-process legacy adapter.
    pub legacy: Option<&'a LegacyAdapter>,
}

/// Python's `_is_secret_env`.
pub fn is_secret_env(name: &str) -> bool {
    let upper = name.to_uppercase();
    SECRET_NAME_MARKERS.iter().any(|marker| upper.contains(marker))
}

/// The process environment without secret-looking variables, Python's
/// `sanitize_hook_environ`.
pub fn sanitize_hook_environ() -> Vec<(String, String)> {
    std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .filter(|(key, _)| !is_secret_env(key))
        .collect()
}

/// The environment of a handler from `source`: sanitized, then the
/// plugin's variables.
pub fn handler_environ(source: &HooksSource) -> Vec<(String, String)> {
    let mut env = sanitize_hook_environ();
    for (key, value) in source.env() {
        env.retain(|(k, _)| k != key);
        env.push((key.clone(), value.clone()));
    }
    env
}

/// Python's `f"{value:g}"`.
pub fn format_g(value: f64) -> String {
    if !value.is_finite() {
        return if value.is_nan() {
            "nan".into()
        } else if value > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    if value == 0.0 {
        return "0".into();
    }
    let sci = format!("{value:.5e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let trim = |text: String| {
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            text
        }
    };
    if (-4..6).contains(&exponent) {
        let decimals = usize::try_from(5 - exponent).unwrap_or(0);
        trim(format!("{value:.decimals$}"))
    } else {
        let mantissa = trim(mantissa.to_owned());
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

fn diagnostic(id: &str, code: &str, message: String) -> HookDiagnostic {
    HookDiagnostic::warning(code, message).handler(id)
}

fn failure(id: &str, code: &str, message: String) -> HandlerResult {
    HandlerResult {
        handler_id: id.to_owned(),
        diagnostics: vec![diagnostic(id, code, message)],
        ..HandlerResult::default()
    }
}

fn shell_command(command: &str) -> Command {
    #[cfg(windows)]
    {
        let comspec = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".into());
        let mut cmd = Command::new(comspec);
        cmd.raw_arg("/c").raw_arg(command);
        cmd
    }
    #[cfg(not(windows))]
    {
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c").arg(command);
        cmd
    }
}

async fn read_bounded<R: AsyncRead + Unpin>(stream: Option<R>, limit: usize) -> (Vec<u8>, bool) {
    let mut retained = Vec::new();
    let mut truncated = false;
    let Some(mut stream) = stream else { return (retained, truncated) };
    let mut chunk = vec![0u8; READ_CHUNK_BYTES];
    loop {
        match stream.read(&mut chunk).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let remaining = limit.saturating_sub(retained.len());
                retained.extend_from_slice(&chunk[..n.min(remaining)]);
                if n > remaining {
                    truncated = true;
                }
            }
        }
    }
    (retained, truncated)
}

/// Kills the handler and everything it started, Python's `_terminate`.
async fn terminate(child: &mut Child) {
    if let Some(pid) = child.id() {
        #[cfg(windows)]
        {
            let root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".into());
            let taskkill = Path::new(&root).join("System32").join("taskkill.exe");
            let status = Command::new(taskkill)
                .args(["/PID", &pid.to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            let killed = matches!(tokio::time::timeout(TERMINATE_WAIT, status).await, Ok(Ok(s)) if s.success());
            if !killed {
                let _ = child.start_kill();
            }
        }
        #[cfg(not(windows))]
        {
            let status = Command::new("kill")
                .args(["-KILL", &format!("-{pid}")])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .await;
            if !matches!(status, Ok(s) if s.success()) {
                let _ = child.start_kill();
            }
        }
    }
    let _ = tokio::time::timeout(TERMINATE_WAIT, child.wait()).await;
}

fn exit_code(status: std::process::ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return -signal;
        }
    }
    -1
}

/// Runs one handler with `payload` on stdin, Python's `run_command_handler`.
pub async fn run_command_handler(
    handler: &Launch<'_>,
    payload: &[u8],
    cwd: &Path,
    default_timeout: f64,
    max_output_bytes: usize,
    env: &[(String, String)],
) -> HandlerResult {
    let id = handler.id;
    if let Some(legacy) = handler.legacy {
        return run_legacy_adapter(
            id,
            legacy,
            payload,
            cwd,
            handler.timeout.unwrap_or(default_timeout),
            env,
        )
        .await;
    }
    let mut command = match handler.argv {
        Some(argv) => {
            let Some(program) = argv.first().filter(|p| !p.trim().is_empty()) else {
                return failure(id, "invalid_command", "Hook argv is empty".into());
            };
            let mut command = Command::new(program);
            command.args(&argv[1..]);
            command
        }
        None => {
            if handler.command.trim().is_empty() {
                return failure(id, "invalid_command", "Hook command is empty".into());
            }
            shell_command(handler.command)
        }
    };
    command
        .current_dir(cwd)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    #[cfg(unix)]
    command.process_group(0);
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(e) => return failure(id, "launch_failed", format!("Could not launch hook: {e}")),
    };
    let timeout = handler.timeout.unwrap_or(default_timeout);
    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let payload = payload.to_vec();
    let write = async move {
        if let Some(mut stdin) = stdin {
            let _ = stdin.write_all(&payload).await;
            let _ = stdin.shutdown().await;
        }
    };
    let communicate = async {
        let (_, out, err, status) = tokio::join!(
            write,
            read_bounded(stdout, max_output_bytes),
            read_bounded(stderr, max_output_bytes),
            child.wait()
        );
        (out, err, status)
    };
    let duration = Duration::try_from_secs_f64(timeout).unwrap_or(Duration::MAX);
    let outcome = tokio::time::timeout(duration, communicate).await;
    let ((stdout, stdout_truncated), (stderr, stderr_truncated), status) = match outcome {
        Ok(result) => result,
        Err(_) => {
            terminate(&mut child).await;
            return failure(
                id,
                "timeout",
                format!("Hook exceeded its {} second timeout", format_g(timeout)),
            );
        }
    };
    let status = match status {
        Ok(status) => status,
        Err(e) => return failure(id, "io_failed", format!("Hook communication failed: {e}")),
    };
    let mut diagnostics = Vec::new();
    if stdout_truncated {
        diagnostics.push(diagnostic(
            id,
            "stdout_truncated",
            format!("Hook stdout exceeded {max_output_bytes} bytes"),
        ));
    }
    if stderr_truncated {
        diagnostics.push(diagnostic(
            id,
            "stderr_truncated",
            format!("Hook stderr exceeded {max_output_bytes} bytes"),
        ));
    }
    let code = exit_code(status);
    let result = |output, plain_output, diagnostics| HandlerResult {
        handler_id: id.to_owned(),
        output,
        diagnostics,
        plain_output,
        deny_on_error: false,
    };
    if code == BLOCKING_EXIT_CODE {
        let reason = String::from_utf8_lossy(&stderr).trim().to_owned();
        let reason =
            if reason.is_empty() { "Hook blocked the operation".to_owned() } else { reason };
        return result(Some(WireOutput::block(reason)), None, diagnostics);
    }
    if code != 0 {
        diagnostics.push(diagnostic(id, "nonzero_exit", format!("Hook exited with status {code}")));
        return result(None, None, diagnostics);
    }
    if stdout.iter().all(u8::is_ascii_whitespace) {
        return result(None, None, diagnostics);
    }
    let plain = String::from_utf8_lossy(&stdout).trim().to_owned();
    let Ok(decoded) = serde_json::from_slice::<serde_json::Value>(&stdout) else {
        return result(None, Some(plain), diagnostics);
    };
    match validate_wire_output(&decoded) {
        Ok(output) => result(Some(output), None, diagnostics),
        Err(_) => {
            diagnostics.push(diagnostic(
                id,
                "invalid_output",
                "Hook output failed protocol validation: HookWireOutput".into(),
            ));
            result(None, None, diagnostics)
        }
    }
}

/// The legacy adapter in process, Python's `hooks.migration._run_adapter`:
/// the legacy command gets `{"event": ..., "thread_id": ...}`, its output
/// is discarded, and the adapter itself always succeeds silently.
async fn run_legacy_adapter(
    id: &str,
    legacy: &LegacyAdapter,
    payload: &[u8],
    cwd: &Path,
    timeout: f64,
    env: &[(String, String)],
) -> HandlerResult {
    let done = HandlerResult { handler_id: id.to_owned(), ..HandlerResult::default() };
    let Ok(serde_json::Value::Object(wire)) = serde_json::from_slice::<serde_json::Value>(payload)
    else {
        return failure(id, "nonzero_exit", "Hook exited with status 1".into());
    };
    let Some(program) = legacy.argv.first() else { return done };
    let mut command = Command::new(program);
    command
        .args(&legacy.argv[1..])
        .current_dir(cwd)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let Ok(mut child) = command.spawn() else {
        return failure(id, "nonzero_exit", "Hook exited with status 1".into());
    };
    let input = legacy_payload(&legacy.event, &wire);
    let stdin = child.stdin.take();
    let run = async {
        if let Some(mut stdin) = stdin {
            let _ = stdin.write_all(&input).await;
            let _ = stdin.shutdown().await;
        }
        child.wait().await
    };
    let inner = Duration::from_secs_f64(super::config::HOOK_SUBPROCESS_TIMEOUT);
    let outer = Duration::try_from_secs_f64(timeout).unwrap_or(Duration::MAX);
    match tokio::time::timeout(inner.min(outer), run).await {
        Ok(Ok(_)) => done,
        Ok(Err(_)) => failure(id, "nonzero_exit", "Hook exited with status 1".into()),
        Err(_) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            if outer <= inner {
                failure(
                    id,
                    "timeout",
                    format!("Hook exceeded its {} second timeout", format_g(timeout)),
                )
            } else {
                failure(id, "nonzero_exit", "Hook exited with status 1".into())
            }
        }
    }
}
