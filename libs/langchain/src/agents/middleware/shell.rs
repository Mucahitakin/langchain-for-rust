//! A persistent shell session, Python's `ShellToolMiddleware`.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::ToolDefinition;
use langchain_core::{Error, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

use super::{Hook, Middleware};
use crate::agents::{AgentState, AgentTool, ToolOutput, ToolRuntime};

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

/// Longest piece of output read at once, which bounds memory for output
/// without line breaks.
const CHUNK: u64 = 64 * 1024;

/// Where the commands of a [`Shell`] run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ExecutionPolicy {
    /// Directly on this computer, with the rights of this process. **Not a
    /// sandbox.**
    #[default]
    Host,
}

/// Gives the agent a `shell` tool: one long-lived shell per conversation (per
/// thread, or one for runs without a thread), in which commands run one after
/// another, so that the working directory and variables carry over. The
/// session ends with the run, after a command times out (the next command
/// starts a new one), or when the model asks for a restart.
///
/// The shell is `cmd.exe` on Windows and `/bin/bash` (or `/bin/sh`) elsewhere.
/// Output of both streams is kept up to a limit, error output marked
/// `[stderr]`, and a non-zero exit code is reported.
///
/// # Warning
///
/// **This is not a sandbox.** With [`ExecutionPolicy::Host`], the only
/// policy, commands run with all the rights of the current user: they can read
/// and change any file, use the network, and start programs that outlive the
/// run. Text the agent reads can steer it into running harmful commands.
///
/// Therefore every command needs approval, through
/// [`AgentBuilder::approver`](crate::agents::AgentBuilder::approver) or
/// [`approve_by_interrupt`](crate::agents::AgentBuilder::approve_by_interrupt);
/// without either, commands are denied. Only a few environment variables
/// (enough to find programs, none with credentials) are passed on unless you
/// ask for more. [`allowed_commands`](Self::allowed_commands) is a best-effort
/// filter, not a security boundary.
#[derive(Clone)]
pub struct Shell {
    config: Arc<Config>,
    sessions: Sessions,
}

#[derive(Debug, Clone)]
struct Config {
    policy: ExecutionPolicy,
    working_dir: Option<PathBuf>,
    inherit_env: bool,
    env: BTreeMap<String, String>,
    allowed_commands: Option<Vec<String>>,
    timeout: Duration,
    max_output_bytes: usize,
    approval: bool,
}

type Slot = Arc<tokio::sync::Mutex<Option<Session>>>;
type Sessions = Arc<Mutex<HashMap<String, Slot>>>;

impl Default for Shell {
    fn default() -> Self {
        Self::new()
    }
}

impl Shell {
    /// A shell on the host in the current directory, with 30 seconds per
    /// command, 100,000 bytes of output, and approval required.
    pub fn new() -> Self {
        let config = Config {
            policy: ExecutionPolicy::Host,
            working_dir: None,
            inherit_env: false,
            env: BTreeMap::new(),
            allowed_commands: None,
            timeout: Duration::from_secs(30),
            max_output_bytes: 100_000,
            approval: true,
        };
        Self { config: Arc::new(config), sessions: Arc::default() }
    }

    fn change(mut self, edit: impl FnOnce(&mut Config)) -> Self {
        edit(Arc::make_mut(&mut self.config));
        self
    }

    /// Sets where commands run.
    #[must_use]
    pub fn policy(self, policy: ExecutionPolicy) -> Self {
        self.change(|config| config.policy = policy)
    }

    /// Sets the directory each session starts in.
    #[must_use]
    pub fn working_dir(self, dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        self.change(|config| config.working_dir = Some(dir))
    }

    /// Sets a variable for the shell.
    #[must_use]
    pub fn env(self, name: impl Into<String>, value: impl Into<String>) -> Self {
        let (name, value) = (name.into(), value.into());
        self.change(|config| {
            config.env.insert(name, value);
        })
    }

    /// Passes the whole environment of this process on, including any secrets
    /// in it.
    #[must_use]
    pub fn inherit_env(self) -> Self {
        self.change(|config| config.inherit_env = true)
    }

    /// Only runs commands whose every part (separated by `;`, `&`, `|` or
    /// line breaks) starts with one of these programs, and rejects command
    /// substitution. A best-effort filter: allowed programs can still run
    /// others.
    #[must_use]
    pub fn allowed_commands<'a>(self, programs: impl IntoIterator<Item = &'a str>) -> Self {
        let programs = programs.into_iter().map(str::to_owned).collect();
        self.change(|config| config.allowed_commands = Some(programs))
    }

    /// Sets how long a command may run.
    #[must_use]
    pub fn timeout(self, timeout: Duration) -> Self {
        self.change(|config| config.timeout = timeout)
    }

    /// Sets how much output of a command is kept.
    #[must_use]
    pub fn max_output_bytes(self, bytes: usize) -> Self {
        self.change(|config| config.max_output_bytes = bytes)
    }

    /// Runs commands without approval. Only for shells that cannot do harm.
    #[must_use]
    pub fn without_approval(self) -> Self {
        self.change(|config| config.approval = false)
    }

    /// The shell tool under another name, for wrappers such as
    /// [`ClaudeBash`](super::ClaudeBash).
    pub(super) fn tool_named(&self, name: &str, description: &str) -> Result<Arc<dyn AgentTool>> {
        let definition = ToolDefinition::of::<ShellArgs>(name, description)?;
        Ok(Arc::new(ShellTool { shell: self.clone(), definition }))
    }

    fn slot(&self, thread: &str) -> Slot {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(sessions.entry(thread.to_owned()).or_default())
    }
}

#[async_trait]
impl Middleware for Shell {
    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.tool_named(
            "shell",
            "Runs a command in a persistent shell session; the working directory and \
             variables carry over between calls. Set `restart` to start a fresh session.",
        )?])
    }

    async fn after_agent(&self, _: &AgentState, context: &Context) -> Result<Hook> {
        let thread = context.thread_id().unwrap_or_default();
        let slot = self.sessions.lock().unwrap_or_else(PoisonError::into_inner).remove(thread);
        if let Some(slot) = slot {
            slot.lock().await.take();
        }
        Ok(Hook::default())
    }
}

#[derive(Deserialize, JsonSchema)]
struct ShellArgs {
    /// The command to run.
    #[serde(default)]
    command: Option<String>,
    /// Starts a fresh session first.
    #[serde(default)]
    restart: Option<bool>,
}

struct ShellTool {
    shell: Shell,
    definition: ToolDefinition,
}

#[async_trait]
impl AgentTool for ShellTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// Every call that may run a command; a bare restart runs nothing.
    fn requires_approval(&self, args: &Value) -> bool {
        self.shell.config.approval && !matches!(args.get("command"), None | Some(Value::Null))
    }

    /// Commands have their own time limit, after which the session restarts.
    fn unbounded(&self) -> bool {
        true
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let args: ShellArgs = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let config = &self.shell.config;
        let slot = self.shell.slot(runtime.context.thread_id().unwrap_or_default());
        let mut session = slot.lock().await;
        let restart = args.restart.unwrap_or(false);
        if restart {
            session.take();
        }
        let command = args.command.filter(|command| !command.trim().is_empty());
        let Some(command) = command else {
            return Ok(if restart {
                ToolOutput::from("The shell session was restarted.".to_owned())
            } else {
                ToolOutput::error("give a `command` to run or set `restart`")
            });
        };
        if let Some(allowed) = &config.allowed_commands
            && let Err(reason) = check_allowed(&command, allowed)
        {
            return Ok(ToolOutput::error(reason));
        }
        // A session left in the middle of a command, by a cancelled call, is
        // replaced.
        if session.as_ref().is_some_and(|open| open.busy) {
            session.take();
        }
        let open = match session.as_mut() {
            Some(open) => open,
            None => session.insert(Session::start(config).await?),
        };
        match open.run(&command, config.timeout, config.max_output_bytes).await {
            Ok(Ran::Done(text, code)) => Ok(ToolOutput {
                content: report(text, code),
                is_error: code != 0,
                ..ToolOutput::default()
            }),
            Ok(Ran::Exited(text)) => {
                session.take();
                let text = format!("{text}\nThe shell exited; the next command starts a new one.");
                Ok(ToolOutput::from(text.trim_start().to_owned()))
            }
            Err(error) => {
                session.take();
                let message = match error {
                    Error::Timeout(limit) => format!(
                        "the command did not finish within {limit:?}; the shell session was \
                         restarted"
                    ),
                    other => format!("the shell failed: {other}; it was restarted"),
                };
                Ok(ToolOutput::error(message))
            }
        }
    }
}

fn report(text: String, code: i32) -> String {
    let text = if text.trim().is_empty() { "<no output>".to_owned() } else { text };
    if code == 0 { text } else { format!("{text}\n[exit code {code}]") }
}

/// Checks a command against an allow-list of programs.
fn check_allowed(command: &str, allowed: &[String]) -> std::result::Result<(), String> {
    if ["`", "$(", "<(", ">("].iter().any(|marker| command.contains(marker)) {
        return Err("command substitution is not allowed".into());
    }
    for part in command.split(['\n', '\r', ';', '&', '|']) {
        let Some(program) = part.split_whitespace().next() else { continue };
        let program = program.trim_start_matches('@');
        if !allowed.iter().any(|name| name == program) {
            return Err(format!("`{program}` is not an allowed command"));
        }
    }
    Ok(())
}

/// How a command ended.
#[derive(Debug, PartialEq)]
enum Ran {
    /// With this output and exit code.
    Done(String, i32),
    /// The shell itself ended, for example after `exit`.
    Exited(String),
}

/// One shell process.
struct Session {
    _child: Child,
    _kill: KillTree,
    stdin: ChildStdin,
    out: mpsc::Receiver<Vec<u8>>,
    err: mpsc::Receiver<Vec<u8>>,
    marker: String,
    /// Whether a command was started and not read to its end.
    busy: bool,
}

impl Session {
    async fn start(config: &Config) -> Result<Self> {
        let ExecutionPolicy::Host = config.policy;
        let dir = match &config.working_dir {
            Some(dir) => dir.clone(),
            None => std::env::current_dir()
                .map_err(|e| Error::Tool(format!("no working directory: {e}")))?,
        };
        let mut command = shell_command();
        command
            .current_dir(&dir)
            .env_clear()
            .envs(environment(config))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        let mut child =
            command.spawn().map_err(|e| Error::Tool(format!("cannot start the shell: {e}")))?;
        let kill = KillTree(child.id());
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(Error::Tool("the shell has no pipes".into()));
        };
        let mut session = Self {
            _child: child,
            _kill: kill,
            stdin,
            out: lines(stdout),
            err: lines(stderr),
            marker: format!("__LANGCHAIN_SHELL_{:016x}__", fastrand::u64(..)),
            busy: false,
        };
        // Skips any banner the shell prints first. `cmd.exe` shows its prompt
        // with piped input unless echo is turned off in the session.
        let first = if cfg!(windows) { "@echo off" } else { "" };
        match session.run(first, config.timeout, 0).await? {
            Ran::Done(..) => Ok(session),
            Ran::Exited(_) => Err(Error::Tool("the shell ended right away".into())),
        }
    }

    /// Runs a command and reads its output up to the markers that follow it.
    async fn run(&mut self, command: &str, timeout: Duration, max_bytes: usize) -> Result<Ran> {
        self.busy = true;
        let script = script(command, &self.marker);
        let written = async {
            self.stdin.write_all(script.as_bytes()).await?;
            self.stdin.flush().await
        };
        if written.await.is_err() {
            return Ok(Ran::Exited(String::new()));
        }
        let mut output = Output::new(max_bytes);
        let read = read_until_markers(&mut self.out, &mut self.err, &self.marker, &mut output);
        let ended =
            tokio::time::timeout(timeout, read).await.map_err(|_| Error::Timeout(timeout))?;
        self.busy = false;
        Ok(match ended {
            Some(code) => Ran::Done(output.finish(), code),
            None => Ran::Exited(output.finish()),
        })
    }
}

/// Output kept from both streams.
struct Output {
    out: String,
    err: String,
    left: usize,
    truncated: bool,
}

impl Output {
    fn new(max_bytes: usize) -> Self {
        Self { out: String::new(), err: String::new(), left: max_bytes, truncated: false }
    }

    fn push(&mut self, line: &str, stderr: bool) {
        let line = if stderr { format!("[stderr] {line}\n") } else { format!("{line}\n") };
        if line.len() > self.left {
            self.truncated = true;
            let mut end = self.left;
            while !line.is_char_boundary(end) {
                end -= 1;
            }
            self.add(&line[..end], stderr);
            self.left = 0;
            return;
        }
        self.left -= line.len();
        self.add(&line, stderr);
    }

    fn add(&mut self, text: &str, stderr: bool) {
        if stderr { self.err.push_str(text) } else { self.out.push_str(text) }
    }

    fn finish(self) -> String {
        let mut text = self.out;
        text.push_str(&self.err);
        let mut text = text.trim_end().to_owned();
        if self.truncated {
            text.push_str("\n... output truncated");
        }
        text
    }
}

/// Reads both streams until each shows the marker; returns the exit code, or
/// `None` if the shell ended first.
async fn read_until_markers(
    out: &mut mpsc::Receiver<Vec<u8>>,
    err: &mut mpsc::Receiver<Vec<u8>>,
    marker: &str,
    output: &mut Output,
) -> Option<i32> {
    let (mut code, mut err_done) = (None, false);
    while code.is_none() || !err_done {
        tokio::select! {
            line = out.recv(), if code.is_none() => {
                let line = line?;
                let line = String::from_utf8_lossy(&line);
                match parse_marker(&line, marker) {
                    Some((before, found)) => {
                        if !before.is_empty() {
                            output.push(before, false);
                        }
                        code = Some(found.unwrap_or(-1));
                    }
                    None => output.push(line.trim_end_matches(['\r', '\n']), false),
                }
            }
            line = err.recv(), if !err_done => {
                let line = line?;
                let line = String::from_utf8_lossy(&line);
                match parse_marker(&line, marker) {
                    Some((before, _)) => {
                        if !before.is_empty() {
                            output.push(before, true);
                        }
                        err_done = true;
                    }
                    None => output.push(line.trim_end_matches(['\r', '\n']), true),
                }
            }
        }
    }
    code
}

/// Splits a line at the marker: the output before it and the exit code after
/// it, if any.
fn parse_marker<'a>(line: &'a str, marker: &str) -> Option<(&'a str, Option<i32>)> {
    let at = line.find(marker)?;
    let code = line[at + marker.len()..].trim().parse().ok();
    Some((&line[..at], code))
}

/// The command followed by markers on both streams, the one on standard
/// output with the exit code.
fn script(command: &str, marker: &str) -> String {
    if cfg!(windows) {
        let mut script = String::new();
        for line in command.lines() {
            script.push_str(line);
            script.push_str("\r\n");
        }
        script.push_str(&format!("echo {marker} %ERRORLEVEL%\r\necho {marker} 1>&2\r\n"));
        script
    } else {
        let command = if command.is_empty() { ":" } else { command };
        format!("{command}\nprintf '%s %s\\n' '{marker}' \"$?\"\nprintf '%s\\n' '{marker}' >&2\n")
    }
}

/// Lines (or long pieces of them) of a stream, as they come.
fn lines(stream: impl AsyncRead + Unpin + Send + 'static) -> mpsc::Receiver<Vec<u8>> {
    let (sender, receiver) = mpsc::channel(256);
    tokio::spawn(async move {
        let mut reader = BufReader::new(stream);
        loop {
            let mut line = Vec::new();
            match (&mut reader).take(CHUNK).read_until(b'\n', &mut line).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    if sender.send(line).await.is_err() {
                        break;
                    }
                }
            }
        }
    });
    receiver
}

fn environment(config: &Config) -> Vec<(OsString, OsString)> {
    let mut all: Vec<(OsString, OsString)> = if config.inherit_env {
        std::env::vars_os().collect()
    } else {
        ENVIRONMENT
            .iter()
            .filter_map(|key| Some((OsString::from(key), std::env::var_os(key)?)))
            .collect()
    };
    all.extend(config.env.iter().map(|(key, value)| (key.into(), value.into())));
    all
}

#[cfg(windows)]
fn shell_command() -> Command {
    let program = std::env::var_os("ComSpec").map(PathBuf::from).unwrap_or_else(|| {
        let system = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
        PathBuf::from(system).join(r"System32\cmd.exe")
    });
    let mut shell = Command::new(program);
    // Without echo or prompt, and without AutoRun commands.
    shell.args(["/Q", "/D"]);
    shell
}

#[cfg(not(windows))]
fn shell_command() -> Command {
    let bash = std::path::Path::new("/bin/bash");
    let mut shell = if bash.exists() {
        let mut shell = Command::new(bash);
        shell.args(["--noprofile", "--norc"]);
        shell
    } else {
        Command::new("/bin/sh")
    };
    // A group of its own, so that everything it starts can be stopped.
    shell.process_group(0);
    shell
}

/// Stops the shell and the programs it started.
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;

    #[test]
    fn markers_split_output_and_exit_code() {
        let marker = "__M__";
        assert_eq!(parse_marker("__M__ 0\r\n", marker), Some(("", Some(0))));
        assert_eq!(parse_marker("partial__M__ 3\n", marker), Some(("partial", Some(3))));
        assert_eq!(parse_marker("__M__ \n", marker), Some(("", None)));
        assert_eq!(parse_marker("hello\n", marker), None);
    }

    #[test]
    fn allow_list_checks_every_part() {
        let allowed = vec!["echo".to_owned(), "dir".to_owned()];
        assert!(check_allowed("echo hi && dir", &allowed).is_ok());
        assert!(check_allowed("@echo hi", &allowed).is_ok());
        assert!(check_allowed("echo hi; rm -rf x", &allowed).is_err());
        assert!(check_allowed("echo $(whoami)", &allowed).is_err());
        assert!(check_allowed("echo a | sh", &allowed).is_err());
    }

    #[test]
    fn output_is_capped_on_char_boundaries() {
        let mut output = Output::new(8);
        output.push("héllo wörld", false);
        output.push("more", true);
        let text = output.finish();
        assert!(text.ends_with("... output truncated"));
        assert!(text.len() <= 8 + "\n... output truncated".len());
    }

    #[tokio::test]
    async fn a_session_keeps_state_reports_codes_and_times_out() {
        let config = Shell::new().timeout(Duration::from_secs(20)).config;
        let mut session = Session::start(&config).await.unwrap();
        let Ran::Done(text, code) = session.run("echo hello", config.timeout, 1000).await.unwrap()
        else {
            panic!("the shell exited")
        };
        assert_eq!((text.as_str(), code), ("hello", 0));
        let (set, show, fail) = if cfg!(windows) {
            ("set LC_TEST=kept", "echo %LC_TEST%", "cmd /c exit 3")
        } else {
            ("LC_TEST=kept", "echo $LC_TEST", "(exit 3)")
        };
        session.run(set, config.timeout, 1000).await.unwrap();
        let ran = session.run(show, config.timeout, 1000).await.unwrap();
        assert_eq!(ran, Ran::Done("kept".into(), 0));
        let ran = session.run(fail, config.timeout, 1000).await.unwrap();
        assert!(matches!(ran, Ran::Done(_, 3)), "{ran:?}");
        let slow = if cfg!(windows) { "ping -n 6 127.0.0.1 > nul" } else { "sleep 5" };
        let error = session.run(slow, Duration::from_millis(300), 1000).await.unwrap_err();
        assert!(matches!(error, Error::Timeout(_)));
        assert!(session.busy);
    }
}
