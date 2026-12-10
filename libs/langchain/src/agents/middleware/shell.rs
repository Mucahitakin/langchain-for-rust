//! A persistent shell session, Python's `ShellToolMiddleware`.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::tools::ToolDefinition;
use langchain_core::{Error, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

use super::redaction::{PiiDetectionError, PiiMatch, RedactionRule, ResolvedRule};
use super::shell_policy::{ExecutionPolicy, Launch, Limits, SHELL_TEMP_PREFIX};
use super::{Hook, Middleware};
use crate::agents::{AgentState, AgentTool, ToolOutput, ToolRuntime};

/// What Windows itself needs in the environment of a program: without
/// `SystemRoot`, `cmd.exe` and PowerShell cannot load system libraries and
/// fail to start. Elsewhere nothing is needed.
const PLATFORM_ENVIRONMENT: &[&str] = if cfg!(windows) { &["SystemRoot"] } else { &[] };

/// Python's `DEFAULT_TOOL_DESCRIPTION`.
const DEFAULT_TOOL_DESCRIPTION: &str = "Execute a shell command inside a persistent session. \
    Before running a command, confirm the working directory is correct (e.g., inspect with `ls` \
    or `pwd`) and ensure any parent directories exist. Prefer absolute paths and quote paths \
    containing spaces, such as `cd \"/path/with spaces\"`. Chain multiple commands with `&&` or \
    `;` instead of embedding newlines. Avoid unnecessary `cd` usage unless explicitly required \
    so the session remains stable. Outputs may be truncated when they become very large, and \
    long running commands will be terminated once their configured timeout elapses.";

/// Longest piece of a line read at once, which bounds memory for output
/// without line breaks.
const CHUNK: usize = 64 * 1024;

/// Bytes kept back when a long line is cut, so that a marker is never split.
const CARRY: usize = 128;

/// Gives the agent a `shell` tool, Python's `ShellToolMiddleware`: one
/// long-lived shell per conversation (per thread, or one for runs without a
/// thread), in which commands run one after another, so that the working
/// directory and variables carry over.
///
/// As in Python, the session starts with the run (in
/// [`before_agent`](Middleware::before_agent)), runs the
/// [`startup_commands`](Self::startup_commands), and at the end of the run
/// runs the [`shutdown_commands`](Self::shutdown_commands), asks the shell to
/// `exit` (killing it after the policy's termination timeout) and removes the
/// temporary workspace. Without [`workspace_root`](Self::workspace_root), each
/// session works in a new temporary directory `langchain-shell-*`.
///
/// Where the shell runs is set by the [`ExecutionPolicy`]: on the host
/// ([`HostExecutionPolicy`](super::HostExecutionPolicy), the default), in a
/// Docker container ([`DockerExecutionPolicy`](super::DockerExecutionPolicy)) or
/// in the Codex CLI sandbox
/// ([`CodexSandboxExecutionPolicy`](super::CodexSandboxExecutionPolicy)). The
/// policy also sets the time limits and how much output is kept (100 lines by
/// default). A command that runs too long restarts the session.
///
/// The shell is `cmd.exe` on Windows and `/bin/bash` (or `/bin/sh`) elsewhere,
/// `/bin/sh` in Docker, unless [`shell_command`](Self::shell_command) says
/// otherwise; [`powershell`](Self::powershell) selects Windows `PowerShell`.
/// Output of both streams is kept in order, error output marked `[stderr]`,
/// and a non-zero exit code is reported as `Exit code: N`.
///
/// # Warning
///
/// **The host policy is not a sandbox.** Commands run with all the rights of
/// the current user: they can read and change any file, use the network, and
/// start programs that outlive the run. Text the agent reads can steer it into
/// running harmful commands.
///
/// As in Python, commands run without approval; ask for it with
/// [`with_approval`](Self::with_approval), or name the tool in
/// [`AgentBuilder::approve_tools`](crate::agents::AgentBuilder::approve_tools)
/// (LangChain's `HumanInTheLoopMiddleware`). As in Python, which passes
/// `env=self._environment or {}`, the shell gets only the variables set with
/// [`env`](Self::env): no `PATH`, `HOME`, or credentials of this process
/// (shells such as `bash` then use a default `PATH` of their own). On
/// Windows `SystemRoot` is passed on as well, since Windows programs cannot
/// start without it. [`inherit_env`](Self::inherit_env) passes the whole
/// environment instead. [`allowed_commands`](Self::allowed_commands) is a best-effort
/// filter, not a security boundary, and redaction rules only change what the
/// model sees, after the command has run.
#[derive(Clone)]
pub struct Shell {
    config: Arc<Config>,
    sessions: Sessions,
}

#[derive(Clone)]
struct Config {
    policy: ExecutionPolicy,
    workspace_root: Option<PathBuf>,
    startup_commands: Vec<String>,
    shutdown_commands: Vec<String>,
    rules: Vec<ResolvedRule>,
    rule_errors: Vec<String>,
    tool_name: String,
    tool_description: Option<String>,
    shell_command: Option<Vec<String>>,
    inherit_env: bool,
    env: BTreeMap<String, String>,
    allowed_commands: Option<Vec<String>>,
    approval: bool,
    timeout: Option<Duration>,
    max_output_bytes: Option<Option<usize>>,
}

type Slot = Arc<tokio::sync::Mutex<Option<Resources>>>;
type Sessions = Arc<Mutex<HashMap<String, Slot>>>;

impl Default for Shell {
    fn default() -> Self {
        Self::new()
    }
}

impl Shell {
    /// A shell on the host in a temporary directory, with Python's limits (30
    /// seconds per command, 100 lines of output), running commands without
    /// approval as Python does.
    pub fn new() -> Self {
        let config = Config {
            policy: ExecutionPolicy::default(),
            workspace_root: None,
            startup_commands: Vec::new(),
            shutdown_commands: Vec::new(),
            rules: Vec::new(),
            rule_errors: Vec::new(),
            tool_name: "shell".into(),
            tool_description: None,
            shell_command: None,
            inherit_env: false,
            env: BTreeMap::new(),
            allowed_commands: None,
            approval: false,
            timeout: None,
            max_output_bytes: None,
        };
        Self { config: Arc::new(config), sessions: Arc::default() }
    }

    fn change(mut self, edit: impl FnOnce(&mut Config)) -> Self {
        edit(Arc::make_mut(&mut self.config));
        self
    }

    /// Sets where commands run, and the limits (Python's `execution_policy`).
    #[must_use]
    pub fn execution_policy(self, policy: impl Into<ExecutionPolicy>) -> Self {
        let policy = policy.into();
        self.change(|config| config.policy = policy)
    }

    /// Same as [`execution_policy`](Self::execution_policy).
    #[must_use]
    pub fn policy(self, policy: impl Into<ExecutionPolicy>) -> Self {
        self.execution_policy(policy)
    }

    /// Sets the directory sessions work in, created if missing (Python's
    /// `workspace_root`). It is not removed afterwards.
    #[must_use]
    pub fn workspace_root(self, dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        self.change(|config| config.workspace_root = Some(dir))
    }

    /// Same as [`workspace_root`](Self::workspace_root).
    #[must_use]
    pub fn working_dir(self, dir: impl Into<PathBuf>) -> Self {
        self.workspace_root(dir)
    }

    /// Sets commands run, in order, whenever a session starts or is restarted
    /// on request. A failing one (non-zero exit code or timeout, with the
    /// policy's startup timeout) fails the start.
    #[must_use]
    pub fn startup_commands<I, S>(self, commands: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let commands = commands.into_iter().map(Into::into).collect();
        self.change(|config| config.startup_commands = commands)
    }

    /// Sets commands run, in order, before a session ends at the end of a run.
    /// Failures are only logged.
    #[must_use]
    pub fn shutdown_commands<I, S>(self, commands: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let commands = commands.into_iter().map(Into::into).collect();
        self.change(|config| config.shutdown_commands = commands)
    }

    /// Adds a rule applied to command output before the model sees it, in the
    /// order added (Python's `redaction_rules`). An unknown type or a bad
    /// pattern is reported when the agent is built.
    #[must_use]
    pub fn redaction_rule(self, rule: RedactionRule) -> Self {
        self.change(|config| match rule.resolve() {
            Ok(resolved) => config.rules.push(resolved),
            Err(error) => config.rule_errors.push(error.to_string()),
        })
    }

    /// Sets the name of the tool (`shell` by default).
    #[must_use]
    pub fn tool_name(self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.change(|config| config.tool_name = name)
    }

    /// Sets the description of the tool (Python's default by default).
    #[must_use]
    pub fn tool_description(self, description: impl Into<String>) -> Self {
        let description = description.into();
        self.change(|config| config.tool_description = Some(description))
    }

    /// Sets the program and arguments of the shell (Python's `shell_command`).
    /// Commands are written to its standard input; a program called `cmd` is
    /// driven like `cmd.exe`, `powershell` or `pwsh` like `PowerShell` (which
    /// needs `-Command -`), anything else like a POSIX shell.
    #[must_use]
    pub fn shell_command<I, S>(self, command: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let command = command.into_iter().map(Into::into).collect();
        self.change(|config| config.shell_command = Some(command))
    }

    /// Uses Windows `PowerShell` (`powershell.exe -NoLogo -NoProfile
    /// -NonInteractive -Command -`) as the shell. Statements that span lines
    /// need a blank line after them.
    #[must_use]
    pub fn powershell(self) -> Self {
        self.shell_command([
            "powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "-",
        ])
    }

    /// Sets a variable for the shell. In Docker, these are the only variables
    /// passed into the container.
    #[must_use]
    pub fn env(self, name: impl Into<String>, value: impl Into<String>) -> Self {
        let (name, value) = (name.into(), value.into());
        self.change(|config| {
            config.env.insert(name, value);
        })
    }

    /// Passes the whole environment of this process on, including any secrets
    /// in it. No effect on what reaches a Docker container.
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

    /// Sets how long a command may run, overriding the policy's
    /// `command_timeout`.
    #[must_use]
    pub fn timeout(self, timeout: Duration) -> Self {
        self.change(|config| config.timeout = Some(timeout))
    }

    /// Sets how many bytes of output of a command are kept, overriding the
    /// policy's `max_output_bytes`.
    #[must_use]
    pub fn max_output_bytes(self, bytes: usize) -> Self {
        self.change(|config| config.max_output_bytes = Some(Some(bytes)))
    }

    /// Runs commands without approval, the default, as in Python.
    #[must_use]
    pub fn without_approval(self) -> Self {
        self.change(|config| config.approval = false)
    }

    /// Requires approval of every command, through
    /// [`AgentBuilder::approver`](crate::agents::AgentBuilder::approver) or
    /// [`approve_by_interrupt`](crate::agents::AgentBuilder::approve_by_interrupt);
    /// without either, commands are denied. A bare restart needs none.
    #[must_use]
    pub fn with_approval(self) -> Self {
        self.change(|config| config.approval = true)
    }

    /// The limits in force.
    fn limits(&self) -> Limits {
        let mut limits = self.config.policy.limits().clone();
        if let Some(timeout) = self.config.timeout {
            limits.command_timeout = timeout;
        }
        if let Some(bytes) = self.config.max_output_bytes {
            limits.max_output_bytes = bytes;
        }
        limits
    }

    fn shell_argv(&self) -> Vec<String> {
        self.config.shell_command.clone().unwrap_or_else(|| self.config.policy.default_shell())
    }

    /// Checks the configuration, as Python does when the middleware is made.
    fn validate(&self) -> Result<()> {
        if let Some(error) = self.config.rule_errors.first() {
            return Err(Error::Config(error.clone()));
        }
        if self.shell_argv().is_empty() {
            return Err(Error::Config("Shell command must contain at least one argument.".into()));
        }
        let mut policy = self.config.policy.clone();
        *policy.limits_mut() = self.limits();
        policy.validate()
    }

    /// The shell tool under another name, for wrappers such as
    /// [`ClaudeBash`](super::ClaudeBash).
    pub(super) fn tool_named(&self, name: &str) -> Result<Arc<dyn AgentTool>> {
        self.validate()?;
        let description =
            self.config.tool_description.as_deref().unwrap_or(DEFAULT_TOOL_DESCRIPTION);
        let definition = ToolDefinition::of::<ShellArgs>(name, description)?;
        Ok(Arc::new(ShellTool { shell: self.clone(), definition }))
    }

    fn slot(&self, thread: &str) -> Slot {
        let mut sessions = self.sessions.lock().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(sessions.entry(thread.to_owned()).or_default())
    }

    /// Python's `_create_resources`: a workspace and a started session.
    async fn create_resources(&self) -> Result<Resources> {
        let workspace = Workspace::create(self.config.workspace_root.as_deref())?;
        match self.start_session(&workspace.path, true).await {
            Ok(session) => Ok(Resources { session: Some(session), workspace }),
            Err(error) => {
                workspace.remove().await;
                Err(error)
            }
        }
    }

    async fn start_session(&self, workspace: &Path, startup: bool) -> Result<Session> {
        let argv = self.shell_argv();
        let launch = self.config.policy.launch(workspace, &self.config.env, &argv)?;
        let spec = Spec {
            launch,
            workspace: workspace.to_owned(),
            env: environment(&self.config),
            dialect: dialect(argv.first().map_or("", String::as_str)),
            limits: self.limits(),
        };
        let mut session = Session::start(&spec).await?;
        tracing::info!("Started shell session in {}", workspace.display());
        if startup && let Err(error) = self.run_startup_commands(&mut session).await {
            session.stop(spec.limits.termination_timeout).await;
            return Err(error);
        }
        Ok(session)
    }

    async fn run_startup_commands(&self, session: &mut Session) -> Result<()> {
        let limits = self.limits();
        for command in &self.config.startup_commands {
            let code = match session.execute(command, limits.startup_timeout, &limits).await? {
                Executed::Done(result) if matches!(result.exit_code, Some(0) | None) => continue,
                Executed::Done(result) | Executed::Exited(result) => result.exit_code,
                Executed::TimedOut => None,
            };
            let code = code.map_or_else(|| "None".to_owned(), |code| code.to_string());
            return Err(Error::Tool(format!(
                "Startup command '{command}' failed with exit code {code}"
            )));
        }
        Ok(())
    }

    async fn run_shutdown_commands(&self, session: &mut Session) {
        let limits = self.limits();
        for command in &self.config.shutdown_commands {
            match session.execute(command, limits.command_timeout, &limits).await {
                Ok(Executed::TimedOut) => {
                    tracing::warn!("Shutdown command '{command}' timed out.");
                    return;
                }
                Ok(Executed::Done(result)) if !matches!(result.exit_code, Some(0) | None) => {
                    let code = result.exit_code.unwrap_or_default();
                    tracing::warn!("Shutdown command '{command}' exited with {code}.");
                }
                Ok(Executed::Exited(_)) => {
                    tracing::warn!("Shutdown command '{command}' ended the shell.");
                    return;
                }
                Ok(Executed::Done(_)) => {}
                Err(error) => {
                    tracing::warn!("Failed to run shutdown command '{command}': {error}");
                    return;
                }
            }
        }
    }

    /// Python's `after_agent`: shutdown commands, then stop and clean up.
    async fn release(&self, resources: Resources) {
        let Resources { session, workspace } = resources;
        if let Some(mut session) = session {
            if !session.busy {
                self.run_shutdown_commands(&mut session).await;
            }
            session.stop(self.limits().termination_timeout).await;
        }
        workspace.remove().await;
    }

    /// Python's `_apply_redactions`: the redacted text and the matches by
    /// type, as Python's `PIIMatch` dictionaries with character offsets; or
    /// the blocking type with its matches.
    fn redact(&self, content: &str) -> std::result::Result<(String, Map<String, Value>), Blocked> {
        let mut updated = content.to_owned();
        let mut by_type = Map::new();
        for rule in &self.config.rules {
            let (next, matches) = match rule.apply(&updated) {
                Ok(applied) => applied,
                Err(PiiDetectionError { pii_type, matches }) => {
                    let found = matches.iter().map(|m| match_json(&updated, m)).collect();
                    return Err(Blocked { pii_type, matches: found });
                }
            };
            if !matches.is_empty() {
                tracing::debug!("redacted {} {} value(s)", matches.len(), rule.pii_type);
                let found = by_type.entry(rule.pii_type.clone()).or_insert_with(|| json!([]));
                if let Value::Array(found) = found {
                    found.extend(matches.iter().map(|m| match_json(&updated, m)));
                }
            }
            updated = next;
        }
        Ok((updated, by_type))
    }

    /// Python's result formatting in `_run_shell_tool`, with its artifact.
    fn format(&self, result: Collected) -> ToolOutput {
        let limits = self.limits();
        let (mut text, matches) = match self.redact(&result.output) {
            Ok(redacted) => redacted,
            Err(Blocked { pii_type, matches }) => {
                tracing::warn!("Blocking command output due to detected {pii_type}.");
                let artifact = json!({
                    "timed_out": false,
                    "exit_code": result.exit_code,
                    "matches": { pii_type.as_str(): matches },
                });
                return ToolOutput::error(format!("Output blocked: detected {pii_type}."))
                    .with_artifact(artifact);
            }
        };
        if text.is_empty() {
            text = "<no output>".into();
        }
        if result.truncated_by_lines {
            text = format!(
                "{}\n\n... Output truncated at {} lines (observed {}).",
                text.trim_end(),
                limits.max_output_lines,
                result.total_lines
            );
        }
        if result.truncated_by_bytes
            && let Some(max) = limits.max_output_bytes
        {
            text = format!(
                "{}\n\n... Output truncated at {max} bytes (observed {}).",
                text.trim_end(),
                result.total_bytes
            );
        }
        let failed = match result.exit_code {
            Some(code) if code != 0 => {
                text = format!("{}\n\nExit code: {code}", text.trim_end());
                true
            }
            _ => false,
        };
        let artifact = json!({
            "timed_out": false,
            "exit_code": result.exit_code,
            "truncated_by_lines": result.truncated_by_lines,
            "truncated_by_bytes": result.truncated_by_bytes,
            "total_lines": result.total_lines,
            "total_bytes": result.total_bytes,
            "redaction_matches": matches,
        });
        ToolOutput { content: text, is_error: failed, ..ToolOutput::default() }
            .with_artifact(artifact)
    }
}

#[async_trait]
impl Middleware for Shell {
    fn name(&self) -> String {
        "ShellToolMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_before_agent().with_after_agent()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.tool_named(&self.config.tool_name)?])
    }

    async fn before_agent(&self, _: &AgentState, context: &Context) -> Result<Hook> {
        let slot = self.slot(context.thread_id().unwrap_or_default());
        let mut resources = slot.lock().await;
        if resources.is_none() {
            *resources = Some(self.create_resources().await?);
        }
        Ok(Hook::default())
    }

    async fn after_agent(&self, _: &AgentState, context: &Context) -> Result<Hook> {
        let thread = context.thread_id().unwrap_or_default();
        let slot = self.sessions.lock().unwrap_or_else(PoisonError::into_inner).remove(thread);
        if let Some(slot) = slot {
            let resources = slot.lock().await.take();
            if let Some(resources) = resources {
                self.release(resources).await;
            }
        }
        Ok(Hook::default())
    }
}

#[derive(Deserialize, JsonSchema)]
struct ShellArgs {
    /// The shell command to execute.
    #[serde(default)]
    command: Option<String>,
    /// Whether to restart the shell session.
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
        let restart = args.restart.unwrap_or(false);
        let command = match (args.command, restart) {
            (None, false) => {
                return Ok(ToolOutput::error("Shell tool requires either 'command' or 'restart'."));
            }
            (Some(_), true) => {
                return Ok(ToolOutput::error("Specify only one of 'command' or 'restart'."));
            }
            (command, _) => command,
        };
        let shell = &self.shell;
        let limits = shell.limits();
        let slot = shell.slot(runtime.context.thread_id().unwrap_or_default());
        let mut guard = slot.lock().await;
        let resources = match guard.as_mut() {
            Some(resources) => resources,
            None => guard.insert(shell.create_resources().await?),
        };
        let Some(command) = command else {
            tracing::info!("Restarting shell session on request.");
            if let Some(old) = resources.session.take() {
                old.stop(limits.termination_timeout).await;
            }
            match shell.start_session(&resources.workspace.path, true).await {
                Ok(session) => resources.session = Some(session),
                Err(error) => {
                    tracing::error!("Restarting shell session failed: {error}");
                    return Err(Error::Tool("Failed to restart shell session.".into()));
                }
            }
            let restarted = ToolOutput::from("Shell session restarted.".to_owned());
            return Ok(restarted.with_artifact(json!({})));
        };
        if command.is_empty() {
            return Err(Error::Tool(
                "Shell tool expects a 'command' string when restart is not requested.".into(),
            ));
        }
        if let Some(allowed) = &shell.config.allowed_commands
            && let Err(reason) = check_allowed(&command, allowed)
        {
            return Ok(ToolOutput::error(reason));
        }
        // A session left in the middle of a command, by a cancelled call, is
        // replaced; so is one whose shell has ended.
        if let Some(old) = resources.session.take_if(|session| session.busy) {
            old.stop(Duration::ZERO).await;
        }
        let session = match resources.session.as_mut() {
            Some(session) => session,
            None => resources
                .session
                .insert(shell.start_session(&resources.workspace.path, true).await?),
        };
        tracing::info!("Executing shell command: {command}");
        match session.execute(&command, limits.command_timeout, &limits).await? {
            Executed::Done(result) => Ok(shell.format(result)),
            Executed::Exited(result) => {
                if let Some(old) = resources.session.take() {
                    old.stop(Duration::ZERO).await;
                }
                Ok(shell.format(result))
            }
            Executed::TimedOut => {
                tracing::warn!(
                    "Command timed out after {:.2} seconds; restarting shell session.",
                    limits.command_timeout.as_secs_f64()
                );
                if let Some(old) = resources.session.take() {
                    old.stop(limits.termination_timeout).await;
                }
                let session = shell.start_session(&resources.workspace.path, false).await?;
                resources.session = Some(session);
                Ok(ToolOutput::error(format!(
                    "Error: Command timed out after {:.1} seconds.",
                    limits.command_timeout.as_secs_f64()
                ))
                .with_artifact(json!({"timed_out": true, "exit_code": null})))
            }
        }
    }
}

/// Output withheld by a blocking rule.
struct Blocked {
    pii_type: String,
    matches: Vec<Value>,
}

/// A match as Python's `PIIMatch` dictionary, with character offsets into
/// `text` (the text the rule was applied to) as Python has them.
fn match_json(text: &str, found: &PiiMatch) -> Value {
    let chars = |at: usize| text.get(..at).map_or(at, |before| before.chars().count());
    json!({
        "type": found.pii_type,
        "value": found.value,
        "start": chars(found.start),
        "end": chars(found.end),
    })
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

/// What one session works in; a temporary one is removed with it.
struct Workspace {
    path: PathBuf,
    temp: bool,
}

impl Workspace {
    fn create(root: Option<&Path>) -> Result<Self> {
        let failed = |e: std::io::Error| Error::Tool(format!("cannot create the workspace: {e}"));
        if let Some(root) = root {
            let path = std::path::absolute(root).map_err(failed)?;
            std::fs::create_dir_all(&path).map_err(failed)?;
            return Ok(Self { path, temp: false });
        }
        let base = std::env::temp_dir();
        loop {
            let path = base.join(format!("{SHELL_TEMP_PREFIX}{:016x}", fastrand::u64(..)));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path, temp: true }),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(failed(error)),
            }
        }
    }

    /// Removes a temporary workspace, retrying while files are still in use.
    async fn remove(mut self) {
        if !self.temp {
            return;
        }
        for _ in 0..40 {
            if std::fs::remove_dir_all(&self.path).is_ok() || !self.path.exists() {
                self.temp = false;
                return;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

/// Python's `_SessionResources`. The session is dropped before the workspace.
struct Resources {
    session: Option<Session>,
    workspace: Workspace,
}

/// How the shell reads commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Dialect {
    Posix,
    Cmd,
    PowerShell,
}

/// The dialect of a shell program, by its file name.
fn dialect(program: &str) -> Dialect {
    let name = program.rsplit(['/', '\\']).next().unwrap_or(program).to_ascii_lowercase();
    match name.strip_suffix(".exe").unwrap_or(&name) {
        "cmd" => Dialect::Cmd,
        "powershell" | "pwsh" => Dialect::PowerShell,
        _ => Dialect::Posix,
    }
}

/// Everything needed to start a session.
struct Spec {
    launch: Launch,
    workspace: PathBuf,
    env: Vec<(OsString, OsString)>,
    dialect: Dialect,
    limits: Limits,
}

/// Python's `CommandExecutionResult`, without the timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Collected {
    output: String,
    exit_code: Option<i32>,
    truncated_by_lines: bool,
    truncated_by_bytes: bool,
    total_lines: usize,
    total_bytes: usize,
}

/// How a command ended.
#[derive(Debug, PartialEq)]
enum Executed {
    /// It finished.
    Done(Collected),
    /// The shell itself ended, for example after `exit`.
    Exited(Collected),
    /// It ran too long; the session must be replaced.
    TimedOut,
}

/// A piece of output: a whole line ending in `\n`, or part of a long or last
/// line.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Piece {
    text: String,
    /// Whether it starts a line.
    first: bool,
}

/// One shell process.
struct Session {
    /// Dropped before `child`, while the tree can still be found from it.
    kill: KillTree,
    child: Child,
    stdin: Option<ChildStdin>,
    out: mpsc::Receiver<Piece>,
    err: mpsc::Receiver<Piece>,
    marker: String,
    dialect: Dialect,
    /// Whether a command was started and not read to its end.
    busy: bool,
}

impl Session {
    async fn start(spec: &Spec) -> Result<Self> {
        let launch = &spec.launch;
        let mut command = Command::new(&launch.program);
        command
            .args(&launch.args)
            .current_dir(&spec.workspace)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);
        if !launch.host_env {
            command.env_clear().envs(spec.env.iter().cloned());
        }
        #[cfg(unix)]
        if launch.process_group {
            // A group of its own, so that everything it starts can be stopped.
            command.process_group(0);
        }
        let mut child =
            command.spawn().map_err(|e| Error::Tool(format!("cannot start the shell: {e}")))?;
        let kill = KillTree { id: child.id(), group: cfg!(unix) && launch.process_group };
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(Error::Tool("Failed to initialize shell session pipes.".into()));
        };
        let mut session = Self {
            kill,
            child,
            stdin: Some(stdin),
            out: pieces(stdout),
            err: pieces(stderr),
            marker: format!(
                "__LC_SHELL_DONE__{:016x}{:016x}",
                fastrand::u64(..),
                fastrand::u64(..)
            ),
            dialect: spec.dialect,
            busy: false,
        };
        // Skips any banner `cmd.exe` or `PowerShell` print first, and turns off
        // `cmd.exe`'s echo. A POSIX shell starts silently, so it is not waited
        // for, as in Python (a container may take a while to start).
        let first = match spec.dialect {
            Dialect::Posix => return Ok(session),
            Dialect::Cmd => "@echo off",
            Dialect::PowerShell => "",
        };
        let all = Limits { max_output_lines: usize::MAX, ..spec.limits.clone() };
        match session.execute(first, spec.limits.startup_timeout, &all).await? {
            Executed::Done(_) => Ok(session),
            Executed::Exited(result) => {
                Err(Error::Tool(format!("the shell ended right away: {}", result.output.trim())))
            }
            Executed::TimedOut => Err(Error::Timeout(spec.limits.startup_timeout)),
        }
    }

    /// Runs a command and reads its output up to the markers that follow it,
    /// Python's `ShellSession.execute`.
    async fn execute(
        &mut self,
        command: &str,
        timeout: Duration,
        limits: &Limits,
    ) -> Result<Executed> {
        self.busy = true;
        let script = script(self.dialect, command, &self.marker);
        let mut output = Output::new(limits);
        let written = match self.stdin.as_mut() {
            Some(stdin) => {
                let written = stdin.write_all(script.as_bytes()).await;
                written.is_ok() && stdin.flush().await.is_ok()
            }
            None => false,
        };
        if !written {
            // The shell has ended: whatever it still wrote, and how it ended.
            let read = read_until_markers(&mut self.out, &mut self.err, &self.marker, &mut output);
            let _ = tokio::time::timeout(Duration::from_millis(100), read).await;
            self.busy = false;
            let code = self.exit_code().await;
            return Ok(Executed::Exited(output.finish(code)));
        }
        let read = read_until_markers(&mut self.out, &mut self.err, &self.marker, &mut output);
        let Ok(ended) = tokio::time::timeout(timeout, read).await else {
            return Ok(Executed::TimedOut);
        };
        self.busy = false;
        Ok(match ended {
            Some(code) => Executed::Done(output.finish(code)),
            None => {
                let code = self.exit_code().await;
                Executed::Exited(output.finish(code))
            }
        })
    }

    /// The exit code of a shell that has ended or is about to.
    async fn exit_code(&mut self) -> Option<i32> {
        let waited = tokio::time::timeout(Duration::from_secs(1), self.child.wait()).await;
        waited.ok()?.ok()?.code()
    }

    /// Python's `ShellSession.stop`: asks the shell to exit, and kills it (and
    /// what it started) if it has not within `timeout`.
    async fn stop(mut self, timeout: Duration) {
        if let Some(mut stdin) = self.stdin.take() {
            let exit = if self.dialect == Dialect::Cmd { "exit\r\n" } else { "exit\n" };
            let _ = stdin.write_all(exit.as_bytes()).await;
            let _ = stdin.flush().await;
        }
        if !timeout.is_zero()
            && let Ok(Ok(_)) = tokio::time::timeout(timeout, self.child.wait()).await
        {
            self.kill.exited();
            return;
        }
        // Killed, and waited for briefly, so that its working directory is
        // free again.
        self.kill.now();
        let _ = self.child.start_kill();
        let _ = tokio::time::timeout(Duration::from_secs(2), self.child.wait()).await;
    }
}

/// Output kept from both streams, in the order it came, Python's
/// `_collect_output`.
struct Output {
    text: String,
    max_lines: usize,
    max_bytes: Option<usize>,
    total_lines: usize,
    total_bytes: usize,
    truncated_by_lines: bool,
    truncated_by_bytes: bool,
    /// Per stream, whether the rest of the current line is dropped.
    dropping: [bool; 2],
}

impl Output {
    fn new(limits: &Limits) -> Self {
        Self {
            text: String::new(),
            max_lines: limits.max_output_lines,
            max_bytes: limits.max_output_bytes,
            total_lines: 0,
            total_bytes: 0,
            truncated_by_lines: false,
            truncated_by_bytes: false,
            dropping: [false; 2],
        }
    }

    /// Keeps a piece unless a limit has been reached; a line over a limit is
    /// dropped whole (for lines of over 64 KiB, the rest of it).
    fn push(&mut self, text: &str, first: bool, stderr: bool) {
        let stream = usize::from(stderr);
        if first {
            self.total_lines += 1;
            self.dropping[stream] = false;
        }
        self.total_bytes += text.len();
        if self.dropping[stream] {
            return;
        }
        if self.total_lines > self.max_lines {
            self.truncated_by_lines = true;
            self.dropping[stream] = true;
            return;
        }
        if self.max_bytes.is_some_and(|max| self.total_bytes > max) {
            self.truncated_by_bytes = true;
            self.dropping[stream] = true;
            return;
        }
        if stderr && first {
            self.text.push_str("[stderr] ");
        }
        self.text.push_str(text);
    }

    fn finish(self, exit_code: Option<i32>) -> Collected {
        Collected {
            output: self.text,
            exit_code,
            truncated_by_lines: self.truncated_by_lines,
            truncated_by_bytes: self.truncated_by_bytes,
            total_lines: self.total_lines,
            total_bytes: self.total_bytes,
        }
    }
}

/// Reads both streams until each shows the marker; returns the exit code
/// (`None` inside if it is not a number), or `None` if the shell ended first.
async fn read_until_markers(
    out: &mut mpsc::Receiver<Piece>,
    err: &mut mpsc::Receiver<Piece>,
    marker: &str,
    output: &mut Output,
) -> Option<Option<i32>> {
    let (mut code, mut err_done) = (None, false);
    while code.is_none() || !err_done {
        tokio::select! {
            piece = out.recv(), if code.is_none() => {
                let piece = piece?;
                match parse_marker(&piece.text, marker) {
                    Some((before, found)) => {
                        if !before.is_empty() {
                            output.push(before, piece.first, false);
                        }
                        code = Some(found);
                    }
                    None => output.push(&piece.text, piece.first, false),
                }
            }
            piece = err.recv(), if !err_done => {
                let piece = piece?;
                match parse_marker(&piece.text, marker) {
                    Some((before, _)) => {
                        if !before.is_empty() {
                            output.push(before, piece.first, true);
                        }
                        err_done = true;
                    }
                    None => output.push(&piece.text, piece.first, true),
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
fn script(dialect: Dialect, command: &str, marker: &str) -> String {
    match dialect {
        Dialect::Posix => {
            let command = if command.is_empty() { ":" } else { command };
            format!(
                "{command}\nprintf '%s %s\\n' '{marker}' \"$?\"\nprintf '%s\\n' '{marker}' >&2\n"
            )
        }
        Dialect::Cmd => {
            let mut script = String::new();
            for line in command.lines() {
                script.push_str(line);
                script.push_str("\r\n");
            }
            script.push_str(&format!("echo {marker} %ERRORLEVEL%\r\necho {marker} 1>&2\r\n"));
            script
        }
        Dialect::PowerShell => {
            let mut script = String::from("$global:LASTEXITCODE = 0\n");
            if !command.is_empty() {
                script.push_str(command);
                script.push('\n');
            }
            script.push_str(
                "$__lcCode = if ($?) { if ($global:LASTEXITCODE) { $global:LASTEXITCODE } else { \
                 0 } } elseif ($global:LASTEXITCODE) { $global:LASTEXITCODE } else { 1 }\n",
            );
            script.push_str(&format!(
                "[Console]::Out.WriteLine('{marker} ' + $__lcCode)\n[Console]::Error.WriteLine('{marker}')\n"
            ));
            script
        }
    }
}

/// The pieces of a stream as they come. Line breaks are `\n`, `\r\n` or `\r`
/// and become `\n`, like Python's text mode; invalid UTF-8 is replaced.
fn pieces(stream: impl AsyncRead + Unpin + Send + 'static) -> mpsc::Receiver<Piece> {
    let (sender, receiver) = mpsc::channel(256);
    tokio::spawn(async move {
        let mut stream = stream;
        let mut splitter = Splitter::default();
        let mut buffer = vec![0u8; 8192];
        loop {
            let read = match stream.read(&mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(read) => read,
            };
            for piece in splitter.feed(&buffer[..read]) {
                if sender.send(piece).await.is_err() {
                    return;
                }
            }
        }
        if let Some(piece) = splitter.finish() {
            let _ = sender.send(piece).await;
        }
    });
    receiver
}

/// Cuts bytes into [`Piece`]s.
#[derive(Default)]
struct Splitter {
    pending: Vec<u8>,
    /// Whether the pending bytes continue a line already partly sent.
    continued: bool,
    /// Whether the last byte was a `\r`, which ended a line.
    after_cr: bool,
}

impl Splitter {
    fn feed(&mut self, bytes: &[u8]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        for &byte in bytes {
            if std::mem::take(&mut self.after_cr) && byte == b'\n' {
                continue;
            }
            match byte {
                b'\n' | b'\r' => {
                    let mut text = String::from_utf8_lossy(&self.pending).into_owned();
                    text.push('\n');
                    pieces.push(Piece { text, first: !self.continued });
                    self.pending.clear();
                    self.continued = false;
                    self.after_cr = byte == b'\r';
                }
                _ => {
                    self.pending.push(byte);
                    if self.pending.len() >= CHUNK {
                        let mut cut = self.pending.len() - CARRY;
                        // Not inside a UTF-8 sequence.
                        while cut > 0 && self.pending[cut] & 0b1100_0000 == 0b1000_0000 {
                            cut -= 1;
                        }
                        let rest = self.pending.split_off(cut);
                        let text = String::from_utf8_lossy(&self.pending).into_owned();
                        pieces.push(Piece { text, first: !self.continued });
                        self.pending = rest;
                        self.continued = true;
                    }
                }
            }
        }
        pieces
    }

    fn finish(self) -> Option<Piece> {
        if self.pending.is_empty() {
            return None;
        }
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        Some(Piece { text, first: !self.continued })
    }
}

fn environment(config: &Config) -> Vec<(OsString, OsString)> {
    let mut all: Vec<(OsString, OsString)> = if config.inherit_env {
        std::env::vars_os().collect()
    } else {
        PLATFORM_ENVIRONMENT
            .iter()
            .filter_map(|key| Some((OsString::from(key), std::env::var_os(key)?)))
            .collect()
    };
    all.extend(config.env.iter().map(|(key, value)| (key.into(), value.into())));
    all
}

/// Stops the shell and the programs it started.
struct KillTree {
    id: Option<u32>,
    /// Whether the shell leads a process group of its own (Unix).
    group: bool,
}

impl KillTree {
    /// The shell has exited by itself. What it started is still ended when its
    /// group can be addressed safely; otherwise the id may already belong to
    /// another process.
    fn exited(&mut self) {
        if !self.group {
            self.id = None;
        }
    }
}

impl Drop for KillTree {
    fn drop(&mut self) {
        self.now();
    }
}

impl KillTree {
    /// Kills the tree, once.
    fn now(&mut self) {
        let Some(id) = self.id.take() else { return };
        let mut kill = if cfg!(windows) {
            let system = std::env::var_os("SystemRoot").unwrap_or_else(|| r"C:\Windows".into());
            let program = PathBuf::from(system).join("System32/taskkill.exe");
            let mut kill = std::process::Command::new(program);
            kill.args(["/F", "/T", "/PID", &id.to_string()]);
            kill
        } else {
            let mut kill = std::process::Command::new("/bin/kill");
            let target = if self.group { format!("-{id}") } else { id.to_string() };
            kill.args(["-KILL", "--", &target]);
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
    use crate::agents::middleware::{
        DockerExecutionPolicy, HostExecutionPolicy, RedactionStrategy,
    };

    #[test]
    fn markers_split_output_and_exit_code() {
        let marker = "__M__";
        assert_eq!(parse_marker("__M__ 0\n", marker), Some(("", Some(0))));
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
    fn dialects_come_from_the_program_name() {
        assert_eq!(dialect(r"C:\Windows\System32\cmd.exe"), Dialect::Cmd);
        assert_eq!(dialect("CMD"), Dialect::Cmd);
        assert_eq!(dialect("powershell.exe"), Dialect::PowerShell);
        assert_eq!(dialect("/usr/bin/pwsh"), Dialect::PowerShell);
        assert_eq!(dialect("/bin/bash"), Dialect::Posix);
        assert_eq!(dialect("sh"), Dialect::Posix);
    }

    #[test]
    fn lines_split_like_python_text_mode() {
        let mut splitter = Splitter::default();
        let mut pieces = splitter.feed(b"a\r\nb\rc\nd\r");
        pieces.extend(splitter.feed(b"\ne"));
        pieces.extend(splitter.finish());
        let texts: Vec<&str> = pieces.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(texts, ["a\n", "b\n", "c\n", "d\n", "e"]);
        assert!(pieces.iter().all(|p| p.first));

        let mut splitter = Splitter::default();
        let long = "é".repeat(CHUNK);
        let pieces = splitter.feed(format!("{long}\n").as_bytes());
        assert!(pieces.len() > 1);
        assert!(pieces[0].first && !pieces[1].first);
        let joined: String = pieces.iter().map(|p| p.text.as_str()).collect();
        assert_eq!(joined, format!("{long}\n"));
    }

    #[test]
    fn output_limits_drop_whole_lines() {
        let limits = Limits { max_output_lines: 2, ..Limits::default() };
        let mut output = Output::new(&limits);
        output.push("one\n", true, false);
        output.push("two\n", true, true);
        output.push("three\n", true, false);
        let result = output.finish(Some(0));
        assert_eq!(result.output, "one\n[stderr] two\n");
        assert!(result.truncated_by_lines);
        assert_eq!((result.total_lines, result.total_bytes), (3, 14));

        let limits = Limits { max_output_bytes: Some(6), ..Limits::default() };
        let mut output = Output::new(&limits);
        output.push("abc\n", true, false);
        output.push("defg\n", true, false);
        output.push("h\n", true, false);
        let result = output.finish(None);
        assert_eq!(result.output, "abc\n");
        assert!(result.truncated_by_bytes && !result.truncated_by_lines);
    }

    #[test]
    fn results_are_formatted_like_python() {
        let shell = Shell::new()
            .execution_policy(HostExecutionPolicy::new().max_output_lines(1).max_output_bytes(100))
            .redaction_rule(RedactionRule::new("email"));
        let result = |output: &str, code, lines, bytes| Collected {
            output: output.into(),
            exit_code: code,
            truncated_by_lines: lines,
            truncated_by_bytes: bytes,
            total_lines: 7,
            total_bytes: 700,
        };
        let ok = shell.format(result("hi a@b.co\n", Some(0), false, false));
        assert_eq!((ok.content.as_str(), ok.is_error), ("hi [REDACTED_EMAIL]\n", false));
        let email = json!({"type": "email", "value": "a@b.co", "start": 3, "end": 9});
        assert_eq!(
            ok.artifact,
            Some(json!({
                "timed_out": false,
                "exit_code": 0,
                "truncated_by_lines": false,
                "truncated_by_bytes": false,
                "total_lines": 7,
                "total_bytes": 700,
                "redaction_matches": {"email": [email]},
            }))
        );
        // Offsets count characters, as in Python.
        let wide = shell.format(result("é a@b.co", Some(0), false, false));
        let found = &wide.artifact.unwrap()["redaction_matches"]["email"][0];
        assert_eq!((&found["start"], &found["end"]), (&json!(2), &json!(8)));
        let empty = shell.format(result("", None, false, false));
        assert_eq!(empty.content, "<no output>");
        let failed = shell.format(result("x\n", Some(2), true, true));
        assert_eq!(
            failed.content,
            "x\n\n... Output truncated at 1 lines (observed 7).\n\n... Output truncated at 100 \
             bytes (observed 700).\n\nExit code: 2"
        );
        assert!(failed.is_error);
        let blocking = Shell::new()
            .redaction_rule(RedactionRule::new("ip").strategy(RedactionStrategy::Block));
        let blocked = blocking.format(result("at 10.1.2.3", Some(0), false, false));
        assert_eq!(
            (blocked.content.as_str(), blocked.is_error),
            ("Output blocked: detected ip.", true)
        );
        let ip = json!({"type": "ip", "value": "10.1.2.3", "start": 3, "end": 11});
        assert_eq!(
            blocked.artifact,
            Some(json!({"timed_out": false, "exit_code": 0, "matches": {"ip": [ip]}}))
        );
    }

    #[test]
    fn configuration_errors_show_when_tools_are_made() {
        assert!(Shell::new().redaction_rule(RedactionRule::new("nope")).tools().is_err());
        assert!(Shell::new().shell_command(Vec::<String>::new()).tools().is_err());
        let docker = DockerExecutionPolicy::new().image("-it");
        assert!(Shell::new().execution_policy(docker).tools().is_err());
        let tools = Shell::new().tool_name("sh").tool_description("d").tools().unwrap();
        assert_eq!(tools[0].definition().name, "sh");
        assert_eq!(tools[0].definition().description, "d");
        let tools = Shell::new().tools().unwrap();
        assert_eq!(tools[0].definition().description, DEFAULT_TOOL_DESCRIPTION);
    }

    #[test]
    fn the_powershell_script_reports_the_exit_code() {
        let script = script(Dialect::PowerShell, "Get-Item x", "__M__");
        assert!(script.starts_with("$global:LASTEXITCODE = 0\nGet-Item x\n"));
        assert!(script.ends_with("[Console]::Error.WriteLine('__M__')\n"));
    }

    fn spec(workspace: &Path, shell: Vec<String>) -> Spec {
        let launch =
            ExecutionPolicy::default().launch(workspace, &BTreeMap::new(), &shell).unwrap();
        Spec {
            launch,
            workspace: workspace.to_owned(),
            // The shell gets no `PATH` unless given one, as in Python; PowerShell
            // also needs `PATHEXT` to find `cmd`.
            env: environment(&with_path(Shell::new()).config),
            dialect: dialect(&shell[0]),
            limits: Limits::default(),
        }
    }

    fn with_path(mut shell: Shell) -> Shell {
        for name in ["PATH", "PATHEXT"] {
            if let Ok(value) = std::env::var(name) {
                shell = shell.env(name, value);
            }
        }
        shell
    }

    #[test]
    fn the_environment_is_empty_like_python_s_but_for_what_windows_needs() {
        let keys: Vec<OsString> =
            environment(&Shell::new().config).into_iter().map(|(key, _)| key).collect();
        let expected: Vec<OsString> = PLATFORM_ENVIRONMENT
            .iter()
            .filter(|key| std::env::var_os(key).is_some())
            .map(OsString::from)
            .collect();
        assert_eq!(keys, expected);
        assert!(cfg!(windows) || keys.is_empty());
        let keys: Vec<OsString> = environment(&Shell::new().env("A", "1").config)
            .into_iter()
            .map(|(key, _)| key)
            .collect();
        assert!(keys.contains(&OsString::from("A")));
        assert!(!keys.contains(&OsString::from("PATH")));
    }

    #[tokio::test]
    async fn a_session_keeps_state_reports_codes_and_times_out() {
        let workspace = Workspace::create(None).unwrap();
        let spec = spec(&workspace.path, super::super::shell_policy::host_shell());
        let limits = Limits { command_timeout: Duration::from_secs(20), ..Limits::default() };
        let mut session = Session::start(&spec).await.unwrap();
        let ran = session.execute("echo hello", limits.command_timeout, &limits).await.unwrap();
        let Executed::Done(result) = ran else { panic!("the shell exited") };
        assert_eq!((result.output.as_str(), result.exit_code), ("hello\n", Some(0)));
        let (set, show, fail) = if cfg!(windows) {
            ("set LC_TEST=kept", "echo %LC_TEST%", "cmd /c exit 3")
        } else {
            ("LC_TEST=kept", "echo $LC_TEST", "(exit 3)")
        };
        session.execute(set, limits.command_timeout, &limits).await.unwrap();
        let ran = session.execute(show, limits.command_timeout, &limits).await.unwrap();
        assert!(matches!(&ran, Executed::Done(r) if r.output == "kept\n"), "{ran:?}");
        let ran = session.execute(fail, limits.command_timeout, &limits).await.unwrap();
        assert!(matches!(&ran, Executed::Done(r) if r.exit_code == Some(3)), "{ran:?}");
        let slow = if cfg!(windows) { "ping -n 6 127.0.0.1 > nul" } else { "sleep 5" };
        let ran = session.execute(slow, Duration::from_millis(300), &limits).await.unwrap();
        assert_eq!(ran, Executed::TimedOut);
        assert!(session.busy);
        session.stop(Duration::ZERO).await;
        workspace.remove().await;
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn powershell_sessions_work() {
        let workspace = Workspace::create(None).unwrap();
        let argv = Shell::new().powershell().shell_argv();
        let spec = spec(&workspace.path, argv);
        let limits = Limits { command_timeout: Duration::from_secs(60), ..Limits::default() };
        let mut session = Session::start(&spec).await.unwrap();
        let run = |ran: Executed| match ran {
            Executed::Done(result) => result,
            other => panic!("{other:?}"),
        };
        let result =
            run(session.execute("$x = 40 + 2", limits.command_timeout, &limits).await.unwrap());
        assert_eq!(result.exit_code, Some(0));
        let result =
            run(session.execute("Write-Output $x", limits.command_timeout, &limits).await.unwrap());
        assert_eq!((result.output.as_str(), result.exit_code), ("42\n", Some(0)));
        let result =
            run(session.execute("cmd /c exit 4", limits.command_timeout, &limits).await.unwrap());
        assert_eq!(result.exit_code, Some(4));
        let result = run(session
            .execute("Get-Item C:\\no-such-file-lc", limits.command_timeout, &limits)
            .await
            .unwrap());
        assert_eq!(result.exit_code, Some(1));
        assert!(result.output.contains("[stderr]"), "{}", result.output);
        session.stop(Duration::from_secs(10)).await;
        workspace.remove().await;
    }
}
