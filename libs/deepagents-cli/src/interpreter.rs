//! The JavaScript interpreter flags (`--interpreter/--no-interpreter`,
//! `--interpreter-tools`) and the filesystem tool allow-list
//! (`--allow-fs-tools`), Python's `_parse_interpreter_tools_flag`,
//! `_parse_allow_fs_tools_flag`, `_resolve_interpreter_enabled`,
//! `_warn_if_interpreter_disabled_by_sandbox` and
//! `_warn_if_interpreter_tools_without_interpreter` of `main.py`,
//! `_interpreter_suppressed_by_sandbox` of `_server_config.py`,
//! `InterpreterConfig` of `configuration/interpreter.py`, and the parts of
//! `create_cli_agent` that wire `CodeInterpreterMiddleware` (`js_eval`) and
//! the restricted `FilesystemMiddleware`.
//!
//! The command line calls, in Python's order:
//!
//! 1. [`parse_allow_fs_tools_flag`] right after the CLI tier is installed;
//! 2. [`resolve_interpreter_enabled`] once the launch mode is known (exit 1
//!    on a sandbox conflict);
//! 3. [`parse_interpreter_tools_flag`] (exit 2 on a malformed value);
//! 4. headless only: [`warn_if_interpreter_tools_without_interpreter`] and
//!    [`warn_if_interpreter_disabled_by_sandbox`].
//!
//! `create_cli_agent` then adds [`code_interpreter_middleware`] (after the
//! skills middleware, before `ShellAllowListMiddleware`) and, for an
//! explicit allow-list, [`restricted_filesystem`] through
//! `DeepAgentBuilder::backend_middleware`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use deepagents::Backend;
use deepagents::code_interpreter::CodeInterpreter;
use deepagents::middleware::{FileTools, Filesystem};
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest, NextModel,
    NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentTool, StateSchema, ToolOutput};
use langchain::language_models::ChatModel;
use langchain::messages::AiMessage;
use langgraph::{Context, StreamTransformerFactory};

use crate::configuration::{CLI_RANK, MANAGED_RANK, PyValue, Resolver, get_option};

/// Python's `FS_TOOL_NAMES` (`_constants.py`), sorted as Python's
/// `sorted(_FS_TOOL_NAMES)` prints them.
pub const FS_TOOL_NAMES: [&str; 8] =
    ["delete", "edit_file", "execute", "glob", "grep", "ls", "read_file", "write_file"];

/// Python's `INTERPRETER_PTC_SAFE_PRESET`, sorted as `sorted(...)` returns it.
pub const INTERPRETER_PTC_SAFE_PRESET: [&str; 3] = ["glob", "grep", "read_file"];

/// The interpreter tool's name in `dcode`, Python's `tool_name="js_eval"`.
pub const INTERPRETER_TOOL_NAME: &str = "js_eval";

/// Python's `_INTERPRETER_WRITE_TOOLS`.
const INTERPRETER_WRITE_TOOLS: [&str; 4] = ["delete", "edit_file", "execute", "write_file"];

/// The PTC allow-list shape, Python's `str | bool | list[str]` of
/// `interpreter_ptc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ptc {
    /// `False` (or `[]`): no programmatic tool calling.
    Disabled,
    /// `"safe"`: [`INTERPRETER_PTC_SAFE_PRESET`].
    Safe,
    /// `"all"`: every tool passed to `create_cli_agent`.
    All,
    /// Explicit names, which may include the `"safe"` preset.
    Names(Vec<String>),
}

impl Ptc {
    /// The configured value as the resolver returns it (already validated
    /// by `parse_interpreter_ptc`): `False`, `"safe"`, `"all"` or a list.
    /// Anything else is `Disabled`.
    pub fn from_value(value: &PyValue) -> Self {
        match value {
            PyValue::Str(text) => match text.trim().to_lowercase().as_str() {
                "safe" => Self::Safe,
                "all" => Self::All,
                _ => Self::Names(vec![text.clone()]),
            },
            PyValue::List(items) | PyValue::Tuple(items) if !items.is_empty() => Self::Names(
                items.iter().filter_map(|item| item.as_str().map(str::to_owned)).collect(),
            ),
            _ => Self::Disabled,
        }
    }
}

/// Python's `parse_interpreter_tools` (`configuration/provider.py`): the
/// shared `--interpreter-tools` grammar.
///
/// # Errors
///
/// The bare reason, which the caller frames.
pub fn parse_interpreter_tools(raw: &str) -> Result<Ptc, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err(
            "requires a value: 'safe', 'all', or a comma-separated list of tool names".into()
        );
    }
    match text.to_lowercase().as_str() {
        "safe" => return Ok(Ptc::Safe),
        "all" => return Ok(Ptc::All),
        _ => {}
    }
    let names: Vec<String> =
        text.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_owned).collect();
    if names.is_empty() {
        return Err("list must contain at least one non-empty tool name".into());
    }
    if names.iter().any(|name| name.to_lowercase() == "all") {
        return Err(
            "'all' cannot be combined with other tools; use 'all' on its own or list explicit \
                    tool names (optionally with the 'safe' preset)"
                .into(),
        );
    }
    Ok(Ptc::Names(names))
}

/// Python's `_parse_interpreter_tools_flag`: `None` when the flag is absent.
///
/// # Errors
///
/// Exit code 2 after writing `Error: --interpreter-tools <reason>.` to
/// `stderr`, as Python's `sys.exit(2)`.
pub fn parse_interpreter_tools_flag(
    raw: Option<&str>,
    stderr: &mut dyn Write,
) -> Result<Option<Ptc>, i32> {
    let Some(raw) = raw else { return Ok(None) };
    match parse_interpreter_tools(raw) {
        Ok(ptc) => Ok(Some(ptc)),
        Err(reason) => {
            let _ = writeln!(stderr, "Error: --interpreter-tools {reason}.");
            Err(2)
        }
    }
}

/// Python's `_parse_allow_fs_tools_flag`: `None` when the flag is absent or
/// `all` (the SDK's own filesystem middleware stays), otherwise the
/// lower-cased names.
///
/// # Errors
///
/// Exit code 2 after writing Python's message to `stderr`.
pub fn parse_allow_fs_tools_flag(
    raw: Option<&str>,
    stderr: &mut dyn Write,
) -> Result<Option<Vec<String>>, i32> {
    let Some(raw) = raw else { return Ok(None) };
    let mut fail = |message: String| {
        let _ = writeln!(stderr, "Error: --allow-fs-tools {message}");
        Err(2)
    };
    let text = raw.trim();
    if text.is_empty() {
        return fail(
            "requires a value: 'all', or a comma-separated list of filesystem tool names.".into(),
        );
    }
    if text.to_lowercase() == "all" {
        return Ok(None);
    }
    let names: Vec<String> =
        text.split(',').map(str::trim).filter(|t| !t.is_empty()).map(str::to_lowercase).collect();
    if names.is_empty() {
        return fail("list must contain at least one non-empty tool name.".into());
    }
    if names.iter().any(|name| name == "all") {
        return fail(
            "'all' cannot be combined with other tool names; pass 'all' on its own.".into(),
        );
    }
    let unknown: Vec<&str> =
        names.iter().map(String::as_str).filter(|name| !FS_TOOL_NAMES.contains(name)).collect();
    if !unknown.is_empty() {
        return fail(format!(
            "has unknown tool name(s): {}. Valid names: {}.",
            unknown.join(", "),
            FS_TOOL_NAMES.join(", ")
        ));
    }
    if !names.iter().any(|name| name == "read_file") {
        return fail(
            "list must include 'read_file'; it is required by FilesystemMiddleware.".into(),
        );
    }
    Ok(Some(names))
}

/// Python's `_interpreter_sandbox_conflict`: the conflict and its remedy for
/// the tier (`MANAGED_RANK` or `CLI_RANK`) that enabled the interpreter.
pub fn interpreter_sandbox_conflict(sandbox_type: &str, deciding_rank: i32) -> String {
    let remedy = if deciding_rank == MANAGED_RANK {
        "Managed policy requires the JS interpreter, so this sandbox cannot be used. Drop --sandbox or \
         ask your administrator to unset interpreter.enable_interpreter."
    } else {
        "Drop --sandbox or drop --interpreter."
    };
    format!(
        "the JS interpreter is not supported with the {sandbox_type} sandbox in this release. {remedy}"
    )
}

/// Whether `--sandbox` names a remote sandbox (any value but `none`).
fn remote_sandbox(sandbox: Option<&str>) -> bool {
    sandbox.is_some_and(|s| !s.is_empty() && s != "none")
}

/// Writes and drains the resolver's `Warning:` lines, Python's
/// `_emit_ranked_diagnostics` output.
fn drain_warnings(resolver: &Resolver<'_>, stderr: &mut dyn Write) {
    for warning in resolver.take_warnings() {
        let _ = writeln!(stderr, "{warning}");
    }
}

/// Python's `_resolve_interpreter_enabled(args, strict=...)`.
///
/// Managed policy and the CLI flag (`--interpreter`/`--no-interpreter`, read
/// by the resolver's CLI tier) decide over a remote sandbox; when one of them
/// enables the interpreter under `sandbox`, `strict` prints Python's
/// `Error: ...` to `stdout` (Python's global console) and fails with exit
/// code 1, otherwise it writes `Warning: ...` to `stderr` and returns
/// `false`. Without such a decision a remote sandbox disables it, and
/// otherwise the resolved value (environment, `config.toml`, default
/// `true`) applies.
///
/// # Errors
///
/// The exit code, 1.
pub fn resolve_interpreter_enabled(
    resolver: &Resolver<'_>,
    sandbox: Option<&str>,
    strict: bool,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
    width: usize,
) -> Result<bool, i32> {
    let Some(option) = get_option("interpreter.enable_interpreter") else {
        // Python raises `RuntimeError`; never enable without policy input.
        return Ok(false);
    };
    let resolved = resolver.get(option);
    resolver.emit_diagnostics(option, &resolved, true);
    drain_warnings(resolver, stderr);
    let remote = remote_sandbox(sandbox);
    let deciding =
        resolved.ranks().into_iter().find(|rank| *rank == MANAGED_RANK || *rank == CLI_RANK);
    if let Some(rank) = deciding {
        let enabled = resolved.value.truthy();
        if enabled && remote {
            let conflict = interpreter_sandbox_conflict(sandbox.unwrap_or_default(), rank);
            if !strict {
                let _ = writeln!(stderr, "Warning: {conflict}");
                return Ok(false);
            }
            crate::config_cmd::console_print(stdout, &format!("Error: {conflict}"), width);
            return Err(1);
        }
        return Ok(enabled);
    }
    if remote {
        return Ok(false);
    }
    Ok(resolved.value.truthy())
}

/// Python's `_interpreter_suppressed_by_sandbox`: only an unset flag, a
/// remote sandbox and an enabled local default announce the suppression.
pub fn interpreter_suppressed_by_sandbox(
    enable_interpreter: Option<bool>,
    sandbox_type: Option<&str>,
    local_default: bool,
) -> bool {
    if enable_interpreter.is_some() {
        return false;
    }
    if !remote_sandbox(sandbox_type) {
        return false;
    }
    local_default
}

/// Python's `_warn_if_interpreter_disabled_by_sandbox` for `-n`:
/// `interpreter_flag` is the raw `--interpreter` tri-state
/// (`ns.tri("interpreter")`).
pub fn warn_if_interpreter_disabled_by_sandbox(
    resolver: &Resolver<'_>,
    interpreter_flag: Option<bool>,
    sandbox: Option<&str>,
    stderr: &mut dyn Write,
    width: usize,
) {
    let Some(option) = get_option("interpreter.enable_interpreter") else { return };
    let local_default = resolver.get(option).value.truthy();
    if !interpreter_suppressed_by_sandbox(interpreter_flag, sandbox, local_default) {
        return;
    }
    crate::config_cmd::console_print(
        stderr,
        "Warning: JS interpreter (`js_eval`) is unavailable under a remote sandbox; it runs in local \
         mode only.",
        width,
    );
}

/// Python's `_warn_if_interpreter_tools_without_interpreter` for `-n`:
/// `interpreter_tools` is the raw `--interpreter-tools` value.
pub fn warn_if_interpreter_tools_without_interpreter(
    interpreter_tools: Option<&str>,
    enable_interpreter: bool,
    stderr: &mut dyn Write,
    width: usize,
) {
    if interpreter_tools.is_none() || enable_interpreter {
        return;
    }
    crate::config_cmd::console_print(
        stderr,
        "Warning: --interpreter-tools has no effect when the interpreter is disabled.",
        width,
    );
}

/// The interpreter settings of one agent build, Python's
/// `InterpreterConfig`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterpreterConfig {
    /// `interpreter.timeout_seconds`.
    pub timeout_seconds: f64,
    /// `interpreter.memory_limit_mb`.
    pub memory_limit_mb: i64,
    /// `interpreter.max_ptc_calls`.
    pub max_ptc_calls: i64,
    /// `interpreter.max_result_chars`.
    pub max_result_chars: i64,
    /// `interpreter.ptc`, or the invocation's override.
    pub ptc: Ptc,
    /// `interpreter.ptc_acknowledge_unsafe`, or the invocation's.
    pub ptc_acknowledge_unsafe: bool,
}

impl Default for InterpreterConfig {
    /// The manifest defaults.
    fn default() -> Self {
        Self {
            timeout_seconds: 5.0,
            memory_limit_mb: 64,
            max_ptc_calls: 256,
            max_result_chars: 40_000,
            ptc: Ptc::Safe,
            ptc_acknowledge_unsafe: false,
        }
    }
}

impl InterpreterConfig {
    /// Python's `InterpreterConfig.from_resolver(resolver, ptc=...,
    /// ptc_acknowledge_unsafe=...)`: `ptc` is the parsed
    /// `--interpreter-tools` ([`parse_interpreter_tools_flag`]); a managed
    /// `interpreter.ptc` (or acknowledgement) drops the invocation's value.
    /// Resolver warnings are drained to `stderr`.
    pub fn from_resolver(
        resolver: &Resolver<'_>,
        ptc: Option<Ptc>,
        ptc_acknowledge_unsafe: bool,
        stderr: &mut dyn Write,
    ) -> Self {
        let defaults = Self::default();
        let resolve = |key: &str| {
            get_option(key).map(|option| {
                let resolved = resolver.get(option);
                resolver.emit_diagnostics(option, &resolved, true);
                resolved
            })
        };
        let timeout = resolve("interpreter.timeout_seconds");
        let memory = resolve("interpreter.memory_limit_mb");
        let calls = resolve("interpreter.max_ptc_calls");
        let chars = resolve("interpreter.max_result_chars");
        let ptc_policy = resolve("interpreter.ptc");
        let acknowledgement = resolve("interpreter.ptc_acknowledge_unsafe");
        drain_warnings(resolver, stderr);
        let managed = |r: &Option<crate::configuration::ResolvedValue>| {
            r.as_ref().is_some_and(|r| r.ranks().iter().any(|rank| *rank < CLI_RANK))
        };
        let ptc = if managed(&ptc_policy) { None } else { ptc };
        let ptc_acknowledge_unsafe = !managed(&acknowledgement) && ptc_acknowledge_unsafe;
        let int = |r: &Option<crate::configuration::ResolvedValue>, default: i64| match r
            .as_ref()
            .map(|r| &r.value)
        {
            Some(PyValue::Int(i)) => *i,
            _ => default,
        };
        let timeout_seconds = match timeout.as_ref().map(|r| &r.value) {
            Some(PyValue::Float(f)) => *f,
            Some(PyValue::Int(i)) => *i as f64,
            _ => defaults.timeout_seconds,
        };
        Self {
            timeout_seconds,
            memory_limit_mb: int(&memory, defaults.memory_limit_mb),
            max_ptc_calls: int(&calls, defaults.max_ptc_calls),
            max_result_chars: int(&chars, defaults.max_result_chars),
            ptc: ptc.unwrap_or_else(|| {
                ptc_policy.as_ref().map_or(Ptc::Safe, |resolved| Ptc::from_value(&resolved.value))
            }),
            ptc_acknowledge_unsafe: ptc_acknowledge_unsafe
                || acknowledgement.as_ref().is_some_and(|r| r.value.truthy()),
        }
    }
}

/// Python's `_resolve_ptc_option`: the tool names `js_eval` exposes as
/// `tools.*`, `None` for none. `tool_names` are the tools passed to
/// `create_cli_agent` (`fetch_url`, `get_current_thread_id`, `web_search`,
/// MCP tools), the only ones `all` can enumerate.
///
/// # Errors
///
/// Python's `ValueError` messages.
pub fn resolve_ptc_option(
    ptc: &Ptc,
    tool_names: &[String],
    acknowledge_unsafe: bool,
    auto_approve: bool,
) -> Result<Option<Vec<String>>, String> {
    match ptc {
        Ptc::Disabled => Ok(None),
        Ptc::Names(names) if names.is_empty() => Ok(None),
        Ptc::Safe => {
            Ok(Some(INTERPRETER_PTC_SAFE_PRESET.iter().map(|s| (*s).to_owned()).collect()))
        }
        Ptc::All => {
            if !auto_approve && !acknowledge_unsafe {
                return Err("interpreter_ptc='all' exposes every host tool to PTC calls that bypass HITL \
                            approval. Set interpreter_ptc_acknowledge_unsafe=True (or use auto_approve=True) \
                            to opt in."
                    .into());
            }
            let live: BTreeSet<&str> = tool_names.iter().map(String::as_str).collect();
            let included: Vec<String> = live.iter().map(|s| (*s).to_owned()).collect();
            let writes: Vec<&str> =
                INTERPRETER_WRITE_TOOLS.iter().copied().filter(|t| live.contains(t)).collect();
            if !writes.is_empty() {
                tracing::info!("interpreter_ptc='all' includes write/shell tools: {writes:?}");
            }
            Ok(Some(included))
        }
        Ptc::Names(names) => {
            if names.iter().any(|name| name.trim().to_lowercase() == "all") {
                return Err(
                    "interpreter_ptc list entries cannot include 'all'; use 'all' as a standalone \
                            value or list explicit tool names (optionally with the 'safe' preset)."
                        .into(),
                );
            }
            let mut resolved: Vec<String> = Vec::new();
            let mut add = |name: &str| {
                if !resolved.iter().any(|n| n == name) {
                    resolved.push(name.to_owned());
                }
            };
            for name in names {
                if name.trim().to_lowercase() == "safe" {
                    INTERPRETER_PTC_SAFE_PRESET.iter().for_each(|member| add(member));
                } else {
                    add(name);
                }
            }
            Ok(Some(resolved))
        }
    }
}

/// Python's `ValueError` of `create_cli_agent` for `enable_interpreter=True`
/// with a sandbox.
///
/// # Errors
///
/// Python's message.
pub fn check_interpreter_sandbox(
    enable_interpreter: bool,
    has_sandbox: bool,
) -> Result<(), String> {
    if enable_interpreter && has_sandbox {
        return Err(
            "enable_interpreter=True is not supported with a remote sandbox in this release. \
                    Disable the sandbox or unset enable_interpreter."
                .into(),
        );
    }
    Ok(())
}

/// Python's `CostAwareCodeInterpreterMiddleware(tool_name="js_eval",
/// timeout=..., memory_limit=..., max_ptc_calls=..., max_result_chars=...,
/// ptc=...)`, without `fs` (Python passes none). `ptc` comes from
/// [`resolve_ptc_option`].
///
/// # Errors
///
/// Python's `ValueError` messages for a non-positive timeout or
/// `max_ptc_calls` below 1.
pub fn code_interpreter_middleware(
    config: &InterpreterConfig,
    ptc: Option<Vec<String>>,
) -> Result<CodeInterpreter, String> {
    if config.timeout_seconds.is_nan() || config.timeout_seconds <= 0.0 {
        return Err("`timeout` must be > 0 or None".into());
    }
    let timeout = Duration::try_from_secs_f64(config.timeout_seconds).map_err(|e| e.to_string())?;
    let calls = usize::try_from(config.max_ptc_calls)
        .ok()
        .filter(|n| *n >= 1)
        .ok_or_else(|| "`max_ptc_calls` must be >= 1 or None".to_owned())?;
    let memory = usize::try_from(config.memory_limit_mb).unwrap_or(0).saturating_mul(1024 * 1024);
    let mut interpreter = CodeInterpreter::new()
        .with_tool_name(INTERPRETER_TOOL_NAME)
        .with_timeout(Some(timeout))
        .map_err(|e| e.to_string())?
        .with_memory_limit(memory)
        .with_max_ptc_calls(Some(calls))
        .map_err(|e| e.to_string())?
        .with_max_result_chars(usize::try_from(config.max_result_chars).unwrap_or(0));
    if let Some(names) = ptc {
        interpreter = interpreter
            .with_ptc_names(names.iter().map(String::as_str))
            .map_err(|e| e.to_string())?;
    }
    Ok(interpreter)
}

/// Python's `_FS_TOOL_USAGE_INSTRUCTIONS`.
const FS_TOOL_USAGE_INSTRUCTIONS: [(&str, &str); 2] = [
    ("edit_file", "- `edit_file` over `sed`/`awk`"),
    ("write_file", "- `write_file` over `echo`/heredoc"),
];

/// Python's `_build_fs_tool_prompt_guidance`: the system prompt's
/// `{filesystem_tool_guidance}` for the allow-list (`None` is all tools).
pub fn build_fs_tool_prompt_guidance(fs_tools: Option<&[String]>) -> String {
    let instructions: Vec<&str> = FS_TOOL_USAGE_INSTRUCTIONS
        .iter()
        .filter(|(name, _)| fs_tools.is_none_or(|tools| tools.iter().any(|t| t == name)))
        .map(|(_, text)| *text)
        .collect();
    if instructions.is_empty() {
        return String::new();
    }
    format!(
        "IMPORTANT: Use specialized tools instead of shell commands:\n\n{}",
        instructions.join("\n")
    )
}

/// Python's `_get_harness_tool_descriptions(model)`: the description
/// overrides of the model's harness profile.
pub fn harness_tool_descriptions(model: &dyn ChatModel) -> BTreeMap<String, String> {
    deepagents::profiles::harness_profile_for_model(model, None).tool_description_overrides
}

/// Python's `FilesystemMiddleware(backend=..., tools=fs_tools,
/// custom_tool_descriptions=...)`: the SDK's file tools over `backend`
/// with only the allowed ones registered. Its name is
/// `FilesystemMiddleware`, so given to the builder it replaces the default
/// one in place, for the `general-purpose` subagent as well (Python's
/// `_inject_fs_tools_into_subagents`).
pub fn restricted_filesystem(
    backend: Arc<dyn Backend>,
    fs_tools: &[String],
    descriptions: &BTreeMap<String, String>,
) -> RestrictedFilesystem {
    let mut tools = FileTools::new(backend);
    for (tool, description) in descriptions {
        tools = tools.with_tool_description(tool.clone(), description.clone());
    }
    RestrictedFilesystem {
        inner: Arc::new(Filesystem::new(tools)),
        allowed: fs_tools.iter().cloned().collect(),
    }
}

/// A `FilesystemMiddleware` exposing only some of its tools; see
/// [`restricted_filesystem`].
#[derive(Clone)]
pub struct RestrictedFilesystem {
    inner: Arc<dyn Middleware>,
    allowed: BTreeSet<String>,
}

impl RestrictedFilesystem {
    /// The tools it registers.
    pub fn allowed(&self) -> &BTreeSet<String> {
        &self.allowed
    }
}

#[async_trait]
impl Middleware for RestrictedFilesystem {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn hooks(&self) -> Hooks {
        self.inner.hooks()
    }

    fn tools(&self) -> langchain::Result<Vec<Arc<dyn AgentTool>>> {
        Ok(self
            .inner
            .tools()?
            .into_iter()
            .filter(|tool| self.allowed.contains(&tool.definition().name))
            .collect())
    }

    fn transformers(&self) -> Vec<StreamTransformerFactory> {
        self.inner.transformers()
    }

    fn state_schema(&self) -> langchain::Result<Option<StateSchema>> {
        self.inner.state_schema()
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        self.inner.can_jump_to(hook)
    }

    async fn before_agent(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        self.inner.before_agent(state, context).await
    }

    async fn before_model(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        self.inner.before_model(state, context).await
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        self.inner.after_model(state, context).await
    }

    async fn after_agent(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        self.inner.after_agent(state, context).await
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<AiMessage> {
        self.inner.wrap_model_call(request, next).await
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> langchain::Result<ExtendedModelResponse> {
        self.inner.wrap_model_call_extended(request, next).await
    }

    async fn wrap_tool_call(
        &self,
        request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain::Result<ToolOutput> {
        self.inner.wrap_tool_call(request, next).await
    }
}
