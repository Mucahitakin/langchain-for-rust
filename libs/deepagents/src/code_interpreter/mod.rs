//! A JavaScript interpreter for the agent, Python's
//! `langchain_quickjs.CodeInterpreterMiddleware`.
//!
//! As in Python, code runs in the QuickJS WebAssembly engine of Python's
//! `quickjs_rs` (built from its source in `quickjs-guest/`, run here by
//! wasmtime), with the same tool, prompts, output format, `console`,
//! `tools.*`, `task`, and `fs`; the memory limit, the time limit, top-level
//! `await`, and the rewrite of top-level `const` to `var` are those of
//! `quickjs_rs`.
//!
//! In `thread` mode a context is saved after each turn, as Python does, to
//! the state (`_quickjs_snapshot_payload`, optionally signed in
//! `_quickjs_snapshot_hmac`) and restored from it by a process that does not
//! have it in its cache of 32 contexts. Snapshots have Python's format; one
//! is restored only by a build of the same engine.

mod engine;
mod prompt_text;
mod snapshot;
mod subagent;
mod wasm;

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, PoisonError, mpsc};
use std::time::Duration;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Hook, Hooks, Middleware, ModelRequest, NextModel, NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentTool, AgentUpdate, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, Error, Result};
use langgraph::{Context, State};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::Semaphore;
use tokio::task::JoinSet;

use self::engine::{Bindings, Command, Event, Failure, HostCall, Job, Outcome, Settings};
pub use self::snapshot::{HMAC_KEY as SNAPSHOT_HMAC_KEY, PAYLOAD_KEY as SNAPSHOT_PAYLOAD_KEY};
use crate::VirtualPath;
use crate::backends::{Backend, FileOperationError, Run};

/// Python's `HOST_FUNCTION` of `_fs`.
const FS_HOST_FUNCTION: &str = "__lc_fs";
/// Python's `TOOLS_CALL`.
const TOOLS_CALL: &str = "__tools_call";
/// Python's `TOOLS_NAMES`.
const TOOLS_NAMES: &str = "__tools_names";
/// Python's `TOOLS_HAS`.
const TOOLS_HAS: &str = "__tools_has";
/// State key of the interpreter's slot, Python's `_quickjs_slot_id`.
pub const SLOT_ID_KEY: &str = "_quickjs_slot_id";
/// Python's `_MAX_SLOTS`.
const MAX_SLOTS: usize = 32;
/// Python's `_TRUNCATE_MARKER`.
const TRUNCATE_MARKER: &str = "… [truncated {n} chars]";

/// Python's `PersistenceMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PersistenceMode {
    /// State persists across calls and turns.
    #[default]
    Thread,
    /// State persists across the calls of one turn.
    Turn,
    /// Every call starts afresh.
    Call,
}

/// Python's `EvalSchema`.
#[derive(Deserialize, JsonSchema)]
struct EvalSchema {
    /// JavaScript expression or statement(s) to evaluate. No network/real-clock access.
    code: String,
}

/// Exposes a JavaScript REPL as a tool, Python's `CodeInterpreterMiddleware`.
///
/// `fs` calls the backend directly: file permissions and approvals of the
/// file tools do not apply to it. `tools.*` and `task(...)` run inside an
/// approved `eval` call, without approval of each call.
#[derive(Clone)]
pub struct CodeInterpreter {
    inner: Arc<Inner>,
}

struct Inner {
    memory_limit: usize,
    timeout: Option<Duration>,
    max_ptc_calls: Option<usize>,
    tool_name: String,
    max_result_chars: usize,
    capture_console: bool,
    subagents: bool,
    max_subagent_concurrency: usize,
    ptc: Option<Ptc>,
    fs: Option<Arc<dyn Backend>>,
    mode: PersistenceMode,
    /// Python's `max_snapshot_bytes`; `None` is the memory limit.
    max_snapshot_bytes: Option<usize>,
    /// Python's `snapshot_signing_key`.
    signing_key: Option<Vec<u8>>,
    /// Tools found for a call in `wrap_tool_call`, by call id.
    pending: Mutex<HashMap<String, Resolved>>,
    /// Tools the model saw last, by slot, Python's `_ptc_tools_by_slot`.
    visible: Mutex<HashMap<String, HashSet<String>>>,
}

/// Python's `ptc` allowlist.
#[derive(Clone, Default)]
struct Ptc {
    names: Vec<String>,
    tools: Vec<Arc<dyn AgentTool>>,
}

/// Tools of one call.
#[derive(Clone, Default)]
struct Resolved {
    tools: Vec<Arc<dyn AgentTool>>,
    task: Option<Arc<dyn AgentTool>>,
}

impl Default for CodeInterpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl CodeInterpreter {
    /// Python's defaults: 64 MiB, 5 seconds, 256 `tools.*` calls, 40,000
    /// characters, `console` captured, `task` when the agent has subagents,
    /// 32 parallel subagents, `thread` mode.
    pub fn new() -> Self {
        // Python's `DeltaChannel(replay_snapshot_chain)` of the key.
        snapshot::register_channel();
        Self {
            inner: Arc::new(Inner {
                memory_limit: 64 * 1024 * 1024,
                timeout: Some(Duration::from_secs(5)),
                max_ptc_calls: Some(256),
                tool_name: "eval".into(),
                max_result_chars: 40_000,
                capture_console: true,
                subagents: true,
                max_subagent_concurrency: 32,
                ptc: None,
                fs: None,
                mode: PersistenceMode::Thread,
                max_snapshot_bytes: None,
                signing_key: None,
                pending: Mutex::default(),
                visible: Mutex::default(),
            }),
        }
    }

    fn with(mut self, change: impl FnOnce(&mut Inner)) -> Self {
        if let Some(inner) = Arc::get_mut(&mut self.inner) {
            change(inner);
        }
        self
    }

    /// Python's `memory_limit`: bytes the QuickJS heap may use.
    #[must_use]
    pub fn with_memory_limit(self, bytes: usize) -> Self {
        self.with(|inner| inner.memory_limit = bytes)
    }

    /// Python's `timeout`: time code may run in one call, `None` for none.
    pub fn with_timeout(self, timeout: Option<Duration>) -> Result<Self> {
        if timeout.is_some_and(|timeout| timeout.is_zero()) {
            return Err(Error::Config("`timeout` must be > 0 or None".into()));
        }
        Ok(self.with(|inner| inner.timeout = timeout))
    }

    /// Python's `max_ptc_calls`: `tools.*` calls of one evaluation.
    pub fn with_max_ptc_calls(self, calls: Option<usize>) -> Result<Self> {
        if calls == Some(0) {
            return Err(Error::Config("`max_ptc_calls` must be >= 1 or None".into()));
        }
        Ok(self.with(|inner| inner.max_ptc_calls = calls))
    }

    /// Python's `tool_name`.
    #[must_use]
    pub fn with_tool_name(self, name: impl Into<String>) -> Self {
        let name = name.into();
        self.with(|inner| inner.tool_name = name)
    }

    /// Python's `max_result_chars`.
    #[must_use]
    pub fn with_max_result_chars(self, chars: usize) -> Self {
        self.with(|inner| inner.max_result_chars = chars)
    }

    /// Python's `capture_console`.
    #[must_use]
    pub fn with_capture_console(self, capture: bool) -> Self {
        self.with(|inner| inner.capture_console = capture)
    }

    /// Python's `subagents`: whether code may call `task(...)`.
    #[must_use]
    pub fn with_subagents(self, subagents: bool) -> Self {
        self.with(|inner| inner.subagents = subagents)
    }

    /// Python's `max_subagent_concurrency`.
    pub fn with_max_subagent_concurrency(self, limit: usize) -> Result<Self> {
        if limit == 0 {
            return Err(Error::Config(
                "`max_subagent_concurrency` must be a positive integer".into(),
            ));
        }
        Ok(self.with(|inner| inner.max_subagent_concurrency = limit))
    }

    /// Python's `ptc` with tool names: the agent's tools of these names are
    /// `tools.<camelCase>` in code. `task` is reserved.
    pub fn with_ptc_names<'a>(self, names: impl IntoIterator<Item = &'a str>) -> Result<Self> {
        let names: Vec<String> = names.into_iter().map(str::to_owned).collect();
        if names.iter().any(|name| name == "task") {
            return Err(Error::Config(TASK_IN_PTC.into()));
        }
        Ok(self.with(|inner| inner.ptc.get_or_insert_with(Ptc::default).names.extend(names)))
    }

    /// Python's `ptc` with tool instances, exposed even if the agent does
    /// not have them.
    pub fn with_ptc_tools(
        self,
        tools: impl IntoIterator<Item = Arc<dyn AgentTool>>,
    ) -> Result<Self> {
        let tools: Vec<_> = tools.into_iter().collect();
        if tools.iter().any(|tool| tool.definition().name == "task") {
            return Err(Error::Config(TASK_IN_PTC.into()));
        }
        Ok(self.with(|inner| inner.ptc.get_or_insert_with(Ptc::default).tools.extend(tools)))
    }

    /// Python's `fs`: a Node-style `fs` global over this backend.
    #[must_use]
    pub fn with_fs(self, backend: Arc<dyn Backend>) -> Self {
        self.with(|inner| inner.fs = Some(backend))
    }

    /// Python's `mode`.
    #[must_use]
    pub fn with_mode(self, mode: PersistenceMode) -> Self {
        self.with(|inner| inner.mode = mode)
    }

    /// Python's `max_snapshot_bytes`: a larger snapshot is not saved, and
    /// the state saved before is cleared. `None` is the memory limit.
    pub fn with_max_snapshot_bytes(self, bytes: Option<usize>) -> Result<Self> {
        if bytes == Some(0) {
            return Err(Error::Config("`max_snapshot_bytes` must be >= 1 or None".into()));
        }
        Ok(self.with(|inner| inner.max_snapshot_bytes = bytes))
    }

    /// Python's `snapshot_signing_key`: snapshots are signed with HMAC-SHA256
    /// and one without a valid signature is not restored.
    pub fn with_snapshot_signing_key(self, key: impl AsRef<[u8]>) -> Result<Self> {
        let key = key.as_ref().to_vec();
        if key.is_empty() {
            return Err(Error::Config(
                "`snapshot_signing_key` must be a non-empty str or bytes.".into(),
            ));
        }
        Ok(self.with(|inner| inner.signing_key = Some(key)))
    }
}

/// Python's `_TASK_IN_PTC_MSG`.
const TASK_IN_PTC: &str = "The subagent `task` tool cannot be exposed through `ptc`: it is \
     always available as the `task()` global.";

/// Python's `render_repl_system_prompt`.
#[allow(clippy::too_many_arguments)]
pub fn render_repl_system_prompt(
    tool_name: &str,
    timeout: Option<Duration>,
    memory_limit_mb: usize,
    max_result_chars: usize,
    mode: PersistenceMode,
    ptc_attached: bool,
    files_attached: bool,
    capture_console: bool,
) -> String {
    let sandbox_line = if files_attached {
        "- Runtime sandbox: no network, stdlib, or wall-clock APIs (`fetch`, `process`, real \
         `Date.now()` are unavailable or stubbed). Files are reachable through `fs`, documented \
         below."
    } else {
        "- Runtime sandbox: no built-in filesystem, network, stdlib, or wall-clock APIs \
         (`fetch`, `require`, `fs`, `process`, real `Date.now()` are unavailable or stubbed)."
    };
    let side_effects_line = if ptc_attached {
        "- External side effects from inside the REPL are only reachable via the `tools.*` \
         namespace documented in the API reference below."
    } else if files_attached {
        "- Apart from `fs`, the REPL has no access to host tools or the network. Return values \
         to communicate results."
    } else {
        "- The REPL has no access to host tools, files, or the network: it is pure computation. \
         Return values to communicate results."
    };
    let (intro, persistence) = match mode {
        PersistenceMode::Call => (
            format!(
                "An `{tool_name}` tool is available. It runs JavaScript in a fresh sandboxed REPL for each invocation."
            ),
            "- State (variables, functions) does not persist across tool calls. Each invocation starts from a blank environment.",
        ),
        PersistenceMode::Thread => (
            format!("An `{tool_name}` tool is available. It runs JavaScript in a persistent REPL."),
            "- State (variables, functions) persists across tool calls and across multiple turns for this conversation thread.",
        ),
        PersistenceMode::Turn => (
            format!("An `{tool_name}` tool is available. It runs JavaScript in a persistent REPL."),
            "- State (variables, functions) persists across tool calls within a single turn of conversation. They DO NOT persist across multiple turns.",
        ),
    };
    let timeout_line = match timeout {
        None => String::new(),
        Some(timeout) => format!("Timeout: {}s per call. ", python_seconds(timeout)),
    };
    let output = if capture_console {
        prompt_text::CONSOLE_OUTPUT_LINES
    } else {
        prompt_text::RESULT_OUTPUT_LINES
    };
    let output = output.replace("{max_result_chars:,}", &thousands(max_result_chars));
    prompt_text::REPL_SYSTEM_PROMPT_TEMPLATE
        .replace("{repl_intro_line}", &intro)
        .replace("{state_persistence_line}", persistence)
        .replace("{tool_name}", tool_name)
        .replace("{sandbox_line}", sandbox_line)
        .replace("{side_effects_line}", side_effects_line)
        .replace("{timeout_line}", &timeout_line)
        .replace("{memory_limit_mb}", &memory_limit_mb.to_string())
        .replace("{output_lines}", &output)
}

/// Seconds as Python prints a float, such as `5.0`.
fn python_seconds(duration: Duration) -> String {
    let seconds = duration.as_secs_f64();
    if seconds.fract() == 0.0 { format!("{seconds:.1}") } else { format!("{seconds}") }
}

/// Python's `{:,}`.
fn thousands(number: usize) -> String {
    let digits = number.to_string();
    let mut out = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(digit);
    }
    out
}

/// Python's `render_subagent_system_prompt`.
pub fn render_subagent_system_prompt(
    mode: PersistenceMode,
    tool_name: &str,
    max_subagent_concurrency: usize,
    files_attached: bool,
) -> String {
    let persistent = mode != PersistenceMode::Call;
    let file_output = format!(
        "{}\n{}",
        if persistent {
            prompt_text::KEEP_IN_STATE_FILE_OUTPUT
        } else {
            prompt_text::CALL_MODE_FILE_OUTPUT
        },
        if files_attached { prompt_text::FS_FILE_ROUTE } else { prompt_text::SUBAGENT_FILE_ROUTE }
    );
    prompt_text::SUBAGENT_SYSTEM_PROMPT_TEMPLATE
        .replace("{split_calls}", if persistent { prompt_text::SPLIT_CALLS_PARAGRAPH } else { "" })
        .replace("{file_output}", &file_output)
        .replace("{reuse_section}", if persistent { prompt_text::REUSE_SECTION } else { "" })
        .replace("{tool_name}", tool_name)
        .replace("{max_subagent_concurrency}", &max_subagent_concurrency.to_string())
}

/// Python's `render_eval_tool_code_doc`.
fn render_eval_tool_code_doc(mode: PersistenceMode) -> String {
    let persistence = match mode {
        PersistenceMode::Call => {
            "Each call runs in a fresh REPL environment (no cross-call state)."
        }
        PersistenceMode::Thread => {
            "State persists across calls and across turns in this conversation."
        }
        PersistenceMode::Turn => {
            "State persists across calls within a turn, but resets between turns."
        }
    };
    format!(
        "JavaScript expression or statement(s) to evaluate in the sandboxed REPL. {persistence}"
    )
}

/// Python's `render_eval_tool_description`.
pub fn render_eval_tool_description(mode: PersistenceMode, files_attached: bool) -> String {
    let state_line = match mode {
        PersistenceMode::Call => {
            "Each call runs in a fresh sandboxed REPL with no state carried over."
        }
        PersistenceMode::Thread => {
            "Persistent state is enabled: variables and functions defined in one call are visible \
             to subsequent calls in this conversation."
        }
        PersistenceMode::Turn => {
            "Persistent state is enabled within a single turn: variables and functions defined in \
             one call are visible to later calls within the same turn, but reset between turns."
        }
    };
    let missing = if files_attached { "network or" } else { "built-in filesystem, network, or" };
    format!(
        "Execute JavaScript in a sandboxed REPL. {state_line} No {missing} real clock. Top-level \
         `await` is supported; a final-expression Promise resolves before the call returns. Only \
         one call can run at a time: do not issue parallel calls; use `Promise.allSettled` inside \
         a single call instead."
    )
}

/// Python's `to_camel_case`.
pub fn to_camel_case(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        if matches!(c, '-' | '_')
            && let Some(next) = chars.peek().copied().filter(char::is_ascii_lowercase)
        {
            out.push(next.to_ascii_uppercase());
            chars.next();
            continue;
        }
        out.push(c);
    }
    out
}

/// Python's `is_valid_js_identifier`.
pub fn is_valid_js_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic() || matches!(c, '_' | '$'))
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$'))
}

/// Python's `render_tools_namespace`.
fn render_tools_namespace() -> String {
    let (call, names, has) = (json!(TOOLS_CALL), json!(TOOLS_NAMES), json!(TOOLS_HAS));
    format!(
        "{{ const fn = (name) => (input) => globalThis[{call}](name, input); const has = (name) \
         => typeof name === 'string' && globalThis[{has}](name); globalThis.tools = new Proxy({{}}, \
         {{ get(target, name) {{ return has(name) ? fn(name) : Reflect.get(target, name); }}, \
         has(_, name) {{ return has(name); }}, ownKeys() {{ return globalThis[{names}](); }}, \
         getOwnPropertyDescriptor(_, name) {{ return has(name) ? {{ value: fn(name), enumerable: \
         true, configurable: true, writable: false }} : undefined; }}, }}); }} undefined"
    )
}

/// Python's `render_ptc_prompt`.
fn render_ptc_prompt(tools: &[ToolDefinition], tool_name: &str) -> String {
    if tools.is_empty() {
        return String::new();
    }
    let body: Vec<String> = tools.iter().map(render_tool_block).collect();
    prompt_text::PTC_PROMPT_TEMPLATE
        .replace("{tool_name}", tool_name)
        .replace("{body}", &body.join("\n\n"))
        .replace("{search_line}", "")
}

/// Python's `_render_tool_block`.
fn render_tool_block(tool: &ToolDefinition) -> String {
    let description = tool.description.trim().lines().next().unwrap_or_default();
    let schema = dereference(&tool.parameters, &tool.parameters, 0);
    format!("/** {description} */\n{}", render_signature(&to_camel_case(&tool.name), &schema))
}

/// Python's `dereference_refs` for local `#/$defs/` and `#/definitions/`.
fn dereference(value: &Value, root: &Value, depth: usize) -> Value {
    if depth > 32 {
        return value.clone();
    }
    match value {
        Value::Object(map) => {
            if let Some(reference) = map.get("$ref").and_then(Value::as_str)
                && let Some(path) = reference.strip_prefix("#/")
            {
                let target = path.split('/').try_fold(root, |node, part| node.get(part));
                if let Some(target) = target {
                    return dereference(target, root, depth + 1);
                }
            }
            Value::Object(
                map.iter().map(|(k, v)| (k.clone(), dereference(v, root, depth + 1))).collect(),
            )
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| dereference(v, root, depth + 1)).collect())
        }
        other => other.clone(),
    }
}

/// Python's `_render_signature` with an `unknown` return type.
fn render_signature(name: &str, schema: &Value) -> String {
    let default = format!("tools.{name}(input: Record<string, unknown>): Promise<unknown>");
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return default;
    };
    let required: HashSet<&str> = schema
        .get("required")
        .and_then(Value::as_array)
        .map(|items| items.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let fields: Vec<String> = properties
        .iter()
        .map(|(key, prop)| {
            let optional = if required.contains(key.as_str()) { "" } else { "?" };
            let prefix = match prop.get("description").and_then(Value::as_str) {
                Some(description) if !description.is_empty() => {
                    format!("/**\n *{description}\n */ ")
                }
                _ => String::new(),
            };
            format!("  {prefix}{key}{optional}: {};", json_schema_to_ts(prop))
        })
        .collect();
    if fields.is_empty() {
        return default;
    }
    format!("tools.{name}(input: {{\n{}\n}}): Promise<unknown>", fields.join("\n"))
}

/// Python's `json.dumps` of a value, with `", "` and `": "` separators.
fn python_json(value: &Value) -> String {
    match value {
        Value::Array(items) => {
            format!("[{}]", items.iter().map(python_json).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", json!(k), python_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        other => other.to_string(),
    }
}

/// Python's `_json_schema_to_ts`.
fn json_schema_to_ts(prop: &Value) -> String {
    let Some(map) = prop.as_object() else { return "unknown".into() };
    if let Some(constant) = map.get("const") {
        return python_json(constant);
    }
    if let Some(values) = map.get("enum").and_then(Value::as_array) {
        return values.iter().map(python_json).collect::<Vec<_>>().join(" | ");
    }
    for (key, separator) in [("anyOf", " | "), ("oneOf", " | "), ("allOf", " & ")] {
        if let Some(parts) = map.get(key).and_then(Value::as_array) {
            let mut seen = Vec::new();
            for part in parts.iter().map(json_schema_to_ts) {
                if !seen.contains(&part) {
                    seen.push(part);
                }
            }
            return seen.join(separator);
        }
    }
    match map.get("type").and_then(Value::as_str) {
        Some("string") => "string".into(),
        Some("integer" | "number") => "number".into(),
        Some("boolean") => "boolean".into(),
        Some("null") => "null".into(),
        Some("array") => match map.get("items") {
            Some(items @ Value::Object(inner)) => {
                let rendered = json_schema_to_ts(items);
                let union =
                    ["anyOf", "oneOf", "allOf", "enum"].iter().any(|key| inner.contains_key(*key));
                if union { format!("({rendered})[]") } else { format!("{rendered}[]") }
            }
            _ => "unknown[]".into(),
        },
        Some("object") => {
            if let Some(properties) =
                map.get("properties").and_then(Value::as_object).filter(|p| !p.is_empty())
            {
                let required: HashSet<&str> = map
                    .get("required")
                    .and_then(Value::as_array)
                    .map(|items| items.iter().filter_map(Value::as_str).collect())
                    .unwrap_or_default();
                let fields: Vec<String> = properties
                    .iter()
                    .map(|(k, v)| {
                        let optional = if required.contains(k.as_str()) { "" } else { "?" };
                        format!("{k}{optional}: {}", json_schema_to_ts(v))
                    })
                    .collect();
                return format!("{{ {} }}", fields.join("; "));
            }
            match map.get("additionalProperties") {
                Some(values @ Value::Object(inner)) if !inner.is_empty() => {
                    format!("Record<string, {}>", json_schema_to_ts(values))
                }
                _ => "Record<string, unknown>".into(),
            }
        }
        _ => "unknown".into(),
    }
}

/// Python's `_truncate`.
fn truncate(text: &str, limit: usize, dropped: Option<usize>) -> String {
    let length = text.chars().count();
    let marker = |n: usize| TRUNCATE_MARKER.replace("{n}", &n.to_string());
    if let Some(dropped) = dropped {
        let marker = marker(dropped);
        let marker_length = marker.chars().count();
        if marker_length >= limit {
            return marker.chars().take(limit).collect();
        }
        let keep = limit - marker_length;
        return text.chars().take(keep).collect::<String>() + &marker;
    }
    if length <= limit {
        return text.to_owned();
    }
    let keep = limit.saturating_sub(marker(0).chars().count());
    text.chars().take(keep).collect::<String>() + &marker(length - keep)
}

fn xml_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Python's `format_outcome`.
fn format_outcome(outcome: &Outcome, max_result_chars: usize) -> String {
    let mut parts = Vec::new();
    if !outcome.stdout.is_empty() || outcome.stdout_truncated_chars > 0 {
        let stdout = if outcome.stdout_truncated_chars > 0 {
            truncate(&outcome.stdout, max_result_chars, Some(outcome.stdout_truncated_chars))
        } else {
            outcome.stdout.clone()
        };
        parts.push(format!("<stdout>\n{stdout}\n</stdout>"));
    }
    match &outcome.error_type {
        Some(error_type) => {
            let mut inner = outcome.error_message.clone();
            if let Some(stack) = &outcome.error_stack {
                inner = format!("{inner}\n{stack}");
            }
            parts.push(format!(
                "<error type=\"{}\">{}</error>",
                xml_escape(error_type),
                xml_escape(&truncate(&inner, max_result_chars, None))
            ));
        }
        None => {
            let body = outcome.result.as_deref().unwrap_or("undefined");
            let kind = outcome
                .result_kind
                .as_ref()
                .map(|kind| format!(" kind=\"{kind}\""))
                .unwrap_or_default();
            parts.push(format!(
                "<result{kind}>{}</result>",
                xml_escape(&truncate(body, max_result_chars, None))
            ));
        }
    }
    parts.join("\n")
}

/// A context kept for a slot, Python's `_Slot`.
struct Slot {
    commands: mpsc::Sender<Command>,
    running: Arc<Mutex<bool>>,
    tasks: Arc<Semaphore>,
}

/// Python's `_Registry`: contexts by slot id, the least recently used
/// dropped beyond 32.
#[derive(Default)]
struct Registry {
    slots: HashMap<String, Arc<Slot>>,
    order: VecDeque<String>,
}

static REGISTRY: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);

impl Registry {
    fn acquire(id: &str, settings: Settings, concurrency: usize) -> Result<Arc<Slot>> {
        let mut registry = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
        registry.order.retain(|other| other != id);
        registry.order.push_back(id.to_owned());
        if let Some(slot) = registry.slots.get(id) {
            return Ok(Arc::clone(slot));
        }
        let commands = engine::spawn(settings)
            .map_err(|e| Error::Tool(format!("the interpreter could not start: {e}")))?;
        let slot = Arc::new(Slot {
            commands,
            running: Arc::default(),
            tasks: Arc::new(Semaphore::new(concurrency)),
        });
        registry.slots.insert(id.to_owned(), Arc::clone(&slot));
        while registry.order.len() > MAX_SLOTS {
            if let Some(old) = registry.order.pop_front() {
                registry.slots.remove(&old);
            }
        }
        Ok(slot)
    }

    /// Python's `lease_if_exists`.
    fn get(id: &str) -> Option<Arc<Slot>> {
        REGISTRY.lock().unwrap_or_else(PoisonError::into_inner).slots.get(id).cloned()
    }

    /// Python's `close_context`: not under an evaluation that still runs.
    fn close(id: &str, keep: Option<Arc<Vec<u8>>>) {
        let Some(slot) = Self::get(id) else { return };
        if *slot.running.lock().unwrap_or_else(PoisonError::into_inner) {
            return;
        }
        let _ = slot.commands.send(Command::Close { keep });
    }
}

impl Inner {
    fn settings(&self) -> Settings {
        Settings {
            capture_console: self.capture_console,
            max_stdout_chars: self.max_result_chars,
            memory_limit: Some(self.memory_limit),
            subagents: self.subagents,
        }
    }

    /// Python's `_snapshot_authenticated`.
    fn authenticated(&self, payload: &[u8], state: &AgentState, id: &str) -> bool {
        let Some(key) = &self.signing_key else { return true };
        let tag = snapshot::decode(state.data.get(snapshot::HMAC_KEY));
        if snapshot::verify(key, payload, id, tag.as_deref()) {
            return true;
        }
        tracing::warn!(
            "Rejecting QuickJS snapshot for slot_id={id}: HMAC verification failed (missing or \
             tampered signature). Snapshot will not be restored."
        );
        false
    }

    /// Python's `_snapshot_for_eval`: the saved state to restore.
    fn snapshot_for_eval(&self, state: &AgentState, id: &str) -> Option<Vec<u8>> {
        if self.mode != PersistenceMode::Thread {
            return None;
        }
        let payload = snapshot::decode(state.data.get(snapshot::PAYLOAD_KEY))?;
        self.authenticated(&payload, state, id).then_some(payload)
    }

    /// Python's `_snapshot_update`.
    fn snapshot_update(&self, payload: &[u8], prior: &[u8], id: &str) -> AgentUpdate {
        let limit = self.max_snapshot_bytes.unwrap_or(self.memory_limit);
        if payload.len() > limit {
            tracing::warn!(
                "Dropping QuickJS snapshot for slot_id={id} (size={} bytes exceeds \
                 max_snapshot_bytes={limit})",
                payload.len()
            );
            return cleared();
        }
        let mut update = AgentUpdate::default()
            .with_data(snapshot::PAYLOAD_KEY, snapshot::encode_snapshot(payload, prior));
        if let Some(key) = &self.signing_key {
            update = update
                .with_data(snapshot::HMAC_KEY, snapshot::encode(&snapshot::sign(key, payload, id)));
        }
        update
    }

    /// Python's `filter_tools_for_ptc` over the agent's tools.
    fn ptc_tools(
        &self,
        next: &NextTool<'_>,
        visible: Option<&HashSet<String>>,
    ) -> Vec<Arc<dyn AgentTool>> {
        let Some(ptc) = &self.ptc else { return Vec::new() };
        let mut seen = HashSet::new();
        let mut tools = Vec::new();
        for tool in &ptc.tools {
            let name = tool.definition().name.clone();
            if name != self.tool_name && seen.insert(name) {
                tools.push(Arc::clone(tool));
            }
        }
        for name in next.tool_names() {
            let allowed = ptc.names.iter().any(|allowed| allowed == name)
                && name != self.tool_name
                && visible.is_none_or(|visible| visible.contains(name));
            if allowed && seen.insert(name.to_owned()) {
                tools.extend(next.tool(name));
            }
        }
        tools
    }
}

/// Clears the saved state and its signature.
fn cleared() -> AgentUpdate {
    AgentUpdate::default()
        .with_data(snapshot::PAYLOAD_KEY, Value::Null)
        .with_data(snapshot::HMAC_KEY, Value::Null)
}

fn slot_id(state: &AgentState) -> Result<String> {
    match state.data.get(SLOT_ID_KEY).and_then(Value::as_str) {
        Some(id) if !id.is_empty() => Ok(id.to_owned()),
        _ => Err(Error::InvalidInput(
            "QuickJS private state is missing `_quickjs_slot_id`; \
             `CodeInterpreterMiddleware.before_agent` must run before eval."
                .into(),
        )),
    }
}

struct EvalTool {
    inner: Arc<Inner>,
    definition: ToolDefinition,
}

#[async_trait]
impl AgentTool for EvalTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let args: EvalSchema = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let inner = &self.inner;
        let id = slot_id(&runtime.state)?;
        let resolved = inner
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&runtime.call_id)
            .unwrap_or_default();
        let slot = Registry::acquire(&id, inner.settings(), inner.max_subagent_concurrency)?;
        let restore = inner.snapshot_for_eval(&runtime.state, &id).map(Arc::new);
        let (outcome, update) =
            run_eval(inner, &slot, args.code, resolved, restore, &runtime).await;
        if let Some(error) = outcome.raised {
            return Err(Error::Tool(error));
        }
        if outcome.restore_failed {
            // Python's `_restore_error_output`.
            let outcome = Outcome::error(
                "_SnapshotRestoreError",
                "Failed to restore JavaScript state; saved state was cleared. The requested \
                 code was not executed.",
            );
            let content = format_outcome(&outcome, inner.max_result_chars);
            return Ok(ToolOutput::from(content).with_update(cleared()));
        }
        let content = format_outcome(&outcome, inner.max_result_chars);
        Ok(ToolOutput::from(content).with_update(update))
    }
}

/// Runs one evaluation and answers the host calls it makes.
async fn run_eval(
    inner: &Inner,
    slot: &Slot,
    code: String,
    resolved: Resolved,
    restore: Option<Arc<Vec<u8>>>,
    runtime: &ToolRuntime,
) -> (Outcome, AgentUpdate) {
    {
        let mut running = slot.running.lock().unwrap_or_else(PoisonError::into_inner);
        if *running {
            return (
                Outcome::error(
                    "ConcurrentEval",
                    "this code did not run: another REPL call is still running. Rerun it after \
                     that call returns, or combine both into one call and use Promise.allSettled \
                     inside it for parallel work.",
                ),
                AgentUpdate::default(),
            );
        }
        *running = true;
    }
    let _done = Release(Arc::clone(&slot.running));
    let mut tools: HashMap<String, Arc<dyn AgentTool>> = HashMap::new();
    let mut bindings = Bindings {
        ptc: inner.ptc.is_some(),
        fs: inner.fs.is_some(),
        max_ptc_calls: inner.max_ptc_calls,
        ..Bindings::default()
    };
    for tool in &resolved.tools {
        let name = tool.definition().name.clone();
        let camel = to_camel_case(&name);
        if !is_valid_js_identifier(&camel) {
            continue;
        }
        bindings.tools.push((camel.clone(), true));
        tools.insert(camel.clone(), Arc::clone(tool));
        if name != camel {
            bindings.aliases.insert(name, camel);
        }
    }
    let names: HashSet<String> = tools.keys().cloned().collect();
    bindings.aliases.retain(|alias, _| !names.contains(alias));
    let (events_in, mut events) = tokio::sync::mpsc::unbounded_channel();
    let (replies_in, replies) = mpsc::channel();
    let job = Job {
        code,
        timeout: inner.timeout,
        bindings,
        restore,
        close_after: inner.mode == PersistenceMode::Call,
        events: events_in,
        replies,
    };
    if slot.commands.send(Command::Eval(job)).is_err() {
        return (Outcome::error("Error", "the interpreter stopped"), AgentUpdate::default());
    }
    let mut update = AgentUpdate::default();
    let mut running: JoinSet<(u64, HostResult, AgentUpdate)> = JoinSet::new();
    // As in Python, where a state update of a call is applied at once, later
    // calls of the same eval see what earlier ones changed.
    let mut view = runtime.clone();
    loop {
        tokio::select! {
            event = events.recv() => match event {
                Some(Event::Host { id, call }) => {
                    let work = host_call(inner, &tools, &resolved, slot, call, &view);
                    running.spawn(async move {
                        let (result, update) = work.await;
                        (id, result, update)
                    });
                }
                Some(Event::Done(outcome)) => return (outcome, update),
                None => return (Outcome::error("Error", "the interpreter stopped"), update),
            },
            Some(Ok((id, result, change))) = running.join_next(), if !running.is_empty() => {
                if change != AgentUpdate::default() {
                    let mut state = (*view.state).clone();
                    if state.apply(change.clone()).is_ok() {
                        view.state = Arc::new(state);
                    }
                }
                update.merge(change);
                let _ = replies_in.send((id, result));
            }
        }
    }
}

/// A host call's answer.
type HostResult = std::result::Result<Value, Failure>;

/// Clears the running flag of a slot when dropped.
struct Release(Arc<Mutex<bool>>);

impl Drop for Release {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = false;
    }
}

type HostFuture =
    std::pin::Pin<Box<dyn std::future::Future<Output = (HostResult, AgentUpdate)> + Send>>;

fn error_message(error: &Error) -> String {
    match error {
        Error::Tool(message) | Error::InvalidInput(message) => message.clone(),
        other => other.to_string(),
    }
}

fn bridge(error_type: &str, message: impl Into<String>) -> Failure {
    Failure::Bridge { error_type: error_type.into(), message: message.into() }
}

/// Starts the work of one host call.
fn host_call(
    inner: &Inner,
    tools: &HashMap<String, Arc<dyn AgentTool>>,
    resolved: &Resolved,
    slot: &Slot,
    call: HostCall,
    runtime: &ToolRuntime,
) -> HostFuture {
    match call {
        HostCall::Tool { name, input } => {
            let tool = tools.get(&name).cloned();
            let mut runtime = runtime.clone();
            Box::pin(async move {
                let Some(tool) = tool else {
                    return (
                        Err(bridge("TypeError", format!("tools.{name} is no longer available"))),
                        AgentUpdate::default(),
                    );
                };
                let tool_name = tool.definition().name.clone();
                runtime.call_id = format!("ptc_{tool_name}_{:08x}", fastrand::u32(..));
                match tool.call(input, runtime).await {
                    Ok(output) => (Ok(Value::String(output.content)), output.update),
                    Err(error) => {
                        (Err(Failure::Other(error_message(&error))), AgentUpdate::default())
                    }
                }
            })
        }
        HostCall::Task { payload, ordinal } => {
            let task = resolved.task.clone();
            let mut runtime = runtime.clone();
            let permits = Arc::clone(&slot.tasks);
            Box::pin(async move {
                let fail = |kind: &str, message: &str| {
                    (Err(bridge(kind, message)), AgentUpdate::default())
                };
                let text = |key: &str| {
                    payload
                        .get(key)
                        .and_then(Value::as_str)
                        .filter(|v| !v.is_empty())
                        .map(str::to_owned)
                };
                let Some(description) = text("description") else {
                    return fail(
                        "ValueError",
                        "task() requires non-empty string field `description`",
                    );
                };
                let Some(subagent_type) = text("subagentType") else {
                    return fail(
                        "ValueError",
                        "task() requires non-empty string field `subagentType`",
                    );
                };
                let label = payload.get("label");
                if label.is_some_and(|label| !label.is_string() && !label.is_null()) {
                    return fail(
                        "ValueError",
                        "task() field `label` must be a string when provided",
                    );
                }
                let schema = payload.get("responseSchema").filter(|schema| !schema.is_null());
                if schema.is_some_and(|schema| !schema.is_object()) {
                    return fail(
                        "ValueError",
                        "task() field `responseSchema` must be an object when provided",
                    );
                }
                // Python strips the label; a blank one is no label.
                let label = label
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|l| !l.is_empty())
                    .map(str::to_owned);
                let Some(task) = task else {
                    return fail("RuntimeError", "task tool not configured for this eval");
                };
                let Ok(_permit) = permits.acquire().await else {
                    return fail("RuntimeError", "the interpreter stopped");
                };
                // Python's `call_subagent_task_tool`.
                let schema = match schema.and_then(Value::as_object) {
                    Some(schema) => {
                        if let Err(message) = subagent::validate_response_schema(schema) {
                            return fail("ValueError", &message);
                        }
                        Some(subagent::ensure_schema_title(schema))
                    }
                    None => None,
                };
                let eval_id = Some(runtime.call_id.clone()).filter(|id| !id.is_empty());
                let subagent_id = subagent::derive_dispatch_id(
                    eval_id.as_deref(),
                    &task.definition().name,
                    ordinal,
                    &description,
                    &subagent_type,
                    label.as_deref(),
                    schema.as_ref(),
                );
                // Observability never breaks dispatch: emit errors are ignored.
                let _ = runtime.context.emit(subagent::start_event(
                    &subagent_id,
                    eval_id.as_deref(),
                    &subagent_type,
                    label.as_deref(),
                    &description,
                ));
                let mut args = Map::new();
                args.insert("description".into(), description.into());
                args.insert("subagent_type".into(), subagent_type.into());
                if let Some(schema) = &schema {
                    args.insert("response_schema".into(), Value::Object(schema.clone()));
                }
                let context = runtime.context.clone();
                runtime.call_id.clone_from(&subagent_id);
                let started = std::time::Instant::now();
                let elapsed_ms =
                    || u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
                match task.call(Value::Object(args), runtime).await {
                    Ok(output) => {
                        let _ = context.emit(subagent::finish_event(
                            &subagent_id,
                            eval_id.as_deref(),
                            elapsed_ms(),
                            None,
                        ));
                        let value = match schema {
                            Some(_) => serde_json::from_str(&output.content)
                                .unwrap_or(Value::String(output.content)),
                            None => Value::String(output.content),
                        };
                        (Ok(value), output.update)
                    }
                    Err(error) => {
                        // Python re-raises `GraphInterrupt` without an event.
                        if !matches!(error, Error::Interrupted) {
                            let _ = context.emit(subagent::finish_event(
                                &subagent_id,
                                eval_id.as_deref(),
                                elapsed_ms(),
                                Some(&error_message(&error)),
                            ));
                        }
                        (Err(bridge("RuntimeError", error_message(&error))), AgentUpdate::default())
                    }
                }
            })
        }
        HostCall::Fs { op, args } => {
            let backend = inner.fs.clone();
            let state = Arc::clone(&runtime.state);
            let context = runtime.context.clone();
            Box::pin(async move {
                let Some(backend) = backend else {
                    return (
                        Ok(json!({"error": {"message": "fs is not available", "code": "ENOSYS"}})),
                        AgentUpdate::default(),
                    );
                };
                let run = Run { state: &state, context: &context };
                let (reply, update) = fs::run(&*backend, &op, &args, run).await;
                (Ok(reply), update)
            })
        }
    }
}

mod fs;

#[async_trait]
impl Middleware for CodeInterpreter {
    fn name(&self) -> String {
        "CodeInterpreterMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_agent().with_after_agent().with_wrap_tool_call()
    }

    /// Python's `REPLState`: the slot, the snapshot (a `DeltaChannel`) and
    /// its signature, all private.
    fn state_schema(&self) -> Result<Option<langchain::agents::StateSchema>> {
        let schema = serde_json::json!({
            "type": "object",
            "properties": {
                SLOT_ID_KEY: {"type": "string"},
                snapshot::PAYLOAD_KEY: {},
                snapshot::HMAC_KEY: {},
            },
        });
        Ok(Some(
            langchain::agents::StateSchema::from_json_schema(schema)?
                .private(SLOT_ID_KEY)
                .private(snapshot::PAYLOAD_KEY)
                .private(snapshot::HMAC_KEY),
        ))
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        let inner = &self.inner;
        let mut definition = ToolDefinition::of::<EvalSchema>(
            &inner.tool_name,
            render_eval_tool_description(inner.mode, inner.fs.is_some()),
        )?;
        if let Some(code) = definition.parameters.pointer_mut("/properties/code")
            && let Some(code) = code.as_object_mut()
        {
            code.insert("description".into(), render_eval_tool_code_doc(inner.mode).into());
        }
        Ok(vec![Arc::new(EvalTool { inner: Arc::clone(inner), definition })])
    }

    /// Python's `before_agent`: a slot id for the thread. A context is kept
    /// only if it is still in the state the thread saved; otherwise the next
    /// evaluation restores that state. A saved state with a bad signature is
    /// cleared.
    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let inner = &self.inner;
        let mut update = AgentUpdate::default();
        let id = match slot_id(state) {
            Ok(id) => {
                inner.visible.lock().unwrap_or_else(PoisonError::into_inner).remove(&id);
                Registry::close(&id, inner.snapshot_for_eval(state, &id).map(Arc::new));
                id
            }
            Err(_) => {
                let id = format!("qjs_{:016x}{:016x}", fastrand::u64(..), fastrand::u64(..));
                update = update.with_data(SLOT_ID_KEY, Value::String(id.clone()));
                id
            }
        };
        if inner.mode == PersistenceMode::Thread
            && let Some(payload) = snapshot::decode(state.data.get(snapshot::PAYLOAD_KEY))
            && !inner.authenticated(&payload, state, &id)
        {
            update.merge(cleared());
        }
        Ok(if update == AgentUpdate::default() { Hook::default() } else { Hook::from(update) })
    }

    /// Python's `after_agent`: in `thread` mode the context is saved to the
    /// state if an evaluation changed it; in the other modes it is closed.
    async fn after_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let inner = &self.inner;
        let id = slot_id(state)?;
        inner.visible.lock().unwrap_or_else(PoisonError::into_inner).remove(&id);
        if inner.mode != PersistenceMode::Thread {
            Registry::close(&id, None);
            return Ok(Hook::default());
        }
        let Some(slot) = Registry::get(&id) else { return Ok(Hook::default()) };
        let (reply, payload) = tokio::sync::oneshot::channel();
        let created = match slot.commands.send(Command::Snapshot(reply)) {
            Ok(()) => payload.await.unwrap_or_else(|_| Err("the interpreter stopped".into())),
            Err(_) => Err("the interpreter stopped".into()),
        };
        let update = match created {
            Ok(None) => return Ok(Hook::default()),
            Ok(Some(payload)) => {
                let prior = snapshot::decode(state.data.get(snapshot::PAYLOAD_KEY));
                inner.snapshot_update(&payload, prior.as_deref().unwrap_or_default(), &id)
            }
            Err(e) => {
                tracing::warn!("Failed to create QuickJS snapshot for slot_id={id}: {e}");
                cleared()
            }
        };
        Ok(Hook::from(update))
    }

    /// Python's `wrap_model_call`: the interpreter's part of the system
    /// prompt, with the tools code may call.
    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let inner = &self.inner;
        let names: HashSet<String> =
            request.chat.tools.iter().map(|tool| tool.name.clone()).collect();
        let files = inner.fs.is_some();
        let subagent_section = if inner.subagents && names.contains("task") {
            render_subagent_system_prompt(
                inner.mode,
                &inner.tool_name,
                inner.max_subagent_concurrency,
                files,
            )
        } else {
            String::new()
        };
        let exposed: Vec<ToolDefinition> = match &inner.ptc {
            None => Vec::new(),
            Some(ptc) => {
                let mut seen = HashSet::new();
                let mut exposed = Vec::new();
                for tool in &ptc.tools {
                    let definition = tool.definition();
                    if definition.name != inner.tool_name && seen.insert(definition.name.clone()) {
                        exposed.push(definition.clone());
                    }
                }
                for tool in &request.chat.tools {
                    if ptc.names.contains(&tool.name)
                        && tool.name != inner.tool_name
                        && seen.insert(tool.name.clone())
                    {
                        exposed.push(tool.clone());
                    }
                }
                exposed.retain(|tool| is_valid_js_identifier(&to_camel_case(&tool.name)));
                if let Ok(id) = slot_id(&request.state) {
                    inner
                        .visible
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .insert(id, names.clone());
                }
                exposed
            }
        };
        let mut prompt = render_repl_system_prompt(
            &inner.tool_name,
            inner.timeout,
            inner.memory_limit / (1024 * 1024),
            inner.max_result_chars,
            inner.mode,
            !exposed.is_empty(),
            files,
            inner.capture_console,
        ) + &subagent_section
            + &render_ptc_prompt(&exposed, &inner.tool_name);
        if files {
            prompt = prompt.trim_end_matches('\n').to_owned() + prompt_text::FS_SYSTEM_PROMPT;
        }
        request.append_system_prompt(&prompt);
        next.run(request).await
    }

    /// Finds the tools an `eval` call may use, Python's live `runtime.tools`.
    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let inner = &self.inner;
        if request.call.name == inner.tool_name {
            let visible = slot_id(&request.state).ok().and_then(|id| {
                inner.visible.lock().unwrap_or_else(PoisonError::into_inner).get(&id).cloned()
            });
            let resolved = Resolved {
                tools: inner.ptc_tools(&next, visible.as_ref()),
                task: next.tool("task"),
            };
            inner
                .pending
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(request.call.id.clone(), resolved);
        }
        next.run(request).await
    }
}

/// Keeps the error mapping of downloads in one place.
fn node_code(error: FileOperationError) -> Option<&'static str> {
    match error {
        FileOperationError::FileNotFound => Some("ENOENT"),
        FileOperationError::IsDirectory => Some("EISDIR"),
        FileOperationError::PermissionDenied => Some("EACCES"),
        FileOperationError::InvalidPath => Some("EINVAL"),
        FileOperationError::Failed => None,
    }
}

/// Paths below the root.
fn parse_path(path: &str) -> Option<VirtualPath> {
    VirtualPath::parse(path).ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn outcomes_are_formatted_as_in_python() {
        let outcome = Outcome { result: Some("3".into()), ..Outcome::default() };
        assert_eq!(format_outcome(&outcome, 100), "<result>3</result>");
        let outcome = Outcome {
            stdout: "hi".into(),
            error_type: Some("TypeError".into()),
            error_message: "a < b".into(),
            ..Outcome::default()
        };
        assert_eq!(
            format_outcome(&outcome, 100),
            "<stdout>\nhi\n</stdout>\n<error type=\"TypeError\">a &lt; b</error>"
        );
        assert_eq!(
            truncate("abcdefghijklmnopqrstuvwxyz0123456789", 30, None),
            "abcdefghi… [truncated 27 chars]"
        );
    }

    #[test]
    fn names_become_camel_case() {
        assert_eq!(to_camel_case("read_file"), "readFile");
        assert_eq!(to_camel_case("web-search"), "webSearch");
        assert!(is_valid_js_identifier("readFile"));
        assert!(!is_valid_js_identifier("1x"));
        assert_eq!(thousands(40000), "40,000");
    }
}
