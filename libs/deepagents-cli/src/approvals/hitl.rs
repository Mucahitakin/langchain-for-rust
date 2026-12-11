//! The stock approval prompts of the CLI agent, Python's
//! `_add_interrupt_on`, the `_format_*_description` callbacks, and
//! `AsyncApprovalHITLMiddleware` of `agent.py`.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use langchain::agents::middleware::{
    Hook, HookKind, Hooks, HumanInTheLoop, InterruptOnConfig, Jump, Middleware, NextTool,
    ToolRequest,
};
use langchain::agents::{AgentState, DecisionKind, StateSchema, ToolOutput};
use langchain_core::tools::Tool;
use langchain_core::{Result, ToolCall};
use langgraph::Context;
use serde_json::Value;
use unicode_general_category::{GeneralCategory, get_general_category};

use super::auto::rules::mcp_tool_is_coherently_read_only;
use super::mode::{
    ApprovalMode, CliContext, resolve_approval_mode, should_interrupt_tool_call_with,
};
use crate::glyphs::{Glyphs, UNICODE_GLYPHS};
use crate::tui::text::{
    detect_dangerous_unicode, py_str, py_truthy, render_with_unicode_markers,
    strip_dangerous_unicode, summarize_issues,
};
use crate::tui::url_safety::{check_url_safety, format_warning_detail};

/// Python's `REQUIRE_COMPACT_TOOL_APPROVAL`.
pub const REQUIRE_COMPACT_TOOL_APPROVAL: bool = true;

/// The description of the async subagent tools.
const ASYNC_SUBAGENT_DESCRIPTION: &str = "Launch, update, or cancel a remote async subagent.";

/// The description of a gated MCP tool.
pub const MCP_TOOL_DESCRIPTION: &str = "This MCP action can mutate or access an external system.";

/// The description of `compact_conversation`.
const COMPACT_DESCRIPTION: &str = "Offloads older messages to backend storage and replaces them \
                                   with a summary, freeing context window space. Recent messages \
                                   are kept as-is. Full history remains available for retrieval.";

tokio::task_local! {
    /// Python's `_RoutingDecision`: the mode `AsyncApprovalHitl` resolved
    /// for the stock routing it is running. Task-local, so graph input
    /// cannot forge it and concurrent runs do not share it.
    static ROUTED_MODE: ApprovalMode;
}

/// The mode the enclosing approval middleware resolved, Python's
/// `_async_routing_mode`.
pub fn routed_mode() -> Option<ApprovalMode> {
    ROUTED_MODE.try_with(|mode| *mode).ok()
}

/// Runs `future` with `mode` as the routed mode.
pub async fn with_routed_mode<F: std::future::Future>(mode: ApprovalMode, future: F) -> F::Output {
    ROUTED_MODE.scope(mode, future).await
}

/// Python's `_should_interrupt_tool_call` with the routed mode, the `when`
/// predicate of every gated tool.
pub fn should_interrupt(request: &ToolRequest, auto_mode_enabled: bool) -> bool {
    should_interrupt_tool_call_with(request, routed_mode(), auto_mode_enabled)
}

/// Python's `sanitize_control_chars`.
pub fn sanitize_control_chars(
    text: &str,
    keep_newlines: bool,
    collapse_whitespace: bool,
) -> String {
    let cleaned: String = strip_dangerous_unicode(text)
        .chars()
        .map(|c| {
            let allowed = c == ' ' || (keep_newlines && c == '\n');
            if allowed || !is_other(c) { c } else { ' ' }
        })
        .collect();
    if !collapse_whitespace {
        return cleaned;
    }
    let collapse = |line: &str| line.split_whitespace().collect::<Vec<_>>().join(" ");
    if keep_newlines {
        cleaned.split('\n').map(collapse).collect::<Vec<_>>().join("\n")
    } else {
        collapse(&cleaned)
    }
}

/// Unicode category `C*`.
fn is_other(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
    )
}

fn arg<'a>(call: &'a ToolCall, key: &str) -> Option<&'a Value> {
    call.args.get(key)
}

fn arg_str(call: &ToolCall, key: &str, default: &str) -> String {
    arg(call, key).map_or_else(|| default.to_owned(), py_str)
}

/// Python's `_format_write_file_description`.
pub fn format_write_file_description(call: &ToolCall) -> String {
    let path = arg_str(call, "file_path", "unknown");
    let action = if Path::new(&path).exists() { "Overwrite" } else { "Create" };
    format!("Action: {action} file")
}

/// Python's `_format_edit_file_description`.
pub fn format_edit_file_description(call: &ToolCall) -> String {
    let replace_all = arg(call, "replace_all").is_some_and(py_truthy);
    let scope = if replace_all { "all occurrences" } else { "single occurrence" };
    format!("Action: Replace text ({scope})")
}

/// Python's `_format_delete_description`.
pub fn format_delete_description(_call: &ToolCall) -> String {
    "Action: Delete file or directory".to_owned()
}

/// Python's `_format_web_search_description`.
pub fn format_web_search_description(call: &ToolCall, glyphs: &Glyphs) -> String {
    let query = arg_str(call, "query", "unknown");
    let max_results = arg_str(call, "max_results", "5");
    format!(
        "Query: {query}\nMax results: {max_results}\n\n{}  This will use Tavily API credits",
        glyphs.warning
    )
}

/// Python's `_format_fetch_url_description`.
pub fn format_fetch_url_description(call: &ToolCall, glyphs: &Glyphs) -> String {
    let url = arg_str(call, "url", "unknown");
    let display_url = strip_dangerous_unicode(&url);
    let timeout = arg_str(call, "timeout", "30");
    let safety = check_url_safety(&url);
    let mut warning_lines = Vec::new();
    if !safety.safe {
        let detail = format_warning_detail(&safety.warnings);
        warning_lines.push(format!("{}  URL warning: {detail}", glyphs.warning));
    }
    if let Some(domain) = &safety.decoded_domain {
        warning_lines.push(format!("{}  Decoded domain: {domain}", glyphs.warning));
    }
    let mut warning_block = warning_lines.join("\n");
    if !warning_block.is_empty() {
        warning_block = format!("\n{warning_block}");
    }
    format!(
        "URL: {display_url}\nTimeout: {timeout}s\n\n{}  Will fetch and convert web content to \
         markdown{warning_block}",
        glyphs.warning
    )
}

/// Python's `_format_task_description`.
pub fn format_task_description(call: &ToolCall, glyphs: &Glyphs) -> String {
    let description = arg_str(call, "description", "unknown");
    let subagent_type = arg_str(call, "subagent_type", "unknown");
    let preview = if description.chars().count() > 500 {
        format!("{}...", description.chars().take(500).collect::<String>())
    } else {
        description
    };
    let horizontal = if *glyphs == UNICODE_GLYPHS { "─" } else { "-" };
    let separator = horizontal.repeat(40);
    let warning = "Subagent will have access to file operations and shell commands";
    format!(
        "Subagent Type: {subagent_type}\n\n{w} {warning} {w}\n\nTask Instructions:\n{separator}\n\
         {preview}",
        w = glyphs.warning
    )
}

/// Python's `_format_execute_description`: the working directory is the
/// run's bound workspace, else `fallback_cwd` (Python's server project
/// context, then the process directory).
pub fn format_execute_description(
    call: &ToolCall,
    context: &Context,
    fallback_cwd: &Path,
    glyphs: &Glyphs,
) -> String {
    let command_raw = arg_str(call, "command", "N/A");
    let command = strip_dangerous_unicode(&command_raw);
    let workspace_cwd = context
        .context_any()
        .and_then(|payload| CliContext::from_payload(payload.as_ref()))
        .and_then(|ctx| ctx.workspace.get("cwd").and_then(Value::as_str).map(str::to_owned))
        .filter(|cwd| !cwd.is_empty());
    let effective_cwd = workspace_cwd.unwrap_or_else(|| {
        tracing::warn!(
            "Shell approval prompt has no bound workspace cwd; the directory shown may not be \
             where this command runs"
        );
        fallback_cwd.display().to_string()
    });
    let display_cwd = sanitize_control_chars(&effective_cwd, false, false);
    let mut lines =
        vec![format!("Execute Command: {command}"), format!("Working Directory: {display_cwd}")];
    let issues = detect_dangerous_unicode(&command_raw);
    if !issues.is_empty() {
        lines.push(format!(
            "{}  Hidden Unicode detected: {}",
            glyphs.warning,
            summarize_issues(&issues)
        ));
        let mut raw_marked = render_with_unicode_markers(&command_raw);
        if raw_marked.chars().count() > 220 {
            raw_marked = format!("{}...", raw_marked.chars().take(220).collect::<String>());
        }
        lines.push(format!("Raw: {raw_marked}"));
    }
    lines.join("\n")
}

fn gated(auto_mode_enabled: bool) -> InterruptOnConfig {
    InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject])
        .with_when(move |request| should_interrupt(request, auto_mode_enabled))
}

/// Python's `_add_interrupt_on`: every gated tool with its approval
/// description and the live-mode `when` predicate. `cwd` is the directory
/// shown for shell commands without a bound workspace.
pub fn interrupt_on<T: Tool>(
    mcp_tools: &[T],
    auto_mode_enabled: bool,
    glyphs: Glyphs,
    cwd: PathBuf,
) -> Vec<(String, InterruptOnConfig)> {
    let g = glyphs;
    let mut map: Vec<(String, InterruptOnConfig)> = vec![
        (
            "execute".into(),
            gated(auto_mode_enabled).with_description_fn(move |call, _, context| {
                format_execute_description(call, context, &cwd, &g)
            }),
        ),
        (
            "write_file".into(),
            gated(auto_mode_enabled)
                .with_description_fn(|call, _, _| format_write_file_description(call)),
        ),
        (
            "edit_file".into(),
            gated(auto_mode_enabled)
                .with_description_fn(|call, _, _| format_edit_file_description(call)),
        ),
        (
            "delete".into(),
            gated(auto_mode_enabled)
                .with_description_fn(|call, _, _| format_delete_description(call)),
        ),
        (
            "web_search".into(),
            gated(auto_mode_enabled)
                .with_description_fn(move |call, _, _| format_web_search_description(call, &g)),
        ),
        (
            "fetch_url".into(),
            gated(auto_mode_enabled)
                .with_description_fn(move |call, _, _| format_fetch_url_description(call, &g)),
        ),
        (
            "task".into(),
            gated(auto_mode_enabled)
                .with_description_fn(move |call, _, _| format_task_description(call, &g)),
        ),
    ];
    for name in ["start_async_task", "update_async_task", "cancel_async_task"] {
        map.push((
            name.into(),
            gated(auto_mode_enabled).with_description(ASYNC_SUBAGENT_DESCRIPTION),
        ));
    }
    for tool in mcp_tools {
        if mcp_tool_is_coherently_read_only(tool.metadata()) {
            continue;
        }
        let name = tool.definition().name.clone();
        let config = gated(auto_mode_enabled).with_description(MCP_TOOL_DESCRIPTION);
        match map.iter_mut().find(|(known, _)| *known == name) {
            Some(slot) => slot.1 = config,
            None => map.push((name, config)),
        }
    }
    if REQUIRE_COMPACT_TOOL_APPROVAL {
        // Python's dict assignment: replaces an entry of the same name.
        let config = gated(auto_mode_enabled).with_description(COMPACT_DESCRIPTION);
        match map.iter_mut().find(|(known, _)| known == "compact_conversation") {
            Some(slot) => slot.1 = config,
            None => map.push(("compact_conversation".into(), config)),
        }
    }
    map
}

/// Python's `AsyncApprovalHITLMiddleware`: stock approvals that read the
/// live approval mode from the run context and Store after the model, then
/// route with it. Named `HumanInTheLoopMiddleware`, so it takes the single
/// HITL slot.
pub struct AsyncApprovalHitl {
    inner: HumanInTheLoop,
}

impl AsyncApprovalHitl {
    /// Approvals for these tools.
    ///
    /// # Errors
    ///
    /// When a configuration allows no decision.
    pub fn new(interrupt_on: Vec<(String, InterruptOnConfig)>) -> Result<Self> {
        Ok(Self { inner: HumanInTheLoop::new(interrupt_on)? })
    }
}

#[async_trait]
impl Middleware for AsyncApprovalHitl {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn hooks(&self) -> Hooks {
        self.inner.hooks()
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        self.inner.can_jump_to(hook)
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        self.inner.state_schema()
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        let mode = resolve_approval_mode(context).await;
        with_routed_mode(mode, self.inner.after_model(state, context)).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        self.inner.wrap_tool_call(request, next).await
    }
}

/// The rejection of Python's `HeadlessMCPGuardMiddleware`.
pub const HEADLESS_MCP_REJECTION: &str = "This MCP action requires approval, but the current \
                                          headless runtime has no approval UI. Run it in the \
                                          interactive TUI, allow it with a PreToolUse hook, or \
                                          choose a read-only MCP action.";

/// Python's `gated_mcp_tool_names`: MCP tools without coherent read-only
/// annotations.
pub fn gated_mcp_tool_names<T: Tool>(mcp_tools: &[T]) -> std::collections::BTreeSet<String> {
    mcp_tools
        .iter()
        .filter(|tool| !mcp_tool_is_coherently_read_only(tool.metadata()))
        .map(|tool| tool.definition().name.clone())
        .collect()
}

/// Python's `HeadlessMCPGuardMiddleware`: without an approval UI, gated MCP
/// calls fail unless a `PreToolUse` hook explicitly allowed them. (A hook
/// denial never reaches it: the hooks middleware answers denied calls
/// before they run, with the hook's reason.)
pub struct HeadlessMcpGuard {
    tool_names: std::collections::BTreeSet<String>,
}

impl HeadlessMcpGuard {
    /// Guards these tools.
    pub fn new(tool_names: std::collections::BTreeSet<String>) -> Self {
        Self { tool_names }
    }
}

#[async_trait]
impl Middleware for HeadlessMcpGuard {
    fn name(&self) -> String {
        "HeadlessMCPGuardMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.tool_names.contains(&request.call.name)
            && !super::mode::hook_explicitly_allowed(&request.state, &request.call.id)
        {
            return Ok(ToolOutput::error(HEADLESS_MCP_REJECTION));
        }
        next.run(request).await
    }
}

/// Python's `_rubric_approval_description`: the tool's normal approval
/// description after a preface naming the verification.
fn rubric_description(
    tool_name: String,
    normal: Option<langchain::agents::middleware::Description>,
) -> impl Fn(&ToolCall, &AgentState, &Context) -> String + Send + Sync + 'static {
    use langchain::agents::middleware::Description;
    move |call, state, context| {
        let preface = format!(
            "Deep Agents Code wants to use {tool_name} while verifying the completed work \
             against its acceptance criteria."
        );
        let details = match &normal {
            Some(Description::Text(text)) => text.clone(),
            Some(Description::Dynamic(describe)) => describe(call, state, context),
            None => String::new(),
        };
        if details.is_empty() { preface } else { format!("{preface}\n\n{details}") }
    }
}

/// Python's `_rubric_interrupt_on` (`_context_interrupt_on`): every grader
/// context tool asks for approval, with the normal configuration where the
/// tool has one and the rubric preface on its description.
pub fn rubric_interrupt_on(
    tools: &[std::sync::Arc<dyn langchain::agents::AgentTool>],
    auto_mode_enabled: bool,
    glyphs: Glyphs,
    cwd: PathBuf,
) -> Vec<(String, InterruptOnConfig)> {
    use langchain::agents::middleware::Description;
    let normal = interrupt_on::<crate::mcp::McpAgentTool>(&[], auto_mode_enabled, glyphs, cwd);
    tools
        .iter()
        .map(|tool| {
            let definition = tool.definition();
            let name = definition.name.clone();
            let config = match normal.iter().find(|(known, _)| *known == name) {
                Some((_, config)) => {
                    let mut copied = config.clone();
                    let described = copied.description.take();
                    copied.description = Some(Description::Dynamic(std::sync::Arc::new(
                        rubric_description(name.clone(), described),
                    )));
                    copied
                }
                None => gated(auto_mode_enabled).with_description_fn(rubric_description(
                    name.clone(),
                    Some(Description::Text(definition.description.clone())),
                )),
            };
            (name, config)
        })
        .collect()
}
