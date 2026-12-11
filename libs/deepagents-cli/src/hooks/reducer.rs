//! Event capabilities and folding handler results into one decision,
//! Python's `deepagents_code.hooks.capabilities` and `hooks.reducer`.

use regex::Regex;

use super::models::{
    DomainEvent, HookDecision, HookDiagnostic, HookEvent, HookInvocation, PermissionEffect,
};
use super::runner::HandlerResult;
use super::tools::to_wire_tool_input;
use super::wire::{SpecificOutput, WireOutput};

/// Python's `DEFAULT_COMMAND_TIMEOUT_SECONDS`.
pub const DEFAULT_COMMAND_TIMEOUT_SECONDS: f64 = 600.0;
/// Python's `MAX_STOP_CONTINUATIONS`.
pub const MAX_STOP_CONTINUATIONS: u32 = 8;

/// What exit status 2 / `decision: "block"` does, Python's `ExitCodePolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitCodePolicy {
    /// Stop processing.
    Block,
    /// Kept as context.
    Context,
    /// Deny the permission.
    Deny,
    /// Feedback for the model.
    Feedback,
    /// Continue the agent loop.
    ContinueLoop,
    /// Only a diagnostic.
    Diagnose,
}

/// The field a matcher is tested against, Python's `MatcherField`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatcherField {
    /// `cause`.
    Cause,
    /// `tool_name`.
    ToolName,
    /// `notification_type`.
    NotificationType,
    /// `agent_name`.
    AgentName,
    /// `trigger`.
    Trigger,
}

/// Python's `HookEventSpec`, the parts this port uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EventSpec {
    /// Matcher field, or `None` for events without matchers.
    pub matcher_field: Option<MatcherField>,
    /// Default handler timeout.
    pub default_timeout_seconds: f64,
    /// Exit-status-2 policy.
    pub exit_code_policy: ExitCodePolicy,
    /// Whether non-JSON stdout becomes context.
    pub plain_output_is_context: bool,
}

/// Python's `get_event_spec`.
pub fn event_spec(event: HookEvent) -> EventSpec {
    use ExitCodePolicy as P;
    use MatcherField as F;
    let spec = |matcher_field, exit_code_policy| EventSpec {
        matcher_field,
        default_timeout_seconds: DEFAULT_COMMAND_TIMEOUT_SECONDS,
        exit_code_policy,
        plain_output_is_context: false,
    };
    match event {
        HookEvent::SessionStart => {
            EventSpec { plain_output_is_context: true, ..spec(Some(F::Cause), P::Diagnose) }
        }
        HookEvent::UserPromptSubmit => EventSpec {
            plain_output_is_context: true,
            default_timeout_seconds: 30.0,
            ..spec(None, P::Block)
        },
        HookEvent::SessionEnd => spec(Some(F::Cause), P::Diagnose),
        HookEvent::PermissionRequest | HookEvent::PreToolUse => spec(Some(F::ToolName), P::Deny),
        HookEvent::Notification => spec(Some(F::NotificationType), P::Diagnose),
        HookEvent::PostToolUse | HookEvent::PostToolUseFailure => {
            spec(Some(F::ToolName), P::Feedback)
        }
        HookEvent::PreCompact => spec(Some(F::Trigger), P::Block),
        HookEvent::Stop => spec(None, P::ContinueLoop),
        HookEvent::SubagentStart => spec(Some(F::AgentName), P::Diagnose),
        HookEvent::SubagentStop => spec(Some(F::AgentName), P::Context),
    }
}

const HOOK_FAILURE_CODES: [&str; 10] = [
    "invalid_command",
    "launch_failed",
    "timeout",
    "io_failed",
    "stdout_truncated",
    "nonzero_exit",
    "invalid_output",
    "malformed_json",
    "mismatched_output",
    "projection_failed",
];

fn rank(behavior: &str) -> u8 {
    match behavior {
        "allow" => 1,
        "ask" => 2,
        "deny" => 3,
        _ => 0,
    }
}

fn warn(
    code: &str,
    message: impl Into<String>,
    handler: Option<&str>,
    field: Option<&str>,
) -> HookDiagnostic {
    let mut diagnostic = HookDiagnostic::warning(code, message);
    if let Some(handler) = handler {
        diagnostic = diagnostic.handler(handler);
    }
    if let Some(field) = field {
        diagnostic = diagnostic.field(field);
    }
    diagnostic
}

/// Python's `validate_terminal_sequence`.
pub fn validate_terminal_sequence(value: &str) -> Option<&str> {
    if value.is_empty() {
        return None;
    }
    let pattern =
        Regex::new(r"^(?:\x1b\](?:0|1|2|9|99|777);[^\x00-\x1f\x7f-\x{9f}]*(?:\x07|\x1b\\)|\x07)+$")
            .ok()?;
    pattern.is_match(value).then_some(value)
}

fn merge_permission(state: &mut HookDecision, effect: PermissionEffect) {
    if rank(&effect.behavior) > rank(&state.permission.behavior) {
        state.permission = effect;
    }
}

/// Python's `reduce_hook_results`.
pub fn reduce_hook_results(
    invocation: &HookInvocation,
    results: &[HandlerResult],
    diagnostics: Vec<HookDiagnostic>,
) -> HookDecision {
    let event = invocation.event.event();
    let mut state = HookDecision::neutral(event);
    state.diagnostics = diagnostics;
    let plain_is_context = event_spec(event).plain_output_is_context;
    for result in results {
        state.diagnostics.extend(result.diagnostics.iter().cloned());
        let start = state.diagnostics.len();
        if let Some(plain) = &result.plain_output {
            if plain_is_context {
                state.context.push(plain.clone());
            } else {
                state.diagnostics.push(warn(
                    "malformed_json",
                    "Hook output is not valid JSON",
                    Some(&result.handler_id),
                    None,
                ));
            }
        }
        if let Some(output) = &result.output {
            merge_output(invocation, &mut state, &result.handler_id, output);
        }
        if result.deny_on_error && event == HookEvent::PreToolUse {
            let failure = result
                .diagnostics
                .iter()
                .chain(&state.diagnostics[start..])
                .find(|d| HOOK_FAILURE_CODES.contains(&d.code.as_str()))
                .map(|d| d.message.clone());
            if let Some(message) = failure {
                let reason = format!("Hook {} failed: {message}", result.handler_id);
                merge_permission(
                    &mut state,
                    PermissionEffect { reason: Some(reason), ..PermissionEffect::of("deny") },
                );
            }
        }
    }
    state
}

fn merge_output(
    invocation: &HookInvocation,
    state: &mut HookDecision,
    id: &str,
    output: &WireOutput,
) {
    state.continue_processing = state.continue_processing && output.continue_;
    if let Some(reason) = &output.stop_reason {
        if output.continue_ {
            state.diagnostics.push(warn(
                "ignored_stop_reason",
                "stopReason is ignored while continue is true",
                Some(id),
                Some("stopReason"),
            ));
        } else if state.stop_reason.is_none() {
            state.stop_reason = Some(reason.clone());
        } else {
            state.diagnostics.push(warn(
                "additional_stop_reason",
                "A later stopReason was ignored; the first reason wins",
                Some(id),
                Some("stopReason"),
            ));
        }
    }
    if let Some(message) = &output.system_message
        && !output.suppress_output
    {
        state.user_notices.push(message.clone());
    }
    if let Some(sequence) = &output.terminal_sequence {
        match validate_terminal_sequence(sequence) {
            Some(valid) => state.terminal_sequences.push(valid.to_owned()),
            None => state.diagnostics.push(warn(
                "invalid_terminal_sequence",
                "terminalSequence rejected; only OSC 0/1/2/9/99/777 and BEL are allowed",
                Some(id),
                Some("terminalSequence"),
            )),
        }
    }
    let mut extras = output.extras.clone();
    extras.sort();
    for name in extras {
        state.diagnostics.push(warn(
            "unsupported_field",
            format!("Unsupported hook output field ignored: {name}"),
            Some(id),
            Some(&name),
        ));
    }
    if output.block {
        merge_block(invocation, state, id, output.reason.as_deref());
    }
    let Some(specific) = &output.specific else { return };
    if specific.event_name() != invocation.event.event().as_str() {
        state.diagnostics.push(warn(
            "mismatched_output",
            "Hook-specific output does not match the invoked event",
            Some(id),
            Some("hookSpecificOutput.hookEventName"),
        ));
        return;
    }
    merge_specific(specific, invocation, state, id);
}

fn merge_block(
    invocation: &HookInvocation,
    state: &mut HookDecision,
    id: &str,
    reason: Option<&str>,
) {
    let message = reason.filter(|r| !r.is_empty()).unwrap_or("Blocked by hook").to_owned();
    let event = invocation.event.event();
    match event_spec(event).exit_code_policy {
        ExitCodePolicy::Block => {
            state.continue_processing = false;
            if state.stop_reason.is_none() {
                state.stop_reason = Some(message);
            }
        }
        ExitCodePolicy::Deny => {
            merge_permission(
                state,
                PermissionEffect { reason: Some(message), ..PermissionEffect::of("deny") },
            );
        }
        ExitCodePolicy::Feedback => state.feedback.push(message),
        ExitCodePolicy::ContinueLoop => apply_stop_continuation(invocation, state, message),
        ExitCodePolicy::Context => {
            if let DomainEvent::SubagentStop { continuation_count, .. } = &invocation.event
                && *continuation_count > 0
            {
                state.diagnostics.push(warn(
                    "continuation_guard",
                    "Ignored recursive stop-hook continuation",
                    None,
                    None,
                ));
                return;
            }
            state.diagnostics.push(warn(
                "unsupported_block",
                format!("Blocking SubagentStop is not supported yet; retained as parent context: {message}"),
                Some(id),
                Some("decision"),
            ));
            state.context.push(message);
        }
        ExitCodePolicy::Diagnose => state.diagnostics.push(warn(
            "unsupported_block",
            format!("Block/exit 2 is not supported for {}: {message}", event.as_str()),
            Some(id),
            Some("decision"),
        )),
    }
}

fn apply_stop_continuation(invocation: &HookInvocation, state: &mut HookDecision, message: String) {
    let DomainEvent::Stop { continuation_count, .. } = &invocation.event else { return };
    if *continuation_count >= MAX_STOP_CONTINUATIONS {
        state.diagnostics.push(warn(
            "continuation_cap",
            format!(
                "Ignored Stop continuation after {MAX_STOP_CONTINUATIONS} consecutive attempts"
            ),
            None,
            None,
        ));
        return;
    }
    state.continue_loop = true;
    state.feedback.push(message);
}

fn unsupported_field(state: &mut HookDecision, id: &str, field: &str, value: Option<&str>) {
    let subject = match value {
        Some(value) => format!(
            "{field} value {} is not supported and was ignored",
            crate::paths::py_repr(value)
        ),
        None => format!("{field} is not supported and was ignored"),
    };
    state.diagnostics.push(warn("unsupported_field", subject, Some(id), Some(field)));
}

fn unsupported_updated_input(state: &mut HookDecision, id: &str) {
    state.diagnostics.push(warn(
        "unsupported_field",
        "updatedInput is not supported; the mutated tool input was ignored",
        Some(id),
        Some("updatedInput"),
    ));
}

fn push(values: &mut Vec<String>, value: Option<&String>) {
    if let Some(value) = value {
        values.push(value.clone());
    }
}

fn merge_specific(
    specific: &SpecificOutput,
    invocation: &HookInvocation,
    state: &mut HookDecision,
    id: &str,
) {
    match specific {
        SpecificOutput::SessionStart {
            additional_context,
            initial_user_message,
            session_title,
            watch_paths,
            reload_skills,
        } => {
            push(&mut state.context, additional_context.as_ref());
            let set = |v: &Option<String>| v.as_deref().is_some_and(|s| !s.is_empty());
            if set(initial_user_message) {
                unsupported_field(state, id, "initialUserMessage", None);
            }
            if set(session_title) {
                unsupported_field(state, id, "sessionTitle", None);
            }
            if !watch_paths.is_empty() {
                unsupported_field(state, id, "watchPaths", None);
            }
            if *reload_skills {
                unsupported_field(state, id, "reloadSkills", None);
            }
        }
        SpecificOutput::UserPromptSubmit {
            additional_context,
            session_title,
            suppress_original_prompt,
        } => {
            push(&mut state.context, additional_context.as_ref());
            state.suppress_original_prompt |= *suppress_original_prompt;
            if session_title.is_some() {
                unsupported_field(state, id, "sessionTitle", None);
            }
        }
        SpecificOutput::PreToolUse {
            permission_decision,
            permission_decision_reason,
            updated_input,
            additional_context,
        } => {
            push(&mut state.context, additional_context.as_ref());
            let mut behavior = permission_decision.clone();
            if behavior.as_deref() == Some("defer") {
                unsupported_field(state, id, "permissionDecision", Some("defer"));
                behavior = None;
            }
            if let Some(updated) = updated_input {
                let accepted = match &invocation.event {
                    DomainEvent::PreToolUse { call }
                        if call.name == "execute" && call.mcp_server.is_none() =>
                    {
                        let wire = to_wire_tool_input(&call.name, &call.args);
                        let same =
                            updated.iter().all(|(k, v)| k == "command" || wire.get(k) == Some(v));
                        match updated.get("command").and_then(|c| c.as_str()) {
                            Some(command) if same && !command.trim().is_empty() => {
                                Some(command.to_owned())
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                match accepted {
                    Some(command) => state.updated_command = Some(command),
                    None => {
                        unsupported_updated_input(state, id);
                        if matches!(behavior.as_deref(), Some("allow" | "ask")) {
                            behavior = None;
                        }
                    }
                }
            }
            if let Some(behavior) = behavior {
                merge_permission(
                    state,
                    PermissionEffect {
                        reason: permission_decision_reason.clone(),
                        ..PermissionEffect::of(&behavior)
                    },
                );
            }
        }
        SpecificOutput::PermissionRequest {
            behavior,
            updated_input,
            has_updated_permissions,
            message,
            interrupt,
        } => {
            if behavior == "allow" {
                if updated_input.is_some() {
                    unsupported_updated_input(state, id);
                }
                if *has_updated_permissions {
                    unsupported_field(state, id, "updatedPermissions", None);
                }
                if updated_input.is_none() {
                    merge_permission(state, PermissionEffect::of("allow"));
                }
                return;
            }
            merge_permission(
                state,
                PermissionEffect {
                    reason: message.clone(),
                    interrupt: *interrupt,
                    ..PermissionEffect::of("deny")
                },
            );
        }
        SpecificOutput::PostToolUse {
            additional_context,
            has_updated_tool_output,
            has_updated_mcp_tool_output,
        } => {
            push(&mut state.context, additional_context.as_ref());
            if *has_updated_tool_output {
                unsupported_field(state, id, "updatedToolOutput", None);
            }
            if *has_updated_mcp_tool_output {
                unsupported_field(state, id, "updatedMCPToolOutput", None);
            }
        }
        SpecificOutput::Context { event, additional_context } => {
            if event == "Stop" {
                if let Some(context) = additional_context {
                    apply_stop_continuation(invocation, state, context.clone());
                }
            } else {
                push(&mut state.context, additional_context.as_ref());
            }
        }
    }
}
