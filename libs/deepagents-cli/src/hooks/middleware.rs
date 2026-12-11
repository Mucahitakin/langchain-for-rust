//! Server-owned events in the agent graph, Python's
//! `deepagents_code.hooks.server_middleware.ServerHooksMiddleware`.
//!
//! Python runs these handlers on the client through LangGraph interrupts;
//! here the agent and the hooks share one process, so the middleware runs
//! them directly and presents each decision through the session presenter.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use langchain::agents::middleware::{
    Hook, HookKind, Hooks, Jump, Middleware, NextTool, ToolRequest,
};
use langchain::agents::{
    ActionRequest, AgentState, AgentUpdate, DecisionKind, HitlRequest, ReviewConfig, StateSchema,
    ToolOutput,
};
use langchain_core::{ContentBlock, Message};
use langgraph::Context;
use serde_json::{Map, Value, json};

use super::engine::HooksRuntime;
use super::models::{
    AgentIdentity, CompactTrigger, DomainEvent, HookContext, HookDecision, HookEvent,
    HookInvocation, ToolCallData,
};
use super::session::SharedIdentity;
use super::tools::to_wire_call;

/// Python's `_PRE_TOOL_STATE_KEY`.
pub const PRE_TOOL_STATE_KEY: &str = "_hooks_pre_tool_outcomes";
/// Python's `_STOP_STATE_KEY`.
pub const STOP_STATE_KEY: &str = "_hooks_stop_continuation_count";
/// Python's `_hooks_session_gate` state key.
pub const SESSION_GATE_STATE_KEY: &str = "_hooks_session_gate";
const DEFAULT_DENY_REASON: &str = "Blocked by PreToolUse hook";
const TASK_TOOL_NAME: &str = "task";
const COMPACT_TOOL_NAME: &str = "compact_conversation";

/// Runs `PreToolUse`, `PreCompact` (for `compact_conversation`),
/// `PostToolUse`, `PostToolUseFailure`, `SubagentStart`, `SubagentStop`
/// and `Stop` handlers, Python's `ServerHooksMiddleware`.
pub struct HooksMiddleware {
    runtime: Arc<HooksRuntime>,
    identity: SharedIdentity,
    emit_stop: bool,
    mcp_tools: HashMap<String, (String, String)>,
}

impl HooksMiddleware {
    /// A middleware for the session's runtime and identity.
    pub fn new(runtime: Arc<HooksRuntime>, identity: SharedIdentity) -> Self {
        Self { runtime, identity, emit_stop: true, mcp_tools: HashMap::new() }
    }

    /// Python's `emit_stop` (`false` for subagents).
    #[must_use]
    pub fn emit_stop(mut self, emit: bool) -> Self {
        self.emit_stop = emit;
        self
    }

    /// MCP tools by model-facing name: `(server, original tool name)`, for
    /// `mcp__server__tool` wire names.
    #[must_use]
    pub fn mcp_tools(mut self, tools: HashMap<String, (String, String)>) -> Self {
        self.mcp_tools = tools;
        self
    }

    /// Python's `_session_gate`: the run context's `hooks_snapshot_id` and
    /// `hooks_server_events`, which [`apply_hooks_context`](super::apply_hooks_context)
    /// sets. Without them no server-owned event is emitted.
    fn session_gate(&self, graph: &Context) -> Option<SessionGate> {
        let view = crate::approvals::mode::ContextView::of(graph);
        let snapshot_id = view.str("hooks_snapshot_id").filter(|s| !s.is_empty())?;
        let events: BTreeSet<String> = view
            .get("hooks_server_events")?
            .as_array()?
            .iter()
            .map(|e| e.as_str().map_or_else(|| e.to_string(), str::to_owned))
            .collect();
        (!events.is_empty()).then(|| SessionGate { snapshot_id: snapshot_id.to_owned(), events })
    }

    /// Python's `_validated_session_gate`: the run's gate, which must be the
    /// one the turn started with.
    fn validated_gate(
        &self,
        state: &AgentState,
        graph: &Context,
    ) -> langchain::Result<Option<SessionGate>> {
        let gate = self.session_gate(graph);
        if let Some(expected) = state.data.get(SESSION_GATE_STATE_KEY).filter(|v| !v.is_null())
            && gate.as_ref().map(SessionGate::to_value).as_ref() != Some(expected)
        {
            return Err(langchain::Error::InvalidInput(
                "Server hook context changed during an active turn. Pass the same \
                 hooks_snapshot_id and hooks_server_events on every resume."
                    .into(),
            ));
        }
        Ok(gate)
    }

    fn context(&self, graph: &Context) -> HookContext {
        let identity = self.identity.lock().map(|i| i.clone()).unwrap_or_default();
        let thread = graph
            .thread_id()
            .map(str::to_owned)
            .or_else(|| (!identity.thread_id.is_empty()).then(|| identity.thread_id.clone()))
            .unwrap_or_else(|| "unknown".into());
        let mut context = HookContext::new(thread, self.runtime.cwd.clone());
        context.approval_mode = identity.approval_mode;
        context.prompt_id = identity.prompt_id;
        context
    }

    fn call_data(&self, id: &str, name: &str, args: &Value) -> ToolCallData {
        let args = args.as_object().cloned().unwrap_or_default();
        let mut call = ToolCallData::new(id, name, args);
        if let Some((server, tool)) = self.mcp_tools.get(name) {
            call.mcp_server = Some(server.clone());
            call.mcp_tool = Some(tool.clone());
        }
        call
    }

    /// Python's `_invoke_hook`: each invocation is a question of the task
    /// (an `interrupt()` in Python) that the client answers by running the
    /// handlers (`fulfill_hook_invocation`). Here the process is the client:
    /// it runs them and saves the answer with the task's answers, so a node
    /// that runs again after a later interrupt replays it instead of running
    /// the handlers again. A runtime that refuses to run (untrusted project
    /// hooks) fails the step, so the call does not go ahead.
    async fn invoke(
        &self,
        graph: &Context,
        gate: &SessionGate,
        context: HookContext,
        event: DomainEvent,
    ) -> langchain::Result<HookDecision> {
        let kind = event.event();
        if let Some(answer) = graph.take_recorded_answer() {
            return replayed_decision(&answer, gate, kind);
        }
        if gate.snapshot_id != self.runtime.snapshot.snapshot_id {
            // Python's `fulfill_hook_invocation` check.
            return Err(langchain::Error::Value(format!(
                "Hook snapshot mismatch: request {} != runtime {}",
                gate.snapshot_id, self.runtime.snapshot.snapshot_id
            )));
        }
        match self.runtime.invoke(&HookInvocation { context, event }).await {
            Ok(decision) => {
                self.runtime.presenter.present_decision(&decision);
                graph.record_answer(json!({
                    "protocol_version": 1,
                    "snapshot_id": gate.snapshot_id,
                    "decision": decision.to_json(),
                }));
                Ok(decision)
            }
            Err(e) => {
                tracing::warn!("{} hook invocation failed: {e}", kind.as_str());
                Err(langchain::Error::Config(e))
            }
        }
    }
}

/// Python's `parse_hook_resume_value` in `_invoke_hook`: an answer for
/// another snapshot is fatal; one of the wrong shape is no decision, with
/// an `invalid_resume` diagnostic.
fn replayed_decision(
    answer: &Value,
    gate: &SessionGate,
    kind: HookEvent,
) -> langchain::Result<HookDecision> {
    let snapshot = answer.get("snapshot_id").and_then(Value::as_str);
    if let Some(snapshot) = snapshot
        && snapshot != gate.snapshot_id
    {
        return Err(langchain::Error::Value(format!(
            "Hook resume snapshot_id mismatch: expected {}, got {snapshot}",
            gate.snapshot_id
        )));
    }
    let decision = answer
        .get("decision")
        .and_then(HookDecision::from_json)
        .filter(|decision| decision.event == kind && snapshot.is_some());
    Ok(decision.unwrap_or_else(|| {
        tracing::warn!("Malformed hook resume value; treating it as no decision");
        let mut neutral = HookDecision::neutral(kind);
        neutral.diagnostics.push(super::models::HookDiagnostic {
            code: "invalid_resume".into(),
            severity: "warning".into(),
            message: "Malformed hook resume value; treating it as no decision".into(),
            handler_id: None,
            field: None,
        });
        neutral
    }))
}

/// Python's `_SessionHookGate`.
#[derive(Debug, Clone, PartialEq)]
struct SessionGate {
    snapshot_id: String,
    events: BTreeSet<String>,
}

impl SessionGate {
    fn to_value(&self) -> Value {
        json!({"snapshot_id": self.snapshot_id, "events": self.events})
    }
}

/// Python's `_invoke_hook` without a gate.
fn required(gate: Option<&SessionGate>) -> langchain::Result<&SessionGate> {
    gate.ok_or_else(|| {
        langchain::Error::Value(
            "hooks_snapshot_id is required to emit server-owned hook events".into(),
        )
    })
}

/// Python's `_event_enabled`.
fn event_enabled(gate: Option<&SessionGate>, event: HookEvent) -> bool {
    gate.is_some_and(|g| g.events.contains(event.as_str()))
}

/// Python's `_ask_permission_via_hitl`: a deny reason when the user
/// rejects, `None` to go ahead.
fn ask_permission_via_hitl(
    graph: &Context,
    call: &ToolCallData,
    reason: Option<&str>,
) -> langchain::Result<Option<String>> {
    let description =
        reason.filter(|r| !r.is_empty()).unwrap_or("PreToolUse hook requested approval");
    let response: Value = graph.interrupt(HitlRequest {
        action_requests: vec![ActionRequest {
            name: call.name.clone(),
            args: Value::Object(call.args.clone()),
            description: Some(description.to_owned()),
        }],
        review_configs: vec![ReviewConfig {
            action_name: call.name.clone(),
            allowed_decisions: vec![DecisionKind::Approve, DecisionKind::Reject],
            args_schema: None,
        }],
    })?;
    let decisions = response.get("decisions").and_then(Value::as_array);
    let Some(first) = decisions.and_then(|d| d.first()) else {
        return Ok(Some(denied_text(call, Some("PreToolUse ask was not answered"))));
    };
    if first.get("type").and_then(Value::as_str) == Some("approve") {
        return Ok(None);
    }
    let message = first.get("message").and_then(Value::as_str).filter(|m| !m.is_empty());
    Ok(Some(denied_text(call, Some(message.unwrap_or(description)))))
}

fn denied_text(call: &ToolCallData, reason: Option<&str>) -> String {
    let reason = reason.filter(|r| !r.is_empty()).unwrap_or(DEFAULT_DENY_REASON);
    format!("{} blocked by hook: {reason}", to_wire_call(call).0)
}

/// Python's `_merge_tool_message_content`.
pub fn append_tool_text(mut output: ToolOutput, suffix: &str) -> ToolOutput {
    if suffix.is_empty() {
        return output;
    }
    if output.content_blocks.is_empty() {
        output.content = if output.content.is_empty() {
            suffix.to_owned()
        } else {
            format!("{}\n\n{suffix}", output.content)
        };
        return output;
    }
    let mut blocks = std::mem::take(&mut output.content_blocks);
    blocks.push(ContentBlock::text(suffix));
    let rebuilt = ToolOutput::blocks(blocks);
    output.content = rebuilt.content;
    output.content_blocks = rebuilt.content_blocks;
    output
}

/// Python's `ToolMessage.model_dump(mode="json")` of a result.
fn tool_message_json(output: &ToolOutput, call: &ToolCallData) -> Value {
    let content = if output.content_blocks.is_empty() {
        json!(output.content)
    } else {
        serde_json::to_value(&output.content_blocks).unwrap_or_else(|_| json!(output.content))
    };
    json!({
        "content": content,
        "additional_kwargs": {},
        "response_metadata": {},
        "type": "tool",
        "name": call.name,
        "id": null,
        "tool_call_id": call.id,
        "artifact": output.artifact,
        "status": if output.is_error { "error" } else { "success" },
    })
}

/// Python's `_tool_result_error`.
fn tool_result_error(output: &ToolOutput, call: &ToolCallData) -> Option<String> {
    if output.is_error {
        return Some(output.content.clone());
    }
    if call.name != "execute" {
        return None;
    }
    let code = output.artifact.as_ref()?.get("exit_code")?;
    match code.as_i64() {
        Some(code) if code != 0 => Some(format!("Command exited with non-zero status code {code}")),
        _ => None,
    }
}

#[async_trait]
impl Middleware for HooksMiddleware {
    fn name(&self) -> String {
        "ServerHooksMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_before_agent().with_after_model().with_wrap_tool_call().with_after_agent()
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        if hook == HookKind::AfterAgent { vec![Jump::Model] } else { Vec::new() }
    }

    fn state_schema(&self) -> langchain::Result<Option<StateSchema>> {
        let schema = json!({
            "type": "object",
            "properties": {
                PRE_TOOL_STATE_KEY: {"type": "object"},
                STOP_STATE_KEY: {"type": "integer"},
                SESSION_GATE_STATE_KEY: {"type": ["object", "null"]},
            },
        });
        Ok(Some(
            StateSchema::from_json_schema(schema)?
                .private(PRE_TOOL_STATE_KEY)
                .private(STOP_STATE_KEY)
                .private(SESSION_GATE_STATE_KEY),
        ))
    }

    /// Python's `before_agent`: checkpoints the turn's hook gate.
    async fn before_agent(
        &self,
        _state: &AgentState,
        context: &Context,
    ) -> langchain::Result<Hook> {
        let gate = self.session_gate(context).map_or(Value::Null, |g| g.to_value());
        Hook::default().set(SESSION_GATE_STATE_KEY, gate)
    }

    /// Python's `_after_model`: `PreCompact` for compaction calls and
    /// `PreToolUse` for every call; denied calls are answered right away.
    async fn after_model(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        let gate = self.validated_gate(state, context)?;
        let precompact = event_enabled(gate.as_ref(), HookEvent::PreCompact);
        let pretool = event_enabled(gate.as_ref(), HookEvent::PreToolUse);
        let empty = || Hook::default().set(PRE_TOOL_STATE_KEY, Map::new());
        if !precompact && !pretool {
            return empty();
        }
        let Some(reply) = state.last_reply() else { return empty() };
        let hook_context = self.context(context);
        let mut outcomes = Map::new();
        let mut deny = BTreeMap::new();
        let mut rewritten = reply.clone();
        let mut changed = false;
        // Outcomes are keyed by call id, so an explicit allow cannot be
        // trusted when a provider reuses one id for several calls.
        let mut call_ids: HashMap<String, usize> = HashMap::new();
        for tool_call in reply.tool_calls() {
            *call_ids.entry(tool_call.id.clone()).or_default() += 1;
        }
        for (index, tool_call) in reply.tool_calls().enumerate() {
            let mut call = self.call_data(&tool_call.id, &tool_call.name, &tool_call.args);
            let mut behavior = "none";
            let mut hook_allowed = false;
            let mut reason: Option<String> = None;
            let mut collected: Vec<String> = Vec::new();
            if precompact && call.name == COMPACT_TOOL_NAME {
                let trigger = if call.args.get("force") == Some(&Value::Bool(true)) {
                    CompactTrigger::Manual
                } else {
                    CompactTrigger::Auto
                };
                let event = DomainEvent::PreCompact { trigger, custom_instructions: String::new() };
                let decision = self
                    .invoke(context, required(gate.as_ref())?, hook_context.clone(), event)
                    .await?;
                if !decision.continue_processing {
                    let reason =
                        decision.stop_reason.unwrap_or_else(|| "Blocked by PreCompact hook".into());
                    deny.insert(call.id.clone(), denied_text(&call, Some(&reason)));
                    outcomes.insert(
                        call.id.clone(),
                        json!({"behavior": "deny", "reason": reason, "context": []}),
                    );
                    continue;
                }
            }
            if pretool {
                let decision = self
                    .invoke(
                        context,
                        required(gate.as_ref())?,
                        hook_context.clone(),
                        DomainEvent::PreToolUse { call: call.clone() },
                    )
                    .await?;
                if let Some(command) = &decision.updated_command
                    && decision.continue_processing
                    && decision.permission.behavior != "deny"
                    && call.name == "execute"
                    && call.mcp_server.is_none()
                {
                    call.args.insert("command".into(), json!(command));
                    if set_call_args(&mut rewritten, index, &call.args) {
                        changed = true;
                    }
                }
                collected.extend(decision.context.iter().cloned());
                let permission = &decision.permission;
                if !decision.continue_processing || permission.behavior == "deny" {
                    behavior = "deny";
                    reason = Some(
                        permission
                            .reason
                            .clone()
                            .or(decision.stop_reason.clone())
                            .unwrap_or_else(|| DEFAULT_DENY_REASON.into()),
                    );
                } else if permission.behavior == "ask" {
                    match ask_permission_via_hitl(context, &call, permission.reason.as_deref())? {
                        None => behavior = "allow",
                        Some(blocked) => {
                            behavior = "deny";
                            reason = Some(blocked);
                        }
                    }
                } else if permission.behavior == "allow" {
                    behavior = "allow";
                    hook_allowed = true;
                }
            }
            if behavior == "deny" {
                let reason = reason.unwrap_or_else(|| DEFAULT_DENY_REASON.into());
                let mut text = denied_text(&call, Some(&reason));
                if !collected.is_empty() {
                    text = format!("{text}\n\n{}", collected.join("\n"));
                }
                deny.insert(call.id.clone(), text);
                outcomes.insert(
                    call.id.clone(),
                    json!({"behavior": "deny", "reason": reason, "context": collected}),
                );
            } else {
                let unique = call_ids.get(&call.id).copied() == Some(1);
                outcomes.insert(
                    call.id.clone(),
                    json!({
                        "behavior": behavior,
                        "context": collected,
                        "hook_allowed": hook_allowed && unique,
                    }),
                );
            }
        }
        let mut hook = if changed {
            // Python's `message.model_copy(update={"tool_calls": ...})`: the
            // reply is replaced by id, so the tools run the rewritten call.
            Hook::from(AgentUpdate::messages(vec![Message::Ai(rewritten)]))
        } else {
            Hook::default()
        };
        hook = hook.set(PRE_TOOL_STATE_KEY, outcomes)?;
        hook.deny = deny;
        Ok(hook)
    }

    /// Python's `wrap_tool_call`: the `PreToolUse` command rewrite and
    /// context, `SubagentStart`, the tool, then `PostToolUse` /
    /// `PostToolUseFailure` and `SubagentStop`.
    async fn wrap_tool_call(
        &self,
        mut request: ToolRequest,
        next: NextTool<'_>,
    ) -> langchain::Result<ToolOutput> {
        let outcome = request
            .state
            .data
            .get(PRE_TOOL_STATE_KEY)
            .and_then(|o| o.get(&request.call.id))
            .cloned();
        let pre_context: Vec<String> = outcome
            .as_ref()
            .and_then(|o| o.get("context"))
            .and_then(Value::as_array)
            .map(|items| items.iter().filter_map(|i| i.as_str().map(str::to_owned)).collect())
            .unwrap_or_default();
        let gate = self.validated_gate(&request.state, &request.context)?;
        let graph = request.context.clone();
        let mut call = self.call_data(&request.call.id, &request.call.name, &request.call.args);
        let hook_context = self.context(&request.context);
        if call.name == TASK_TOOL_NAME && event_enabled(gate.as_ref(), HookEvent::SubagentStart) {
            let agent = task_agent_identity(&call);
            let decision = self
                .invoke(
                    &graph,
                    required(gate.as_ref())?,
                    hook_context.clone(),
                    DomainEvent::SubagentStart { agent },
                )
                .await?;
            if !decision.continue_processing {
                let reason =
                    decision.stop_reason.unwrap_or_else(|| "Blocked by SubagentStart hook".into());
                let blocked = ToolOutput::error(denied_text(&call, Some(&reason)));
                return Ok(append_tool_text(blocked, &pre_context.join("\n")));
            }
            if !decision.context.is_empty() {
                let prefix = decision.context.join("\n");
                let description = match call.args.get("description").and_then(Value::as_str) {
                    Some(d) if !d.is_empty() => format!("{prefix}\n\n{d}"),
                    _ => prefix,
                };
                call.args.insert("description".into(), json!(description));
                if let Some(args) = request.call.args.as_object_mut() {
                    args.insert("description".into(), json!(description));
                } else {
                    request.call.args = json!({"description": description});
                }
            }
        }
        let started = Instant::now();
        let result = next.run(request).await?;
        let duration_ms = i64::try_from(started.elapsed().as_millis()).unwrap_or(i64::MAX);
        let mut result = append_tool_text(result, &pre_context.join("\n"));

        let error = tool_result_error(&result, &call);
        let event =
            if error.is_some() { HookEvent::PostToolUseFailure } else { HookEvent::PostToolUse };
        if event_enabled(gate.as_ref(), event) {
            let domain = match error {
                Some(error) => DomainEvent::PostToolUseFailure {
                    call: call.clone(),
                    error,
                    is_interrupt: false,
                    duration_ms: Some(duration_ms),
                },
                None => DomainEvent::PostToolUse {
                    call: call.clone(),
                    result: tool_message_json(&result, &call),
                    duration_ms: Some(duration_ms),
                },
            };
            let decision =
                self.invoke(&graph, required(gate.as_ref())?, hook_context.clone(), domain).await?;
            let mut extras = Vec::new();
            if !decision.feedback.is_empty() {
                extras.push(decision.feedback.join("\n"));
            }
            if !decision.context.is_empty() {
                extras.push(decision.context.join("\n"));
            }
            if let Some(reason) = decision.stop_reason.filter(|_| !decision.continue_processing) {
                extras.push(reason);
            }
            let joined: Vec<String> = extras.into_iter().filter(|e| !e.is_empty()).collect();
            result = append_tool_text(result, &joined.join("\n\n"));
        }
        if call.name == TASK_TOOL_NAME && event_enabled(gate.as_ref(), HookEvent::SubagentStop) {
            let event = DomainEvent::SubagentStop {
                agent: task_agent_identity(&call),
                continuation_count: 0,
                last_assistant_message: result.content.clone(),
            };
            let decision =
                self.invoke(&graph, required(gate.as_ref())?, hook_context, event).await?;
            if !decision.context.is_empty() {
                result = append_tool_text(result, &decision.context.join("\n"));
            }
        }
        Ok(result)
    }

    /// Python's `_after_agent`: `Stop` may send the agent back to the
    /// model with feedback, at most [`MAX_STOP_CONTINUATIONS`](super::reducer::MAX_STOP_CONTINUATIONS)
    /// times in a row.
    async fn after_agent(&self, state: &AgentState, context: &Context) -> langchain::Result<Hook> {
        let gate = self.validated_gate(state, context)?;
        if !self.emit_stop || !event_enabled(gate.as_ref(), HookEvent::Stop) {
            return Ok(Hook::default());
        }
        let continuation = state
            .data
            .get(STOP_STATE_KEY)
            .and_then(Value::as_u64)
            .and_then(|c| u32::try_from(c).ok())
            .unwrap_or(0);
        let last = state.last_reply().map(|r| r.text()).unwrap_or_default();
        let event =
            DomainEvent::Stop { continuation_count: continuation, last_assistant_message: last };
        let decision =
            self.invoke(context, required(gate.as_ref())?, self.context(context), event).await?;
        if !decision.continue_processing || !decision.continue_loop {
            if continuation > 0 {
                return Hook::default().set(STOP_STATE_KEY, 0);
            }
            return Ok(Hook::default());
        }
        let joined = decision.feedback.join("\n");
        let feedback = match joined.trim() {
            "" => decision.stop_reason.unwrap_or_else(|| "Continue working.".into()),
            text => text.to_owned(),
        };
        let mut hook = Hook::from(AgentUpdate::messages(vec![Message::human(feedback)]))
            .set(STOP_STATE_KEY, continuation + 1)?;
        hook.jump = Some(Jump::Model);
        Ok(hook)
    }
}

/// Sets the arguments of the `index`-th tool call of `reply`.
fn set_call_args(
    reply: &mut langchain_core::messages::AiMessage,
    index: usize,
    args: &Map<String, Value>,
) -> bool {
    let call = reply
        .content
        .iter_mut()
        .filter_map(|block| match block {
            ContentBlock::ToolCall(call) => Some(call),
            _ => None,
        })
        .nth(index);
    match call {
        Some(call) => {
            let args = Value::Object(args.clone());
            let changed = call.args != args;
            call.args = args;
            changed
        }
        None => false,
    }
}

fn task_agent_identity(call: &ToolCallData) -> AgentIdentity {
    let name = call
        .args
        .get("subagent_type")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .unwrap_or("unknown");
    let id = if call.id.is_empty() { name.to_owned() } else { call.id.clone() };
    AgentIdentity { id, name: name.to_owned() }
}
