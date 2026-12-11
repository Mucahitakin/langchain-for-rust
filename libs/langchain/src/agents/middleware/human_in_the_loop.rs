//! Human review of tool calls, Python's `HumanInTheLoopMiddleware`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::utils::python::{json_dumps, repr_str, repr_str_list, repr_value};
use langchain_core::{ContentBlock, Error, Result, ToolCall, ToolMessage};
use langgraph::Context;
use serde_json::{Map, Value, json};

use super::hitl_schema::{decision_schema, validate_decision};
use super::{Hook, HookKind, Hooks, Jump, Middleware, NextTool, ToolRequest};
use crate::agents::approval::{
    Action, ActionRequest, Decision, DecisionKind, HitlRequest, InterruptMode, ReviewConfig,
    ToolApprovalRequest,
};
use crate::agents::{AgentState, AgentUpdate, StateSchema, ToolOutput};

/// State key mapping a tool call's identifier to the reviewer's replacement
/// for it, Python's `_EDITED_TOOL_CALLS_KEY`. Private: runs cannot set it and
/// their output does not show it.
pub const EDITED_TOOL_CALLS_KEY: &str = "hitl_edited_tool_calls";

/// Text put before the result of a tool call a reviewer edited, Python's
/// `_EDIT_NOTICE`.
pub const DEFAULT_EDIT_NOTICE: &str = "Note: a human reviewer replaced this tool call before it \
     ran. The call recorded in your message is the one you produced, not the one that executed. \
     This was intentional and authorized. Do not re-issue your original call.";

/// The default start of the description of a call to review, Python's
/// `description_prefix`.
pub const DEFAULT_DESCRIPTION_PREFIX: &str = "Tool execution requires approval";

/// The `source` of the notification metadata of the results that stand in
/// for calls a reviewer rejected or answered.
const NOTIFICATION_SOURCE: &str = "hitl_interrupt_decision";

/// Makes the description of a call to review from the call, the state, and
/// the graph, Python's `_DescriptionFactory`.
pub type DescriptionFn = Arc<dyn Fn(&ToolCall, &AgentState, &Context) -> String + Send + Sync>;

/// Whether to ask about a call, Python's `when` predicate.
pub type WhenFn = Arc<dyn Fn(&ToolRequest) -> bool + Send + Sync>;

/// The description of a call to review, Python's `description`: a string or
/// a callable.
#[derive(Clone)]
pub enum Description {
    /// The same text for every call.
    Text(String),
    /// Text made for each call.
    Dynamic(DescriptionFn),
}

impl fmt::Debug for Description {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(text) => f.debug_tuple("Text").field(text).finish(),
            Self::Dynamic(_) => f.write_str("Dynamic(..)"),
        }
    }
}

/// How calls of one tool are reviewed, Python's `InterruptOnConfig`.
#[derive(Clone)]
pub struct InterruptOnConfig {
    /// The decisions a reviewer may make, Python's `allowed_decisions`.
    /// Must not be empty.
    pub allowed_decisions: Vec<DecisionKind>,
    /// Shown to the reviewer instead of the default, which is the middleware's
    /// description prefix followed by the tool's name and arguments.
    pub description: Option<Description>,
    /// Unused, as in Python: the middleware does not send it to the reviewer.
    pub args_schema: Option<Value>,
    /// Whether to ask about a call, Python's `when`; without it every call
    /// is asked about. In batched mode it runs after the model, with a
    /// request whose [`tool`](ToolRequest::tool) is `None`; in per-call mode
    /// it runs when the call is about to run, with the real request. It runs
    /// again when the run resumes, so it must give the same answer for the
    /// same call: if it says no on resume, the call runs whatever the
    /// reviewer decided, and in batched mode a change for some of the calls
    /// fails the run, as the decisions no longer line up with the calls.
    pub when: Option<WhenFn>,
}

impl fmt::Debug for InterruptOnConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InterruptOnConfig")
            .field("allowed_decisions", &self.allowed_decisions)
            .field("description", &self.description)
            .field("args_schema", &self.args_schema)
            .field("when", &self.when.as_ref().map(|_| ".."))
            .finish()
    }
}

impl InterruptOnConfig {
    /// Allows these decisions.
    pub fn new(allowed_decisions: impl IntoIterator<Item = DecisionKind>) -> Self {
        Self {
            allowed_decisions: allowed_decisions.into_iter().collect(),
            description: None,
            args_schema: None,
            when: None,
        }
    }

    /// Allows every decision, Python's `interrupt_on={name: True}`.
    pub fn all() -> Self {
        Self::new(DecisionKind::all())
    }

    /// Shows this text to the reviewer.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(Description::Text(description.into()));
        self
    }

    /// Shows the reviewer text made for each call.
    #[must_use]
    pub fn with_description_fn(
        mut self,
        description: impl Fn(&ToolCall, &AgentState, &Context) -> String + Send + Sync + 'static,
    ) -> Self {
        self.description = Some(Description::Dynamic(Arc::new(description)));
        self
    }

    /// Asks only about the calls for which `when` is true.
    #[must_use]
    pub fn with_when(
        mut self,
        when: impl Fn(&ToolRequest) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.when = Some(Arc::new(when));
        self
    }

    /// Sets the unused `args_schema`.
    #[must_use]
    pub fn with_args_schema(mut self, schema: Value) -> Self {
        self.args_schema = Some(schema);
        self
    }

    /// The names of the fields that are set, as Python lists the keys of the
    /// config dictionary.
    fn keys(&self) -> Vec<&'static str> {
        let mut keys = vec!["allowed_decisions"];
        if self.args_schema.is_some() {
            keys.push("args_schema");
        }
        if self.description.is_some() {
            keys.push("description");
        }
        if self.when.is_some() {
            keys.push("when");
        }
        keys
    }
}

/// Whether and how calls of a tool are reviewed: Python's `True`, `False`,
/// or an `InterruptOnConfig`.
#[derive(Debug, Clone)]
pub enum InterruptOn {
    /// `true` allows every decision; `false` lets calls run unreviewed.
    Enabled(bool),
    /// Reviewed as configured.
    Config(InterruptOnConfig),
}

impl From<bool> for InterruptOn {
    fn from(enabled: bool) -> Self {
        Self::Enabled(enabled)
    }
}

impl From<InterruptOnConfig> for InterruptOn {
    fn from(config: InterruptOnConfig) -> Self {
        Self::Config(config)
    }
}

/// Pauses the agent so a person can review tool calls before they run,
/// Python's `HumanInTheLoopMiddleware`; its graph node is
/// `"HumanInTheLoopMiddleware.after_model"`.
///
/// Each tool in `interrupt_on` needs a decision before it runs: approve,
/// edit, reject, or respond. The pause is an interrupt, so the agent needs a
/// checkpointer. With [`InterruptMode::Batched`], the default, there is one
/// interrupt per model reply with a [`HitlRequest`], answered with
/// [`Agent::decide`](crate::agents::Agent::decide); with
/// [`InterruptMode::PerCall`] one per call as it starts, with a
/// [`ToolApprovalRequest`], answered with
/// [`Agent::decide_each`](crate::agents::Agent::decide_each).
///
/// [`AgentBuilder::approve_tools`](crate::agents::AgentBuilder::approve_tools)
/// and its relatives add this middleware as the outermost one.
#[derive(Clone)]
pub struct HumanInTheLoop {
    interrupt_on: BTreeMap<String, InterruptOnConfig>,
    description_prefix: String,
    edit_notice: Option<String>,
    interrupt_mode: InterruptMode,
}

impl fmt::Debug for HumanInTheLoop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HumanInTheLoop")
            .field("interrupt_on", &self.interrupt_on)
            .field("description_prefix", &self.description_prefix)
            .field("edit_notice", &self.edit_notice)
            .field("interrupt_mode", &self.interrupt_mode)
            .finish()
    }
}

/// What to do about one call in per-call mode.
enum Resolved {
    /// Run this request, with the reviewer's replacement if it is one.
    Run(Box<ToolRequest>, Option<Action>),
    /// Answer with this instead of running the tool.
    Answer(Box<ToolMessage>),
}

impl HumanInTheLoop {
    /// Reviews the calls of the tools named in `interrupt_on`, each with
    /// `true` (every decision allowed), `false` (not reviewed), or an
    /// [`InterruptOnConfig`]. Tools not named are not reviewed.
    ///
    /// Fails, as Python does, when a config allows no decision, which would
    /// otherwise disable the review of that tool.
    pub fn new<I, K, V>(interrupt_on: I) -> Result<Self>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<InterruptOn>,
    {
        let mut resolved = BTreeMap::new();
        for (name, config) in interrupt_on {
            let name = name.into();
            match config.into() {
                InterruptOn::Enabled(true) => {
                    resolved.insert(name, InterruptOnConfig::all());
                }
                InterruptOn::Enabled(false) => {}
                InterruptOn::Config(config) if !config.allowed_decisions.is_empty() => {
                    resolved.insert(name, config);
                }
                InterruptOn::Config(config) => {
                    let allowed: Vec<&str> =
                        config.allowed_decisions.iter().map(|kind| kind.as_str()).collect();
                    return Err(Error::Config(format!(
                        "Invalid `interrupt_on` config for tool '{name}': `allowed_decisions` \
                         must be a non-empty list of decision types (e.g. ['approve', \
                         'reject']). Got config with keys {} and allowed_decisions={}.",
                        repr_str_list(&config.keys()),
                        repr_str_list(&allowed),
                    )));
                }
            }
        }
        Ok(Self {
            interrupt_on: resolved,
            description_prefix: DEFAULT_DESCRIPTION_PREFIX.to_owned(),
            edit_notice: Some(DEFAULT_EDIT_NOTICE.to_owned()),
            interrupt_mode: InterruptMode::Batched,
        })
    }

    /// Sets the start of the default description, Python's
    /// `description_prefix`, `"Tool execution requires approval"` by default.
    /// Not used for tools with a description of their own.
    #[must_use]
    pub fn description_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.description_prefix = prefix.into();
        self
    }

    /// Sets the text put before the result of a call a reviewer edited,
    /// Python's `edit_notice` ([`DEFAULT_EDIT_NOTICE`] by default); `None`
    /// adds nothing.
    #[must_use]
    pub fn edit_notice(mut self, notice: Option<String>) -> Self {
        self.edit_notice = notice;
        self
    }

    /// Sets how the agent pauses, Python's `interrupt_mode`.
    #[must_use]
    pub fn interrupt_mode(mut self, mode: InterruptMode) -> Self {
        self.interrupt_mode = mode;
        self
    }

    /// Python's `_create_action_and_config`.
    fn create_action_and_config(
        &self,
        call: &ToolCall,
        config: &InterruptOnConfig,
        state: &AgentState,
        context: &Context,
    ) -> (ActionRequest, ReviewConfig) {
        let description = match &config.description {
            Some(Description::Dynamic(describe)) => describe(call, state, context),
            Some(Description::Text(text)) => text.clone(),
            None => format!(
                "{}\n\nTool: {}\nArgs: {}",
                self.description_prefix,
                call.name,
                repr_value(&call.args)
            ),
        };
        let action = ActionRequest {
            name: call.name.clone(),
            args: call.args.clone(),
            description: Some(description),
        };
        let review = ReviewConfig {
            action_name: call.name.clone(),
            allowed_decisions: config.allowed_decisions.clone(),
            args_schema: None,
        };
        (action, review)
    }

    /// Python's `_should_interrupt`: the `when` predicate, given a request
    /// without a tool.
    fn should_interrupt(
        call: &ToolCall,
        config: &InterruptOnConfig,
        state: &AgentState,
        context: &Context,
    ) -> bool {
        let Some(when) = &config.when else { return true };
        let request = ToolRequest {
            call: call.clone(),
            tool: None,
            state: Arc::new(state.clone()),
            context: context.clone(),
        };
        when(&request)
    }

    /// The reviewer's replacement for this call, Python's `_reviewer_edit`.
    fn reviewer_edit(request: &ToolRequest) -> Option<Action> {
        if request.call.id.is_empty() {
            return None;
        }
        let edited = request.state.data.get(EDITED_TOOL_CALLS_KEY)?.get(&request.call.id)?;
        serde_json::from_value(edited.clone()).ok()
    }

    /// Points the request at the reviewer's call, Python's `_apply_edit`.
    fn apply_edit(
        request: ToolRequest,
        executed: &Action,
        next: &NextTool<'_>,
    ) -> Result<ToolRequest> {
        let call = ToolCall {
            name: executed.name.clone(),
            args: executed.args.clone(),
            ..request.call.clone()
        };
        if executed.name == request.call.name {
            return Ok(request.with_call(call));
        }
        let Some(tool) = next.tool(&executed.name) else {
            let mut names = next.tool_names();
            names.sort_unstable();
            return Err(Error::InvalidInput(format!(
                "Reviewer edited tool call {} to {}, which is not an available tool. Available \
                 tools: {}.",
                repr_str(&request.call.id),
                repr_str(&executed.name),
                names.join(", ")
            )));
        };
        Ok(request.with_call(call).with_tool(Some(tool)))
    }

    /// The notice, stating the call that ran, Python's `_notice`.
    fn notice(edit_notice: &str, executed: &Action, has_content: bool) -> String {
        let notice = format!(
            "{edit_notice} Executed instead: {} with arguments {}.",
            executed.name,
            json_dumps(&executed.args)
        );
        if has_content { format!("{notice}\n\nTool response:") } else { notice }
    }

    /// Tells the model a reviewer replaced the call, and with what, Python's
    /// `_annotate_edited_result` and `_prepend_notice`.
    fn annotate(&self, mut output: ToolOutput, executed: Option<&Action>) -> ToolOutput {
        let (Some(edit_notice), Some(executed)) = (self.edit_notice.as_deref(), executed) else {
            return output;
        };
        if edit_notice.is_empty() {
            return output;
        }
        if output.content_blocks.is_empty() {
            let has_content = !output.content.is_empty();
            let notice = Self::notice(edit_notice, executed, has_content);
            if output.content.contains(&notice) {
                return output;
            }
            let separator = if has_content { "\n" } else { "" };
            output.content = format!("{notice}{separator}{}", output.content);
        } else {
            let notice = Self::notice(edit_notice, executed, true);
            let present = output.content_blocks.iter().any(|block| {
                serde_json::to_string(block).is_ok_and(|text| text.contains(&notice))
                    || block_text(block).is_some_and(|text| text.contains(&notice))
            });
            if present {
                return output;
            }
            output.content_blocks.insert(0, ContentBlock::text(notice));
            output.content = langchain_core::messages::text_of(&output.content_blocks);
        }
        output
    }

    /// The results that stand in for rejected and answered calls, and the
    /// edits by call, from the answer to a [`HitlRequest`]: the part of
    /// Python's `after_model` after `interrupt`.
    fn process_answer(
        &self,
        answer: &Value,
        calls: &[&ToolCall],
        interrupt_indices: &[usize],
    ) -> Result<(Vec<langchain_core::Message>, Map<String, Value>)> {
        // Python's `interrupt(hitl_request)["decisions"]`: a `KeyError`.
        let Some(decisions) = answer.get("decisions") else {
            return Err(Error::InvalidInput("'decisions'".into()));
        };
        let Some(decisions) = decisions.as_array() else {
            return Err(Error::InvalidInput("`decisions` must be a list".into()));
        };
        if decisions.len() != interrupt_indices.len() {
            return Err(Error::InvalidInput(format!(
                "Number of human decisions ({}) does not match number of hanging tool calls ({}).",
                decisions.len(),
                interrupt_indices.len()
            )));
        }
        let mut messages = Vec::new();
        let mut edited = Map::new();
        for (decision, index) in decisions.iter().zip(interrupt_indices) {
            let Some(call) = calls.get(*index) else { continue };
            let Some(config) = self.interrupt_on.get(&call.name) else { continue };
            let (decision, message) = process_decision(decision, call, config)?;
            if let Decision::Edit { edited_action } = decision
                && !call.id.is_empty()
            {
                let action = json!({"name": edited_action.name, "args": edited_action.args});
                edited.insert(call.id.clone(), action);
            }
            messages.extend(message.map(langchain_core::Message::Tool));
        }
        Ok((messages, edited))
    }

    /// Asks about one call in per-call mode, if it is gated, Python's
    /// `_resolve_per_call`.
    fn resolve_per_call(&self, request: ToolRequest, next: &NextTool<'_>) -> Result<Resolved> {
        let Some(config) = self.interrupt_on.get(&request.call.name) else {
            return Ok(Resolved::Run(Box::new(request), None));
        };
        if let Some(when) = &config.when
            && !when(&request)
        {
            return Ok(Resolved::Run(Box::new(request), None));
        }
        let call = request.call.clone();
        let (action, _) =
            self.create_action_and_config(&call, config, &request.state, &request.context);
        let value = ToolApprovalRequest {
            tool_call_id: call.id.clone(),
            name: call.name.clone(),
            args: call.args.clone(),
            description: action.description.unwrap_or_default(),
        };
        // Python's `interrupt(value, response_schema=_decision_schema(...))`:
        // LangGraph checks the answer before saving it, so one that does not
        // fit fails the run without being kept and can be given again.
        let tool = request.tool.as_deref();
        let schema = decision_schema(&config.allowed_decisions, &call.name, tool);
        let decision = request.context.interrupt_validated(value, Some(schema), |answer| {
            validate_decision(answer, &config.allowed_decisions, &call.name, tool)
        })?;
        match decision {
            Decision::Approve => Ok(Resolved::Run(Box::new(request), None)),
            Decision::Edit { edited_action } => {
                let request = Self::apply_edit(request, &edited_action, next)?;
                Ok(Resolved::Run(Box::new(request), Some(edited_action)))
            }
            other => Ok(Resolved::Answer(Box::new(answer_message(&call, &other)))),
        }
    }
}

/// The text of a text block.
fn block_text(block: &ContentBlock) -> Option<String> {
    match block {
        ContentBlock::Text { .. } => {
            Some(langchain_core::messages::text_of(std::slice::from_ref(block)))
        }
        _ => None,
    }
}

/// Python's repr of a decision dict. JSON objects lose their key order here,
/// so `type` comes first, as decisions are written, and the rest follow.
fn repr_decision(decision: &Value) -> String {
    let Some(map) = decision.as_object().filter(|map| map.contains_key("type")) else {
        return repr_value(decision);
    };
    let fields = map
        .get_key_value("type")
        .into_iter()
        .chain(map.iter().filter(|(key, _)| *key != "type"))
        .map(|(key, value)| format!("{}: {}", repr_str(key), repr_value(value)));
    format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
}

/// Python's `str()` of a decision's `type`.
fn type_text(decision: &Value) -> String {
    match decision.get("type") {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::String(kind)) => kind.clone(),
        Some(other) => repr_value(other),
    }
}

/// Python's `_process_decision`: the decision, if it is allowed, and the
/// message that stands in for the call's result, if any.
fn process_decision(
    decision: &Value,
    call: &ToolCall,
    config: &InterruptOnConfig,
) -> Result<(Decision, Option<ToolMessage>)> {
    let allowed = &config.allowed_decisions;
    // Python's `decision["type"]`: a `KeyError` without it.
    let Some(kind) = decision.as_object().and_then(|fields| fields.get("type")) else {
        return Err(key_error(decision, "type"));
    };
    let kind = match kind.as_str() {
        Some("approve") => Some(DecisionKind::Approve),
        Some("edit") => Some(DecisionKind::Edit),
        Some("reject") => Some(DecisionKind::Reject),
        Some("respond") => Some(DecisionKind::Respond),
        _ => None,
    };
    if let Some(kind) = kind.filter(|kind| allowed.contains(kind)) {
        let parsed = parse_decision(decision, kind)?;
        let message = match kind {
            DecisionKind::Approve | DecisionKind::Edit => None,
            DecisionKind::Reject | DecisionKind::Respond => Some(answer_message(call, &parsed)),
        };
        return Ok((parsed, message));
    }
    let allowed: Vec<&str> = allowed.iter().map(|kind| kind.as_str()).collect();
    Err(Error::InvalidInput(format!(
        "Unexpected human decision: {}. Decision type '{}' is not allowed for tool '{}'. Expected \
         one of {} based on the tool's configuration.",
        repr_decision(decision),
        type_text(decision),
        call.name,
        repr_str_list(&allowed)
    )))
}

/// A decision of a known kind, read as Python reads its fields: a `reject`
/// whose `message` is not a non-empty string has no reason.
fn parse_decision(decision: &Value, kind: DecisionKind) -> Result<Decision> {
    let missing = |field: &str| key_error(decision, field);
    Ok(match kind {
        DecisionKind::Approve => Decision::Approve,
        DecisionKind::Edit => {
            let action = decision.get("edited_action").ok_or_else(|| missing("edited_action"))?;
            let edited_action: Action = serde_json::from_value(action.clone())
                .map_err(|e| Error::InvalidInput(format!("invalid `edited_action`: {e}")))?;
            Decision::Edit { edited_action }
        }
        // Python's `if reason := decision.get("message")`: any truthy value
        // is the reason, as `str()` writes it.
        DecisionKind::Reject => Decision::Reject {
            message: decision.get("message").filter(|reason| truthy(reason)).map(python_str),
        },
        DecisionKind::Respond => {
            let message = decision.get("message").ok_or_else(|| missing("message"))?;
            let message = match message {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            };
            Decision::Respond { message }
        }
    })
}

/// Python's `KeyError(field)` of `decision[field]`, shown as its `str()`;
/// a decision that is not a dict fails as indexing it would.
fn key_error(decision: &Value, field: &str) -> Error {
    let message = match decision {
        Value::Object(_) => repr_str(field),
        Value::String(_) => "string indices must be integers, not 'str'".to_owned(),
        Value::Array(_) => "list indices must be integers or slices, not str".to_owned(),
        Value::Null => "'NoneType' object is not subscriptable".to_owned(),
        Value::Bool(_) => "'bool' object is not subscriptable".to_owned(),
        Value::Number(number) if number.is_f64() => {
            "'float' object is not subscriptable".to_owned()
        }
        Value::Number(_) => "'int' object is not subscriptable".to_owned(),
    };
    Error::InvalidInput(message)
}

/// Python's truth value of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// Python's `str()` of a JSON value: strings as they are, the rest as their
/// repr.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

/// The message the model gets instead of the tool's result, Python's
/// `_answer_message`.
fn answer_message(call: &ToolCall, decision: &Decision) -> ToolMessage {
    let (content, is_error) = match decision {
        Decision::Respond { message } => (message.clone(), false),
        Decision::Reject { message: Some(reason) } if !reason.is_empty() => {
            (format!("User rejected the tool call for `{}` with reason: {reason}", call.name), true)
        }
        _ => (
            format!(
                "User rejected the tool call for `{}` with id {}. The tool was not executed. Do \
                 not retry this tool call unless the user explicitly requests it.",
                call.name, call.id
            ),
            true,
        ),
    };
    let mut message = ToolMessage { is_error, ..ToolMessage::new(&call.id, &call.name, content) };
    message.additional_kwargs.insert("lc_source".into(), NOTIFICATION_SOURCE.into());
    let data = json!({"decision": DecisionKind::of(decision).as_str()});
    message.additional_kwargs.insert("lc_data".into(), data);
    message
}

/// A tool message as a tool's output.
fn output_of(message: ToolMessage) -> ToolOutput {
    ToolOutput {
        content: message.content,
        content_blocks: message.content_blocks,
        list_content: message.list_content,
        is_error: message.is_error,
        artifact: message.artifact,
        additional_kwargs: message.additional_kwargs,
        ..ToolOutput::default()
    }
}

#[async_trait]
impl Middleware for HumanInTheLoop {
    fn name(&self) -> String {
        "HumanInTheLoopMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_after_model().with_wrap_tool_call()
    }

    fn can_jump_to(&self, _: HookKind) -> Vec<Jump> {
        Vec::new()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        let schema = json!({
            "type": "object",
            "properties": {
                EDITED_TOOL_CALLS_KEY: {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "args": {"type": "object"}},
                        "required": ["name", "args"],
                    },
                },
            },
        });
        Ok(Some(StateSchema::from_json_schema(schema)?.private(EDITED_TOOL_CALLS_KEY)))
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        if self.interrupt_mode == InterruptMode::PerCall {
            // Asked when each call starts, in `wrap_tool_call`.
            return Ok(Hook::default());
        }
        let Some(reply) = state.last_reply() else { return Ok(Hook::default()) };
        let calls: Vec<&ToolCall> = reply.tool_calls().collect();
        if calls.is_empty() {
            return Ok(Hook::default());
        }
        let mut action_requests = Vec::new();
        let mut review_configs = Vec::new();
        let mut interrupt_indices = Vec::new();
        for (index, call) in calls.iter().enumerate() {
            let Some(config) = self.interrupt_on.get(&call.name) else { continue };
            if !Self::should_interrupt(call, config, state, context) {
                continue;
            }
            let (action, review) = self.create_action_and_config(call, config, state, context);
            action_requests.push(action);
            review_configs.push(review);
            interrupt_indices.push(index);
        }
        // Without calls to review, drop an earlier turn's edits so that they
        // cannot apply to this turn's calls.
        if action_requests.is_empty() {
            let stale = state
                .data
                .get(EDITED_TOOL_CALLS_KEY)
                .is_some_and(|edits| edits.as_object().is_some_and(|map| !map.is_empty()));
            if stale {
                return Hook::default().set(EDITED_TOOL_CALLS_KEY, Map::new());
            }
            return Ok(Hook::default());
        }
        let answer: Value = context.interrupt(HitlRequest { action_requests, review_configs })?;
        // An answer that does not fit fails the run, as Python raises; the
        // question stays open.
        let (messages, edited) = self.process_answer(&answer, &calls, &interrupt_indices)?;
        // Always written, so that an earlier turn's edits cannot survive.
        Hook::from(AgentUpdate::messages(messages)).set(EDITED_TOOL_CALLS_KEY, edited)
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.interrupt_mode == InterruptMode::PerCall {
            return match self.resolve_per_call(request, &next)? {
                Resolved::Answer(message) => Ok(output_of(*message)),
                Resolved::Run(request, executed) => {
                    let output = next.run(*request).await?;
                    Ok(self.annotate(output, executed.as_ref()))
                }
            };
        }
        let executed = Self::reviewer_edit(&request);
        let request = match &executed {
            Some(action) => Self::apply_edit(request, action, &next)?,
            None => request,
        };
        let output = next.run(request).await?;
        Ok(self.annotate(output, executed.as_ref()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wipe() -> ToolCall {
        ToolCall {
            extras: Default::default(),
            id: "1".into(),
            name: "wipe".into(),
            args: json!({}),
        }
    }

    #[test]
    fn decisions_are_read_as_python_reads_them() {
        let config = InterruptOnConfig::all();
        let error = |decision: Value| {
            process_decision(&decision, &wipe(), &config).unwrap_err().to_string()
        };
        // Python's `decision["type"]` and `decision["message"]`.
        assert_eq!(error(json!({"message": "x"})), "invalid input: 'type'");
        assert_eq!(error(json!({"type": "respond"})), "invalid input: 'message'");
        assert_eq!(
            error(json!("approve")),
            "invalid input: string indices must be integers, not 'str'"
        );
        // A truthy reason that is not a string is written as `str()` does.
        let reason = |message: Value| {
            let decision = json!({"type": "reject", "message": message});
            process_decision(&decision, &wipe(), &config).unwrap().1.unwrap().content
        };
        assert_eq!(reason(json!(5)), "User rejected the tool call for `wipe` with reason: 5");
        assert_eq!(
            reason(json!(["a"])),
            "User rejected the tool call for `wipe` with reason: ['a']"
        );
        assert!(reason(json!(0)).starts_with("User rejected the tool call for `wipe` with id 1."));
        assert!(reason(json!(false)).contains("with id 1."));
    }
}
