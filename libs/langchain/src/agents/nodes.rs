//! Steps of an agent.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::tools::{ToolDefinition, ToolLimits};
use langchain_core::{
    ChatModel, ChatRequest, ContentBlock, Message, Result, StopReason, ToolCall, ToolMessage,
};
use langgraph::{Command, CompileOptions, Context, END, Goto, Graph, START, State, StateGraph};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::Instrument;

use super::approval::{Approval, ApprovalMode, DecisionKind};
use super::middleware::{
    Executed, HookKind as Kind, Invalid, Jump, Middleware, ModelRequest, NextModel, NextTool,
    ToolRequest,
};
use super::structured::{RESPONSE_KEY, StructuredSetup};
use super::{
    AgentLimits, AgentState, AgentTool, AgentUpdate, Counters, Finish, ToolOutput, ToolRuntime,
};

const MODEL: &str = "model";
const TOOLS: &str = "tools";
/// Data key of Python's ephemeral `jump_to`: written by the step that jumps,
/// seen by that step's edge and by the next step, then cleared.
pub(crate) const JUMP_KEY: &str = "jump_to";

/// The nodes of an agent, laid out as Python's `create_agent` does: a node
/// `"{name}.{hook}"` for each hook of each middleware that has it (see
/// [`Middleware::hooks`]), `model`, and `tools` if there are tools.
#[derive(Debug, Clone, Default)]
pub(crate) struct Layout {
    /// Names of the middleware.
    names: Vec<String>,
    /// Middleware with each hook, by index, in the order they were added.
    before_agent: Vec<usize>,
    before_model: Vec<usize>,
    after_model: Vec<usize>,
    after_agent: Vec<usize>,
    tools: bool,
}

impl Layout {
    /// Fails, as Python does, when two middleware share a name, and, as
    /// Python's graph fails to compile, when the edge of a hook may lead to
    /// the tools of an agent without a tools node. The last `after_model`
    /// hook to run has such an edge only without tools and without
    /// structured-output tools (Python's `model_to_model` edge has none).
    pub fn new(
        middleware: &[Arc<dyn Middleware>],
        tools: bool,
        structured_tools: bool,
    ) -> Result<Self> {
        let mut layout = Self { tools, ..Self::default() };
        let mut seen = std::collections::BTreeSet::new();
        for (index, middleware) in middleware.iter().enumerate() {
            let name = middleware.name();
            if !seen.insert(name.clone()) {
                return Err(langchain_core::Error::Config(
                    "Please remove duplicate middleware instances.".into(),
                ));
            }
            let hooks = middleware.hooks();
            let has = [
                (Kind::BeforeAgent, hooks.before_agent),
                (Kind::BeforeModel, hooks.before_model),
                (Kind::AfterModel, hooks.after_model),
                (Kind::AfterAgent, hooks.after_agent),
            ];
            // The first middleware with `after_model` has the loop's exit
            // edge, which is not a middleware edge with tools or structured
            // tools.
            let loop_exit = |kind: Kind| {
                kind == Kind::AfterModel && layout.after_model.is_empty() && structured_tools
            };
            if !tools
                && has.iter().any(|(kind, has)| {
                    *has && !loop_exit(*kind)
                        && middleware.can_jump_to(*kind).contains(&Jump::Tools)
                })
            {
                return Err(langchain_core::Error::Config(
                    "Found edge ending at unknown node `tools`".into(),
                ));
            }
            if hooks.before_agent {
                layout.before_agent.push(index);
            }
            if hooks.before_model {
                layout.before_model.push(index);
            }
            if hooks.after_model {
                layout.after_model.push(index);
            }
            if hooks.after_agent {
                layout.after_agent.push(index);
            }
            layout.names.push(name);
        }
        Ok(layout)
    }

    fn node(&self, kind: Kind, index: usize) -> String {
        let name = self.names.get(index).map_or("", String::as_str);
        format!("{name}.{}", kind.as_str())
    }

    /// Every node, for interrupts before and after them.
    pub fn nodes(&self) -> Vec<String> {
        let mut nodes: Vec<String> = Vec::new();
        nodes.extend(self.before_agent.iter().map(|i| self.node(Kind::BeforeAgent, *i)));
        nodes.extend(self.before_model.iter().map(|i| self.node(Kind::BeforeModel, *i)));
        nodes.push(MODEL.to_owned());
        nodes.extend(self.after_model.iter().rev().map(|i| self.node(Kind::AfterModel, *i)));
        if self.tools {
            nodes.push(TOOLS.to_owned());
        }
        nodes.extend(self.after_agent.iter().rev().map(|i| self.node(Kind::AfterAgent, *i)));
        nodes
    }

    /// Where a run starts: the first `before_agent`, `before_model`, or the model.
    fn entry(&self) -> String {
        match (self.before_agent.first(), self.before_model.first()) {
            (Some(first), _) => self.node(Kind::BeforeAgent, *first),
            (None, Some(first)) => self.node(Kind::BeforeModel, *first),
            (None, None) => MODEL.to_owned(),
        }
    }

    /// Where each turn starts, Python's `loop_entry_node`; also where a jump
    /// to the model goes.
    fn loop_entry(&self) -> String {
        match self.before_model.first() {
            Some(first) => self.node(Kind::BeforeModel, *first),
            None => MODEL.to_owned(),
        }
    }

    /// Where a run ends, Python's `exit_node`: the `after_agent` of the last
    /// middleware that has one, which runs first, or the end.
    fn exit(&self) -> String {
        match self.after_agent.last() {
            Some(last) => self.node(Kind::AfterAgent, *last),
            None => END.to_owned(),
        }
    }

    /// The node after a hook node unless the hook jumps: the next one with
    /// the same hook (`after_*` hooks run in reverse), then the next step.
    fn after(&self, kind: Kind, position: usize) -> String {
        match kind {
            Kind::BeforeAgent => match self.before_agent.get(position + 1) {
                Some(next) => self.node(kind, *next),
                None => self.loop_entry(),
            },
            Kind::BeforeModel => match self.before_model.get(position + 1) {
                Some(next) => self.node(kind, *next),
                None => MODEL.to_owned(),
            },
            // The first one, which runs last, routes itself.
            Kind::AfterModel => match position.checked_sub(1) {
                Some(next) => self.node(kind, self.after_model[next]),
                None => MODEL.to_owned(),
            },
            Kind::AfterAgent => match position.checked_sub(1) {
                Some(next) => self.node(kind, self.after_agent[next]),
                None => END.to_owned(),
            },
        }
    }

    /// The first node after the model: the `after_model` of the last
    /// middleware that has one.
    fn after_model_call(&self) -> Option<String> {
        self.after_model.last().map(|last| self.node(Kind::AfterModel, *last))
    }
}

/// Everything the steps need.
pub(crate) struct Parts {
    pub model: Arc<dyn ChatModel>,
    /// The agent's system message, Python's `system_message`.
    pub system: Option<Message>,
    pub tools: BTreeMap<String, Arc<dyn AgentTool>>,
    /// Names of the tools in the order Python's `ToolNode.tools_by_name`
    /// keeps: the middleware's, then the agent's own.
    pub tool_order: Vec<String>,
    pub definitions: Vec<ToolDefinition>,
    pub tool_limits: ToolLimits,
    pub middleware: Vec<Arc<dyn Middleware>>,
    /// Who approves the calls that need approval, unless middleware does.
    pub approval: ApprovalMode,
    /// Tools that always need approval, whatever they say themselves.
    pub approve_tools: BTreeMap<String, Vec<DecisionKind>>,
    pub limits: AgentLimits,
    /// The agent's structured output.
    pub structured: StructuredSetup,
    /// The declared type of the run's context, with its name.
    pub context_schema: Option<(std::any::TypeId, &'static str)>,
    /// The agent's name, set on every reply of the model.
    pub name: Option<String>,
    /// The nodes.
    pub layout: Layout,
}

/// Argument of one run of the tools node, sent with its call.
#[derive(Debug)]
enum ToolTask {
    /// Checked and approved: Python's `Send("tools", [tool_call])`.
    Run { call: ToolCall },
    /// Not to be run, answered with this message (a decision of the
    /// agent's own approval, which Python's agents do not have).
    Answer(Box<ToolMessage>),
    /// Nothing to run: Python's `ToolNode` given a reply without calls.
    Nothing,
}

/// The `__type` of a [`ToolTask::Answer`], which Python's sends lack.
const TOOL_ANSWER: &str = "tool_answer";

impl Serialize for ToolTask {
    fn serialize<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        let value = match self {
            // Python's `ToolCall` dict.
            Self::Run { call } => serde_json::json!([{
                "name": call.name,
                "args": call.args,
                "id": call.id,
                "type": "tool_call",
            }]),
            Self::Answer(message) => {
                serde_json::json!({"__type": TOOL_ANSWER, "message": message})
            }
            Self::Nothing => Value::Array(Vec::new()),
        };
        value.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ToolTask {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        use serde::de::Error as _;
        let call = |value: &Value| -> std::result::Result<Self, D::Error> {
            Ok(Self::Run {
                call: ToolCall {
                    extras: Default::default(),
                    id: value.get("id").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    name: value.get("name").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    args: value.get("args").cloned().unwrap_or(Value::Null),
                },
            })
        };
        let value = Value::deserialize(deserializer)?;
        match &value {
            Value::Array(calls) => match calls.as_slice() {
                [] => Ok(Self::Nothing),
                [one] => call(one),
                _ => Err(D::Error::custom("the tools node runs one call per send")),
            },
            // Python's `ToolCallWithContext`, the send of earlier versions.
            Value::Object(fields)
                if fields.get("__type").and_then(Value::as_str)
                    == Some("tool_call_with_context") =>
            {
                call(fields.get("tool_call").unwrap_or(&Value::Null))
            }
            Value::Object(fields)
                if fields.get("__type").and_then(Value::as_str) == Some(TOOL_ANSWER) =>
            {
                let message = fields.get("message").cloned().unwrap_or(Value::Null);
                serde_json::from_value(message)
                    .map(|m| Self::Answer(Box::new(m)))
                    .map_err(D::Error::custom)
            }
            _ => Err(D::Error::custom("not a call for the tools node")),
        }
    }
}

impl ToolTask {
    /// The send of this task to the tools node. As in Python, the state is
    /// not part of it: the node reads the state of its step.
    fn send(self) -> Result<Goto> {
        Goto::send(TOOLS, self)
    }
}

type Step = Result<Command<AgentUpdate>>;

/// What a step of an agent writes (see [`AgentUpdate::resolved`]).
pub(crate) fn finalize(mut command: Command<AgentUpdate>) -> Command<AgentUpdate> {
    command.update = command.update.map(AgentUpdate::resolved);
    command
}

pub(super) fn build(
    parts: Parts,
    options: CompileOptions,
    channels: langgraph::StateSchema,
) -> Result<Graph<AgentState>> {
    let direct: BTreeMap<String, bool> =
        parts.tools.iter().map(|(name, tool)| (name.clone(), tool.return_direct())).collect();
    let structured = parts.structured.clone();
    let layout = parts.layout.clone();
    let parts = Arc::new(parts);
    let mut graph = StateGraph::new().channels(channels);
    let hooks = [
        (Kind::BeforeAgent, layout.before_agent.clone()),
        (Kind::BeforeModel, layout.before_model.clone()),
        (Kind::AfterModel, layout.after_model.clone()),
        (Kind::AfterAgent, layout.after_agent.clone()),
    ];
    for (kind, slots) in hooks {
        for (position, index) in slots.into_iter().enumerate() {
            let parts = Arc::clone(&parts);
            graph = graph.add_node(
                layout.node(kind, index),
                move |state: Arc<AgentState>, context: Context| {
                    let parts = Arc::clone(&parts);
                    async move {
                        let command =
                            parts.hook(kind, position, index, Arc::clone(&state), context).await?;
                        Ok(finalize(command))
                    }
                },
            );
        }
    }
    let model = Arc::clone(&parts);
    graph = graph
        .add_node(MODEL, move |state: Arc<AgentState>, context: Context| {
            let parts = Arc::clone(&model);
            async move {
                let command = parts.call_model(Arc::clone(&state), context).await?;
                Ok(finalize(command))
            }
        })
        .add_edge(START, &layout.entry());
    if layout.tools {
        let tools = Arc::clone(&parts);
        let (loop_entry, exit) = (layout.loop_entry(), layout.exit());
        let destinations = [loop_entry.clone(), exit.clone()];
        let destinations = destinations.iter().map(String::as_str);
        graph = graph
            .add_node_with_input_and_state(
                TOOLS,
                langgraph::NodeOptions::default(),
                move |task: ToolTask, state: Arc<AgentState>, context: Context| {
                    let parts = Arc::clone(&tools);
                    async move { Ok(finalize(parts.run_tool(task, state, context).await?)) }
                },
            )
            // Like LangChain's edge after the tools: the run ends there when
            // every tool just run answers directly or a structured answer was
            // given, and otherwise goes back to the model.
            .add_conditional_edges(
                TOOLS,
                move |state: &AgentState| {
                    if tools_end_run(state, &direct, &structured) {
                        exit.clone()
                    } else {
                        loop_entry.clone()
                    }
                },
                destinations,
            );
    }
    graph.compile_with(options)
}

/// Whether the run ends after the tools step, Python's `tools_to_model`
/// edge: every call of the last reply that was answered by a known tool
/// went to a tool that answers directly
/// (`return_direct`), or a structured-output tool has a result that is not
/// an error.
fn tools_end_run(
    state: &AgentState,
    direct: &BTreeMap<String, bool>,
    structured: &StructuredSetup,
) -> bool {
    let Some(at) = state.messages.iter().rposition(|m| matches!(m, Message::Ai(_))) else {
        return false;
    };
    let Some(Message::Ai(reply)) = state.messages.get(at) else {
        return false;
    };
    // The name in the answer wins, as in LangChain, since a call may have
    // been redirected.
    let answered: BTreeMap<&str, &str> = state.messages[at + 1..]
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) if direct.contains_key(&result.name) => {
                Some((result.tool_call_id.as_str(), result.name.as_str()))
            }
            _ => None,
        })
        .collect();
    let mut executed = reply
        .tool_calls()
        .map(|call| answered.get(call.id.as_str()).copied().unwrap_or(call.name.as_str()))
        .filter_map(|name| direct.get(name))
        .peekable();
    if executed.peek().is_some() && executed.all(|direct| *direct) {
        return true;
    }
    state.messages[at + 1..].iter().any(|m| {
        matches!(m, Message::Tool(result) if structured.offers(&result.name) && !result.is_error)
    })
}

/// Identifiers of the calls of the last reply that already have a result.
fn answered_calls(state: &AgentState) -> std::collections::BTreeSet<&str> {
    let at = state.messages.iter().rposition(|m| matches!(m, Message::Ai(_)));
    let after = at.map_or(&[][..], |at| &state.messages[at + 1..]);
    after
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some(result.tool_call_id.as_str()),
            _ => None,
        })
        .collect()
}

/// The state with an update applied.
fn applied(state: Arc<AgentState>, update: &AgentUpdate) -> Result<Arc<AgentState>> {
    if *update == AgentUpdate::default() {
        return Ok(state);
    }
    let mut next = Arc::unwrap_or_clone(state);
    next.apply(update.clone())?;
    Ok(Arc::new(next))
}

/// The jump a value names, Python's `JumpTo`.
fn jump_of(value: Option<&Value>) -> Option<Jump> {
    match value?.as_str()? {
        "end" => Some(Jump::End),
        "model" => Some(Jump::Model),
        "tools" => Some(Jump::Tools),
        _ => None,
    }
}

/// The jump an update writes as `jump_to`.
fn written_jump(update: &AgentUpdate) -> Option<Jump> {
    jump_of(update.replace_data.get(JUMP_KEY).or_else(|| update.data.get(JUMP_KEY)))
}

/// What every step writes: the ephemeral entries the previous step left are
/// cleared, as Python's `EphemeralValue` is when nothing writes it again.
fn clear_ephemeral(state: &AgentState) -> AgentUpdate {
    let mut update = AgentUpdate::default();
    if state.data.get(JUMP_KEY).is_some_and(|value| !value.is_null()) {
        update.replace_data.insert(JUMP_KEY.to_owned(), Value::Null);
    }
    update
}

/// Writes this step's own jump, if any, as `jump_to`.
fn write_jump(update: &mut AgentUpdate, jump: Option<Jump>) {
    update.data.remove(JUMP_KEY);
    match jump {
        Some(jump) => {
            update.replace_data.insert(JUMP_KEY.to_owned(), jump.as_str().into());
        }
        None => {
            if update.replace_data.get(JUMP_KEY).is_some_and(|value| !value.is_null()) {
                update.replace_data.insert(JUMP_KEY.to_owned(), Value::Null);
            }
        }
    }
}

impl Parts {
    /// Fails a run whose context is not of the declared type.
    fn check_context(&self, context: &Context) -> Result<()> {
        if let (Some((expected, name)), Some(given)) = (self.context_schema, context.context_any())
            && (*given).type_id() != expected
        {
            return Err(langchain_core::Error::InvalidInput(format!(
                "the agent's run context has to be a `{name}`"
            )));
        }
        Ok(())
    }

    /// Ends the run with this reason, through the `after_agent` hooks.
    fn end(&self, mut update: AgentUpdate, reason: Finish) -> Command<AgentUpdate> {
        update.finish.get_or_insert(reason);
        Command::update(update).then(self.layout.exit())
    }

    /// Why the run may not call the model again, if it may not: the limits
    /// are checked where each turn starts.
    fn limit(&self, state: &AgentState) -> Option<Finish> {
        if u64::try_from(self.limits.max_turns).is_ok_and(|max| state.run.model_calls >= max) {
            Some(Finish::TurnLimit)
        } else if self.limits.max_total_tokens.is_some_and(|max| state.run.usage.total() >= max) {
            Some(Finish::TokenLimit)
        } else {
            None
        }
    }

    /// The node of one hook of one middleware, Python's `"{name}.{hook}"`
    /// nodes, with the edge out of it.
    async fn hook(
        &self,
        kind: Kind,
        position: usize,
        index: usize,
        state: Arc<AgentState>,
        context: Context,
    ) -> Step {
        self.check_context(&context)?;
        let node = self.layout.node(kind, index);
        let mut update = clear_ephemeral(&state);
        if kind == Kind::BeforeModel
            && position == 0
            && let Some(reason) = self.limit(&state)
        {
            return Ok(self.end(update, reason));
        }
        let Some(middleware) = self.middleware.get(index) else {
            return Err(langchain_core::Error::Config(format!("no middleware for `{node}`")));
        };
        // The hook sees the `jump_to` of the previous step, as in Python.
        let hook = match kind {
            Kind::BeforeAgent => middleware.before_agent(&state, &context).await?,
            Kind::BeforeModel => middleware.before_model(&state, &context).await?,
            Kind::AfterModel => middleware.after_model(&state, &context).await?,
            Kind::AfterAgent => middleware.after_agent(&state, &context).await?,
        };
        update.merge(hook.update.clone());
        let own = hook.jump.or_else(|| written_jump(&hook.update));
        write_jump(&mut update, own);
        let mut state = applied(state, &update)?;
        if !hook.deny.is_empty() {
            // Calls a hook denies are answered right away, like the rejections
            // of Python's `HumanInTheLoopMiddleware`.
            let denied = deny(&state, &hook.deny);
            state = applied(state, &denied)?;
            update.merge(denied);
        }
        // What the edge reads: this step's own `jump_to` only. Python's edges
        // read the state with the node's own writes applied
        // (`local_read(fresh=True)`), which updates every channel, even with
        // no writes, so the ephemeral `jump_to` of the step before is always
        // cleared.
        let jump = own;
        // The last hook after the model, Python's `loop_exit_node`: with
        // tools, its edge is Python's `model_to_tools`, and with a tool
        // strategy but no tools `model_to_model`, which follow every jump.
        let loop_exit = kind == Kind::AfterModel && position == 0;
        if loop_exit && (self.layout.tools || self.structured.has_tools()) {
            return self.route(state, update, &context, jump).await;
        }
        // Elsewhere, Python's `_add_middleware_edge`: only a hook that
        // declares jumps has a conditional edge.
        let declared = middleware.can_jump_to(kind);
        if let Some(jump) = jump.filter(|_| !declared.is_empty()) {
            let default =
                if loop_exit { self.layout.exit() } else { self.layout.after(kind, position) };
            let target = self.jump_target(jump);
            let allowed = target == default
                || declared.iter().any(|declared| self.jump_target(*declared) == target);
            if !allowed {
                return Err(langchain_core::Error::InvalidInput(format!(
                    "`{node}` jumped to `{}`, which its `can_jump_to` does not list",
                    jump.as_str()
                )));
            }
            return self.jump(jump, kind, &state, update, &context).await;
        }
        if loop_exit {
            return self.route(state, update, &context, None).await;
        }
        Ok(Command::update(update).then(self.layout.after(kind, position)))
    }

    /// The node a jump goes to, as Python's graph names it.
    fn jump_target(&self, jump: Jump) -> String {
        match jump {
            Jump::End => self.layout.exit(),
            Jump::Model => self.layout.loop_entry(),
            Jump::Tools => TOOLS.to_owned(),
        }
    }

    /// Where a jump goes, Python's `_resolve_jump`: the end is Python's
    /// `exit_node` (the first `after_agent` hook to run, also from an
    /// `after_agent` hook), the model the start of the turn, and the tools
    /// the tools node.
    async fn jump(
        &self,
        jump: Jump,
        kind: Kind,
        state: &AgentState,
        update: AgentUpdate,
        context: &Context,
    ) -> Step {
        match jump {
            // The run has ended already; how is not changed.
            Jump::End if kind == Kind::AfterAgent => {
                Ok(Command::update(update).then(self.layout.exit()))
            }
            Jump::End => Ok(self.end(update, Finish::Stopped)),
            Jump::Model => Ok(Command::update(update).then(self.layout.loop_entry())),
            Jump::Tools => self.to_tools(state, update, context).await,
        }
    }

    /// Python's plain edge to `"tools"`: `ToolNode` given the whole state runs
    /// every tool call of the last model reply, and fails without one.
    async fn to_tools(
        &self,
        state: &AgentState,
        mut update: AgentUpdate,
        context: &Context,
    ) -> Step {
        if !self.layout.tools {
            return Err(langchain_core::Error::Config(
                "Found edge ending at unknown node `tools`".into(),
            ));
        }
        if state.messages.is_empty() {
            return Err(langchain_core::Error::InvalidInput("No message found in input".into()));
        }
        let Some(reply) = state.last_reply() else {
            return Err(langchain_core::Error::InvalidInput("No AIMessage found in input".into()));
        };
        let content: Vec<ContentBlock> = reply
            .content
            .iter()
            .filter(|block| matches!(block, ContentBlock::ToolCall(_)))
            .cloned()
            .collect();
        let tasks = self.plan(&content, context).await?;
        let sends: Vec<Goto> = if tasks.is_empty() {
            vec![ToolTask::Nothing.send()?]
        } else {
            tasks.into_iter().map(ToolTask::send).collect::<Result<_>>()?
        };
        // Python's `jump_to="tools"` is gone after the tools step; it is not
        // left for the step after it.
        write_jump(&mut update, None);
        Ok(Command::update(update).then(sends))
    }

    /// One task of the tools node per call of the last reply that has no
    /// result yet, structured-output calls aside, Python's
    /// `_pending_tool_call_sends`.
    async fn pending(&self, state: &AgentState, context: &Context) -> Result<Vec<Goto>> {
        if !self.layout.tools {
            return Ok(Vec::new());
        }
        let Some(reply) = state.last_reply() else { return Ok(Vec::new()) };
        let answered = answered_calls(state);
        let content: Vec<ContentBlock> = reply
            .content
            .iter()
            .filter(|block| match block {
                ContentBlock::ToolCall(call) => {
                    !answered.contains(call.id.as_str()) && !self.structured.offers(&call.name)
                }
                _ => false,
            })
            .cloned()
            .collect();
        let tasks = self.plan(&content, context).await?;
        tasks.into_iter().map(ToolTask::send).collect()
    }

    async fn call_model(&self, state: Arc<AgentState>, context: Context) -> Step {
        self.check_context(&context)?;
        let cleared = clear_ephemeral(&state);
        if self.layout.before_model.is_empty()
            && let Some(reason) = self.limit(&state)
        {
            return Ok(self.end(cleared, reason));
        }
        let extras = self
            .tools
            .iter()
            .filter_map(|(name, tool)| Some((name.clone(), tool.extras()?.clone())))
            .collect();
        // Python's `_patch_invalid_tool_calls`: calls whose arguments could not
        // be parsed get an error result before the model sees them again, and
        // the repaired conversation is saved.
        let repaired = patch_invalid_tool_calls(&state.messages);
        let messages = repaired.clone().unwrap_or_else(|| state.messages.clone());
        let chat = ChatRequest::new(messages)
            .with_tools(self.definitions.clone())
            .with_tool_extras(extras);
        let request = ModelRequest {
            model: Arc::clone(&self.model),
            system_message: self.system.clone(),
            chat,
            response_format: self.structured.initial.clone(),
            state: Arc::clone(&state),
            context: context.clone(),
        };
        let span = tracing::info_span!(
            "langchain.model",
            provider = %self.model.provider(),
            model = %self.model.model_name(),
        );
        let name = self.name.as_deref();
        let invalid = Invalid::default();
        let next = NextModel {
            chain: &self.middleware,
            structured: &self.structured,
            name,
            updates: None,
            below: None,
            invalid: &invalid,
        };
        let (response, updates) = next.run_with_updates(request).instrument(span).await?;
        let usage = response.reply().and_then(|reply| reply.usage.clone()).unwrap_or_default();
        // Counts only: messages may hold personal data.
        tracing::info!(
            provider = %self.model.provider(),
            input_tokens = usage.input_tokens,
            output_tokens = usage.output_tokens,
            tool_calls = response.reply().map_or(0, |reply| reply.tool_calls().count()),
            "model replied"
        );
        let work = Counters { model_calls: 1, usage, ..Counters::default() };
        // Python's `_build_commands`: the messages of the response, and its
        // structured answer, or none when the agent has a response format,
        // so that an earlier turn's answer does not stay.
        let mut update = AgentUpdate { messages: response.result, work, ..Default::default() };
        match response.structured_response {
            // Python stores the answer itself; its schema's name is the run's.
            Some(answer) => {
                update = update.with_data(RESPONSE_KEY, answer.value);
                update.response_name = Some(answer.name);
            }
            None if self.structured.initial.is_some() => {
                update.replace_data.insert(RESPONSE_KEY.to_owned(), Value::Null);
            }
            None => {}
        }
        if let Some(repaired) = repaired {
            update.replace_messages = Some(repaired);
        }
        // Python's `_build_commands`: the reply first, then the updates of
        // `wrap_model_call` middleware, inner ones first; a `jump_to` among
        // them is the model step's own.
        let mut all = cleared;
        all.merge(update);
        for more in updates {
            all.merge(more);
        }
        let mut update = all;
        let own = written_jump(&update);
        write_jump(&mut update, own);
        match self.layout.after_model_call() {
            Some(next) => Ok(Command::update(update).then(next)),
            None => {
                let state = applied(state, &update)?;
                // The model step always writes its reply, so, as in Python,
                // the edge after it no longer sees the `jump_to` of the step
                // before (see `hook`).
                self.route(state, update, &context, own).await
            }
        }
    }

    /// What follows a model call once its `after_model` hooks ran, Python's
    /// edge out of the `loop_exit_node`: where `jump_to` points, else the
    /// tools for the calls of the reply that have no result yet, the model
    /// again when a hook answered them all, or the end.
    async fn route(
        &self,
        state: Arc<AgentState>,
        update: AgentUpdate,
        context: &Context,
        jump: Option<Jump>,
    ) -> Step {
        if !self.layout.tools {
            if !self.structured.has_tools() {
                // Python's plain edge to the end: no jumps.
                let ended = state.last_reply().map_or(Finish::Stopped, ended_by);
                if state.data.get(RESPONSE_KEY).is_some_and(|answer| !answer.is_null()) {
                    return Ok(self.end(update, Finish::Completed));
                }
                return Ok(self.end(update, ended));
            }
            // Python's `model_to_model` edge. A jump to the tools, which this
            // agent has no node for, would fail in Python (the edge cannot
            // lead there); it is ignored instead.
            match jump {
                Some(Jump::End) => return Ok(self.end(update, Finish::Stopped)),
                Some(Jump::Model) => {
                    return Ok(Command::update(update).then(self.layout.loop_entry()));
                }
                Some(Jump::Tools) | None => {}
            }
            if state.data.get(RESPONSE_KEY).is_some_and(|answer| !answer.is_null()) {
                return Ok(self.end(update, Finish::Completed));
            }
            return Ok(Command::update(update).then(self.layout.loop_entry()));
        }
        // Python's `model_to_tools` edge.
        if let Some(jump) = jump {
            return self.jump(jump, Kind::AfterModel, &state, update, context).await;
        }
        let Some(reply) = state.last_reply() else {
            return Ok(self.end(update, Finish::Stopped));
        };
        // As in Python, the calls of a reply run whatever its stop reason; a
        // reply cut at the token cap or declined without calls ends the run,
        // which `finish` reports. As in Python, only calls that could be
        // parsed count: a reply with nothing but invalid calls ends the run,
        // and those calls get their error result before the next model call
        // (`patch_invalid_tool_calls`).
        if reply.tool_calls().next().is_none() {
            let ended = ended_by(reply);
            return Ok(self.end(update, ended));
        }
        let sends = self.pending(&state, context).await?;
        if !sends.is_empty() {
            return Ok(Command::update(update).then(sends));
        }
        // A structured answer of this model call ends the run.
        if state.data.get(RESPONSE_KEY).is_some_and(|answer| !answer.is_null()) {
            return Ok(self.end(update, Finish::Completed));
        }
        // Every call has a result already: the model sees them next,
        // Python's "injection of artificial tool messages".
        Ok(Command::update(update).then(self.layout.loop_entry()))
    }

    /// Decides what happens to each call. Every call gets exactly one result,
    /// which providers require. Calls that need approval are decided here
    /// unless approval is through the agent's
    /// [`HumanInTheLoop`](super::middleware::HumanInTheLoop) middleware.
    async fn plan(&self, content: &[ContentBlock], _context: &Context) -> Result<Vec<ToolTask>> {
        let mut tasks = Vec::new();
        let mut waiting = Vec::new();
        for block in content {
            tasks.push(match block {
                ContentBlock::ToolCall(call) => {
                    let asks = self
                        .tools
                        .get(&call.name)
                        .is_some_and(|tool| tool.requires_approval(&call.args));
                    let sensitive = self.approval.gates()
                        && (self.approve_tools.contains_key(&call.name) || asks);
                    if sensitive {
                        waiting.push((tasks.len(), call));
                        // Stands unless a decision replaces it below.
                        ToolTask::Answer(Box::new(failure(&call.id, &call.name, "denied".into())))
                    } else {
                        ToolTask::Run { call: call.clone() }
                    }
                }
                // Answered before the next model call, as in Python; see
                // `patch_invalid_tool_calls`.
                _ => continue,
            });
        }
        if waiting.is_empty() {
            return Ok(tasks);
        }
        let calls: Vec<&ToolCall> = waiting.iter().map(|(_, call)| *call).collect();
        let decisions = self.approval.decide(&calls).await?;
        for ((index, call), decision) in waiting.into_iter().zip(decisions) {
            tasks[index] = carry_out(call, decision);
        }
        Ok(tasks)
    }

    async fn run_tool(&self, task: ToolTask, state: Arc<AgentState>, context: Context) -> Step {
        self.check_context(&context)?;
        let call = match task {
            ToolTask::Answer(message) => return Ok(answered(vec![(*message).into()]).into()),
            ToolTask::Nothing => return Ok(AgentUpdate::default().into()),
            ToolTask::Run { call } => call,
        };
        let (id, requested) = (call.id.clone(), call.name.clone());
        let executed = Executed::default();
        let next = NextTool { chain: &self.middleware, parts: self, executed: Some(&executed) };
        let span = tracing::info_span!("langchain.tool", tool = %requested, call_id = %id);
        let tool = self.tools.get(&requested).cloned();
        match &tool {
            Some(tool) => context.tool_started_with(&call, tool.tags(), tool.metadata()),
            None => context.tool_started(&call),
        }
        let events = context.clone();
        let started = call.clone();
        let request = ToolRequest { call, tool, state, context };
        let output = match next.run(request).instrument(span).await {
            Ok(output) => output,
            // As in Python, a tool's error ends the run unless middleware
            // handled it.
            Err(error) => {
                if !matches!(
                    error,
                    langchain_core::Error::Interrupted | langchain_core::Error::Handoff
                ) {
                    tracing::warn!(tool = %requested, call_id = %id, "tool call failed");
                    events.tool_failed(&started, &error);
                }
                return Err(error);
            }
        };
        // The result is named after the call that ran, which middleware may
        // have changed, as Python's `ToolNode` names it after its request.
        let name = executed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .unwrap_or(requested);
        if output.is_error {
            tracing::warn!(tool = %name, call_id = %id, "tool call failed");
        }
        let mut result = ToolMessage {
            is_error: output.is_error,
            artifact: output.artifact,
            additional_kwargs: output.additional_kwargs,
            ..ToolMessage::new(id, name.clone(), output.content)
        };
        if output.list_content || !output.content_blocks.is_empty() {
            result.set_blocks(output.content_blocks);
        }
        // As in Python, where `Command(goto=END)` from a node writes nothing
        // (`_control_branch`), the edge after the tools decides what follows.
        let mut update = output.update;
        // Only tools that exist are counted; other names are made up by the model.
        if self.tools.contains_key(&name) {
            *update.work.tool_calls.entry(name.clone()).or_default() += 1;
        }
        events.tool_ended(&result);
        update.messages.insert(0, result.into());
        update.finish = Some(Finish::Completed);
        Ok(update.into())
    }

    /// Runs the tool itself, as Python's `ToolNode` with its default
    /// `handle_tool_errors`: a call of an unknown tool and arguments that do
    /// not fit the tool's schema (Python's `ToolInvocationError`) are
    /// answered with an error message; every other error of the tool is
    /// returned and ends the run unless a middleware handles it.
    pub async fn execute(&self, request: ToolRequest) -> Result<ToolOutput> {
        let ToolRequest { call, tool, state, context } = request;
        let Some(tool) = tool else {
            // Python's `INVALID_TOOL_NAME_ERROR_TEMPLATE`.
            let known: Vec<&str> = self.tool_order.iter().map(String::as_str).collect();
            return Ok(ToolOutput::error(format!(
                "Error: {} is not a valid tool, try one of [{}].",
                call.name,
                known.join(", ")
            )));
        };
        let mut limits = self.tool_limits;
        if tool.unbounded() {
            limits.timeout = Duration::MAX;
        }
        let runtime = ToolRuntime { state, context, call_id: call.id };
        let mut output = match limits.guard(tool.call(call.args.clone(), runtime)).await {
            Ok(output) => output,
            Err(langchain_core::Error::InvalidInput(text))
                if text.starts_with(super::tool::SCHEMA_MISMATCH) =>
            {
                ToolOutput::error(super::tool::invocation_error(&call.name, &call.args, &text))
            }
            Err(error) => return Err(error),
        };
        if output.content_blocks.is_empty() {
            output.content = limits.truncate(output.content);
        } else {
            output.content_blocks = limits.truncate_blocks(output.content_blocks);
            output.content = langchain_core::messages::text_of(&output.content_blocks);
        }
        Ok(output)
    }
}

/// How a finished run ended, as its state shows: completed with a
/// structured answer, else as its last message, a model reply without
/// calls, ended it (see [`ended_by`]), else stopped.
pub(crate) fn finish_shown(state: &AgentState) -> Finish {
    if state.structured_response().is_some() {
        return Finish::Completed;
    }
    match state.messages.last() {
        Some(Message::Ai(reply)) if reply.tool_calls().next().is_none() => ended_by(reply),
        _ => Finish::Stopped,
    }
}

/// How a run ends after this reply when nothing else follows it.
fn ended_by(reply: &langchain_core::AiMessage) -> Finish {
    match reply.stop_reason {
        Some(StopReason::MaxTokens) => Finish::Truncated,
        Some(StopReason::Refusal) => Finish::Refused,
        _ => Finish::Completed,
    }
}

/// Python's `_patch_invalid_tool_calls`: each invalid call of a model reply
/// that has no result yet gets an error result right after the reply. `None`
/// when nothing needed repair.
fn patch_invalid_tool_calls(messages: &[Message]) -> Option<Vec<Message>> {
    let mut answered: std::collections::BTreeSet<String> = messages
        .iter()
        .filter_map(|message| match message {
            Message::Tool(result) => Some(result.tool_call_id.clone()),
            _ => None,
        })
        .collect();
    let mut patched = Vec::with_capacity(messages.len());
    let mut changed = false;
    for message in messages {
        patched.push(message.clone());
        let Message::Ai(reply) = message else { continue };
        for block in &reply.content {
            let ContentBlock::InvalidToolCall { id, name, .. } = block else { continue };
            // Python skips calls without an id.
            if id.is_empty() || answered.contains(id) {
                continue;
            }
            let name = if name.is_empty() { "unknown" } else { name.as_str() };
            let text = format!(
                "Tool call {name} with id {id} could not be executed - arguments were malformed \
                 or truncated."
            );
            patched.push(Message::Tool(failure(id, name, text)));
            answered.insert(id.clone());
            changed = true;
        }
    }
    changed.then_some(patched)
}

/// The update of a tools step that only answers: the run counts as
/// completed should it end right after the tools (see `finish`).
fn answered(messages: Vec<Message>) -> AgentUpdate {
    AgentUpdate { finish: Some(Finish::Completed), ..AgentUpdate::messages(messages) }
}

fn carry_out(call: &ToolCall, approval: Approval) -> ToolTask {
    match approval {
        Approval::Allow => ToolTask::Run { call: call.clone() },
        Approval::Deny(message) => {
            // Without a reason the model is told plainly not to try again.
            let message = if message.trim().is_empty() {
                concat!(
                    "the person reviewing this call rejected it, so it was not run. ",
                    "Do not retry it unless the user asks."
                )
                .to_owned()
            } else {
                message
            };
            ToolTask::Answer(Box::new(failure(&call.id, &call.name, format!("denied: {message}"))))
        }
    }
}

/// Identifiers and names of the calls in a reply.
fn unanswered(content: &[ContentBlock]) -> impl Iterator<Item = (&str, &str)> {
    content.iter().filter_map(|block| match block {
        ContentBlock::ToolCall(call) => Some((call.id.as_str(), call.name.as_str())),
        ContentBlock::InvalidToolCall { id, name, .. } => Some((id.as_str(), name.as_str())),
        _ => None,
    })
}

/// Results for the calls of the last reply a hook denied, with its reasons.
fn deny(state: &AgentState, reasons: &BTreeMap<String, String>) -> AgentUpdate {
    let answered = answered_calls(state);
    let content = state.last_reply().map_or(&[][..], |reply| &reply.content[..]);
    let messages = unanswered(content)
        .filter(|(id, _)| !answered.contains(id))
        .filter_map(|(id, name)| {
            let reason = reasons.get(id)?;
            Some(Message::Tool(failure(id, name, reason.clone())))
        })
        .collect();
    AgentUpdate::messages(messages)
}

fn failure(id: &str, name: &str, content: String) -> ToolMessage {
    ToolMessage { is_error: true, ..ToolMessage::new(id, name, content) }
}
