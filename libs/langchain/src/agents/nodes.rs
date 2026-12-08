//! Steps of an agent.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::tools::{ToolDefinition, ToolLimits, visible_error};
use langchain_core::{
    ChatModel, ChatRequest, ContentBlock, Message, Result, StopReason, ToolCall, ToolMessage,
};
use langgraph::{Command, CompileOptions, Context, END, Goto, Graph, START, State, StateGraph};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tracing::Instrument;

use super::approval::{self, ApprovalMode, DecisionKind};
use super::middleware::{Hook, Jump, Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
use super::structured::{Judgement, RESPONSE_KEY, RETRIES_KEY, Structured, stored};
use super::{
    AgentLimits, AgentState, AgentTool, AgentUpdate, Counters, Decision, Finish, ToolOutput,
    ToolRuntime,
};

const MODEL: &str = "model";
const TOOLS: &str = "tools";
/// Data key a tool sets to end the run after its step, Python's `jump_to`.
pub(crate) const JUMP_KEY: &str = "jump_to";
/// Name of the node that asks people to approve tool calls, after Python's
/// `HumanInTheLoopMiddleware`, which does it there.
pub(crate) const APPROVAL: &str = "HumanInTheLoopMiddleware";

/// Which hook a middleware node runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    BeforeAgent,
    BeforeModel,
    AfterModel,
    AfterAgent,
}

impl Kind {
    fn suffix(self) -> &'static str {
        match self {
            Self::BeforeAgent => "before_agent",
            Self::BeforeModel => "before_model",
            Self::AfterModel => "after_model",
            Self::AfterAgent => "after_agent",
        }
    }
}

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
    /// `None` is the approval node, the outermost.
    after_model: Vec<Option<usize>>,
    after_agent: Vec<usize>,
    tools: bool,
}

impl Layout {
    /// Fails, as Python does, when two middleware share a name.
    pub fn new(
        middleware: &[Arc<dyn Middleware>],
        approval: &ApprovalMode,
        tools: bool,
    ) -> Result<Self> {
        let mut layout = Self { tools, ..Self::default() };
        if matches!(approval, ApprovalMode::Interrupt(_)) {
            layout.after_model.push(None);
        }
        let mut seen = std::collections::BTreeSet::new();
        if !layout.after_model.is_empty() {
            seen.insert(APPROVAL.to_owned());
        }
        for (index, middleware) in middleware.iter().enumerate() {
            let name = middleware.name();
            if !seen.insert(name.clone()) {
                return Err(langchain_core::Error::Config(format!(
                    "Please remove duplicate middleware instances: two are named `{name}`."
                )));
            }
            let hooks = middleware.hooks();
            if hooks.before_agent {
                layout.before_agent.push(index);
            }
            if hooks.before_model {
                layout.before_model.push(index);
            }
            if hooks.after_model {
                layout.after_model.push(Some(index));
            }
            if hooks.after_agent {
                layout.after_agent.push(index);
            }
            layout.names.push(name);
        }
        Ok(layout)
    }

    fn node(&self, kind: Kind, index: Option<usize>) -> String {
        let name = index.and_then(|index| self.names.get(index)).map_or(APPROVAL, String::as_str);
        format!("{name}.{}", kind.suffix())
    }

    /// Every node, for interrupts before and after them.
    pub fn nodes(&self) -> Vec<String> {
        let mut nodes: Vec<String> = Vec::new();
        nodes.extend(self.before_agent.iter().map(|i| self.node(Kind::BeforeAgent, Some(*i))));
        nodes.extend(self.before_model.iter().map(|i| self.node(Kind::BeforeModel, Some(*i))));
        nodes.push(MODEL.to_owned());
        nodes.extend(self.after_model.iter().rev().map(|i| self.node(Kind::AfterModel, *i)));
        if self.tools {
            nodes.push(TOOLS.to_owned());
        }
        nodes.extend(self.after_agent.iter().rev().map(|i| self.node(Kind::AfterAgent, Some(*i))));
        nodes
    }

    /// Where a run starts: the first `before_agent`, `before_model`, or the model.
    fn entry(&self) -> String {
        match (self.before_agent.first(), self.before_model.first()) {
            (Some(first), _) => self.node(Kind::BeforeAgent, Some(*first)),
            (None, Some(first)) => self.node(Kind::BeforeModel, Some(*first)),
            (None, None) => MODEL.to_owned(),
        }
    }

    /// Where each turn starts, Python's `loop_entry_node`; also where a jump
    /// to the model goes.
    fn loop_entry(&self) -> String {
        match self.before_model.first() {
            Some(first) => self.node(Kind::BeforeModel, Some(*first)),
            None => MODEL.to_owned(),
        }
    }

    /// Where a run ends, Python's `exit_node`: the `after_agent` of the last
    /// middleware that has one, which runs first, or the end.
    fn exit(&self) -> String {
        match self.after_agent.last() {
            Some(last) => self.node(Kind::AfterAgent, Some(*last)),
            None => END.to_owned(),
        }
    }

    /// The node after a hook node unless the hook jumps: the next one with
    /// the same hook (`after_*` hooks run in reverse), then the next step.
    fn after(&self, kind: Kind, position: usize) -> String {
        match kind {
            Kind::BeforeAgent => match self.before_agent.get(position + 1) {
                Some(next) => self.node(kind, Some(*next)),
                None => self.loop_entry(),
            },
            Kind::BeforeModel => match self.before_model.get(position + 1) {
                Some(next) => self.node(kind, Some(*next)),
                None => MODEL.to_owned(),
            },
            // The first one, which runs last, routes itself.
            Kind::AfterModel => match position.checked_sub(1) {
                Some(next) => self.node(kind, self.after_model[next]),
                None => MODEL.to_owned(),
            },
            Kind::AfterAgent => match position.checked_sub(1) {
                Some(next) => self.node(kind, Some(self.after_agent[next])),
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
    pub system: Vec<String>,
    pub tools: BTreeMap<String, Arc<dyn AgentTool>>,
    pub definitions: Vec<ToolDefinition>,
    pub tool_limits: ToolLimits,
    pub middleware: Vec<Arc<dyn Middleware>>,
    pub approval: ApprovalMode,
    /// Tools that always need approval, whatever they say themselves.
    pub approve_tools: BTreeMap<String, Vec<DecisionKind>>,
    pub limits: AgentLimits,
    pub structured: Structured,
    /// Tools that give the structured answer, if the strategy uses tools.
    pub response_tools: Vec<ToolDefinition>,
    /// The declared type of the run's context, with its name.
    pub context_schema: Option<(std::any::TypeId, &'static str)>,
    /// The agent's name, set on every reply of the model.
    pub name: Option<String>,
    /// The nodes.
    pub layout: Layout,
}

/// Argument of one run of the tools node.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum ToolTask {
    /// Checked and approved.
    Run {
        call: ToolCall,
        /// Told to the model together with the result.
        note: Option<String>,
    },
    /// To be approved first, through a per-call interrupt.
    Review { call: ToolCall, allowed: Vec<DecisionKind> },
    /// Not to be run.
    Answer(ToolMessage),
}

type Step = Result<Command<AgentUpdate>>;

pub(super) fn build(parts: Parts, options: CompileOptions) -> Result<Graph<AgentState>> {
    let direct: BTreeMap<String, bool> =
        parts.tools.iter().map(|(name, tool)| (name.clone(), tool.return_direct())).collect();
    let layout = parts.layout.clone();
    let parts = Arc::new(parts);
    let mut graph = StateGraph::new();
    let hooks = [
        (Kind::BeforeAgent, layout.before_agent.iter().copied().map(Some).collect::<Vec<_>>()),
        (Kind::BeforeModel, layout.before_model.iter().copied().map(Some).collect()),
        (Kind::AfterModel, layout.after_model.clone()),
        (Kind::AfterAgent, layout.after_agent.iter().copied().map(Some).collect()),
    ];
    for (kind, slots) in hooks {
        for (position, index) in slots.into_iter().enumerate() {
            let parts = Arc::clone(&parts);
            graph = graph.add_node(
                layout.node(kind, index),
                move |state: Arc<AgentState>, context: Context| {
                    let parts = Arc::clone(&parts);
                    async move { parts.hook(kind, position, index, state, context).await }
                },
            );
        }
    }
    let model = Arc::clone(&parts);
    graph = graph
        .add_node(MODEL, move |state: Arc<AgentState>, context: Context| {
            let parts = Arc::clone(&model);
            async move { parts.call_model(state, context).await }
        })
        .add_edge(START, &layout.entry());
    if layout.tools {
        let tools = Arc::clone(&parts);
        let (loop_entry, exit) = (layout.loop_entry(), layout.exit());
        let destinations = [loop_entry.clone(), exit.clone()];
        let destinations = destinations.iter().map(String::as_str);
        graph = graph
            .add_node(TOOLS, move |state: Arc<AgentState>, context: Context| {
                let parts = Arc::clone(&tools);
                async move { parts.run_tool(state, context).await }
            })
            // Like LangChain's edge after the tools: the run ends there when a
            // tool asked for it or every tool just run answers directly, and
            // otherwise goes back to the model.
            .add_conditional_edges(
                TOOLS,
                move |state: &AgentState| {
                    if tools_end_run(state, &direct) { exit.clone() } else { loop_entry.clone() }
                },
                destinations,
            );
    }
    graph.compile_with(options)
}

/// Whether the run ends after the tools step: a tool asked to end it, or
/// every call of the last reply that was answered by a known tool went to a
/// tool that answers directly (`return_direct`).
fn tools_end_run(state: &AgentState, direct: &BTreeMap<String, bool>) -> bool {
    if state.data.get(JUMP_KEY).is_some_and(|jump| !jump.is_null()) {
        return true;
    }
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
    executed.peek().is_some() && executed.all(|direct| *direct)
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
        if state.run.model_calls >= self.limits.max_turns as u64 {
            Some(Finish::TurnLimit)
        } else if self.limits.max_total_tokens.is_some_and(|max| state.run.usage.total() >= max) {
            Some(Finish::TokenLimit)
        } else {
            None
        }
    }

    /// The node of one hook of one middleware (`None`: the approval node,
    /// which has no hook of its own), Python's `"{name}.{hook}"` nodes.
    async fn hook(
        &self,
        kind: Kind,
        position: usize,
        index: Option<usize>,
        state: Arc<AgentState>,
        context: Context,
    ) -> Step {
        self.check_context(&context)?;
        let node = self.layout.node(kind, index);
        if kind == Kind::BeforeModel
            && position == 0
            && let Some(reason) = self.limit(&state)
        {
            return Ok(self.end(AgentUpdate::default(), reason));
        }
        let mut update = AgentUpdate::default();
        // A tool's request to end the run is used up where the run ends.
        if kind == Kind::AfterAgent
            && node == self.layout.exit()
            && state.data.get(JUMP_KEY).is_some_and(|jump| !jump.is_null())
        {
            update = update.set(JUMP_KEY, Value::Null)?;
        }
        let state = applied(state, &update)?;
        let hook = match index.and_then(|index| self.middleware.get(index)) {
            None => Hook::default(),
            Some(middleware) => match kind {
                Kind::BeforeAgent => middleware.before_agent(&state, &context).await?,
                Kind::BeforeModel => middleware.before_model(&state, &context).await?,
                Kind::AfterModel => middleware.after_model(&state, &context).await?,
                Kind::AfterAgent => middleware.after_agent(&state, &context).await?,
            },
        };
        update.merge(hook.update.clone());
        let mut state = applied(state, &hook.update)?;
        if !hook.deny.is_empty() {
            // Calls a hook denies are answered right away, like the rejections
            // of Python's `HumanInTheLoopMiddleware`.
            let denied = deny(&state, &hook.deny);
            state = applied(state, &denied)?;
            update.merge(denied);
        }
        match hook.jump {
            // Python's `jump_to="end"`; from `after_agent`, the end itself.
            Some(Jump::End) if kind == Kind::AfterAgent => Ok(Command::update(update).then(END)),
            Some(Jump::End) => Ok(self.end(update, Finish::Stopped)),
            Some(Jump::Model) => Ok(Command::update(update).then(self.layout.loop_entry())),
            // The last hook after the model, Python's `loop_exit_node`.
            None if kind == Kind::AfterModel && position == 0 => {
                self.route(state, update, &context).await
            }
            None => Ok(Command::update(update).then(self.layout.after(kind, position))),
        }
    }

    async fn call_model(&self, state: Arc<AgentState>, context: Context) -> Step {
        self.check_context(&context)?;
        if self.layout.before_model.is_empty()
            && let Some(reason) = self.limit(&state)
        {
            return Ok(self.end(AgentUpdate::default(), reason));
        }
        let extras = self
            .tools
            .iter()
            .filter_map(|(name, tool)| Some((name.clone(), tool.extras()?.clone())))
            .collect();
        let mut chat = ChatRequest::new(state.messages.clone())
            .with_tools(self.definitions.clone())
            .with_tool_extras(extras);
        if let Structured::Provider(schema) = &self.structured {
            chat.output_schema = Some(schema.clone());
        }
        let request = ModelRequest {
            model: Arc::clone(&self.model),
            system: self.system.clone(),
            chat,
            state: Arc::clone(&state),
            context: context.clone(),
        };
        let span = tracing::info_span!(
            "langchain.model",
            provider = %self.model.provider(),
            model = %self.model.model_name(),
        );
        let name = self.name.as_deref();
        let reply = NextModel { chain: &self.middleware, respond: &self.response_tools, name }
            .run(request)
            .instrument(span)
            .await?;
        let usage = reply.usage.unwrap_or_default();
        // Counts only: messages may hold personal data.
        tracing::info!(
            provider = %self.model.provider(),
            input_tokens = usage.input_tokens,
            output_tokens = usage.output_tokens,
            tool_calls = reply.tool_calls().count(),
            "model replied"
        );
        let work = Counters { model_calls: 1, usage, ..Counters::default() };
        let update = AgentUpdate { messages: vec![Message::Ai(reply)], work, ..Default::default() };
        match self.layout.after_model_call() {
            Some(next) => Ok(Command::update(update).then(next)),
            None => {
                let state = applied(state, &update)?;
                self.route(state, update, &context).await
            }
        }
    }

    /// What follows a model call once its `after_model` hooks ran, Python's
    /// edge out of the `loop_exit_node`: the tools for the calls of the reply
    /// that have no result yet, the model again when a hook answered them
    /// all, or the end.
    async fn route(
        &self,
        state: Arc<AgentState>,
        mut update: AgentUpdate,
        context: &Context,
    ) -> Step {
        let Some(reply) = state.last_reply() else {
            return Ok(self.end(update, Finish::Stopped));
        };
        // Calls in an unfinished or declined reply may be incomplete.
        match reply.stop_reason {
            Some(StopReason::MaxTokens) => return Ok(self.end(update, Finish::Truncated)),
            Some(StopReason::Refusal) => return Ok(self.end(update, Finish::Refused)),
            _ => {}
        }
        let answered = answered_calls(&state);
        let had_calls = reply.content.iter().any(|block| {
            matches!(block, ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. })
        });
        let mut content: Vec<ContentBlock> = reply
            .content
            .iter()
            .filter(|block| match block {
                ContentBlock::ToolCall(call) => !answered.contains(call.id.as_str()),
                ContentBlock::InvalidToolCall { id, .. } => !answered.contains(id.as_str()),
                _ => true,
            })
            .cloned()
            .collect();
        let mut refused = Vec::new();
        if let Structured::Tool(strategy) = &self.structured {
            let (answers, rest): (Vec<ContentBlock>, Vec<ContentBlock>) =
                content.into_iter().partition(
                    |block| matches!(block, ContentBlock::ToolCall(call) if strategy.offers(&call.name)),
                );
            content = rest;
            let calls: Vec<&ToolCall> = answers
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolCall(call) => Some(call),
                    _ => None,
                })
                .collect();
            if !calls.is_empty() {
                let retries = state.data.get(RETRIES_KEY).and_then(Value::as_u64).unwrap_or(0);
                match strategy.judge(&calls, retries)? {
                    Judgement::Accepted { name, value, message } => {
                        let mut messages = vec![Message::Tool(*message)];
                        messages.extend(unanswered(&content).map(|(id, name)| {
                            let text = "not run: the run ended with the structured answer";
                            Message::Tool(failure(id, name, text.into()))
                        }));
                        let answer = AgentUpdate::messages(messages)
                            .with_data(RESPONSE_KEY, stored(&name, value));
                        update.merge(answer);
                        return Ok(self.end(update, Finish::Completed));
                    }
                    Judgement::Refused(messages) => {
                        update.merge(
                            AgentUpdate::default().with_data(RETRIES_KEY, (retries + 1).into()),
                        );
                        refused = messages;
                    }
                }
            }
        }
        // Without tools there is nothing to run the calls, as in Python,
        // where the model's node then leads to the end.
        let mut tasks =
            if self.layout.tools { self.plan(&content, context).await? } else { Vec::new() };
        if !self.layout.tools && !refused.is_empty() {
            update.merge(AgentUpdate::messages(refused.into_iter().map(Message::Tool).collect()));
            return Ok(Command::update(update).then(self.layout.loop_entry()));
        }
        tasks.extend(refused.into_iter().map(ToolTask::Answer));
        if tasks.is_empty() {
            // Every call has a result already: the model sees them next,
            // Python's "injection of artificial tool messages".
            if self.layout.tools && had_calls {
                return Ok(Command::update(update).then(self.layout.loop_entry()));
            }
            if let Structured::Provider(schema) = &self.structured
                && let Ok(value) = serde_json::from_str::<Value>(&reply.text())
            {
                update.merge(
                    AgentUpdate::default().with_data(RESPONSE_KEY, stored(&schema.name, value)),
                );
            }
            return Ok(self.end(update, Finish::Completed));
        }
        let sends: Vec<Goto> =
            tasks.into_iter().map(|task| Goto::send(TOOLS, task)).collect::<Result<_>>()?;
        Ok(Command::update(update).then(sends))
    }

    /// Decides what happens to each call. Every call gets exactly one result,
    /// which providers require.
    async fn plan(&self, content: &[ContentBlock], context: &Context) -> Result<Vec<ToolTask>> {
        let mut tasks = Vec::new();
        let mut waiting = Vec::new();
        for block in content {
            tasks.push(match block {
                ContentBlock::ToolCall(call) => {
                    let asks = self
                        .tools
                        .get(&call.name)
                        .is_some_and(|tool| tool.requires_approval(&call.args));
                    let sensitive = match self.approve_tools.get(&call.name) {
                        Some(allowed) => Some(allowed.clone()),
                        None => asks.then(DecisionKind::all),
                    };
                    if let Some(allowed) = sensitive {
                        waiting.push((tasks.len(), call, allowed));
                        // Stands unless a decision replaces it below.
                        ToolTask::Answer(failure(&call.id, &call.name, "denied".into()))
                    } else {
                        ToolTask::Run { call: call.clone(), note: None }
                    }
                }
                ContentBlock::InvalidToolCall { id, name, error, .. } => {
                    let text = format!("the arguments were not valid JSON: {error}");
                    ToolTask::Answer(failure(id, name, text))
                }
                _ => continue,
            });
        }
        let calls: Vec<(&ToolCall, Vec<DecisionKind>)> =
            waiting.iter().map(|(_, call, allowed)| (*call, allowed.clone())).collect();
        if self.approval.per_call() {
            // Asked when each call is about to run, see `run_tool`.
            for (index, call, allowed) in waiting {
                tasks[index] = ToolTask::Review { call: call.clone(), allowed };
            }
            return Ok(tasks);
        }
        let decisions = self.approval.decide(&calls, context).await?;
        for ((index, call, _), decision) in waiting.into_iter().zip(decisions) {
            tasks[index] = carry_out(call, decision);
        }
        Ok(tasks)
    }

    async fn run_tool(&self, state: Arc<AgentState>, context: Context) -> Step {
        self.check_context(&context)?;
        let mut task = context.arg()?;
        if let ToolTask::Review { call, allowed } = task {
            task = carry_out(&call, approval::decide_one(&call, &allowed, &context)?);
        }
        let (call, note) = match task {
            ToolTask::Answer(message) => return Ok(answered(vec![message.into()]).into()),
            ToolTask::Run { call, note } => (call, note),
            ToolTask::Review { call, .. } => {
                let message = failure(&call.id, &call.name, "denied".into());
                return Ok(answered(vec![message.into()]).into());
            }
        };
        let (id, name) = (call.id.clone(), call.name.clone());
        let next = NextTool { chain: &self.middleware, parts: self };
        let span = tracing::info_span!("langchain.tool", tool = %name, call_id = %id);
        match self.tools.get(&name) {
            Some(tool) => context.tool_started_with(&call, tool.tags(), tool.metadata()),
            None => context.tool_started(&call),
        }
        let events = context.clone();
        let output = next.run(ToolRequest { call, state, context }).instrument(span).await?;
        if output.is_error {
            tracing::warn!(tool = %name, call_id = %id, "tool call failed");
        }
        let mut result = ToolMessage {
            is_error: output.is_error,
            artifact: output.artifact,
            ..ToolMessage::new(id, name.clone(), output.content)
        };
        if !output.content_blocks.is_empty() {
            result.set_blocks(output.content_blocks);
        }
        if let Some(note) = note {
            if result.is_multimodal() {
                let mut blocks = vec![ContentBlock::text(format!("{note}\n"))];
                blocks.append(&mut result.content_blocks);
                result.set_blocks(blocks);
            } else {
                result.content = format!("{note}\n{}", result.content);
            }
        }
        let mut update = output.update;
        if output.goto == Some(Jump::End) {
            update = update.set(JUMP_KEY, "end")?;
        }
        // Only tools that exist are counted; other names are made up by the model.
        if self.tools.contains_key(&name) {
            *update.work.tool_calls.entry(name.clone()).or_default() += 1;
        }
        events.tool_ended(&result);
        update.messages.insert(0, result.into());
        update.finish = Some(Finish::Completed);
        Ok(update.into())
    }

    /// Runs the tool itself. Every failure becomes a message for the model.
    pub async fn execute(&self, request: ToolRequest) -> ToolOutput {
        let ToolRequest { call, state, context } = request;
        let Some(tool) = self.tools.get(&call.name) else {
            return ToolOutput::error("unknown tool");
        };
        let mut limits = self.tool_limits;
        if tool.unbounded() {
            limits.timeout = Duration::MAX;
        }
        let runtime = ToolRuntime { state, context, call_id: call.id };
        let mut output = match limits.guard(tool.call(call.args, runtime)).await {
            Ok(output) => output,
            Err(error) => {
                let retryable = error.is_retryable();
                ToolOutput { retryable, ..ToolOutput::error(visible_error(error)) }
            }
        };
        if output.content_blocks.is_empty() {
            output.content = limits.truncate(output.content);
        } else {
            output.content_blocks = limits.truncate_blocks(output.content_blocks);
            output.content = langchain_core::messages::text_of(&output.content_blocks);
        }
        output
    }
}

/// The update of a tools step that only answers: the run counts as
/// completed should it end right after the tools (see `finish`).
fn answered(messages: Vec<Message>) -> AgentUpdate {
    AgentUpdate { finish: Some(Finish::Completed), ..AgentUpdate::messages(messages) }
}

fn carry_out(call: &ToolCall, decision: Decision) -> ToolTask {
    match decision {
        Decision::Approve => ToolTask::Run { call: call.clone(), note: None },
        Decision::Edit { args } => ToolTask::Run {
            // The reply itself stays as it was; providers may check its integrity.
            note: Some(format!("[a person changed the arguments to {args}]")),
            call: ToolCall { args, ..call.clone() },
        },
        Decision::Reject { message } => {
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
            ToolTask::Answer(failure(&call.id, &call.name, format!("denied: {message}")))
        }
        Decision::Respond { message } => ToolTask::Answer(ToolMessage {
            is_error: false,
            ..failure(&call.id, &call.name, message)
        }),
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
