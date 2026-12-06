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

const BEGIN: &str = "before_agent";
const BEFORE: &str = "before_model";
const MODEL: &str = "model";
const AFTER: &str = "after_model";
const TOOLS: &str = "tools";
const FINISH: &str = "after_agent";
/// Data key a tool sets to end the run after its step, Python's `jump_to`.
pub(crate) const JUMP_KEY: &str = "jump_to";

/// Names of the nodes of an agent, for interrupts before and after them.
pub(crate) const NODES: [&str; 6] = [BEGIN, BEFORE, MODEL, AFTER, TOOLS, FINISH];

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
    let parts = Arc::new(parts);
    macro_rules! step {
        ($method:ident) => {{
            let parts = Arc::clone(&parts);
            move |state: Arc<AgentState>, context: Context| {
                let parts = Arc::clone(&parts);
                async move { parts.$method(state, context).await }
            }
        }};
    }
    StateGraph::new()
        .add_node(BEGIN, step!(begin))
        .add_node(BEFORE, step!(before_model))
        .add_node(MODEL, step!(call_model))
        .add_node(AFTER, step!(after_model))
        .add_node(TOOLS, step!(run_tool))
        .add_node(FINISH, step!(finish))
        .add_edge(START, BEGIN)
        .add_edge(MODEL, AFTER)
        .add_edge(TOOLS, BEFORE)
        .compile_with(options)
}

/// Result of all hooks of one kind.
struct Hooked {
    state: Arc<AgentState>,
    update: AgentUpdate,
    jump: Option<Jump>,
    deny: BTreeMap<String, String>,
}

impl Hooked {
    fn new(state: Arc<AgentState>) -> Self {
        Self { state, update: AgentUpdate::default(), jump: None, deny: BTreeMap::new() }
    }

    /// Takes over a result; returns whether the remaining hooks are skipped.
    fn add(&mut self, hook: Hook) -> Result<bool> {
        if hook.update != AgentUpdate::default() {
            Arc::make_mut(&mut self.state).apply(hook.update.clone())?;
            self.update.merge(hook.update);
        }
        self.deny.extend(hook.deny);
        self.jump = hook.jump;
        Ok(self.jump.is_some())
    }
}

/// Calls a hook of all middleware in order. Each sees the changes of those
/// before it; a jump skips the rest.
macro_rules! hooks {
    ($middleware:expr, $method:ident, $state:expr, $context:expr) => {{
        let mut hooked = Hooked::new($state);
        for middleware in $middleware {
            let hook = middleware.$method(&hooked.state, &$context).await?;
            if hooked.add(hook)? {
                break;
            }
        }
        hooked
    }};
}

impl Parts {
    async fn begin(&self, state: Arc<AgentState>, context: Context) -> Step {
        if let (Some((expected, name)), Some(given)) = (self.context_schema, context.context_any())
            && (*given).type_id() != expected
        {
            return Err(langchain_core::Error::InvalidInput(format!(
                "the agent's run context has to be a `{name}`"
            )));
        }
        // A structured answer belongs to the run that gave it.
        let stale: Vec<&str> = [RESPONSE_KEY, RETRIES_KEY, JUMP_KEY]
            .into_iter()
            .filter(|key| state.data.get(*key).is_some_and(|value| !value.is_null()))
            .collect();
        let mut clear = AgentUpdate::default();
        for key in stale {
            clear.data.insert(key.to_owned(), Value::Null);
        }
        let state = if clear == AgentUpdate::default() {
            state
        } else {
            let mut fresh = Arc::unwrap_or_clone(state);
            fresh.apply(clear.clone())?;
            Arc::new(fresh)
        };
        let mut hooked = hooks!(&self.middleware, before_agent, state, context);
        clear.merge(hooked.update);
        hooked.update = clear;
        Ok(match hooked.jump {
            Some(Jump::End) => end(hooked.update, Finish::Stopped),
            _ => Command::update(hooked.update).then(BEFORE),
        })
    }

    async fn before_model(&self, state: Arc<AgentState>, context: Context) -> Step {
        // A tool asked to end the run, or every tool just run answers directly.
        if state.data.get(JUMP_KEY).is_some_and(|jump| !jump.is_null()) {
            let clear = AgentUpdate::default().set(JUMP_KEY, Value::Null)?;
            return Ok(end(clear, Finish::Completed));
        }
        if self.returned_directly(&state) {
            return Ok(end(AgentUpdate::default(), Finish::Completed));
        }
        let limit = if state.run.model_calls >= self.limits.max_turns as u64 {
            Some(Finish::TurnLimit)
        } else if self.limits.max_total_tokens.is_some_and(|max| state.run.usage.total() >= max) {
            Some(Finish::TokenLimit)
        } else {
            None
        };
        if let Some(reason) = limit {
            return Ok(end(AgentUpdate::default(), reason));
        }
        let hooked = hooks!(&self.middleware, before_model, state, context);
        Ok(match hooked.jump {
            Some(Jump::End) => end(hooked.update, Finish::Stopped),
            _ => Command::update(hooked.update).then(MODEL),
        })
    }

    /// Whether the last step ran tools and every one of them answers
    /// directly, LangChain's `return_direct`.
    fn returned_directly(&self, state: &AgentState) -> bool {
        if !matches!(state.messages.last(), Some(Message::Tool(_))) {
            return false;
        }
        let Some(reply) = state.last_reply() else {
            return false;
        };
        let mut tools = reply.tool_calls().filter_map(|call| self.tools.get(&call.name)).peekable();
        tools.peek().is_some() && tools.all(|tool| tool.return_direct())
    }

    async fn call_model(&self, state: Arc<AgentState>, context: Context) -> Step {
        let mut chat =
            ChatRequest::new(state.messages.clone()).with_tools(self.definitions.clone());
        if let Structured::Provider(schema) = &self.structured {
            chat.output_schema = Some(schema.clone());
        }
        let request = ModelRequest {
            model: Arc::clone(&self.model),
            system: self.system.clone(),
            chat,
            state,
            context,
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
        Ok(AgentUpdate { messages: vec![Message::Ai(reply)], work, ..Default::default() }.into())
    }

    async fn after_model(&self, state: Arc<AgentState>, context: Context) -> Step {
        let hooked = hooks!(self.middleware.iter().rev(), after_model, state, context);
        match hooked.jump {
            Some(Jump::End) => return Ok(end(hooked.update, Finish::Stopped)),
            Some(Jump::Model) => return Ok(Command::update(hooked.update).then(BEFORE)),
            None => {}
        }
        let Hooked { state, mut update, deny, .. } = hooked;
        let Some(reply) = state.last_reply() else {
            return Ok(end(update, Finish::Stopped));
        };
        // Calls in an unfinished or declined reply may be incomplete.
        match reply.stop_reason {
            Some(StopReason::MaxTokens) => return Ok(end(update, Finish::Truncated)),
            Some(StopReason::Refusal) => return Ok(end(update, Finish::Refused)),
            _ => {}
        }
        let mut content: Vec<ContentBlock> = reply.content.clone();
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
                        return Ok(end(update, Finish::Completed));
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
        let mut tasks = self.plan(&content, &deny, &context).await?;
        tasks.extend(refused.into_iter().map(ToolTask::Answer));
        if tasks.is_empty() {
            if let Structured::Provider(schema) = &self.structured
                && let Ok(value) = serde_json::from_str::<Value>(&reply.text())
            {
                update.merge(
                    AgentUpdate::default().with_data(RESPONSE_KEY, stored(&schema.name, value)),
                );
            }
            return Ok(end(update, Finish::Completed));
        }
        let sends: Vec<Goto> =
            tasks.into_iter().map(|task| Goto::send(TOOLS, task)).collect::<Result<_>>()?;
        Ok(Command::update(update).then(sends))
    }

    /// Decides what happens to each call. Every call gets exactly one result,
    /// which providers require.
    async fn plan(
        &self,
        content: &[ContentBlock],
        deny: &BTreeMap<String, String>,
        context: &Context,
    ) -> Result<Vec<ToolTask>> {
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
                    if let Some(reason) = deny.get(&call.id) {
                        ToolTask::Answer(failure(&call.id, &call.name, reason.clone()))
                    } else if let Some(allowed) = sensitive {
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
        let mut task = context.arg()?;
        if let ToolTask::Review { call, allowed } = task {
            task = carry_out(&call, approval::decide_one(&call, &allowed, &context)?);
        }
        let (call, note) = match task {
            ToolTask::Answer(message) => {
                return Ok(AgentUpdate::messages(vec![message.into()]).into());
            }
            ToolTask::Run { call, note } => (call, note),
            ToolTask::Review { call, .. } => {
                let message = failure(&call.id, &call.name, "denied".into());
                return Ok(AgentUpdate::messages(vec![message.into()]).into());
            }
        };
        let (id, name) = (call.id.clone(), call.name.clone());
        let next = NextTool { chain: &self.middleware, parts: self };
        let span = tracing::info_span!("langchain.tool", tool = %name, call_id = %id);
        context.tool_started(&call);
        let events = context.clone();
        let output = next.run(ToolRequest { call, state, context }).instrument(span).await?;
        if output.is_error {
            tracing::warn!(tool = %name, call_id = %id, "tool call failed");
        }
        let content = match note {
            Some(note) => format!("{note}\n{}", output.content),
            None => output.content,
        };
        let mut update = output.update;
        if output.goto == Some(Jump::End) {
            update = update.set(JUMP_KEY, "end")?;
        }
        // Only tools that exist are counted; other names are made up by the model.
        if self.tools.contains_key(&name) {
            *update.work.tool_calls.entry(name.clone()).or_default() += 1;
        }
        let result = ToolMessage {
            tool_call_id: id,
            name,
            content,
            is_error: output.is_error,
            artifact: output.artifact,
        };
        events.tool_ended(&result);
        update.messages.insert(0, result.into());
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
        output.content = limits.truncate(output.content);
        output
    }

    async fn finish(&self, state: Arc<AgentState>, context: Context) -> Step {
        let completed = state.finish == Some(Finish::Completed);
        let hooked = hooks!(self.middleware.iter().rev(), after_agent, state, context);
        // Only a completed run may go on; otherwise a limit could be ignored.
        let again = completed && hooked.jump == Some(Jump::Model);
        Ok(Command::update(hooked.update).then(if again { BEFORE } else { END }))
    }
}

fn end(mut update: AgentUpdate, reason: Finish) -> Command<AgentUpdate> {
    update.finish.get_or_insert(reason);
    Command::update(update).then(FINISH)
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

fn failure(id: &str, name: &str, content: String) -> ToolMessage {
    ToolMessage {
        tool_call_id: id.into(),
        name: name.into(),
        content,
        is_error: true,
        artifact: None,
    }
}
