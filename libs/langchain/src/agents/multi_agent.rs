//! Several agents working on one conversation.
//!
//! - [`agent_as_tool`]: an agent another agent calls like a tool, on a fresh
//!   conversation; only its answer comes back.
//! - [`create_handoff_tool`]: a tool that hands the whole conversation to
//!   another agent of the same team.
//! - [`Supervisor`]: a lead agent hands work to workers, which hand back
//!   when done.
//! - [`Router`](super::Router): a classifier picks agents for the input, they run
//!   in parallel, and their answers are combined (module `router`).
//! - [`Swarm`]: agents hand over to each other; the next user message goes to
//!   the agent that was active last.
//!
//! A team is an [`Agent`] too: it runs, streams, pauses for approvals and
//! resumes like one, and can be part of another team. Each member is a node
//! that runs the member's own graph with the whole conversation through
//! [`Context::invoke`], so the team's checkpointer saves the members as well,
//! and a resumed run continues inside the member that paused. A handoff tool
//! ends its member at once with [`Context::to_parent`]. The active member is
//! kept in the data under `multi_agent`; see [`active_agent`].

use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use langchain_core::tools::ToolDefinition;
use langchain_core::{
    AiMessage, ChatModel, ContentBlock, Error, Message, Result, ToolCall, ToolMessage,
};
use langgraph::{CheckpointSaver, Command, CompileOptions, Context, END, START, StateGraph};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use super::{
    Agent, AgentBuilder, AgentLimits, AgentState, AgentTool, AgentUpdate, Counters, Finish,
    ToolOutput, ToolRuntime,
};

/// Data key of the team: the active member and the names of all members.
pub(crate) const KEY: &str = "multi_agent";
/// Node name of the lead agent of a [`Supervisor`].
const SUPERVISOR: &str = "supervisor";
const BACK: &str = "transfer_back_to_supervisor";
const DEFAULT_MAX_TURNS: u64 = 50;
const SUPERVISOR_PROMPT: &str = "You lead a team of agents. Hand each request to the agent best \
    suited for it with its transfer tool; it hands back to you when it is done. Answer the user \
    yourself once the work is done.";

/// The team member that ran last, or that the conversation was handed to.
pub fn active_agent(state: &AgentState) -> Option<&str> {
    state.data.get(KEY)?.get("active")?.as_str()
}

#[derive(Deserialize, JsonSchema)]
struct Request {
    /// The task, with everything needed to do it, and what to return.
    task: String,
}

struct AgentAsTool {
    definition: ToolDefinition,
    agent: Agent,
}

/// Makes an agent a tool of another agent.
///
/// Each call runs the agent on a new conversation that holds only the task
/// given by the model, and returns its final answer. It runs inside the
/// calling agent, so that agent's checkpointer saves it, questions it asks
/// pause the whole run, and its tokens count towards the caller's budget.
pub fn agent_as_tool(
    name: impl Into<String>,
    description: impl Into<String>,
    agent: Agent,
) -> Result<Arc<dyn AgentTool>> {
    let definition = ToolDefinition::of::<Request>(name, description)?;
    Ok(Arc::new(AgentAsTool { definition, agent }))
}

#[async_trait]
impl AgentTool for AgentAsTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// The agent has limits of its own.
    fn unbounded(&self) -> bool {
        true
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let request: Request = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let input = Agent::new_run(vec![Message::human(request.task)]);
        // Interrupts and handoffs are recorded in the context and pass on by
        // themselves; the error only ends this call.
        let state =
            runtime.context.invoke(self.agent.graph(), &self.definition.name, input).await?;
        let text = state.last_reply().map(|reply| reply.text()).unwrap_or_default();
        let output = match Some(state.finished()) {
            Some(Finish::Completed) => ToolOutput::from(text),
            reason => {
                let reason = reason.unwrap_or(Finish::Stopped);
                ToolOutput::error(format!("the agent did not finish ({reason:?}). {text}"))
            }
        };
        // Only tokens: the caller's turn limit is about its own model calls.
        let work = Counters { usage: state.run.usage, ..Counters::default() };
        Ok(output.with_update(AgentUpdate { work, ..AgentUpdate::default() }))
    }
}

#[derive(Deserialize, JsonSchema)]
struct NoArguments {}

struct HandoffTool {
    definition: ToolDefinition,
    target: String,
}

/// Creates `transfer_to_<agent_name>`, which hands the conversation to that
/// member of the team, for agents in a [`Swarm`] or workers of a
/// [`Supervisor`].
///
/// The calling agent stops at once and the target continues with the whole
/// conversation, which ends with the result "transferred to ...". Other tool
/// calls of the same reply are answered as cancelled. Outside a team, or for a
/// name that is not in it, the model gets an error message instead.
pub fn create_handoff_tool(
    agent_name: impl Into<String>,
    description: impl Into<String>,
) -> Result<Arc<dyn AgentTool>> {
    let target = agent_name.into();
    let definition =
        ToolDefinition::of::<NoArguments>(format!("transfer_to_{target}"), description)?;
    Ok(Arc::new(HandoffTool { definition, target }))
}

#[async_trait]
impl AgentTool for HandoffTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    async fn call(&self, _: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let target = self.target.as_str();
        let state = &runtime.state;
        // The team puts its names into the data of each member it runs.
        let Some(team) = state.data.get(KEY) else {
            return Ok(ToolOutput::error("handing over only works for agents in a team"));
        };
        let names: Vec<&str> = team
            .get("agents")
            .and_then(Value::as_array)
            .map(|names| names.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if !names.contains(&target) {
            let names = names.join(", ");
            return Ok(ToolOutput::error(format!(
                "there is no agent `{target}`; the team: {names}"
            )));
        }
        if team.get("active").and_then(Value::as_str) == Some(target) {
            return Ok(ToolOutput::error(format!("you are `{target}` already")));
        }
        let mut messages = state.messages.clone();
        // Providers reject calls without results; this member never sees the
        // results of the other tools of this turn.
        if let Some(reply) = state.last_reply() {
            messages.extend(answer_calls(reply, &runtime.call_id, target));
        }
        let mut data = state.data.clone();
        data.insert(KEY.into(), json!({ "active": target }));
        let mut work = state.run.clone();
        *work.tool_calls.entry(self.definition.name.clone()).or_default() += 1;
        let update =
            AgentUpdate { replace_messages: Some(messages), data, work, ..Default::default() };
        // Outside a nested graph this is an error message for the model.
        Err(runtime.context.to_parent(target, update))
    }
}

/// Results for all calls of the reply that made the handoff.
fn answer_calls(reply: &AiMessage, handoff: &str, target: &str) -> Vec<Message> {
    let calls = reply.content.iter().filter_map(|block| match block {
        ContentBlock::ToolCall(call) => Some((&call.id, &call.name)),
        ContentBlock::InvalidToolCall { id, name, .. } => Some((id, name)),
        _ => None,
    });
    calls
        .map(|(id, name)| {
            let mine = id == handoff;
            let content = if mine {
                format!("transferred to {target}")
            } else {
                format!("cancelled: the conversation was handed to {target}")
            };
            Message::Tool(ToolMessage {
                tool_call_id: id.clone(),
                name: name.clone(),
                content,
                content_blocks: Vec::new(),
                is_error: !mine,
                artifact: None,
                ..ToolMessage::default()
            })
        })
        .collect()
}

/// What a supervisor gets back from a worker.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OutputMode {
    /// Everything the worker added, including its tool calls.
    #[default]
    FullHistory,
    /// Only the worker's last reply.
    LastMessage,
}

/// What a member does when its agent finishes without handing over.
#[derive(Clone, Copy)]
enum Role {
    /// Ends the run.
    Lead,
    /// Hands back to the supervisor.
    Worker(OutputMode),
}

struct Member {
    name: String,
    agent: Agent,
    role: Role,
}

struct Team {
    names: Vec<String>,
    max_turns: u64,
}

type Node = Box<
    dyn Fn(Arc<AgentState>, Context) -> BoxFuture<'static, Result<Command<AgentUpdate>>>
        + Send
        + Sync,
>;

fn node(member: Member, team: &Arc<Team>) -> Node {
    let (member, team) = (Arc::new(member), Arc::clone(team));
    Box::new(move |state, context| {
        let (member, team) = (Arc::clone(&member), Arc::clone(&team));
        Box::pin(async move {
            let command = run_member(&member, &team, Arc::clone(&state), context).await?;
            Ok(super::nodes::finalize(command))
        })
    })
}

/// Runs a member on the whole conversation. Its graph is a fresh one each time
/// the member gets control, and continues where it stopped if this node runs
/// again after an interrupt.
async fn run_member(
    member: &Member,
    team: &Team,
    state: Arc<AgentState>,
    context: Context,
) -> Result<Command<AgentUpdate>> {
    // Members could hand over to each other forever.
    if state.run.model_calls >= team.max_turns {
        let update = AgentUpdate { finish: Some(Finish::TurnLimit), ..Default::default() };
        return Ok(Command::update(update).then(END));
    }
    let mut input = Agent::new_run(state.messages.clone());
    input.data = state.data.clone();
    input.data.insert(KEY.into(), json!({ "active": member.name, "agents": team.names }));
    // A handoff inside ends this node with the update of the handoff tool.
    let done = context.invoke(member.agent.graph(), &member.name, input).await?;

    let mut data = done.data.clone();
    data.insert(KEY.into(), json!({ "active": member.name }));
    let mut update = AgentUpdate { data, work: done.run.clone(), ..Default::default() };
    let added = done.messages.strip_prefix(state.messages.as_slice());
    match (member.role, added) {
        (Role::Worker(OutputMode::LastMessage), added) => {
            let last = added.unwrap_or_default().iter().rev().find(|m| matches!(m, Message::Ai(_)));
            update.messages.extend(last.cloned());
        }
        (_, Some(added)) => update.messages = added.to_vec(),
        // Middleware of the member rewrote earlier messages.
        (_, None) => update.replace_messages = Some(done.messages.clone()),
    }
    match member.role {
        Role::Lead => {
            update.finish = Some(done.finished());
            Ok(Command::update(update).then(END))
        }
        Role::Worker(_) => {
            update.messages.extend(hand_back(
                &member.name,
                Some(done.finished()),
                context.task_id(),
            ));
            Ok(Command::update(update).then(SUPERVISOR))
        }
    }
}

/// A call and its result that tell the supervisor it has control again,
/// which keeps the conversation valid for providers.
fn hand_back(worker: &str, finish: Option<Finish>, task_id: &str) -> [Message; 2] {
    let id = format!("back-{task_id}");
    let call =
        ToolCall { extras: Default::default(), id: id.clone(), name: BACK.into(), args: json!({}) };
    let reply = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
    let content = match finish {
        Some(Finish::Completed) => format!("{worker} finished and transferred back to supervisor"),
        reason => {
            let reason = reason.unwrap_or(Finish::Stopped);
            format!("{worker} stopped ({reason:?}) and transferred back to supervisor")
        }
    };
    let result = ToolMessage {
        tool_call_id: id,
        name: BACK.into(),
        content,
        content_blocks: Vec::new(),
        is_error: false,
        artifact: None,
        ..ToolMessage::default()
    };
    [Message::Ai(reply), Message::Tool(result)]
}

pub(super) fn unique(names: &[String]) -> Result<()> {
    let mut seen = BTreeSet::new();
    match names.iter().find(|name| !seen.insert(name.as_str())) {
        Some(name) => Err(Error::Config(format!("two agents are named `{name}`"))),
        None => Ok(()),
    }
}

pub(super) fn team_agent(
    graph: StateGraph<AgentState>,
    checkpointer: Option<Arc<dyn CheckpointSaver>>,
) -> Result<Agent> {
    let options = CompileOptions { checkpointer, ..CompileOptions::default() };
    let graph = graph.compile_with(options)?;
    Ok(Agent {
        graph,
        max_parallel_tools: AgentLimits::default().max_parallel_tools,
        state_schema: Arc::default(),
        name: None,
        // Not made by `create_agent`: none of its metadata.
        defaults: Arc::default(),
        debug: false,
        visibility: Arc::new(super::agent::Visibility::new(&super::StateSchema::default())),
    })
}

/// A lead agent that hands work to worker agents, which hand back when done.
///
/// The lead gets a `transfer_to_<name>` tool for each worker. A worker
/// continues the whole conversation, and when it finishes the lead continues
/// with what the worker added, see [`OutputMode`]. The run ends when the lead
/// answers without handing over.
#[must_use]
pub struct Supervisor {
    lead: AgentBuilder,
    workers: Vec<(String, String, Agent)>,
    output_mode: OutputMode,
    max_turns: u64,
    checkpointer: Option<Arc<dyn CheckpointSaver>>,
}

impl Supervisor {
    /// Creates a supervisor from a model and workers given by name,
    /// description, and agent. The description tells the lead when to use it.
    pub fn new<N, D>(
        model: Arc<dyn ChatModel>,
        workers: impl IntoIterator<Item = (N, D, Agent)>,
    ) -> Self
    where
        N: Into<String>,
        D: Into<String>,
    {
        Self::from_builder(Agent::builder(model).system(SUPERVISOR_PROMPT), workers)
    }

    /// Like [`new`](Self::new), with a lead that has its own prompt, tools,
    /// or middleware.
    pub fn from_builder<N, D>(
        lead: AgentBuilder,
        workers: impl IntoIterator<Item = (N, D, Agent)>,
    ) -> Self
    where
        N: Into<String>,
        D: Into<String>,
    {
        let workers = workers.into_iter().map(|(n, d, agent)| (n.into(), d.into(), agent));
        Self {
            lead,
            workers: workers.collect(),
            output_mode: OutputMode::default(),
            max_turns: DEFAULT_MAX_TURNS,
            checkpointer: None,
        }
    }

    /// Replaces the lead's system prompt.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.lead = self.lead.system(text);
        self
    }

    /// Sets what the lead gets back from workers.
    pub fn output_mode(mut self, mode: OutputMode) -> Self {
        self.output_mode = mode;
        self
    }

    /// Most model calls of all agents together per run; 50 by default.
    pub fn max_turns(mut self, max: u64) -> Self {
        self.max_turns = max;
        self
    }

    /// Saves conversations, including those of the workers.
    pub fn checkpointer(mut self, saver: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = Some(saver);
        self
    }

    /// Checks the settings and creates the team.
    pub fn build(self) -> Result<Agent> {
        let mut names = vec![SUPERVISOR.to_owned()];
        names.extend(self.workers.iter().map(|(name, _, _)| name.clone()));
        unique(&names)?;
        let team = Arc::new(Team { names, max_turns: self.max_turns });
        let mut lead = self.lead;
        for (name, description, _) in &self.workers {
            lead = lead.agent_tool(create_handoff_tool(name, description)?);
        }
        let lead = Member { name: SUPERVISOR.into(), agent: lead.build()?, role: Role::Lead };
        let mut graph =
            StateGraph::new().add_node(SUPERVISOR, node(lead, &team)).add_edge(START, SUPERVISOR);
        for (name, _, agent) in self.workers {
            let worker = Member { name: name.clone(), agent, role: Role::Worker(self.output_mode) };
            graph = graph.add_node(name, node(worker, &team));
        }
        team_agent(graph, self.checkpointer)
    }
}

/// Agents that hand the conversation to each other with
/// [`create_handoff_tool`] tools.
///
/// A run ends when the active agent answers. With a checkpointer, the next
/// user message goes to the agent that was active last.
#[must_use]
pub struct Swarm {
    agents: Vec<(String, Agent)>,
    default: Option<String>,
    max_turns: u64,
    checkpointer: Option<Arc<dyn CheckpointSaver>>,
}

impl Swarm {
    /// Creates a swarm from agents by name. The first one starts.
    pub fn new<N: Into<String>>(agents: impl IntoIterator<Item = (N, Agent)>) -> Self {
        Self {
            agents: agents.into_iter().map(|(name, agent)| (name.into(), agent)).collect(),
            default: None,
            max_turns: DEFAULT_MAX_TURNS,
            checkpointer: None,
        }
    }

    /// Starts with this agent instead of the first.
    pub fn default_agent(mut self, name: impl Into<String>) -> Self {
        self.default = Some(name.into());
        self
    }

    /// Most model calls of all agents together per run; 50 by default.
    pub fn max_turns(mut self, max: u64) -> Self {
        self.max_turns = max;
        self
    }

    /// Saves conversations, including the active agent.
    pub fn checkpointer(mut self, saver: Arc<dyn CheckpointSaver>) -> Self {
        self.checkpointer = Some(saver);
        self
    }

    /// Checks the settings and creates the team.
    pub fn build(self) -> Result<Agent> {
        let names: Vec<String> = self.agents.iter().map(|(name, _)| name.clone()).collect();
        unique(&names)?;
        let default = match self.default.or_else(|| names.first().cloned()) {
            Some(name) if names.contains(&name) => name,
            Some(name) => return Err(Error::Config(format!("there is no agent `{name}`"))),
            None => return Err(Error::Config("a swarm needs an agent".into())),
        };
        let team = Arc::new(Team { names: names.clone(), max_turns: self.max_turns });
        let known = names.clone();
        let route = move |state: &AgentState| match active_agent(state) {
            Some(name) if known.iter().any(|known| known == name) => name.to_owned(),
            _ => default.clone(),
        };
        let mut graph =
            StateGraph::new().add_conditional_edges(START, route, names.iter().map(String::as_str));
        for (name, agent) in self.agents {
            graph =
                graph.add_node(name.clone(), node(Member { name, agent, role: Role::Lead }, &team));
        }
        team_agent(graph, self.checkpointer)
    }
}
