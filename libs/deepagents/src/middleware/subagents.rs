//! Handing work to other agents.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel};
use langchain::agents::{
    Agent, AgentState, AgentTool, AgentUpdate, Counters, DecisionKind, Finish, ToolOutput,
    ToolRuntime,
};
use langchain::tools::ToolDefinition;
use langchain::utils::OutputSchema;
use langchain::{AiMessage, ChatModel, Error, Message, Result};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Permissions;
use crate::backends::FILES;

const PROMPT: &str = "Use `task` to hand a self-contained piece of work to a subagent. It starts \
    with an empty conversation and only its final answer comes back, so put everything it needs \
    into the description and say what to return. Start independent tasks at the same time. Do \
    small things yourself.";

/// An agent that the main agent can hand work to.
///
/// What is not set is taken from the main agent, except the prompt, middleware,
/// and skills. Subagents cannot have subagents.
#[derive(Clone)]
pub struct SubAgent {
    pub(crate) name: String,
    pub(crate) description: String,
    pub(crate) system: String,
    pub(crate) model: Option<Arc<dyn ChatModel>>,
    pub(crate) tools: Option<Vec<Arc<dyn AgentTool>>>,
    pub(crate) permissions: Option<Permissions>,
    pub(crate) middleware: Vec<Arc<dyn Middleware>>,
    pub(crate) skills: Vec<String>,
    pub(crate) output_schema: Option<OutputSchema>,
    pub(crate) fork: bool,
    pub(crate) approve: Option<crate::agent::Approvals>,
}

impl SubAgent {
    /// Creates a subagent. The description tells the main agent when to use it.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        system: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            system: system.into(),
            model: None,
            tools: None,
            permissions: None,
            middleware: Vec::new(),
            skills: Vec::new(),
            output_schema: None,
            fork: false,
            approve: None,
        }
    }

    /// Uses another model.
    #[must_use]
    pub fn with_model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.model = Some(model);
        self
    }

    /// Replaces your own tools; the file tools stay.
    #[must_use]
    pub fn with_tools(mut self, tools: Vec<Arc<dyn AgentTool>>) -> Self {
        self.tools = Some(tools);
        self
    }

    /// Replaces the file permissions completely.
    #[must_use]
    pub fn with_permissions(mut self, permissions: Permissions) -> Self {
        self.permissions = Some(permissions);
        self
    }

    /// Adds middleware.
    #[must_use]
    pub fn with_middleware(mut self, middleware: Arc<dyn Middleware>) -> Self {
        self.middleware.push(middleware);
        self
    }

    /// Adds directories with skills.
    #[must_use]
    pub fn with_skills<'a>(mut self, dirs: impl IntoIterator<Item = &'a str>) -> Self {
        self.skills.extend(dirs.into_iter().map(str::to_owned));
        self
    }

    /// Starts it with a copy of the main conversation instead of an empty one,
    /// so the description can be short. It costs the tokens of that copy, and
    /// the subagent sees everything the main agent saw.
    #[must_use]
    pub fn with_fork(mut self) -> Self {
        self.fork = true;
        self
    }

    /// Replaces the main agent's approval settings for this subagent: only these
    /// tools need approval, with these decisions. An empty list turns approval
    /// off, except for tools that always ask, such as `execute`.
    #[must_use]
    pub fn with_approvals<'a>(
        mut self,
        tools: impl IntoIterator<Item = (&'a str, &'a [DecisionKind])>,
    ) -> Self {
        let approvals =
            tools.into_iter().map(|(name, allowed)| (name.to_owned(), allowed.to_vec()));
        self.approve = Some(approvals.collect());
        self
    }

    /// Makes it answer with JSON of this form.
    #[must_use]
    pub fn with_output_schema(mut self, schema: OutputSchema) -> Self {
        self.output_schema = Some(schema);
        self
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Task {
    /// Name of the subagent.
    subagent_type: String,
    /// Everything it needs to know, and what to return.
    description: String,
}

struct TaskTool {
    definition: ToolDefinition,
    agents: BTreeMap<String, Agent>,
    forks: BTreeSet<String>,
}

/// Gives an agent the `task` tool.
#[derive(Clone)]
pub struct SubAgents(Arc<TaskTool>);

impl SubAgents {
    /// Creates the middleware from name, description, and agent.
    ///
    /// The agents run inside the main one, so its checkpointer also saves them and
    /// questions they ask pause the whole run.
    pub fn new(agents: impl IntoIterator<Item = (String, String, Agent)>) -> Result<Self> {
        let mut text = String::from("Hands a task to a subagent:");
        let mut all = BTreeMap::new();
        for (name, description, agent) in agents {
            let _ = write!(text, "\n- {name}: {description}");
            if all.insert(name.clone(), agent).is_some() {
                return Err(Error::Config(format!("two subagents are named `{name}`")));
            }
        }
        let definition = ToolDefinition::of::<Task>("task", text)?;
        Ok(Self(Arc::new(TaskTool { definition, agents: all, forks: BTreeSet::new() })))
    }

    /// Starts these subagents with a copy of the main conversation; see
    /// [`SubAgent::with_fork`].
    #[must_use]
    pub fn with_forks<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.forks.extend(names.into_iter().map(str::to_owned));
        }
        self
    }
}

#[async_trait]
impl Middleware for SubAgents {
    fn name(&self) -> String {
        "SubAgentMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.0.clone()])
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        request.system.push(PROMPT.into());
        next.run(request).await
    }
}

#[async_trait]
impl AgentTool for TaskTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    /// Subagents have their own limits.
    fn unbounded(&self) -> bool {
        true
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        let task: Task = serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))?;
        let agent = self.agents.get(&task.subagent_type).ok_or_else(|| {
            let names: Vec<_> = self.agents.keys().map(String::as_str).collect();
            Error::Tool(format!("unknown subagent; available: {}", names.join(", ")))
        })?;
        let mut messages = Vec::new();
        if self.forks.contains(&task.subagent_type) {
            messages = forked(&runtime.state.messages);
        }
        messages.push(Message::human(task.description));
        let mut input = Agent::new_run(messages);
        if let Some(files) = runtime.state.data.get(FILES) {
            input = input.with_data(FILES, files.clone());
        }
        let state = runtime.context.invoke(agent.graph(), "task", input).await?;

        let mut update = changed_files(&runtime.state, &state);
        // Counts towards the main agent's token budget.
        update.work = Counters { usage: state.run.usage, ..Counters::default() };
        let text = state.last_reply().map(|reply| reply.text()).unwrap_or_default();
        let output = match state.finish {
            Some(Finish::Completed) => ToolOutput::from(text),
            reason => {
                let reason = reason.unwrap_or(Finish::Stopped);
                ToolOutput::error(format!("the subagent did not finish ({reason:?}). {text}"))
            }
        };
        Ok(output.with_update(update))
    }
}

/// The conversation before the reply that asked for the subagent, whose tool
/// calls have no results yet and would be refused by providers.
fn forked(messages: &[Message]) -> Vec<Message> {
    let end = messages.iter().rposition(|message| matches!(message, Message::Ai(_)));
    messages[..end.unwrap_or(messages.len())].to_vec()
}

/// What a subagent changed in the files of the conversation.
fn changed_files(before: &AgentState, after: &AgentState) -> AgentUpdate {
    let changes = file_changes(before, after);
    if changes.is_empty() {
        return AgentUpdate::default();
    }
    AgentUpdate::default().with_data(FILES, Value::Object(changes))
}

/// Changed files with their new content, and removed ones as `null`.
pub(crate) fn file_changes(before: &AgentState, after: &AgentState) -> Map<String, Value> {
    let empty = Map::new();
    let files = |state: &AgentState| state.data.get(FILES).and_then(Value::as_object).cloned();
    let (before, after) = (files(before), files(after));
    let (before, after) = (before.as_ref().unwrap_or(&empty), after.as_ref().unwrap_or(&empty));
    let removed = before.keys().filter(|path| !after.contains_key(*path));
    after
        .iter()
        .filter(|(path, content)| before.get(*path) != Some(content))
        .map(|(path, content)| (path.clone(), content.clone()))
        .chain(removed.map(|path| (path.clone(), Value::Null)))
        .collect()
}
