//! Handing work to other agents.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::sync::{Arc, OnceLock, PoisonError, RwLock, Weak};

use async_trait::async_trait;
use langchain::agents::middleware::Middleware;
use langchain::agents::{
    Agent, AgentState, AgentTool, AgentUpdate, Counters, DecisionKind, Finish, StateSchema,
    ToolOutput, ToolRuntime,
};
use langchain::tools::ToolDefinition;
use langchain::utils::OutputSchema;
use langchain::{ChatModel, Error, Message, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Permissions;
use crate::backends::FILES;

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
    /// Whether `system` already has the harness profile's prompts.
    pub(crate) prompt_ready: bool,
    /// An agent built elsewhere, Python's `CompiledSubAgent`.
    pub(crate) prebuilt: Option<Agent>,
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
            prompt_ready: false,
            prebuilt: None,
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
    /// the subagent sees everything the main agent saw. As in Python, it also
    /// gets the main agent's state, system prompt, skills, memory, its tools,
    /// and the middleware added with
    /// [`DeepAgentBuilder::middleware`](crate::DeepAgentBuilder::middleware),
    /// [`planning`](crate::DeepAgentBuilder::planning), and
    /// [`rubric`](crate::DeepAgentBuilder::rubric);
    /// its own prompt goes into the task message instead, and it may not
    /// delegate further.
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

/// Python's `TaskToolSchema`, with its fields in the same order.
#[derive(Deserialize, JsonSchema)]
struct Task {
    #[schemars(
        description = "A detailed description of the task for the subagent to perform autonomously. Include all necessary context and specify the expected output format."
    )]
    description: String,
    #[schemars(
        description = "The type of subagent to use. Must be one of the available agent types listed in the tool description."
    )]
    subagent_type: String,
}

impl Task {
    /// Parses the arguments, refusing keys the schema does not define as
    /// Python's `_reject_unknown_keys` does: models sometimes put the real
    /// instructions under an invented key and leave a label in `description`.
    fn parse(args: Value) -> Result<Self> {
        if let Value::Object(map) = &args {
            let mut unknown: Vec<&String> = map
                .keys()
                .filter(|key| !matches!(key.as_str(), "description" | "subagent_type"))
                .collect();
            unknown.sort();
            if !unknown.is_empty() {
                let errors: Vec<String> = unknown
                    .into_iter()
                    .map(|key| {
                        format!(
                            "Unexpected argument '{key}'; put all instructions for the subagent \
                             in `description`."
                        )
                    })
                    .collect();
                return Err(Error::InvalidInput(format!(
                    "arguments do not match the schema: {}",
                    errors.join("\n")
                )));
            }
        }
        serde_json::from_value(args)
            .map_err(|e| Error::InvalidInput(format!("arguments do not match the schema: {e}")))
    }
}

/// Python's `_FORKED_CONTEXT_KEY`: set on a forked subagent's own state, so
/// that its `task` tool refuses to delegate further.
pub const FORKED_CONTEXT_KEY: &str = "_deepagents_forked_context";

/// Python's `_EXCLUDED_STATE_KEYS`: state neither passed to a subagent nor
/// taken back from it. `messages` is not part of the data.
const EXCLUDED_STATE_KEYS: [&str; 7] = [
    "todos",
    "structured_response",
    "skills_metadata",
    "pinned_skills",
    "_skill_tools_disclosed",
    FORKED_CONTEXT_KEY,
    "rubric",
];

/// Python's `_FORK_EXCLUDED_STATE_KEYS`: state a fork does not inherit.
const FORK_EXCLUDED_STATE_KEYS: [&str; 6] = [
    "structured_response",
    "pinned_skills",
    "rubric",
    super::summarization::SUMMARIZATION_EVENT_KEY,
    super::summarization::SUMMARIZATION_SESSION_ID_KEY,
    "_skill_tools_disclosed",
];

/// Entries of the agent's own state that belong to one run: `jump_to`, which
/// Python's `AgentState` keeps private, the count of structured-answer
/// retries, and media read by `read_file` that the model has yet to see.
const RUN_STATE_KEYS: [&str; 3] = ["jump_to", "structured_output_retries", super::files::IMAGES];

/// Python's `_FORK_TASK_PREAMBLE`, put before the task given to a fork.
const FORK_TASK_PREAMBLE: &str = "[The messages above are a prior conversation you are \
    continuing as the subagent that was just invoked. Any mention in them of delegating to a \
    subagent already happened — you are that subagent, not the one being asked to delegate \
    further. If you try to delegate to another subagent yourself, it will be refused — complete \
    this task directly. Use the specific facts, figures, and identifiers already established in \
    that conversation when completing the task below — do not answer generically when exact \
    details are already available above. Your actual task is below.]\n\n";

/// Python's `_FORK_RECURSION_REFUSAL`.
const FORK_RECURSION_REFUSAL: &str = "You are a subagent and cannot delegate to another \
    subagent. Complete this task yourself instead of calling this tool again.";

/// Python's `_FORKED_SUBAGENT_TOOL_NOTE`.
const FORKED_SUBAGENT_TOOL_NOTE: &str =
    " (inherits your full conversation and system prompt — no need to restate context here)";

/// Python's `TASK_TOOL_DESCRIPTION`; `{available_agents}` is replaced by one
/// line per subagent.
const TASK_TOOL_DESCRIPTION: &str = "Launch an ephemeral subagent to handle a complex, multi-step task.

Available agent types and the tools they have access to:
{available_agents}

Specify subagent_type to select the agent. Usage notes:
- Launch multiple agents concurrently when their tasks are independent, using a single message with multiple tool calls.
- Each invocation is stateless by default: the agent sees only the prompt you give it and returns a single final report. Put full detail in the prompt and state exactly what it should return — unless an agent type below says it inherits your conversation instead.
- The agent's report is not shown to the user; relay a summary yourself.
- Tell the agent whether to create content, analyze, or only research, since it can't necessarily see the user's intent unless it inherits your conversation, as noted per agent type below.
- If an agent's description says to use it proactively, do so without waiting to be asked.
- When only general-purpose is available, use it for any complex, context-heavy task; it has the same capabilities as the main agent.";

/// The `task` tool for subagents with these names and descriptions, the
/// forked ones marked, listed in the given order, as Python's
/// `_build_task_tool` describes them.
pub(crate) fn task_definition<'a>(
    agents: impl IntoIterator<Item = (&'a str, &'a str, bool)>,
) -> Result<ToolDefinition> {
    // Python's `_describe_subagent_for_tool`, one line each.
    let lines: Vec<String> = agents
        .into_iter()
        .map(|(name, description, forked)| {
            let note = if forked { FORKED_SUBAGENT_TOOL_NOTE } else { "" };
            format!("- {name}: {description}{note}")
        })
        .collect();
    let text = TASK_TOOL_DESCRIPTION.replace("{available_agents}", &lines.join("\n"));
    ToolDefinition::of::<Task>("task", text)
}

struct TaskTool {
    definition: ToolDefinition,
    agents: BTreeMap<String, Agent>,
    descriptions: Vec<(String, String)>,
    forks: BTreeSet<String>,
    /// A fork's own instructions, given with its task.
    instructions: BTreeMap<String, String>,
    /// Python's `private_state_keys`: private state of the main agent, which
    /// is neither passed to subagents nor taken back from them.
    private: RwLock<BTreeSet<String>>,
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
        let mut all = BTreeMap::new();
        let mut descriptions = Vec::new();
        for (name, description, agent) in agents {
            if all.insert(name.clone(), agent).is_some() {
                return Err(Error::Config(format!("two subagents are named `{name}`")));
            }
            descriptions.push((name, description));
        }
        let definition =
            task_definition(descriptions.iter().map(|(n, d)| (n.as_str(), d.as_str(), false)))?;
        Ok(Self(Arc::new(TaskTool {
            definition,
            agents: all,
            descriptions,
            forks: BTreeSet::new(),
            instructions: BTreeMap::new(),
            private: RwLock::default(),
        })))
    }

    /// Starts these subagents with a copy of the main conversation and the
    /// main agent's state; see [`SubAgent::with_fork`].
    #[must_use]
    pub fn with_forks<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.forks.extend(names.into_iter().map(str::to_owned));
            let forks = &tool.forks;
            let entries =
                tool.descriptions.iter().map(|(n, d)| (n.as_str(), d.as_str(), forks.contains(n)));
            if let Ok(definition) = task_definition(entries) {
                tool.definition = definition;
            }
        }
        self
    }

    /// Gives a fork its own instructions, which Python puts in the task
    /// message after the inherited conversation so the fork keeps the main
    /// agent's system prompt.
    #[must_use]
    pub fn with_fork_instructions(mut self, name: &str, instructions: impl Into<String>) -> Self {
        if let Some(tool) = Arc::get_mut(&mut self.0) {
            tool.instructions.insert(name.to_owned(), instructions.into());
        }
        self
    }

    /// Keeps these entries of the main agent's state from subagents and out
    /// of what they give back, Python's `private_state_keys`.
    /// [`create_deep_agent`](crate::create_deep_agent) adds the private fields
    /// of the main agent's state schema.
    #[must_use]
    pub fn with_private_state_keys<'a>(self, keys: impl IntoIterator<Item = &'a str>) -> Self {
        self.add_private_state_keys(keys);
        self
    }

    pub(crate) fn add_private_state_keys<'a>(&self, keys: impl IntoIterator<Item = &'a str>) {
        let mut private = self.0.private.write().unwrap_or_else(PoisonError::into_inner);
        private.extend(keys.into_iter().map(str::to_owned));
    }

    /// The tool, for forks to delegate to.
    pub(crate) fn tool(&self) -> Weak<dyn AgentTool> {
        let tool: Arc<dyn AgentTool> = self.0.clone();
        Arc::downgrade(&tool)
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
}

impl TaskTool {
    /// The subagent's input state, Python's `_validate_and_prepare_state`.
    fn inputs(&self, name: &str, state: &AgentState) -> BTreeMap<String, Value> {
        let private = self.private.read().unwrap_or_else(PoisonError::into_inner);
        let fork = self.forks.contains(name);
        let mut inputs: BTreeMap<String, Value> = state
            .data
            .iter()
            .filter(|(key, _)| !RUN_STATE_KEYS.contains(&key.as_str()))
            .filter(|(key, _)| {
                if fork {
                    // A fork runs the main agent's middleware, which rebuild
                    // from this state what the main agent built from it.
                    !FORK_EXCLUDED_STATE_KEYS.contains(&key.as_str())
                } else {
                    !EXCLUDED_STATE_KEYS.contains(&key.as_str()) && !private.contains(*key)
                }
            })
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if fork {
            inputs.insert(FORKED_CONTEXT_KEY.to_owned(), Value::Bool(true));
        }
        inputs
    }

    /// The subagent's changes to the state, Python's
    /// `_return_command_with_state_update`: what it returned, without the
    /// excluded and private entries and those it returned as it got them.
    fn changes(
        &self,
        agent: &Agent,
        inputs: &BTreeMap<String, Value>,
        after: &AgentState,
    ) -> Result<AgentUpdate> {
        let private = self.private.read().unwrap_or_else(PoisonError::into_inner);
        let hidden: BTreeSet<&str> = agent.state_schema().omitted_from_output().collect();
        let mut update = AgentUpdate::default();
        for (key, value) in &after.data {
            let key = key.as_str();
            if RUN_STATE_KEYS.contains(&key)
                || EXCLUDED_STATE_KEYS.contains(&key)
                || private.contains(key)
                // Not in the subagent's output.
                || hidden.contains(key)
                || inputs.get(key) == Some(value)
            {
                continue;
            }
            // `files` has Python's merging reducer; other entries replace.
            update = if key == FILES {
                update.with_data(key, value.clone())
            } else {
                update.set(key, value.clone())?
            };
        }
        Ok(update)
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
        let task = Task::parse(args)?;
        if is_forked(&runtime.state) {
            return Ok(ToolOutput::from(FORK_RECURSION_REFUSAL.to_owned()));
        }
        let Some(agent) = self.agents.get(&task.subagent_type) else {
            // Python answers the model rather than failing, naming the
            // subagents in the order they were given.
            let allowed: Vec<String> =
                self.descriptions.iter().map(|(name, _)| format!("`{name}`")).collect();
            return Ok(ToolOutput::from(format!(
                "We cannot invoke subagent {} because it does not exist, the only allowed types \
                 are {}",
                task.subagent_type,
                allowed.join(", ")
            )));
        };
        let messages = if self.forks.contains(&task.subagent_type) {
            let instructions = self.instructions.get(&task.subagent_type).map(String::as_str);
            fork_messages(&runtime.state, &task.description, instructions)
        } else {
            vec![Message::human(task.description)]
        };
        let inputs = self.inputs(&task.subagent_type, &runtime.state);
        let mut input = Agent::new_run(messages);
        // Python's graph takes only the fields of its input schema.
        let schema = agent.state_schema();
        for (key, value) in &inputs {
            if !schema.omitted(key).input {
                input.replace_data.insert(key.clone(), value.clone());
            }
        }
        let state = match runtime.context.invoke(agent.graph(), "task", input).await {
            Ok(state) => state,
            // Python's `_refusal_notice_for`: a refusal is the task's result.
            Err(Error::ModelRefusal { message, raw_message }) => {
                let refusal = raw_message
                    .as_deref()
                    .and_then(refusal_of)
                    .unwrap_or(Refusal { text: Some(message), category: None });
                return Ok(ToolOutput::from(refusal_notice(&refusal)));
            }
            Err(error) => return Err(error),
        };

        let mut update = self.changes(agent, &inputs, &state)?;
        // Counts towards the main agent's token budget.
        update.work = Counters { usage: state.run.usage.clone(), ..Counters::default() };
        let text = task_result(&state);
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

/// What a subagent's run gives the main agent, Python's
/// `_return_command_with_state_update`: its structured answer as JSON, a note
/// if its last message refused, or else the text of its last reply that has
/// any. A trailing empty reply, which Anthropic models sometimes send after a
/// final tool call, is skipped.
fn task_result(state: &AgentState) -> String {
    if let Some(structured) = state.structured_response().filter(|value| !value.is_null()) {
        // Python's `json.dumps`, which escapes what is not ASCII.
        return ascii_escaped(&super::summarization::python_json(structured));
    }
    if let Some(refusal) = state.messages.last().and_then(|message| match message {
        Message::Ai(reply) => refusal_of(reply),
        _ => None,
    }) {
        return refusal_notice(&refusal);
    }
    state
        .messages
        .iter()
        .rev()
        .filter_map(|message| match message {
            Message::Ai(reply) => Some(reply.text().trim_end().to_owned()),
            _ => None,
        })
        .find(|text| !text.is_empty())
        .unwrap_or_default()
}

/// JSON text with each character outside ASCII written as `\uXXXX`, two of
/// them above U+FFFF, as Python's `json.dumps` writes it. Such characters
/// only occur inside strings.
fn ascii_escaped(json: &str) -> String {
    let mut text = String::with_capacity(json.len());
    for c in json.chars() {
        if c.is_ascii() {
            text.push(c);
        } else {
            let mut units = [0; 2];
            for unit in c.encode_utf16(&mut units) {
                let _ = write!(text, "\\u{unit:04x}");
            }
        }
    }
    text
}

/// A refusal block, Python's `RefusalContentBlock`.
struct Refusal {
    /// Its `refusal`.
    text: Option<String>,
    /// The `category` of its `extras`.
    category: Option<String>,
}

/// The refusal in a reply, Python's `_refusal_in`: OpenAI's `refusal`, or
/// Anthropic's `refusal` stop reason with its `stop_details`, as LangChain's
/// content blocks show them.
fn refusal_of(reply: &langchain::AiMessage) -> Option<Refusal> {
    if let Some(text) = reply.additional_kwargs.get("refusal").filter(|value| truthy(value)) {
        let text = match text {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        };
        return Some(Refusal { text: Some(text), category: None });
    }
    if reply.response_metadata.get("stop_reason").and_then(Value::as_str) == Some("refusal") {
        let details = reply.response_metadata.get("stop_details").and_then(Value::as_object);
        let field = |name: &str| {
            details
                .and_then(|details| details.get(name))
                .and_then(Value::as_str)
                .filter(|text| !text.is_empty())
                .map(str::to_owned)
        };
        return Some(Refusal { text: field("explanation"), category: field("category") });
    }
    None
}

/// Python's truthiness of a JSON value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// Python's `_refusal_notice`.
fn refusal_notice(refusal: &Refusal) -> String {
    let mut notice = String::from("The subagent stopped because a model refused the request.");
    if let Some(category) = refusal.category.as_deref().filter(|c| !c.is_empty()) {
        let _ = write!(notice, " Category: {category}.");
    }
    if let Some(text) = refusal.text.as_deref().filter(|t| !t.is_empty()) {
        let _ = write!(notice, " Explanation: \"{text}\"");
    }
    notice.push_str(
        " Retrying the same request is unlikely to succeed; rephrase it or continue without it.",
    );
    notice
}

/// Whether the agent runs as a forked subagent.
fn is_forked(state: &AgentState) -> bool {
    state
        .data
        .get(FORKED_CONTEXT_KEY)
        .is_some_and(|value| !matches!(value, Value::Null | Value::Bool(false)))
}

/// A fork's conversation, Python's `_fork_messages`: the main agent's as its
/// model sees it, without the reply that asked for the fork, whose tool
/// calls have no results yet, and then the task.
fn fork_messages(
    state: &AgentState,
    description: &str,
    instructions: Option<&str>,
) -> Vec<Message> {
    let mut history = state.messages.clone();
    if let Some(Message::Ai(reply)) = history.last()
        && reply.tool_calls().next().is_some()
    {
        history.pop();
    }
    let event = super::summarization::Summarization::event(state);
    let mut messages = super::summarization::apply_event(&history, event.as_ref());
    let task = match instructions.filter(|text| !text.is_empty()) {
        Some(instructions) => format!("{FORK_TASK_PREAMBLE}{instructions}\n\n{description}"),
        None => format!("{FORK_TASK_PREAMBLE}{description}"),
    };
    messages.push(Message::human(task));
    messages
}

/// Gives a forked subagent the `task` tool of the main agent, which refuses
/// to delegate further, Python's `_ForkTaskToolMiddleware`. Its state field
/// marks the agent as forked and is left out of its output.
#[derive(Clone)]
pub(crate) struct ForkTask(Arc<ForkTaskTool>);

pub(crate) struct ForkTaskTool {
    definition: ToolDefinition,
    /// The main agent's tool, once it exists.
    target: Arc<OnceLock<Weak<dyn AgentTool>>>,
}

impl ForkTask {
    pub(crate) fn new(
        definition: ToolDefinition,
        target: Arc<OnceLock<Weak<dyn AgentTool>>>,
    ) -> Self {
        Self(Arc::new(ForkTaskTool { definition, target }))
    }
}

/// The state of [`ForkTask`], Python's `_ForkedContextState`.
#[derive(Default, Serialize, Deserialize, JsonSchema)]
struct ForkedContextState {
    /// Whether the agent runs as a forked subagent.
    #[serde(default, rename = "_deepagents_forked_context")]
    forked: Option<bool>,
}

#[async_trait]
impl Middleware for ForkTask {
    fn name(&self) -> String {
        "_ForkTaskToolMiddleware".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(vec![self.0.clone()])
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        Ok(Some(StateSchema::of::<ForkedContextState>()?.omit_from_output(FORKED_CONTEXT_KEY)))
    }
}

#[async_trait]
impl AgentTool for ForkTaskTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn unbounded(&self) -> bool {
        true
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        if is_forked(&runtime.state) {
            return Ok(ToolOutput::from(FORK_RECURSION_REFUSAL.to_owned()));
        }
        match self.target.get().and_then(Weak::upgrade) {
            Some(tool) => tool.call(args, runtime).await,
            None => Ok(ToolOutput::from(FORK_RECURSION_REFUSAL.to_owned())),
        }
    }
}

/// Changed files with their new content, and removed ones as `null`.
#[cfg(feature = "dynamic-subagents")]
pub(crate) fn file_changes(
    before: &AgentState,
    after: &AgentState,
) -> serde_json::Map<String, Value> {
    let empty = serde_json::Map::new();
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn structured_answers_and_refusals_are_the_result_like_python() {
        let mut state = AgentState {
            messages: vec![Message::Ai(langchain::AiMessage::new("text"))],
            ..AgentState::default()
        };
        state.data.insert(
            "structured_response".into(),
            json!({"name": "Answer", "value": {"city": "Zürich", "n": [1, 2]}}),
        );
        // `json.dumps`: `", "` and `": "`, and what is not ASCII escaped.
        assert_eq!(task_result(&state), r#"{"city": "Z\u00fcrich", "n": [1, 2]}"#);

        let mut refused = langchain::AiMessage::new("partial");
        refused.additional_kwargs.insert("refusal".into(), json!("I can't."));
        let state = AgentState { messages: vec![Message::Ai(refused)], ..AgentState::default() };
        assert_eq!(
            task_result(&state),
            "The subagent stopped because a model refused the request. Explanation: \"I can't.\" \
             Retrying the same request is unlikely to succeed; rephrase it or continue without it."
        );
        assert_eq!(ascii_escaped("\"😀\""), r#""\ud83d\ude00""#);
    }
}
