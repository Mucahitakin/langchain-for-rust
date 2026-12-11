//! Putting a deep agent together, Python's `deepagents/graph.py`.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::{Arc, OnceLock};

use langchain::agents::middleware::{
    AnthropicPromptCaching, HumanInTheLoop, InterruptOnConfig, Middleware, ModelRefusal, TodoList,
    UnsupportedModel,
};
use langchain::agents::{
    Agent, AgentBuilder, AgentLimits, AgentTool, DecisionKind, InterruptMode, PlainTool,
    ResponseFormat, ToolApprover,
};
use langchain::tools::ToolLimits;
use langchain::utils::OutputSchema;
use langchain::{ChatModel, ContentBlock, Message, Result, Tool};
use langgraph::{Cache, CheckpointSaver, Store};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::backends::{Backend, StateBackend};
use crate::middleware::subagents::ForkTask;
use crate::middleware::{
    AsyncSubAgent, AsyncSubAgents, Completion, CompletionCallback, FileTools, Filesystem, Memory,
    Offload, ParentNotifier, PatchToolCalls, RubricMiddleware, Skills, SubAgent, SubAgents,
    Summarization, UnsupportedContent,
};
use crate::permissions::Permissions;
use crate::profiles::{
    ExcludedTools, HarnessProfile, apply_excluded_middleware, apply_tool_description_overrides,
    harness_profile_for_model, resolve_model, validate_excluded_middleware_config,
    verify_excluded_middleware_coverage,
};

/// Python's `DEFAULT_SUBAGENT_PROMPT`, the prompt of the `general-purpose`
/// subagent.
const GENERAL_PURPOSE_PROMPT: &str = "In order to complete the objective that the user asks of \
    you, you have access to a number of standard tools.

The calling agent only sees your final assistant message, not your intermediate work, tool \
    results, or status tracking. Ensure your final
response contains the complete answer.";

/// Python's `DEFAULT_GENERAL_PURPOSE_DESCRIPTION`.
const GENERAL_PURPOSE_DESCRIPTION: &str = "General-purpose agent for researching complex \
    questions, searching for files and content, and executing multi-step tasks. When you are \
    searching for a keyword or file and are not confident that you will find the right match in \
    the first few tries use this agent to perform the search for you. This agent has access to \
    all tools as the main agent.";

const GENERAL_PURPOSE: &str = "general-purpose";

/// The name of the skills middleware, whose slot a passed one takes.
const SKILLS_NAME: &str = "SkillsMiddleware";

/// Changes the agent builder in a way that needs a type, such as
/// [`AgentBuilder::state_schema`].
type Configure = Arc<dyn Fn(AgentBuilder) -> AgentBuilder + Send + Sync>;

/// A stack of middleware.
type Stack = Vec<Arc<dyn Middleware>>;

/// Starts describing an agent for long, open-ended work.
///
/// The [`HarnessProfile`] registered for the model's provider or model is
/// applied, to subagents with their own models as well.
pub fn create_deep_agent(model: Arc<dyn ChatModel>) -> DeepAgentBuilder {
    DeepAgentBuilder {
        base: Agent::builder(Arc::clone(&model))
            // Long results are moved to files instead of being cut.
            .tool_limits(ToolLimits { max_output_bytes: 10_000_000, ..ToolLimits::default() })
            .limits(AgentLimits { max_turns: 200, ..AgentLimits::default() }),
        model,
        model_spec: None,
        system: None,
        system_message: None,
        tools: Vec::new(),
        backend: Arc::new(StateBackend),
        permissions: Permissions::default(),
        memory: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        async_subagents: Vec::new(),
        general_purpose: true,
        dynamic: false,
        planning: false,
        summarization: true,
        summarize_at: None,
        max_input_tokens: None,
        middleware: Vec::new(),
        response_format: None,
        approve: BTreeMap::new(),
        approve_configs: BTreeMap::new(),
        profile: HarnessProfile::default(),
        offload_binary: false,
        rubric: None,
        approval: Approval::Deny,
        name: None,
        state_schema: None,
        context_schema: None,
        cache: None,
        debug: false,
    }
}

/// Like [`create_deep_agent`], with the model a `provider:model` string
/// names, such as `"anthropic:claude-sonnet-4-6"` or `"openai:gpt-5.5"`,
/// Python's `create_deep_agent(model="...")`: built by
/// [`resolve_model`] with the matching provider profile, and the harness
/// profile looked up by the string. Fails when the string is unclear or the
/// provider's feature is not compiled in.
pub fn create_deep_agent_from(spec: &str) -> Result<DeepAgentBuilder> {
    let model = resolve_model(spec)?;
    let mut builder = create_deep_agent(model);
    builder.model_spec = Some(spec.to_owned());
    Ok(builder)
}

/// Settings of a deep agent. Mistakes are reported by [`build`](Self::build).
#[derive(Clone)]
#[must_use]
pub struct DeepAgentBuilder {
    /// Settings shared with subagents.
    base: AgentBuilder,
    model: Arc<dyn ChatModel>,
    /// The string the model was built from, if it was.
    model_spec: Option<String>,
    system: Option<String>,
    system_message: Option<Message>,
    tools: Vec<Arc<dyn AgentTool>>,
    backend: Arc<dyn Backend>,
    permissions: Permissions,
    memory: Vec<String>,
    skills: Vec<String>,
    subagents: Vec<SubAgent>,
    async_subagents: Vec<AsyncSubAgent>,
    general_purpose: bool,
    dynamic: bool,
    planning: bool,
    summarization: bool,
    summarize_at: Option<usize>,
    max_input_tokens: Option<usize>,
    middleware: Vec<Custom>,
    response_format: Option<ResponseFormat>,
    approve: Approvals,
    /// Full review configurations of approved tools (description and
    /// `when`), Python's `interrupt_on` values that are `InterruptOnConfig`.
    approve_configs: BTreeMap<String, InterruptOnConfig>,
    /// Put over the registered profiles.
    profile: HarnessProfile,
    offload_binary: bool,
    rubric: Option<Arc<RubricMiddleware>>,
    approval: Approval,
    name: Option<String>,
    /// For the main agent and declarative subagents.
    state_schema: Option<Configure>,
    /// For the main agent only.
    context_schema: Option<Configure>,
    cache: Option<Arc<dyn Cache>>,
    debug: bool,
}

/// Tools that need approval, with the decisions a reviewer may make.
pub(crate) type Approvals = BTreeMap<String, Vec<DecisionKind>>;

impl DeepAgentBuilder {
    /// Sets your instructions, Python's `system_prompt`. As in Python there
    /// are no built-in ones: the prompt is these, then the profile's
    /// `base_system_prompt` and `system_prompt_suffix`, separated by blank
    /// lines; middleware such as memory and skills add their parts after.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system = Some(text.into());
        self.system_message = None;
        self
    }

    /// Sets your instructions as a system message, Python's `system_prompt`
    /// given as a `SystemMessage`: its content blocks are kept, with their
    /// `cache_control`, and the profile's prompts follow as one more text
    /// block.
    pub fn system_message(mut self, message: Message) -> Self {
        self.system_message = Some(message);
        self.system = None;
        self
    }

    /// Adds a tool, also for subagents.
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.tools.push(Arc::new(PlainTool::new(Arc::new(tool))));
        self
    }

    /// Adds a tool with access to the run, also for subagents.
    pub fn agent_tool(mut self, tool: Arc<dyn AgentTool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// Sets where files are kept. By default they are part of the conversation.
    /// A [`SandboxBackend`](crate::backends::SandboxBackend), such as
    /// [`LocalShellBackend`](crate::backends::LocalShellBackend), also gives
    /// the agent the `execute` tool.
    pub fn backend(mut self, backend: Arc<dyn Backend>) -> Self {
        self.backend = backend;
        self
    }

    /// Restricts the file tools, also for subagents.
    pub fn permissions(mut self, permissions: Permissions) -> Self {
        self.permissions = permissions;
        self
    }

    /// Keeps media out of the saved conversation, in `/blobs`. See
    /// [`FileTools::with_offload_binary_content`].
    pub fn offload_binary_content(mut self) -> Self {
        self.offload_binary = true;
        self
    }

    /// Puts files such as `/AGENTS.md` into the prompt. See [`Memory`].
    pub fn memory<'a>(mut self, files: impl IntoIterator<Item = &'a str>) -> Self {
        self.memory.extend(files.into_iter().map(str::to_owned));
        self
    }

    /// Adds directories with skills. See [`Skills`].
    pub fn skills<'a>(mut self, dirs: impl IntoIterator<Item = &'a str>) -> Self {
        self.skills.extend(dirs.into_iter().map(str::to_owned));
        self
    }

    /// Adds a subagent. One named `general-purpose` replaces the built-in one.
    pub fn subagent(mut self, subagent: SubAgent) -> Self {
        self.subagents.push(subagent);
        self
    }

    /// Adds a subagent that runs in the background on an Agent Protocol
    /// server, Python's `AsyncSubAgent` (a spec with `graph_id`): the main
    /// agent gets the tools of [`AsyncSubAgents`] to start, check, update,
    /// cancel, and list its tasks. It does not inherit the main agent's
    /// approvals or state schema.
    pub fn async_subagent(mut self, subagent: AsyncSubAgent) -> Self {
        self.async_subagents.push(subagent);
        self
    }

    /// Also offers the subagents through `eval`, a JavaScript tool in which the
    /// model can start them in loops and in parallel. See
    /// [`DynamicSubAgents`](crate::middleware::DynamicSubAgents).
    #[cfg(feature = "dynamic-subagents")]
    pub fn dynamic_subagents(mut self) -> Self {
        self.dynamic = true;
        self
    }

    /// Leaves out the subagent that can do everything the main agent can.
    pub fn without_general_purpose(mut self) -> Self {
        self.general_purpose = false;
        self
    }

    /// Adds a to-do list, which forks get too. Python's deep agents no
    /// longer add one; pass `TodoListMiddleware` there.
    pub fn planning(mut self) -> Self {
        self.planning = true;
        self
    }

    /// Gives the size of the main model's context window, overriding the
    /// `max_input_tokens` of its [profile](ChatModel::profile), which is used
    /// otherwise, for subagents with their own models too. Old messages are
    /// then summarized at 85% of it, keeping the newest 10%; without a window,
    /// at 170,000 estimated tokens, keeping the newest 6 messages. See
    /// [`Summarization`].
    pub fn max_input_tokens(mut self, tokens: Option<usize>) -> Self {
        self.max_input_tokens = tokens;
        self
    }

    /// Summarizes old messages from this many estimated tokens instead of the
    /// default, or never with `None`.
    pub fn summarize_at(mut self, tokens: Option<usize>) -> Self {
        self.summarization = tokens.is_some();
        self.summarize_at = tokens;
        self
    }

    /// Adds middleware, Python's `middleware`. One whose
    /// [name](Middleware::name) is that of a built-in middleware replaces
    /// it in place (a `SkillsMiddleware` takes the skills slot, even without
    /// [`skills`](Self::skills), and is given to the `general-purpose`
    /// subagent as well); the others come after the built-in core
    /// (`FilesystemMiddleware`, `SubAgentMiddleware`,
    /// `_ParentNotifierMiddleware`, `SummarizationMiddleware`,
    /// `PatchToolCallsMiddleware`, `AsyncSubAgentMiddleware`) and before the
    /// profile's middleware, skills, prompt caching, memory, approvals,
    /// `UnsupportedContentMiddleware`, and `ModelRefusalMiddleware`.
    pub fn middleware(mut self, middleware: impl Middleware + 'static) -> Self {
        self.middleware.push(Custom::Ready(Arc::new(middleware)));
        self
    }

    /// Like [`middleware`](Self::middleware), for middleware that is shared.
    pub fn shared_middleware(mut self, middleware: Arc<dyn Middleware>) -> Self {
        self.middleware.push(Custom::Ready(middleware));
        self
    }

    /// Adds middleware that works on the agent's backend, Python's
    /// `BackendConsumer`: `create_deep_agent` calls `bind_backend` with the
    /// backend of the file tools on each middleware it is given that has the
    /// method. Here `make` is called with that backend when the agent is
    /// built; the result is placed like [`middleware`](Self::middleware) and
    /// shared with forks.
    pub fn backend_middleware<F>(mut self, make: F) -> Self
    where
        F: Fn(Arc<dyn Backend>) -> Arc<dyn Middleware> + Send + Sync + 'static,
    {
        self.middleware.push(Custom::Bound(Arc::new(make)));
        self
    }

    /// Adds the code interpreter with Python's `fs=True`: its `fs` global
    /// works on the agent's backend, as `create_deep_agent` binds it.
    #[cfg(feature = "code-interpreter")]
    pub fn code_interpreter_with_fs(
        self,
        interpreter: crate::code_interpreter::CodeInterpreter,
    ) -> Self {
        // `with_fs` changes an interpreter no one else holds; it is taken
        // out once, and the bound one kept for further builds.
        let slot = std::sync::Mutex::new(Some(interpreter));
        let bound: OnceLock<Arc<dyn Middleware>> = OnceLock::new();
        self.backend_middleware(move |backend| {
            Arc::clone(bound.get_or_init(|| {
                let interpreter =
                    slot.lock().ok().and_then(|mut slot| slot.take()).unwrap_or_default();
                Arc::new(interpreter.with_fs(backend))
            }))
        })
    }

    /// Calls a function whenever a run of the main agent ends. See
    /// [`CompletionCallback`].
    pub fn on_complete<F, Fut>(self, callback: F) -> Self
    where
        F: Fn(Completion) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.middleware(CompletionCallback::new(callback))
    }

    /// Grades the main agent's answers against the rubric given with each
    /// input and sends it back with feedback until they pass. See
    /// [`RubricMiddleware`]. It comes after the middleware you add, so the
    /// `after_agent` hooks of those, such as [`on_complete`](Self::on_complete),
    /// only see the end of the last revision.
    pub fn rubric(mut self, rubric: RubricMiddleware) -> Self {
        self.rubric = Some(Arc::new(rubric));
        self
    }

    /// Applies a profile over the registered ones, for this agent and its
    /// subagents.
    pub fn harness_profile(mut self, profile: HarnessProfile) -> Self {
        self.profile.merge(profile);
        self
    }

    /// Constrains the final answer through the provider.
    pub fn output_schema(mut self, schema: OutputSchema) -> Self {
        self.response_format = Some(ResponseFormat::Provider(schema.into()));
        self
    }

    /// Asks for a structured final answer, Python's `response_format`: a
    /// [`ToolStrategy`](langchain::agents::ToolStrategy), a
    /// [`ProviderStrategy`](langchain::agents::ProviderStrategy), or a schema
    /// alone, whose strategy suits the model (Python's `AutoStrategy`). Read
    /// it with [`AgentOutcome::parse`](langchain::agents::AgentOutcome::parse).
    /// Subagents, forks included, do not inherit it.
    pub fn response_format(mut self, format: impl Into<ResponseFormat>) -> Self {
        self.response_format = Some(format.into());
        self
    }

    /// Declares extra state, Python's `state_schema`: the fields of `S`, for
    /// the main agent and for the subagents described here, which see the
    /// same fields and can write them back (give fields that parallel `task`
    /// calls may change a merging shape). Agents built elsewhere and async
    /// subagents keep their own. See [`AgentBuilder::state_schema`].
    pub fn state_schema<S>(mut self) -> Self
    where
        S: Serialize + DeserializeOwned + JsonSchema + Default + Send + Sync + 'static,
    {
        self.state_schema = Some(Arc::new(|builder: AgentBuilder| builder.state_schema::<S>()));
        self
    }

    /// Declares the type of the run's context, Python's `context_schema`,
    /// for the main agent. See [`AgentBuilder::context_schema`].
    pub fn context_schema<C: Send + Sync + 'static>(mut self) -> Self {
        self.context_schema = Some(Arc::new(|builder: AgentBuilder| builder.context_schema::<C>()));
        self
    }

    /// Names the agent, Python's `name`: the name of its runs, the
    /// `lc_agent_name` metadata of everything in them, and the name of its
    /// model's replies.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Keeps results of steps that have a cache policy, Python's `cache`.
    pub fn cache(mut self, cache: Arc<dyn Cache>) -> Self {
        self.cache = Some(cache);
        self
    }

    /// Prints the updates and values of every run, Python's `debug=True`.
    pub fn debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Requires approval for every call of these tools, also by subagents that
    /// have them.
    pub fn approve_tools<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        for name in names {
            self.approve.insert(name.to_owned(), DecisionKind::all());
        }
        self
    }

    /// Requires approval for every call of this tool and limits what the
    /// reviewer may decide, like `interrupt_on` with `allowed_decisions`.
    pub fn approve_tool_with(mut self, name: &str, allowed: &[DecisionKind]) -> Self {
        self.approve.insert(name.to_owned(), allowed.to_vec());
        self
    }

    /// Requires approval for calls of this tool as `config` says, Python's
    /// `interrupt_on={name: InterruptOnConfig(...)}`: its decisions, its
    /// description and its `when` predicate apply to the main agent and to
    /// subagents that have the tool.
    pub fn approve_tool_config(mut self, name: &str, config: InterruptOnConfig) -> Self {
        self.approve.insert(name.to_owned(), config.allowed_decisions.clone());
        self.approve_configs.insert(name.to_owned(), config);
        self
    }

    /// Adds an agent built elsewhere as a subagent, like a compiled subagent in
    /// Python. See [`SubAgent::prebuilt`].
    pub fn prebuilt_subagent(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        agent: Agent,
    ) -> Self {
        self.subagents.push(SubAgent::prebuilt(name, description, agent));
        self
    }

    /// Lets code approve calls that need it. Without this or
    /// [`approve_by_interrupt`](Self::approve_by_interrupt) they are denied.
    pub fn approver(mut self, approver: Arc<dyn ToolApprover>) -> Self {
        self.base = self.base.approver(approver);
        self.approval = Approval::Approver;
        self
    }

    /// Pauses the run when calls need approval. Requires a checkpointer.
    pub fn approve_by_interrupt(mut self) -> Self {
        self.base = self.base.approve_by_interrupt();
        self.approval = Approval::Interrupt;
        self
    }

    /// Sets the limits, which apply to each subagent run as well.
    pub fn limits(mut self, limits: AgentLimits) -> Self {
        self.base = self.base.limits(limits);
        self
    }

    /// Saves conversations.
    pub fn checkpointer(mut self, saver: Arc<dyn CheckpointSaver>) -> Self {
        self.base = self.base.checkpointer(saver);
        self
    }

    /// Offers long-term memory, for example for
    /// [`StoreBackend`](crate::backends::StoreBackend).
    pub fn store(mut self, store: Arc<dyn Store>) -> Self {
        self.base = self.base.store(store);
        self
    }

    /// The registered profile of a model with this builder's over it,
    /// Python's `_harness_profile_for_model(model, spec)`, checked.
    fn profile_for(&self, model: &dyn ChatModel, spec: Option<&str>) -> Result<HarnessProfile> {
        let mut profile = harness_profile_for_model(model, spec);
        profile.merge(self.profile.clone());
        profile.validate()?;
        validate_excluded_middleware_config(&profile)?;
        Ok(profile)
    }

    /// The middleware given for the main agent, in order: the to-do list,
    /// yours, and the rubric.
    fn custom_middleware(&self) -> Stack {
        let mut custom: Stack = Vec::new();
        if self.planning {
            custom.push(Arc::new(TodoList));
        }
        custom.extend(self.middleware.iter().map(|custom| match custom {
            Custom::Ready(middleware) => Arc::clone(middleware),
            // Python's `_bind_backend`.
            Custom::Bound(make) => make(self.shared_backend()),
        }));
        if let Some(rubric) = &self.rubric {
            custom.push(Arc::clone(rubric) as Arc<dyn Middleware>);
        }
        custom
    }

    /// The file tools of a stack, with the profile's descriptions.
    fn filesystem(&self, permissions: Permissions, profile: &HarnessProfile) -> Stack {
        let mut tools = FileTools::new(Arc::clone(&self.backend)).with_permissions(permissions);
        for (tool, description) in &profile.tool_description_overrides {
            tools = tools.with_tool_description(tool.clone(), description.clone());
        }
        if self.offload_binary {
            tools = tools.with_offload_binary_content();
        }
        // Python's `FilesystemMiddleware` also moves long tool results into
        // files; here `Offload` does, right after it.
        vec![Arc::new(Filesystem::new(tools)), Arc::new(Offload::new(Arc::clone(&self.backend)))]
    }

    /// Python's `create_summarization_middleware(model, backend)`, with this
    /// builder's settings; `None` when summarizing is off.
    fn summarization(&self, model: &Arc<dyn ChatModel>) -> Option<Arc<dyn Middleware>> {
        if !self.summarization {
            return None;
        }
        // Given for the main model only; otherwise the model's profile.
        let window = self.max_input_tokens.filter(|_| Arc::ptr_eq(model, &self.model));
        let mut summarization =
            Summarization::new(Arc::clone(model), self.shared_backend(), window);
        if let Some(tokens) = self.summarize_at {
            let trigger = crate::middleware::ContextSize::Tokens(tokens);
            summarization = summarization.with_trigger(Some(trigger));
        }
        Some(Arc::new(summarization))
    }

    fn shared_backend(&self) -> Arc<dyn Backend> {
        Arc::clone(&self.backend)
    }

    /// Python's `append_prompt_caching_middleware`: Anthropic's, which does
    /// nothing for other models, and with the `fireworks` feature (Python's
    /// `langchain-fireworks` installed) Fireworks'. Bedrock's is not part of
    /// this crate.
    fn prompt_caching() -> Stack {
        let anthropic =
            AnthropicPromptCaching::new().with_unsupported_model(UnsupportedModel::Ignore);
        #[allow(unused_mut)]
        let mut stack: Stack = vec![Arc::new(anthropic)];
        #[cfg(feature = "fireworks")]
        stack.push(Arc::new(
            crate::middleware::FireworksPromptCaching::new()
                .with_unsupported_model(UnsupportedModel::Ignore),
        ));
        stack
    }

    /// Checks the settings and creates the agent.
    pub fn build(self) -> Result<Agent> {
        let profile = self.profile_for(&*self.model, self.model_spec.as_deref())?;
        // Which exclusions of the main profile matched, across the main
        // agent and the `general-purpose` subagent.
        let mut matched = BTreeSet::new();
        let tools =
            apply_tool_description_overrides(&self.tools, &profile.tool_description_overrides);
        let custom = self.custom_middleware();
        let passed_skills = custom.iter().any(|m| m.name() == SKILLS_NAME);
        let skills_slot = !self.skills.is_empty() || passed_skills;

        // USER, then BASE and SUFFIX of the profile, as `create_deep_agent` does.
        let base = profile.apply_prompt("");
        let system = self.final_system_prompt(&base);

        let mut subagents = self.subagents.clone();
        for agent in &subagents {
            // Python's `_validate_subagent_mode`.
            if agent.fork && !agent.skills.is_empty() {
                return Err(langchain::Error::Config(format!(
                    "SubAgent '{}' cannot set skills under mode='fork'; the parent's skills are \
                     inherited instead.",
                    agent.name
                )));
            }
        }
        let general = &profile.general_purpose_subagent;
        if self.general_purpose
            && general.enabled != Some(false)
            && !subagents.iter().any(|agent| agent.name == GENERAL_PURPOSE)
        {
            let description =
                general.description.clone().unwrap_or_else(|| GENERAL_PURPOSE_DESCRIPTION.into());
            // Its own prompt in the profile beats `base_system_prompt`; only the
            // suffix is put after it.
            let prompt = match &general.system_prompt {
                Some(own) => match &profile.system_prompt_suffix {
                    Some(suffix) => format!("{own}\n\n{suffix}"),
                    None => own.clone(),
                },
                None => profile.apply_prompt(GENERAL_PURPOSE_PROMPT),
            };
            let mut general = SubAgent::new(GENERAL_PURPOSE, description, prompt);
            general.prompt_ready = true;
            general.general_purpose = true;
            // First, as Python's `inline_subagents.insert(0, ...)`; the others
            // keep the order in which they were added.
            subagents.insert(0, general);
        }
        let forks: Vec<String> =
            subagents.iter().filter(|agent| agent.fork).map(|agent| agent.name.clone()).collect();
        let prebuilt_forks: Vec<String> = subagents
            .iter()
            .filter(|agent| agent.fork && agent.prebuilt.is_some())
            .map(|agent| agent.name.clone())
            .collect();

        // Forks get the main agent's `task` tool, which refuses to delegate.
        let template = profile.tool_description_overrides.get("task").map(String::as_str);
        let entries = subagents
            .iter()
            .map(|agent| (agent.name.as_str(), agent.description.as_str(), agent.fork));
        let task = crate::middleware::subagents::task_definition(entries, template)?;
        let target = Arc::new(OnceLock::new());
        let mut instructions = Vec::new();
        let mut compiled = Vec::new();
        for mut agent in subagents {
            if let Some(prebuilt) = agent.prebuilt.take() {
                compiled.push((agent.name, agent.description, prebuilt));
                continue;
            }
            if agent.fork {
                // Keep the main agent's system prompt byte-identical so the
                // fork reuses its cached prefix; its own rides with the task.
                let own = std::mem::take(&mut agent.system);
                if !own.is_empty() {
                    instructions.push((agent.name.clone(), own));
                }
            }
            let fork_task = agent.fork.then(|| ForkTask::new(task.clone(), Arc::clone(&target)));
            let built = self.build_subagent(
                agent.clone(),
                &system,
                &profile,
                &custom,
                &mut matched,
                fork_task,
            )?;
            compiled.push((agent.name, agent.description, built));
        }

        let mut stack: Stack = self.filesystem(self.permissions.clone(), &profile);
        let mut task_middleware = None;
        if !compiled.is_empty() {
            let mut tool = SubAgents::new(compiled.clone())?
                .with_forks(forks.iter().map(String::as_str))
                .with_prebuilt_forks(prebuilt_forks.iter().map(String::as_str));
            if let Some(template) = template {
                tool = tool.with_task_description(template)?;
            }
            for (name, text) in &instructions {
                tool = tool.with_fork_instructions(name, text.as_str());
            }
            let _ = target.set(tool.tool());
            stack.push(Arc::new(tool.clone()));
            task_middleware = Some(tool);
        }
        #[cfg(feature = "dynamic-subagents")]
        if self.dynamic && !compiled.is_empty() {
            stack.push(Arc::new(crate::middleware::DynamicSubAgents::new(compiled.clone())?));
        }
        #[cfg(not(feature = "dynamic-subagents"))]
        let _ = self.dynamic;
        stack.push(Arc::new(ParentNotifier::new()));
        stack.extend(self.summarization(&self.model));
        stack.push(Arc::new(PatchToolCalls));
        if !self.async_subagents.is_empty() {
            // Python's `AsyncSubAgentMiddleware(async_subagents=...)`.
            stack.push(Arc::new(AsyncSubAgents::new(self.async_subagents.clone())?));
        }
        let core = names_of(&stack);
        stack.extend(profile.materialize_extra_middleware());
        if skills_slot {
            stack.push(Arc::new(Skills::new(
                self.shared_backend(),
                self.skills.iter().map(String::as_str),
            )?));
        }
        stack.extend(Self::prompt_caching());
        if !self.memory.is_empty() {
            let memory =
                Memory::new(self.shared_backend(), names(&self.memory))?.with_cache_control(true);
            stack.push(Arc::new(memory));
        }
        stack.push(Arc::new(UnsupportedContent));
        // In the tail, so a caller's `ModelFallback` catches refusals first.
        stack.push(Arc::new(ModelRefusal));
        let stack = apply_excluded_middleware(stack, &profile, Some(&mut matched));
        let stack = apply_custom_middleware(stack, &custom, Some(&core))?;
        let mut stack = apply_excluded_middleware(stack, &profile, Some(&mut matched));
        // Tool exclusion runs last so excluded tool names are stripped after
        // all tool-injecting middleware, and cannot be restored.
        if !profile.excluded_tools.is_empty() {
            stack.push(Arc::new(ExcludedTools(profile.excluded_tools.clone())));
        }
        // Python's `HumanInTheLoopMiddleware`, after memory and before
        // `UnsupportedContentMiddleware`.
        let mode = self.interrupt_mode(&self.approve);
        let hitl = match mode {
            // Left out by the profile, by its name.
            Some(_) if profile.excluded_middleware.contains(HITL_NAME) => {
                matched.insert(HITL_NAME.to_owned());
                None
            }
            Some(mode) if !stack.iter().any(|m| m.name() == HITL_NAME) => {
                Some(self.hitl(&stack, &tools, &self.approve, mode)?)
            }
            _ => None,
        };
        let has_hitl = hitl.is_some();
        if let Some(hitl) = hitl {
            // Its slot: after memory, before the rest of the tail.
            let tail = [
                "UnsupportedContentMiddleware",
                "ModelRefusalMiddleware",
                "_ToolExclusionMiddleware",
            ];
            let at =
                stack.iter().position(|m| tail.contains(&m.name().as_str())).unwrap_or(stack.len());
            stack.insert(at, hitl);
        }
        verify_excluded_middleware_coverage(&profile.excluded_middleware, &matched)?;

        // Python's `DeepAgentState`: the conversation in a `DeltaChannel`
        // with snapshots every 50 updates. Subagents keep `create_agent`'s
        // own `messages`, as Python's do without a `state_schema`.
        let mut builder = self.base.clone().model(Arc::clone(&self.model)).delta_messages(50);
        builder = match system {
            SystemPrompt::Text(text) => builder.system(text),
            SystemPrompt::Message(message) => builder.system_message(*message),
        };
        for middleware in stack {
            builder = builder.shared_middleware(middleware);
        }
        for tool in tools {
            builder = builder.agent_tool(tool);
        }
        if let Some(format) = self.response_format.clone() {
            builder = builder.response_format(format);
        }
        if let Some(configure) = &self.state_schema {
            builder = configure(builder);
        }
        if let Some(configure) = &self.context_schema {
            builder = configure(builder);
        }
        if let Some(cache) = &self.cache {
            builder = builder.cache(Arc::clone(cache));
        }
        if let Some(name) = &self.name {
            builder = builder.name(name.clone());
        }
        // Python's `.with_config({"metadata": {...}})` of `create_deep_agent`.
        let versions = serde_json::json!({ "deepagents": env!("CARGO_PKG_VERSION") });
        builder = builder
            .debug(self.debug)
            .metadata("ls_integration", "deepagents")
            .metadata("lc_versions", versions)
            .metadata("lc_agent_name", self.name.clone().map_or(Value::Null, Value::String));
        builder =
            if has_hitl { builder.approve_by_interrupt() } else { approve(builder, &self.approve) };
        let agent = builder.build()?;
        // As in Python, the private fields of the main agent's state are kept
        // from subagents; applied after your middleware could replace the
        // task middleware.
        if let Some(tool) = task_middleware {
            let schema = agent.state_schema();
            let private = schema.fields().filter(|field| {
                let omit = schema.omitted(field);
                omit.input && omit.output
            });
            tool.add_private_state_keys(private);
        }
        Ok(agent)
    }

    /// Python's assembled `system_prompt`: yours, then the profile's base
    /// and suffix after a blank line; a system message keeps its blocks and
    /// gets them as one more text block.
    fn final_system_prompt(&self, base: &str) -> SystemPrompt {
        if let Some(message) = &self.system_message {
            if base.is_empty() {
                return SystemPrompt::Message(Box::new(message.clone()));
            }
            let mut blocks = match message {
                Message::System { content_blocks, .. } if !content_blocks.is_empty() => {
                    content_blocks.clone()
                }
                other => vec![ContentBlock::text(other.text())],
            };
            blocks.push(ContentBlock::text(format!("\n\n{base}")));
            return SystemPrompt::Message(Box::new(Message::system_blocks(blocks)));
        }
        SystemPrompt::Text(match &self.system {
            None => base.to_owned(),
            Some(user) if base.is_empty() => user.clone(),
            Some(user) => format!("{user}\n\n{base}"),
        })
    }

    /// Builds a subagent described here, as `create_deep_agent` and
    /// `create_sub_agent` do; the `general-purpose` one with the main
    /// agent's profile and the middleware of yours that replaces one of its
    /// own. A fork runs like the main agent: its system prompt, skills,
    /// memory, and the middleware you gave the main agent, which those of
    /// the fork replace by name.
    fn build_subagent(
        &self,
        mut agent: SubAgent,
        main_system: &SystemPrompt,
        main_profile: &HarnessProfile,
        main_custom: &[Arc<dyn Middleware>],
        main_matched: &mut BTreeSet<String>,
        fork_task: Option<ForkTask>,
    ) -> Result<Agent> {
        // The model: its own, built from its string, or the main agent's; the
        // profile is looked up by the subagent's own string only.
        let model = match (&agent.model, &agent.model_spec) {
            (Some(model), _) => Arc::clone(model),
            (None, Some(spec)) => resolve_model(spec)?,
            (None, None) => Arc::clone(&self.model),
        };
        let profile = if agent.general_purpose {
            main_profile.clone()
        } else {
            self.profile_for(&*model, agent.model_spec.as_deref())?
        };
        let permissions = agent.permissions.take().unwrap_or_else(|| self.permissions.clone());
        let mut stack = self.filesystem(permissions, &profile);
        stack.extend(self.summarization(&model));
        stack.push(Arc::new(PatchToolCalls));
        let core = names_of(&stack);
        stack.extend(profile.materialize_extra_middleware());
        // A fork inherits the main agent's skills. As for the main agent, a
        // `SkillsMiddleware` among its own middleware takes the slot.
        let skills: Vec<String> = if agent.fork || agent.general_purpose {
            self.skills.clone()
        } else {
            agent.skills.clone()
        };
        let own_custom: Stack = if agent.fork {
            // `create_agent` rejects two middleware sharing a name, so one of
            // the spec replaces the inherited one in place.
            dedupe_by_name(main_custom.iter().cloned().chain(agent.middleware.iter().cloned()))
        } else if agent.general_purpose {
            main_custom.to_vec()
        } else {
            agent.middleware.clone()
        };
        let passed_skills = own_custom.iter().any(|m| m.name() == SKILLS_NAME);
        if !skills.is_empty() || passed_skills {
            stack.push(Arc::new(Skills::new(
                self.shared_backend(),
                skills.iter().map(String::as_str),
            )?));
        }
        stack.extend(Self::prompt_caching());
        if agent.fork && !self.memory.is_empty() {
            let memory =
                Memory::new(self.shared_backend(), names(&self.memory))?.with_cache_control(true);
            stack.push(Arc::new(memory));
        }
        stack.push(Arc::new(ModelRefusal));
        let mut matched = BTreeSet::new();
        let stack = if agent.general_purpose {
            let original = names_of(&stack);
            let stack = apply_excluded_middleware(stack, &profile, Some(&mut *main_matched));
            // Only middleware that takes one of its own slots, excluded ones
            // included; not what is specific to the main agent.
            let inheritable: Stack =
                own_custom.into_iter().filter(|m| original.contains(&m.name())).collect();
            let stack = apply_custom_middleware(stack, &inheritable, None)?;
            apply_excluded_middleware(stack, &profile, Some(&mut *main_matched))
        } else {
            let stack = apply_excluded_middleware(stack, &profile, Some(&mut matched));
            let stack = apply_custom_middleware(stack, &own_custom, Some(&core))?;
            let stack = apply_excluded_middleware(stack, &profile, Some(&mut matched));
            let own: BTreeSet<String> = profile
                .excluded_middleware
                .difference(&main_profile.excluded_middleware)
                .cloned()
                .collect();
            verify_excluded_middleware_coverage(&own, &matched)?;
            stack
        };
        let mut stack = stack;
        if !profile.excluded_tools.is_empty() {
            stack.push(Arc::new(ExcludedTools(profile.excluded_tools.clone())));
        }
        if let Some(fork_task) = fork_task {
            // The main agent's `task` sits right after its file tools; the
            // fork's does too, so both tool lists are in the same order.
            let at = stack
                .iter()
                .position(|m| m.name() == "FilesystemMiddleware")
                .map_or(0, |index| index + 1);
            stack.insert(at, Arc::new(fork_task));
        }

        // Tools: its own or the main agent's, with its profile's descriptions.
        let own_tools = agent.tools.take().unwrap_or_else(|| self.tools.clone());
        let agent_tools =
            apply_tool_description_overrides(&own_tools, &profile.tool_description_overrides);
        let approvals = agent.approve.clone().unwrap_or_else(|| self.approve.clone());

        // Python's `create_sub_agent`: approvals after its own stack, then
        // `UnsupportedContentMiddleware` unless it has one.
        let hitl = match self.interrupt_mode(&approvals) {
            Some(mode) if !stack.iter().any(|m| m.name() == HITL_NAME) => {
                Some(self.hitl(&stack, &agent_tools, &approvals, mode)?)
            }
            _ => None,
        };
        let has_hitl = hitl.is_some();
        stack.extend(hitl);
        if !stack.iter().any(|m| m.name() == UnsupportedContent.name()) {
            stack.push(Arc::new(UnsupportedContent));
        }

        let system = if agent.fork {
            main_system.clone()
        } else if agent.prompt_ready {
            SystemPrompt::Text(agent.system.clone())
        } else {
            SystemPrompt::Text(profile.apply_prompt(&agent.system))
        };
        let mut builder = self.base.clone().model(model).name(agent.name.clone());
        builder = match system {
            SystemPrompt::Text(text) => builder.system(text),
            SystemPrompt::Message(message) => builder.system_message(*message),
        };
        // Approval by code checks that the tools exist; leave out those this
        // subagent lacks.
        let mut available: BTreeSet<String> = BTreeSet::new();
        for middleware in &stack {
            available.extend(middleware.tools()?.iter().map(|t| t.definition().name.clone()));
        }
        available.extend(agent_tools.iter().map(|t| t.definition().name.clone()));
        for middleware in stack {
            builder = builder.shared_middleware(middleware);
        }
        for tool in agent_tools {
            builder = builder.agent_tool(tool);
        }
        if let Some(format) = agent.response_format.clone() {
            builder = builder.response_format(format);
        }
        if let Some(configure) = &self.state_schema {
            builder = configure(builder);
        }
        builder = if has_hitl {
            builder.approve_by_interrupt()
        } else {
            let approvals: Approvals =
                approvals.into_iter().filter(|(name, _)| available.contains(name)).collect();
            approve(builder, &approvals)
        };
        builder.build()
    }

    /// How calls needing approval pause the run, if they do: when asked
    /// for, or, as `HumanInTheLoopMiddleware(interrupt_on=...)` does, when
    /// tools are named without an approver.
    fn interrupt_mode(&self, approvals: &Approvals) -> Option<InterruptMode> {
        match self.approval {
            Approval::Interrupt => Some(InterruptMode::Batched),
            Approval::Approver => None,
            Approval::Deny => (!approvals.is_empty()).then_some(InterruptMode::Batched),
        }
    }

    /// The agent's `HumanInTheLoop`: the named tools with their decisions,
    /// and every other tool when it asks for approval itself. As Python's,
    /// it does not check that the named tools exist: a skill may disclose
    /// them later.
    fn hitl(
        &self,
        stack: &[Arc<dyn Middleware>],
        agent_tools: &[Arc<dyn AgentTool>],
        approvals: &Approvals,
        mode: InterruptMode,
    ) -> Result<Arc<dyn Middleware>> {
        let mut interrupt_on: Vec<(String, InterruptOnConfig)> = approvals
            .iter()
            .map(|(name, allowed)| {
                let config = match self.approve_configs.get(name) {
                    Some(config) => {
                        InterruptOnConfig { allowed_decisions: allowed.clone(), ..config.clone() }
                    }
                    None => InterruptOnConfig::new(allowed.iter().copied()),
                };
                (name.clone(), config)
            })
            .collect();
        let mut all = Vec::new();
        for middleware in stack {
            all.extend(middleware.tools()?);
        }
        all.extend(agent_tools.iter().cloned());
        for tool in all {
            let name = tool.definition().name.clone();
            if interrupt_on.iter().any(|(known, _)| *known == name) {
                continue;
            }
            let config = InterruptOnConfig::all()
                .with_when(move |request| tool.requires_approval(&request.call.args));
            interrupt_on.push((name, config));
        }
        Ok(Arc::new(HumanInTheLoop::new(interrupt_on)?.interrupt_mode(mode)))
    }
}

/// Middleware given to the builder.
#[derive(Clone)]
enum Custom {
    Ready(Arc<dyn Middleware>),
    /// Made with the agent's backend, Python's `BackendConsumer`.
    Bound(MakeMiddleware),
}

/// Makes middleware with the agent's backend.
type MakeMiddleware = Arc<dyn Fn(Arc<dyn Backend>) -> Arc<dyn Middleware> + Send + Sync>;

/// A system prompt as text or as a message with blocks.
#[derive(Clone)]
enum SystemPrompt {
    Text(String),
    Message(Box<Message>),
}

/// The name of `HumanInTheLoop`, of which an agent has one.
const HITL_NAME: &str = "HumanInTheLoopMiddleware";

/// How calls that need approval are decided.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Approval {
    /// Denied, unless tools are named to approve; then the run pauses.
    #[default]
    Deny,
    /// By the approver.
    Approver,
    /// The run pauses.
    Interrupt,
}

fn approve(mut builder: AgentBuilder, approvals: &Approvals) -> AgentBuilder {
    for (name, allowed) in approvals {
        builder = builder.approve_tool_with(name, allowed);
    }
    builder
}

fn names(names: &[String]) -> impl Iterator<Item = &str> {
    names.iter().map(String::as_str)
}

fn names_of(stack: &[Arc<dyn Middleware>]) -> BTreeSet<String> {
    stack.iter().map(|m| m.name()).collect()
}

/// Python's `list({m.name: m for m in middleware}.values())`: one per name,
/// at the first one's place, the last one with the name winning.
fn dedupe_by_name(middleware: impl IntoIterator<Item = Arc<dyn Middleware>>) -> Stack {
    let mut result: Stack = Vec::new();
    for m in middleware {
        let name = m.name();
        match result.iter_mut().find(|other| other.name() == name) {
            Some(slot) => *slot = m,
            None => result.push(m),
        }
    }
    result
}

/// Python's `_apply_custom_middleware`: middleware whose name is in `base`
/// replaces it in place (the last one with that name); the others land after
/// the last member of `core`, ahead of the tail, or at the end without
/// `core`. A `FilesystemMiddleware` that replaces one with rules gets those
/// rules, and fails when it has other ones.
fn apply_custom_middleware(
    base: Stack,
    custom: &[Arc<dyn Middleware>],
    core: Option<&BTreeSet<String>>,
) -> Result<Stack> {
    if custom.is_empty() {
        return Ok(base);
    }
    let current = names_of(&base);
    let mut replacements: BTreeMap<String, Arc<dyn Middleware>> = BTreeMap::new();
    let mut to_append: Stack = Vec::new();
    for m in custom {
        let name = m.name();
        if current.contains(&name) {
            replacements.insert(name, Arc::clone(m));
        } else {
            to_append.push(Arc::clone(m));
        }
    }
    let mut result: Stack = Vec::with_capacity(base.len());
    for m in base {
        let Some(replacement) = replacements.get(&m.name()) else {
            result.push(m);
            continue;
        };
        let own = (*m).as_any().downcast_ref::<Filesystem>();
        let new = (**replacement).as_any().downcast_ref::<Filesystem>();
        match (own, new) {
            (Some(own), Some(new)) if !own.permissions().is_empty() => {
                if !new.permissions().is_empty() && new.permissions() != own.permissions() {
                    return Err(langchain::Error::Config(
                        "FilesystemMiddleware permissions conflict with the agent permissions; \
                         use the same rules or omit middleware permissions."
                            .into(),
                    ));
                }
                result.push(Arc::new(new.with_permissions(own.permissions().clone())));
            }
            _ => result.push(Arc::clone(replacement)),
        }
    }
    match core {
        Some(core) if !to_append.is_empty() => {
            let at = result
                .iter()
                .rposition(|m| core.contains(&m.name()))
                .map_or(result.len(), |index| index + 1);
            result.splice(at..at, to_append);
        }
        _ => result.extend(to_append),
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Named(&'static str);

    #[async_trait::async_trait]
    impl Middleware for Named {
        fn name(&self) -> String {
            self.0.to_owned()
        }
    }

    fn stack(list: &[&'static str]) -> Stack {
        list.iter().map(|name| Arc::new(Named(name)) as Arc<dyn Middleware>).collect()
    }

    fn listed(stack: &[Arc<dyn Middleware>]) -> Vec<String> {
        stack.iter().map(|m| m.name()).collect()
    }

    #[test]
    fn custom_middleware_replaces_by_name_and_lands_after_the_core() {
        let core: BTreeSet<String> = ["A".to_owned(), "B".to_owned()].into();
        let merged =
            apply_custom_middleware(stack(&["A", "B", "Tail"]), &stack(&["New", "B"]), Some(&core))
                .unwrap();
        assert_eq!(listed(&merged), ["A", "B", "New", "Tail"]);
        let merged =
            apply_custom_middleware(stack(&["A", "Tail"]), &stack(&["New"]), None).unwrap();
        assert_eq!(listed(&merged), ["A", "Tail", "New"]);
        // No core member left: after the end.
        let none = BTreeSet::new();
        let merged =
            apply_custom_middleware(stack(&["Tail"]), &stack(&["New"]), Some(&none)).unwrap();
        assert_eq!(listed(&merged), ["Tail", "New"]);
        let deduped = dedupe_by_name(stack(&["X", "Y", "X"]));
        assert_eq!(listed(&deduped), ["X", "Y"]);
    }
}
