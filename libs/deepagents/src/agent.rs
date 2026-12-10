//! Putting a deep agent together.

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::{Arc, OnceLock};

use langchain::agents::middleware::{
    AnthropicPromptCaching, HumanInTheLoop, InterruptOnConfig, Middleware, ModelRefusal, TodoList,
    UnsupportedModel,
};
use langchain::agents::{
    Agent, AgentBuilder, AgentLimits, AgentTool, DecisionKind, InterruptMode, PlainTool,
    ToolApprover,
};
use langchain::tools::ToolLimits;
use langchain::utils::OutputSchema;
use langchain::{ChatModel, Result, Tool};
use langgraph::{CheckpointSaver, Store};

use crate::backends::{Backend, StateBackend};
use crate::middleware::subagents::ForkTask;
use crate::middleware::{
    Completion, CompletionCallback, FILE_TOOLS, FileTools, Filesystem, Memory, Offload,
    PatchToolCalls, RubricMiddleware, Skills, SubAgent, SubAgents, Summarization,
    UnsupportedContent,
};
use crate::permissions::Permissions;
use crate::profiles::{ExcludedTools, HarnessProfile, harness_profile_for};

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
        system: None,
        tools: Vec::new(),
        backend: Arc::new(StateBackend),
        permissions: Permissions::default(),
        memory: Vec::new(),
        skills: Vec::new(),
        subagents: Vec::new(),
        general_purpose: true,
        dynamic: false,
        planning: false,
        summarization: true,
        summarize_at: None,
        max_input_tokens: None,
        middleware: Vec::new(),
        output_schema: None,
        approve: BTreeMap::new(),
        profile: HarnessProfile::default(),
        offload_binary: false,
        rubric: None,
        approval: Approval::Deny,
    }
}

/// Settings of a deep agent. Mistakes are reported by [`build`](Self::build).
#[derive(Clone)]
#[must_use]
pub struct DeepAgentBuilder {
    /// Settings shared with subagents.
    base: AgentBuilder,
    model: Arc<dyn ChatModel>,
    system: Option<String>,
    tools: Vec<Arc<dyn AgentTool>>,
    backend: Arc<dyn Backend>,
    permissions: Permissions,
    memory: Vec<String>,
    skills: Vec<String>,
    subagents: Vec<SubAgent>,
    general_purpose: bool,
    dynamic: bool,
    planning: bool,
    summarization: bool,
    summarize_at: Option<usize>,
    max_input_tokens: Option<usize>,
    middleware: Vec<Arc<dyn Middleware>>,
    output_schema: Option<OutputSchema>,
    approve: Approvals,
    /// Put over the registered profiles.
    profile: HarnessProfile,
    offload_binary: bool,
    rubric: Option<Arc<RubricMiddleware>>,
    approval: Approval,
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

    /// Adds a to-do list.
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

    /// Adds middleware inside the built-in ones.
    pub fn middleware(mut self, middleware: impl Middleware + 'static) -> Self {
        self.middleware.push(Arc::new(middleware));
        self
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

    /// Constrains the final answer.
    pub fn output_schema(mut self, schema: OutputSchema) -> Self {
        self.output_schema = Some(schema);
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

    /// Adds an agent built elsewhere as a subagent, like a compiled subagent in
    /// Python. It runs inside this one and is saved by this agent's
    /// checkpointer, so build it without a checkpointer of its own. It gets
    /// no file tools or settings from this builder.
    pub fn prebuilt_subagent(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
        agent: Agent,
    ) -> Self {
        let mut subagent = SubAgent::new(name, description, "");
        subagent.prebuilt = Some(agent);
        self.subagents.push(subagent);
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

    /// The registered profile of a model with this builder's over it.
    fn profile_for(&self, model: &dyn ChatModel) -> Result<HarnessProfile> {
        let mut profile = harness_profile_for(model);
        profile.merge(self.profile.clone());
        profile.check()?;
        Ok(profile)
    }

    /// Checks the settings and creates the agent.
    pub fn build(self) -> Result<Agent> {
        let profile = self.profile_for(&*self.model)?;
        let general = &profile.general_purpose_subagent;
        let mut subagents = self.subagents.clone();
        if self.general_purpose
            && general.enabled != Some(false)
            && !subagents.iter().any(|agent| agent.name == GENERAL_PURPOSE)
        {
            let description =
                general.description.clone().unwrap_or_else(|| GENERAL_PURPOSE_DESCRIPTION.into());
            // Its own prompt in the profile beats `base_system_prompt`; only the
            // suffix is put after it.
            let system = match &general.system_prompt {
                Some(own) => match &profile.system_prompt_suffix {
                    Some(suffix) => format!("{own}\n\n{suffix}"),
                    None => own.clone(),
                },
                None => profile.apply_prompt(GENERAL_PURPOSE_PROMPT),
            };
            let skills = self.skills.iter().map(String::as_str);
            let mut general =
                SubAgent::new(GENERAL_PURPOSE, description, system).with_skills(skills);
            general.prompt_ready = true;
            // First, as Python's `inline_subagents.insert(0, ...)`; the others
            // keep the order in which they were added.
            subagents.insert(0, general);
        }
        let forks: Vec<String> =
            subagents.iter().filter(|agent| agent.fork).map(|agent| agent.name.clone()).collect();

        // USER, then BASE and SUFFIX of the profile, as `create_deep_agent` does.
        let base = profile.apply_prompt("");
        let system = match &self.system {
            None => base,
            Some(user) if base.is_empty() => user.clone(),
            Some(user) => format!("{user}\n\n{base}"),
        };

        // Forks get the main agent's `task` tool, which refuses to delegate.
        let entries = subagents
            .iter()
            .map(|agent| (agent.name.as_str(), agent.description.as_str(), agent.fork));
        let task = crate::middleware::subagents::task_definition(entries)?;
        let target = Arc::new(OnceLock::new());
        let mut instructions = Vec::new();
        let subagents = subagents
            .into_iter()
            .map(|mut agent| {
                if let Some(prebuilt) = agent.prebuilt.take() {
                    return Ok((agent.name, agent.description, prebuilt));
                }
                if agent.fork {
                    let fork = ForkTask::new(task.clone(), Arc::clone(&target));
                    if let Some(own) = self.fork(&mut agent, &system, fork)? {
                        instructions.push((agent.name.clone(), own));
                    }
                }
                Ok((agent.name.clone(), agent.description.clone(), self.child(agent)?))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut main = SubAgent::new("", "", system);
        main.skills.clone_from(&self.skills);
        main.output_schema.clone_from(&self.output_schema);
        #[cfg(feature = "dynamic-subagents")]
        if self.dynamic && !subagents.is_empty() {
            let dynamic = crate::middleware::DynamicSubAgents::new(subagents.clone())?;
            main.middleware.push(Arc::new(dynamic));
        }
        #[cfg(not(feature = "dynamic-subagents"))]
        let _ = self.dynamic;
        let mut task_middleware = None;
        if !subagents.is_empty() && !profile.excludes("subagents") {
            let forks = forks.iter().map(String::as_str);
            let mut tool = SubAgents::new(subagents)?.with_forks(forks);
            for (name, text) in &instructions {
                tool = tool.with_fork_instructions(name, text.as_str());
            }
            let _ = target.set(tool.tool());
            main.middleware.push(Arc::new(tool.clone()));
            task_middleware = Some(tool);
        }
        if self.planning && !profile.excludes("todo_list") {
            main.middleware.push(Arc::new(TodoList));
        }
        main.middleware.extend(self.middleware.iter().cloned());
        if let Some(rubric) = &self.rubric {
            main.middleware.push(Arc::clone(rubric) as Arc<dyn Middleware>);
        }
        let agent = self.assemble(main, &self.memory, true, self.approve.clone())?;
        // As in Python, the private fields of the main agent's state are kept
        // from subagents.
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

    /// Makes a fork run like the main agent, as `create_deep_agent` does: the
    /// main agent's system prompt, so it reuses the cached prefix, its skills
    /// and memory, and the middleware the caller gave the main agent, which
    /// those of the fork replace by name. In Python the to-do list and the
    /// rubric are such middleware, so a fork has them too. Returns the fork's
    /// own prompt, which goes into the task message.
    fn fork(&self, agent: &mut SubAgent, system: &str, task: ForkTask) -> Result<Option<String>> {
        let own = std::mem::replace(&mut agent.system, system.to_owned());
        agent.prompt_ready = true;
        agent.skills.clone_from(&self.skills);
        let profile = self.profile_for(&**agent.model.as_ref().unwrap_or(&self.model))?;
        let mut middleware: Vec<Arc<dyn Middleware>> = Vec::new();
        if self.planning && !profile.excludes("todo_list") {
            middleware.push(Arc::new(TodoList));
        }
        middleware.extend(self.middleware.iter().cloned());
        if let Some(rubric) = &self.rubric {
            middleware.push(Arc::clone(rubric) as Arc<dyn Middleware>);
        }
        for extra in std::mem::take(&mut agent.middleware) {
            let name = extra.name();
            match middleware.iter_mut().find(|other| other.name() == name) {
                Some(slot) => *slot = extra,
                None => middleware.push(extra),
            }
        }
        // Python puts it right after the file tools.
        middleware.insert(0, Arc::new(task));
        agent.middleware = middleware;
        Ok(Some(own).filter(|own| !own.is_empty()))
    }

    fn child(&self, mut agent: SubAgent) -> Result<Agent> {
        if !agent.prompt_ready {
            let model = agent.model.as_ref().unwrap_or(&self.model);
            agent.system = self.profile_for(&**model)?.apply_prompt(&agent.system);
        }
        // A subagent may lack tools that the main agent has.
        let mut available: Vec<String> = FILE_TOOLS.map(str::to_owned).to_vec();
        for tool in agent.tools.as_ref().unwrap_or(&self.tools) {
            available.push(tool.definition().name.clone());
        }
        for middleware in &agent.middleware {
            available.extend(middleware.tools()?.iter().map(|t| t.definition().name.clone()));
        }
        if self.backend.as_sandbox().is_some() {
            available.push("execute".into());
        }
        let approvals = agent.approve.clone().unwrap_or_else(|| self.approve.clone());
        // Only forks read the main agent's memory.
        let memory = if agent.fork { self.memory.clone() } else { Vec::new() };
        let approvals =
            approvals.into_iter().filter(|(name, _)| available.iter().any(|a| a == name)).collect();
        self.assemble(agent, &memory, false, approvals)
    }

    /// Turns a description into an agent; what is missing comes from `self`.
    /// `main` tells the main agent from a subagent; `approvals` are the tools
    /// it has that need approval.
    fn assemble(
        &self,
        mut agent: SubAgent,
        memory: &[String],
        main: bool,
        approvals: Approvals,
    ) -> Result<Agent> {
        let model = agent.model.take().unwrap_or_else(|| Arc::clone(&self.model));
        let agent_tools = agent.tools.take().unwrap_or_else(|| self.tools.clone());
        let (stack, hitl) =
            self.stack(&mut agent, &model, &agent_tools, memory, main, &approvals)?;
        let mut builder = self.base.clone().model(model).system(agent.system.clone());
        for middleware in stack {
            builder = builder.shared_middleware(middleware);
        }
        for tool in agent_tools {
            builder = builder.agent_tool(tool);
        }
        if let Some(schema) = agent.output_schema {
            builder = builder.output_schema(schema);
        }
        builder = if hitl { builder.approve_by_interrupt() } else { approve(builder, &approvals) };
        builder.build()
    }

    /// The middleware of an agent, and whether it has the `HumanInTheLoop`
    /// asking about the tools that need approval.
    fn stack(
        &self,
        agent: &mut SubAgent,
        model: &Arc<dyn ChatModel>,
        agent_tools: &[Arc<dyn AgentTool>],
        memory: &[String],
        main: bool,
        approvals: &Approvals,
    ) -> Result<(Vec<Arc<dyn Middleware>>, bool)> {
        let model = Arc::clone(model);
        let profile = self.profile_for(&*model)?;
        let backend = || Arc::clone(&self.backend);
        let mut tools = FileTools::new(backend())
            .with_permissions(agent.permissions.take().unwrap_or_else(|| self.permissions.clone()));
        if self.offload_binary {
            tools = tools.with_offload_binary_content();
        }
        let offload = Offload::new(backend());
        // Python's `create_compiled_subagent` adds one to a subagent, last,
        // unless the subagent has its own.
        let own_unsupported_content =
            agent.middleware.iter().any(|m| m.name() == UnsupportedContent.name());

        let mut stack: Vec<Arc<dyn Middleware>> = Vec::new();
        if self.summarization && !profile.excludes("summarization") {
            // Given for the main model only; otherwise the model's profile.
            let window = self.max_input_tokens.filter(|_| Arc::ptr_eq(&model, &self.model));
            let mut summarization = Summarization::new(Arc::clone(&model), backend(), window);
            if let Some(tokens) = self.summarize_at {
                let trigger = crate::middleware::ContextSize::Tokens(tokens);
                summarization = summarization.with_trigger(Some(trigger));
            }
            stack.push(Arc::new(summarization));
        }
        if !profile.excludes("patch_tool_calls") {
            stack.push(Arc::new(PatchToolCalls));
        }
        if !profile.excludes("offload") {
            stack.push(Arc::new(offload));
        }
        stack.push(Arc::new(Filesystem::new(tools)));
        stack.extend(std::mem::take(&mut agent.middleware));
        stack.extend(profile.extra_middleware.iter().cloned());
        // As in Python: skills, prompt caching, then memory, whose prompt part
        // changes when the files do and so comes last.
        if !agent.skills.is_empty() && !profile.excludes("skills") {
            stack.push(Arc::new(Skills::new(backend(), names(&agent.skills))?));
        }
        if model.provider() == "anthropic" && !profile.excludes("anthropic_prompt_caching") {
            // The model can still be swapped by middleware; then nothing happens.
            let caching =
                AnthropicPromptCaching::new().with_unsupported_model(UnsupportedModel::Ignore);
            stack.push(Arc::new(caching));
        }
        if !memory.is_empty() && !profile.excludes("memory") {
            let memory = Memory::new(backend(), names(memory))?.with_cache_control(true);
            stack.push(Arc::new(memory));
        }
        // Python's `HumanInTheLoopMiddleware`: in the main agent after memory
        // (graph.py), in a subagent after its own middleware
        // (`create_compiled_subagent`); before `UnsupportedContent` in both.
        let hitl = match self.interrupt_mode(approvals) {
            Some(mode) if !stack.iter().any(|m| m.name() == HITL_NAME) => {
                Some(self.hitl(&stack, agent_tools, approvals, mode)?)
            }
            _ => None,
        };
        if main {
            stack.extend(hitl.clone());
            if !profile.excludes("unsupported_content") {
                stack.push(Arc::new(UnsupportedContent));
            }
        }
        // Last, as in Python, so a caller's `ModelFallback` catches refusals
        // first.
        if !profile.excludes("model_refusal") {
            stack.push(Arc::new(ModelRefusal));
        }
        // Python's `_ToolExclusionMiddleware`, after the others so excluded
        // tools are removed last (graph.py, main agent and subagents).
        if !profile.excluded_tools.is_empty() {
            stack.push(Arc::new(ExcludedTools(profile.excluded_tools.clone())));
        }
        if !main {
            stack.extend(hitl.clone());
            if !own_unsupported_content {
                stack.push(Arc::new(UnsupportedContent));
            }
        }
        Ok((stack, hitl.is_some()))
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
    /// and every other tool when it asks for approval itself.
    fn hitl(
        &self,
        stack: &[Arc<dyn Middleware>],
        agent_tools: &[Arc<dyn AgentTool>],
        approvals: &Approvals,
        mode: InterruptMode,
    ) -> Result<Arc<dyn Middleware>> {
        let mut interrupt_on: Vec<(String, InterruptOnConfig)> = approvals
            .iter()
            .map(|(name, allowed)| (name.clone(), InterruptOnConfig::new(allowed.iter().copied())))
            .collect();
        let mut all = Vec::new();
        for middleware in stack {
            all.extend(middleware.tools()?);
        }
        all.extend(agent_tools.iter().cloned());
        // As the agent builder checks.
        let known = |name: &String| all.iter().any(|tool| tool.definition().name == *name);
        if let Some(name) = approvals.keys().find(|name| !known(name)) {
            return Err(langchain::Error::Config(format!("there is no tool `{name}` to approve")));
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn names(stack: &[Arc<dyn Middleware>]) -> Vec<String> {
        stack.iter().map(|m| m.name()).collect()
    }

    #[test]
    fn stacks_end_like_python() {
        let model: Arc<dyn ChatModel> =
            Arc::new(langchain::testing::FakeChatModel::new(Vec::new()));
        let builder = create_deep_agent(Arc::clone(&model)).approve_tools(["write_file"]);
        let approvals = builder.approve.clone();
        let tools = Vec::new();
        let stack = |agent: &mut SubAgent, main: bool| {
            builder.stack(agent, &model, &tools, &[], main, &approvals).unwrap()
        };
        let tail = |stack: &[Arc<dyn Middleware>]| names(&stack[stack.len() - 3..]);

        // graph.py: `HumanInTheLoopMiddleware`, `UnsupportedContentMiddleware`,
        // `ModelRefusalMiddleware`.
        let (main, hitl) = stack(&mut SubAgent::new("main", "", ""), true);
        assert!(hitl);
        assert_eq!(
            tail(&main),
            ["HumanInTheLoopMiddleware", "UnsupportedContentMiddleware", "ModelRefusalMiddleware"]
        );
        // `create_compiled_subagent`: after the subagent's own stack, which
        // ends with `ModelRefusalMiddleware`.
        let (sub, _) = stack(&mut SubAgent::new("sub", "", ""), false);
        assert_eq!(
            tail(&sub),
            ["ModelRefusalMiddleware", "HumanInTheLoopMiddleware", "UnsupportedContentMiddleware"]
        );
        // Not added again when the subagent has its own.
        let mut own = SubAgent::new("own", "", "").with_middleware(Arc::new(UnsupportedContent));
        let (sub, _) = stack(&mut own, false);
        let count = names(&sub).iter().filter(|n| *n == "UnsupportedContentMiddleware").count();
        assert_eq!(count, 1);
        assert_eq!(names(&sub).last().map(String::as_str), Some("HumanInTheLoopMiddleware"));

        // Without tools to approve or an interrupt, the agent's own gate
        // decides and there is no `HumanInTheLoop`.
        // Python's `_ToolExclusionMiddleware`: after `ModelRefusalMiddleware`,
        // last in the main agent, before the `HumanInTheLoop` of a subagent.
        let profile = HarnessProfile {
            excluded_tools: ["ls".to_owned()].into(),
            ..HarnessProfile::default()
        };
        let excluding = create_deep_agent(Arc::clone(&model))
            .approve_tools(["write_file"])
            .harness_profile(profile);
        let stack = |agent: &mut SubAgent, main: bool| {
            excluding.stack(agent, &model, &tools, &[], main, &approvals).unwrap().0
        };
        let main = stack(&mut SubAgent::new("main", "", ""), true);
        let tail = |stack: &[Arc<dyn Middleware>], n: usize| names(&stack[stack.len() - n..]);
        assert_eq!(
            tail(&main, 2),
            ["ModelRefusalMiddleware".to_owned(), ExcludedTools(Default::default()).name()]
        );
        let sub = stack(&mut SubAgent::new("sub", "", ""), false);
        assert_eq!(
            tail(&sub, 4),
            [
                "ModelRefusalMiddleware".to_owned(),
                ExcludedTools(Default::default()).name(),
                "HumanInTheLoopMiddleware".to_owned(),
                "UnsupportedContentMiddleware".to_owned()
            ]
        );

        let plain = create_deep_agent(Arc::clone(&model));
        let (sub, hitl) = plain
            .stack(&mut SubAgent::new("sub", "", ""), &model, &tools, &[], false, &Approvals::new())
            .unwrap();
        assert!(!hitl);
        assert_eq!(
            names(&sub[sub.len() - 2..]),
            ["ModelRefusalMiddleware", "UnsupportedContentMiddleware"]
        );
    }
}
