//! Putting an agent together.

use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::tools::{Tool, ToolLimits};
use langchain_core::utils::OutputSchema;
use langchain_core::{ChatModel, Error, Message, Result};
use langgraph::{Cache, CheckpointSaver, CompileOptions, Store, StreamTransformerFactory};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::approval::{ApprovalMode, DecisionKind, InterruptMode};
use super::middleware::{HumanInTheLoop, InterruptOnConfig, Middleware};
use super::nodes::{self, Parts};
use super::structured::{ResponseFormat, StructuredSetup};
use super::typed_state;
use super::{Agent, AgentTool, PlainTool, StateSchema, ToolApprover};

/// Bounds on a run.
///
/// By default only the number of tools running at once is bounded: like
/// LangChain's `create_agent`, a run goes on until the model stops calling
/// tools or the graph's step limit (`recursion_limit`, 9 999 for agents)
/// is reached.
#[derive(Debug, Clone, Copy)]
pub struct AgentLimits {
    /// Most model calls; [`usize::MAX`], the default, for no limit. LangChain
    /// has no such limit; [`ModelCallLimit`](super::middleware::ModelCallLimit)
    /// is its way to set one.
    pub max_turns: usize,
    /// No further model call starts once this many tokens were used.
    pub max_total_tokens: Option<u64>,
    /// Most tools running at once.
    pub max_parallel_tools: usize,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self { max_turns: usize::MAX, max_total_tokens: None, max_parallel_tools: 8 }
    }
}

/// Settings of an [`Agent`]. Mistakes are reported by [`build`](Self::build).
#[derive(Clone)]
#[must_use]
pub struct AgentBuilder {
    model: Arc<dyn ChatModel>,
    system: Option<Message>,
    tools: Vec<Arc<dyn AgentTool>>,
    tool_limits: ToolLimits,
    middleware: Vec<Arc<dyn Middleware>>,
    approval: ApprovalMode,
    approve_tools: BTreeMap<String, Vec<DecisionKind>>,
    limits: AgentLimits,
    response_format: Option<ResponseFormat>,
    /// The declared extra state, or why it cannot be one.
    state_schema: Option<std::result::Result<StateSchema, String>>,
    /// The type of the run's context, with its name for errors.
    context_schema: Option<(TypeId, &'static str)>,
    name: Option<String>,
    options: CompileOptions,
    transformers: Vec<StreamTransformerFactory>,
    /// Metadata of every run, laid over the agent's own.
    metadata: serde_json::Map<String, serde_json::Value>,
    debug: bool,
    /// The snapshot frequency of `messages` kept in a `DeltaChannel`.
    delta_messages: Option<usize>,
}

impl AgentBuilder {
    pub(super) fn new(model: Arc<dyn ChatModel>) -> Self {
        Self {
            model,
            system: None,
            tools: Vec::new(),
            tool_limits: ToolLimits::default(),
            middleware: Vec::new(),
            approval: ApprovalMode::default(),
            approve_tools: BTreeMap::new(),
            limits: AgentLimits::default(),
            response_format: None,
            state_schema: None,
            context_schema: None,
            name: None,
            options: CompileOptions::default(),
            transformers: Vec::new(),
            metadata: serde_json::Map::new(),
            debug: false,
            delta_messages: None,
        }
    }

    /// Replaces the model.
    pub fn model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.model = model;
        self
    }

    /// Sets the system prompt, Python's `system_prompt` as a string: a system
    /// message with this text, sent before the conversation of every model
    /// call (even if empty, as in Python). It is not part of the saved
    /// conversation.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system = Some(Message::system(text));
        self
    }

    /// Sets the system message, Python's `system_prompt` as a
    /// `SystemMessage`, for example one made of content blocks with
    /// Anthropic's `cache_control` (see [`Message::system_blocks`]). Another
    /// kind of message becomes a system message with its text.
    pub fn system_message(mut self, message: Message) -> Self {
        self.system = Some(match message {
            system @ Message::System { .. } => system,
            other => Message::system(other.text()),
        });
        self
    }

    /// Adds a tool.
    pub fn tool(self, tool: impl Tool + 'static) -> Self {
        self.agent_tool(Arc::new(PlainTool::new(Arc::new(tool))))
    }

    /// Adds several tools, such as those of an MCP server.
    pub fn tools<T: Tool + 'static>(self, tools: impl IntoIterator<Item = T>) -> Self {
        tools.into_iter().fold(self, Self::tool)
    }

    /// Adds a tool with access to the run.
    pub fn agent_tool(mut self, tool: Arc<dyn AgentTool>) -> Self {
        self.tools.push(tool);
        self
    }

    /// Bounds each tool call.
    pub fn tool_limits(mut self, limits: ToolLimits) -> Self {
        self.tool_limits = limits;
        self
    }

    /// Adds middleware. The first one added is the outermost.
    pub fn middleware(self, middleware: impl Middleware + 'static) -> Self {
        self.shared_middleware(Arc::new(middleware))
    }

    /// Like [`middleware`](Self::middleware), for middleware used elsewhere too.
    pub fn shared_middleware(mut self, middleware: Arc<dyn Middleware>) -> Self {
        self.middleware.push(middleware);
        self
    }

    /// Requires approval for every call of these tools, LangChain's
    /// `HumanInTheLoopMiddleware(interrupt_on={name: True})`. Without an
    /// [`approver`](Self::approver) the run pauses through an interrupt, as
    /// with [`approve_by_interrupt`](Self::approve_by_interrupt), which needs
    /// a checkpointer: the agent then gets a
    /// [`HumanInTheLoop`] middleware, the outermost, with the default
    /// description and edit notice. Add one yourself for other settings.
    pub fn approve_tools<'a>(mut self, names: impl IntoIterator<Item = &'a str>) -> Self {
        for name in names {
            self.approve_tools.insert(name.to_owned(), DecisionKind::all());
        }
        self
    }

    /// Requires approval for every call of this tool and limits what the
    /// reviewer may decide, for example only approve or reject. Applies to
    /// approval through interrupts; an [`approver`](Self::approver) only
    /// allows or denies.
    pub fn approve_tool_with(mut self, name: &str, allowed: &[DecisionKind]) -> Self {
        self.approve_tools.insert(name.to_owned(), allowed.to_vec());
        self
    }

    /// Lets code approve calls that need it instead of a person. Without
    /// it, calls of the tools named with [`approve_tools`](Self::approve_tools)
    /// or [`approve_tool_with`](Self::approve_tool_with) pause the run
    /// through an interrupt, as in LangChain; calls of tools that only ask
    /// for approval themselves ([`AgentTool::requires_approval`]) are denied
    /// unless approval is through an interrupt.
    pub fn approver(mut self, approver: Arc<dyn ToolApprover>) -> Self {
        self.approval = ApprovalMode::Ask(approver);
        self
    }

    /// Pauses the run when calls need approval, through a [`HumanInTheLoop`]
    /// middleware added as the outermost one, which asks about the tools
    /// named with [`approve_tools`](Self::approve_tools) or
    /// [`approve_tool_with`](Self::approve_tool_with) and the calls of tools
    /// that ask for approval themselves ([`AgentTool::requires_approval`]).
    /// Requires a checkpointer, here or in the agent this one is part of. See
    /// [`Agent::decide`].
    pub fn approve_by_interrupt(mut self) -> Self {
        self.approval = ApprovalMode::Interrupt(InterruptMode::Batched);
        self
    }

    /// Like [`approve_by_interrupt`](Self::approve_by_interrupt), choosing
    /// whether a reply's calls are asked about together or one by one.
    pub fn approve_by_interrupt_with(mut self, mode: InterruptMode) -> Self {
        self.approval = ApprovalMode::Interrupt(mode);
        self
    }

    /// Sets the limits.
    pub fn limits(mut self, limits: AgentLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Constrains the final answer through the provider; read it with
    /// [`AgentOutcome::parse`](super::AgentOutcome::parse). The same as
    /// [`response_format`](Self::response_format) with
    /// [`ResponseFormat::Provider`].
    pub fn output_schema(self, schema: OutputSchema) -> Self {
        self.response_format(ResponseFormat::Provider(schema.into()))
    }

    /// Asks for a structured final answer; read it with
    /// [`AgentOutcome::parse`](super::AgentOutcome::parse). An
    /// [`OutputSchema`] alone picks the strategy that suits the model.
    pub fn response_format(mut self, format: impl Into<ResponseFormat>) -> Self {
        self.response_format = Some(format.into());
        self
    }

    /// Declares the agent's extra state, LangChain's `stateSchema`. The fields
    /// of `S` are top-level entries of [`AgentState::data`](super::AgentState::data):
    /// start a run with them through
    /// [`Agent::invoke_with_state`](super::Agent::invoke_with_state), change
    /// them with [`AgentUpdate::set_state`](super::AgentUpdate::set_state) from
    /// middleware and tools, and read them with
    /// [`AgentState::extra`](super::AgentState::extra) or
    /// [`AgentOutcome::extra`](super::AgentOutcome::extra). Missing fields
    /// read as in `S::default()`.
    ///
    /// [`build`](Self::build) fails when `S` is not a struct with named fields,
    /// declares a [reserved](super::RESERVED_STATE_KEYS) field, or declares a
    /// field that middleware also declares with a different schema.
    pub fn state_schema<S>(mut self) -> Self
    where
        S: Serialize + DeserializeOwned + JsonSchema + Default + Send + Sync + 'static,
    {
        let schema = StateSchema::of::<S>().and_then(|schema| {
            // The default has to be an object too, or nothing could be stored.
            typed_state::fields(&S::default())?;
            Ok(schema)
        });
        self.state_schema = Some(schema.map_err(|e| match e {
            Error::Config(message) | Error::InvalidInput(message) => message,
            other => other.to_string(),
        }));
        self
    }

    /// Keeps the conversation in a
    /// [`DeltaChannel`](langgraph::channels::DeltaChannel) with LangGraph's
    /// `_messages_delta_reducer`, which saves the whole conversation only
    /// every `snapshot_frequency` updates and otherwise only the new
    /// messages: Python's `messages` of `deepagents.graph.DeepAgentState`
    /// (`snapshot_frequency=50`), passed as the `state_schema` of
    /// `create_agent`. [`build`](Self::build) fails for 0.
    pub fn delta_messages(mut self, snapshot_frequency: usize) -> Self {
        self.delta_messages = Some(snapshot_frequency);
        self
    }

    /// Saves conversations.
    pub fn checkpointer(mut self, saver: Arc<dyn CheckpointSaver>) -> Self {
        self.options.checkpointer = Some(saver);
        self
    }

    /// Offers long-term memory to tools and middleware.
    pub fn store(mut self, store: Arc<dyn Store>) -> Self {
        self.options.store = Some(store);
        self
    }

    /// Declares the type of the run's context, LangChain's `context_schema`:
    /// data that is passed to each run with
    /// [`RunConfig::with_context`](langgraph::RunConfig::with_context) and
    /// never saved, such as the current user. Tools read it with
    /// [`ToolRuntime::run_context`](super::ToolRuntime::run_context) (or
    /// [`ToolRuntime::context`](langchain_core::tools::ToolRuntime::context)
    /// for a plain tool) and middleware with
    /// [`Context::context`](langgraph::Context::context). A run whose
    /// context has another type fails; a run without one is allowed, as in
    /// LangChain.
    pub fn context_schema<C: Send + Sync + 'static>(mut self) -> Self {
        self.context_schema = Some((TypeId::of::<C>(), std::any::type_name::<C>()));
        self
    }

    /// Pauses the run before these steps, LangChain's `interrupt_before`;
    /// continue with [`Agent::resume`](super::Agent::resume) and
    /// [`Input::Continue`](langgraph::Input::Continue). The steps are named
    /// as in Python: `model`, `tools` (if the agent has tools), and
    /// `"{name}.{hook}"` for each hook of each middleware (see
    /// [`Middleware::name`] and [`Middleware::hooks`]), such as
    /// `"SummarizationMiddleware.before_model"`; approval through interrupts
    /// adds `"HumanInTheLoopMiddleware.after_model"`. Requires a
    /// checkpointer, here or in the graph around the agent, and is ignored
    /// when the agent runs inside another graph.
    pub fn interrupt_before<'a>(mut self, nodes: impl IntoIterator<Item = &'a str>) -> Self {
        self.options.interrupt_before.extend(nodes.into_iter().map(str::to_owned));
        self
    }

    /// Pauses the run after these steps, LangChain's `interrupt_after`; see
    /// [`interrupt_before`](Self::interrupt_before).
    pub fn interrupt_after<'a>(mut self, nodes: impl IntoIterator<Item = &'a str>) -> Self {
        self.options.interrupt_after.extend(nodes.into_iter().map(str::to_owned));
        self
    }

    /// Changes the events of every v3 stream
    /// ([`Agent::stream_events_v3`](super::Agent::stream_events_v3)),
    /// Python's `transformers` of `create_agent`; see
    /// [`StreamTransformer`](langgraph::StreamTransformer).
    /// They run after those of the middleware
    /// ([`Middleware::transformers`]), in the order given; a factory given
    /// twice, here or by middleware, runs once.
    pub fn transformer(mut self, factory: StreamTransformerFactory) -> Self {
        self.transformers.push(factory);
        self
    }

    /// Names the agent, LangChain's `name`: the name of its runs in events,
    /// the metadata `lc_agent_name` of everything in them, and the
    /// [`name`](langchain_core::AiMessage::name) of every reply of its model
    /// (set before `wrap_model_call` middleware sees the reply, as in Python).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Keeps the results of steps with a cache policy, LangChain's `cache`,
    /// passed to `compile`. The agent's own steps have none, as in Python.
    pub fn cache(mut self, cache: Arc<dyn Cache>) -> Self {
        self.options.cache = Some(cache);
        self
    }

    /// Prints the updates and values of every run as it goes, LangChain's
    /// `debug=True`; see [`Agent::invoke`](super::Agent::invoke).
    pub fn debug(mut self, debug: bool) -> Self {
        self.debug = debug;
        self
    }

    /// Adds metadata to every run, as Python's `.with_config({"metadata":
    /// ...})` on the agent does: laid over the agent's own
    /// (`ls_integration`, and `lc_agent_name` when it has a
    /// [`name`](Self::name)), and under that of the run's config.
    pub fn metadata(mut self, key: impl Into<String>, value: impl Into<serde_json::Value>) -> Self {
        self.metadata.insert(key.into(), value.into());
        self
    }

    /// Checks the settings and creates the agent.
    pub fn build(self) -> Result<Agent> {
        let mut state_schema = StateSchema::default();
        let mut owners = BTreeMap::new();
        if let Some(declared) = &self.state_schema {
            let declared = declared.clone().map_err(Error::Config)?;
            state_schema.merge(&declared, "the agent", &mut owners)?;
        }
        let mut middleware = self.middleware;
        // Python's `available_tools = middleware_tools + regular_tools`: the
        // tools of the middleware, in its order, then the agent's own.
        let mut all = Vec::new();
        for middleware in &middleware {
            all.extend(middleware.tools()?);
        }
        all.extend(self.tools);
        let known = |name: &String| all.iter().any(|tool| tool.definition().name == *name);
        if let Some(name) = self.approve_tools.keys().find(|name| !known(name)) {
            return Err(Error::Config(format!("there is no tool `{name}` to approve")));
        }
        // Like `HumanInTheLoopMiddleware(interrupt_on=...)`: naming tools to
        // approve without an approver asks a person through an interrupt.
        let approval = match self.approval {
            ApprovalMode::Deny if !self.approve_tools.is_empty() => {
                ApprovalMode::Interrupt(InterruptMode::Batched)
            }
            other => other,
        };
        let mut approve_tools = self.approve_tools;
        // A `HumanInTheLoop` the caller added asks instead: a second one would
        // share its name, which Python refuses.
        let own_hitl = "HumanInTheLoopMiddleware";
        let has_hitl = middleware.iter().any(|middleware| middleware.name() == own_hitl);
        if has_hitl && !approve_tools.is_empty() {
            return Err(Error::Config(format!(
                "the agent already has a `{own_hitl}`: name the tools to approve in its \
                 `interrupt_on` instead of with `approve_tools`"
            )));
        }
        if let ApprovalMode::Interrupt(mode) = &approval
            && !has_hitl
        {
            let mut interrupt_on: Vec<(String, InterruptOnConfig)> =
                std::mem::take(&mut approve_tools)
                    .into_iter()
                    .map(|(name, allowed)| (name, InterruptOnConfig::new(allowed)))
                    .collect();
            // Tools that ask for approval themselves are asked about when they do.
            for tool in &all {
                let name = tool.definition().name.clone();
                if interrupt_on.iter().any(|(known, _)| *known == name) {
                    continue;
                }
                let tool = Arc::clone(tool);
                let config = InterruptOnConfig::all()
                    .with_when(move |request| tool.requires_approval(&request.call.args));
                interrupt_on.push((name, config));
            }
            let hitl = HumanInTheLoop::new(interrupt_on)?.interrupt_mode(*mode);
            middleware.insert(0, Arc::new(hitl));
        }
        for (index, middleware) in middleware.iter().enumerate() {
            if let Some(declared) = middleware.state_schema()? {
                state_schema.merge(
                    &declared,
                    &format!("middleware #{}", index + 1),
                    &mut owners,
                )?;
            }
        }
        let mut tools: BTreeMap<String, Arc<dyn AgentTool>> = BTreeMap::new();
        // The order of Python's `ToolNode.tools_by_name`.
        let mut tool_order = Vec::new();
        for tool in all {
            tool.definition().validate()?;
            let name = tool.definition().name.clone();
            if tools.insert(name.clone(), tool).is_some() {
                return Err(Error::Config(format!("two tools are named `{name}`")));
            }
            tool_order.push(name);
        }
        // Python's `create_agent` makes a `ToolNode` when there are tools or
        // some middleware wraps tool calls.
        let wraps = middleware.iter().any(|middleware| middleware.hooks().wrap_tool_call);
        let names: std::collections::BTreeSet<&str> = tools.keys().map(String::as_str).collect();
        let structured = StructuredSetup::new(self.response_format, &names)?;
        let layout =
            nodes::Layout::new(&middleware, !tools.is_empty() || wraps, structured.has_tools())?;
        let names = layout.nodes();
        let steps = self.options.interrupt_before.iter().chain(&self.options.interrupt_after);
        if let Some(step) = steps.into_iter().find(|step| !names.contains(step)) {
            return Err(Error::Config(format!(
                "an agent has no step `{step}` to interrupt; it has {}",
                names.join(", ")
            )));
        }
        // Python's `_dedupe_transformers`: by identity, in order.
        let mut options = self.options;
        let declared = middleware.iter().flat_map(|middleware| middleware.transformers());
        for factory in declared.chain(self.transformers) {
            if !options.transformers.iter().any(|known| Arc::ptr_eq(known, &factory)) {
                options.transformers.push(factory);
            }
        }
        let parts = Parts {
            model: self.model,
            system: self.system,
            // In the order they were given, as Python binds them.
            definitions: tool_order
                .iter()
                .filter_map(|name| tools.get(name))
                .map(|tool| tool.definition().clone())
                .collect(),
            tools,
            tool_order,
            tool_limits: self.tool_limits,
            middleware,
            approval,
            approve_tools,
            limits: self.limits,
            structured,
            context_schema: self.context_schema,
            name: self.name.clone(),
            layout,
        };
        let defaults = super::agent::default_config(self.name.as_deref(), self.metadata);
        // Python's `graph.with_config(config)` of `create_agent`: also when
        // the graph runs inside another, such as a subagent, it has its
        // metadata and, when named, its run name.
        let mut bound = defaults.clone();
        if let Some(name) = &self.name {
            bound = bound.with_run_name(name.clone());
        }
        if self.delta_messages == Some(0) {
            // Python's `ValueError` of `DeltaChannel`.
            return Err(Error::Value("snapshot_frequency must be a positive int, got 0".into()));
        }
        let channels = super::state::agent_channels(&state_schema, self.delta_messages);
        let graph = nodes::build(parts, options, channels)?.with_config(bound);
        Ok(Agent {
            graph,
            max_parallel_tools: self.limits.max_parallel_tools,
            visibility: Arc::new(super::agent::Visibility::new(&state_schema)),
            state_schema: Arc::new(state_schema),
            defaults: Arc::new(defaults),
            debug: self.debug,
            name: self.name,
        })
    }
}
