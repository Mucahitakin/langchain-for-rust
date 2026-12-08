//! Putting an agent together.

use std::any::TypeId;
use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::tools::{Tool, ToolLimits};
use langchain_core::utils::OutputSchema;
use langchain_core::{ChatModel, Error, Result};
use langgraph::{CheckpointSaver, CompileOptions, Store, StreamTransformerFactory};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::approval::{ApprovalMode, DecisionKind, InterruptMode};
use super::middleware::Middleware;
use super::nodes::{self, Parts};
use super::structured::{ResponseFormat, Structured};
use super::typed_state;
use super::{Agent, AgentTool, PlainTool, StateSchema, ToolApprover};

/// Bounds on a run.
#[derive(Debug, Clone, Copy)]
pub struct AgentLimits {
    /// Most model calls.
    pub max_turns: usize,
    /// No further model call starts once this many tokens were used.
    pub max_total_tokens: Option<u64>,
    /// Most tools running at once.
    pub max_parallel_tools: usize,
}

impl Default for AgentLimits {
    fn default() -> Self {
        Self { max_turns: 10, max_total_tokens: None, max_parallel_tools: 8 }
    }
}

/// Settings of an [`Agent`]. Mistakes are reported by [`build`](Self::build).
#[derive(Clone)]
#[must_use]
pub struct AgentBuilder {
    model: Arc<dyn ChatModel>,
    system: Option<String>,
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
        }
    }

    /// Replaces the model.
    pub fn model(mut self, model: Arc<dyn ChatModel>) -> Self {
        self.model = model;
        self
    }

    /// Sets the system prompt. It is not part of the saved conversation.
    pub fn system(mut self, text: impl Into<String>) -> Self {
        self.system = Some(text.into());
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

    /// Requires approval for every call of these tools.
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

    /// Lets code approve calls that need it. Without this or
    /// [`approve_by_interrupt`](Self::approve_by_interrupt) they are denied.
    pub fn approver(mut self, approver: Arc<dyn ToolApprover>) -> Self {
        self.approval = ApprovalMode::Ask(approver);
        self
    }

    /// Pauses the run when calls need approval. Requires a checkpointer, here or
    /// in the agent this one is part of. See [`Agent::decide`].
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
        self.response_format(ResponseFormat::Provider(schema))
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

    /// Checks the settings and creates the agent.
    pub fn build(self) -> Result<Agent> {
        let mut state_schema = StateSchema::default();
        let mut owners = BTreeMap::new();
        if let Some(declared) = &self.state_schema {
            let declared = declared.clone().map_err(Error::Config)?;
            state_schema.merge(&declared, "the agent", &mut owners)?;
        }
        for (index, middleware) in self.middleware.iter().enumerate() {
            if let Some(declared) = middleware.state_schema()? {
                state_schema.merge(
                    &declared,
                    &format!("middleware #{}", index + 1),
                    &mut owners,
                )?;
            }
        }
        let mut all = self.tools;
        for middleware in &self.middleware {
            all.extend(middleware.tools()?);
        }
        let mut tools: BTreeMap<String, Arc<dyn AgentTool>> = BTreeMap::new();
        for tool in all {
            tool.definition().validate()?;
            let name = tool.definition().name.clone();
            if tools.insert(name.clone(), tool).is_some() {
                return Err(Error::Config(format!("two tools are named `{name}`")));
            }
        }
        if let Some(name) = self.approve_tools.keys().find(|name| !tools.contains_key(*name)) {
            return Err(Error::Config(format!("there is no tool `{name}` to approve")));
        }
        let layout = nodes::Layout::new(&self.middleware, &self.approval, !tools.is_empty())?;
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
        let declared = self.middleware.iter().flat_map(|middleware| middleware.transformers());
        for factory in declared.chain(self.transformers) {
            if !options.transformers.iter().any(|known| Arc::ptr_eq(known, &factory)) {
                options.transformers.push(factory);
            }
        }
        let names = tools.keys().map(String::as_str).collect();
        let structured = Structured::resolve(self.response_format, &*self.model, &names)?;
        let parts = Parts {
            model: self.model,
            system: self.system.into_iter().collect(),
            // In a stable order, which keeps provider prompt caches valid.
            definitions: tools.values().map(|tool| tool.definition().clone()).collect(),
            tools,
            tool_limits: self.tool_limits,
            middleware: self.middleware,
            approval: self.approval,
            approve_tools: self.approve_tools,
            limits: self.limits,
            response_tools: structured.tools(),
            structured,
            context_schema: self.context_schema,
            name: self.name.clone(),
            layout,
        };
        let graph = nodes::build(parts, options)?;
        Ok(Agent {
            graph,
            max_parallel_tools: self.limits.max_parallel_tools,
            state_schema: Arc::new(state_schema),
            name: self.name,
        })
    }
}
