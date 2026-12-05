//! Putting an agent together.

use std::collections::BTreeMap;
use std::sync::Arc;

use langchain_core::tools::{Tool, ToolLimits};
use langchain_core::utils::OutputSchema;
use langchain_core::{ChatModel, Error, Result};
use langgraph::{CheckpointSaver, CompileOptions, Store};

use super::approval::{ApprovalMode, DecisionKind, InterruptMode};
use super::middleware::Middleware;
use super::nodes::{self, Parts};
use super::structured::{ResponseFormat, Structured};
use super::{Agent, AgentTool, PlainTool, ToolApprover};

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
    options: CompileOptions,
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
            options: CompileOptions::default(),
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

    /// Checks the settings and creates the agent.
    pub fn build(self) -> Result<Agent> {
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
        };
        let graph = nodes::build(parts, self.options)?;
        Ok(Agent { graph, max_parallel_tools: self.limits.max_parallel_tools })
    }
}
