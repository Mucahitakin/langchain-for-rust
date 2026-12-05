//! Tools that can see and change the agent's state.

use std::future::Future;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::BoxFuture;
use langchain_core::tools::{Tool, ToolDefinition};
use langchain_core::{Error, Result};
use langgraph::Context;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{AgentState, AgentUpdate};

/// What a tool knows about the run it is part of.
#[derive(Clone)]
pub struct ToolRuntime {
    /// State before the tools of this turn started.
    pub state: Arc<AgentState>,
    /// The graph, for interrupts, events, long-term memory, and nested graphs.
    pub context: Context,
    /// Identifier of the call, chosen by the provider or the model.
    pub call_id: String,
}

impl ToolRuntime {
    /// Reports progress of this call to whoever streams the run with
    /// [`StreamMode::Tools`](langgraph::StreamMode::Tools), as
    /// [`EventKind::ToolProgress`](langgraph::EventKind::ToolProgress).
    pub fn progress(&self, data: impl Serialize) -> Result<()> {
        self.context.tool_progress_for(&self.call_id, data)
    }

    /// Reads the typed extra state; see [`AgentState::extra`]. To change it,
    /// return an update made with [`AgentUpdate::set_state`] through
    /// [`ToolOutput::with_update`].
    pub fn extra<S>(&self) -> Result<S>
    where
        S: DeserializeOwned + Serialize + JsonSchema + Default,
    {
        self.state.extra()
    }
}

/// Result of a tool.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolOutput {
    /// Shown to the model.
    pub content: String,
    /// Whether the call failed.
    pub is_error: bool,
    /// Whether trying again could help.
    pub retryable: bool,
    /// Change to the agent's state.
    pub update: AgentUpdate,
}

impl ToolOutput {
    /// A failure the model can react to.
    pub fn error(content: impl Into<String>) -> Self {
        Self { content: content.into(), is_error: true, ..Self::default() }
    }

    /// Also changes the state.
    #[must_use]
    pub fn with_update(mut self, update: AgentUpdate) -> Self {
        self.update = update;
        self
    }
}

impl From<String> for ToolOutput {
    fn from(content: String) -> Self {
        Self { content, ..Self::default() }
    }
}

/// A tool with access to the run. Plain [`Tool`]s work in agents as well.
#[async_trait]
pub trait AgentTool: Send + Sync {
    /// Description sent to the model.
    fn definition(&self) -> &ToolDefinition;

    /// Whether this call must be approved first. The arguments are unchecked.
    fn requires_approval(&self, args: &Value) -> bool {
        let _ = args;
        false
    }

    /// Whether the agent's time limit for tools does not apply, because the tool
    /// has limits of its own.
    fn unbounded(&self) -> bool {
        false
    }

    /// Runs the tool. Implementations must validate `args`.
    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput>;
}

/// A plain tool as an [`AgentTool`].
pub struct PlainTool(Arc<dyn Tool>);

impl PlainTool {
    /// Wraps a tool.
    pub fn new(tool: Arc<dyn Tool>) -> Self {
        Self(tool)
    }
}

#[async_trait]
impl AgentTool for PlainTool {
    fn definition(&self) -> &ToolDefinition {
        self.0.definition()
    }

    fn requires_approval(&self, _: &Value) -> bool {
        self.0.requires_approval()
    }

    async fn call(&self, args: Value, _: ToolRuntime) -> Result<ToolOutput> {
        self.0.call(args).await.map(ToolOutput::from)
    }
}

type Handler =
    Box<dyn Fn(Value, ToolRuntime) -> BoxFuture<'static, Result<ToolOutput>> + Send + Sync>;

/// An [`AgentTool`] made from an async closure with typed arguments.
pub struct FnAgentTool {
    definition: ToolDefinition,
    handler: Handler,
    requires_approval: bool,
}

impl FnAgentTool {
    /// Creates a tool.
    pub fn new<A, F, Fut, O>(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self>
    where
        A: DeserializeOwned + JsonSchema,
        F: Fn(A, ToolRuntime) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
        O: Into<ToolOutput>,
    {
        let handler: Handler = Box::new(move |args, runtime| {
            let call = serde_json::from_value::<A>(args).map(|args| function(args, runtime));
            Box::pin(async move {
                let call = call.map_err(|e| {
                    Error::InvalidInput(format!("arguments do not match the schema: {e}"))
                })?;
                Ok(call.await?.into())
            })
        });
        let definition = ToolDefinition::of::<A>(name, description)?;
        Ok(Self { definition, handler, requires_approval: false })
    }

    /// Requires approval before every call.
    #[must_use]
    pub fn with_approval(mut self) -> Self {
        self.requires_approval = true;
        self
    }
}

#[async_trait]
impl AgentTool for FnAgentTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self, _: &Value) -> bool {
        self.requires_approval
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        (self.handler)(args, runtime).await
    }
}
