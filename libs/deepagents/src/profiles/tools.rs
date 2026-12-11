//! Tool visibility and descriptions of profiles: Python's
//! `_ToolExclusionMiddleware` and `_apply_tool_description_overrides`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{
    ExtendedModelResponse, Hook, HookKind, Hooks, Jump, Middleware, ModelRequest, NextModel,
    NextTool, ToolRequest,
};
use langchain::agents::{AgentState, AgentTool, StateSchema, ToolOutput, ToolRuntime};
use langchain::tools::ToolDefinition;
use langchain::{AiMessage, Result};
use langgraph::{Context, StreamTransformerFactory};
use serde_json::{Map, Value};

/// Hides tools from the model and refuses calls of them, Python's
/// `_ToolExclusionMiddleware`. It goes after the middleware that adds tools,
/// so it removes theirs too. Not a security boundary.
pub(crate) struct ExcludedTools(pub(crate) BTreeSet<String>);

#[async_trait]
impl Middleware for ExcludedTools {
    fn name(&self) -> String {
        "_ToolExclusionMiddleware".into()
    }

    fn hooks(&self) -> Hooks {
        Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if !self.0.is_empty() {
            request.chat.tools.retain(|tool| !self.0.contains(&tool.name));
        }
        next.run(request).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.0.contains(&request.call.name) {
            return Ok(ToolOutput::error(format!(
                "Error: {} is not available.",
                request.call.name
            )));
        }
        next.run(request).await
    }
}

/// A tool with another description.
struct Described {
    inner: Arc<dyn AgentTool>,
    definition: ToolDefinition,
}

#[async_trait]
impl AgentTool for Described {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self, args: &Value) -> bool {
        self.inner.requires_approval(args)
    }

    fn unbounded(&self) -> bool {
        self.inner.unbounded()
    }

    fn return_direct(&self) -> bool {
        self.inner.return_direct()
    }

    fn tags(&self) -> &[String] {
        self.inner.tags()
    }

    fn metadata(&self) -> Option<&Map<String, Value>> {
        self.inner.metadata()
    }

    fn response_format(&self) -> langchain::tools::ToolResponseFormat {
        self.inner.response_format()
    }

    fn extras(&self) -> Option<&Map<String, Value>> {
        self.inner.extras()
    }

    async fn call(&self, args: Value, runtime: ToolRuntime) -> Result<ToolOutput> {
        self.inner.call(args, runtime).await
    }
}

/// The tool with the description `overrides` gives for its name, or the
/// tool itself.
fn described(tool: Arc<dyn AgentTool>, overrides: &BTreeMap<String, String>) -> Arc<dyn AgentTool> {
    match overrides.get(&tool.definition().name) {
        Some(description) => {
            let mut definition = tool.definition().clone();
            definition.description.clone_from(description);
            Arc::new(Described { inner: tool, definition })
        }
        None => tool,
    }
}

/// Python's `_apply_tool_description_overrides`: the tools, with those that
/// `overrides` names wrapped to carry the new description. The tools given
/// are not changed.
pub fn apply_tool_description_overrides(
    tools: &[Arc<dyn AgentTool>],
    overrides: &BTreeMap<String, String>,
) -> Vec<Arc<dyn AgentTool>> {
    tools.iter().map(|tool| described(Arc::clone(tool), overrides)).collect()
}

/// The middleware with the descriptions `overrides` gives to the tools it
/// adds, as Python's `FilesystemMiddleware(custom_tool_descriptions=...)`
/// does for the file tools. Everything else is the middleware's own. With no
/// overrides, the middleware itself.
pub fn with_tool_descriptions(
    middleware: Arc<dyn Middleware>,
    overrides: &BTreeMap<String, String>,
) -> Arc<dyn Middleware> {
    if overrides.is_empty() {
        return middleware;
    }
    Arc::new(RedescribedTools { inner: middleware, overrides: overrides.clone() })
}

/// See [`with_tool_descriptions`].
struct RedescribedTools {
    inner: Arc<dyn Middleware>,
    overrides: BTreeMap<String, String>,
}

#[async_trait]
impl Middleware for RedescribedTools {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn hooks(&self) -> Hooks {
        self.inner.hooks()
    }

    fn tools(&self) -> Result<Vec<Arc<dyn AgentTool>>> {
        Ok(apply_tool_description_overrides(&self.inner.tools()?, &self.overrides))
    }

    fn transformers(&self) -> Vec<StreamTransformerFactory> {
        self.inner.transformers()
    }

    fn state_schema(&self) -> Result<Option<StateSchema>> {
        self.inner.state_schema()
    }

    fn can_jump_to(&self, hook: HookKind) -> Vec<Jump> {
        self.inner.can_jump_to(hook)
    }

    async fn before_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.inner.before_agent(state, context).await
    }

    async fn before_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.inner.before_model(state, context).await
    }

    async fn after_model(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.inner.after_model(state, context).await
    }

    async fn after_agent(&self, state: &AgentState, context: &Context) -> Result<Hook> {
        self.inner.after_agent(state, context).await
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.inner.wrap_model_call(request, next).await
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<ExtendedModelResponse> {
        self.inner.wrap_model_call_extended(request, next).await
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        self.inner.wrap_tool_call(request, next).await
    }
}
