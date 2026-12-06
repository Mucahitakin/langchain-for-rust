//! Typed closures as tools.

use std::future::Future;

use async_trait::async_trait;
use futures::future::BoxFuture;
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{Tool, ToolCommand, ToolDefinition, ToolRuntime};
use crate::{Error, Result};

type Handler =
    Box<dyn Fn(Value, ToolRuntime) -> BoxFuture<'static, Result<ToolCommand>> + Send + Sync>;

/// A tool made from an async closure with typed arguments.
///
/// The schema comes from the argument type, and arguments that do not
/// deserialize into it never reach the closure.
pub struct FnTool {
    definition: ToolDefinition,
    handler: Handler,
    requires_approval: bool,
    return_direct: bool,
}

impl FnTool {
    /// Creates a tool.
    pub fn new<A, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self>
    where
        A: DeserializeOwned + JsonSchema,
        F: Fn(A) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String>> + Send + 'static,
    {
        Self::with_runtime(name, description, move |args: A, _: ToolRuntime| function(args))
    }

    /// Creates a tool whose function returns its content and an artifact,
    /// LangChain's `@tool(response_format="content_and_artifact")`. The
    /// content is shown to the model; the artifact is kept in the
    /// [`ToolMessage`](crate::ToolMessage) only. Called through
    /// [`Tool::call`], it returns the content alone.
    pub fn content_and_artifact<A, F, Fut, T>(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self>
    where
        A: DeserializeOwned + JsonSchema,
        F: Fn(A) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<(String, T)>> + Send + 'static,
        T: Serialize,
    {
        Self::with_runtime(name, description, move |args: A, _: ToolRuntime| {
            let call = function(args);
            async move {
                let (content, artifact) = call.await?;
                ToolCommand::new(content).with_artifact(artifact)
            }
        })
    }

    /// Creates a tool that also gets the [`ToolRuntime`] of the run that
    /// calls it (the state, the run's context, a stream writer, and the
    /// runtime of the graph), and may return a [`ToolCommand`] that changes
    /// the state, LangChain's tool with a `runtime: ToolRuntime` parameter
    /// that returns a `Command`.
    ///
    /// Called outside a graph or agent, through [`Tool::call`], it gets an
    /// empty runtime, and changes to the state are dropped.
    pub fn with_runtime<A, F, Fut, O>(
        name: impl Into<String>,
        description: impl Into<String>,
        function: F,
    ) -> Result<Self>
    where
        A: DeserializeOwned + JsonSchema,
        F: Fn(A, ToolRuntime) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<O>> + Send + 'static,
        O: Into<ToolCommand>,
    {
        let definition = ToolDefinition::of::<A>(name, description)?;
        let handler: Handler =
            Box::new(move |args, runtime| match serde_json::from_value::<A>(args) {
                Ok(args) => {
                    let call = function(args, runtime);
                    Box::pin(async move { call.await.map(Into::into) })
                }
                Err(e) => {
                    let error =
                        Error::InvalidInput(format!("arguments do not match the schema: {e}"));
                    Box::pin(async move { Err(error) })
                }
            });
        Ok(Self { definition, handler, requires_approval: false, return_direct: false })
    }

    /// Requires approval before every call. Use it for anything with side effects.
    #[must_use]
    pub fn with_approval(mut self) -> Self {
        self.requires_approval = true;
        self
    }

    /// Ends the agent's run once this tool answered; see
    /// [`Tool::return_direct`].
    #[must_use]
    pub fn with_return_direct(mut self) -> Self {
        self.return_direct = true;
        self
    }
}

#[async_trait]
impl Tool for FnTool {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.requires_approval
    }

    fn return_direct(&self) -> bool {
        self.return_direct
    }

    async fn call(&self, args: Value) -> Result<String> {
        let command = (self.handler)(args, ToolRuntime::default()).await?;
        if command.is_error {
            return Err(Error::Tool(command.content));
        }
        Ok(command.content)
    }

    async fn call_with_runtime(&self, args: Value, runtime: ToolRuntime) -> Result<ToolCommand> {
        (self.handler)(args, runtime).await
    }
}
