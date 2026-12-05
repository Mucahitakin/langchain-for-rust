//! Typed closures as tools.

use std::future::Future;

use async_trait::async_trait;
use futures::future::BoxFuture;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{Tool, ToolDefinition};
use crate::{Error, Result};

type Handler = Box<dyn Fn(Value) -> BoxFuture<'static, Result<String>> + Send + Sync>;

/// A tool made from an async closure with typed arguments.
///
/// The schema comes from the argument type, and arguments that do not
/// deserialize into it never reach the closure.
pub struct FnTool {
    definition: ToolDefinition,
    handler: Handler,
    requires_approval: bool,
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
        let definition = ToolDefinition::of::<A>(name, description)?;
        let handler: Handler = Box::new(move |args| match serde_json::from_value::<A>(args) {
            Ok(args) => Box::pin(function(args)),
            Err(e) => {
                let error = Error::InvalidInput(format!("arguments do not match the schema: {e}"));
                Box::pin(async move { Err(error) })
            }
        });
        Ok(Self { definition, handler, requires_approval: false })
    }

    /// Requires approval before every call. Use it for anything with side effects.
    #[must_use]
    pub fn with_approval(mut self) -> Self {
        self.requires_approval = true;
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

    async fn call(&self, args: Value) -> Result<String> {
        (self.handler)(args).await
    }
}
