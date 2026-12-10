//! Telling the model about tool errors, LangChain's `ToolErrorMiddleware`.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result};

use super::{Middleware, NextTool, ToolRequest};
use crate::agents::ToolOutput;

type Handler = dyn Fn(&Error, &ToolRequest) -> Option<ToolOutput> + Send + Sync;

/// Returns selected tool errors to the model as failed tool results,
/// LangChain's `ToolErrorMiddleware`.
///
/// The handler is called with each error a tool call fails with and the
/// request. Returning an answer (text, made with `.into()`, or blocks, see
/// [`ToolOutput::blocks`]) turns the error into a failed result for the model;
/// returning `None` lets the error through, which ends the run. Handling is
/// opt-in, so internal errors never reach the model unless you choose so;
/// prefer naming the kind of error over showing its text, which may hold
/// internal details.
///
/// Interrupts and handoffs always pass through and never reach the handler.
/// Arguments that do not match a tool's schema are answered before the tool
/// runs and never reach it either. The middleware does not retry; for that,
/// add [`ToolRetry`](super::ToolRetry) after it (inner) with
/// [`OnFailure::Error`](super::OnFailure::Error), so that its errors get here.
#[derive(Clone)]
pub struct ToolError {
    handler: Arc<Handler>,
    /// `None`: every tool.
    tools: Option<Vec<String>>,
}

impl fmt::Debug for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolError").field("tools", &self.tools).finish_non_exhaustive()
    }
}

impl ToolError {
    /// Creates the middleware from a handler, Python's `on_error`.
    pub fn new(
        handler: impl Fn(&Error, &ToolRequest) -> Option<ToolOutput> + Send + Sync + 'static,
    ) -> Self {
        Self { handler: Arc::new(handler), tools: None }
    }

    /// Shows the model the same message for every error, which keeps error
    /// details away from it.
    pub fn message(text: impl Into<String>) -> Self {
        let text = text.into();
        Self::new(move |_, _| Some(ToolOutput::from(text.clone())))
    }

    /// Handles errors of these tools only, Python's `tools`; by default those
    /// of every tool.
    #[must_use]
    pub fn tools<'a>(mut self, tools: impl IntoIterator<Item = &'a str>) -> Self {
        self.tools = Some(tools.into_iter().map(str::to_owned).collect());
        self
    }
}

#[async_trait]
impl Middleware for ToolError {
    fn name(&self) -> String {
        "ToolErrorMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE.with_wrap_tool_call()
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if self.tools.as_ref().is_some_and(|tools| !tools.contains(&request.call.name)) {
            return next.run(request).await;
        }
        let seen = request.clone();
        match next.run(request).await {
            Err(error @ (Error::Interrupted | Error::Handoff)) => Err(error),
            Err(error) => match (self.handler)(&error, &seen) {
                Some(answer) => Ok(ToolOutput {
                    is_error: true,
                    update: Default::default(),
                    goto: None,
                    ..answer
                }),
                None => Err(error),
            },
            ok => ok,
        }
    }
}
