//! Deciding what the model hears about failed tools.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{Error, Result, ToolCall};

use super::{Middleware, NextTool, ToolRequest};
use crate::agents::ToolOutput;

/// A failed tool call, as [`ToolError`] sees it.
#[derive(Debug)]
pub enum ToolFailure<'a> {
    /// The call failed with an error that would end the run.
    Error(&'a Error),
    /// The tool failed and its message would be shown to the model. Errors
    /// other than [`Error::Tool`] and [`Error::InvalidInput`] have already been
    /// replaced by a generic message.
    Output(&'a ToolOutput),
}

impl ToolFailure<'_> {
    /// Text of the failure. It may hold internal details; prefer not to show
    /// it to the model unchanged.
    pub fn message(&self) -> String {
        match self {
            Self::Error(error) => error.to_string(),
            Self::Output(output) => output.content.clone(),
        }
    }
}

/// What to do with a failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolErrorAction {
    /// Leave it as it is: an error still ends the run, and a failed output
    /// still goes to the model.
    Keep,
    /// Tell the model this instead, as a failed tool result.
    Message(String),
    /// End the run with an error ([`Error::Tool`] with the output's text, for a
    /// failed output).
    Raise,
}

type Handler = dyn Fn(&ToolFailure<'_>, &ToolCall) -> ToolErrorAction + Send + Sync;

/// Maps tool failures with a handler: to a message for the model, or to an
/// error that ends the run.
///
/// Interrupts and handoffs are never failures and always pass through. The
/// middleware does not retry; add [`ToolRetry`](super::ToolRetry) after it for
/// that.
#[derive(Clone)]
pub struct ToolError {
    handler: Arc<Handler>,
}

impl fmt::Debug for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolError").finish_non_exhaustive()
    }
}

impl ToolError {
    /// Creates the middleware from a handler.
    pub fn new(
        handler: impl Fn(&ToolFailure<'_>, &ToolCall) -> ToolErrorAction + Send + Sync + 'static,
    ) -> Self {
        Self { handler: Arc::new(handler) }
    }

    /// Shows the model the same message for every failure, which keeps error
    /// details away from it, and turns run-ending errors into messages too.
    pub fn message(text: impl Into<String>) -> Self {
        let text = text.into();
        Self::new(move |_, _| ToolErrorAction::Message(text.clone()))
    }
}

#[async_trait]
impl Middleware for ToolError {
    fn name(&self) -> String {
        "ToolErrorMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        let call = request.call.clone();
        match next.run(request).await {
            Ok(output) if !output.is_error => Ok(output),
            Ok(output) => match (self.handler)(&ToolFailure::Output(&output), &call) {
                ToolErrorAction::Keep => Ok(output),
                ToolErrorAction::Message(content) => {
                    Ok(ToolOutput { content, content_blocks: Vec::new(), ..output })
                }
                ToolErrorAction::Raise => Err(Error::Tool(output.content)),
            },
            Err(error @ (Error::Interrupted | Error::Handoff)) => Err(error),
            Err(error) => match (self.handler)(&ToolFailure::Error(&error), &call) {
                ToolErrorAction::Message(content) => Ok(ToolOutput::error(content)),
                ToolErrorAction::Keep | ToolErrorAction::Raise => Err(error),
            },
        }
    }
}
