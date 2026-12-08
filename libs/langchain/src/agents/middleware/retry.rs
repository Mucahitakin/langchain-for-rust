//! Trying again.

use std::collections::HashSet;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;
use langchain_core::utils::RetryPolicy;
use langchain_core::{AiMessage, Error, Result};

use super::{Middleware, ModelRequest, NextModel, NextTool, ToolRequest};
use crate::agents::ToolOutput;

/// Retries model calls after errors that may pass.
///
/// The provider crates already retry on their own; this adds to that.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelRetry(pub RetryPolicy);

#[async_trait]
impl Middleware for ModelRetry {
    fn name(&self) -> String {
        "ModelRetryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        self.0.run(|| next.run(request.clone())).await
    }
}

/// Retries calls of the named tools after errors that may pass.
///
/// Name only tools that are safe to run twice.
#[derive(Debug, Clone)]
pub struct ToolRetry {
    tools: HashSet<String>,
    policy: RetryPolicy,
}

impl ToolRetry {
    /// Creates the middleware.
    pub fn new<'a>(tools: impl IntoIterator<Item = &'a str>, policy: RetryPolicy) -> Self {
        Self { tools: tools.into_iter().map(str::to_owned).collect(), policy }
    }
}

#[async_trait]
impl Middleware for ToolRetry {
    fn name(&self) -> String {
        "ToolRetryMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_tool_call(&self, request: ToolRequest, next: NextTool<'_>) -> Result<ToolOutput> {
        if !self.tools.contains(&request.call.name) {
            return next.run(request).await;
        }
        let last = Mutex::new(None);
        let result = self
            .policy
            .run(|| async {
                let output = next.run(request.clone()).await?;
                if !output.retryable {
                    return Ok(output);
                }
                *last.lock().unwrap_or_else(PoisonError::into_inner) = Some(output);
                Err(Error::Transport { message: "the tool failed".into(), retryable: true })
            })
            .await;
        // After the last attempt the model still gets the tool's own message.
        match (result, last.into_inner().unwrap_or_else(PoisonError::into_inner)) {
            (Err(error), Some(output)) if error.is_retryable() => Ok(output),
            (result, _) => result,
        }
    }
}
