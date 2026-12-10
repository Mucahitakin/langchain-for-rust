//! A system prompt computed for each model call.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::FutureExt;
use futures::future::BoxFuture;
use langchain_core::{AiMessage, Result};
use langgraph::Context;

use super::{Middleware, ModelRequest, NextModel};
use crate::agents::AgentState;

type Prompt = dyn Fn(Arc<AgentState>, Context) -> BoxFuture<'static, Result<String>> + Send + Sync;

/// Computes the system prompt from the state and the run's context (see
/// [`Context::context`]) before every model call.
///
/// By default the result replaces the system message present when this
/// middleware runs, which holds the agent's own prompt and what middleware
/// added before it added; middleware after it can still add to it. This is
/// Python's `@dynamic_prompt`, which does
/// `request.override(system_message=SystemMessage(content=prompt))`. With
/// [`appending`](Self::appending) it is added to the end of the system
/// message instead (see [`ModelRequest::append_system_prompt`]). An error
/// fails the model call.
#[derive(Clone)]
pub struct DynamicSystemPrompt {
    prompt: Arc<Prompt>,
    append: bool,
}

impl fmt::Debug for DynamicSystemPrompt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamicSystemPrompt").field("append", &self.append).finish_non_exhaustive()
    }
}

impl DynamicSystemPrompt {
    /// Creates the middleware from a function of the state and the context.
    pub fn new(
        prompt: impl Fn(&AgentState, &Context) -> Result<String> + Send + Sync + 'static,
    ) -> Self {
        let prompt = Arc::new(prompt);
        Self::from_async(move |state, context| {
            let prompt = Arc::clone(&prompt);
            async move { prompt(&state, &context) }
        })
    }

    /// Creates the middleware from an async function, for prompts that need a
    /// lookup such as a store read.
    pub fn from_async<F, Fut>(prompt: F) -> Self
    where
        F: Fn(Arc<AgentState>, Context) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<String>> + Send + 'static,
    {
        Self {
            prompt: Arc::new(move |state, context| prompt(state, context).boxed()),
            append: false,
        }
    }

    /// Adds the prompt to the end of the system message instead of replacing
    /// it.
    #[must_use]
    pub fn appending(mut self) -> Self {
        self.append = true;
        self
    }
}

#[async_trait]
impl Middleware for DynamicSystemPrompt {
    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let prompt = (self.prompt)(Arc::clone(&request.state), request.context.clone()).await?;
        if self.append {
            request.append_system_prompt(&prompt);
        } else {
            request = request.with_system_prompt(Some(prompt));
        }
        next.run(request).await
    }
}
