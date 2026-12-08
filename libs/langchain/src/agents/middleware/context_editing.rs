//! Leaving out old tool results.

use async_trait::async_trait;
use langchain_core::{AiMessage, Message, Result};

use super::{Middleware, ModelRequest, NextModel, estimate_tokens};

/// Hides old tool results from the model once the conversation is long. The
/// saved conversation keeps them.
#[derive(Debug, Clone, Copy)]
pub struct ContextEditing {
    /// Estimated tokens from which results are hidden.
    pub trigger_tokens: usize,
    /// Newest results that always stay.
    pub keep: usize,
}

impl Default for ContextEditing {
    fn default() -> Self {
        Self { trigger_tokens: 100_000, keep: 3 }
    }
}

#[async_trait]
impl Middleware for ContextEditing {
    fn name(&self) -> String {
        "ContextEditingMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if estimate_tokens(&request.chat.messages) > self.trigger_tokens {
            let results = request.chat.messages.iter_mut().rev().filter_map(|m| match m {
                Message::Tool(result) => Some(result),
                _ => None,
            });
            for result in results.skip(self.keep) {
                result.set_text("[cleared]");
            }
        }
        next.run(request).await
    }
}
