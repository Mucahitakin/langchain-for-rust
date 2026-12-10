//! Continuing turns that Claude paused.

use async_trait::async_trait;
use langchain_core::{AiMessage, Error, Message, Result, StopReason};

use super::{Middleware, ModelRequest, NextModel};

/// Stop reason of a paused turn.
const PAUSE_TURN: &str = "pause_turn";

/// Continues when Anthropic pauses a turn (stop reason `pause_turn`), which it
/// does during long server tool calls such as web search.
///
/// The paused reply is sent back unchanged, with the same tools and no new user
/// message, until the turn ends. The replies of one turn become one message:
/// their content in order, the id, model and stop reason of the last, and the
/// sum of their token counts. Each continuation is a separate request. After
/// [`with_max_continuations`](Self::with_max_continuations) continuations (5 by
/// default) a turn that is still paused fails with
/// [`Error::LimitExceeded`]; [`AnthropicPauseTurn::is_limit_error`] tells it
/// apart. Replies of other providers pass through unchanged.
#[derive(Debug, Clone, Copy)]
pub struct AnthropicPauseTurn {
    max_continuations: usize,
}

impl Default for AnthropicPauseTurn {
    fn default() -> Self {
        Self { max_continuations: 5 }
    }
}

/// Start of the message of the limit error.
const LIMIT_PREFIX: &str = "the turn was still paused after";

impl AnthropicPauseTurn {
    /// Creates the middleware with a limit of 5 continuations per model call.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the most continuation requests per model call.
    #[must_use]
    pub fn with_max_continuations(mut self, max: usize) -> Self {
        self.max_continuations = max;
        self
    }

    /// Whether an error is the one returned when the limit is reached.
    pub fn is_limit_error(error: &Error) -> bool {
        matches!(error, Error::LimitExceeded(message) if message.starts_with(LIMIT_PREFIX))
    }
}

fn paused(reply: &AiMessage) -> bool {
    matches!(&reply.stop_reason, Some(StopReason::Other(reason)) if reason == PAUSE_TURN)
}

/// Adds a later reply of the same turn.
fn join(turn: &mut AiMessage, next: AiMessage) {
    turn.content.extend(next.content);
    turn.id = next.id.or(turn.id.take());
    turn.model = next.model.or(turn.model.take());
    turn.stop_reason = next.stop_reason;
    turn.usage = match (turn.usage.take(), next.usage) {
        (Some(mut usage), Some(more)) => {
            usage.accumulate(&more);
            Some(usage)
        }
        (usage, more) => usage.or(more),
    };
}

#[async_trait]
impl Middleware for AnthropicPauseTurn {
    fn name(&self) -> String {
        "AnthropicPauseTurnMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if request.model.provider() != "anthropic" {
            return next.run(request).await;
        }
        let mut turn = next.run(request.clone()).await?;
        let mut continuations = 0;
        while paused(&turn) {
            if continuations >= self.max_continuations {
                return Err(Error::LimitExceeded(format!(
                    "{LIMIT_PREFIX} {continuations} continuations"
                )));
            }
            continuations += 1;
            let mut again = request.clone();
            again.chat.messages.push(Message::Ai(turn.clone()));
            let reply = next.run(again).await?;
            join(&mut turn, reply);
        }
        Ok(turn)
    }
}
