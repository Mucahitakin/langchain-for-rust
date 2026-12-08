//! Turning refusals into errors.

use async_trait::async_trait;
use langchain_core::{AiMessage, Error, Result, StopReason};

use super::{Middleware, ModelRequest, NextModel};

/// Start of the message of the error [`ModelRefusal`] returns.
const PREFIX: &str = "the model refused to answer";

/// Fails the model call when the model declines to answer, that is when the
/// reply has [`StopReason::Refusal`] (OpenAI's `refusal` field and Anthropic's
/// `refusal` stop reason both map to it).
///
/// Without this middleware a refusal ends the run with
/// [`Finish::Refused`](crate::agents::Finish::Refused) and the reply is saved.
/// With it the refused reply is not saved and the call fails with an
/// [`Error::Provider`] that is not retryable; [`ModelRefusal::is_refusal`] tells
/// it apart. Add it after [`ModelFallback`](super::ModelFallback) so that the
/// next model is tried. Refusals written as ordinary text are not detected, and
/// text streamed before the refusal may already have reached the caller.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelRefusal;

impl ModelRefusal {
    /// Creates the middleware.
    pub fn new() -> Self {
        Self
    }

    /// Whether an error came from this middleware.
    pub fn is_refusal(error: &Error) -> bool {
        matches!(error, Error::Provider { message, .. } if message.starts_with(PREFIX))
    }
}

#[async_trait]
impl Middleware for ModelRefusal {
    fn name(&self) -> String {
        "ModelRefusalMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let provider = request.model.provider().to_owned();
        let reply = next.run(request).await?;
        if reply.stop_reason != Some(StopReason::Refusal) {
            return Ok(reply);
        }
        let text = reply.text();
        let message =
            if text.trim().is_empty() { PREFIX.to_owned() } else { format!("{PREFIX}: {text}") };
        Err(Error::Provider {
            provider,
            status: None,
            message,
            retryable: false,
            retry_after: None,
        })
    }
}
