//! Opt-in error handling for explicit model refusals.

use async_trait::async_trait;
use langchain_core::output_parsers::raise_if_refused;
use langchain_core::{Error, Message, Result};

use super::{Middleware, ModelRequest, ModelResponse, NextModel};

/// Fails the model call with [`Error::ModelRefusal`] when the reply holds a
/// standard refusal, Python's `ModelRefusalMiddleware`: OpenAI's `refusal`
/// or Anthropic's `refusal` stop reason (see
/// [`raise_if_refused`]).
///
/// Without this middleware a refusal is a reply like any other. Add it after
/// [`ModelFallback`](super::ModelFallback) so that the fallback can catch the
/// error. Streamed content may already have reached the caller before the
/// refusal is known. Refusals written as ordinary text are not detected, and
/// blocked requests are not retried. As in Python, a structured answer the
/// provider could not give because the model refused fails with this error
/// too, instead of the validation error.
#[derive(Debug, Clone, Copy, Default)]
pub struct ModelRefusal;

impl ModelRefusal {
    /// Creates the middleware.
    pub fn new() -> Self {
        Self
    }

    /// Whether an error is a refusal, Python's `ModelRefusalError`.
    pub fn is_refusal(error: &Error) -> bool {
        matches!(error, Error::ModelRefusal { .. })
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
    ) -> Result<langchain_core::AiMessage> {
        let response = self.check(next.call(request).await, next)?;
        response
            .into_reply()
            .ok_or_else(|| Error::InvalidInput("the model response has no reply".into()))
    }

    async fn wrap_model_call_extended(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<super::ExtendedModelResponse> {
        self.check(next.call(request).await, next).map(Into::into)
    }
}

impl ModelRefusal {
    /// Python's `_check_refusal`, and the `StructuredOutputValidationError`
    /// handler of `wrap_model_call`.
    fn check(&self, response: Result<ModelResponse>, next: NextModel<'_>) -> Result<ModelResponse> {
        let response = match response {
            Ok(response) => response,
            Err(error) => {
                if let Some(reply) = next.invalid_structured_reply(&error) {
                    raise_if_refused(&reply)?;
                }
                return Err(error);
            }
        };
        for message in &response.result {
            if let Message::Ai(reply) = message {
                raise_if_refused(reply)?;
            }
        }
        Ok(response)
    }
}
