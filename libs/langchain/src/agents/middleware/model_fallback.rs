//! Other models to try.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, Result};

use super::{Middleware, ModelRequest, NextModel};

/// Calls other models, in order, when the model fails.
///
/// The conversation is sent to every provider that is tried.
#[derive(Clone)]
pub struct ModelFallback(Vec<Arc<dyn ChatModel>>);

impl ModelFallback {
    /// Creates the middleware from the models to fall back to.
    pub fn new(models: impl IntoIterator<Item = Arc<dyn ChatModel>>) -> Self {
        Self(models.into_iter().collect())
    }
}

#[async_trait]
impl Middleware for ModelFallback {
    fn name(&self) -> String {
        "ModelFallbackMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let mut result = next.run(request.clone()).await;
        for model in &self.0 {
            if result.is_ok() {
                break;
            }
            let request = ModelRequest { model: Arc::clone(model), ..request.clone() };
            result = next.run(request).await;
        }
        result
    }
}
