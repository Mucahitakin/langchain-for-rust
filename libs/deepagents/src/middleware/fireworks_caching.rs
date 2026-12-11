//! Python's `FireworksPromptCachingMiddleware` of `langchain-fireworks`.

use async_trait::async_trait;
use langchain::agents::middleware::{Middleware, ModelRequest, NextModel, UnsupportedModel};
use langchain::{AiMessage, Error, Result};
use sha2::{Digest, Sha256};

/// Pins Fireworks prompt-cache session affinity to the run's thread, Python's
/// `FireworksPromptCachingMiddleware`: a Fireworks model call is sent with a
/// SHA-256 hash (in hexadecimal) of the thread id as `prompt_cache_key` and
/// `x-session-affinity`, so related requests reach the same replica and reuse
/// its warm cache. A model that sets `user`, `prompt_cache_key`, or that
/// header itself keeps it; without a thread nothing is added. See
/// [`with_prompt_cache_affinity`](langchain_community::chat_models::with_prompt_cache_affinity).
#[derive(Debug, Clone, Default)]
pub struct FireworksPromptCaching {
    unsupported: UnsupportedModel,
}

impl FireworksPromptCaching {
    /// Warns about models that are not Fireworks', Python's default.
    pub fn new() -> Self {
        Self::default()
    }

    /// What to do for models that are not Fireworks', Python's
    /// `unsupported_model_behavior`.
    #[must_use]
    pub fn with_unsupported_model(mut self, behavior: UnsupportedModel) -> Self {
        self.unsupported = behavior;
        self
    }

    /// Python's `_should_apply_caching`.
    fn applies(&self, request: &ModelRequest) -> Result<bool> {
        let provider = request.model.provider();
        if provider == "fireworks" {
            return Ok(true);
        }
        let message = format!(
            "FireworksPromptCachingMiddleware only supports ChatFireworks, not {provider}."
        );
        match self.unsupported {
            UnsupportedModel::Raise => return Err(Error::Config(message)),
            UnsupportedModel::Warn => tracing::warn!("{message}"),
            UnsupportedModel::Ignore => {}
        }
        Ok(false)
    }
}

/// Python's `_session_affinity`: the hash of the thread id, if there is one.
fn affinity(request: &ModelRequest) -> Option<String> {
    let thread = request.context.thread_id().filter(|id| !id.is_empty())?;
    let digest = Sha256::digest(thread.as_bytes());
    Some(digest.iter().map(|byte| format!("{byte:02x}")).collect())
}

#[async_trait]
impl Middleware for FireworksPromptCaching {
    fn name(&self) -> String {
        "FireworksPromptCachingMiddleware".into()
    }

    async fn wrap_model_call(
        &self,
        request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        if !self.applies(&request)? {
            return next.run(request).await;
        }
        let affinity = affinity(&request);
        if affinity.is_none() {
            tracing::debug!("Fireworks session affinity not applied: no thread_id in config");
        }
        langchain_community::chat_models::with_prompt_cache_affinity(affinity, next.run(request))
            .await
    }
}
