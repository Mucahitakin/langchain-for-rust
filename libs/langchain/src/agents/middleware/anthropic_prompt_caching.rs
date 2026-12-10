//! Prompt caching for Claude.

use async_trait::async_trait;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result};
use serde_json::json;

use super::{Middleware, ModelRequest, NextModel, provider};

/// How long cached prompt prefixes live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheTtl {
    /// Five minutes, refreshed on every hit.
    #[default]
    FiveMinutes,
    /// One hour; writing costs more.
    OneHour,
}

impl CacheTtl {
    fn as_str(self) -> &'static str {
        match self {
            Self::FiveMinutes => "5m",
            Self::OneHour => "1h",
        }
    }
}

/// What to do when the model is not an Anthropic one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnsupportedModel {
    /// Send the request without caching.
    Ignore,
    /// Send it without caching and log a warning.
    #[default]
    Warn,
    /// Fail the call.
    Raise,
}

/// Sets cache breakpoints on Claude requests: on the system prompt, on the tool
/// definitions, and on the latest message, so that each turn reads the
/// conversation so far from the cache and only processes what is new.
///
/// Cached reads cost a tenth of the input price; writes cost more than plain
/// input. Caches are kept per API key.
#[derive(Debug, Clone, Copy, Default)]
pub struct AnthropicPromptCaching {
    ttl: CacheTtl,
    min_messages: usize,
    unsupported: UnsupportedModel,
}

impl AnthropicPromptCaching {
    /// Creates the middleware with a five minute lifetime.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets how long cache entries live.
    #[must_use]
    pub fn with_ttl(mut self, ttl: CacheTtl) -> Self {
        self.ttl = ttl;
        self
    }

    /// Caches only requests with at least this many messages, counting the
    /// system prompt. 0 by default.
    #[must_use]
    pub fn with_min_messages(mut self, count: usize) -> Self {
        self.min_messages = count;
        self
    }

    /// Sets what happens with models of other providers.
    #[must_use]
    pub fn with_unsupported_model(mut self, behavior: UnsupportedModel) -> Self {
        self.unsupported = behavior;
        self
    }
}

#[async_trait]
impl Middleware for AnthropicPromptCaching {
    fn name(&self) -> String {
        "AnthropicPromptCachingMiddleware".into()
    }

    fn hooks(&self) -> crate::agents::middleware::Hooks {
        crate::agents::middleware::Hooks::NONE
    }

    async fn wrap_model_call(
        &self,
        mut request: ModelRequest,
        next: NextModel<'_>,
    ) -> Result<AiMessage> {
        let provider = request.model.provider();
        if provider != "anthropic" {
            match self.unsupported {
                UnsupportedModel::Ignore => {}
                UnsupportedModel::Warn => tracing::warn!(
                    provider,
                    "prompt caching only works with Anthropic models; not caching"
                ),
                UnsupportedModel::Raise => {
                    return Err(Error::Config(format!(
                        "prompt caching only works with Anthropic models, not {provider}"
                    )));
                }
            }
            return next.run(request).await;
        }
        // Python counts the system message as one more message.
        let system = usize::from(request.system_message.is_some());
        if request.chat.messages.len() + system < self.min_messages {
            return next.run(request).await;
        }
        let cache_control = json!({"type": "ephemeral", "ttl": self.ttl.as_str()});
        // Python's `_tag_system_message`: the last block of a system message
        // with content gets the breakpoint.
        if let Some(system) = &request.system_message {
            let mut blocks = super::system_content_blocks(system);
            if let Some(ContentBlock::Text { extras, .. }) = blocks.last_mut() {
                extras.insert("cache_control".into(), cache_control.clone());
                request.system_message = Some(Message::system_blocks(blocks));
            }
        }
        provider::update(&mut request.chat, "anthropic", |options| {
            options.insert("cache_control".into(), cache_control);
        });
        next.run(request).await
    }
}
