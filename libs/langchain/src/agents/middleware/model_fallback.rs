//! Other models to try, Python's `ModelFallbackMiddleware`.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::{AiMessage, ChatModel, ContentBlock, Error, Message, Result};
use serde_json::Value;

use super::{Middleware, ModelRequest, NextModel};

/// Decides whether an error of a model call moves on to the next model,
/// Python's `fallback_on` as a predicate.
pub type FallbackOn = Arc<dyn Fn(&Error) -> bool + Send + Sync>;

/// A model to fall back to: a name for
/// [`init_chat_model`](crate::init_chat_model), such as
/// `"openai:gpt-5"`, or a model.
#[derive(Clone)]
pub enum FallbackModel {
    /// A name, Python's `str`.
    Name(String),
    /// A model, Python's `BaseChatModel`.
    Model(Arc<dyn ChatModel>),
}

impl From<&str> for FallbackModel {
    fn from(name: &str) -> Self {
        Self::Name(name.to_owned())
    }
}

impl From<String> for FallbackModel {
    fn from(name: String) -> Self {
        Self::Name(name)
    }
}

impl From<Arc<dyn ChatModel>> for FallbackModel {
    fn from(model: Arc<dyn ChatModel>) -> Self {
        Self::Model(model)
    }
}

/// Calls other models, in order, when the model fails, Python's
/// `ModelFallbackMiddleware`.
///
/// An error that should not fall back (see
/// [`fallback_on`](Self::fallback_on)) is returned at once; when every
/// model fails, the last error is. Interrupts and handoffs always pass
/// through, as Python's `GraphBubbleUp`. Before a fallback model that is not
/// Anthropic's, the `cache_control` markers Anthropic prompt caching put on
/// the content blocks and tools are removed, as in Python. The conversation
/// is sent to every provider that is tried.
#[derive(Clone)]
pub struct ModelFallback {
    models: Vec<Arc<dyn ChatModel>>,
    fallback_on: Option<FallbackOn>,
}

impl fmt::Debug for ModelFallback {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let models: Vec<String> = self
            .models
            .iter()
            .map(|model| format!("{}:{}", model.provider(), model.model_name()))
            .collect();
        f.debug_struct("ModelFallback")
            .field("models", &models)
            .field("fallback_on", &self.fallback_on.as_ref().map(|_| ".."))
            .finish()
    }
}

impl ModelFallback {
    /// Creates the middleware from the models to fall back to.
    pub fn new(models: impl IntoIterator<Item = Arc<dyn ChatModel>>) -> Self {
        Self { models: models.into_iter().collect(), fallback_on: None }
    }

    /// Creates the middleware from models and model names, Python's
    /// `ModelFallbackMiddleware(first_model, *additional_models)`: names are
    /// turned into models with [`init_chat_model`](crate::init_chat_model).
    /// Fails without a model, or for a name `init_chat_model` refuses.
    pub fn of<M: Into<FallbackModel>>(models: impl IntoIterator<Item = M>) -> Result<Self> {
        let models = models
            .into_iter()
            .map(|model| match model.into() {
                FallbackModel::Name(name) => crate::chat_models::init_chat_model(&name),
                FallbackModel::Model(model) => Ok(model),
            })
            .collect::<Result<Vec<_>>>()?;
        if models.is_empty() {
            return Err(Error::Config("ModelFallbackMiddleware needs a first model".into()));
        }
        Ok(Self::new(models))
    }

    /// Falls back only on errors for which `fallback_on` is true, Python's
    /// `fallback_on`; by default every error falls back.
    #[must_use]
    pub fn fallback_on(
        mut self,
        fallback_on: impl Fn(&Error) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.fallback_on = Some(Arc::new(fallback_on));
        self
    }

    /// Whether this error moves on to the next model.
    fn falls_back(&self, error: &Error) -> bool {
        if matches!(error, Error::Interrupted | Error::Handoff) {
            return false;
        }
        self.fallback_on.as_ref().is_none_or(|fallback_on| fallback_on(error))
    }
}

/// The providers that speak Anthropic's API, after Python's
/// `_ANTHROPIC_LLM_TYPES` (`anthropic-chat`, `anthropic-bedrock-chat`,
/// `anthropic-chat-vertexai`): the provider names of the integrations that
/// report those `_llm_type`s. Only `anthropic` has one in this workspace.
const ANTHROPIC_PROVIDERS: &[&str] = &["anthropic", "anthropic_bedrock", "anthropic_vertexai"];

/// Python's `_supports_anthropic_cache_control`: exactly the integrations of
/// [`ANTHROPIC_PROVIDERS`], not every provider whose name starts alike.
fn supports_anthropic_cache_control(model: &dyn ChatModel) -> bool {
    ANTHROPIC_PROVIDERS.contains(&model.provider())
}

/// Removes `cache_control` from an object, saying whether it had one.
fn without_cache_control(map: &mut serde_json::Map<String, Value>) -> bool {
    map.remove("cache_control").is_some()
}

/// Python's `_without_cache_control_from_content_block`: the marker of the
/// block and of its `extras` and `metadata`.
fn sanitize_block(block: &mut ContentBlock) {
    let Ok(Value::Object(mut json)) = serde_json::to_value(&*block) else { return };
    let mut changed = without_cache_control(&mut json);
    for nested in ["extras", "metadata"] {
        if let Some(Value::Object(payload)) = json.get_mut(nested) {
            changed |= without_cache_control(payload);
        }
    }
    if changed && let Ok(sanitized) = serde_json::from_value(Value::Object(json)) {
        *block = sanitized;
    }
}

fn sanitize_blocks(blocks: &mut [ContentBlock]) {
    blocks.iter_mut().for_each(sanitize_block);
}

/// Python's `_sanitize_message`.
fn sanitize_message(message: &mut Message) {
    match message {
        Message::System { content_blocks, .. } => sanitize_blocks(content_blocks),
        Message::Human { content, .. } => sanitize_blocks(content),
        Message::Ai(reply) => sanitize_blocks(&mut reply.content),
        Message::Tool(result) => sanitize_blocks(&mut result.content_blocks),
        Message::Remove(_) => {}
    }
}

/// Python's `_sanitize_request_for_fallback`: without Anthropic's cache
/// markers for a model that does not take them. Provider settings are kept
/// by provider, so those of Anthropic never reach another provider.
fn sanitize_request(mut request: ModelRequest, model: &dyn ChatModel) -> ModelRequest {
    if supports_anthropic_cache_control(model) {
        return request;
    }
    if let Some(system) = &mut request.system_message {
        sanitize_message(system);
    }
    request.chat.messages.iter_mut().for_each(sanitize_message);
    // Python's `_sanitize_tools`: emptied extras collapse to none.
    request
        .chat
        .tool_extras
        .retain(|_, extras| !(without_cache_control(extras) && extras.is_empty()));
    request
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
        let mut last = match next.run(request.clone()).await {
            Ok(reply) => return Ok(reply),
            Err(error) if !self.falls_back(&error) => return Err(error),
            Err(error) => error,
        };
        for model in &self.models {
            let fallback = sanitize_request(request.clone(), &**model);
            let fallback = ModelRequest { model: Arc::clone(model), ..fallback };
            match next.run(fallback).await {
                Ok(reply) => return Ok(reply),
                Err(error) if !self.falls_back(&error) => return Err(error),
                Err(error) => last = error,
            }
        }
        Err(last)
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use langchain_core::{AiMessage, ChatRequest};

    use super::*;

    struct Named(&'static str);

    #[async_trait]
    impl ChatModel for Named {
        fn provider(&self) -> &str {
            self.0
        }

        fn model_name(&self) -> &str {
            "m"
        }

        async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
            Ok(AiMessage::new(""))
        }
    }

    #[test]
    fn only_anthropic_integrations_keep_cache_markers() {
        assert!(supports_anthropic_cache_control(&Named("anthropic")));
        // Python checks the exact `_llm_type`, not a prefix.
        assert!(!supports_anthropic_cache_control(&Named("anthropic-proxy")));
        assert!(!supports_anthropic_cache_control(&Named("openai")));
    }
}
