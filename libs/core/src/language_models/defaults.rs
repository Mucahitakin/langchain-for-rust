//! Model-level settings: the constructor fields of a LangChain chat model
//! (`temperature`, `max_tokens`, `stop`, `disable_streaming`, ...) applied
//! to every call that does not set its own.

use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use super::{ChatModel, ChatRequest, ChunkStream, ModelProfile, StructuredOutputStyle};
use crate::Result;
use crate::messages::AiMessage;

/// When `stream` falls back to one complete reply, Python's
/// `disable_streaming`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum DisableStreaming {
    /// `False`: stream whenever asked (the default).
    #[default]
    No,
    /// `True`: never stream; `stream` yields the complete reply.
    Yes,
    /// `"tool_calling"`: do not stream calls that have tools.
    ToolCalling,
}

impl DisableStreaming {
    /// Whether streaming is bypassed for `request`, Python's
    /// `_streaming_disabled`.
    pub fn applies_to(self, request: &ChatRequest) -> bool {
        match self {
            Self::No => false,
            Self::Yes => true,
            Self::ToolCalling => !request.tools.is_empty(),
        }
    }
}

impl From<bool> for DisableStreaming {
    fn from(disable: bool) -> Self {
        if disable { Self::Yes } else { Self::No }
    }
}

/// A model with default request settings, as a LangChain chat model built
/// with `ChatX(temperature=0, max_tokens=..., disable_streaming=...)`. Every
/// call is sent with [`ChatRequest::with_defaults`], so the call's own
/// settings win. The other methods are the inner model's.
pub struct WithDefaults<M: ?Sized> {
    inner: Arc<M>,
    defaults: ChatRequest,
    disable_streaming: DisableStreaming,
}

impl<M: ?Sized> Clone for WithDefaults<M> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            defaults: self.defaults.clone(),
            disable_streaming: self.disable_streaming,
        }
    }
}

impl<M: ?Sized> WithDefaults<M> {
    /// Wraps `inner` with the settings of `defaults`; its messages are
    /// ignored.
    pub fn new(inner: Arc<M>, defaults: ChatRequest) -> Self {
        Self {
            inner,
            defaults: ChatRequest { messages: Vec::new(), ..defaults },
            disable_streaming: DisableStreaming::No,
        }
    }

    /// Sets Python's `disable_streaming`.
    #[must_use]
    pub fn with_disable_streaming(mut self, disable: DisableStreaming) -> Self {
        self.disable_streaming = disable;
        self
    }

    /// The wrapped model.
    pub fn inner(&self) -> &Arc<M> {
        &self.inner
    }

    /// The default settings.
    pub fn defaults(&self) -> &ChatRequest {
        &self.defaults
    }

    /// Python's `disable_streaming`.
    pub fn disable_streaming(&self) -> DisableStreaming {
        self.disable_streaming
    }

    fn request(&self, request: &ChatRequest) -> ChatRequest {
        request.clone().with_defaults(&self.defaults)
    }
}

#[async_trait]
impl<M: ChatModel + ?Sized> ChatModel for WithDefaults<M> {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        self.inner.structured_output_style(&self.request(request))
    }

    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        self.inner.llm_string(call, &settings.clone().with_defaults(&self.defaults))
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(&self.request(request)).await
    }

    /// Streams the reply, or yields the complete reply as one chunk when
    /// [`DisableStreaming`] applies to the call.
    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let request = self.request(request);
        if self.disable_streaming.applies_to(&request) {
            // Python yields `self.invoke(...)`, whose reply gets a run id.
            let message = super::invoke_chat_model(&*self.inner, &request).await?;
            return Ok(stream::iter([Ok(message.into())]).boxed());
        }
        self.inner.stream(&request).await
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[crate::Message],
        tools: Option<&[crate::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.inner.get_num_tokens_from_messages(messages, tools).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use futures::TryStreamExt;

    use super::*;
    use crate::messages::Message;
    use crate::testing::FakeChatModel;
    use crate::tools::ToolDefinition;

    #[tokio::test]
    async fn fills_unset_settings_and_keeps_the_call_s_own() {
        let fake = Arc::new(FakeChatModel::new([Ok(AiMessage::new("a")), Ok(AiMessage::new("b"))]));
        let defaults = ChatRequest::default()
            .with_temperature(0.0)
            .with_max_tokens(10)
            .with_stop(["x"])
            .with_reasoning_effort("low");
        let model = WithDefaults::new(fake.clone(), defaults);
        model.generate(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
        let mut own = ChatRequest::new(vec![Message::human("hi")]).with_temperature(1.0);
        own.stop = vec!["y".into()];
        model.generate(&own).await.unwrap();
        let requests = fake.requests();
        assert_eq!(requests[0].temperature, Some(0.0));
        assert_eq!(requests[0].max_tokens, Some(10));
        assert_eq!(requests[0].stop, ["x"]);
        assert_eq!(requests[0].reasoning_effort.as_deref(), Some("low"));
        assert_eq!(requests[1].temperature, Some(1.0));
        assert_eq!(requests[1].stop, ["y"]);
    }

    #[tokio::test]
    async fn disable_streaming_falls_back_to_one_reply() {
        let reply = || Ok(AiMessage::new("hello world"));
        let fake = Arc::new(FakeChatModel::new([reply(), reply(), reply()]).with_chunk_chars(1));
        let tool = ToolDefinition {
            name: "t".into(),
            description: String::new(),
            parameters: serde_json::json!({"type": "object"}),
        };
        let model = WithDefaults::new(fake.clone(), ChatRequest::default())
            .with_disable_streaming(DisableStreaming::ToolCalling);
        let plain = ChatRequest::new(vec![Message::human("hi")]);
        let chunks: Vec<_> = model.stream(&plain).await.unwrap().try_collect().await.unwrap();
        assert_eq!(chunks.len(), 11);
        let with_tools = plain.clone().with_tools(vec![tool]);
        let chunks: Vec<_> = model.stream(&with_tools).await.unwrap().try_collect().await.unwrap();
        assert_eq!(chunks.len(), 1);
        let always = model.clone().with_disable_streaming(true.into());
        let chunks: Vec<_> = always.stream(&plain).await.unwrap().try_collect().await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text(), "hello world");
    }
}
