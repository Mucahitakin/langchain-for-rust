//! The trait every chat provider implements.

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::{self, BoxStream};

use super::{ChatRequest, ModelProfile, StructuredOutputStyle};
use crate::messages::{AiMessage, AiMessageChunk, MessageAccumulator};
use crate::{Error, Result};

/// A stream of reply increments. It yields an error if the reply is cut short.
pub type ChunkStream = BoxStream<'static, Result<AiMessageChunk>>;

/// A chat model.
#[async_trait]
pub trait ChatModel: Send + Sync {
    /// Provider name, for example `openai`.
    fn provider(&self) -> &str;

    /// Model identifier sent to the provider.
    fn model_name(&self) -> &str;

    /// What the model can do, LangChain's `model.profile`: by default the
    /// integration's data for [`model_name`](Self::model_name), or the
    /// profile set with the integration's `with_profile`. `None` when
    /// nothing is known, which is the default.
    fn profile(&self) -> Option<ModelProfile> {
        None
    }

    /// Whether the provider itself constrains the reply to
    /// [`ChatRequest::output_schema`]: a property of the integration, not of
    /// a particular model. Agents do not read it: like LangChain's
    /// `_supports_provider_strategy`, they choose provider-native structured
    /// output from [`profile`](Self::profile)'s `structured_output` and known
    /// model names. The default is `false`.
    fn supports_native_structured_output(&self) -> bool {
        false
    }

    /// How the model does [structured output](super::with_structured_output),
    /// as its LangChain integration's `with_structured_output` does it: the
    /// default method, how the tool call is forced, and how `strict` is
    /// treated. `request` is the call's request (without the structured
    /// output settings), for models that are chosen per call. The default is
    /// [`StructuredOutputStyle::LANGCHAIN_CORE`], `BaseChatModel`'s.
    fn structured_output_style(&self, request: &ChatRequest) -> StructuredOutputStyle {
        let _ = request;
        StructuredOutputStyle::LANGCHAIN_CORE
    }

    /// Whether the model accepts inline content of this media type, such as
    /// `image/png` or `audio/wav`; `image/*` stands for an image given by URL.
    ///
    /// The default is conservative: common images (PNG, JPEG, GIF, WebP, and
    /// URLs) only. Providers that accept more, or no images, override it.
    fn supports_media(&self, media_type: &str) -> bool {
        matches!(media_type, "image/png" | "image/jpeg" | "image/gif" | "image/webp" | "image/*")
    }

    /// The string that stands for this model and a call's settings in a cache,
    /// what `_get_llm_string(stop, **kwargs)` of its LangChain Python class
    /// returns. `call` holds the call's own settings, Python's keyword
    /// arguments. `settings` holds defaults added around the model (see
    /// [`WithDefaults`](super::WithDefaults)), Python's constructor
    /// arguments; they win over the model's own. Messages are ignored.
    ///
    /// `None`, the default, when the model has no Python class or the string
    /// cannot be built; caches then use provider and model name. Models that
    /// wrap another pass it on.
    fn llm_string(&self, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
        let _ = (call, settings);
        None
    }

    /// Produces a complete reply.
    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage>;

    /// Streams a reply. The default yields the complete reply as one chunk,
    /// with its id assigned as [`invoke_chat_model`](super::invoke_chat_model)
    /// does (Python's `stream` falls back to `invoke`).
    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let message = super::invoke_chat_model(self, request).await?;
        Ok(stream::iter([Ok(message.into())]).boxed())
    }

    /// The number of input tokens of `messages` with `tools`, Python's
    /// `get_num_tokens_from_messages(messages, tools)`. The default is
    /// `BaseLanguageModel`'s: the GPT-2 tokens of each message's buffer
    /// string ([`gpt2_num_tokens_from_messages`](super::gpt2_num_tokens_from_messages)),
    /// with LangChain's warning that tools are ignored when `tools` is
    /// given. Providers with their own count override it; models that wrap
    /// another pass it on.
    ///
    /// # Errors
    ///
    /// What counting fails with.
    async fn get_num_tokens_from_messages(
        &self,
        messages: &[crate::Message],
        tools: Option<&[crate::tools::ToolDefinition]>,
    ) -> Result<u64> {
        if tools.is_some() {
            tracing::warn!("Counting tokens in tool schemas is not yet supported. Ignoring tools.");
        }
        #[cfg(feature = "tiktoken")]
        {
            let count = super::gpt2_num_tokens_from_messages(messages)?;
            Ok(u64::try_from(count).unwrap_or(u64::MAX))
        }
        // Python's `ImportError` when `transformers` is not installed.
        #[cfg(not(feature = "tiktoken"))]
        {
            let _ = messages;
            Err(Error::Config(
                "Could not import transformers python package. This is needed in order to \
                 calculate get_token_ids. (langchain-core's `tiktoken` feature gives the GPT-2 \
                 count.)"
                    .into(),
            ))
        }
    }
}

/// Joins a stream into a complete reply.
pub async fn collect_stream(mut stream: ChunkStream) -> Result<AiMessage> {
    let mut accumulator = MessageAccumulator::default();
    let mut empty = true;
    while let Some(chunk) = stream.next().await {
        accumulator.push(chunk?)?;
        empty = false;
    }
    if empty {
        return Err(Error::Parse("the model stream was empty".into()));
    }
    Ok(accumulator.finish())
}
