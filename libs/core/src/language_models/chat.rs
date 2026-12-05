//! The trait every chat provider implements.

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::{self, BoxStream};

use super::ChatRequest;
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

    /// Whether the provider itself constrains the reply to
    /// [`ChatRequest::output_schema`]. Agents use tool calls for structured
    /// answers when it does not. The default is `false`.
    fn supports_native_structured_output(&self) -> bool {
        false
    }

    /// Whether the model accepts inline content of this media type, such as
    /// `image/png` or `audio/wav`; `image/*` stands for an image given by URL.
    ///
    /// The default is conservative: common images (PNG, JPEG, GIF, WebP, and
    /// URLs) only. Providers that accept more, or no images, override it.
    fn supports_media(&self, media_type: &str) -> bool {
        matches!(media_type, "image/png" | "image/jpeg" | "image/gif" | "image/webp" | "image/*")
    }

    /// Produces a complete reply.
    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage>;

    /// Streams a reply. The default yields the complete reply as one chunk.
    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let message = self.generate(request).await?;
        Ok(stream::iter([Ok(message.into())]).boxed())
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
