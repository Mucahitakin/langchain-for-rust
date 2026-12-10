//! Deterministic stand-ins for models, for tests and offline examples.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use crate::language_models::{ChatModel, ChatRequest, ChunkStream, StructuredOutputStyle};
use crate::messages::{AiMessage, AiMessageChunk, ContentBlock, ContentDelta};
use crate::{Embeddings, Error, Result};

pub use crate::language_models::{
    FakeListChatModel, FakeListLlm, FakeMessagesListChatModel, FakeResponseChatModel,
    FakeStreamingListLlm, GenericFakeChatModel, ParrotFakeChatModel,
};

/// A chat model that returns scripted replies and records requests.
///
/// By default [`stream`](ChatModel::stream) yields each reply as one chunk;
/// [`with_chunk_chars`](Self::with_chunk_chars) splits the text into pieces,
/// to test streaming.
#[derive(Default)]
pub struct FakeChatModel {
    replies: Mutex<VecDeque<Result<AiMessage>>>,
    requests: Mutex<Vec<ChatRequest>>,
    chunk_chars: Option<usize>,
    style: StructuredOutputStyle,
}

impl FakeChatModel {
    /// Creates a model that gives these replies in order, then fails.
    pub fn new(replies: impl IntoIterator<Item = Result<AiMessage>>) -> Self {
        Self {
            replies: Mutex::new(replies.into_iter().collect()),
            requests: Mutex::default(),
            chunk_chars: None,
            style: StructuredOutputStyle::LANGCHAIN_CORE,
        }
    }

    /// Does structured output the way `style` says, to test integrations'
    /// styles; [`StructuredOutputStyle::LANGCHAIN_CORE`] by default.
    #[must_use]
    pub fn with_structured_output_style(mut self, style: StructuredOutputStyle) -> Self {
        self.style = style;
        self
    }

    /// Streams text in pieces of at most `chars` characters (at least 1).
    /// Other content blocks arrive whole; the last chunk carries the
    /// identifier, stop reason, and usage.
    #[must_use]
    pub fn with_chunk_chars(mut self, chars: usize) -> Self {
        self.chunk_chars = Some(chars.max(1));
        self
    }

    /// Requests received so far.
    pub fn requests(&self) -> Vec<ChatRequest> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

#[async_trait]
impl ChatModel for FakeChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        "fake"
    }

    fn structured_output_style(&self, _request: &ChatRequest) -> StructuredOutputStyle {
        self.style
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner).push(request.clone());
        self.replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| Err(Error::Config("the fake model has no replies left".into())))
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let message = self.generate(request).await?;
        let chunks = match self.chunk_chars {
            Some(chars) => split_reply(message, chars),
            None => vec![message.into()],
        };
        Ok(stream::iter(chunks.into_iter().map(Ok)).boxed())
    }
}

/// Splits a reply into chunks with text pieces of at most `chars` characters.
fn split_reply(message: AiMessage, chars: usize) -> Vec<AiMessageChunk> {
    let AiMessage {
        content,
        id,
        model,
        stop_reason,
        usage,
        name,
        additional_kwargs,
        response_metadata,
    } = message;
    let mut chunks = Vec::new();
    for (index, block) in (0..).zip(content) {
        match block {
            ContentBlock::Text { text, .. } => {
                let letters: Vec<char> = text.chars().collect();
                for piece in letters.chunks(chars) {
                    let text = piece.iter().collect();
                    chunks.push(AiMessageChunk {
                        deltas: vec![ContentDelta::Text { index, text }],
                        ..AiMessageChunk::default()
                    });
                }
            }
            block => chunks.push(AiMessageChunk {
                deltas: vec![ContentDelta::Block { index, block }],
                ..AiMessageChunk::default()
            }),
        }
    }
    if chunks.is_empty() {
        chunks.push(AiMessageChunk::default());
    }
    if let Some(last) = chunks.last_mut() {
        last.id = id;
        last.model = model;
        last.stop_reason = stop_reason;
        last.usage = usage;
        last.name = name;
        last.additional_kwargs = additional_kwargs;
        last.response_metadata = response_metadata;
        last.chunk_position = Some(crate::messages::ChunkPosition::Last);
    }
    chunks
}

/// Bag-of-words embeddings by feature hashing. Texts sharing words are close;
/// meaning is not captured, so do not use it for real search.
#[derive(Debug, Clone, Copy)]
pub struct HashEmbeddings {
    dimension: usize,
}

impl HashEmbeddings {
    /// Creates embeddings of at least one dimension.
    pub fn new(dimension: usize) -> Self {
        Self { dimension: dimension.max(1) }
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0; self.dimension];
        for word in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            // FNV-1a: stable across platforms and releases, unlike std's hasher.
            let hash = word.to_lowercase().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            vector[(hash % self.dimension as u64) as usize] += 1.0;
        }
        vector
    }
}

#[async_trait]
impl Embeddings for HashEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed(t)).collect())
    }
}
