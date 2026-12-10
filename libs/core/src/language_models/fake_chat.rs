//! Scripted chat models for tests. Python's
//! `langchain_core.language_models.fake_chat_models`.
//!
//! [`FakeChatModel`](crate::testing::FakeChatModel) of
//! [`testing`](crate::testing) is this crate's own scripted model, which
//! records requests; Python's `FakeChatModel`, which always answers
//! `"fake response"`, is [`FakeResponseChatModel`].

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;
use serde_json::{Map, Value};

use super::{ChatModel, ChatRequest, ChunkStream};
use crate::messages::{
    AiMessage, AiMessageChunk, ChunkPosition, ContentBlock, ContentDelta, Message,
};
use crate::{Error, Result};

/// A cycling position in a list of responses, Python's `i`.
#[derive(Debug, Default)]
struct Cycle(Mutex<usize>);

impl Cycle {
    /// The current index, then advances it, starting over after `len - 1`.
    /// Fails as Python's `self.responses[self.i]` does on an empty list.
    fn next(&self, len: usize) -> Result<usize> {
        let mut i = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let current = *i;
        if current >= len {
            return Err(Error::InvalidInput("list index out of range".into()));
        }
        *i = if current + 1 < len { current + 1 } else { 0 };
        Ok(current)
    }

    fn get(&self) -> usize {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

async fn pause(sleep: Option<Duration>) {
    if let Some(sleep) = sleep {
        tokio::time::sleep(sleep).await;
    }
}

/// Cycles through text responses, Python's `FakeListChatModel`. Streaming
/// yields one character per chunk, the last one marked
/// [`ChunkPosition::Last`], and can fail at a chosen chunk.
#[derive(Debug, Default)]
pub struct FakeListChatModel {
    responses: Vec<String>,
    sleep: Option<Duration>,
    error_on_chunk_number: Option<usize>,
    i: Cycle,
}

impl FakeListChatModel {
    /// Creates a model with these responses.
    pub fn new<S: Into<String>>(responses: impl IntoIterator<Item = S>) -> Self {
        Self { responses: responses.into_iter().map(Into::into).collect(), ..Self::default() }
    }

    /// Waits before each response, and before each streamed chunk. Python's
    /// `sleep`.
    #[must_use]
    pub fn with_sleep(mut self, sleep: Duration) -> Self {
        self.sleep = Some(sleep);
        self
    }

    /// Fails with `FakeListChatModelError` instead of yielding this streamed
    /// chunk (counting from 0). Python's `error_on_chunk_number`.
    #[must_use]
    pub fn with_error_on_chunk_number(mut self, chunk: usize) -> Self {
        self.error_on_chunk_number = Some(chunk);
        self
    }

    /// The index of the next response, Python's `i`.
    pub fn index(&self) -> usize {
        self.i.get()
    }

    /// The responses, Python's `responses`.
    pub fn responses(&self) -> &[String] {
        &self.responses
    }
}

#[async_trait]
impl ChatModel for FakeListChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    /// Python's `_llm_type`.
    fn model_name(&self) -> &str {
        "fake-list-chat-model"
    }

    async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
        pause(self.sleep).await;
        let i = self.i.next(self.responses.len())?;
        Ok(AiMessage::new(self.responses[i].clone()))
    }

    async fn stream(&self, _request: &ChatRequest) -> Result<ChunkStream> {
        let i = self.i.next(self.responses.len())?;
        let letters: Vec<char> = self.responses[i].chars().collect();
        let (sleep, fail_at) = (self.sleep, self.error_on_chunk_number);
        let last = letters.len().saturating_sub(1);
        let mut chunks = Vec::with_capacity(letters.len());
        for (index, letter) in letters.into_iter().enumerate() {
            if fail_at == Some(index) {
                chunks.push(Err(Error::InvalidInput("FakeListChatModelError".into())));
                break;
            }
            chunks.push(Ok(AiMessageChunk {
                deltas: vec![ContentDelta::Text { index: 0, text: letter.to_string() }],
                chunk_position: (index == last).then_some(ChunkPosition::Last),
                ..AiMessageChunk::default()
            }));
        }
        Ok(stream::iter(chunks)
            .then(move |chunk| async move {
                pause(sleep).await;
                chunk
            })
            .boxed())
    }
}

/// Cycles through complete replies, Python's `FakeMessagesListChatModel`.
#[derive(Debug, Default)]
pub struct FakeMessagesListChatModel {
    responses: Vec<AiMessage>,
    sleep: Option<Duration>,
    i: Cycle,
}

impl FakeMessagesListChatModel {
    /// Creates a model with these replies.
    pub fn new(responses: impl IntoIterator<Item = AiMessage>) -> Self {
        Self { responses: responses.into_iter().collect(), ..Self::default() }
    }

    /// Waits before each reply. Python's `sleep`.
    #[must_use]
    pub fn with_sleep(mut self, sleep: Duration) -> Self {
        self.sleep = Some(sleep);
        self
    }

    /// The index of the next reply, Python's `i`.
    pub fn index(&self) -> usize {
        self.i.get()
    }
}

#[async_trait]
impl ChatModel for FakeMessagesListChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    /// Python's `_llm_type`.
    fn model_name(&self) -> &str {
        "fake-messages-list-chat-model"
    }

    async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
        pause(self.sleep).await;
        let i = self.i.next(self.responses.len())?;
        Ok(self.responses[i].clone())
    }
}

/// Always answers `"fake response"`, Python's `FakeChatModel`.
#[derive(Debug, Clone, Copy, Default)]
pub struct FakeResponseChatModel;

#[async_trait]
impl ChatModel for FakeResponseChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    /// Python's `_llm_type`.
    fn model_name(&self) -> &str {
        "fake-chat-model"
    }

    async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
        Ok(AiMessage::new("fake response"))
    }
}

/// Answers with the next reply of a list, Python's `GenericFakeChatModel`
/// (which takes an iterator; here the list is consumed). Streaming splits
/// the text on whitespace, keeping each whitespace character as its own
/// chunk, then yields one chunk per `additional_kwargs` entry (a
/// `function_call`'s string values split after commas), as Python does.
/// Like Python, it streams only the text and `additional_kwargs` of a reply.
#[derive(Debug, Default)]
pub struct GenericFakeChatModel {
    messages: Mutex<VecDeque<AiMessage>>,
}

impl GenericFakeChatModel {
    /// Creates a model with these replies; text becomes a text reply.
    pub fn new<M: Into<AiMessage>>(messages: impl IntoIterator<Item = M>) -> Self {
        Self { messages: Mutex::new(messages.into_iter().map(Into::into).collect()) }
    }

    fn next(&self) -> Result<AiMessage> {
        self.messages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .ok_or_else(|| Error::InvalidInput("StopIteration".into()))
    }
}

impl From<&str> for AiMessage {
    fn from(text: &str) -> Self {
        Self::new(text)
    }
}

impl From<String> for AiMessage {
    fn from(text: String) -> Self {
        Self::new(text)
    }
}

/// Python's `re.split(r"(\s)", text)`: the pieces between whitespace
/// characters, with each whitespace character kept as its own piece.
fn split_on_whitespace(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_whitespace() {
            pieces.push(std::mem::take(&mut current));
            pieces.push(c.to_string());
        } else {
            current.push(c);
        }
    }
    pieces.push(current);
    pieces
}

/// Python's `re.split(r"(,)", text)`.
fn split_on_commas(text: &str) -> Vec<String> {
    let mut pieces = Vec::new();
    for (i, piece) in text.split(',').enumerate() {
        if i > 0 {
            pieces.push(",".to_owned());
        }
        pieces.push(piece.to_owned());
    }
    pieces
}

#[async_trait]
impl ChatModel for GenericFakeChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    /// Python's `_llm_type`.
    fn model_name(&self) -> &str {
        "generic-fake-chat-model"
    }

    async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
        self.next()
    }

    async fn stream(&self, _request: &ChatRequest) -> Result<ChunkStream> {
        let message = self.next()?;
        let id = message.id.clone();
        let chunk = |deltas: Vec<ContentDelta>, kwargs: Map<String, Value>| AiMessageChunk {
            deltas,
            id: id.clone(),
            additional_kwargs: kwargs,
            ..AiMessageChunk::default()
        };
        let mut chunks = Vec::new();
        let text = message.text();
        if !text.is_empty() {
            let pieces = split_on_whitespace(&text);
            let last = pieces.len() - 1;
            for (index, piece) in pieces.into_iter().enumerate() {
                let mut c = chunk(vec![ContentDelta::Text { index: 0, text: piece }], Map::new());
                if index == last && message.additional_kwargs.is_empty() {
                    c.chunk_position = Some(ChunkPosition::Last);
                }
                chunks.push(Ok(c));
            }
        }
        for (key, value) in &message.additional_kwargs {
            let single = |key: &str, value: Value| {
                let mut kwargs = Map::new();
                kwargs.insert(key.to_owned(), value);
                kwargs
            };
            match (key.as_str(), value) {
                ("function_call", Value::Object(call)) => {
                    for (field, value) in call {
                        let values = match value {
                            Value::String(text) => {
                                split_on_commas(text).into_iter().map(Value::String).collect()
                            }
                            other => vec![other.clone()],
                        };
                        for value in values {
                            let kwargs =
                                single("function_call", Value::Object(single(field, value)));
                            chunks.push(Ok(chunk(Vec::new(), kwargs)));
                        }
                    }
                }
                _ => chunks.push(Ok(chunk(Vec::new(), single(key, value.clone())))),
            }
        }
        Ok(stream::iter(chunks).boxed())
    }
}

/// Answers with the last message it was given, Python's
/// `ParrotFakeChatModel`. A reply is returned as it is; other messages
/// become a reply with their content, name and id.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParrotFakeChatModel;

#[async_trait]
impl ChatModel for ParrotFakeChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    /// Python's `_llm_type`.
    fn model_name(&self) -> &str {
        "parrot-fake-chat-model"
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let Some(last) = request.messages.last() else {
            return Err(Error::InvalidInput("messages list cannot be empty.".into()));
        };
        Ok(match last {
            Message::Ai(reply) => reply.clone(),
            Message::Human { content, .. } => AiMessage {
                content: content.clone(),
                name: last.name().map(str::to_owned),
                id: last.id().map(str::to_owned),
                ..AiMessage::default()
            },
            other => AiMessage {
                content: vec![ContentBlock::text(other.text())],
                name: other.name().map(str::to_owned),
                id: other.id().map(str::to_owned),
                ..AiMessage::default()
            },
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use futures::TryStreamExt;
    use serde_json::json;

    use super::*;
    use crate::language_models::collect_stream;

    fn request() -> ChatRequest {
        ChatRequest::new(vec![Message::human("hi")])
    }

    #[tokio::test]
    async fn fake_list_chat_model_cycles() {
        let model = FakeListChatModel::new(["a", "b"]);
        let mut texts = Vec::new();
        for _ in 0..3 {
            texts.push(model.generate(&request()).await.unwrap().text());
        }
        assert_eq!(texts, ["a", "b", "a"]);
        assert_eq!(model.index(), 1);
        let chunks: Vec<_> = model.stream(&request()).await.unwrap().try_collect().await.unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].chunk_position, Some(ChunkPosition::Last));
        assert!(FakeListChatModel::new(Vec::<String>::new()).generate(&request()).await.is_err());
    }

    #[tokio::test]
    async fn fake_list_chat_model_streams_letters_and_fails_on_request() {
        let model = FakeListChatModel::new(["abc"]);
        let chunks: Vec<_> = model.stream(&request()).await.unwrap().try_collect().await.unwrap();
        let texts: Vec<String> = chunks.iter().map(AiMessageChunk::text).collect();
        assert_eq!(texts, ["a", "b", "c"]);
        assert_eq!(chunks[0].chunk_position, None);
        assert_eq!(chunks[2].chunk_position, Some(ChunkPosition::Last));
        let failing = FakeListChatModel::new(["abc"]).with_error_on_chunk_number(1);
        let results: Vec<_> = failing.stream(&request()).await.unwrap().collect().await;
        assert_eq!(results.len(), 2);
        assert!(results[0].is_ok());
        assert_eq!(
            results[1].as_ref().err().map(ToString::to_string).as_deref(),
            Some("invalid input: FakeListChatModelError")
        );
    }

    #[tokio::test]
    async fn messages_list_and_fixed_models() {
        let model = FakeMessagesListChatModel::new([AiMessage::new("x"), AiMessage::new("y")]);
        assert_eq!(model.generate(&request()).await.unwrap().text(), "x");
        assert_eq!(model.generate(&request()).await.unwrap().text(), "y");
        assert_eq!(model.generate(&request()).await.unwrap().text(), "x");
        assert_eq!(
            FakeResponseChatModel.generate(&request()).await.unwrap().text(),
            "fake response"
        );
        let parrot = ParrotFakeChatModel.generate(&request()).await.unwrap();
        assert_eq!(parrot.text(), "hi");
        assert!(ParrotFakeChatModel.generate(&ChatRequest::default()).await.is_err());
    }

    #[tokio::test]
    async fn generic_fake_chat_model_streams_tokens_and_kwargs() {
        let mut with_call = AiMessage::new("");
        with_call.id = Some("m".into());
        with_call.additional_kwargs.insert(
            "function_call".into(),
            json!({"name": "f", "arguments": "{\"a\": 1, \"b\": 2}"}),
        );
        let model = GenericFakeChatModel::new([AiMessage::new("hello  world"), with_call]);
        let chunks: Vec<_> = model.stream(&request()).await.unwrap().try_collect().await.unwrap();
        let texts: Vec<String> = chunks.iter().map(AiMessageChunk::text).collect();
        assert_eq!(texts, ["hello", " ", "", " ", "world"]);
        assert_eq!(chunks[4].chunk_position, Some(ChunkPosition::Last));
        let chunks: Vec<_> = model.stream(&request()).await.unwrap().try_collect().await.unwrap();
        // "name" is one chunk; the arguments split after the comma.
        assert_eq!(chunks.len(), 4);
        assert!(chunks.iter().all(|c| c.id.as_deref() == Some("m")));
        let joined =
            collect_stream(stream::iter(chunks.into_iter().map(Ok)).boxed()).await.unwrap();
        assert_eq!(
            joined.additional_kwargs["function_call"],
            json!({"name": "f", "arguments": "{\"a\": 1, \"b\": 2}"})
        );
        assert!(model.generate(&request()).await.is_err());
    }
}
