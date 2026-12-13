//! Conversation histories, and a chat model wrapper that keeps one per
//! session, like `RunnableWithMessageHistory` in LangChain JS.
//!
//! [`ChatMessageHistory`] stores the messages of one conversation.
//! [`InMemoryChatMessageHistory`] keeps them in process memory; the
//! integration crates store them in files, Redis, PostgreSQL, DynamoDB or
//! Firestore. [`WithMessageHistory`] loads a session's history before every
//! call, sends it ahead of the new input, and saves the input and the reply.
//!
//! Agents built on `langgraph` normally keep their conversation in a
//! checkpointer instead, which also saves tool calls and graph state; use a
//! message history for plain chat models and simple chains.
//!
//! ```
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::collections::HashMap;
//! use std::sync::{Arc, Mutex};
//! use langchain_core::chat_history::{
//!     ChatMessageHistory, InMemoryChatMessageHistory, WithMessageHistory,
//! };
//! use langchain_core::testing::FakeChatModel;
//! use langchain_core::{AiMessage, ChatModel, ChatRequest, Message};
//!
//! let sessions: Mutex<HashMap<String, Arc<InMemoryChatMessageHistory>>> = Mutex::default();
//! let model = FakeChatModel::new([Ok(AiMessage::new("Hi Ada"))]);
//! let chat = WithMessageHistory::new(model, move |session: &str| -> Arc<dyn ChatMessageHistory> {
//!     let mut sessions = sessions.lock().unwrap_or_else(|e| e.into_inner());
//!     sessions.entry(session.to_owned()).or_default().clone()
//! })
//! .session("user-42");
//! let reply = chat.generate(&ChatRequest::new(vec![Message::human("I am Ada")])).await?;
//! assert_eq!(reply.text(), "Hi Ada");
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use crate::Result;
use crate::language_models::{ChatModel, ChatRequest, ChunkStream};
use crate::messages::{AiMessage, Message, MessageAccumulator};

/// The messages of one conversation, oldest first.
#[async_trait]
pub trait ChatMessageHistory: Send + Sync {
    /// Every stored message, oldest first.
    async fn get_messages(&self) -> Result<Vec<Message>>;

    /// Appends messages, keeping their order.
    async fn add_messages(&self, messages: Vec<Message>) -> Result<()>;

    /// Removes every message of the conversation.
    async fn clear(&self) -> Result<()>;

    /// Appends one message.
    async fn add_message(&self, message: Message) -> Result<()> {
        self.add_messages(vec![message]).await
    }
}

/// A history in process memory, lost when the process ends.
#[derive(Debug, Default)]
pub struct InMemoryChatMessageHistory {
    messages: Mutex<Vec<Message>>,
}

impl InMemoryChatMessageHistory {
    /// Creates an empty history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a history holding `messages`.
    pub fn with_messages(messages: Vec<Message>) -> Self {
        Self { messages: Mutex::new(messages) }
    }

    /// Number of stored messages.
    pub fn len(&self) -> usize {
        self.messages.lock().unwrap_or_else(PoisonError::into_inner).len()
    }

    /// Whether nothing is stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[async_trait]
impl ChatMessageHistory for InMemoryChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        Ok(self.messages.lock().unwrap_or_else(PoisonError::into_inner).clone())
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        self.messages.lock().unwrap_or_else(PoisonError::into_inner).extend(messages);
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        self.messages.lock().unwrap_or_else(PoisonError::into_inner).clear();
        Ok(())
    }
}

/// Returns the history of a session id.
pub type HistoryFactory = Arc<dyn Fn(&str) -> Arc<dyn ChatMessageHistory> + Send + Sync>;

/// A chat model that remembers the conversation of a session.
///
/// Before each call it asks the factory for the history of its session id,
/// and sends the request's leading system messages, then the stored
/// messages, then the rest of the request. After a successful reply it
/// stores the request's non-system messages and the reply. A streamed reply
/// is stored once the stream ends without error; if storing fails, the
/// stream ends with that error. Failed or dropped calls store nothing.
///
/// Calls on the same session should not overlap: each one reads the history
/// before the other has saved, so neither sees the other's turn.
///
/// Agents normally keep their conversation in a `langgraph` checkpointer
/// instead; see the [module documentation](self).
pub struct WithMessageHistory<M> {
    inner: Arc<M>,
    factory: HistoryFactory,
    session_id: String,
}

impl<M> Clone for WithMessageHistory<M> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            factory: Arc::clone(&self.factory),
            session_id: self.session_id.clone(),
        }
    }
}

impl<M> fmt::Debug for WithMessageHistory<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WithMessageHistory").field("session_id", &self.session_id).finish()
    }
}

impl<M: ChatModel> WithMessageHistory<M> {
    /// Wraps `model`; `factory` returns the history of a session id. The
    /// session id starts as `default`; choose one with
    /// [`session`](Self::session).
    pub fn new(
        model: M,
        factory: impl Fn(&str) -> Arc<dyn ChatMessageHistory> + Send + Sync + 'static,
    ) -> Self {
        Self { inner: Arc::new(model), factory: Arc::new(factory), session_id: "default".into() }
    }

    /// A wrapper for `session_id` that shares the model and the factory.
    #[must_use]
    pub fn session(&self, session_id: impl Into<String>) -> Self {
        Self { session_id: session_id.into(), ..self.clone() }
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The history of the session.
    pub fn history(&self) -> Arc<dyn ChatMessageHistory> {
        (self.factory)(&self.session_id)
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// The request sent to the model, and the messages to store with the
    /// reply.
    async fn prepare(
        &self,
        history: &dyn ChatMessageHistory,
        request: &ChatRequest,
    ) -> Result<(ChatRequest, Vec<Message>)> {
        let stored = history.get_messages().await?;
        let system = request
            .messages
            .iter()
            .take_while(|message| matches!(message, Message::System { .. }))
            .count();
        let input: Vec<Message> = request.messages[system..]
            .iter()
            .filter(|message| !matches!(message, Message::System { .. }))
            .cloned()
            .collect();
        let mut messages = Vec::with_capacity(request.messages.len() + stored.len());
        messages.extend_from_slice(&request.messages[..system]);
        messages.extend(stored);
        messages.extend_from_slice(&request.messages[system..]);
        let full = ChatRequest { messages, ..request.clone() };
        Ok((full, input))
    }
}

struct Saving {
    inner: ChunkStream,
    accumulator: Option<MessageAccumulator>,
    seen: bool,
    history: Arc<dyn ChatMessageHistory>,
    input: Vec<Message>,
}

#[async_trait]
impl<M: ChatModel + 'static> ChatModel for WithMessageHistory<M> {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<crate::language_models::ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &crate::language_models::ChatRequest,
    ) -> crate::language_models::StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    fn llm_string(
        &self,
        call: &crate::language_models::ChatRequest,
        settings: &crate::language_models::ChatRequest,
    ) -> Option<String> {
        self.inner.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        let history = self.history();
        let (full, mut input) = self.prepare(history.as_ref(), request).await?;
        let reply = self.inner.generate(&full).await?;
        input.push(Message::Ai(reply.clone()));
        history.add_messages(input).await?;
        Ok(reply)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let history = self.history();
        let (full, input) = self.prepare(history.as_ref(), request).await?;
        let saving = Saving {
            inner: self.inner.stream(&full).await?,
            accumulator: Some(MessageAccumulator::default()),
            seen: false,
            history,
            input,
        };
        Ok(stream::unfold(Some(saving), |state| async move {
            let mut state = state?;
            match state.inner.next().await {
                Some(Ok(chunk)) => {
                    state.seen = true;
                    if let Some(accumulator) = &mut state.accumulator
                        && let Err(error) = accumulator.push(chunk.clone())
                    {
                        return Some((Err(error), None));
                    }
                    Some((Ok(chunk), Some(state)))
                }
                // Nothing is stored after a failure.
                Some(Err(error)) => Some((Err(error), None)),
                None => {
                    let accumulator = state.accumulator.take()?;
                    if !state.seen {
                        return None;
                    }
                    let mut messages = std::mem::take(&mut state.input);
                    messages.push(Message::Ai(accumulator.finish()));
                    match state.history.add_messages(messages).await {
                        Ok(()) => None,
                        Err(error) => Some((Err(error), None)),
                    }
                }
            }
        })
        .boxed())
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

    use std::collections::HashMap;

    use futures::stream::BoxStream;

    use super::*;
    use crate::Error;
    use crate::language_models::collect_stream;
    use crate::messages::{AiMessageChunk, ContentDelta};
    use crate::testing::FakeChatModel;

    type Sessions = Arc<Mutex<HashMap<String, Arc<InMemoryChatMessageHistory>>>>;

    fn factory(sessions: &Sessions) -> impl Fn(&str) -> Arc<dyn ChatMessageHistory> + use<> {
        let sessions = Arc::clone(sessions);
        move |id: &str| -> Arc<dyn ChatMessageHistory> {
            sessions.lock().unwrap().entry(id.to_owned()).or_default().clone()
        }
    }

    fn texts(messages: &[Message]) -> Vec<String> {
        messages.iter().map(Message::text).collect()
    }

    #[tokio::test]
    async fn in_memory_history_appends_and_clears() {
        let history = InMemoryChatMessageHistory::new();
        history.add_message(Message::human("a")).await.unwrap();
        history.add_messages(vec![Message::ai("b"), Message::human("c")]).await.unwrap();
        assert_eq!(texts(&history.get_messages().await.unwrap()), ["a", "b", "c"]);
        assert_eq!(history.len(), 3);
        history.clear().await.unwrap();
        assert!(history.is_empty());
    }

    #[tokio::test]
    async fn sessions_remember_their_own_turns() {
        let sessions: Sessions = Arc::default();
        let model = FakeChatModel::new([
            Ok(AiMessage::new("r1")),
            Ok(AiMessage::new("r2")),
            Ok(AiMessage::new("r3")),
        ]);
        let chat = WithMessageHistory::new(model, factory(&sessions));
        let alice = chat.session("alice");
        let bob = chat.session("bob");
        let request =
            |text: &str| ChatRequest::new(vec![Message::system("be brief"), Message::human(text)]);

        assert_eq!(alice.generate(&request("q1")).await.unwrap().text(), "r1");
        assert_eq!(alice.generate(&request("q2")).await.unwrap().text(), "r2");
        assert_eq!(bob.generate(&request("q3")).await.unwrap().text(), "r3");

        let sent = chat.inner().requests();
        assert_eq!(texts(&sent[0].messages), ["be brief", "q1"]);
        // The system message stays first; the history follows it.
        assert_eq!(texts(&sent[1].messages), ["be brief", "q1", "r1", "q2"]);
        assert_eq!(texts(&sent[2].messages), ["be brief", "q3"]);
        // System messages are not stored.
        let stored = alice.history().get_messages().await.unwrap();
        assert_eq!(texts(&stored), ["q1", "r1", "q2", "r2"]);
        assert_eq!(texts(&bob.history().get_messages().await.unwrap()), ["q3", "r3"]);
        assert_eq!(alice.session_id(), "alice");
        assert_eq!(chat.session_id(), "default");
    }

    #[tokio::test]
    async fn failed_calls_store_nothing() {
        let sessions: Sessions = Arc::default();
        let model = FakeChatModel::new([Err(Error::Config("down".into()))]);
        let chat = WithMessageHistory::new(model, factory(&sessions)).session("s");
        assert!(chat.generate(&ChatRequest::new(vec![Message::human("q")])).await.is_err());
        assert!(chat.history().get_messages().await.unwrap().is_empty());
    }

    struct Failing;

    #[async_trait]
    impl ChatMessageHistory for Failing {
        async fn get_messages(&self) -> Result<Vec<Message>> {
            Ok(Vec::new())
        }

        async fn add_messages(&self, _: Vec<Message>) -> Result<()> {
            Err(Error::Config("read only".into()))
        }

        async fn clear(&self) -> Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn storage_errors_are_returned() {
        let model = FakeChatModel::new([Ok(AiMessage::new("r")), Ok(AiMessage::new("r"))]);
        let chat = WithMessageHistory::new(model, |_: &str| -> Arc<dyn ChatMessageHistory> {
            Arc::new(Failing)
        });
        let request = ChatRequest::new(vec![Message::human("q")]);
        assert!(chat.generate(&request).await.is_err());
        // The default stream yields the reply, then the storage error.
        let items: Vec<_> = chat.stream(&request).await.unwrap().collect().await;
        assert_eq!(items.len(), 2);
        assert!(items[0].is_ok());
        assert!(items[1].is_err());
    }

    struct Streaming;

    #[async_trait]
    impl ChatModel for Streaming {
        fn provider(&self) -> &str {
            "s"
        }

        fn model_name(&self) -> &str {
            "s"
        }

        async fn generate(&self, _: &ChatRequest) -> Result<AiMessage> {
            Err(Error::Config("stream only".into()))
        }

        async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
            let chunk = |text: &str| {
                Ok(AiMessageChunk {
                    deltas: vec![ContentDelta::Text { index: 0, text: text.into() }],
                    ..AiMessageChunk::default()
                })
            };
            let fail = request.messages.last().is_some_and(|m| m.text() == "fail");
            let mut items = vec![chunk("Hel"), chunk("lo")];
            if fail {
                items.push(Err(Error::Config("cut".into())));
            }
            let stream: BoxStream<'static, _> = stream::iter(items).boxed();
            Ok(stream)
        }
    }

    #[tokio::test]
    async fn streams_are_stored_when_complete() {
        let sessions: Sessions = Arc::default();
        let chat = WithMessageHistory::new(Streaming, factory(&sessions)).session("s");
        let stream = chat.stream(&ChatRequest::new(vec![Message::human("hi")])).await.unwrap();
        assert_eq!(collect_stream(stream).await.unwrap().text(), "Hello");
        assert_eq!(texts(&chat.history().get_messages().await.unwrap()), ["hi", "Hello"]);

        let stream = chat.stream(&ChatRequest::new(vec![Message::human("fail")])).await.unwrap();
        assert!(collect_stream(stream).await.is_err());
        // A dropped stream stores nothing either.
        let mut stream = chat.stream(&ChatRequest::new(vec![Message::human("x")])).await.unwrap();
        assert!(stream.next().await.unwrap().is_ok());
        drop(stream);
        assert_eq!(chat.history().get_messages().await.unwrap().len(), 2);
    }
}
