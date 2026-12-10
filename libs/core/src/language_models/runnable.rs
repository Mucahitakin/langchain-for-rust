//! Adapters from [`ChatModel`] to [`Runnable`].

use std::marker::PhantomData;
use std::sync::Arc;

use futures::future::ready;
use futures::stream::BoxStream;
use futures::{StreamExt, TryStreamExt};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;

use super::{ChatModel, ChatRequest};
use crate::messages::{AiMessage, AiMessageChunk, Message, StopReason};
use crate::runnables::{Runnable, StreamRunnable};
use crate::utils::OutputSchema;
use crate::{Error, Result};

/// Runs a model on messages and returns the full reply.
#[derive(Clone)]
pub struct ModelRunnable {
    model: Arc<dyn ChatModel>,
    bound: ChatRequest,
}

/// The request for `messages` with the bound settings.
fn bound_request(bound: &ChatRequest, messages: Vec<Message>) -> ChatRequest {
    ChatRequest { messages, ..bound.clone() }
}

impl ModelRunnable {
    /// Wraps a model.
    pub fn new(model: Arc<dyn ChatModel>) -> Self {
        Self { model, bound: ChatRequest::default() }
    }

    /// Sends every call with the settings of `request` (tools, tool choice,
    /// stop sequences, temperature, and so on); its messages are ignored.
    /// Python's `model.bind(**kwargs)` and `bind_tools`.
    #[must_use]
    pub fn bind(mut self, request: ChatRequest) -> Self {
        self.bound = ChatRequest { messages: Vec::new(), ..request };
        self
    }
}

impl Runnable for ModelRunnable {
    type Input = Vec<Message>;
    type Output = AiMessage;

    async fn invoke(&self, input: Vec<Message>) -> Result<AiMessage> {
        super::invoke_chat_model(&*self.model, &bound_request(&self.bound, input)).await
    }
}

impl StreamRunnable for ModelRunnable {
    type Chunk = AiMessageChunk;

    async fn stream(&self, input: Vec<Message>) -> Result<BoxStream<'static, Result<Self::Chunk>>> {
        self.model.stream(&bound_request(&self.bound, input)).await
    }
}

/// Runs a model on messages and returns only its text.
#[derive(Clone)]
pub struct ModelText {
    model: Arc<dyn ChatModel>,
    bound: ChatRequest,
}

impl ModelText {
    /// Wraps a model.
    pub fn new(model: Arc<dyn ChatModel>) -> Self {
        Self { model, bound: ChatRequest::default() }
    }

    /// Sends every call with the settings of `request`; see
    /// [`ModelRunnable::bind`].
    #[must_use]
    pub fn bind(mut self, request: ChatRequest) -> Self {
        self.bound = ChatRequest { messages: Vec::new(), ..request };
        self
    }
}

impl Runnable for ModelText {
    type Input = Vec<Message>;
    type Output = String;

    async fn invoke(&self, input: Vec<Message>) -> Result<String> {
        Ok(super::invoke_chat_model(&*self.model, &bound_request(&self.bound, input)).await?.text())
    }
}

impl StreamRunnable for ModelText {
    type Chunk = String;

    async fn stream(&self, input: Vec<Message>) -> Result<BoxStream<'static, Result<String>>> {
        let chunks = self.model.stream(&bound_request(&self.bound, input)).await?;
        Ok(chunks.map_ok(|chunk| chunk.text()).try_filter(|text| ready(!text.is_empty())).boxed())
    }
}

/// Runs a model with a schema and deserializes the reply into `T`.
pub struct StructuredModel<T> {
    model: Arc<dyn ChatModel>,
    schema: OutputSchema,
    output: PhantomData<fn() -> T>,
}

impl<T: JsonSchema + DeserializeOwned> StructuredModel<T> {
    /// Wraps a model. `name` labels the schema for the provider.
    pub fn new(model: Arc<dyn ChatModel>, name: impl Into<String>) -> Result<Self> {
        Ok(Self { model, schema: OutputSchema::of::<T>(name)?, output: PhantomData })
    }
}

impl<T: DeserializeOwned + Send> Runnable for StructuredModel<T> {
    type Input = Vec<Message>;
    type Output = T;

    async fn invoke(&self, input: Vec<Message>) -> Result<T> {
        let request = ChatRequest::new(input).with_output_schema(self.schema.clone());
        let reply = super::invoke_chat_model(&*self.model, &request).await?;
        match reply.stop_reason {
            Some(StopReason::Refusal) => {
                return Err(Error::Parse("the model declined to answer".into()));
            }
            Some(StopReason::MaxTokens) => {
                return Err(Error::Parse("the answer was cut off by the token limit".into()));
            }
            _ => {}
        }
        serde_json::from_str(&reply.text()).map_err(|e| Error::Parse(e.to_string()))
    }
}
