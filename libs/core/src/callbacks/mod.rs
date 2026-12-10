//! Events of a run and handlers that receive them, like LangChain callbacks
//! and the v2 format of `streamEvents`.
//!
//! The types live here rather than in a runtime crate so that any crate can
//! implement a [`CallbackHandler`] (a tracer, a logger, a UI bridge) without
//! depending on the runtime that produces the events. LangGraph's
//! `RunConfig::with_callbacks` attaches handlers to a run, and its
//! `stream_events` yields the same [`StreamEvent`]s as a stream.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Result;

mod usage;

pub use usage::{UsageMetadataCallbackHandler, get_usage_metadata_callback};

/// What happened, named as in LangChain's `streamEvents` v2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum EventType {
    /// A graph, subgraph, or node started; `data.input` holds its input.
    OnChainStart,
    /// A graph produced intermediate output in `data.chunk`, such as its state
    /// after a step.
    OnChainStream,
    /// A graph or node finished; `data.output` holds its output.
    OnChainEnd,
    /// A graph or node failed or was interrupted; `data.error` says why.
    OnChainError,
    /// A chat model was called; `data.input` holds the request.
    OnChatModelStart,
    /// Part of a chat model reply arrived in `data.chunk`.
    OnChatModelStream,
    /// A chat model replied; `data.output` holds the whole reply.
    OnChatModelEnd,
    /// A chat model call failed; `data.error` says why.
    OnChatModelError,
    /// A tool call started; `data.input` holds the arguments.
    OnToolStart,
    /// A tool call ended; `data.output` holds the tool message.
    OnToolEnd,
    /// A tool call failed; `data.error` says why and `data.output` holds the
    /// message shown to the model, if any.
    OnToolError,
    /// A retriever was called; `data.input` holds the query.
    OnRetrieverStart,
    /// A retriever returned; `data.output` holds the documents.
    OnRetrieverEnd,
    /// A retriever failed; `data.error` says why.
    OnRetrieverError,
    /// A node dispatched a custom event; `data.chunk` holds its payload.
    OnCustomEvent,
}

impl EventType {
    /// The name used by LangChain, such as `on_chain_start`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::OnChainStart => "on_chain_start",
            Self::OnChainStream => "on_chain_stream",
            Self::OnChainEnd => "on_chain_end",
            Self::OnChainError => "on_chain_error",
            Self::OnChatModelStart => "on_chat_model_start",
            Self::OnChatModelStream => "on_chat_model_stream",
            Self::OnChatModelEnd => "on_chat_model_end",
            Self::OnChatModelError => "on_chat_model_error",
            Self::OnToolStart => "on_tool_start",
            Self::OnToolEnd => "on_tool_end",
            Self::OnToolError => "on_tool_error",
            Self::OnRetrieverStart => "on_retriever_start",
            Self::OnRetrieverEnd => "on_retriever_end",
            Self::OnRetrieverError => "on_retriever_error",
            Self::OnCustomEvent => "on_custom_event",
        }
    }

    /// The kind of run the event belongs to, as filtered by
    /// [`EventFilter::include_types`]: `chain`, `chat_model`, `tool`,
    /// `retriever`, or `custom`.
    pub fn run_type(self) -> &'static str {
        match self {
            Self::OnChainStart | Self::OnChainStream | Self::OnChainEnd | Self::OnChainError => {
                "chain"
            }
            Self::OnChatModelStart
            | Self::OnChatModelStream
            | Self::OnChatModelEnd
            | Self::OnChatModelError => "chat_model",
            Self::OnToolStart | Self::OnToolEnd | Self::OnToolError => "tool",
            Self::OnRetrieverStart | Self::OnRetrieverEnd | Self::OnRetrieverError => "retriever",
            Self::OnCustomEvent => "custom",
        }
    }
}

impl std::fmt::Display for EventType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl PartialEq<&str> for EventType {
    fn eq(&self, other: &&str) -> bool {
        self.as_str() == *other
    }
}

/// Payload of a [`StreamEvent`]; which fields are set depends on its
/// [`EventType`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EventData {
    /// Input of the run, on start events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<Value>,
    /// Output of the run, on end events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Value>,
    /// A piece of output, on stream and custom events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<Value>,
    /// Why the run failed, on error events.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl EventData {
    /// Data with an input.
    pub fn input(input: Value) -> Self {
        Self { input: Some(input), ..Self::default() }
    }

    /// Data with an output.
    pub fn output(output: Value) -> Self {
        Self { output: Some(output), ..Self::default() }
    }

    /// Data with a chunk.
    pub fn chunk(chunk: Value) -> Self {
        Self { chunk: Some(chunk), ..Self::default() }
    }

    /// Data with an error.
    pub fn error(error: impl Into<String>) -> Self {
        Self { error: Some(error.into()), ..Self::default() }
    }
}

/// One event of a run, in the format of LangChain's `streamEvents` v2.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamEvent {
    /// What happened.
    pub event: EventType,
    /// Name of the run: the graph, node, model, or tool; for custom events,
    /// the name given when dispatching.
    pub name: String,
    /// Identifier of the run; its start, stream, and end events share it.
    /// Custom events carry the run that dispatched them.
    pub run_id: String,
    /// Identifiers of the enclosing runs, outermost first.
    pub parent_ids: Vec<String>,
    /// Tags of the run, inherited from the enclosing runs.
    pub tags: Vec<String>,
    /// Metadata of the run, inherited from the enclosing runs. Graph nodes
    /// add `langgraph_node` and `langgraph_step`; chat models add
    /// `ls_provider` and `ls_model_name`.
    pub metadata: Map<String, Value>,
    /// Payload.
    pub data: EventData,
}

/// Receives the events of a run, like a LangChain callback handler.
///
/// Every method defaults to doing nothing; [`on_event`](Self::on_event)
/// dispatches to the method of the event's type, so override either it or
/// the methods you need. Handlers see events in the order they happened and
/// one at a time; a slow handler delays later events, not the run.
///
/// An error or a panic in a handler is logged and the run goes on, unless
/// [`raise_error`](Self::raise_error) is `true`: then the run fails with the
/// error at its next step and when it ends.
#[async_trait]
pub trait CallbackHandler: Send + Sync {
    /// Whether an error of this handler fails the run. `false` by default.
    fn raise_error(&self) -> bool {
        false
    }

    /// Receives every event; the default calls the method of its type.
    async fn on_event(&self, event: &StreamEvent) -> Result<()> {
        match event.event {
            EventType::OnChainStart => self.on_chain_start(event).await,
            EventType::OnChainStream => self.on_chain_stream(event).await,
            EventType::OnChainEnd => self.on_chain_end(event).await,
            EventType::OnChainError => self.on_chain_error(event).await,
            EventType::OnChatModelStart => self.on_chat_model_start(event).await,
            EventType::OnChatModelStream => self.on_chat_model_stream(event).await,
            EventType::OnChatModelEnd => self.on_chat_model_end(event).await,
            EventType::OnChatModelError => self.on_chat_model_error(event).await,
            EventType::OnToolStart => self.on_tool_start(event).await,
            EventType::OnToolEnd => self.on_tool_end(event).await,
            EventType::OnToolError => self.on_tool_error(event).await,
            EventType::OnRetrieverStart => self.on_retriever_start(event).await,
            EventType::OnRetrieverEnd => self.on_retriever_end(event).await,
            EventType::OnRetrieverError => self.on_retriever_error(event).await,
            EventType::OnCustomEvent => self.on_custom_event(event).await,
        }
    }

    /// A graph, subgraph, or node started.
    async fn on_chain_start(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A graph produced intermediate output.
    async fn on_chain_stream(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A graph, subgraph, or node finished.
    async fn on_chain_end(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A graph, subgraph, or node failed or was interrupted.
    async fn on_chain_error(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A chat model was called.
    async fn on_chat_model_start(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// Part of a chat model reply arrived.
    async fn on_chat_model_stream(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A chat model replied.
    async fn on_chat_model_end(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A chat model call failed.
    async fn on_chat_model_error(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A tool call started.
    async fn on_tool_start(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A tool call ended.
    async fn on_tool_end(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A tool call failed.
    async fn on_tool_error(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A retriever was called.
    async fn on_retriever_start(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A retriever returned.
    async fn on_retriever_end(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A retriever failed.
    async fn on_retriever_error(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }

    /// A custom event was dispatched.
    async fn on_custom_event(&self, _event: &StreamEvent) -> Result<()> {
        Ok(())
    }
}

/// Which events a stream yields, like the `include_*` and `exclude_*`
/// arguments of LangChain's `streamEvents`.
///
/// An event passes if no `include_*` list is set or it matches any of them
/// (by name, by [`EventType::run_type`], or by any tag), and it matches none
/// of the `exclude_*` lists.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EventFilter {
    /// Names of runs to include.
    pub include_names: Vec<String>,
    /// Run types to include, such as `chat_model` or `tool`.
    pub include_types: Vec<String>,
    /// Tags to include.
    pub include_tags: Vec<String>,
    /// Names of runs to leave out.
    pub exclude_names: Vec<String>,
    /// Run types to leave out.
    pub exclude_types: Vec<String>,
    /// Tags to leave out.
    pub exclude_tags: Vec<String>,
}

fn strings<S: Into<String>>(items: impl IntoIterator<Item = S>) -> Vec<String> {
    items.into_iter().map(Into::into).collect()
}

impl EventFilter {
    /// Lets every event through.
    pub fn new() -> Self {
        Self::default()
    }

    /// Includes runs with these names.
    #[must_use]
    pub fn include_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.include_names.extend(strings(names));
        self
    }

    /// Includes runs of these types, such as `chat_model`.
    #[must_use]
    pub fn include_types<S: Into<String>>(mut self, types: impl IntoIterator<Item = S>) -> Self {
        self.include_types.extend(strings(types));
        self
    }

    /// Includes runs with any of these tags.
    #[must_use]
    pub fn include_tags<S: Into<String>>(mut self, tags: impl IntoIterator<Item = S>) -> Self {
        self.include_tags.extend(strings(tags));
        self
    }

    /// Leaves out runs with these names.
    #[must_use]
    pub fn exclude_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.exclude_names.extend(strings(names));
        self
    }

    /// Leaves out runs of these types.
    #[must_use]
    pub fn exclude_types<S: Into<String>>(mut self, types: impl IntoIterator<Item = S>) -> Self {
        self.exclude_types.extend(strings(types));
        self
    }

    /// Leaves out runs with any of these tags.
    #[must_use]
    pub fn exclude_tags<S: Into<String>>(mut self, tags: impl IntoIterator<Item = S>) -> Self {
        self.exclude_tags.extend(strings(tags));
        self
    }

    /// Whether the filter lets everything through.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Whether `event` passes.
    pub fn matches(&self, event: &StreamEvent) -> bool {
        let name = |names: &[String]| names.contains(&event.name);
        let kind = |types: &[String]| types.iter().any(|kind| kind == event.event.run_type());
        let tag = |tags: &[String]| tags.iter().any(|tag| event.tags.contains(tag));
        let includes = [&self.include_names, &self.include_types, &self.include_tags];
        let included = includes.iter().all(|list| list.is_empty())
            || name(&self.include_names)
            || kind(&self.include_types)
            || tag(&self.include_tags);
        included
            && !name(&self.exclude_names)
            && !kind(&self.exclude_types)
            && !tag(&self.exclude_tags)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn event(kind: EventType, name: &str, tags: &[&str]) -> StreamEvent {
        StreamEvent {
            event: kind,
            name: name.into(),
            run_id: "r".into(),
            parent_ids: Vec::new(),
            tags: tags.iter().map(|tag| (*tag).to_owned()).collect(),
            metadata: Map::new(),
            data: EventData::default(),
        }
    }

    #[test]
    fn filters_include_any_and_exclude_all() {
        let model = event(EventType::OnChatModelStream, "fake", &["llm"]);
        let node = event(EventType::OnChainStart, "agent", &[]);
        let all = EventFilter::new();
        assert!(all.matches(&model) && all.matches(&node));
        let models = EventFilter::new().include_types(["chat_model"]);
        assert!(models.matches(&model) && !models.matches(&node));
        let either = models.clone().include_names(["agent"]);
        assert!(either.matches(&model) && either.matches(&node));
        let tagged = EventFilter::new().include_tags(["llm"]);
        assert!(tagged.matches(&model) && !tagged.matches(&node));
        let excluded = either.exclude_tags(["llm"]);
        assert!(!excluded.matches(&model) && excluded.matches(&node));
    }

    #[test]
    fn events_serialize_like_langchain() {
        let mut start = event(EventType::OnToolStart, "search", &[]);
        start.data = EventData::input(json!({"q": 1}));
        let value = serde_json::to_value(&start).unwrap();
        assert_eq!(value["event"], "on_tool_start");
        assert_eq!(value["data"], json!({"input": {"q": 1}}));
        assert_eq!(EventType::OnToolStart, "on_tool_start");
        assert_eq!(serde_json::from_value::<StreamEvent>(value).unwrap(), start);
    }
}
