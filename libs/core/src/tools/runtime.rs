//! What a tool may know about the run that calls it, and how it can change
//! that run's state, like `ToolRuntime` and `Command` in LangChain.

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize as _, Serialize};
use serde_json::{Map, Value};

use crate::messages::{ContentBlock, Message, ToolMessage};
use crate::{Error, Result};

/// Sends a value to whoever streams the run, `get_stream_writer()` in
/// LangGraph.
pub type StreamWriter = Arc<dyn Fn(Value) + Send + Sync>;

/// What a tool knows about the run it is part of, LangChain's `ToolRuntime`.
///
/// A graph or an agent fills it in when it calls
/// [`Tool::call_with_runtime`](super::Tool::call_with_runtime); called on its
/// own, a tool gets an empty one ([`ToolRuntime::default`]).
///
/// The model never sees any of it and cannot choose it, unlike the
/// arguments, which is what `InjectedState` and `InjectedStore` are for in
/// LangChain.
#[derive(Clone, Default)]
pub struct ToolRuntime {
    /// Identifier of the call, chosen by the provider or the model.
    pub tool_call_id: String,
    /// The state of the graph when the tools of this step started, as JSON:
    /// for an agent an object with `messages` and the fields of its state
    /// schema. `null` outside a graph.
    pub state: Arc<Value>,
    /// Data passed to the run that is never saved, such as the current user;
    /// LangChain's `runtime.context`. Read it with [`context`](Self::context).
    pub run_context: Option<Arc<dyn Any + Send + Sync>>,
    /// Sends custom stream events; see [`write`](Self::write).
    pub stream_writer: Option<StreamWriter>,
    /// The runtime of whatever runs the tool, such as a LangGraph `Context`,
    /// which also offers the store and the configuration. Read it with
    /// [`host`](Self::host).
    pub host: Option<Arc<dyn Any + Send + Sync>>,
}

impl fmt::Debug for ToolRuntime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolRuntime")
            .field("tool_call_id", &self.tool_call_id)
            .field("state", &self.state)
            .field("run_context", &self.run_context.is_some())
            .field("stream_writer", &self.stream_writer.is_some())
            .field("host", &self.host.is_some())
            .finish()
    }
}

impl ToolRuntime {
    /// The run's context, if it is of type `T`.
    pub fn context<T: 'static>(&self) -> Option<&T> {
        self.run_context.as_deref()?.downcast_ref()
    }

    /// The runtime of whatever runs the tool, if it is of type `T`.
    pub fn host<T: 'static>(&self) -> Option<&T> {
        self.host.as_deref()?.downcast_ref()
    }

    /// One field of the state, like `InjectedState("field")`: `None` if it
    /// is missing or `null`, an error if it does not fit `T`.
    pub fn state_field<T: DeserializeOwned>(&self, field: &str) -> Result<Option<T>> {
        match self.state.get(field) {
            None | Some(Value::Null) => Ok(None),
            Some(value) => T::deserialize(value).map(Some).map_err(|e| {
                Error::InvalidInput(format!("state field `{field}` has an unexpected type: {e}"))
            }),
        }
    }

    /// The whole state as `T`, like `InjectedState` without a field.
    pub fn state_as<T: DeserializeOwned>(&self) -> Result<T> {
        T::deserialize(&*self.state)
            .map_err(|e| Error::InvalidInput(format!("the state has an unexpected shape: {e}")))
    }

    /// The messages of the state, if it has any.
    pub fn messages(&self) -> Result<Vec<Message>> {
        Ok(self.state_field("messages")?.unwrap_or_default())
    }

    /// Sends a value to whoever streams the run with custom events. Does
    /// nothing outside a graph.
    pub fn write(&self, value: impl Serialize) -> Result<()> {
        if let Some(writer) = &self.stream_writer {
            let value = serde_json::to_value(value)
                .map_err(|e| Error::InvalidInput(format!("the value is not JSON: {e}")))?;
            writer(value);
        }
        Ok(())
    }
}

/// What a tool returns when it also changes the state of the graph or agent
/// that runs it, LangChain's `Command(update=..., goto=...)` from a tool.
///
/// `content` (or, for a multimodal answer, `content_blocks`) becomes the
/// [`ToolMessage`] that answers the call, and `artifact` its artifact.
/// `update` holds the other changes, by state field: `messages` adds further
/// messages after that answer, other fields are set. Plain text and content
/// blocks convert into a command without changes.
///
/// Like LangChain tools, which may return a list of content blocks (such as
/// the images of an MCP tool), a command answers with plain text or with
/// blocks: [`blocks`](Self::blocks) sets [`content_blocks`](Self::content_blocks)
/// and makes [`content`](Self::content) their text, so that code that only
/// reads text keeps working.
#[derive(Debug, Clone, Default, PartialEq)]
#[must_use]
pub struct ToolCommand {
    /// Shown to the model, as text. For a multimodal answer, the text of
    /// [`content_blocks`](Self::content_blocks).
    pub content: String,
    /// The blocks of a multimodal answer, LangChain's list content; empty for
    /// plain text. When not empty, they are the answer.
    pub content_blocks: Vec<ContentBlock>,
    /// The answer is a list even when
    /// [`content_blocks`](Self::content_blocks) is empty (a tool returning
    /// `[]`); [`blocks`](Self::blocks) sets it.
    pub list_content: bool,
    /// Whether the call failed.
    pub is_error: bool,
    /// Data kept in the answer but not shown to the model, LangChain's
    /// `artifact` of a tool with `response_format="content_and_artifact"`.
    pub artifact: Option<Value>,
    /// Changes to the state, by field.
    pub update: Map<String, Value>,
    /// Nodes to run next, in addition to the usual ones. An agent knows
    /// `"end"` (finish the run after this step, `END` in LangGraph) and
    /// `"model"`.
    pub goto: Vec<String>,
}

impl ToolCommand {
    /// Answers the call with this text.
    pub fn new(content: impl Into<String>) -> Self {
        Self { content: content.into(), ..Self::default() }
    }

    /// Answers the call with content blocks, like a LangChain tool that
    /// returns a list of blocks; [`content`](Self::content) becomes their text.
    pub fn blocks(blocks: Vec<ContentBlock>) -> Self {
        Self {
            content: crate::messages::text_of(&blocks),
            content_blocks: blocks,
            list_content: true,
            ..Self::default()
        }
    }

    /// Answers the call with an error the model can react to.
    pub fn error(content: impl Into<String>) -> Self {
        Self { content: content.into(), is_error: true, ..Self::default() }
    }

    /// Answers the call with this text and keeps `artifact` in the answer,
    /// LangChain's `(content, artifact)` from a tool with
    /// `response_format="content_and_artifact"`.
    pub fn with_artifact(mut self, artifact: impl Serialize) -> Result<Self> {
        let artifact = serde_json::to_value(artifact)
            .map_err(|e| Error::InvalidInput(format!("the artifact is not JSON: {e}")))?;
        self.artifact = Some(artifact);
        Ok(self)
    }

    /// Sets one field of the state.
    pub fn with_update(mut self, field: impl Into<String>, value: impl Serialize) -> Result<Self> {
        let value = serde_json::to_value(value)
            .map_err(|e| Error::InvalidInput(format!("the update is not JSON: {e}")))?;
        self.update.insert(field.into(), value);
        Ok(self)
    }

    /// Adds messages after the answer to the call.
    pub fn with_messages(mut self, messages: Vec<Message>) -> Result<Self> {
        let mut all = match self.update.remove("messages") {
            Some(Value::Array(old)) => old,
            _ => Vec::new(),
        };
        for message in messages {
            all.push(
                serde_json::to_value(message)
                    .map_err(|e| Error::InvalidInput(format!("the message is not JSON: {e}")))?,
            );
        }
        self.update.insert("messages".into(), Value::Array(all));
        Ok(self)
    }

    /// Also runs this node next; see [`goto`](Self::goto).
    pub fn goto(mut self, node: impl Into<String>) -> Self {
        self.goto.push(node.into());
        self
    }

    /// The text of the answer: the text blocks joined for a multimodal one.
    pub fn text(&self) -> String {
        if self.content_blocks.is_empty() {
            self.content.clone()
        } else {
            crate::messages::text_of(&self.content_blocks)
        }
    }

    /// The answer as a [`ToolMessage`] to the call `tool_call_id` of the
    /// tool `name`, with the content, the error flag, and the artifact.
    pub fn to_message(
        &self,
        tool_call_id: impl Into<String>,
        name: impl Into<String>,
    ) -> ToolMessage {
        ToolMessage {
            tool_call_id: tool_call_id.into(),
            name: name.into(),
            content: self.content.clone(),
            content_blocks: self.content_blocks.clone(),
            list_content: self.list_content,
            is_error: self.is_error,
            artifact: self.artifact.clone(),
            ..ToolMessage::default()
        }
    }

    /// The messages to add after the answer, from `update["messages"]`.
    pub fn extra_messages(&self) -> Result<Vec<Message>> {
        match self.update.get("messages") {
            None | Some(Value::Null) => Ok(Vec::new()),
            Some(value) => Vec::<Message>::deserialize(value).map_err(|e| {
                Error::InvalidInput(format!("the messages of a tool update are malformed: {e}"))
            }),
        }
    }
}

impl From<String> for ToolCommand {
    fn from(content: String) -> Self {
        Self::new(content)
    }
}

impl From<&str> for ToolCommand {
    fn from(content: &str) -> Self {
        Self::new(content)
    }
}

/// A multimodal answer; see [`ToolCommand::blocks`].
impl From<Vec<ContentBlock>> for ToolCommand {
    fn from(blocks: Vec<ContentBlock>) -> Self {
        Self::blocks(blocks)
    }
}

/// Content blocks and artifact, LangChain's
/// `response_format="content_and_artifact"` with list content.
impl From<(Vec<ContentBlock>, Value)> for ToolCommand {
    fn from((blocks, artifact): (Vec<ContentBlock>, Value)) -> Self {
        Self { artifact: Some(artifact), ..Self::blocks(blocks) }
    }
}

/// Content and artifact, LangChain's `response_format="content_and_artifact"`.
impl From<(String, Value)> for ToolCommand {
    fn from((content, artifact): (String, Value)) -> Self {
        Self { content, artifact: Some(artifact), ..Self::default() }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn reads_fields_of_the_state() {
        let runtime = ToolRuntime {
            state: Arc::new(json!({"user": "ada", "messages": [Message::human("hi")]})),
            ..ToolRuntime::default()
        };
        assert_eq!(runtime.state_field::<String>("user").unwrap().as_deref(), Some("ada"));
        assert_eq!(runtime.state_field::<String>("missing").unwrap(), None);
        assert!(runtime.state_field::<u32>("user").is_err());
    }

    #[test]
    fn builds_commands() {
        let command = ToolCommand::new("done")
            .with_update("count", 3)
            .unwrap()
            .with_messages(vec![Message::human("more")])
            .unwrap()
            .goto("end");
        assert_eq!(command.update["count"], json!(3));
        assert_eq!(command.extra_messages().unwrap().len(), 1);
        assert_eq!(command.goto, ["end"]);
        let command = ToolCommand::new("3 rows").with_artifact(json!([1, 2, 3])).unwrap();
        assert_eq!(command.artifact, Some(json!([1, 2, 3])));
        let command = ToolCommand::from(vec![ContentBlock::text("a"), ContentBlock::text("b")]);
        assert_eq!((command.content.as_str(), command.content_blocks.len()), ("ab", 2));
        assert_eq!(command.to_message("1", "t").text(), "ab");
        let command = ToolCommand::from(("x".to_owned(), json!({"a": 1})));
        assert_eq!((command.content.as_str(), command.artifact), ("x", Some(json!({"a": 1}))));
    }

    #[test]
    fn writes_only_with_a_writer() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = Arc::clone(&seen);
        let runtime = ToolRuntime {
            stream_writer: Some(Arc::new(move |value| sink.lock().unwrap().push(value))),
            run_context: Some(Arc::new(7_u8)),
            ..ToolRuntime::default()
        };
        runtime.write(json!({"step": 1})).unwrap();
        assert_eq!(seen.lock().unwrap().len(), 1);
        assert_eq!(runtime.context::<u8>(), Some(&7));
        assert!(ToolRuntime::default().write(1).is_ok());
    }
}
