//! Chat messages.

mod ai;
mod chunk;
mod content;
mod openai;
pub mod python;
mod tool;
mod utils;

pub use ai::{AiMessage, InputTokenDetails, OutputTokenDetails, StopReason, Usage};
pub use chunk::{AiMessageChunk, ChunkPosition, ContentDelta, MessageAccumulator};
pub use content::{
    Annotation, Citation, ContentBlock, DataContent, PlainTextContent, ReasoningContent,
    RefusalContent, ServerToolCall, ServerToolCallChunk, ServerToolResult, ServerToolStatus,
    ToolCall, text_of,
};
pub use python::{message_from_dict, message_to_dict, messages_from_dict, messages_to_dict};
// LangChain Python's serialized form (`dumps`), for caches shared with Python.
pub use openai::{
    convert_to_message, convert_to_messages, convert_to_openai_messages,
    create_message_from_message_type, python_v0_blocks,
};
pub use python::{
    cache_prompt, cache_prompt_of, dumps_generations, loads_generations, message_from_lc,
    message_to_lc, python_json_dumps, python_json_dumps_with,
};
pub use tool::ToolMessage;
pub use utils::{
    ApproximateTokenOptions, MessageFilter, MessageType, count_text_tokens_approximately,
    count_tokens_approximately, count_tokens_approximately_with, filter_messages,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use content::join_text;

/// Asks a messages reducer, such as LangGraph's `add_messages`, to delete the
/// message with this [`id`](Self::id): LangChain's `RemoveMessage`.
///
/// It only belongs in an update. The reducer removes the message it names
/// (an error if there is none) and never keeps the `RemoveMessage` itself,
/// so it does not appear in state; LangGraph's `REMOVE_ALL_MESSAGES` id
/// (`"__remove_all__"`) removes every earlier message. Chat models do not
/// accept it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoveMessage {
    /// Id of the message to remove.
    pub id: String,
}

impl RemoveMessage {
    /// Asks to remove the message with this id.
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

/// One entry in a conversation.
///
/// Every message has LangChain's `BaseMessage` fields: an optional `id`
/// (which LangGraph's `add_messages` fills in and uses to replace or remove
/// it), an optional `name`, `additional_kwargs` and `response_metadata`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Message {
    /// Instructions from the developer, LangChain's `SystemMessage`.
    System {
        /// Instruction text. When [`content_blocks`](Message::System::content_blocks)
        /// is not empty, the text of those blocks.
        content: String,
        /// The content as blocks, LangChain's list `content`, for example
        /// text blocks with an Anthropic `cache_control` in their `extras`;
        /// empty for plain text. When not empty, providers that take blocks
        /// send these instead of `content`. Build it with
        /// [`Message::system_blocks`].
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        content_blocks: Vec<ContentBlock>,
        /// LangChain's `content` is a list even when `content_blocks` is
        /// empty: `[]`, not `""` ([`Message::system_blocks`] sets it). See
        /// [`Message::is_list_content`].
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        list_content: bool,
        /// Optional name of the author, LangChain's `name`. Providers that
        /// support it (such as OpenAI) send it with the message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Identifier of the message, LangChain's `id`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Extra provider payload, LangChain's `additional_kwargs`.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        additional_kwargs: Map<String, Value>,
        /// Response metadata, LangChain's `response_metadata`.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        response_metadata: Map<String, Value>,
    },
    /// Input from the user, LangChain's `HumanMessage`.
    Human {
        /// Ordered content.
        content: Vec<ContentBlock>,
        /// Optional name of the author, LangChain's `name`. Providers that
        /// support it (such as OpenAI) send it with the message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        /// Identifier of the message, LangChain's `id`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        /// Extra provider payload, LangChain's `additional_kwargs`.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        additional_kwargs: Map<String, Value>,
        /// Response metadata, LangChain's `response_metadata`.
        #[serde(default, skip_serializing_if = "Map::is_empty")]
        response_metadata: Map<String, Value>,
    },
    /// A model reply.
    Ai(AiMessage),
    /// A tool result.
    Tool(ToolMessage),
    /// A request to remove a message, LangChain's `RemoveMessage`; only valid
    /// in updates (see [`RemoveMessage`]).
    Remove(RemoveMessage),
}

impl Message {
    /// Creates a system message.
    pub fn system(text: impl Into<String>) -> Self {
        Self::System {
            content: text.into(),
            content_blocks: Vec::new(),
            list_content: false,
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        }
    }

    /// Creates a system message whose content is a list of blocks, such as
    /// text blocks with a `cache_control` in their `extras` for Anthropic.
    pub fn system_blocks(content: Vec<ContentBlock>) -> Self {
        Self::System {
            content: join_text(&content),
            content_blocks: content,
            list_content: true,
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        }
    }

    /// Creates a text-only user message.
    pub fn human(text: impl Into<String>) -> Self {
        Self::human_blocks(vec![ContentBlock::text(text)])
    }

    /// Creates a user message with these content blocks.
    pub fn human_blocks(content: Vec<ContentBlock>) -> Self {
        Self::Human {
            content,
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        }
    }

    /// Creates a text-only model message.
    pub fn ai(text: impl Into<String>) -> Self {
        Self::Ai(AiMessage::new(text))
    }

    /// Asks a messages reducer to remove the message with this id; see
    /// [`RemoveMessage`].
    pub fn remove(id: impl Into<String>) -> Self {
        Self::Remove(RemoveMessage::new(id))
    }

    /// LangChain's message `type`: `system`, `human`, `ai`, `tool` or `remove`.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::System { .. } => "system",
            Self::Human { .. } => "human",
            Self::Ai(_) => "ai",
            Self::Tool(_) => "tool",
            Self::Remove(_) => "remove",
        }
    }

    /// The message's identifier, LangChain's `id`.
    pub fn id(&self) -> Option<&str> {
        match self {
            Self::System { id, .. } | Self::Human { id, .. } => id.as_deref(),
            Self::Ai(m) => m.id.as_deref(),
            Self::Tool(m) => m.id.as_deref(),
            Self::Remove(m) => Some(&m.id),
        }
    }

    /// Sets the message's identifier. Setting `None` on a [`Message::Remove`]
    /// leaves it empty.
    pub fn set_id(&mut self, new: Option<String>) {
        match self {
            Self::System { id, .. } | Self::Human { id, .. } => *id = new,
            Self::Ai(m) => m.id = new,
            Self::Tool(m) => m.id = new,
            Self::Remove(m) => m.id = new.unwrap_or_default(),
        }
    }

    /// Sets the message's identifier.
    #[must_use]
    pub fn with_id(mut self, id: impl Into<String>) -> Self {
        self.set_id(Some(id.into()));
        self
    }

    /// The optional name of the message's author, LangChain's `name`. For a
    /// tool result, the name of the tool.
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::System { name, .. } | Self::Human { name, .. } => name.as_deref(),
            Self::Ai(m) => m.name.as_deref(),
            Self::Tool(m) => Some(&m.name),
            Self::Remove(_) => None,
        }
    }

    /// Sets the name of the message's author, LangChain's `name`. For a tool
    /// result it replaces the name of the tool. A [`Message::Remove`] has no
    /// name and stays as it is.
    #[must_use]
    pub fn with_name(mut self, new: impl Into<String>) -> Self {
        let new = new.into();
        match &mut self {
            Self::System { name, .. } | Self::Human { name, .. } => *name = Some(new),
            Self::Ai(m) => m.name = Some(new),
            Self::Tool(m) => m.name = new,
            Self::Remove(_) => {}
        }
        self
    }

    /// LangChain's `additional_kwargs`; `None` for a [`Message::Remove`].
    pub fn additional_kwargs(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::System { additional_kwargs, .. } | Self::Human { additional_kwargs, .. } => {
                Some(additional_kwargs)
            }
            Self::Ai(m) => Some(&m.additional_kwargs),
            Self::Tool(m) => Some(&m.additional_kwargs),
            Self::Remove(_) => None,
        }
    }

    /// LangChain's `response_metadata`; `None` for a [`Message::Remove`].
    pub fn response_metadata(&self) -> Option<&Map<String, Value>> {
        match self {
            Self::System { response_metadata, .. } | Self::Human { response_metadata, .. } => {
                Some(response_metadata)
            }
            Self::Ai(m) => Some(&m.response_metadata),
            Self::Tool(m) => Some(&m.response_metadata),
            Self::Remove(_) => None,
        }
    }

    /// Whether LangChain's `content` is a list (possibly empty) rather than a
    /// string: always for human and AI messages, for system and tool
    /// messages when built from blocks.
    pub fn is_list_content(&self) -> bool {
        match self {
            Self::System { content_blocks, list_content, .. } => {
                *list_content || !content_blocks.is_empty()
            }
            Self::Tool(m) => m.is_multimodal(),
            Self::Human { .. } | Self::Ai(_) => true,
            Self::Remove(_) => false,
        }
    }

    /// The content as blocks, LangChain's `content_blocks`: for plain-text
    /// system and tool messages one text block (none if it is empty).
    pub fn blocks(&self) -> std::borrow::Cow<'_, [ContentBlock]> {
        use std::borrow::Cow;
        match self {
            Self::System { content_blocks, .. } if !content_blocks.is_empty() => {
                Cow::Borrowed(content_blocks)
            }
            Self::System { content, .. } if content.is_empty() => Cow::Borrowed(&[]),
            Self::System { content, .. } => Cow::Owned(vec![ContentBlock::text(content.clone())]),
            Self::Human { content, .. } => Cow::Borrowed(content),
            Self::Ai(m) => Cow::Borrowed(&m.content),
            Self::Tool(m) => m.blocks(),
            Self::Remove(_) => Cow::Borrowed(&[]),
        }
    }

    /// All text in the message.
    pub fn text(&self) -> String {
        match self {
            Self::System { content, content_blocks, .. } => {
                if content_blocks.is_empty() {
                    content.clone()
                } else {
                    join_text(content_blocks)
                }
            }
            Self::Human { content, .. } => join_text(content),
            Self::Ai(m) => m.text(),
            Self::Tool(m) => m.text(),
            Self::Remove(_) => String::new(),
        }
    }
}

impl From<AiMessage> for Message {
    fn from(value: AiMessage) -> Self {
        Self::Ai(value)
    }
}

impl From<ToolMessage> for Message {
    fn from(value: ToolMessage) -> Self {
        Self::Tool(value)
    }
}

impl From<RemoveMessage> for Message {
    fn from(value: RemoveMessage) -> Self {
        Self::Remove(value)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn messages_survive_a_json_round_trip() {
        let messages = vec![
            Message::system("s"),
            Message::human("h"),
            Message::Ai(AiMessage {
                content: vec![
                    ContentBlock::Provider {
                        provider: "p".into(),
                        data: json!({"signature": "x"}),
                    },
                    ContentBlock::ToolCall(ToolCall {
                        extras: Default::default(),
                        id: "1".into(),
                        name: "t".into(),
                        args: json!({}),
                    }),
                ],
                stop_reason: Some(StopReason::Other("odd".into())),
                ..Default::default()
            }),
            Message::Tool(ToolMessage {
                artifact: Some(json!({"exit_code": 0})),
                ..ToolMessage::new("1", "t", "ok")
            }),
            Message::human("named").with_name("ada"),
            Message::Ai(AiMessage { name: Some("agent".into()), ..AiMessage::new("x") }),
        ];
        let text = serde_json::to_string(&messages).unwrap();
        assert_eq!(serde_json::from_str::<Vec<Message>>(&text).unwrap(), messages);
    }

    #[test]
    fn ids_metadata_removals_and_system_blocks_round_trip() {
        let mut ai = AiMessage::new("a");
        ai.id = Some("run-1".into());
        ai.response_metadata.insert("model_name".into(), json!("m"));
        ai.additional_kwargs.insert("refusal".into(), json!("no"));
        let cached = ContentBlock::Text {
            text: "rules".into(),
            annotations: Vec::new(),
            id: None,
            index: None,
            extras: json!({"cache_control": {"type": "ephemeral"}}).as_object().unwrap().clone(),
        };
        let messages = vec![
            Message::system("s").with_id("1"),
            Message::system_blocks(vec![ContentBlock::text("intro "), cached]),
            Message::human("h").with_id("2"),
            Message::Ai(ai),
            Message::Tool(ToolMessage::new("c", "t", "ok")).with_id("4"),
            Message::remove("2"),
        ];
        let text = serde_json::to_string(&messages).unwrap();
        assert_eq!(serde_json::from_str::<Vec<Message>>(&text).unwrap(), messages);
        let value = serde_json::to_value(&messages).unwrap();
        assert_eq!(value[5], json!({"role": "remove", "id": "2"}));
        assert_eq!(value[0]["id"], "1");
        assert_eq!(value[4]["id"], "4");
        assert_eq!(value[3]["response_metadata"], json!({"model_name": "m"}));
        assert_eq!(messages[1].text(), "intro rules");
        assert_eq!(messages[1].blocks().len(), 2);
        assert_eq!(messages[0].blocks().as_ref(), [ContentBlock::text("s")]);
        assert_eq!(messages[5].id(), Some("2"));
        assert_eq!(messages[5].type_name(), "remove");
    }

    #[test]
    fn optional_fields_are_left_out_and_default_when_missing() {
        let text = serde_json::to_value(Message::human("h")).unwrap();
        assert_eq!(text, json!({"role": "human", "content": [{"type": "text", "text": "h"}]}));
        let old = json!({"role": "tool", "tool_call_id": "1", "name": "t", "content": "ok"});
        let Message::Tool(tool) = serde_json::from_value(old).unwrap() else { unreachable!() };
        assert_eq!(tool.artifact, None);
        let ai = serde_json::to_value(Message::ai("a")).unwrap();
        assert!(ai.get("name").is_none());
        assert_eq!(Message::ai("a").with_name("bot").name(), Some("bot"));
    }
}
