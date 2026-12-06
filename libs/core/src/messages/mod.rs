//! Chat messages.

mod ai;
mod chunk;
mod content;
mod tool;
mod utils;

pub use ai::{AiMessage, StopReason, Usage};
pub use chunk::{AiMessageChunk, ContentDelta, MessageAccumulator};
pub use content::{ContentBlock, ImageSource, ToolCall};
pub use tool::ToolMessage;
pub use utils::{
    MessageFilter, MessageType, count_text_tokens_approximately, count_tokens_approximately,
    filter_messages,
};

use serde::{Deserialize, Serialize};

use content::join_text;

/// One entry in a conversation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Message {
    /// Instructions from the developer.
    System {
        /// Instruction text.
        content: String,
        /// Optional name of the author, LangChain's `name`. Providers that
        /// support it (such as OpenAI) send it with the message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// Input from the user.
    Human {
        /// Ordered content.
        content: Vec<ContentBlock>,
        /// Optional name of the author, LangChain's `name`. Providers that
        /// support it (such as OpenAI) send it with the message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
    },
    /// A model reply.
    Ai(AiMessage),
    /// A tool result.
    Tool(ToolMessage),
}

impl Message {
    /// Creates a system message.
    pub fn system(text: impl Into<String>) -> Self {
        Self::System { content: text.into(), name: None }
    }

    /// Creates a text-only user message.
    pub fn human(text: impl Into<String>) -> Self {
        Self::Human { content: vec![ContentBlock::text(text)], name: None }
    }

    /// Creates a user message with these content blocks.
    pub fn human_blocks(content: Vec<ContentBlock>) -> Self {
        Self::Human { content, name: None }
    }

    /// Creates a text-only model message.
    pub fn ai(text: impl Into<String>) -> Self {
        Self::Ai(AiMessage::new(text))
    }

    /// The optional name of the message's author, LangChain's `name`. For a
    /// tool result, the name of the tool.
    pub fn name(&self) -> Option<&str> {
        match self {
            Self::System { name, .. } | Self::Human { name, .. } => name.as_deref(),
            Self::Ai(m) => m.name.as_deref(),
            Self::Tool(m) => Some(&m.name),
        }
    }

    /// Sets the name of the message's author, LangChain's `name`. For a tool
    /// result it replaces the name of the tool.
    #[must_use]
    pub fn with_name(mut self, new: impl Into<String>) -> Self {
        let new = new.into();
        match &mut self {
            Self::System { name, .. } | Self::Human { name, .. } => *name = Some(new),
            Self::Ai(m) => m.name = Some(new),
            Self::Tool(m) => m.name = new,
        }
        self
    }

    /// All text in the message.
    pub fn text(&self) -> String {
        match self {
            Self::System { content, .. } => content.clone(),
            Self::Human { content, .. } => join_text(content),
            Self::Ai(m) => m.text(),
            Self::Tool(m) => m.content.clone(),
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
                        id: "1".into(),
                        name: "t".into(),
                        args: json!({}),
                    }),
                ],
                stop_reason: Some(StopReason::Other("odd".into())),
                ..Default::default()
            }),
            Message::Tool(ToolMessage {
                tool_call_id: "1".into(),
                name: "t".into(),
                content: "ok".into(),
                is_error: false,
                artifact: Some(json!({"exit_code": 0})),
            }),
            Message::human("named").with_name("ada"),
            Message::Ai(AiMessage { name: Some("agent".into()), ..AiMessage::new("x") }),
        ];
        let text = serde_json::to_string(&messages).unwrap();
        assert_eq!(serde_json::from_str::<Vec<Message>>(&text).unwrap(), messages);
    }

    #[test]
    fn optional_fields_are_left_out_and_default_when_missing() {
        let text = serde_json::to_value(Message::human("h")).unwrap();
        assert_eq!(text, json!({"role": "human", "content": [{"type": "text", "text": "h"}]}));
        let old = json!({"role": "tool", "tool_call_id": "1", "name": "t", "content": "ok"});
        let Message::Tool(tool) = serde_json::from_value(old).unwrap() else { panic!() };
        assert_eq!(tool.artifact, None);
        let ai = serde_json::to_value(Message::ai("a")).unwrap();
        assert!(ai.get("name").is_none());
        assert_eq!(Message::ai("a").with_name("bot").name(), Some("bot"));
    }
}
