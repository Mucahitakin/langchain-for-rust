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
    },
    /// Input from the user.
    Human {
        /// Ordered content.
        content: Vec<ContentBlock>,
    },
    /// A model reply.
    Ai(AiMessage),
    /// A tool result.
    Tool(ToolMessage),
}

impl Message {
    /// Creates a system message.
    pub fn system(text: impl Into<String>) -> Self {
        Self::System { content: text.into() }
    }

    /// Creates a text-only user message.
    pub fn human(text: impl Into<String>) -> Self {
        Self::Human { content: vec![ContentBlock::text(text)] }
    }

    /// Creates a text-only model message.
    pub fn ai(text: impl Into<String>) -> Self {
        Self::Ai(AiMessage::new(text))
    }

    /// All text in the message.
    pub fn text(&self) -> String {
        match self {
            Self::System { content } => content.clone(),
            Self::Human { content } => join_text(content),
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
            }),
        ];
        let text = serde_json::to_string(&messages).unwrap();
        assert_eq!(serde_json::from_str::<Vec<Message>>(&text).unwrap(), messages);
    }
}
