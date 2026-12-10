//! Formatted prompts. Python's `langchain_core.prompt_values`.

use std::fmt;

use crate::messages::Message;

/// A formatted prompt, as text or as messages. Python's `PromptValue`
/// (`StringPromptValue` and `ChatPromptValue`).
#[derive(Debug, Clone, PartialEq)]
pub enum PromptValue {
    /// Text, for a text LLM.
    Text(String),
    /// Messages, for a chat model.
    Messages(Vec<Message>),
}

impl PromptValue {
    /// The prompt as messages: text becomes one human message. Python's
    /// `to_messages`.
    pub fn to_messages(&self) -> Vec<Message> {
        match self {
            Self::Text(text) => vec![Message::human(text.clone())],
            Self::Messages(messages) => messages.clone(),
        }
    }
}

/// Python's `to_string`: the text, or the messages as
/// [`get_buffer_string`].
impl fmt::Display for PromptValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(text) => f.write_str(text),
            Self::Messages(messages) => f.write_str(&get_buffer_string(messages, "Human", "AI")),
        }
    }
}

impl From<String> for PromptValue {
    fn from(text: String) -> Self {
        Self::Text(text)
    }
}

impl From<&str> for PromptValue {
    fn from(text: &str) -> Self {
        Self::Text(text.to_owned())
    }
}

impl From<Vec<Message>> for PromptValue {
    fn from(messages: Vec<Message>) -> Self {
        Self::Messages(messages)
    }
}

/// Renders messages as `Role: text` lines. Python's `get_buffer_string`,
/// whose usual prefixes are `Human` and `AI`; system and tool messages are
/// `System` and `Tool`.
pub fn get_buffer_string(messages: &[Message], human_prefix: &str, ai_prefix: &str) -> String {
    messages
        .iter()
        .map(|message| {
            let role = match message {
                Message::System { .. } => "System",
                Message::Human { .. } => human_prefix,
                Message::Ai(_) => ai_prefix,
                Message::Tool(_) => "Tool",
                Message::Remove(_) => "Remove",
            };
            format!("{role}: {}", message.text())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_like_python() {
        let value = PromptValue::from(vec![
            Message::system("be brief"),
            Message::human("hi"),
            Message::ai("hello"),
        ]);
        assert_eq!(value.to_string(), "System: be brief\nHuman: hi\nAI: hello");
        assert_eq!(PromptValue::from("x").to_messages(), [Message::human("x")]);
    }
}
