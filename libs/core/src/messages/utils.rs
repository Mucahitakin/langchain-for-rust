//! Filtering and rough token counts for conversations.

use std::collections::HashSet;
use std::io;

use serde::Serialize;

use super::{ContentBlock, Message};

/// The kind of a [`Message`], for filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MessageType {
    /// [`Message::System`].
    System,
    /// [`Message::Human`].
    Human,
    /// [`Message::Ai`].
    Ai,
    /// [`Message::Tool`].
    Tool,
}

impl MessageType {
    /// The kind of `message`.
    pub fn of(message: &Message) -> Self {
        match message {
            Message::System { .. } => Self::System,
            Message::Human { .. } => Self::Human,
            Message::Ai(_) => Self::Ai,
            Message::Tool(_) => Self::Tool,
        }
    }
}

/// Which tool calls [`MessageFilter`] removes.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolCallExclusion {
    All,
    Ids(HashSet<String>),
}

/// Options for [`filter_messages`], built with chained calls.
///
/// A message is kept when no exclusion matches it and either no inclusion is
/// set or at least one inclusion (by type, name or id) matches it.
///
/// Only tool messages have a name (the tool's) and only model replies have an
/// id (the provider's), so name and id criteria never match other messages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MessageFilter {
    include_types: HashSet<MessageType>,
    exclude_types: HashSet<MessageType>,
    include_names: HashSet<String>,
    exclude_names: HashSet<String>,
    include_ids: HashSet<String>,
    exclude_ids: HashSet<String>,
    exclude_tool_calls: Option<ToolCallExclusion>,
}

impl MessageFilter {
    /// A filter that keeps everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Keeps messages of these types.
    #[must_use]
    pub fn include_types(mut self, types: impl IntoIterator<Item = MessageType>) -> Self {
        self.include_types.extend(types);
        self
    }

    /// Drops messages of these types.
    #[must_use]
    pub fn exclude_types(mut self, types: impl IntoIterator<Item = MessageType>) -> Self {
        self.exclude_types.extend(types);
        self
    }

    /// Keeps tool messages from tools with these names.
    #[must_use]
    pub fn include_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.include_names.extend(names.into_iter().map(Into::into));
        self
    }

    /// Drops tool messages from tools with these names.
    #[must_use]
    pub fn exclude_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.exclude_names.extend(names.into_iter().map(Into::into));
        self
    }

    /// Keeps model replies with these ids.
    #[must_use]
    pub fn include_ids<S: Into<String>>(mut self, ids: impl IntoIterator<Item = S>) -> Self {
        self.include_ids.extend(ids.into_iter().map(Into::into));
        self
    }

    /// Drops model replies with these ids.
    #[must_use]
    pub fn exclude_ids<S: Into<String>>(mut self, ids: impl IntoIterator<Item = S>) -> Self {
        self.exclude_ids.extend(ids.into_iter().map(Into::into));
        self
    }

    /// Drops every model reply that calls a tool and every tool message.
    ///
    /// Invalid tool calls count as tool calls.
    #[must_use]
    pub fn exclude_tool_calls(mut self) -> Self {
        self.exclude_tool_calls = Some(ToolCallExclusion::All);
        self
    }

    /// Drops the tool calls with these ids and the tool messages answering
    /// them. A reply left without tool calls is dropped; its other content
    /// goes with it.
    #[must_use]
    pub fn exclude_tool_call_ids<S: Into<String>>(
        mut self,
        ids: impl IntoIterator<Item = S>,
    ) -> Self {
        match &mut self.exclude_tool_calls {
            Some(ToolCallExclusion::All) => {}
            Some(ToolCallExclusion::Ids(set)) => set.extend(ids.into_iter().map(Into::into)),
            None => {
                self.exclude_tool_calls =
                    Some(ToolCallExclusion::Ids(ids.into_iter().map(Into::into).collect()));
            }
        }
        self
    }

    /// Applies the filter. Order is preserved.
    pub fn apply(&self, messages: &[Message]) -> Vec<Message> {
        messages.iter().filter_map(|message| self.filter_one(message)).collect()
    }

    fn filter_one(&self, message: &Message) -> Option<Message> {
        let kind = MessageType::of(message);
        let name = message_name(message);
        let id = message_id(message);
        if self.exclude_types.contains(&kind)
            || name.is_some_and(|n| self.exclude_names.contains(n))
            || id.is_some_and(|i| self.exclude_ids.contains(i))
        {
            return None;
        }
        let message = match &self.exclude_tool_calls {
            None => message.clone(),
            Some(ToolCallExclusion::All) => match message {
                Message::Tool(_) => return None,
                Message::Ai(reply) if reply.content.iter().any(is_tool_call) => return None,
                other => other.clone(),
            },
            Some(ToolCallExclusion::Ids(ids)) => match message {
                Message::Tool(result) if ids.contains(&result.tool_call_id) => return None,
                Message::Ai(reply) if reply.content.iter().any(is_tool_call) => {
                    let mut reply = reply.clone();
                    reply
                        .content
                        .retain(|block| tool_call_id(block).is_none_or(|i| !ids.contains(i)));
                    if !reply.content.iter().any(is_tool_call) {
                        return None;
                    }
                    Message::Ai(reply)
                }
                other => other.clone(),
            },
        };
        let no_inclusions = self.include_types.is_empty()
            && self.include_names.is_empty()
            && self.include_ids.is_empty();
        let included = no_inclusions
            || self.include_types.contains(&kind)
            || name.is_some_and(|n| self.include_names.contains(n))
            || id.is_some_and(|i| self.include_ids.contains(i));
        included.then_some(message)
    }
}

fn message_name(message: &Message) -> Option<&str> {
    match message {
        Message::Tool(result) => Some(&result.name),
        _ => None,
    }
}

fn message_id(message: &Message) -> Option<&str> {
    match message {
        Message::Ai(reply) => reply.id.as_deref(),
        _ => None,
    }
}

fn is_tool_call(block: &ContentBlock) -> bool {
    tool_call_id(block).is_some()
}

fn tool_call_id(block: &ContentBlock) -> Option<&str> {
    match block {
        ContentBlock::ToolCall(call) => Some(&call.id),
        ContentBlock::InvalidToolCall { id, .. } => Some(id),
        _ => None,
    }
}

/// Keeps the messages `filter` accepts. Order is preserved.
pub fn filter_messages(messages: &[Message], filter: &MessageFilter) -> Vec<Message> {
    filter.apply(messages)
}

/// Counts bytes without keeping them.
struct Counter(usize);

impl io::Write for Counter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0 = self.0.saturating_add(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn json_bytes(value: &impl Serialize) -> usize {
    let mut counter = Counter(0);
    // Counting cannot fail, and an estimate may be low anyway.
    let _ = serde_json::to_writer(&mut counter, value);
    counter.0
}

/// Bytes counted per message for role and framing.
const MESSAGE_OVERHEAD_BYTES: usize = 16;
/// Bytes counted per image (1,500 tokens).
const IMAGE_BYTES: usize = 6000;

/// Estimates the tokens of a text at four bytes each. Real counts depend on
/// the model and the language, so leave a margin.
pub fn count_text_tokens_approximately(text: &str) -> usize {
    text.len().div_ceil(4)
}

/// Estimates the tokens of a conversation at four bytes each.
///
/// Each message adds four tokens of overhead, an image counts as 1,500, and
/// tool calls and other non-text blocks count by their JSON size. Real counts
/// depend on the model and the language, so leave a margin.
pub fn count_tokens_approximately(messages: &[Message]) -> usize {
    let block = |block: &ContentBlock| match block {
        ContentBlock::Text { text } => text.len(),
        ContentBlock::Image { .. } => IMAGE_BYTES,
        other => json_bytes(other),
    };
    let bytes = messages.iter().fold(0usize, |total, message| {
        let size = match message {
            Message::System { content, .. } => content.len(),
            Message::Human { content, .. } => content.iter().map(block).sum(),
            Message::Ai(reply) => reply.content.iter().map(block).sum(),
            Message::Tool(result) => result.content.len(),
        };
        total.saturating_add(MESSAGE_OVERHEAD_BYTES).saturating_add(size)
    });
    bytes.div_ceil(4)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::messages::{AiMessage, ImageSource, ToolCall, ToolMessage};

    fn call(id: &str) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall { id: id.into(), name: "search".into(), args: json!({}) })
    }

    fn result(id: &str, name: &str) -> Message {
        Message::Tool(ToolMessage {
            tool_call_id: id.into(),
            name: name.into(),
            content: "ok".into(),
            is_error: false,
            artifact: None,
        })
    }

    fn conversation() -> Vec<Message> {
        vec![
            Message::system("s"),
            Message::human("h"),
            Message::Ai(AiMessage {
                content: vec![ContentBlock::text("thinking"), call("a"), call("b")],
                id: Some("r1".into()),
                ..AiMessage::default()
            }),
            result("a", "search"),
            result("b", "lookup"),
            Message::Ai(AiMessage { id: Some("r2".into()), ..AiMessage::new("done") }),
        ]
    }

    #[test]
    fn empty_filter_keeps_everything() {
        assert_eq!(filter_messages(&conversation(), &MessageFilter::new()), conversation());
    }

    #[test]
    fn inclusions_are_alternatives() {
        let filter = MessageFilter::new()
            .include_types([MessageType::Human])
            .include_names(["lookup"])
            .include_ids(["r2"]);
        let kept = filter.apply(&conversation());
        assert_eq!(kept.len(), 3);
        assert_eq!(kept[0], Message::human("h"));
        assert_eq!(kept[1], result("b", "lookup"));
        assert_eq!(kept[2].text(), "done");
    }

    #[test]
    fn exclusions_win_over_inclusions() {
        let filter = MessageFilter::new()
            .include_types([MessageType::Tool, MessageType::Ai])
            .exclude_names(["search"])
            .exclude_ids(["r1"])
            .exclude_types([MessageType::System]);
        let kept = filter.apply(&conversation());
        assert_eq!(kept, vec![result("b", "lookup"), conversation()[5].clone()]);
    }

    #[test]
    fn excluding_all_tool_calls_drops_calls_and_results() {
        let kept = MessageFilter::new().exclude_tool_calls().apply(&conversation());
        assert_eq!(kept.len(), 3);
        assert!(kept.iter().all(|m| !matches!(m, Message::Tool(_))));
    }

    #[test]
    fn excluding_some_tool_calls_rewrites_the_reply() {
        let kept = MessageFilter::new().exclude_tool_call_ids(["a"]).apply(&conversation());
        assert_eq!(kept.len(), 5);
        let Message::Ai(reply) = &kept[2] else { unreachable!() };
        assert_eq!(reply.content, vec![ContentBlock::text("thinking"), call("b")]);
        assert_eq!(kept[3], result("b", "lookup"));

        let kept = MessageFilter::new()
            .exclude_tool_call_ids(["a"])
            .exclude_tool_call_ids(["b"])
            .apply(&conversation());
        assert_eq!(kept.len(), 3);
    }

    #[test]
    fn token_counts_are_rough_but_stable() {
        assert_eq!(count_text_tokens_approximately(""), 0);
        assert_eq!(count_text_tokens_approximately("abcde"), 2);
        // 16 overhead + 8 text bytes.
        assert_eq!(count_tokens_approximately(&[Message::human("12345678")]), 6);
        let image = Message::human_blocks(vec![ContentBlock::Image {
            source: ImageSource::Url { url: "https://example.com/a.png".into() },
        }]);
        assert_eq!(count_tokens_approximately(&[image]), (16 + 6000) / 4);
        assert!(count_tokens_approximately(&conversation()) > 6 * 4);
    }
}
