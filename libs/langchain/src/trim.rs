//! Shortening a conversation to fit a model's context window.

use std::sync::Arc;

use langchain_core::Message;

use crate::agents::middleware::estimate_tokens;

/// Which end of the conversation to keep.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrimStrategy {
    /// Keeps the most recent messages.
    #[default]
    Last,
    /// Keeps the earliest messages.
    First,
}

/// Counts the tokens of some messages.
pub type TokenCounter = Arc<dyn Fn(&[Message]) -> usize + Send + Sync>;

/// Settings for [`trim_messages`]: a budget, which end to keep, and how to count.
///
/// A model reply that calls tools and the tool results that answer it are kept
/// or dropped together, since providers reject a call without its result.
#[derive(Clone)]
pub struct Trim {
    max_tokens: usize,
    strategy: TrimStrategy,
    keep_system: bool,
    start_on_human: bool,
    counter: TokenCounter,
}

impl Trim {
    /// Keeps the most recent messages that fit in `max_tokens`, plus a leading
    /// system message, starting on a user message.
    pub fn last(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            strategy: TrimStrategy::Last,
            keep_system: true,
            start_on_human: true,
            counter: Arc::new(estimate_tokens),
        }
    }

    /// Keeps the earliest messages that fit in `max_tokens`.
    pub fn first(max_tokens: usize) -> Self {
        Self { strategy: TrimStrategy::First, start_on_human: false, ..Self::last(max_tokens) }
    }

    /// Counts messages rather than tokens: the budget is a number of messages.
    #[must_use]
    pub fn count_messages(self) -> Self {
        self.with_counter(<[Message]>::len)
    }

    /// Counts with `counter`, such as a real tokenizer. The default estimates
    /// four bytes per token.
    #[must_use]
    pub fn with_counter(
        mut self,
        counter: impl Fn(&[Message]) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.counter = Arc::new(counter);
        self
    }

    /// Whether a leading system message is always kept (default true). It
    /// counts against the budget.
    #[must_use]
    pub fn keep_system(mut self, keep: bool) -> Self {
        self.keep_system = keep;
        self
    }

    /// Whether the kept part must start with a user message, after the system
    /// message. The default is true for [`Trim::last`].
    #[must_use]
    pub fn start_on_human(mut self, start: bool) -> Self {
        self.start_on_human = start;
        self
    }

    /// Returns the messages to keep, in their order.
    pub fn apply(&self, messages: &[Message]) -> Vec<Message> {
        let (system, rest) = match messages.split_first() {
            Some((first @ Message::System { .. }, rest)) if self.keep_system => (Some(first), rest),
            _ => (None, messages),
        };
        let count = |slice: &[Message]| (self.counter)(slice);
        let mut budget = self.max_tokens;
        if let Some(system) = system {
            let cost = count(std::slice::from_ref(system));
            if cost > budget {
                return Vec::new();
            }
            budget -= cost;
        }

        let groups = groups(rest);
        let mut kept: Vec<&[Message]> = Vec::new();
        let mut take = |group: &'_ [Message]| {
            let cost = count(group);
            if cost > budget {
                return false;
            }
            budget -= cost;
            true
        };
        match self.strategy {
            TrimStrategy::Last => {
                for group in groups.iter().rev() {
                    if !take(group) {
                        break;
                    }
                    kept.push(group);
                }
                kept.reverse();
            }
            TrimStrategy::First => {
                for group in &groups {
                    if !take(group) {
                        break;
                    }
                    kept.push(group);
                }
            }
        }
        if self.start_on_human {
            let start = kept
                .iter()
                .position(|group| matches!(group.first(), Some(Message::Human { .. })))
                .unwrap_or(kept.len());
            kept.drain(..start);
        }

        system.into_iter().cloned().chain(kept.into_iter().flatten().cloned()).collect()
    }
}

/// Splits messages so a tool-calling reply stays with its results.
fn groups(messages: &[Message]) -> Vec<&[Message]> {
    let mut groups = Vec::new();
    let mut start = 0;
    while start < messages.len() {
        let mut end = start + 1;
        if let Message::Ai(reply) = &messages[start]
            && reply.tool_calls().next().is_some()
        {
            while matches!(messages.get(end), Some(Message::Tool(_))) {
                end += 1;
            }
        }
        groups.push(&messages[start..end]);
        start = end;
    }
    groups
}

/// Keeps the most recent messages that fit in `max_tokens` (estimated), plus a
/// leading system message. See [`Trim`] for other settings.
pub fn trim_messages(messages: &[Message], max_tokens: usize) -> Vec<Message> {
    Trim::last(max_tokens).apply(messages)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::{AiMessage, ContentBlock, ToolCall, ToolMessage};
    use serde_json::json;

    use super::*;

    fn calling() -> Message {
        Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "1".into(),
                name: "t".into(),
                args: json!({}),
            })],
            ..Default::default()
        })
    }

    fn result() -> Message {
        Message::Tool(ToolMessage {
            tool_call_id: "1".into(),
            name: "t".into(),
            content: "ok".into(),
            content_blocks: Vec::new(),
            is_error: false,
            artifact: None,
            ..ToolMessage::default()
        })
    }

    fn texts(messages: &[Message]) -> Vec<String> {
        messages.iter().map(Message::text).collect()
    }

    #[test]
    fn keeps_system_and_recent_messages_by_count() {
        let messages = vec![
            Message::system("s"),
            Message::human("h1"),
            Message::ai("a1"),
            Message::human("h2"),
            Message::ai("a2"),
        ];
        let kept = Trim::last(3).count_messages().apply(&messages);
        // "a1" would fit, but the kept part must start with a user message.
        assert_eq!(texts(&kept), ["s", "h2", "a2"]);
        let kept = Trim::last(4).count_messages().start_on_human(false).apply(&messages);
        assert_eq!(texts(&kept), ["s", "a1", "h2", "a2"]);
        let kept = Trim::first(2).count_messages().apply(&messages);
        assert_eq!(texts(&kept), ["s", "h1"]);
    }

    #[test]
    fn never_splits_a_tool_call_from_its_result() {
        let messages = vec![Message::human("h"), calling(), result(), Message::ai("done")];
        // Two messages fit, but the call and result come as a pair of two.
        let kept = Trim::last(2).count_messages().start_on_human(false).apply(&messages);
        assert_eq!(texts(&kept), ["done"]);
        let kept = Trim::last(3).count_messages().start_on_human(false).apply(&messages);
        assert_eq!(kept.len(), 3);
        assert!(matches!(kept[0], Message::Ai(_)));
    }

    #[test]
    fn estimates_tokens_by_default() {
        let messages = vec![Message::human("x".repeat(400)), Message::human("short")];
        let kept = trim_messages(&messages, 20);
        assert_eq!(texts(&kept), ["short"]);
        assert!(trim_messages(&messages, 0).is_empty());
    }
}
