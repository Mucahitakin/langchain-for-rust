//! Filtering and rough token counts for conversations.

use std::collections::HashSet;

use serde_json::Value;

use super::{ContentBlock, Message};
use crate::utils::python::{json_dumps, repr_value};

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
    /// [`Message::Remove`].
    Remove,
}

impl MessageType {
    /// The kind of `message`.
    pub fn of(message: &Message) -> Self {
        match message {
            Message::System { .. } => Self::System,
            Message::Human { .. } => Self::Human,
            Message::Ai(_) => Self::Ai,
            Message::Tool(_) => Self::Tool,
            Message::Remove(_) => Self::Remove,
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
/// Name and id criteria match LangChain's `name` and `id` of any message; a
/// tool message's name is the tool's.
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

    /// Keeps messages with these names, such as tool messages from tools with
    /// these names.
    #[must_use]
    pub fn include_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.include_names.extend(names.into_iter().map(Into::into));
        self
    }

    /// Drops messages with these names, such as tool messages from tools with
    /// these names.
    #[must_use]
    pub fn exclude_names<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.exclude_names.extend(names.into_iter().map(Into::into));
        self
    }

    /// Keeps messages with these ids.
    #[must_use]
    pub fn include_ids<S: Into<String>>(mut self, ids: impl IntoIterator<Item = S>) -> Self {
        self.include_ids.extend(ids.into_iter().map(Into::into));
        self
    }

    /// Drops messages with these ids.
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
        let name = message.name();
        let id = message.id();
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

/// The options of [`count_tokens_approximately_with`], the keyword
/// arguments of Python's `count_tokens_approximately`. The defaults are
/// Python's.
#[derive(Debug, Clone, PartialEq)]
pub struct ApproximateTokenOptions {
    /// Characters per token, `chars_per_token` (4.0).
    pub chars_per_token: f64,
    /// Tokens added for every message, `extra_tokens_per_message` (3.0).
    pub extra_tokens_per_message: f64,
    /// Whether message names are counted, `count_name` (true).
    pub count_name: bool,
    /// Tokens counted for every image, `tokens_per_image` (85).
    pub tokens_per_image: u64,
    /// `use_usage_metadata_scaling` (false): when every AI message has the
    /// same `response_metadata["model_provider"]`, scale the count by the
    /// latest AI message's `total_tokens` over the estimate up to it,
    /// clamped to 1.0..=1.25.
    pub use_usage_metadata_scaling: bool,
    /// Tool schemas (dictionaries such as `{"name", "description",
    /// "parameters"}`) counted by the length of their `json.dumps`, `tools`.
    pub tools: Vec<Value>,
}

impl Default for ApproximateTokenOptions {
    fn default() -> Self {
        Self {
            chars_per_token: 4.0,
            extra_tokens_per_message: 3.0,
            count_name: true,
            tokens_per_image: 85,
            use_usage_metadata_scaling: false,
            tools: Vec::new(),
        }
    }
}

/// Estimates the tokens of a text as Python's default
/// `count_tokens_approximately` counts message text: a token per four
/// characters (not bytes), rounded up.
pub fn count_text_tokens_approximately(text: &str) -> usize {
    text.chars().count().div_ceil(4)
}

/// Estimates the tokens of a conversation, Python's
/// `count_tokens_approximately(messages)` with its default options; see
/// [`count_tokens_approximately_with`].
pub fn count_tokens_approximately(messages: &[Message]) -> usize {
    count_tokens_approximately_with(messages, &ApproximateTokenOptions::default())
}

/// Estimates the tokens of a conversation as Python's
/// `count_tokens_approximately` does: for every message, the characters of
/// its content (text blocks by their text, other blocks by their `repr`),
/// role and name (and a tool result's `tool_call_id`, and an AI message's
/// `repr(tool_calls)` when its other content is text), divided by
/// [`chars_per_token`](ApproximateTokenOptions::chars_per_token) and rounded
/// up, plus [`extra_tokens_per_message`](ApproximateTokenOptions::extra_tokens_per_message)
/// and [`tokens_per_image`](ApproximateTokenOptions::tokens_per_image) per
/// image; then the tools, and the optional usage scaling. Removals are not
/// messages and count nothing. Real counts depend on the model and the
/// language, so leave a margin.
pub fn count_tokens_approximately_with(
    messages: &[Message],
    options: &ApproximateTokenOptions,
) -> usize {
    let per_token = options.chars_per_token;
    let mut token_count = 0.0_f64;
    if !options.tools.is_empty() {
        let chars: usize = options.tools.iter().map(ascii_json_len).sum();
        token_count += (chars as f64 / per_token).ceil();
    }
    let mut ai_model_provider: Option<&Value> = None;
    let mut invalid_model_provider = false;
    let mut last_ai_total_tokens: Option<u64> = None;
    let mut approx_at_last_ai: Option<f64> = None;
    let mut counted = 0usize;
    for message in messages {
        let Some(role) = openai_role(message) else { continue };
        counted += 1;
        let (chars, images) = content_chars(message);
        let mut chars = chars + role.chars().count();
        token_count += images as f64 * options.tokens_per_image as f64;
        if let Message::Tool(tool) = message {
            chars += tool.tool_call_id.chars().count();
        }
        if options.count_name
            && let Some(name) = message.name().filter(|name| !name.is_empty())
        {
            chars += name.chars().count();
        }
        token_count += (chars as f64 / per_token).ceil();
        token_count += options.extra_tokens_per_message;
        if options.use_usage_metadata_scaling
            && let Message::Ai(ai) = message
        {
            let provider = ai.response_metadata.get("model_provider").filter(|p| !p.is_null());
            if ai_model_provider.is_none() {
                ai_model_provider = provider;
            } else if provider != ai_model_provider {
                invalid_model_provider = true;
            }
            if let Some(usage) = &ai.usage {
                last_ai_total_tokens = Some(usage.total());
                approx_at_last_ai = Some(token_count);
            }
        }
    }
    if options.use_usage_metadata_scaling
        && counted > 1
        && !invalid_model_provider
        && ai_model_provider.is_some()
        && let (Some(total), Some(approx)) = (last_ai_total_tokens, approx_at_last_ai)
        && approx > 0.0
    {
        let scale = total as f64 / approx;
        token_count *= scale.clamp(1.0, 1.25);
    }
    let rounded = token_count.ceil();
    if rounded.is_finite() && rounded > 0.0 {
        // Saturates at `usize::MAX`.
        rounded as usize
    } else {
        0
    }
}

/// Python's `_get_message_openai_role`; `None` for a removal.
fn openai_role(message: &Message) -> Option<&'static str> {
    Some(match message {
        Message::System { additional_kwargs, .. } => {
            match additional_kwargs.get("__openai_role__").and_then(Value::as_str) {
                Some("developer") => "developer",
                _ => "system",
            }
        }
        Message::Human { .. } => "user",
        Message::Ai(_) => "assistant",
        Message::Tool(_) => "tool",
        Message::Remove(_) => return None,
    })
}

/// The characters Python counts for a message's content (and an AI
/// message's tool calls), and its number of images.
///
/// An AI message whose content, tool calls aside, is text is Python's
/// string content with `tool_calls` beside it: its text plus
/// `repr(tool_calls)`. Any other content is Python's list content, whose
/// blocks count by their text, as an image, or by their `repr`.
fn content_chars(message: &Message) -> (usize, usize) {
    let blocks = message.blocks();
    if let Message::Ai(ai) = message {
        let text_only = blocks.iter().all(|block| {
            matches!(
                block,
                ContentBlock::Text { .. }
                    | ContentBlock::ToolCall(_)
                    | ContentBlock::InvalidToolCall { .. }
            )
        });
        if text_only {
            let text: usize = blocks
                .iter()
                .filter_map(ContentBlock::as_text)
                .map(|text| text.chars().count())
                .sum();
            let calls: Vec<Value> = ai
                .tool_calls()
                .map(|call| {
                    serde_json::json!({
                        "name": call.name, "args": call.args, "id": call.id, "type": "tool_call",
                    })
                })
                .collect();
            let calls =
                if calls.is_empty() { 0 } else { repr_value(&Value::Array(calls)).chars().count() };
            return (text + calls, 0);
        }
    }
    let mut chars = 0;
    let mut images = 0;
    for block in blocks.iter() {
        match block {
            ContentBlock::Text { text, .. } => chars += text.chars().count(),
            ContentBlock::Image(_) => images += 1,
            other => {
                let value = serde_json::to_value(other).unwrap_or(Value::Null);
                chars += repr_value(&value).chars().count();
            }
        }
    }
    (chars, images)
}

/// The length of Python's `json.dumps(value)`, whose `ensure_ascii` writes
/// every character outside ASCII as `\uXXXX` (two of them beyond U+FFFF).
fn ascii_json_len(value: &Value) -> usize {
    json_dumps(value)
        .chars()
        .map(|c| match c as u32 {
            0..=0x7F => 1,
            0x80..=0xFFFF => 6,
            _ => 12,
        })
        .sum()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;
    use crate::messages::{AiMessage, ToolCall, ToolMessage};

    fn call(id: &str) -> ContentBlock {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: "search".into(),
            args: json!({}),
        })
    }

    fn result(id: &str, name: &str) -> Message {
        Message::Tool(ToolMessage::new(id, name, "ok"))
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
    fn token_counts_match_python() {
        assert_eq!(count_text_tokens_approximately(""), 0);
        assert_eq!(count_text_tokens_approximately("abcde"), 2);
        // Characters, not bytes.
        assert_eq!(count_text_tokens_approximately("éééé"), 1);
        // ceil(("12345678" + "user") / 4) + 3.
        assert_eq!(count_tokens_approximately(&[Message::human("12345678")]), 6);
        // An image is 85 tokens; "user" is one more, plus 3.
        let image =
            Message::human_blocks(vec![ContentBlock::image_url("https://example.com/a.png")]);
        assert_eq!(count_tokens_approximately(&[image]), 85 + 1 + 3);
        // Name and tool call id count: "ok" + "tool" + "a" + "search" = 13.
        assert_eq!(count_tokens_approximately(&[result("a", "search")]), 4 + 3);
        // String content plus `repr(tool_calls)`:
        // "thinking" (8) + "assistant" (9) + repr below.
        let calls = "[{'name': 'search', 'args': {}, 'id': 'a', 'type': 'tool_call'}]";
        let ai = Message::Ai(AiMessage {
            content: vec![ContentBlock::text("thinking"), call("a")],
            ..AiMessage::default()
        });
        let chars = 8 + 9 + calls.chars().count();
        assert_eq!(count_tokens_approximately(&[ai]), chars.div_ceil(4) + 3);
        // Python rounds the float sum up once more.
        let options = ApproximateTokenOptions {
            extra_tokens_per_message: 0.5,
            count_name: false,
            ..ApproximateTokenOptions::default()
        };
        let two = [Message::human("abcd"), Message::human("abcd")];
        assert_eq!(count_tokens_approximately_with(&two, &options), 2 + 2 + 1);
        // Removals are not counted.
        assert_eq!(
            count_tokens_approximately(&[Message::Remove(crate::messages::RemoveMessage::new(
                "x"
            ))]),
            0
        );
    }

    #[test]
    fn tools_and_usage_scaling_match_python() {
        // `json.dumps({"name": "t"})` is 13 characters: ceil(13 / 4) = 4.
        let options = ApproximateTokenOptions {
            tools: vec![json!({"name": "t"})],
            ..ApproximateTokenOptions::default()
        };
        assert_eq!(count_tokens_approximately_with(&[], &options), 4);
        // Non-ASCII is escaped: `{"name": "é"}` is 18 characters.
        let options = ApproximateTokenOptions {
            tools: vec![json!({"name": "é"})],
            ..ApproximateTokenOptions::default()
        };
        assert_eq!(count_tokens_approximately_with(&[], &options), 5);

        let mut reply = AiMessage::new("abcdefg");
        reply.response_metadata.insert("model_provider".into(), json!("openai"));
        reply.usage = Some(crate::messages::Usage::new(100, 100));
        let messages = vec![Message::human("abcd"), Message::Ai(reply.clone())];
        // human: ceil(8 / 4) + 3 = 5; ai: ceil(16 / 4) + 3 = 7; total 12.
        assert_eq!(count_tokens_approximately(&messages), 12);
        let scaling =
            ApproximateTokenOptions { use_usage_metadata_scaling: true, ..Default::default() };
        // 200 / 12 is clamped to 1.25: ceil(12 * 1.25) = 15.
        assert_eq!(count_tokens_approximately_with(&messages, &scaling), 15);
        // Different providers disable the scaling.
        let mut other = reply;
        other.response_metadata.insert("model_provider".into(), json!("anthropic"));
        let mixed = [messages.clone(), vec![Message::Ai(other)]].concat();
        assert_eq!(
            count_tokens_approximately_with(&mixed, &scaling),
            count_tokens_approximately(&mixed)
        );
    }
}
