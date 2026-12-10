//! Redacting streamed events, Python's `_PIIStreamTransformer`.

use std::collections::HashMap;
use std::sync::Arc;

use langchain_core::messages::{AiMessageChunk, ContentDelta, ToolMessage};
use langchain_core::{ContentBlock, Error, Message, Result};
use langgraph::{Event, EventKind, StreamMode, StreamTransformer, StreamTransformerFactory};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::redaction::{ResolvedRule, apply_strategy};

/// Characters held back at the end of each streamed block, so that data
/// split across deltas is still found, Python's `_DEFAULT_STREAM_LOOKBACK`.
/// It covers the built-in detectors while bounding the delay of the first
/// token.
pub(super) const LOOKBACK: usize = 128;

/// A fresh transformer for each streamed run.
pub(super) fn factory(rule: ResolvedRule) -> StreamTransformerFactory {
    let rule = Arc::new(rule);
    Arc::new(move || Box::new(PiiStreamTransformer::new(Arc::clone(&rule), LOOKBACK)))
}

/// What a held-back tail belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Field {
    Text,
    Args,
}

/// Redacts model output, tool events, and state snapshots of a streamed run
/// in flight, Python's `_PIIStreamTransformer`.
///
/// Streamed text and tool call arguments go through a buffer per model call
/// and block that always holds the last [`LOOKBACK`] characters back: data
/// is looked for in everything held plus the new delta, and only what lies
/// before the held-back tail is passed on. The tail comes out, redacted, in a
/// last chunk when the model call ends (the end of its node in
/// [`Graph::stream_events_v3`](langgraph::Graph::stream_events_v3)), where
/// Python has `content-block-finish`. Under
/// [`RedactionStrategy::Block`](super::RedactionStrategy::Block) the stream
/// fails as soon as data shows up.
pub(super) struct PiiStreamTransformer {
    rule: Arc<ResolvedRule>,
    lookback: usize,
    /// Held-back tails by model call and block index.
    buffers: HashMap<(String, u32), (Field, String)>,
    /// Held-back tails of tool progress text by tool call.
    tool_buffers: HashMap<String, String>,
}

impl PiiStreamTransformer {
    pub(super) fn new(rule: Arc<ResolvedRule>, lookback: usize) -> Self {
        Self { rule, lookback, buffers: HashMap::new(), tool_buffers: HashMap::new() }
    }

    /// The text with the strategy applied, if anything was found.
    fn redacted(&self, text: &str) -> Result<Option<String>> {
        if text.is_empty() {
            return Ok(None);
        }
        let matches = self.rule.detect(text);
        if matches.is_empty() {
            return Ok(None);
        }
        apply_strategy(text, &matches, self.rule.strategy())
            .map(Some)
            .map_err(|blocked| Error::InvalidInput(blocked.to_string()))
    }

    fn redact(&self, text: &mut String) -> Result<()> {
        if let Some(clean) = self.redacted(text)? {
            *text = clean;
        }
        Ok(())
    }

    /// Adds a delta to what is held, redacts it all, and leaves in `delta`
    /// what may be passed on.
    fn hold_back(&self, held: String, delta: &mut String) -> Result<String> {
        let mut combined = held + delta;
        self.redact(&mut combined)?;
        let chars = combined.chars().count();
        let emit = chars.saturating_sub(self.lookback);
        let at = combined.char_indices().nth(emit).map_or(combined.len(), |(at, _)| at);
        let tail = combined.split_off(at);
        *delta = combined;
        Ok(tail)
    }

    /// Python's `_mutate_string_field_delta`.
    fn buffered(&mut self, key: &str, index: u32, field: Field, delta: &mut String) -> Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let slot = (key.to_owned(), index);
        let held = self.buffers.remove(&slot).map(|(_, held)| held).unwrap_or_default();
        let tail = self.hold_back(held, delta)?;
        self.buffers.insert(slot, (field, tail));
        Ok(())
    }

    /// Redacts the deltas of a streamed chunk of one model call.
    fn chunk(&mut self, key: &str, chunk: &mut AiMessageChunk) -> Result<()> {
        for delta in &mut chunk.deltas {
            match delta {
                ContentDelta::Text { index, text } => {
                    self.buffered(key, *index, Field::Text, text)?;
                }
                ContentDelta::ToolCall { index, args, .. } => {
                    self.buffered(key, *index, Field::Args, args)?;
                }
                ContentDelta::Block { block, .. } => self.block(block)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// The held-back tails of a model call that ended, redacted, as one last
    /// chunk; Python's `_finalize_block`.
    fn flush(&mut self, key: &str) -> Result<Option<AiMessageChunk>> {
        let mut tails: Vec<(u32, Field, String)> = Vec::new();
        self.buffers.retain(|(owner, index), (field, held)| {
            if owner != key {
                return true;
            }
            tails.push((*index, *field, std::mem::take(held)));
            false
        });
        tails.sort_by_key(|(index, ..)| *index);
        let mut deltas = Vec::new();
        for (index, field, mut tail) in tails {
            if tail.is_empty() {
                continue;
            }
            self.redact(&mut tail)?;
            deltas.push(match field {
                Field::Text => ContentDelta::Text { index, text: tail },
                Field::Args => ContentDelta::ToolCall { index, id: None, name: None, args: tail },
            });
        }
        Ok((!deltas.is_empty()).then(|| AiMessageChunk { deltas, ..AiMessageChunk::default() }))
    }

    /// Python's `_drop_run`, for a model call that failed.
    fn forget(&mut self, key: &str) {
        self.buffers.retain(|(owner, _), _| owner != key);
    }

    /// A complete block: its text and tool call arguments.
    fn block(&self, block: &mut ContentBlock) -> Result<()> {
        match block {
            ContentBlock::Text { text, .. } => self.redact(text),
            ContentBlock::ToolCall(call) => self.value(&mut call.args),
            ContentBlock::InvalidToolCall { args, .. } => self.redact(args),
            ContentBlock::Provider { data, .. } => self.value(data),
            _ => Ok(()),
        }
    }

    /// Python's `_redact_base_message`: the content, with the arguments of
    /// tool calls.
    fn message(&self, message: &mut Message) -> Result<()> {
        match message {
            Message::System { content, .. } => self.redact(content),
            Message::Human { content, .. } => content.iter_mut().try_for_each(|b| self.block(b)),
            Message::Ai(reply) => reply.content.iter_mut().try_for_each(|b| self.block(b)),
            Message::Tool(result) => self.tool_result(result),
            Message::Remove(_) => Ok(()),
        }
    }

    /// The text of a tool result, or each text block of a multimodal one.
    fn tool_result(&self, result: &mut ToolMessage) -> Result<()> {
        result.edit_text(|text| self.redacted(text)).map(|_| ())
    }

    /// Python's `_redact_value`: every text in a value.
    fn value(&self, value: &mut Value) -> Result<()> {
        match value {
            Value::String(text) => self.redact(text),
            Value::Array(items) => items.iter_mut().try_for_each(|item| self.value(item)),
            Value::Object(fields) => fields.values_mut().try_for_each(|field| self.value(field)),
            _ => Ok(()),
        }
    }

    /// A state snapshot: messages as [`message`](Self::message) has them,
    /// every other text as [`value`](Self::value).
    fn state(&self, value: &mut Value) -> Result<()> {
        match value {
            Value::Object(fields) if fields.contains_key("role") => {
                if !typed(value, |message: &mut Message| self.message(message))? {
                    self.value(value)?;
                }
                Ok(())
            }
            Value::Object(fields) => fields.values_mut().try_for_each(|field| self.state(field)),
            Value::Array(items) => items.iter_mut().try_for_each(|item| self.state(item)),
            Value::String(text) => self.redact(text),
            _ => Ok(()),
        }
    }

    /// Python's `tool-output-delta`: text is held back like model text,
    /// anything else redacted whole.
    fn tool_progress(&mut self, tool_call_id: &str, data: &mut Value) -> Result<()> {
        let Value::String(delta) = data else { return self.value(data) };
        let held = self.tool_buffers.remove(tool_call_id).unwrap_or_default();
        let tail = self.hold_back(held, delta)?;
        self.tool_buffers.insert(tool_call_id.to_owned(), tail);
        Ok(())
    }
}

impl StreamTransformer for PiiStreamTransformer {
    /// Python's `("messages", "tools", "values")`, and the ends of nodes,
    /// which end the model calls in them.
    fn required_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Messages, StreamMode::Tools, StreamMode::Values, StreamMode::Tasks]
    }

    fn event(&mut self, mut event: Event) -> Result<Vec<Event>> {
        let key = format!("{}\u{1f}{}", event.namespace, event.node);
        match &mut event.kind {
            EventKind::Message(chunk) => self.chunk(&key, chunk)?,
            EventKind::Ended => {
                if let Some(chunk) = self.flush(&key)? {
                    let last = Event {
                        namespace: event.namespace.clone(),
                        node: event.node.clone(),
                        kind: EventKind::Message(chunk),
                    };
                    return Ok(vec![last, event]);
                }
            }
            EventKind::Failed(_) => self.forget(&key),
            EventKind::State(state) => self.state(state)?,
            EventKind::ToolStarted(call) => self.value(&mut call.args)?,
            EventKind::ToolProgress { tool_call_id, data } => {
                self.tool_progress(tool_call_id, data)?;
            }
            EventKind::ToolEnded(result) => {
                self.tool_buffers.remove(&result.tool_call_id);
                self.tool_result(result)?;
            }
            _ => {}
        }
        Ok(vec![event])
    }
}

/// Changes a value as the type it holds; whether it held one.
fn typed<T: Serialize + DeserializeOwned>(
    value: &mut Value,
    change: impl FnOnce(&mut T) -> Result<()>,
) -> Result<bool> {
    let Ok(mut typed) = serde_json::from_value::<T>(value.clone()) else { return Ok(false) };
    change(&mut typed)?;
    *value = serde_json::to_value(&typed).map_err(|e| Error::InvalidInput(e.to_string()))?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::agents::middleware::{RedactionRule, RedactionStrategy};

    fn transformer(lookback: usize) -> PiiStreamTransformer {
        let rule = RedactionRule::new("email").strategy(RedactionStrategy::Redact);
        PiiStreamTransformer::new(Arc::new(rule.resolve().unwrap()), lookback)
    }

    fn args(index: u32, args: &str) -> AiMessageChunk {
        let delta = ContentDelta::ToolCall { index, id: None, name: None, args: args.into() };
        AiMessageChunk { deltas: vec![delta], ..AiMessageChunk::default() }
    }

    fn sent(chunk: &AiMessageChunk) -> String {
        chunk
            .deltas
            .iter()
            .map(|delta| match delta {
                ContentDelta::Text { text, .. } => text.clone(),
                ContentDelta::ToolCall { args, .. } => args.clone(),
                _ => String::new(),
            })
            .collect()
    }

    #[test]
    fn tool_call_arguments_split_across_deltas_are_redacted() {
        let mut pii = transformer(8);
        let mut out = String::new();
        for piece in [r#"{"to": "bo"#, "b@exa", r#"mple.org", "n": "a long tail"}"#] {
            let mut chunk = args(1, piece);
            pii.chunk("m", &mut chunk).unwrap();
            out += &sent(&chunk);
        }
        // Another call's blocks are kept apart.
        pii.chunk("other", &mut args(1, "x")).unwrap();
        let last = pii.flush("m").unwrap().unwrap();
        assert!(matches!(last.deltas[..], [ContentDelta::ToolCall { index: 1, .. }]));
        out += &sent(&last);
        assert_eq!(out, r#"{"to": "[REDACTED_EMAIL]", "n": "a long tail"}"#);
        assert!(pii.flush("m").unwrap().is_none());
        assert_eq!(sent(&pii.flush("other").unwrap().unwrap()), "x");
    }

    #[test]
    fn a_failed_call_drops_what_it_held() {
        let mut pii = transformer(128);
        let mut chunk = args(0, "a@b.co");
        pii.chunk("m", &mut chunk).unwrap();
        assert_eq!(sent(&chunk), "");
        pii.forget("m");
        assert!(pii.flush("m").unwrap().is_none());
    }

    #[test]
    fn lookback_counts_characters() {
        let mut pii = transformer(2);
        let mut delta = "\u{11f}\u{fc}\u{15f}\u{f6}".to_owned();
        let tail = pii.hold_back(String::new(), &mut delta).unwrap();
        assert_eq!((delta.as_str(), tail.as_str()), ("\u{11f}\u{fc}", "\u{15f}\u{f6}"));
        let mut text = String::new();
        let mut progress = serde_json::Value::String("x".into());
        pii.tool_progress("t", &mut progress).unwrap();
        text.push_str(progress.as_str().unwrap());
        assert_eq!(text, "");
    }
}
