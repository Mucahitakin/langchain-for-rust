//! Redacting streamed events, Python's `_PIIStreamTransformer`.

use std::collections::HashMap;
use std::sync::Arc;

use langchain_core::messages::ToolMessage;
use langchain_core::{ContentBlock, Error, Message, Result};
use langgraph::{
    Projection, ProtocolEvent, StreamMode, StreamTransformer, StreamTransformerFactory,
};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::redaction::{ResolvedRule, apply_strategy};

/// Characters held back at the end of each streamed block, so that data
/// split across deltas is still found, Python's `_DEFAULT_STREAM_LOOKBACK`.
/// It covers the built-in detectors while bounding the delay of the first
/// token.
pub(super) const LOOKBACK: usize = 128;

/// A fresh transformer for each streamed graph.
pub(super) fn factory(rule: ResolvedRule) -> StreamTransformerFactory {
    let rule = Arc::new(rule);
    Arc::new(move |_scope: &[String]| {
        Box::new(PiiStreamTransformer::new(Arc::clone(&rule), LOOKBACK))
            as Box<dyn StreamTransformer>
    })
}

/// Redacts model output, tool events, and state snapshots of a v3 run in
/// flight, Python's `_PIIStreamTransformer`. It sees events before
/// LangGraph's own transformers, so what they project is redacted.
///
/// Streamed text, reasoning, and tool call arguments go through a buffer
/// per model call and block that always holds the last [`LOOKBACK`]
/// characters back: data is looked for in everything held plus the new
/// delta, and only what lies before the held-back tail is passed on. The
/// tail is not sent as a delta: `content-block-finish` carries the whole
/// block, redacted, from which a reader's projection takes the rest. Under
/// [`RedactionStrategy::Block`](super::RedactionStrategy::Block) the run
/// fails as soon as data shows up.
pub(super) struct PiiStreamTransformer {
    rule: Arc<ResolvedRule>,
    lookback: usize,
    /// Held-back tails by model call and block index.
    buffers: HashMap<(String, i64), String>,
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
    /// what may be passed on; returns the new tail.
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
    fn string_delta(&mut self, run_id: &str, index: i64, text: &mut String) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let key = (run_id.to_owned(), index);
        let held = self.buffers.remove(&key).unwrap_or_default();
        let tail = self.hold_back(held, text)?;
        self.buffers.insert(key, tail);
        Ok(())
    }

    /// Python's `_mutate_delta`.
    fn delta(&mut self, payload: &mut Value, run_id: &str) -> Result<()> {
        let index = payload.get("index").and_then(Value::as_i64);
        let Some(Value::Object(delta)) = payload.get_mut("delta") else { return Ok(()) };
        let field = match delta.get("type").and_then(Value::as_str) {
            Some("text-delta") => "text",
            Some("reasoning-delta") => "reasoning",
            Some("tool-call-delta") => "args",
            Some("block-delta") => {
                let Some(Value::Object(fields)) = delta.get_mut("fields") else { return Ok(()) };
                let chunk = matches!(
                    fields.get("type").and_then(Value::as_str),
                    Some("tool_call_chunk" | "server_tool_call_chunk")
                );
                let Some(Value::String(args)) = fields.get_mut("args").filter(|_| chunk) else {
                    return Ok(());
                };
                if args.is_empty() {
                    return Ok(());
                }
                // Python `_mutate_tool_call_chunk_delta`: the arguments so
                // far, redacted, with the tail held back.
                let tail = self.hold_back(String::new(), args)?;
                if let Some(index) = index {
                    self.buffers.insert((run_id.to_owned(), index), tail);
                }
                return Ok(());
            }
            _ => return Ok(()),
        };
        let (Some(index), Some(Value::String(text))) = (index, delta.get_mut(field)) else {
            return Ok(());
        };
        self.string_delta(run_id, index, text)
    }

    /// Python's `_finalize_block`: the whole block, redacted.
    fn finish_block(&mut self, payload: &mut Value, run_id: &str) -> Result<()> {
        let Some(index) = payload.get("index").and_then(Value::as_i64) else { return Ok(()) };
        if let Some(Value::Object(content)) = payload.get_mut("content") {
            match content.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(Value::String(text)) = content.get_mut("text") {
                        self.redact(text)?;
                    }
                }
                Some("reasoning") => {
                    if let Some(Value::String(text)) = content.get_mut("reasoning") {
                        self.redact(text)?;
                    }
                }
                Some("tool_call" | "server_tool_call" | "invalid_tool_call") => {
                    if let Some(args) = content.get_mut("args").filter(|args| !args.is_null()) {
                        self.value(args)?;
                    }
                }
                _ => {}
            }
        }
        self.buffers.remove(&(run_id.to_owned(), index));
        Ok(())
    }

    /// Python's `_drop_run`.
    fn forget(&mut self, run_id: &str) {
        self.buffers.retain(|(owner, _), _| owner != run_id);
    }

    /// Python's `_process_messages_event`.
    fn messages(&mut self, data: &mut Value) -> Result<()> {
        let Value::Array(pair) = data else { return Ok(()) };
        let [payload, metadata] = pair.as_mut_slice() else { return Ok(()) };
        let run_id = match metadata.get("run_id") {
            Some(Value::String(id)) => id.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        match payload.get("event").and_then(Value::as_str) {
            Some("content-block-delta") => self.delta(payload, &run_id),
            Some("content-block-finish") => self.finish_block(payload, &run_id),
            Some("message-finish" | "error") => {
                self.forget(&run_id);
                Ok(())
            }
            Some(_) => Ok(()),
            // A whole message.
            None => {
                typed(payload, |message: &mut Message| self.message(message))?;
                Ok(())
            }
        }
    }

    /// Python's `_process_tools_event`.
    fn tools(&mut self, data: &mut Value) -> Result<()> {
        let Value::Object(data) = data else { return Ok(()) };
        let id = data.get("tool_call_id").and_then(Value::as_str).unwrap_or_default().to_owned();
        match data.get("event").and_then(Value::as_str) {
            Some("tool-started") => {
                if let Some(input) = data.get_mut("input") {
                    self.value(input)?;
                }
            }
            Some("tool-output-delta") => {
                if let Some(delta) = data.get_mut("delta") {
                    self.tool_progress(&id, delta)?;
                }
            }
            Some("tool-finished") => {
                if let Some(output) = data.get_mut("output") {
                    self.state(output)?;
                }
                self.tool_buffers.remove(&id);
            }
            Some("tool-error") => {
                if let Some(Value::String(message)) = data.get_mut("message") {
                    self.redact(message)?;
                }
                self.tool_buffers.remove(&id);
            }
            _ => {}
        }
        Ok(())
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
    fn required_stream_modes(&self) -> Vec<StreamMode> {
        vec![StreamMode::Messages, StreamMode::Tools, StreamMode::Values]
    }

    fn before_builtins(&self) -> bool {
        true
    }

    fn init(&mut self) -> Vec<(String, Projection)> {
        Vec::new()
    }

    fn process(&mut self, event: &mut ProtocolEvent) -> Result<bool> {
        match event.method.as_str() {
            "messages" => self.messages(&mut event.data)?,
            "tools" => self.tools(&mut event.data)?,
            "values" => self.state(&mut event.data)?,
            _ => {}
        }
        Ok(true)
    }

    fn finalize(&mut self) -> Result<()> {
        self.buffers.clear();
        self.tool_buffers.clear();
        Ok(())
    }

    fn fail(&mut self, _: &Error) {
        self.buffers.clear();
        self.tool_buffers.clear();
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

    fn delta(pii: &mut PiiStreamTransformer, run: &str, index: i64, args: &str) -> String {
        let mut data = serde_json::json!([
            {"event": "content-block-delta", "index": index,
             "delta": {"type": "tool-call-delta", "args": args}},
            {"run_id": run},
        ]);
        pii.messages(&mut data).unwrap();
        data[0]["delta"]["args"].as_str().unwrap().to_owned()
    }

    #[test]
    fn tool_call_arguments_split_across_deltas_are_redacted() {
        let mut pii = transformer(8);
        let mut out = String::new();
        for piece in [r#"{"to": "bo"#, "b@exa", r#"mple.org", "n": "a long tail"}"#] {
            out += &delta(&mut pii, "m", 1, piece);
        }
        // Another call's blocks are kept apart.
        assert_eq!(delta(&mut pii, "other", 1, "x"), "");
        let tail = &pii.buffers[&("m".to_owned(), 1)];
        assert_eq!(tail.chars().count(), 8);
        assert_eq!(out + tail, r#"{"to": "[REDACTED_EMAIL]", "n": "a long tail"}"#);
        // The finish carries the whole block, redacted.
        let mut finish = serde_json::json!([
            {"event": "content-block-finish", "index": 1,
             "content": {"type": "tool_call", "id": "c", "name": "send", "args": {"to": "bob@example.org"}}},
            {"run_id": "m"},
        ]);
        pii.messages(&mut finish).unwrap();
        assert_eq!(finish[0]["content"]["args"]["to"], "[REDACTED_EMAIL]");
        assert!(!pii.buffers.contains_key(&("m".to_owned(), 1)));
        assert!(pii.buffers.contains_key(&("other".to_owned(), 1)));
    }

    #[test]
    fn a_finished_call_drops_what_it_held() {
        let mut pii = transformer(128);
        assert_eq!(delta(&mut pii, "m", 0, "a@b.co"), "");
        let mut finish = serde_json::json!([{"event": "message-finish"}, {"run_id": "m"}]);
        pii.messages(&mut finish).unwrap();
        assert!(pii.buffers.is_empty());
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
