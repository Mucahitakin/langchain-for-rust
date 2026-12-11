//! Model output as events of the message protocol of v3 streams, Python's
//! `langchain_core.language_models._compat_bridge` (`chunks_to_events`,
//! `message_to_events`).

use std::collections::BTreeMap;

use langchain_core::messages::{AiMessageChunk, ContentBlock, ContentDelta, Usage};
use langchain_core::utils::merge_dicts;
use langchain_core::{AiMessage, Message};
use serde_json::{Map, Value, json};

use super::json;

const FINISH_KEYS: [&str; 3] = ["finish_reason", "normalized_finish_reason", "finish_state"];

/// A content block as it accumulates.
#[derive(Debug, Clone)]
enum Block {
    Text { text: String, extras: Map<String, Value> },
    Reasoning { reasoning: String, extras: Map<String, Value> },
    ToolCall { id: Option<String>, name: Option<String>, args: String, index: u32 },
    Whole(Value),
}

impl Block {
    fn from_delta(delta: &ContentDelta) -> Option<(u32, Self)> {
        Some(match delta {
            ContentDelta::Text { index, text } => {
                (*index, Self::Text { text: text.clone(), extras: Map::new() })
            }
            ContentDelta::Reasoning { index, reasoning, extras } => {
                (*index, Self::Reasoning { reasoning: reasoning.clone(), extras: extras.clone() })
            }
            ContentDelta::ToolCall { index, id, name, args } => (
                *index,
                Self::ToolCall {
                    id: id.clone(),
                    name: name.clone(),
                    args: args.clone(),
                    index: *index,
                },
            ),
            ContentDelta::Block { index, block } => (*index, Self::from_block(block)),
            ContentDelta::TextAnnotation { index, annotation } => {
                let mut extras = Map::new();
                extras.insert("annotations".into(), json!([json(annotation)]));
                (*index, Self::Text { text: String::new(), extras })
            }
            _ => return None,
        })
    }

    fn from_block(block: &ContentBlock) -> Self {
        match json(block) {
            Value::Object(mut fields) => match fields.get("type").and_then(Value::as_str) {
                Some("text") => {
                    let text = take_str(&mut fields, "text");
                    fields.remove("type");
                    fields.remove("index");
                    Self::Text { text, extras: fields }
                }
                Some("reasoning") => {
                    let reasoning = take_str(&mut fields, "reasoning");
                    fields.remove("type");
                    fields.remove("index");
                    Self::Reasoning { reasoning, extras: fields }
                }
                _ => Self::Whole(Value::Object(fields)),
            },
            other => Self::Whole(other),
        }
    }

    /// Merges a later slice of the same block.
    fn merge(&mut self, later: Self) {
        match (self, later) {
            (Self::Text { text, extras }, Self::Text { text: more, extras: more_extras }) => {
                text.push_str(&more);
                merge_extras(extras, more_extras);
            }
            (
                Self::Reasoning { reasoning, extras },
                Self::Reasoning { reasoning: more, extras: more_extras },
            ) => {
                reasoning.push_str(&more);
                merge_extras(extras, more_extras);
            }
            (
                Self::ToolCall { id, name, args, .. },
                Self::ToolCall { id: i, name: n, args: a, .. },
            ) => {
                if id.is_none() {
                    *id = i;
                }
                if name.is_none() {
                    *name = n;
                }
                args.push_str(&a);
            }
            (this, later) => *this = later,
        }
    }

    /// Python `_start_skeleton`.
    fn skeleton(&self) -> Value {
        match self {
            Self::Text { extras, .. } => {
                let mut skeleton = without(extras, &["annotations"]);
                skeleton.insert("type".into(), "text".into());
                skeleton.insert("text".into(), "".into());
                Value::Object(skeleton)
            }
            Self::Reasoning { extras, .. } => {
                let mut skeleton = extras.clone();
                skeleton.insert("type".into(), "reasoning".into());
                skeleton.insert("reasoning".into(), "".into());
                Value::Object(skeleton)
            }
            Self::ToolCall { id, name, index, .. } => json!({
                "type": "tool_call_chunk",
                "id": id,
                "name": name,
                "args": "",
                "index": index,
            }),
            // Python: heavy fields stay out of the start, with placeholders
            // where the block needs them.
            Self::Whole(Value::Object(block)) => {
                let mut skeleton =
                    without(block, &["args", "data", "output", "transcript", "value"]);
                match block.get("type").and_then(Value::as_str) {
                    Some("tool_call" | "server_tool_call") => {
                        skeleton.insert("args".into(), Value::Object(Map::new()));
                    }
                    Some("non_standard") => {
                        skeleton.insert("value".into(), Value::Object(Map::new()));
                    }
                    _ => {}
                }
                Value::Object(skeleton)
            }
            Self::Whole(block) => block.clone(),
        }
    }

    /// Python `_to_content_delta` of a slice.
    fn delta(&self) -> Option<Value> {
        match self {
            Self::Text { text, .. } if !text.is_empty() => {
                Some(json!({ "type": "text-delta", "text": text }))
            }
            Self::Reasoning { reasoning, .. } if !reasoning.is_empty() => {
                Some(json!({ "type": "reasoning-delta", "reasoning": reasoning }))
            }
            Self::ToolCall { args, .. } if !args.is_empty() => {
                Some(json!({ "type": "tool-call-delta", "args": args }))
            }
            _ => None,
        }
    }

    /// Python `_finalize_block`.
    fn finalize(&self) -> Value {
        match self {
            Self::Text { text, extras } => {
                let mut block = extras.clone();
                block.insert("type".into(), "text".into());
                block.insert("text".into(), text.clone().into());
                Value::Object(block)
            }
            Self::Reasoning { reasoning, extras } => {
                let mut block = extras.clone();
                block.insert("type".into(), "reasoning".into());
                block.insert("reasoning".into(), reasoning.clone().into());
                Value::Object(block)
            }
            Self::ToolCall { id, name, args, .. } => finalize_tool_call(id, name, args),
            Self::Whole(block) => block.clone(),
        }
    }

    fn is_tool_call(&self) -> bool {
        match self {
            Self::ToolCall { .. } => true,
            Self::Whole(block) => block.get("type").and_then(Value::as_str) == Some("tool_call"),
            _ => false,
        }
    }

    fn is_refusal(&self) -> bool {
        matches!(self, Self::Whole(block) if block.get("type").and_then(Value::as_str) == Some("refusal"))
    }
}

/// Python `finalize_tool_call_chunk`: `tool_call` with parsed arguments, or
/// `invalid_tool_call` with the raw text.
pub(crate) fn finalize_tool_call(id: &Option<String>, name: &Option<String>, args: &str) -> Value {
    let raw = if args.is_empty() { "{}" } else { args };
    match serde_json::from_str::<Value>(raw) {
        Ok(parsed) => json!({
            "type": "tool_call",
            "id": id.clone().unwrap_or_default(),
            "name": name.clone().unwrap_or_default(),
            "args": parsed,
        }),
        Err(_) => json!({
            "type": "invalid_tool_call",
            "id": id,
            "name": name,
            "args": raw,
            "error": "Failed to parse tool call arguments as JSON",
        }),
    }
}

/// The text of a block as JSON, or nothing.
pub(crate) fn block_text(block: &Value) -> String {
    block.get("text").and_then(Value::as_str).unwrap_or_default().to_owned()
}

fn take_str(fields: &mut Map<String, Value>, key: &str) -> String {
    match fields.remove(key) {
        Some(Value::String(text)) => text,
        _ => String::new(),
    }
}

fn without(map: &Map<String, Value>, keys: &[&str]) -> Map<String, Value> {
    map.iter()
        .filter(|(key, _)| !keys.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn merge_extras(extras: &mut Map<String, Value>, more: Map<String, Value>) {
    if more.is_empty() {
        return;
    }
    let annotations = more.get("annotations").cloned();
    let rest = without(&more, &["annotations"]);
    let mut merged = extras.clone();
    if merge_dicts(&mut merged, rest).is_ok() {
        *extras = merged;
    }
    if let Some(Value::Array(added)) = annotations {
        match extras.get_mut("annotations") {
            Some(Value::Array(existing)) => existing.extend(added),
            _ => {
                extras.insert("annotations".into(), Value::Array(added));
            }
        }
    }
}

/// Python `_extract_start_metadata`.
fn start_event(
    id: Option<&str>,
    response_metadata: &Map<String, Value>,
    model: Option<&str>,
) -> Value {
    let mut start = Map::new();
    start.insert("event".into(), "message-start".into());
    start.insert("role".into(), "ai".into());
    start.insert("id".into(), id.unwrap_or_default().into());
    let mut metadata = Map::new();
    if let Some(provider) = response_metadata.get("model_provider") {
        metadata.insert("provider".into(), provider.clone());
    }
    match (response_metadata.get("model_name"), model) {
        (Some(name), _) => {
            metadata.insert("model".into(), name.clone());
        }
        (None, Some(model)) => {
            metadata.insert("model".into(), model.into());
        }
        (None, None) => {}
    }
    if !metadata.is_empty() {
        start.insert("metadata".into(), Value::Object(metadata));
    }
    Value::Object(start)
}

/// Python `_build_message_finish`.
fn finish_event(
    usage: Option<&Usage>,
    response_metadata: &Map<String, Value>,
    additional_kwargs: &Map<String, Value>,
    has_tool_calls: bool,
    has_refusal: bool,
) -> Value {
    let mut finish = Map::new();
    finish.insert("event".into(), "message-finish".into());
    for key in FINISH_KEYS {
        if let Some(value) = response_metadata.get(key).filter(|value| truthy(value)) {
            finish.insert(key.into(), value.clone());
        }
    }
    if finish.contains_key("normalized_finish_reason") {
        if has_refusal {
            finish.insert("normalized_finish_reason".into(), "refusal".into());
        } else if has_tool_calls
            && finish.get("normalized_finish_reason").and_then(Value::as_str) == Some("stop")
        {
            finish.insert("normalized_finish_reason".into(), "tool_call".into());
        }
    }
    if let Some(usage) = usage {
        finish.insert("usage".into(), json(usage));
    }
    if !response_metadata.is_empty() {
        finish.insert("metadata".into(), Value::Object(response_metadata.clone()));
    }
    if !additional_kwargs.is_empty() {
        finish.insert("additional_kwargs".into(), Value::Object(additional_kwargs.clone()));
    }
    Value::Object(finish)
}

fn truthy(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false))
        && value.as_str() != Some("")
        && value.as_array().is_none_or(|items| !items.is_empty())
}

/// Turns the chunks of one model reply into protocol events, Python's
/// `chunks_to_events`: `message-start`, then per block
/// `content-block-start` and `content-block-delta`, and at the end a
/// `content-block-finish` per block and `message-finish`.
#[derive(Debug, Default)]
pub(crate) struct ChunkEvents {
    message_id: Option<String>,
    started: bool,
    /// Wire index and accumulated block, by the provider's index.
    blocks: BTreeMap<u32, (u32, Block)>,
    next_wire: u32,
    usage: Option<Usage>,
    response_metadata: Map<String, Value>,
    additional_kwargs: Map<String, Value>,
}

impl ChunkEvents {
    pub fn new(message_id: Option<String>) -> Self {
        Self { message_id, ..Self::default() }
    }

    /// The events of one more chunk.
    pub fn push(&mut self, chunk: &AiMessageChunk) -> Vec<Value> {
        let mut events = Vec::new();
        self.response_metadata.extend(chunk.response_metadata.clone());
        if !chunk.additional_kwargs.is_empty() {
            let mut merged = self.additional_kwargs.clone();
            if merge_dicts(&mut merged, chunk.additional_kwargs.clone()).is_ok() {
                self.additional_kwargs = merged;
            }
        }
        if !self.started {
            self.started = true;
            let id = self.message_id.as_deref().or(chunk.id.as_deref());
            events.push(start_event(id, &chunk.response_metadata, chunk.model.as_deref()));
        }
        for delta in &chunk.deltas {
            let Some((key, slice)) = Block::from_delta(delta) else { continue };
            let wire = match self.blocks.get_mut(&key) {
                Some((wire, block)) => {
                    block.merge(slice.clone());
                    *wire
                }
                None => {
                    let wire = self.next_wire;
                    self.next_wire += 1;
                    events.push(json!({
                        "event": "content-block-start",
                        "index": wire,
                        "content": slice.skeleton(),
                    }));
                    self.blocks.insert(key, (wire, slice.clone()));
                    wire
                }
            };
            if let Some(delta) = slice.delta() {
                events
                    .push(json!({ "event": "content-block-delta", "index": wire, "delta": delta }));
            }
        }
        if let Some(usage) = &chunk.usage {
            match &mut self.usage {
                Some(total) => total.accumulate(usage),
                None => self.usage = Some(usage.clone()),
            }
        }
        if let (Some(total), Some(decrease)) = (&mut self.usage, &chunk.usage_decrease) {
            total.decrease(decrease);
        }
        events
    }

    /// The closing events, if the reply started.
    pub fn finish(self) -> Vec<Value> {
        if !self.started {
            return Vec::new();
        }
        let mut blocks: Vec<&(u32, Block)> = self.blocks.values().collect();
        blocks.sort_by_key(|(wire, _)| *wire);
        let mut events: Vec<Value> = blocks
            .iter()
            .map(|(wire, block)| {
                json!({ "event": "content-block-finish", "index": wire, "content": block.finalize() })
            })
            .collect();
        events.push(finish_event(
            self.usage.as_ref(),
            &self.response_metadata,
            &self.additional_kwargs,
            blocks.iter().any(|(_, block)| block.is_tool_call()),
            blocks.iter().any(|(_, block)| block.is_refusal()),
        ));
        events
    }
}

/// Replays a whole message as protocol events, Python's
/// `message_to_events`: text and reasoning blocks get one delta with all
/// their text; other blocks only their finish.
pub(crate) fn message_to_events(message: &Message) -> Vec<Value> {
    let (id, blocks, usage, response_metadata, model, tool_calls) = match message {
        Message::Ai(ai) => {
            let AiMessage { id, content, usage, response_metadata, model, .. } = ai;
            let tool_calls = ai.tool_calls().next().is_some();
            (
                id.clone(),
                content.clone(),
                usage.clone(),
                response_metadata.clone(),
                model.clone(),
                tool_calls,
            )
        }
        other => {
            (other.id().map(str::to_owned), message_blocks(other), None, Map::new(), None, false)
        }
    };
    let mut events = vec![start_event(id.as_deref(), &response_metadata, model.as_deref())];
    let mut refusal = false;
    for (wire, block) in blocks.iter().enumerate() {
        let block = Block::from_block(block);
        refusal |= block.is_refusal();
        events.push(
            json!({ "event": "content-block-start", "index": wire, "content": block.skeleton() }),
        );
        if let Some(delta) = block.delta() {
            events.push(json!({ "event": "content-block-delta", "index": wire, "delta": delta }));
        }
        events.push(
            json!({ "event": "content-block-finish", "index": wire, "content": block.finalize() }),
        );
    }
    events.push(finish_event(usage.as_ref(), &response_metadata, &Map::new(), tool_calls, refusal));
    events
}

/// The content of a message that is not from a model, as blocks.
fn message_blocks(message: &Message) -> Vec<ContentBlock> {
    let text = message.text();
    if text.is_empty() {
        return Vec::new();
    }
    vec![ContentBlock::text(text)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(deltas: Vec<ContentDelta>) -> AiMessageChunk {
        AiMessageChunk { deltas, ..AiMessageChunk::default() }
    }

    #[test]
    fn chunks_become_a_message_lifecycle() {
        let mut events = ChunkEvents::new(Some("m1".into()));
        let mut all =
            events.push(&chunk(vec![ContentDelta::Text { index: 0, text: "Hel".into() }]));
        all.extend(events.push(&chunk(vec![
            ContentDelta::Text { index: 0, text: "lo".into() },
            ContentDelta::ToolCall {
                index: 1,
                id: Some("c1".into()),
                name: Some("search".into()),
                args: "{\"q\":".into(),
            },
        ])));
        all.extend(events.push(&chunk(vec![ContentDelta::ToolCall {
            index: 1,
            id: None,
            name: None,
            args: "1}".into(),
        }])));
        all.extend(events.finish());
        let kinds: Vec<&str> = all.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "message-start",
                "content-block-start",
                "content-block-delta",
                "content-block-delta",
                "content-block-start",
                "content-block-delta",
                "content-block-delta",
                "content-block-finish",
                "content-block-finish",
                "message-finish",
            ]
        );
        assert_eq!(all[0], json!({"event": "message-start", "role": "ai", "id": "m1"}));
        assert_eq!(all[1]["content"], json!({"type": "text", "text": ""}));
        assert_eq!(all[2]["delta"], json!({"type": "text-delta", "text": "Hel"}));
        assert_eq!(
            all[4]["content"],
            json!({"type": "tool_call_chunk", "id": "c1", "name": "search", "args": "", "index": 1})
        );
        assert_eq!(all[7]["content"], json!({"type": "text", "text": "Hello"}));
        assert_eq!(
            all[8]["content"],
            json!({"type": "tool_call", "id": "c1", "name": "search", "args": {"q": 1}})
        );
    }

    #[test]
    fn bad_arguments_make_an_invalid_tool_call() {
        let block = finalize_tool_call(&Some("c".into()), &None, "{oops");
        assert_eq!(block["type"], "invalid_tool_call");
        assert_eq!(block["args"], "{oops");
    }

    #[test]
    fn whole_messages_replay() {
        let events = message_to_events(&Message::ai("hi"));
        let kinds: Vec<&str> = events.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(
            kinds,
            [
                "message-start",
                "content-block-start",
                "content-block-delta",
                "content-block-finish",
                "message-finish"
            ]
        );
    }
}
