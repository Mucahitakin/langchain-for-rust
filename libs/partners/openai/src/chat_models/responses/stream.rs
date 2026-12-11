//! Streamed responses: LangChain's `_convert_responses_chunk_to_generation_chunk`
//! followed by langchain-core's `_convert_to_v1_from_responses` of each chunk.

use std::collections::HashMap;

use langchain_core::messages::{AiMessageChunk, ChunkPosition, ContentDelta};
use langchain_core::{ContentBlock, Error, Result};
use langchain_http::{ChunkDecoder, SseEvent, stream_error};
use serde_json::{Map, Value, json};

use super::output::{
    TRANSIENT_ERROR_CODES, annotation_to_lc, error_text, into_indexed_block, message, record_call,
    strip_nulls, to_v1,
};

/// Built-in tool items sent whole when they are done.
const DONE_ITEM_TYPES: &[&str] = &[
    "compaction",
    "web_search_call",
    "file_search_call",
    "computer_call",
    "code_interpreter_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "image_generation_call",
    "tool_search_call",
    "tool_search_output",
    "apply_patch_call",
    "apply_patch_call_output",
];

/// A tool call chunk: index in the content, and the parts it carries.
struct CallChunk {
    index: i64,
    id: Option<String>,
    name: Option<String>,
    args: String,
}

/// LangChain's streaming state (`current_index`, `current_output_index`,
/// `current_sub_index` and the maps kept per item), and where each v1
/// block goes in the joined message.
pub(crate) struct Decoder {
    provider: &'static str,
    /// Whether a structured output schema asks for `parsed`.
    parse_json: bool,
    current_index: i64,
    current_output_index: i64,
    current_sub_index: i64,
    item_output_indices: HashMap<String, i64>,
    function_call_arguments: HashMap<String, String>,
    function_call_indices: HashMap<String, i64>,
    /// Block position of each v1 `index`, in order of first appearance.
    slots: HashMap<String, u32>,
    next_slot: u32,
    done: bool,
}

impl Decoder {
    pub fn new(provider: &'static str, parse_json: bool) -> Self {
        Self {
            provider,
            parse_json,
            current_index: -1,
            current_output_index: -1,
            current_sub_index: -1,
            item_output_indices: HashMap::new(),
            function_call_arguments: HashMap::new(),
            function_call_indices: HashMap::new(),
            slots: HashMap::new(),
            next_slot: 0,
            done: false,
        }
    }

    /// `_advance`.
    fn advance(&mut self, item_id: Option<&str>, output_index: i64, sub_index: Option<i64>) {
        let output_index = item_id
            .and_then(|id| self.item_output_indices.get(id).copied())
            .unwrap_or(output_index);
        match sub_index {
            None => {
                if self.current_output_index != output_index {
                    self.current_index += 1;
                }
            }
            Some(sub_index) => {
                if self.current_output_index != output_index || self.current_sub_index != sub_index
                {
                    self.current_index += 1;
                }
                self.current_sub_index = sub_index;
            }
        }
        self.current_output_index = output_index;
    }

    /// The block position of a v1 index; blocks without one get their own.
    fn slot(&mut self, key: Option<&Value>) -> u32 {
        let fresh = |next: &mut u32| {
            let slot = *next;
            *next = next.saturating_add(1);
            slot
        };
        match key {
            Some(key) => {
                let key = match key {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if let Some(slot) = self.slots.get(&key) {
                    return *slot;
                }
                let slot = fresh(&mut self.next_slot);
                self.slots.insert(key, slot);
                slot
            }
            None => fresh(&mut self.next_slot),
        }
    }

    /// `_remaining_function_call_arguments`.
    fn remaining_arguments(&mut self, item_id: &str, arguments: &str) -> String {
        let streamed = self.function_call_arguments.get(item_id).cloned().unwrap_or_default();
        if !arguments.starts_with(&streamed) {
            return String::new();
        }
        self.function_call_arguments.insert(item_id.to_owned(), arguments.to_owned());
        arguments[streamed.len()..].to_owned()
    }

    /// `_function_call_index`.
    fn function_call_index(&mut self, item_id: &str, output_index: i64) -> i64 {
        if let Some(index) = self.function_call_indices.get(item_id) {
            return *index;
        }
        self.advance(Some(item_id), output_index, None);
        self.current_index
    }
}

fn int(value: Option<&Value>) -> i64 {
    value.and_then(Value::as_i64).unwrap_or(0)
}

fn text(value: Option<&Value>) -> String {
    value.and_then(Value::as_str).unwrap_or_default().to_owned()
}

impl ChunkDecoder for Decoder {
    type Event = SseEvent;

    #[allow(clippy::too_many_lines)]
    fn decode(&mut self, event: SseEvent) -> Result<Option<AiMessageChunk>> {
        let provider = self.provider;
        if event.data.trim().is_empty() || event.data == "[DONE]" {
            return Ok(None);
        }
        let data: Value = serde_json::from_str(&event.data)
            .map_err(|e| Error::Parse(format!("unexpected {provider} stream event: {e}")))?;
        let kind = text(data.get("type"));
        let item = data.get("item").cloned().map(strip_nulls);
        let item_kind = item.as_ref().map(|i| text(i.get("type"))).unwrap_or_default();
        let item_id = item
            .as_ref()
            .and_then(|i| i.get("id"))
            .or_else(|| data.get("item_id"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let output_index = data.get("output_index").and_then(Value::as_i64);
        if let (Some(id), Some(index)) = (&item_id, output_index) {
            self.item_output_indices.entry(id.clone()).or_insert(index);
        }
        let output_index = output_index.unwrap_or(0);
        let item_id = item_id.as_deref();

        let mut content: Vec<Value> = Vec::new();
        let mut calls: Vec<CallChunk> = Vec::new();
        let mut call_extras: Vec<(i64, Map<String, Value>)> = Vec::new();
        let mut chunk = AiMessageChunk::default();
        let mut last = false;
        match kind.as_str() {
            "response.output_text.delta" => {
                self.advance(item_id, output_index, Some(int(data.get("content_index"))));
                content.push(json!({"type": "text", "text": data.get("delta"),
                                    "index": self.current_index}));
            }
            "response.output_text.annotation.added" => {
                self.advance(item_id, output_index, Some(int(data.get("content_index"))));
                let annotation = data.get("annotation").cloned().map(strip_nulls);
                content.push(json!({"type": "text",
                    "annotations": [annotation_to_lc(annotation.unwrap_or(Value::Null))],
                    "index": self.current_index}));
            }
            "response.output_text.done" => {
                self.advance(item_id, output_index, Some(int(data.get("content_index"))));
                content.push(json!({"type": "text", "text": "", "id": data.get("item_id"),
                                    "index": self.current_index}));
            }
            "response.created" => {
                let id = data.get("response").and_then(|r| r.get("id")).and_then(Value::as_str);
                if let Some(id) = id {
                    chunk.id = Some(id.to_owned());
                    chunk.response_metadata.insert("id".into(), id.into());
                }
            }
            "response.failed" => {
                self.done = true;
                let response = data.get("response").cloned().unwrap_or(Value::Null);
                let error = response.get("error").filter(|e| !e.is_null());
                let message = match error {
                    Some(error) => error_text(error),
                    None => format!("Response {} failed.", text(response.get("id"))),
                };
                let code = error.and_then(|e| e.get("code")).and_then(Value::as_str);
                let transient = code.is_some_and(|c| TRANSIENT_ERROR_CODES.contains(&c));
                return Err(stream_error(provider, message, transient));
            }
            "error" => {
                self.done = true;
                let code = data.get("code").and_then(Value::as_str).filter(|c| !c.is_empty());
                let message = text(data.get("message"));
                let message = match code {
                    Some(code) => format!("{code}: {message}"),
                    None => message,
                };
                let transient = code.is_some_and(|c| TRANSIENT_ERROR_CODES.contains(&c));
                return Err(stream_error(provider, message, transient));
            }
            "response.completed" | "response.incomplete" => {
                self.done = true;
                last = true;
                let response = data.get("response").cloned().unwrap_or(Value::Null);
                let output = response.get("output").and_then(Value::as_array).cloned();
                for output_item in output.into_iter().flatten() {
                    let id = text(output_item.get("id"));
                    if text(output_item.get("type")) == "function_call"
                        && let Some(index) = self.function_call_indices.get(&id).copied()
                    {
                        let arguments = text(output_item.get("arguments"));
                        let remaining = self.remaining_arguments(&id, &arguments);
                        if !remaining.is_empty() {
                            calls.push(CallChunk { index, id: None, name: None, args: remaining });
                        }
                    }
                }
                let reply = message(response, provider, self.parse_json)?;
                if let Some(parsed) = reply.additional_kwargs.get("parsed") {
                    chunk.additional_kwargs.insert("parsed".into(), parsed.clone());
                }
                chunk.usage = reply.usage;
                chunk.model = reply.model;
                chunk.stop_reason = reply.stop_reason;
                chunk.response_metadata =
                    reply.response_metadata.into_iter().filter(|(k, _)| k != "id").collect();
                chunk.chunk_position = Some(ChunkPosition::Last);
            }
            "response.output_item.added" if item_kind == "message" => {
                if let Some(phase) = item.as_ref().and_then(|i| i.get("phase")) {
                    self.advance(item_id, output_index, Some(0));
                    content.push(json!({"type": "text", "text": "", "phase": phase,
                                        "index": self.current_index}));
                }
            }
            "response.output_item.added" if item_kind == "function_call" => {
                let Some(Value::Object(item)) = item else { return Ok(None) };
                self.advance(item_id, output_index, None);
                let id = text(item.get("id"));
                let arguments = text(item.get("arguments"));
                self.function_call_arguments.insert(id.clone(), arguments.clone());
                self.function_call_indices.insert(id, self.current_index);
                calls.push(CallChunk {
                    index: self.current_index,
                    id: item.get("call_id").and_then(Value::as_str).map(str::to_owned),
                    name: item.get("name").and_then(Value::as_str).map(str::to_owned),
                    args: arguments,
                });
                record_call(&mut chunk.additional_kwargs, &item);
                // The v1 tool call's `extras`: the item id and, as LangChain
                // streams them, `namespace` and `async`.
                call_extras.push((
                    self.current_index,
                    super::output::call_extras(&item, &["namespace", "async"]),
                ));
            }
            "response.output_item.done"
                if item_kind == "function_call"
                    && item_id.is_some_and(|id| self.function_call_indices.contains_key(id)) =>
            {
                let id = item_id.unwrap_or_default().to_owned();
                let index = self.function_call_indices.get(&id).copied().unwrap_or_default();
                let arguments = item.as_ref().map(|i| text(i.get("arguments"))).unwrap_or_default();
                let remaining = self.remaining_arguments(&id, &arguments);
                if remaining.is_empty() {
                    return Ok(None);
                }
                calls.push(CallChunk { index, id: None, name: None, args: remaining });
            }
            "response.output_item.done" if DONE_ITEM_TYPES.contains(&item_kind.as_str()) => {
                self.advance(item_id, output_index, None);
                let mut item = item.unwrap_or(Value::Null);
                item["index"] = self.current_index.into();
                content.push(item);
            }
            "response.output_item.done" if item_kind == "custom_tool_call" => {
                self.advance(item_id, output_index, None);
                let mut item = item.unwrap_or(Value::Null);
                let input = item.get("input").cloned().unwrap_or_else(|| "".into());
                let args = crate::pyjson::dumps(&json!({"__arg1": input}), crate::pyjson::DEFAULT)?;
                calls.push(CallChunk {
                    index: self.current_index,
                    id: item.get("call_id").and_then(Value::as_str).map(str::to_owned),
                    name: item.get("name").and_then(Value::as_str).map(str::to_owned),
                    args,
                });
                item["index"] = self.current_index.into();
                content.push(item);
            }
            "response.function_call_arguments.delta" => {
                let id = item_id.unwrap_or_default().to_owned();
                let index = self.function_call_index(&id, output_index);
                let delta = text(data.get("delta"));
                self.function_call_arguments.entry(id).or_default().push_str(&delta);
                calls.push(CallChunk { index, id: None, name: None, args: delta });
            }
            "response.function_call_arguments.done" => {
                let id = item_id.unwrap_or_default().to_owned();
                let index = self.function_call_index(&id, output_index);
                let remaining = self.remaining_arguments(&id, &text(data.get("arguments")));
                if remaining.is_empty() {
                    return Ok(None);
                }
                calls.push(CallChunk { index, id: None, name: None, args: remaining });
            }
            "response.refusal.done" => {
                content.push(json!({"type": "refusal", "refusal": data.get("refusal")}));
            }
            "response.output_item.added" if item_kind == "reasoning" => {
                self.advance(item_id, output_index, None);
                self.current_sub_index = 0;
                let mut reasoning = item.unwrap_or(Value::Null);
                if let Value::Object(object) = &mut reasoning {
                    // Complete only on the `done` event.
                    object.remove("encrypted_content");
                }
                reasoning["index"] = self.current_index.into();
                content.push(reasoning);
            }
            "response.output_item.done"
                if item_kind == "reasoning"
                    && item
                        .as_ref()
                        .and_then(|i| i.get("encrypted_content"))
                        .is_some_and(|e| e.as_str().is_some_and(|e| !e.is_empty())) =>
            {
                self.advance(item_id, output_index, None);
                let encrypted = item.as_ref().and_then(|i| i.get("encrypted_content")).cloned();
                content.push(json!({"type": "reasoning", "id": item_id, "summary": [],
                    "encrypted_content": encrypted, "index": self.current_index}));
            }
            "response.reasoning_summary_part.added" => {
                self.advance(item_id, output_index, None);
                content.push(json!({
                    "summary": [{"index": data.get("summary_index"), "type": "summary_text",
                                 "text": ""}],
                    "index": self.current_index, "type": "reasoning", "id": data.get("item_id"),
                }));
            }
            "response.reasoning_summary_text.delta" => {
                self.advance(item_id, output_index, None);
                content.push(json!({
                    "summary": [{"index": data.get("summary_index"), "type": "summary_text",
                                 "text": data.get("delta")}],
                    "index": self.current_index, "type": "reasoning",
                }));
            }
            _ => return Ok(None),
        }

        // The v1 blocks of the chunk.
        for block in content {
            for v1 in to_v1(strip_nulls(block)) {
                let slot = self.slot(v1.get("index"));
                chunk
                    .deltas
                    .push(ContentDelta::Block { index: slot, block: into_indexed_block(v1) });
            }
        }
        for call in calls {
            let slot = self.slot(Some(&Value::String(format!("lc_tc_{}", call.index))));
            chunk.deltas.push(ContentDelta::ToolCall {
                index: slot,
                id: call.id,
                name: call.name,
                args: call.args,
            });
        }
        for (index, extras) in call_extras {
            let slot = self.slot(Some(&Value::String(format!("lc_tc_{index}"))));
            let block = ContentBlock::ToolCall(langchain_core::ToolCall {
                extras,
                ..langchain_core::ToolCall::default()
            });
            chunk.deltas.push(ContentDelta::Block { index: slot, block });
        }
        chunk.response_metadata.insert("model_provider".into(), provider.into());
        let useful = last
            || chunk.id.is_some()
            || !chunk.deltas.is_empty()
            || !chunk.additional_kwargs.is_empty();
        Ok(useful.then_some(chunk))
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
