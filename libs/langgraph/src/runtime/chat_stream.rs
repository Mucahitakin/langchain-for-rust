//! One model reply of a v3 run as it streams, Python's
//! `langchain_core.language_models.chat_model_stream.ChatModelStream`.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::messages::{ContentBlock, Usage};
use langchain_core::{AiMessage, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::channel::{Pump, copy_error};

/// A slice of a tool call as the model writes it, Python's
/// `ToolCallChunk`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallChunk {
    /// Identifier of the call, once known.
    pub id: Option<String>,
    /// Tool name, once known.
    pub name: Option<String>,
    /// More argument text.
    pub args: String,
    /// The block of the reply it belongs to.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<Value>,
}

struct ProjectionState<D, F> {
    deltas: Vec<D>,
    last: Option<F>,
    done: bool,
    error: Option<Arc<Error>>,
}

/// Deltas of a reply that every reader sees from the start, and their
/// final value, Python's `SyncProjection`/`AsyncProjection`. Reading drives
/// the run.
pub struct DeltaProjection<D, F> {
    state: Arc<Mutex<ProjectionState<D, F>>>,
    pump: Arc<Mutex<Option<Pump>>>,
}

impl<D, F> Clone for DeltaProjection<D, F> {
    fn clone(&self) -> Self {
        Self { state: Arc::clone(&self.state), pump: Arc::clone(&self.pump) }
    }
}

impl<D, F> fmt::Debug for DeltaProjection<D, F> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("DeltaProjection")
            .field("deltas", &state.deltas.len())
            .field("done", &state.done)
            .finish()
    }
}

impl<D: Clone + Send + 'static, F: Clone + Send + 'static> DeltaProjection<D, F> {
    fn new(pump: Arc<Mutex<Option<Pump>>>) -> Self {
        let state = ProjectionState { deltas: Vec::new(), last: None, done: false, error: None };
        Self { state: Arc::new(Mutex::new(state)), pump }
    }

    fn lock(&self) -> MutexGuard<'_, ProjectionState<D, F>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn push(&self, delta: D) {
        self.lock().deltas.push(delta);
    }

    fn complete(&self, last: F) {
        let mut state = self.lock();
        state.last = Some(last);
        state.done = true;
    }

    fn fail(&self, error: &Error) {
        let mut state = self.lock();
        state.error = Some(Arc::new(copy_error(error)));
        state.done = true;
    }

    /// Whether the reply ended.
    pub fn is_done(&self) -> bool {
        self.lock().done
    }

    async fn more(&self) -> bool {
        let pump = self.pump.lock().unwrap_or_else(PoisonError::into_inner).clone();
        match pump {
            Some(pump) => pump().await,
            None => false,
        }
    }

    /// The deltas from the first, as they come.
    pub fn stream(&self) -> BoxStream<'static, Result<D>> {
        let projection = self.clone();
        stream::unfold(Some(0_usize), move |cursor| {
            let projection = projection.clone();
            async move {
                let cursor = cursor?;
                loop {
                    {
                        let state = projection.lock();
                        if let Some(delta) = state.deltas.get(cursor) {
                            return Some((Ok(delta.clone()), Some(cursor + 1)));
                        }
                        if let Some(error) = &state.error {
                            return Some((Err(copy_error(error)), None));
                        }
                        if state.done {
                            return None;
                        }
                    }
                    if !projection.more().await {
                        let state = projection.lock();
                        if state.deltas.len() <= cursor {
                            return state.error.as_deref().map(|e| (Err(copy_error(e)), None));
                        }
                    }
                }
            }
        })
        .boxed()
    }

    /// The final value, once the reply ended; `None` if the run ended
    /// first.
    pub async fn get(&self) -> Result<Option<F>> {
        while !self.is_done() {
            if !self.more().await {
                break;
            }
        }
        let state = self.lock();
        if let Some(error) = &state.error {
            return Err(copy_error(error));
        }
        Ok(state.last.clone())
    }
}

#[derive(Default)]
struct Reply {
    message_id: Option<String>,
    text: String,
    reasoning: String,
    text_per_block: BTreeMap<i64, String>,
    reasoning_per_block: BTreeMap<i64, String>,
    tool_call_chunks: BTreeMap<i64, Map<String, Value>>,
    quiet_tool_calls: HashSet<i64>,
    tool_calls: Vec<Value>,
    invalid_tool_calls: Vec<Value>,
    server_tool_call_chunks: BTreeMap<i64, Map<String, Value>>,
    blocks: BTreeMap<i64, Value>,
    usage: Option<Value>,
    start_metadata: Option<Map<String, Value>>,
    finish_metadata: Option<Map<String, Value>>,
    additional_kwargs: Option<Map<String, Value>>,
    finish_fields: Map<String, Value>,
    done: bool,
    error: Option<Arc<Error>>,
    output: Option<AiMessage>,
    events: Vec<Value>,
}

/// One model reply of a v3 run, built from its protocol events, Python's
/// `ChatModelStream`: its text, reasoning, and tool calls as they come, and
/// the whole message at the end.
#[derive(Clone)]
pub struct ChatModelStream {
    namespace: Vec<String>,
    node: Option<String>,
    reply: Arc<Mutex<Reply>>,
    text: DeltaProjection<String, String>,
    reasoning: DeltaProjection<String, String>,
    tool_calls: DeltaProjection<ToolCallChunk, Vec<Value>>,
    pump: Arc<Mutex<Option<Pump>>>,
}

impl fmt::Debug for ChatModelStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatModelStream")
            .field("node", &self.node)
            .field("message_id", &self.message_id())
            .field("done", &self.is_done())
            .finish()
    }
}

const FINISH_KEYS: [&str; 3] = ["finish_reason", "normalized_finish_reason", "finish_state"];

fn index_of(event: &Value) -> Option<i64> {
    event.get("index").and_then(Value::as_i64)
}

fn merge_into(
    store: &mut BTreeMap<i64, Map<String, Value>>,
    index: i64,
    fields: &Map<String, Value>,
) {
    let entry = store.entry(index).or_default();
    for (key, value) in fields {
        if key == "args"
            && let (Some(Value::String(held)), Value::String(more)) = (entry.get("args"), value)
        {
            let joined = format!("{held}{more}");
            entry.insert("args".into(), joined.into());
            continue;
        }
        if !value.is_null() {
            entry.insert(key.clone(), value.clone());
        }
    }
}

impl ChatModelStream {
    pub(crate) fn new(
        namespace: Vec<String>,
        node: Option<String>,
        message_id: Option<String>,
    ) -> Self {
        let pump = Arc::new(Mutex::new(None));
        Self {
            namespace,
            node,
            reply: Arc::new(Mutex::new(Reply { message_id, ..Reply::default() })),
            text: DeltaProjection::new(Arc::clone(&pump)),
            reasoning: DeltaProjection::new(Arc::clone(&pump)),
            tool_calls: DeltaProjection::new(Arc::clone(&pump)),
            pump,
        }
    }

    pub(crate) fn set_pump(&self, pump: Pump) {
        *self.pump.lock().unwrap_or_else(PoisonError::into_inner) = Some(pump);
    }

    fn lock(&self) -> MutexGuard<'_, Reply> {
        self.reply.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Where the reply comes from.
    pub fn namespace(&self) -> &[String] {
        &self.namespace
    }

    /// The node that called the model.
    pub fn node(&self) -> Option<&str> {
        self.node.as_deref()
    }

    /// Identifier of the message.
    pub fn message_id(&self) -> Option<String> {
        self.lock().message_id.clone()
    }

    /// Whether the reply ended.
    pub fn is_done(&self) -> bool {
        self.lock().done
    }

    /// The protocol events so far.
    pub fn events(&self) -> Vec<Value> {
        self.lock().events.clone()
    }

    /// The text as it comes; the final value is the whole text.
    pub fn text(&self) -> &DeltaProjection<String, String> {
        &self.text
    }

    /// The reasoning as it comes.
    pub fn reasoning(&self) -> &DeltaProjection<String, String> {
        &self.reasoning
    }

    /// Slices of tool calls as they come; the final value is the calls,
    /// Python's `tool_calls` projection.
    pub fn tool_calls(&self) -> &DeltaProjection<ToolCallChunk, Vec<Value>> {
        &self.tool_calls
    }

    /// Token counts, once the reply ended.
    pub fn usage(&self) -> Option<Value> {
        self.lock().usage.clone()
    }

    /// The whole message, once the reply ended, Python's `output`.
    pub async fn output(&self) -> Result<Option<AiMessage>> {
        loop {
            {
                let reply = self.lock();
                if let Some(error) = &reply.error {
                    return Err(copy_error(error));
                }
                if reply.done {
                    return Ok(reply.output.clone());
                }
            }
            let pump = self.pump.lock().unwrap_or_else(PoisonError::into_inner).clone();
            match pump {
                Some(pump) if pump().await => {}
                _ => return Ok(self.lock().output.clone()),
            }
        }
    }

    /// Takes in a protocol event, Python's `dispatch`.
    pub(crate) fn dispatch(&self, event: &Value) {
        self.lock().events.push(event.clone());
        match event.get("event").and_then(Value::as_str) {
            Some("message-start") => {
                let mut reply = self.lock();
                reply.start_metadata = event.get("metadata").and_then(Value::as_object).cloned();
                if let Some(id) =
                    event.get("id").and_then(Value::as_str).filter(|id| !id.is_empty())
                {
                    reply.message_id = Some(id.to_owned());
                }
            }
            Some("content-block-start") => self.block_start(event),
            Some("content-block-delta") => self.block_delta(event),
            Some("content-block-finish") => self.block_finish(event),
            Some("message-finish") => self.finish(event),
            Some("error") => {
                let message =
                    event.get("message").and_then(Value::as_str).unwrap_or("Unknown error");
                self.fail(&Error::Config(message.to_owned()));
            }
            _ => {}
        }
    }

    fn push_tool_call_chunk(&self, reply: &Reply, index: i64, args: &str, provider: Option<Value>) {
        if reply.quiet_tool_calls.contains(&index) {
            return;
        }
        let Some(chunk) = reply.tool_call_chunks.get(&index) else { return };
        self.tool_calls.push(ToolCallChunk {
            id: chunk.get("id").and_then(Value::as_str).map(str::to_owned),
            name: chunk.get("name").and_then(Value::as_str).map(str::to_owned),
            args: args.to_owned(),
            index: chunk.get("index").cloned().filter(|v| !v.is_null()).or(provider),
        });
    }

    fn block_start(&self, event: &Value) {
        let (Some(block), Some(index)) =
            (event.get("content").and_then(Value::as_object), index_of(event))
        else {
            return;
        };
        let mut reply = self.lock();
        match block.get("type").and_then(Value::as_str) {
            Some("tool_call_chunk") => {
                merge_into(&mut reply.tool_call_chunks, index, block);
                if let Some(args) =
                    block.get("args").and_then(Value::as_str).filter(|a| !a.is_empty())
                {
                    self.push_tool_call_chunk(&reply, index, args, None);
                }
            }
            Some("server_tool_call_chunk") => {
                merge_into(&mut reply.server_tool_call_chunks, index, block)
            }
            _ => {}
        }
    }

    fn block_delta(&self, event: &Value) {
        let Some(delta) = event.get("delta").and_then(Value::as_object) else { return };
        let index = index_of(event);
        let mut reply = self.lock();
        match delta.get("type").and_then(Value::as_str).unwrap_or_default() {
            "text-delta" => {
                let text = delta.get("text").and_then(Value::as_str).unwrap_or_default();
                if !text.is_empty() {
                    reply.text.push_str(text);
                    if let Some(index) = index {
                        reply.text_per_block.entry(index).or_default().push_str(text);
                    }
                    self.text.push(text.to_owned());
                }
            }
            "reasoning-delta" => {
                let text = delta.get("reasoning").and_then(Value::as_str).unwrap_or_default();
                if !text.is_empty() {
                    reply.reasoning.push_str(text);
                    if let Some(index) = index {
                        reply.reasoning_per_block.entry(index).or_default().push_str(text);
                    }
                    self.reasoning.push(text.to_owned());
                }
            }
            "tool-call-delta" => {
                let args = delta.get("args").and_then(Value::as_str).unwrap_or_default();
                let Some(index) = index.filter(|_| !args.is_empty()) else { return };
                let mut more = Map::new();
                more.insert("args".into(), args.into());
                if reply.tool_call_chunks.contains_key(&index) {
                    merge_into(&mut reply.tool_call_chunks, index, &more);
                    self.push_tool_call_chunk(&reply, index, args, None);
                } else if reply.server_tool_call_chunks.contains_key(&index) {
                    merge_into(&mut reply.server_tool_call_chunks, index, &more);
                }
            }
            "block-delta" => {
                let Some(fields) = delta.get("fields").and_then(Value::as_object) else { return };
                let index = index.unwrap_or(0);
                match fields.get("type").and_then(Value::as_str) {
                    Some("tool_call_chunk") => {
                        let held = reply
                            .tool_call_chunks
                            .get(&index)
                            .and_then(|chunk| chunk.get("args"))
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned();
                        let mut replaced =
                            reply.tool_call_chunks.remove(&index).unwrap_or_default();
                        for (key, value) in fields {
                            replaced.insert(key.clone(), value.clone());
                        }
                        reply.tool_call_chunks.insert(index, replaced);
                        if let Some(args) = fields.get("args").and_then(Value::as_str) {
                            if !args.starts_with(&held) {
                                reply.quiet_tool_calls.insert(index);
                            } else if args.len() > held.len() {
                                let tail = args[held.len()..].to_owned();
                                self.push_tool_call_chunk(&reply, index, &tail, None);
                            }
                        }
                    }
                    Some("server_tool_call_chunk") => {
                        let entry = reply.server_tool_call_chunks.entry(index).or_default();
                        for (key, value) in fields {
                            entry.insert(key.clone(), value.clone());
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn resolve_text(
        &self,
        reply: &mut Reply,
        index: Option<i64>,
        full: &str,
        reasoning: bool,
    ) -> String {
        let (acc, per_block, projection) = if reasoning {
            (&mut reply.reasoning, &mut reply.reasoning_per_block, &self.reasoning)
        } else {
            (&mut reply.text, &mut reply.text_per_block, &self.text)
        };
        let Some(index) = index else {
            if !full.is_empty() && full != acc.as_str() {
                *acc = full.to_owned();
            }
            return acc.clone();
        };
        let existing = per_block.get(&index).cloned().unwrap_or_default();
        if !full.is_empty() && full != existing {
            if existing.is_empty() {
                acc.push_str(full);
                projection.push(full.to_owned());
            } else if let Some(tail) = full.strip_prefix(existing.as_str()) {
                acc.push_str(tail);
                projection.push(tail.to_owned());
            }
            per_block.insert(index, full.to_owned());
        }
        per_block.get(&index).cloned().unwrap_or_default()
    }

    fn block_finish(&self, event: &Value) {
        let Some(block) = event.get("content").and_then(Value::as_object) else { return };
        let index = index_of(event);
        let mut reply = self.lock();
        let kind = block.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
        let finalized = match kind.as_str() {
            "text" => {
                let full = block.get("text").and_then(Value::as_str).unwrap_or_default().to_owned();
                let text = self.resolve_text(&mut reply, index, &full, false);
                let mut finalized = block.clone();
                finalized.insert("type".into(), "text".into());
                finalized.insert("text".into(), text.into());
                Some(finalized)
            }
            "reasoning" => {
                let full =
                    block.get("reasoning").and_then(Value::as_str).unwrap_or_default().to_owned();
                let text = self.resolve_text(&mut reply, index, &full, true);
                let mut finalized = block.clone();
                finalized.insert("type".into(), "reasoning".into());
                if !text.is_empty() {
                    finalized.insert("reasoning".into(), text.into());
                }
                Some(finalized)
            }
            "tool_call" => {
                let mut call: Map<String, Value> = block
                    .iter()
                    .filter(|(k, _)| *k != "index")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                call.insert("type".into(), "tool_call".into());
                call.entry("id").or_insert_with(|| "".into());
                call.entry("name").or_insert_with(|| "".into());
                call.entry("args").or_insert_with(|| Value::Object(Map::new()));
                reply.tool_calls.push(Value::Object(call.clone()));
                if let Some(index) = index {
                    reply.tool_call_chunks.remove(&index);
                }
                Some(call)
            }
            "invalid_tool_call" => {
                let call: Map<String, Value> = block
                    .iter()
                    .filter(|(k, _)| *k != "index")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                reply.invalid_tool_calls.push(Value::Object(call.clone()));
                if let Some(index) = index {
                    reply.tool_call_chunks.remove(&index);
                    reply.server_tool_call_chunks.remove(&index);
                }
                Some(call)
            }
            "server_tool_call" | "server_tool_result" | "image" | "audio" | "video" | "file"
            | "non_standard" => {
                if kind == "server_tool_call"
                    && let Some(index) = index
                {
                    reply.server_tool_call_chunks.remove(&index);
                }
                Some(block.clone())
            }
            _ => None,
        };
        if let (Some(mut finalized), Some(index)) = (finalized, index) {
            if kind != "tool_call" && kind != "invalid_tool_call" {
                finalized.entry("index").or_insert_with(|| index.into());
            }
            reply.blocks.insert(index, Value::Object(finalized));
        }
    }

    fn finish(&self, event: &Value) {
        let mut reply = self.lock();
        reply.done = true;
        reply.usage = event.get("usage").cloned().filter(|u| !u.is_null());
        reply.finish_metadata = event.get("metadata").and_then(Value::as_object).cloned();
        reply.additional_kwargs =
            event.get("additional_kwargs").and_then(Value::as_object).cloned();
        reply.finish_fields = FINISH_KEYS
            .iter()
            .filter_map(|key| {
                event.get(*key).filter(|v| !v.is_null()).map(|v| ((*key).to_owned(), v.clone()))
            })
            .collect();
        // Python `_sweep_chunk_store`: chunks that never got a finish.
        let chunks = std::mem::take(&mut reply.tool_call_chunks);
        for (index, chunk) in chunks {
            let id = chunk.get("id").and_then(Value::as_str).map(str::to_owned);
            let name = chunk.get("name").and_then(Value::as_str).map(str::to_owned);
            let args = chunk.get("args").and_then(Value::as_str).unwrap_or_default();
            let block = super::bridge::finalize_tool_call(&id, &name, args);
            if block["type"] == "tool_call" {
                reply.tool_calls.push(block.clone());
            } else {
                reply.invalid_tool_calls.push(block.clone());
            }
            reply.blocks.entry(index).or_insert(block);
        }
        let servers = std::mem::take(&mut reply.server_tool_call_chunks);
        for (index, chunk) in servers {
            let mut block = chunk.clone();
            block.insert("type".into(), "server_tool_call".into());
            if let Some(Value::String(args)) = chunk.get("args") {
                let raw = if args.is_empty() { "{}" } else { args.as_str() };
                match serde_json::from_str::<Value>(raw) {
                    Ok(parsed) => {
                        block.insert("args".into(), parsed);
                    }
                    Err(_) => {
                        let mut invalid = chunk.clone();
                        invalid.insert("type".into(), "invalid_tool_call".into());
                        invalid.insert(
                            "error".into(),
                            "Failed to parse tool call arguments as JSON".into(),
                        );
                        reply.invalid_tool_calls.push(Value::Object(invalid.clone()));
                        reply.blocks.entry(index).or_insert(Value::Object(invalid));
                        continue;
                    }
                }
            }
            reply.blocks.entry(index).or_insert(Value::Object(block));
        }
        let text = if reply.text_per_block.is_empty() {
            reply.text.clone()
        } else {
            reply.text_per_block.values().cloned().collect()
        };
        let reasoning = if reply.reasoning_per_block.is_empty() {
            reply.reasoning.clone()
        } else {
            reply.reasoning_per_block.values().cloned().collect()
        };
        self.text.complete(text);
        self.reasoning.complete(reasoning);
        self.tool_calls.complete(reply.tool_calls.clone());
        reply.output = Some(assemble(&reply));
    }

    /// Fails the reply, Python's `fail`.
    pub(crate) fn fail(&self, error: &Error) {
        let mut reply = self.lock();
        reply.done = true;
        reply.error = Some(Arc::new(copy_error(error)));
        self.text.fail(error);
        self.reasoning.fail(error);
        self.tool_calls.fail(error);
    }
}

/// Python `_assemble_message`.
fn assemble(reply: &Reply) -> AiMessage {
    let content: Vec<ContentBlock> = if reply.blocks.is_empty() {
        if reply.text.is_empty() {
            Vec::new()
        } else {
            vec![ContentBlock::text(reply.text.clone())]
        }
    } else {
        reply
            .blocks
            .values()
            .map(|block| {
                serde_json::from_value(block.clone())
                    .unwrap_or_else(|_| ContentBlock::text(super::bridge::block_text(block)))
            })
            .collect()
    };
    let mut response_metadata = Map::new();
    if let Some(start) = &reply.start_metadata {
        if let Some(provider) = start.get("provider") {
            response_metadata.insert("model_provider".into(), provider.clone());
        }
        if let Some(model) = start.get("model") {
            response_metadata.insert("model_name".into(), model.clone());
        }
    }
    if let Some(finish) = &reply.finish_metadata {
        response_metadata.extend(finish.clone());
    }
    response_metadata.extend(reply.finish_fields.clone());
    response_metadata.insert("output_version".into(), "v1".into());
    let usage: Option<Usage> =
        reply.usage.clone().and_then(|usage| serde_json::from_value(usage).ok());
    AiMessage {
        content,
        id: reply.message_id.clone(),
        usage,
        additional_kwargs: reply.additional_kwargs.clone().unwrap_or_default(),
        response_metadata,
        ..AiMessage::default()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use serde_json::json;

    #[tokio::test]
    async fn a_reply_builds_from_its_events() {
        let stream = ChatModelStream::new(Vec::new(), Some("agent".into()), None);
        for event in [
            json!({"event": "message-start", "role": "ai", "id": "m1"}),
            json!({"event": "content-block-start", "index": 0, "content": {"type": "text", "text": ""}}),
            json!({"event": "content-block-delta", "index": 0, "delta": {"type": "text-delta", "text": "Hi"}}),
            json!({"event": "content-block-start", "index": 1, "content": {"type": "tool_call_chunk", "id": "c", "name": "t", "args": "", "index": 1}}),
            json!({"event": "content-block-delta", "index": 1, "delta": {"type": "tool-call-delta", "args": "{}"}}),
            json!({"event": "content-block-finish", "index": 0, "content": {"type": "text", "text": "Hi"}}),
            json!({"event": "content-block-finish", "index": 1, "content": {"type": "tool_call", "id": "c", "name": "t", "args": {}}}),
            json!({"event": "message-finish", "finish_reason": "tool_use"}),
        ] {
            stream.dispatch(&event);
        }
        assert_eq!(stream.text().get().await.unwrap().unwrap(), "Hi");
        let deltas: Vec<String> = stream.text().stream().map(|d| d.unwrap()).collect().await;
        assert_eq!(deltas, ["Hi"]);
        let chunks: Vec<ToolCallChunk> =
            stream.tool_calls().stream().map(|d| d.unwrap()).collect().await;
        assert_eq!(chunks[0].args, "{}");
        assert_eq!(chunks[0].id.as_deref(), Some("c"));
        let output = stream.output().await.unwrap().unwrap();
        assert_eq!(output.id.as_deref(), Some("m1"));
        assert_eq!(output.text(), "Hi");
        assert_eq!(output.tool_calls().count(), 1);
        assert_eq!(output.response_metadata["finish_reason"], "tool_use");
        assert_eq!(output.response_metadata["output_version"], "v1");
    }
}
