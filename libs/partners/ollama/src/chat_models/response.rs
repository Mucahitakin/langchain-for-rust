//! Responses. A stream is a series of the same objects, one per line.

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::utils::uuid4;
use langchain_core::{AiMessage, ContentBlock, Error, Result, StopReason, ToolCall, Usage};
use langchain_http::{ChunkDecoder, stream_error};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::PROVIDER;

#[derive(Deserialize)]
pub(super) struct WireResponse {
    model: Option<String>,
    #[serde(default)]
    message: Reply,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    prompt_eval_count: Option<u64>,
    eval_count: Option<u64>,
    error: Option<String>,
    /// Timings and other fields LangChain puts in `response_metadata`.
    #[serde(flatten)]
    rest: Map<String, Value>,
}

#[derive(Default, Deserialize)]
struct Reply {
    #[serde(default)]
    content: String,
    /// Reasoning of thinking models (with `think`).
    #[serde(default)]
    thinking: String,
    tool_calls: Option<Vec<Call>>,
}

#[derive(Deserialize)]
struct Call {
    function: Function,
}

#[derive(Deserialize)]
struct Function {
    name: String,
    #[serde(default)]
    arguments: Value,
}

/// Python's type name of a JSON value, for `json.loads`'s `TypeError`.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `_parse_json_string`: `json.loads`, then `ast.literal_eval`.
fn parse_json_string(text: &str) -> Option<Value> {
    serde_json::from_str(text).ok().or_else(|| super::literal::literal_eval(text))
}

impl Call {
    /// LangChain's `_get_tool_calls_from_response`: a new `uuid4` id (the
    /// server's is not read) and the arguments of
    /// `_parse_arguments_from_tool_call`.
    fn into_block(self) -> Result<ContentBlock> {
        let Function { name, arguments } = self.function;
        let args = match arguments {
            Value::Object(fields) => {
                let mut parsed = Map::new();
                for (key, value) in fields {
                    // A `functionName` that echoes the function name is
                    // metadata, not an argument.
                    if key == "functionName" && value.as_str() == Some(name.as_str()) {
                        continue;
                    }
                    // A string that holds a dict or list is decoded (Ollama
                    // sometimes nests JSON in strings).
                    let value = match &value {
                        Value::String(text) => match parse_json_string(text) {
                            Some(nested @ (Value::Object(_) | Value::Array(_))) => nested,
                            _ => value,
                        },
                        _ => value,
                    };
                    parsed.insert(key, value);
                }
                Value::Object(parsed)
            }
            Value::String(text) => parse_json_string(&text).ok_or_else(|| {
                Error::Parse(format!(
                    "Function {name} arguments:\n\n{text}\n\nare not valid JSON or a Python \
                     literal. Received error: {}",
                    super::literal::literal_error(&text)
                ))
            })?,
            other => {
                return Err(Error::Parse(format!(
                    "Function {name} arguments:\n\n{}\n\nare not a string or a dictionary. \
                     Received TypeError the JSON object must be str, bytes or bytearray, not {}",
                    python_repr(&other),
                    python_type(&other)
                )));
            }
        };
        // `... or {}`: a falsy value becomes an empty dict.
        let args = if is_truthy(&args) { args } else { Value::Object(Map::new()) };
        Ok(ContentBlock::ToolCall(ToolCall { extras: Default::default(), id: uuid4(), name, args }))
    }
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// How Python prints a non-string argument value in the error.
fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        other => other.to_string(),
    }
}

impl WireResponse {
    fn check(&mut self) -> Result<()> {
        match self.error.take() {
            Some(message) => Err(stream_error(PROVIDER, message, false)),
            None => Ok(()),
        }
    }

    fn stop_reason(&mut self) -> Option<StopReason> {
        self.done_reason.take().map(|reason| match reason.as_str() {
            "stop" => StopReason::EndTurn,
            "length" => StopReason::MaxTokens,
            _ => StopReason::Other(reason),
        })
    }

    fn usage(&self) -> Option<Usage> {
        self.done
            .then(|| Usage::new(self.prompt_eval_count.unwrap_or(0), self.eval_count.unwrap_or(0)))
    }

    /// LangChain's `response_metadata`: `model_provider`, and once the reply
    /// is done the final response without its message (timings, counts,
    /// `done_reason`) with `model_name`.
    fn metadata(&self, done_reason: Option<&str>) -> Map<String, Value> {
        let mut metadata = Map::new();
        metadata.insert("model_provider".into(), PROVIDER.into());
        if !self.done {
            return metadata;
        }
        metadata.extend(self.rest.clone());
        if let Some(model) = &self.model {
            metadata.insert("model".into(), model.clone().into());
            metadata.insert("model_name".into(), model.clone().into());
        }
        metadata.insert("done".into(), true.into());
        if let Some(reason) = done_reason {
            metadata.insert("done_reason".into(), reason.into());
        }
        for (key, count) in
            [("prompt_eval_count", self.prompt_eval_count), ("eval_count", self.eval_count)]
        {
            if let Some(count) = count {
                metadata.insert(key.into(), count.into());
            }
        }
        metadata
    }

    /// The reply as a message. The model's thinking is kept only with
    /// `reasoning` on, as LangChain keeps `reasoning_content` only then.
    pub fn into_message(mut self, reasoning: bool) -> Result<AiMessage> {
        self.check()?;
        let metadata = self.metadata(self.done_reason.clone().as_deref());
        let (stop_reason, usage) = (self.stop_reason(), self.usage());
        let mut content = Vec::new();
        if reasoning && !self.message.thinking.is_empty() {
            content.push(ContentBlock::reasoning(std::mem::take(&mut self.message.thinking)));
        }
        if !self.message.content.is_empty() {
            content.push(ContentBlock::text(self.message.content));
        }
        for call in self.message.tool_calls.into_iter().flatten() {
            content.push(call.into_block()?);
        }
        Ok(AiMessage {
            content,
            model: self.model,
            stop_reason,
            usage,
            response_metadata: metadata,
            ..AiMessage::default()
        })
    }
}

/// Reasoning, when the model thinks, is block 0, text block 1, and tool
/// calls, which arrive whole, follow in order.
#[derive(Default)]
pub(super) struct Decoder {
    tool_calls: u32,
    done: bool,
    /// Whether thinking is kept, LangChain's truthy `reasoning`.
    pub reasoning: bool,
}

const REASONING_INDEX: u32 = 0;
const TEXT_INDEX: u32 = 1;

impl ChunkDecoder for Decoder {
    type Event = bytes::Bytes;

    fn decode(&mut self, line: Self::Event) -> Result<Option<AiMessageChunk>> {
        if line.is_empty() {
            return Ok(None);
        }
        let mut wire: WireResponse = serde_json::from_slice(&line)
            .map_err(|e| Error::Parse(format!("unexpected ollama stream line: {e}")))?;
        wire.check()?;
        // `_iterate_over_stream` skips a response that only says the model
        // was loaded.
        if wire.done
            && wire.done_reason.as_deref() == Some("load")
            && wire.message.content.trim().is_empty()
        {
            tracing::warn!(
                "Ollama returned empty response with done_reason='load'.This typically \
                 indicates the model was loaded but no content was generated. Skipping this \
                 response."
            );
            return Ok(None);
        }
        self.done = wire.done;
        let mut metadata = wire.metadata(wire.done_reason.clone().as_deref());
        // LangChain's `generation_info` of a chunk before the last: its logprobs.
        if !wire.done
            && let Some(logprobs) = wire.rest.get("logprobs").filter(|l| !l.is_null())
        {
            metadata.insert("logprobs".into(), logprobs.clone());
        }
        let (stop_reason, usage) = (wire.stop_reason(), wire.usage());
        let mut deltas = Vec::new();
        if self.reasoning && !wire.message.thinking.is_empty() {
            deltas.push(ContentDelta::Reasoning {
                index: REASONING_INDEX,
                reasoning: wire.message.thinking,
                extras: Map::new(),
            });
        }
        if !wire.message.content.is_empty() {
            deltas.push(ContentDelta::Text { index: TEXT_INDEX, text: wire.message.content });
        }
        for call in wire.message.tool_calls.into_iter().flatten() {
            self.tool_calls += 1;
            let index = TEXT_INDEX + self.tool_calls;
            deltas.push(ContentDelta::Block { index, block: call.into_block()? });
        }
        let useful = !deltas.is_empty() || wire.done || metadata.contains_key("logprobs");
        Ok(useful.then_some(AiMessageChunk {
            deltas,
            model: wire.model,
            stop_reason,
            usage,
            response_metadata: metadata,
            ..AiMessageChunk::default()
        }))
    }

    fn is_done(&self) -> bool {
        self.done
    }

    /// Always: LangChain aggregates whatever arrived, a stream cut off
    /// before its `done` line included.
    fn may_end(&self) -> bool {
        true
    }
}
