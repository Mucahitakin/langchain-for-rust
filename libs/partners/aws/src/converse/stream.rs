//! ConverseStream events to chunks: `_stream` and `_parse_stream_event`.

use langchain_core::messages::{AiMessageChunk, ContentDelta};
use langchain_core::{Error, Result};
use langchain_http::ChunkDecoder;
use serde_json::{Map, Value, json};

use super::response::{
    bedrock_to_lc, block_to_v1, finish_reason_fields, into_block, stop_reason, thinking_tokens,
    usage,
};
use crate::PROVIDER;
use crate::eventstream::Message;
use crate::util::str_of;

/// Turns ConverseStream events (and `None` at the end) into chunks.
pub(crate) struct Decoder {
    model_name: String,
    model_id: String,
    /// botocore's `ResponseMetadata` of the reply.
    response_metadata: Option<Value>,
    added_model_name: bool,
    received_stop: bool,
    reasoning_tokens: Option<u64>,
    done: bool,
}

impl Decoder {
    pub(crate) fn new(model_name: String, model_id: String, response_metadata: Value) -> Self {
        Self {
            model_name,
            model_id,
            response_metadata: Some(response_metadata),
            added_model_name: false,
            received_stop: false,
            reasoning_tokens: None,
            done: false,
        }
    }

    /// `_parse_stream_event`.
    fn event(&mut self, kind: &str, mut payload: Map<String, Value>) -> Result<AiMessageChunk> {
        // Modeled members only: botocore drops the `p` padding.
        payload.shift_remove("p");
        let mut chunk = AiMessageChunk::default();
        match kind {
            "messageStart" | "contentBlockStop" => {}
            "contentBlockStart" | "contentBlockDelta" => {
                let index = payload.get("contentBlockIndex").and_then(Value::as_u64).unwrap_or(0);
                let slot = u32::try_from(index).unwrap_or(u32::MAX);
                let key = if kind == "contentBlockStart" { "start" } else { "delta" };
                let inner = payload.get(key).cloned().unwrap_or_else(|| json!({}));
                let mut block = bedrock_to_lc(&[inner])?.into_iter().next().ok_or_else(|| {
                    Error::Parse(format!("empty {kind} event from ConverseStream"))
                })?;
                block["index"] = json!(index);
                if str_of(block.get("type")) == "tool_use" {
                    let args = match block.get("input") {
                        Some(Value::String(args)) => args.clone(),
                        Some(Value::Null) | None => String::new(),
                        Some(other) => other.to_string(),
                    };
                    chunk.deltas.push(ContentDelta::ToolCall {
                        index: slot,
                        id: block.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: block.get("name").and_then(Value::as_str).map(str::to_owned),
                        args,
                    });
                } else if let Some(v1) = block_to_v1(&block, &[]) {
                    chunk.deltas.push(ContentDelta::Block { index: slot, block: into_block(v1) });
                }
            }
            "messageStop" => {
                self.received_stop = true;
                self.reasoning_tokens =
                    thinking_tokens(payload.get("additionalModelResponseFields"));
                chunk.stop_reason = stop_reason(payload.get("stopReason"));
                let finish = finish_reason_fields(payload.get("stopReason"));
                chunk.response_metadata = payload;
                chunk.response_metadata.extend(finish);
            }
            "metadata" => {
                let counts = payload.shift_remove("usage").unwrap_or_else(|| json!({}));
                chunk.usage = Some(usage(&counts, self.reasoning_tokens));
                chunk.response_metadata = payload;
                if !self.added_model_name {
                    chunk
                        .response_metadata
                        .insert("model_name".into(), self.model_name.clone().into());
                    if self.model_id.contains("application-inference-profile") {
                        chunk
                            .response_metadata
                            .insert("inference_profile_id".into(), self.model_id.clone().into());
                    }
                    if let Some(metadata) = self.response_metadata.take() {
                        chunk.response_metadata.insert("ResponseMetadata".into(), metadata);
                    }
                    chunk.model = Some(self.model_name.clone());
                    self.added_model_name = true;
                }
            }
            other => {
                return Err(Error::Parse(format!(
                    "Received unsupported stream event:\n\n{}",
                    json!({other: payload})
                )));
            }
        }
        chunk.response_metadata.insert("model_provider".into(), PROVIDER.into());
        Ok(chunk)
    }
}

/// The error of an exception event, as botocore's `EventStreamError` with
/// `_raise_if_context_overflow` applied.
fn exception(code: &str, message: &str) -> Error {
    let retryable = matches!(
        code,
        "throttlingException"
            | "serviceUnavailableException"
            | "internalServerException"
            | "modelStreamErrorException"
    );
    let error = langchain_http::stream_error(
        PROVIDER,
        format!("An error occurred ({code}) when calling the ConverseStream operation: {message}"),
        retryable,
    );
    super::overflow(code, message, error)
}

impl ChunkDecoder for Decoder {
    type Event = Option<Message>;

    fn decode(&mut self, event: Option<Message>) -> Result<Option<AiMessageChunk>> {
        let Some(event) = event else {
            self.done = true;
            if !self.received_stop {
                return Err(Error::Transport {
                    message: "Incomplete Bedrock response stream: missing messageStop event."
                        .into(),
                    retryable: true,
                });
            }
            return Ok(None);
        };
        let header = |name: &str| event.headers.get(name).map(String::as_str).unwrap_or_default();
        let payload: Map<String, Value> = if event.payload.is_empty() {
            Map::new()
        } else {
            serde_json::from_slice(&event.payload)
                .map_err(|e| Error::Parse(format!("invalid ConverseStream event payload: {e}")))?
        };
        match header(":message-type") {
            "event" => self.event(header(":event-type"), payload).map(Some),
            "exception" => {
                let message = str_of(payload.get("message").or_else(|| payload.get("Message")));
                Err(exception(header(":exception-type"), message))
            }
            "error" => Err(exception(header(":error-code"), header(":error-message"))),
            other => Err(Error::Parse(format!("unknown ConverseStream message type {other:?}"))),
        }
    }

    fn is_done(&self) -> bool {
        self.done
    }
}
