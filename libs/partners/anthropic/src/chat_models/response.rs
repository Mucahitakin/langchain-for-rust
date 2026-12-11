//! Complete responses, and the translation of Anthropic blocks into
//! LangChain's standard ones (`block_translators/anthropic.py`), which
//! streaming shares.

use langchain_core::messages::{
    Annotation, Citation, ReasoningContent, RefusalContent, ServerToolCall, ServerToolCallChunk,
    ServerToolResult, ServerToolStatus,
};
use langchain_core::utils::python::truthy;
use langchain_core::{AiMessage, ContentBlock, StopReason, ToolCall, Usage};
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::PROVIDER;

#[derive(Deserialize)]
pub(super) struct WireResponse {
    id: Option<String>,
    model: Option<String>,
    content: Vec<Value>,
    stop_reason: Option<String>,
    stop_sequence: Option<String>,
    /// Kept raw: LangChain puts it in `response_metadata["usage"]`.
    usage: Option<Value>,
    container: Option<Value>,
    /// Edits context management applied, LangChain's
    /// `response_metadata["context_management"]`.
    context_management: Option<Value>,
    /// Why the model refused, when it did.
    stop_details: Option<Value>,
}

#[derive(Default, Deserialize)]
pub(super) struct WireUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    cache_creation: Option<Map<String, Value>>,
    /// `thinking_tokens`: the part of `output_tokens` spent thinking.
    output_tokens_details: Option<Map<String, Value>>,
}

/// TTL counts of `cache_creation` that LangChain copies.
const CACHE_CREATION_KEYS: [&str; 2] = ["ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens"];

impl WireUsage {
    /// LangChain's `_create_usage_metadata`: the API reports cached tokens
    /// separately from `input_tokens`, so cache reads and writes are added
    /// in, and the 5 minute and 1 hour cache writes are kept by name; the
    /// thinking tokens of `output_tokens_details` are the reasoning part of
    /// the output.
    pub fn total(&self) -> Usage {
        let mut usage = Usage::default();
        let details = &mut usage.input_token_details;
        details.cache_read = self.cache_read_input_tokens;
        details.cache_creation = self.cache_creation_input_tokens;
        let mut specific = 0u64;
        if let Some(creation) = &self.cache_creation {
            for key in CACHE_CREATION_KEYS {
                let count = creation.get(key).and_then(Value::as_u64);
                specific = specific.saturating_add(count.unwrap_or(0));
                if let Some(count) = count {
                    details.other.insert(key.to_owned(), count);
                }
            }
            if specific > 0 {
                // The generic count would count these twice.
                details.cache_creation = Some(0);
            }
        }
        usage.input_tokens = self
            .input_tokens
            .unwrap_or(0)
            .saturating_add(details.cache_read.unwrap_or(0))
            .saturating_add(details.cache_creation.unwrap_or(0))
            .saturating_add(specific);
        usage.output_tokens = self.output_tokens.unwrap_or(0);
        usage.output_token_details.reasoning = self
            .output_tokens_details
            .as_ref()
            .and_then(|details| details.get("thinking_tokens"))
            .and_then(Value::as_u64);
        usage.total_tokens = usage.input_tokens.saturating_add(usage.output_tokens);
        usage
    }
}

pub(super) fn stop_reason(reason: String) -> StopReason {
    match reason.as_str() {
        "end_turn" => StopReason::EndTurn,
        "max_tokens" | "model_context_window_exceeded" => StopReason::MaxTokens,
        "tool_use" => StopReason::ToolUse,
        "stop_sequence" => StopReason::StopSequence,
        "refusal" => StopReason::Refusal,
        _ => StopReason::Other(reason),
    }
}

/// The fields of `data` other than `known`, LangChain's `extras`.
fn extras_of(data: &Map<String, Value>, known: &[&str]) -> Map<String, Value> {
    data.iter()
        .filter(|(key, _)| !known.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// An Anthropic citation as a standard annotation, LangChain's
/// `_convert_citation_to_v1`.
pub(super) fn citation(raw: Value) -> Annotation {
    let Value::Object(fields) = raw else {
        return Annotation::NonStandardAnnotation { id: None, value: raw };
    };
    let text = |key: &str| fields.get(key).and_then(Value::as_str).map(str::to_owned);
    let has = |key: &str| fields.contains_key(key);
    match fields.get("type").and_then(Value::as_str) {
        // Without the fields a standard citation needs, the citation is kept
        // as it is.
        Some("web_search_result_location") if !has("cited_text") || !has("url") => {
            Annotation::NonStandardAnnotation { id: None, value: Value::Object(fields) }
        }
        Some(
            "char_location" | "content_block_location" | "page_location" | "search_result_location",
        ) if !has("cited_text") => {
            Annotation::NonStandardAnnotation { id: None, value: Value::Object(fields) }
        }
        Some("web_search_result_location") => Annotation::Citation(Citation {
            url: text("url"),
            title: text("title").filter(|t| !t.is_empty()),
            cited_text: text("cited_text"),
            extras: extras_of(&fields, &["type", "cited_text", "url", "title", "index", "extras"]),
            ..Citation::default()
        }),
        Some(
            "char_location" | "content_block_location" | "page_location" | "search_result_location",
        ) => Annotation::Citation(Citation {
            title: text("document_title").or_else(|| text("title").filter(|t| !t.is_empty())),
            cited_text: text("cited_text"),
            extras: extras_of(
                &fields,
                &["type", "cited_text", "document_title", "title", "index", "extras"],
            ),
            ..Citation::default()
        }),
        _ => Annotation::NonStandardAnnotation { id: None, value: Value::Object(fields) },
    }
}

/// A standard annotation as an Anthropic citation, LangChain's
/// `_convert_annotation_from_v1`; `None` when it has no Anthropic form.
pub(super) fn citation_from_v1(annotation: &Annotation) -> Option<Value> {
    let citation = match annotation {
        Annotation::NonStandardAnnotation { value, .. } => return Some(value.clone()),
        Annotation::Citation(citation) => citation,
        _ => return None,
    };
    let mut out = citation.extras.clone();
    if let Some(cited) = &citation.cited_text {
        out.insert("cited_text".into(), cited.clone().into());
    }
    let kind = if let Some(url) = &citation.url {
        out.insert("url".into(), url.clone().into());
        if let Some(title) = &citation.title {
            out.insert("title".into(), title.clone().into());
        }
        "web_search_result_location"
    } else {
        let kind = if out.contains_key("search_result_index") {
            "search_result_location"
        } else if out.contains_key("start_char_index") {
            "char_location"
        } else if out.contains_key("start_page_number") {
            "page_location"
        } else if out.contains_key("start_block_index") {
            "content_block_location"
        } else {
            return None;
        };
        if let Some(title) = &citation.title {
            let key = if kind == "search_result_location" { "title" } else { "document_title" };
            out.insert(key.into(), title.clone().into());
        }
        kind
    };
    out.insert("type".into(), kind.into());
    Some(Value::Object(out))
}

/// Whether a block type is the result of a server tool, such as
/// `web_search_tool_result` or `mcp_tool_result`.
pub(super) fn is_server_tool_result(kind: &str) -> bool {
    kind.ends_with("_tool_result")
}

/// A server tool call (`server_tool_use`, or `mcp_tool_use` as
/// `remote_mcp`) as `_convert_to_v1_from_anthropic` translates it:
/// `code_execution` is named `code_interpreter`, the MCP tool's name goes to
/// `extras["tool_name"]`, a streamed `partial_json` that is a JSON object
/// replaces an empty input (and is ignored when it is not), and the other
/// fields, such as `caller` or `server_name`, go to the extras.
pub(super) fn server_tool_call(data: &Map<String, Value>) -> ServerToolCall {
    let kind = data.get("type").and_then(Value::as_str);
    let raw_name = data.get("name").and_then(Value::as_str);
    let mcp = kind == Some("mcp_tool_use");
    let name = match raw_name {
        _ if mcp => "remote_mcp",
        Some("code_execution") => "code_interpreter",
        other => other.unwrap_or_default(),
    };
    let mut args = data.get("input").cloned().unwrap_or_else(|| Value::Object(Map::new()));
    if args.as_object().is_some_and(Map::is_empty)
        && let Some(partial) = data.get("partial_json").and_then(Value::as_str)
        && let Ok(input @ Value::Object(_)) = serde_json::from_str::<Value>(partial)
    {
        args = input;
    }
    let mut extras = Map::new();
    if mcp && let Some(tool_name) = data.get("name") {
        extras.insert("tool_name".into(), tool_name.clone());
    }
    extras.extend(extras_of(data, &["type", "name", "input", "partial_json", "id", "index"]));
    let id = data.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
    ServerToolCall { id, index: None, name: name.to_owned(), args, extras }
}

/// The `server_tool_call_chunk` that `_convert_to_v1_from_anthropic` makes
/// of the `server_tool_use` (or `mcp_tool_use`) block that opens a stream
/// with an empty input: its name as [`server_tool_call`] has it, no
/// arguments yet, and the other fields in the extras. `None` for a block
/// whose input is already there (a whole call, sent when it ends).
pub(super) fn first_server_tool_call_chunk(
    data: &Map<String, Value>,
    index: u32,
) -> Option<ServerToolCallChunk> {
    let empty = data.get("input").and_then(Value::as_object).is_some_and(Map::is_empty);
    if !empty || data.contains_key("partial_json") {
        return None;
    }
    let mcp = data.get("type").and_then(Value::as_str) == Some("mcp_tool_use");
    let name = match data.get("name").and_then(Value::as_str) {
        _ if mcp => "remote_mcp",
        Some("code_execution") => "code_interpreter",
        other => other.unwrap_or_default(),
    };
    let mut extras = Map::new();
    if mcp && let Some(tool_name) = data.get("name") {
        extras.insert("tool_name".into(), tool_name.clone());
    }
    extras.extend(extras_of(data, &["type", "name", "input", "id", "index"]));
    Some(ServerToolCallChunk {
        id: Some(data.get("id").and_then(Value::as_str).unwrap_or_default().to_owned()),
        index: Some(index.into()),
        name: Some(name.to_owned()),
        args: Some(String::new()),
        extras,
    })
}

/// A server tool result as `_convert_to_v1_from_anthropic` translates it:
/// failed when its content has an `error_code` or it `is_error` (MCP), its
/// block type and its other fields in the extras.
fn server_tool_result(kind: &str, data: &Map<String, Value>) -> ServerToolResult {
    let tool_call_id = data.get("tool_use_id").and_then(Value::as_str).unwrap_or_default();
    let output = data.get("content").filter(|o| truthy(o)).cloned();
    let error_code = output
        .as_ref()
        .and_then(Value::as_object)
        .and_then(|o| o.get("error_code"))
        .is_some_and(truthy);
    let failed = error_code || data.get("is_error").is_some_and(truthy);
    let mut extras = Map::new();
    extras.insert("block_type".into(), kind.into());
    extras.extend(extras_of(data, &["type", "tool_use_id", "content", "is_error", "index"]));
    ServerToolResult {
        id: None,
        index: None,
        tool_call_id: tool_call_id.to_owned(),
        status: if failed { ServerToolStatus::Error } else { ServerToolStatus::Success },
        output,
        extras,
    }
}

/// Converts a complete block as LangChain v1 does: thinking becomes a
/// reasoning block (its signature in `extras`, so it can be sent back),
/// citations become annotations, server tool use and results become server
/// tool blocks, and anything else a non-standard block, sent back verbatim.
pub(super) fn block(mut data: Value) -> ContentBlock {
    let kind = data.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
    let field = |name: &str| data.get(name).and_then(Value::as_str).unwrap_or_default().to_owned();
    match kind.as_str() {
        "text" => {
            let text = field("text");
            let citations = match data.get_mut("citations").map(Value::take) {
                Some(Value::Array(citations)) => citations.into_iter().map(citation).collect(),
                _ => Vec::new(),
            };
            ContentBlock::text_with_annotations(text, citations)
        }
        "thinking" => {
            let reasoning = field("thinking");
            let extras = data
                .as_object()
                .map(|fields| extras_of(fields, &["type", "thinking", "index", "extras"]))
                .unwrap_or_default();
            ContentBlock::Reasoning(ReasoningContent { id: None, index: None, reasoning, extras })
        }
        "tool_use" => {
            let (id, name) = (field("id"), field("name"));
            match data.get_mut("input").map(Value::take) {
                Some(args @ Value::Object(_)) => {
                    ContentBlock::ToolCall(ToolCall { extras: Default::default(), id, name, args })
                }
                other => ContentBlock::InvalidToolCall {
                    extras: Default::default(),
                    id,
                    name,
                    args: other.unwrap_or_default().to_string(),
                    error: "arguments are not a JSON object".into(),
                    index: None,
                },
            }
        }
        "server_tool_use" | "mcp_tool_use" => match data.as_object() {
            Some(fields) => ContentBlock::ServerToolCall(server_tool_call(fields)),
            None => ContentBlock::NonStandard { id: None, index: None, value: data },
        },
        kind if is_server_tool_result(kind) => match data.as_object() {
            Some(fields) => ContentBlock::ServerToolResult(server_tool_result(kind, fields)),
            None => ContentBlock::NonStandard { id: None, index: None, value: data },
        },
        _ => ContentBlock::NonStandard { id: None, index: None, value: data },
    }
}

/// LangChain's `_FINISH_REASONS`.
const FINISH_REASONS: [(&str, &str); 6] = [
    ("end_turn", "stop"),
    ("stop_sequence", "stop"),
    ("max_tokens", "length"),
    ("tool_use", "tool_call"),
    ("refusal", "refusal"),
    ("model_context_window_exceeded", "context_exceeded"),
];

/// LangChain's `_finish_reason_fields`: `finish_reason`,
/// `normalized_finish_reason` and `finish_state` (`suspended` after
/// `pause_turn`, which needs another request to finish) for a stop reason.
pub(super) fn finish_reason_fields(stop_reason: Option<&str>, metadata: &mut Map<String, Value>) {
    let Some(reason) = stop_reason.filter(|r| !r.is_empty()) else { return };
    let normalized = FINISH_REASONS.iter().find(|(k, _)| *k == reason).map_or("other", |(_, v)| v);
    let state = if reason == "pause_turn" { "suspended" } else { "complete" };
    metadata.insert("finish_reason".into(), reason.into());
    metadata.insert("normalized_finish_reason".into(), normalized.into());
    metadata.insert("finish_state".into(), state.into());
}

/// LangChain's `_refusal_from_stop_details`: the refusal block of a reply
/// that stopped with `refusal`, from the response's `stop_details`.
pub(super) fn refusal_from_stop_details(stop_details: Option<&Value>) -> ContentBlock {
    let details = stop_details.and_then(Value::as_object);
    let field = |key: &str| details.and_then(|d| d.get(key));
    let explanation = field("explanation").filter(|e| truthy(e));
    let mut refusal = RefusalContent::new(explanation.and_then(Value::as_str).unwrap_or_default());
    if let Some(category) = field("category").filter(|c| truthy(c)) {
        refusal.extras.insert("category".into(), category.clone());
    }
    ContentBlock::Refusal(refusal)
}

impl WireResponse {
    pub fn into_message(self) -> AiMessage {
        let usage = self.usage.as_ref().and_then(|raw| WireUsage::deserialize(raw).ok());
        // LangChain's `llm_output`: the response without its content.
        let mut metadata = Map::new();
        if let Some(id) = &self.id {
            metadata.insert("id".into(), id.clone().into());
        }
        if let Some(model) = &self.model {
            metadata.insert("model".into(), model.clone().into());
            metadata.insert("model_name".into(), model.clone().into());
        }
        metadata.insert("stop_reason".into(), self.stop_reason.clone().into());
        metadata.insert("stop_sequence".into(), self.stop_sequence.into());
        if let Some(raw) = self.usage {
            metadata.insert("usage".into(), raw);
        }
        if let Some(container) = self.container.filter(|c| !c.is_null()) {
            if let Some(id) = container.get("id").filter(|id| !id.is_null()) {
                metadata.insert("container_id".into(), id.clone());
            }
            metadata.insert("container".into(), container);
        }
        if let Some(edits) = self.context_management.filter(|c| !c.is_null()) {
            metadata.insert("context_management".into(), edits);
        }
        metadata.insert("model_provider".into(), PROVIDER.into());
        finish_reason_fields(self.stop_reason.as_deref(), &mut metadata);
        let stop_details = self.stop_details.filter(truthy);
        if let Some(details) = &stop_details {
            metadata.insert("stop_details".into(), details.clone());
        }
        let mut content: Vec<ContentBlock> = self.content.into_iter().map(block).collect();
        if self.stop_reason.as_deref() == Some("refusal")
            && !content.iter().any(|b| matches!(b, ContentBlock::Refusal(_)))
        {
            content.push(refusal_from_stop_details(stop_details.as_ref()));
        }
        AiMessage {
            content,
            id: self.id,
            model: self.model,
            stop_reason: self.stop_reason.map(stop_reason),
            usage: usage.map(|u| u.total()),
            response_metadata: metadata,
            ..AiMessage::default()
        }
    }
}
