//! Responses API output items as LangChain v1 content blocks:
//! `_construct_lc_result_from_responses_api` followed by langchain-core's
//! `_convert_to_v1_from_responses`.

use langchain_core::{AiMessage, ContentBlock, Result, StopReason, Usage};
use langchain_http::stream_error;
use serde_json::{Map, Value, json};

use super::FUNCTION_CALL_IDS;
use super::request::is_truthy;

/// Output item types LangChain keeps as they are (before the v1 translation).
pub(super) const KEPT_ITEM_TYPES: &[&str] = &[
    "reasoning",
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

/// Error codes of transient failures, `_TRANSIENT_STREAM_ERROR_CODES`.
pub(super) const TRANSIENT_ERROR_CODES: &[&str] = &["server_error"];

/// `model_dump(exclude_none=True)`: the value without null fields, at any depth.
pub(super) fn strip_nulls(value: Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k, strip_nulls(v)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.into_iter().map(strip_nulls).collect()),
        other => other,
    }
}

/// `_format_annotation_to_lc`: `index` is reserved for streaming, so a file
/// citation's becomes `file_index`.
pub(super) fn annotation_to_lc(mut annotation: Value) -> Value {
    if annotation.get("type").and_then(Value::as_str) == Some("file_citation")
        && let Value::Object(object) = &mut annotation
        && let Some(index) = object.remove("index")
    {
        object.insert("file_index".into(), index);
    }
    annotation
}

/// `_convert_annotation_to_v1`.
fn annotation_to_v1(annotation: &Value) -> Value {
    let Some(object) = annotation.as_object() else {
        return json!({"type": "non_standard_annotation", "value": annotation});
    };
    match object.get("type").and_then(Value::as_str) {
        Some("url_citation") => {
            let known = ["type", "url", "title", "cited_text", "start_index", "end_index"];
            let mut out = Map::new();
            for field in ["end_index", "start_index", "title"] {
                if let Some(value) = object.get(field) {
                    out.insert(field.into(), value.clone());
                }
            }
            out.insert("type".into(), "citation".into());
            out.insert("url".into(), object.get("url").cloned().unwrap_or(Value::Null));
            let extras: Map<String, Value> = object
                .iter()
                .filter(|(k, _)| !known.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if !extras.is_empty() {
                out.insert("extras".into(), Value::Object(extras));
            }
            Value::Object(out)
        }
        Some("file_citation") => {
            let known = ["type", "title", "cited_text", "start_index", "end_index", "filename"];
            let mut out = Map::new();
            out.insert("type".into(), "citation".into());
            if let Some(filename) = object.get("filename") {
                out.insert("title".into(), filename.clone());
            }
            let extras: Map<String, Value> = object
                .iter()
                .filter(|(k, _)| !known.contains(&k.as_str()))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if !extras.is_empty() {
                out.insert("extras".into(), Value::Object(extras));
            }
            Value::Object(out)
        }
        _ => json!({"type": "non_standard_annotation", "value": annotation}),
    }
}

/// The string index LangChain gives a v1 block made from the item at
/// `index`, such as `lc_txt_0`.
fn prefixed(prefix: &str, index: &Value) -> Value {
    Value::String(format!("{prefix}{}", index_text(index)))
}

/// `str(index)` of an integer or string index.
fn index_text(index: &Value) -> String {
    match index {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The index of a reasoning summary part: `lc_rs_` and the hex of
/// `"{index}_{summary_index}"`.
fn reasoning_index(index: &Value, summary_index: &Value) -> Value {
    let text = format!("{}_{}", index_text(index), index_text(summary_index));
    let hex: String = text.bytes().map(|b| format!("{b:02x}")).collect();
    Value::String(format!("lc_rs_{hex}"))
}

/// `_explode_reasoning`.
fn explode_reasoning(mut block: Map<String, Value>) -> Vec<Value> {
    let Some(summary) = block.remove("summary") else {
        return vec![Value::Object(block)];
    };
    let known = ["type", "reasoning", "id", "index"];
    let extras: Map<String, Value> = block
        .iter()
        .filter(|(k, _)| !known.contains(&k.as_str()))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    block.retain(|k, _| known.contains(&k.as_str()));
    let parts = summary.as_array().cloned().unwrap_or_default();
    if parts.is_empty() {
        if let Some(index) = block.get("index").cloned() {
            block.insert("index".into(), reasoning_index(&index, &0.into()));
        }
        if !extras.is_empty() {
            block.insert("extras".into(), Value::Object(extras));
        }
        return vec![Value::Object(block)];
    }
    parts
        .iter()
        .enumerate()
        .map(|(position, part)| {
            let mut new_block = block.clone();
            new_block
                .insert("reasoning".into(), part.get("text").cloned().unwrap_or_else(|| "".into()));
            if position == 0 && !extras.is_empty() {
                new_block.insert("extras".into(), Value::Object(extras.clone()));
            }
            if let Some(index) = block.get("index") {
                let summary_index = part.get("index").cloned().unwrap_or_else(|| 0.into());
                new_block.insert("index".into(), reasoning_index(index, &summary_index));
            }
            Value::Object(new_block)
        })
        .collect()
}

/// A server tool result's status: `success` and `error` for the API's
/// `completed` and `failed`, any other status in the extras.
fn result_status(result: &mut Map<String, Value>, status: Option<&Value>) {
    match status.and_then(Value::as_str) {
        Some("failed") => {
            result.insert("status".into(), "error".into());
        }
        Some("completed") => {
            result.insert("status".into(), "success".into());
        }
        Some(other) if !other.is_empty() => {
            result.insert("extras".into(), json!({"status": other}));
        }
        _ => {}
    }
}

/// Adds the item's other fields to the extras of `out`.
fn extras_of(out: &mut Map<String, Value>, item: &Map<String, Value>, known: &[&str]) {
    for (key, value) in item {
        if !known.contains(&key.as_str()) {
            let extras = out.entry("extras").or_insert_with(|| Value::Object(Map::new()));
            if let Value::Object(extras) = extras {
                extras.insert(key.clone(), value.clone());
            }
        }
    }
}

/// The result index of a call at an integer index, `{prefix}{index + 1}`.
fn result_index(prefix: &str, index: Option<&Value>) -> Option<Value> {
    let index = index?.as_i64()?;
    Some(Value::String(format!("{prefix}{}", index.saturating_add(1))))
}

/// The v1 blocks of one LangChain "responses/v1" block other than a
/// function call, as `_convert_to_v1_from_responses` makes them. Fields
/// LangChain puts at the top level of a block that the Rust block has no
/// place for go to its extras.
pub(super) fn to_v1(block: Value) -> Vec<Value> {
    let Value::Object(mut block) = block else { return Vec::new() };
    let kind = block.get("type").and_then(Value::as_str).unwrap_or_default().to_owned();
    let index = block.get("index").cloned();
    let id = block.get("id").cloned();
    match kind.as_str() {
        "text" => {
            block.entry("text").or_insert_with(|| "".into());
            if let Some(Value::Array(annotations)) = block.get("annotations") {
                let converted: Vec<Value> = annotations.iter().map(annotation_to_v1).collect();
                block.insert("annotations".into(), Value::Array(converted));
            }
            if let Some(index) = &index {
                block.insert("index".into(), prefixed("lc_txt_", index));
            }
            let mut extras = Map::new();
            for key in block.keys().cloned().collect::<Vec<_>>() {
                if !matches!(
                    key.as_str(),
                    "type" | "text" | "annotations" | "id" | "index" | "extras"
                ) && let Some(value) = block.remove(&key)
                {
                    extras.insert(key, value);
                }
            }
            if !extras.is_empty() {
                block.insert("extras".into(), Value::Object(extras));
            }
            vec![Value::Object(block)]
        }
        "refusal" => {
            let mut out = Map::new();
            out.insert("type".into(), "refusal".into());
            out.insert(
                "refusal".into(),
                block.get("refusal").cloned().unwrap_or_else(|| "".into()),
            );
            for key in ["id", "index"] {
                if let Some(value) = block.get(key) {
                    out.insert(key.into(), value.clone());
                }
            }
            let mut extras: Map<String, Value> =
                block.get("extras").and_then(Value::as_object).cloned().unwrap_or_default();
            for (key, value) in &block {
                if !matches!(key.as_str(), "type" | "refusal" | "id" | "index" | "extras") {
                    extras.insert(key.clone(), value.clone());
                }
            }
            if !extras.is_empty() {
                out.insert("extras".into(), Value::Object(extras));
            }
            vec![Value::Object(out)]
        }
        "reasoning" => explode_reasoning(block),
        "image_generation_call" if block.get("result").is_some_and(is_truthy) => {
            let mut out = Map::new();
            out.insert("type".into(), "image".into());
            out.insert("base64".into(), block["result"].clone());
            if let Some(format) = block.get("output_format").filter(|f| is_truthy(f)) {
                out.insert("mime_type".into(), format!("image/{}", index_text(format)).into());
            }
            if let Some(id) = id {
                out.insert("id".into(), id);
            }
            if let Some(index) = &index {
                out.insert("index".into(), prefixed("lc_img_", index));
            }
            let mut extras = Map::new();
            for key in
                ["status", "background", "output_format", "quality", "revised_prompt", "size"]
            {
                if let Some(value) = block.get(key) {
                    extras.insert(key.into(), value.clone());
                }
            }
            if !extras.is_empty() {
                out.insert("extras".into(), Value::Object(extras));
            }
            vec![Value::Object(out)]
        }
        "web_search_call" => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "web_search".into());
            call.insert("args".into(), json!({}));
            call.insert("id".into(), id.clone().unwrap_or(Value::Null));
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_wsc_", index));
            }
            let mut sources = None;
            if let Some(Value::Object(action)) = block.get("action") {
                sources = action.get("sources").cloned();
                let args: Map<String, Value> = action
                    .iter()
                    .filter(|(k, _)| *k != "sources")
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                call.insert("args".into(), Value::Object(args));
            }
            extras_of(&mut call, &block, &["type", "id", "action", "status", "index"]);
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            if let Some(sources) = sources.filter(is_truthy) {
                result.insert("output".into(), json!({"sources": sources}));
            }
            result_status(&mut result, block.get("status"));
            if let Some(index) = result_index("lc_wsr_", index.as_ref()) {
                result.insert("index".into(), index);
            }
            vec![Value::Object(call), Value::Object(result)]
        }
        "file_search_call" => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "file_search".into());
            call.insert("id".into(), id.clone().unwrap_or(Value::Null));
            let queries = block.get("queries").cloned().unwrap_or_else(|| json!([]));
            call.insert("args".into(), json!({"queries": queries}));
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_fsc_", index));
            }
            extras_of(&mut call, &block, &["type", "id", "queries", "results", "status", "index"]);
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            if let Some(results) = block.get("results").filter(|r| is_truthy(r)) {
                result.insert("output".into(), results.clone());
            }
            result_status(&mut result, block.get("status"));
            if let Some(index) = result_index("lc_fsr_", index.as_ref()) {
                result.insert("index".into(), index);
            }
            vec![Value::Object(call), Value::Object(result)]
        }
        "code_interpreter_call" => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "code_interpreter".into());
            call.insert("id".into(), id.clone().unwrap_or(Value::Null));
            if let Some(code) = block.get("code") {
                call.insert("args".into(), json!({"code": code}));
            }
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_cic_", index));
            }
            extras_of(
                &mut call,
                &block,
                &["type", "id", "outputs", "status", "code", "extras", "index"],
            );
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            if let Some(outputs) = block.get("outputs") {
                result.insert("output".into(), outputs.clone());
            }
            result_status(&mut result, block.get("status"));
            if let Some(index) = result_index("lc_cir_", index.as_ref()) {
                result.insert("index".into(), index);
            }
            vec![Value::Object(call), Value::Object(result)]
        }
        "mcp_call" => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "remote_mcp".into());
            call.insert("id".into(), id.clone().unwrap_or(Value::Null));
            let mut extras = Map::new();
            if let Some(arguments) =
                block.get("arguments").and_then(Value::as_str).filter(|a| !a.is_empty())
            {
                match langchain_core::output_parsers::loads_strict(arguments) {
                    Ok(args) => {
                        call.insert("args".into(), args);
                    }
                    Err(_) => {
                        extras.insert("arguments".into(), arguments.into());
                    }
                }
            }
            if let Some(name) = block.get("name") {
                extras.insert("tool_name".into(), name.clone());
            }
            if let Some(label) = block.get("server_label") {
                extras.insert("server_label".into(), label.clone());
            }
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_mcp_", index));
            }
            if !extras.is_empty() {
                call.insert("extras".into(), Value::Object(extras));
            }
            let known = [
                "type",
                "id",
                "arguments",
                "name",
                "server_label",
                "output",
                "error",
                "extras",
                "index",
            ];
            extras_of(&mut call, &block, &known);
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            if let Some(output) = block.get("output").filter(|o| is_truthy(o)) {
                result.insert("output".into(), output.clone());
            }
            match block.get("error").filter(|e| is_truthy(e)) {
                Some(error) => {
                    result.insert("extras".into(), json!({"error": error}));
                    result.insert("status".into(), "error".into());
                }
                None => {
                    result.insert("status".into(), "success".into());
                }
            }
            if let Some(index) = result_index("lc_mcpr_", index.as_ref()) {
                result.insert("index".into(), index);
            }
            vec![Value::Object(call), Value::Object(result)]
        }
        "mcp_list_tools" => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "mcp_list_tools".into());
            call.insert("args".into(), json!({}));
            call.insert("id".into(), id.clone().unwrap_or(Value::Null));
            if let Some(label) = block.get("server_label") {
                call.insert("extras".into(), json!({"server_label": label}));
            }
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_mlt_", index));
            }
            let known = ["type", "id", "name", "server_label", "tools", "error", "extras", "index"];
            extras_of(&mut call, &block, &known);
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            if let Some(tools) = block.get("tools").filter(|o| is_truthy(o)) {
                result.insert("output".into(), tools.clone());
            }
            match block.get("error").filter(|e| is_truthy(e)) {
                Some(error) => {
                    result.insert("extras".into(), json!({"error": error}));
                    result.insert("status".into(), "error".into());
                }
                None => {
                    result.insert("status".into(), "success".into());
                }
            }
            if let Some(index) = result_index("lc_mltr_", index.as_ref()) {
                result.insert("index".into(), index);
            }
            vec![Value::Object(call), Value::Object(result)]
        }
        "tool_search_call" if block.get("execution").and_then(Value::as_str) == Some("server") => {
            let mut call = Map::new();
            call.insert("type".into(), "server_tool_call".into());
            call.insert("name".into(), "tool_search".into());
            call.insert("id".into(), id.unwrap_or(Value::Null));
            call.insert(
                "args".into(),
                block.get("arguments").cloned().unwrap_or_else(|| json!({})),
            );
            if let Some(index) = &index {
                call.insert("index".into(), prefixed("lc_tsc_", index));
            }
            extras_of(&mut call, &block, &["type", "id", "arguments", "index"]);
            vec![Value::Object(call)]
        }
        "tool_search_output"
            if block.get("execution").and_then(Value::as_str) == Some("server") =>
        {
            let mut result = Map::new();
            result.insert("type".into(), "server_tool_result".into());
            result.insert("tool_call_id".into(), id.unwrap_or(Value::Null));
            let tools = block.get("tools").cloned().unwrap_or_else(|| json!([]));
            result.insert("output".into(), json!({"tools": tools}));
            match block.get("status").and_then(Value::as_str) {
                Some("failed") => {
                    result.insert("status".into(), "error".into());
                }
                Some("completed") => {
                    result.insert("status".into(), "success".into());
                }
                _ => {}
            }
            if let Some(index) = index.as_ref().filter(|i| i.is_i64()) {
                result.insert("index".into(), prefixed("lc_tso_", index));
            }
            let mut extras = Map::new();
            extras.insert("name".into(), "tool_search".into());
            for (key, value) in &block {
                if !matches!(key.as_str(), "type" | "id" | "status" | "tools" | "index") {
                    extras.insert(key.clone(), value.clone());
                }
            }
            result.insert("extras".into(), Value::Object(extras));
            vec![Value::Object(result)]
        }
        _ => {
            let mut value = block;
            let mut out = Map::new();
            out.insert("type".into(), "non_standard".into());
            if let Some(index) = value.remove("index") {
                out.insert("index".into(), prefixed("lc_ns_", &index));
            }
            out.insert("value".into(), Value::Object(value));
            vec![Value::Object(out)]
        }
    }
}

/// A v1 block as a [`ContentBlock`], without its streaming `index`.
pub(super) fn into_block(mut block: Value) -> ContentBlock {
    if let Value::Object(object) = &mut block {
        object.remove("index");
    }
    into_indexed_block(block)
}

/// A v1 block as a [`ContentBlock`], keeping its streaming `index` (such as
/// `lc_txt_1`), as LangChain's streamed v1 blocks keep it.
pub(super) fn into_indexed_block(block: Value) -> ContentBlock {
    ContentBlock::try_from(block.clone()).unwrap_or(ContentBlock::NonStandard {
        id: None,
        index: None,
        value: block,
    })
}

/// A function call item's tool call: the arguments parsed as JSON (an
/// object), else an invalid tool call with the parse error. The call, valid
/// or not, carries `extras` as LangChain's v1 translation sets them: the item's
/// `id` as `item_id`, and its `status`, `namespace` and `async`.
pub(super) fn function_call_block(
    call_id: String,
    name: String,
    arguments: &str,
    item: &Map<String, Value>,
) -> ContentBlock {
    // `json.loads(output.arguments, strict=False)`. Valid or not, the
    // call's `extras` hold the item's id and `status`/`namespace`/`async`
    // (`_convert_to_v1_from_responses` copies an invalid call too).
    let extras = call_extras(item, &["status", "namespace", "async"]);
    let error = match langchain_core::output_parsers::loads(arguments) {
        Ok(args) if langchain_core::utils::python::is_dict(&args) => {
            return ContentBlock::ToolCall(langchain_core::ToolCall {
                id: call_id,
                name,
                args,
                extras,
            });
        }
        Ok(_) => "arguments are not a JSON object".to_owned(),
        Err(e) => e.to_string(),
    };
    ContentBlock::InvalidToolCall {
        id: call_id,
        name,
        args: arguments.to_owned(),
        error,
        index: None,
        extras,
    }
}

/// The `extras` of a function call item's v1 tool call: its `id` as
/// `item_id`, then those of `keys` it has
/// (`_convert_to_v1_from_responses`).
pub(super) fn call_extras(item: &Map<String, Value>, keys: &[&str]) -> Map<String, Value> {
    let mut extras = Map::new();
    if let Some(id) = item.get("id").filter(|v| !v.is_null()) {
        extras.insert("item_id".into(), id.clone());
    }
    for key in keys {
        if let Some(value) = item.get(*key).filter(|v| !v.is_null()) {
            extras.insert((*key).to_owned(), value.clone());
        }
    }
    extras
}

/// Records a function call's output item id in the message's additional
/// kwargs under `__openai_function_call_ids__` (`{call_id: item_id}`, as
/// LangChain's v0.3 format keeps it), from which it is sent back.
pub(super) fn record_call(kwargs: &mut Map<String, Value>, item: &Map<String, Value>) {
    let Some(call_id) = item.get("call_id").and_then(Value::as_str) else { return };
    let Some(id) = item.get("id") else { return };
    let ids = kwargs.entry(FUNCTION_CALL_IDS).or_insert_with(|| Value::Object(Map::new()));
    if let Value::Object(ids) = ids {
        ids.insert(call_id.to_owned(), id.clone());
    }
}

/// `_create_usage_metadata_responses`.
pub(super) fn usage(raw: &Value, service_tier: Option<&str>) -> Usage {
    let count = |value: Option<&Value>| value.and_then(Value::as_u64);
    let input_tokens = count(raw.get("input_tokens")).unwrap_or(0);
    let output_tokens = count(raw.get("output_tokens")).unwrap_or(0);
    let total_tokens =
        count(raw.get("total_tokens")).unwrap_or(input_tokens.saturating_add(output_tokens));
    let reasoning = count(raw.get("output_tokens_details").and_then(|d| d.get("reasoning_tokens")));
    let input_details = raw.get("input_tokens_details");
    let cache_read = count(input_details.and_then(|d| d.get("cached_tokens")));
    let cache_creation = count(input_details.and_then(|d| d.get("cache_write_tokens")));
    let mut usage = Usage { input_tokens, output_tokens, total_tokens, ..Usage::default() };
    match service_tier.filter(|t| matches!(*t, "priority" | "flex")) {
        None => {
            usage.output_token_details.reasoning = reasoning;
            usage.input_token_details.cache_read = cache_read;
            usage.input_token_details.cache_creation = cache_creation;
        }
        Some(tier) => {
            let output = &mut usage.output_token_details.other;
            if let Some(reasoning) = reasoning {
                output.insert(format!("{tier}_reasoning"), reasoning);
            }
            output.insert(tier.to_owned(), output_tokens.saturating_sub(reasoning.unwrap_or(0)));
            let input = &mut usage.input_token_details.other;
            if let Some(read) = cache_read {
                input.insert(format!("{tier}_cache_read"), read);
            }
            if let Some(created) = cache_creation {
                input.insert(format!("{tier}_cache_creation"), created);
            }
            input.insert(tier.to_owned(), input_tokens.saturating_sub(cache_read.unwrap_or(0)));
        }
    }
    usage
}

/// `_responses_finish_reason_fields`: `finish_reason` (the status) and
/// `normalized_finish_reason`.
pub(super) fn finish_fields(
    status: Option<&str>,
    incomplete: Option<&Value>,
    has_tool_calls: bool,
    refusal: bool,
) -> Option<(String, &'static str)> {
    let status = status.filter(|s| !s.is_empty())?;
    let normalized = if refusal {
        "refusal"
    } else {
        match status {
            "completed" if has_tool_calls => "tool_call",
            "completed" => "stop",
            "incomplete" => {
                match incomplete.and_then(|d| d.get("reason")).and_then(Value::as_str) {
                    Some("max_output_tokens") => "length",
                    Some("content_filter") => "content_filter",
                    _ => "other",
                }
            }
            "failed" => "error",
            _ => "other",
        }
    };
    Some((status.to_owned(), normalized))
}

/// The stop reason of a normalized finish reason.
fn stop_reason(normalized: &str, status: &str) -> StopReason {
    match normalized {
        "stop" => StopReason::EndTurn,
        "tool_call" => StopReason::ToolUse,
        "length" => StopReason::MaxTokens,
        "refusal" | "content_filter" => StopReason::Refusal,
        _ => StopReason::Other(status.to_owned()),
    }
}

/// An error of the response, its message as text.
pub(super) fn error_text(error: &Value) -> String {
    match error {
        Value::String(s) => s.clone(),
        Value::Object(object) => match (object.get("code"), object.get("message")) {
            (Some(code), Some(Value::String(message))) => {
                format!("{}: {message}", index_text(code))
            }
            (None, Some(Value::String(message))) => message.clone(),
            _ => error.to_string(),
        },
        other => other.to_string(),
    }
}

/// A complete response as a message.
pub(crate) fn message(response: Value, provider: &str, parse_json: bool) -> Result<AiMessage> {
    let response = strip_nulls(response);
    if let Some(error) = response.get("error").filter(|e| is_truthy(e)) {
        let code = error.get("code").and_then(Value::as_str);
        let transient = code.is_some_and(|c| TRANSIENT_ERROR_CODES.contains(&c));
        return Err(stream_error(provider, error_text(error), transient));
    }
    let mut metadata = Map::new();
    for key in [
        "created_at",
        "id",
        "incomplete_details",
        "metadata",
        "object",
        "status",
        "user",
        "model",
        "service_tier",
    ] {
        if let Some(value) = response.get(key) {
            metadata.insert(key.into(), value.clone());
        }
    }
    metadata.insert("model_provider".into(), provider.into());
    metadata.insert("model_name".into(), metadata.get("model").cloned().unwrap_or(Value::Null));
    let service_tier = response.get("service_tier").and_then(Value::as_str);
    let usage = response.get("usage").map(|raw| usage(raw, service_tier));

    let mut content = Vec::new();
    let mut additional_kwargs = Map::new();
    let mut has_tool_calls = false;
    let mut refused = false;
    let mut output_text = String::new();
    let output = response.get("output").and_then(Value::as_array).cloned().unwrap_or_default();
    for item in output {
        let Value::Object(item) = item else { continue };
        match item.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message" => {
                let phase = item.get("phase").cloned();
                for part in item.get("content").and_then(Value::as_array).into_iter().flatten() {
                    match part.get("type").and_then(Value::as_str) {
                        Some("output_text") => {
                            let text = part.get("text").and_then(Value::as_str).unwrap_or_default();
                            output_text.push_str(text);
                            let annotations: Vec<Value> = part
                                .get("annotations")
                                .and_then(Value::as_array)
                                .into_iter()
                                .flatten()
                                .map(|a| annotation_to_lc(a.clone()))
                                .collect();
                            let mut block = json!({"type": "text", "text": text,
                                "annotations": annotations, "id": item.get("id")});
                            if let Some(phase) = &phase {
                                block["phase"] = phase.clone();
                            }
                            content.extend(to_v1(strip_nulls(block)).into_iter().map(into_block));
                        }
                        Some("refusal") => {
                            refused = true;
                            let mut block = json!({"type": "refusal",
                                "refusal": part.get("refusal"), "id": item.get("id")});
                            if let Some(phase) = &phase {
                                block["phase"] = phase.clone();
                            }
                            content.extend(to_v1(strip_nulls(block)).into_iter().map(into_block));
                        }
                        _ => {}
                    }
                }
            }
            "function_call" => {
                has_tool_calls = true;
                let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
                let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
                let arguments = item.get("arguments").and_then(Value::as_str).unwrap_or_default();
                record_call(&mut additional_kwargs, &item);
                content.push(function_call_block(
                    call_id.to_owned(),
                    name.to_owned(),
                    arguments,
                    &item,
                ));
            }
            "custom_tool_call" => {
                has_tool_calls = true;
                let call_id = item.get("call_id").and_then(Value::as_str).unwrap_or_default();
                let name = item.get("name").and_then(Value::as_str).unwrap_or_default();
                let input = item.get("input").cloned().unwrap_or_else(|| "".into());
                content.extend(to_v1(Value::Object(item.clone())).into_iter().map(into_block));
                content.push(ContentBlock::ToolCall(langchain_core::ToolCall {
                    extras: Default::default(),
                    id: call_id.to_owned(),
                    name: name.to_owned(),
                    args: json!({"__arg1": input}),
                }));
            }
            kind if KEPT_ITEM_TYPES.contains(&kind) => {
                content.extend(to_v1(Value::Object(item)).into_iter().map(into_block));
            }
            _ => {}
        }
    }
    // Structured output in JSON mode is parsed into `parsed`, as LangChain
    // does for a `json_schema` text format.
    let json_schema = response
        .get("text")
        .and_then(|t| t.get("format"))
        .and_then(|f| f.get("type"))
        .and_then(Value::as_str)
        == Some("json_schema");
    if parse_json
        && json_schema
        && !output_text.is_empty()
        && let Ok(parsed) = serde_json::from_str::<Value>(&output_text)
    {
        additional_kwargs.insert("parsed".into(), parsed);
    }
    let status = metadata.get("status").and_then(Value::as_str).map(str::to_owned);
    let finish = finish_fields(
        status.as_deref(),
        metadata.get("incomplete_details"),
        has_tool_calls,
        refused,
    );
    let stop = finish.as_ref().map(|(status, normalized)| stop_reason(normalized, status));
    if let Some((status, normalized)) = finish {
        metadata.insert("finish_reason".into(), status.into());
        metadata.insert("normalized_finish_reason".into(), normalized.into());
    }
    let id = response.get("id").and_then(Value::as_str).map(str::to_owned);
    let model = response.get("model").and_then(Value::as_str).map(str::to_owned);
    Ok(AiMessage {
        content,
        id,
        model,
        stop_reason: stop,
        usage,
        additional_kwargs,
        response_metadata: metadata,
        ..AiMessage::default()
    })
}
