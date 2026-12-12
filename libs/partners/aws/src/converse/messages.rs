//! Messages to the Converse API, as `_messages_to_bedrock` and
//! `_lc_content_to_bedrock` build them.

use std::collections::HashMap;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use langchain_core::messages::{ContentBlock, Message};
use langchain_core::output_parsers::parse_partial_json;
use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::PROVIDER;
use crate::util::{camel_to_snake_keys, single, snake_to_camel_keys, str_of, truthy};

/// `EMPTY_CONTENT`: stands in for empty text, which Bedrock rejects.
pub const EMPTY_CONTENT: &str = ".";

/// `MIME_TO_FORMAT`.
const MIME_TO_FORMAT: &[(&str, &str)] = &[
    ("image/png", "png"),
    ("image/jpeg", "jpeg"),
    ("image/gif", "gif"),
    ("image/webp", "webp"),
    ("application/pdf", "pdf"),
    ("text/csv", "csv"),
    ("application/msword", "doc"),
    ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
    ("application/vnd.ms-excel", "xls"),
    ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
    ("text/html", "html"),
    ("text/plain", "txt"),
    ("text/markdown", "md"),
    ("video/x-matroska", "mkv"),
    ("video/quicktime", "mov"),
    ("video/mp4", "mp4"),
    ("video/webm", "webm"),
    ("video/x-flv", "flv"),
    ("video/mpeg", "mpeg"),
    ("video/x-ms-wmv", "wmv"),
    ("video/3gpp", "three_gp"),
];

/// `_BEDROCK_CONTENT_BLOCK_KEYS`: keys of Converse content blocks.
const BEDROCK_CONTENT_BLOCK_KEYS: &[&str] = &[
    "audio",
    "cachePoint",
    "citationsContent",
    "document",
    "guardContent",
    "image",
    "json",
    "reasoningContent",
    "searchResult",
    "text",
    "toolAddition",
    "toolRemoval",
    "toolResult",
    "toolUse",
    "video",
];

/// `_REASONING_BLOCK_TYPES`.
const REASONING_BLOCK_TYPES: &[&str] =
    &["reasoning", "reasoning_content", "thinking", "redacted_thinking"];

/// Models whose reasoning may be sent back without a signature.
const UNSIGNED_REASONING_MODELS: &[&str] =
    &["openai.gpt-oss", "amazon.nova-2", "deepseek.v3", "minimax", "kimi"];

/// Message content: a string or a list of blocks, as in Python.
#[derive(Debug, Clone)]
enum Content {
    Str(String),
    List(Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    System,
    Human,
    Ai,
    Tool,
}

#[derive(Debug, Clone)]
struct Prepared {
    kind: Kind,
    content: Content,
    tool_calls: Vec<(String, String, Value)>,
    tool_call_id: String,
    status: &'static str,
}

fn block_values(blocks: &[ContentBlock]) -> Result<Vec<Value>> {
    blocks
        .iter()
        .map(|b| serde_json::to_value(b).map_err(|e| Error::InvalidInput(e.to_string())))
        .collect()
}

/// Content as Python holds it: plain text as a string, else the blocks.
fn content_of(blocks: &[ContentBlock]) -> Result<Content> {
    match blocks {
        [] => Ok(Content::Str(String::new())),
        [ContentBlock::Text { text, annotations, id: None, index: None, extras }]
            if annotations.is_empty() && extras.is_empty() =>
        {
            Ok(Content::Str(text.clone()))
        }
        blocks => Ok(Content::List(block_values(blocks)?)),
    }
}

fn prepare(message: &Message, model_id: &str, provider: &str) -> Result<Prepared> {
    let base = |kind, content| Prepared {
        kind,
        content,
        tool_calls: Vec::new(),
        tool_call_id: String::new(),
        status: "success",
    };
    Ok(match message {
        Message::System { content, content_blocks, list_content, .. } => {
            let content = if content_blocks.is_empty() && !list_content {
                Content::Str(content.clone())
            } else {
                Content::List(block_values(content_blocks)?)
            };
            base(Kind::System, content)
        }
        // No blocks is Python's empty list (`Message::human("")` is the
        // empty string).
        Message::Human { content, .. } if content.is_empty() => {
            base(Kind::Human, Content::List(Vec::new()))
        }
        Message::Human { content, .. } => base(Kind::Human, content_of(content)?),
        Message::Ai(ai) => {
            let model_provider = ai.response_metadata.get("model_provider").and_then(Value::as_str);
            let mut content = content_of(&ai.content)?;
            if model_provider == Some(PROVIDER)
                && let Content::List(blocks) = content
            {
                // Python's `output_version == "v1"` branch.
                content = Content::List(from_v1(blocks, model_provider));
            }
            let model_name = ai.response_metadata.get("model_name").and_then(Value::as_str);
            content =
                drop_foreign_reasoning(content, model_provider, model_name, model_id, provider);
            let tool_calls =
                ai.tool_calls().map(|c| (c.id.clone(), c.name.clone(), c.args.clone())).collect();
            Prepared { tool_calls, ..base(Kind::Ai, content) }
        }
        Message::Tool(tool) => {
            let content = if !tool.is_multimodal() {
                Content::Str(tool.content.clone())
            } else {
                Content::List(block_values(&tool.content_blocks)?)
            };
            Prepared {
                tool_call_id: tool.tool_call_id.clone(),
                status: if tool.is_error { "error" } else { "success" },
                ..base(Kind::Tool, content)
            }
        }
        Message::Remove(_) => {
            return Err(Error::InvalidInput("Unsupported message type RemoveMessage".into()));
        }
    })
}

/// `_convert_annotation_from_v1_to_converse`.
fn annotation_from_v1(annotation: &Value) -> Value {
    if str_of(annotation.get("type")) == "non_standard_annotation" {
        return annotation.get("value").cloned().unwrap_or(Value::Null);
    }
    let mut out = Map::new();
    if let Some(title) = annotation.get("title") {
        out.insert("title".into(), title.clone());
    }
    if let Some(cited) = annotation.get("cited_text") {
        out.insert("source_content".into(), json!([{"text": cited}]));
    }
    if let Some(Value::Object(extras)) = annotation.get("extras") {
        for (k, v) in extras {
            out.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }
    Value::Object(out)
}

/// `_convert_from_v1_to_converse`.
fn from_v1(content: Vec<Value>, model_provider: Option<&str>) -> Vec<Value> {
    let converse = model_provider == Some(PROVIDER);
    content
        .into_iter()
        .map(|block| {
            let kind = str_of(block.get("type")).to_owned();
            match kind.as_str() {
                "text" => {
                    if converse && let Some(Value::Array(annotations)) = block.get("annotations") {
                        let mut out = Map::new();
                        out.insert("type".into(), "text".into());
                        out.insert(
                            "citations".into(),
                            annotations.iter().map(annotation_from_v1).collect(),
                        );
                        if let Some(text) = block.get("text") {
                            out.insert("text".into(), text.clone());
                        }
                        Value::Object(out)
                    } else {
                        json!({"text": block.get("text").cloned().unwrap_or_else(|| "".into()), "type": "text"})
                    }
                }
                "tool_call" => json!({
                    "type": "tool_use",
                    "name": or_default(block.get("name"), json!("")),
                    "input": or_default(block.get("args"), json!({})),
                    "id": or_default(block.get("id"), json!("")),
                }),
                "tool_call_chunk" => {
                    let input = match block.get("args") {
                        Some(Value::String(args)) => {
                            let args = if args.is_empty() { "{}" } else { args };
                            langchain_core::output_parsers::loads_strict(args).unwrap_or_else(|_| json!({}))
                        }
                        other => or_default(other, json!({})),
                    };
                    json!({
                        "type": "tool_use",
                        "name": or_default(block.get("name"), json!("")),
                        "input": input,
                        "id": or_default(block.get("id"), json!("")),
                    })
                }
                "reasoning" if converse => {
                    let mut reasoning = Map::new();
                    if let Some(text) = block.get("reasoning") {
                        reasoning.insert("text".into(), text.clone());
                    }
                    let extras = block.get("extras");
                    if let Some(signature) = extras.and_then(|e| e.get("signature"))
                        && truthy(Some(signature))
                    {
                        reasoning.insert("signature".into(), signature.clone());
                    }
                    if let Some(redacted) = extras.and_then(|e| e.get("redacted_content"))
                        && truthy(Some(redacted))
                    {
                        reasoning.insert("redacted_content".into(), redacted.clone());
                    }
                    let mut out = Map::new();
                    out.insert("type".into(), "reasoning_content".into());
                    if !reasoning.is_empty() {
                        out.insert("reasoning_content".into(), Value::Object(reasoning));
                    }
                    Value::Object(out)
                }
                "non_standard" if converse && block.get("value").is_some() => {
                    block.get("value").cloned().unwrap_or(Value::Null)
                }
                _ => block,
            }
        })
        .collect()
}

/// `x or default` of Python.
fn or_default(value: Option<&Value>, default: Value) -> Value {
    match value {
        Some(v) if truthy(Some(v)) => v.clone(),
        _ => default,
    }
}

/// `_drop_foreign_reasoning`: reasoning made by one model provider is not
/// sent to another, which would reject it.
/// `_known_model_provider`: the provider of a model id, lowercase, or
/// `None` for an empty id or an ARN.
pub fn known_model_provider(model_id: Option<&str>) -> Option<String> {
    let model_id = model_id.filter(|id| !id.is_empty() && !id.starts_with("arn:"))?;
    Some(crate::util::parse_model_provider(model_id).to_lowercase())
}

fn drop_foreign_reasoning(
    content: Content,
    model_provider: Option<&str>,
    model_name: Option<&str>,
    model_id: &str,
    provider: &str,
) -> Content {
    let Content::List(blocks) = content else { return content };
    if !matches!(model_provider, None | Some(PROVIDER | "bedrock")) {
        return Content::List(blocks);
    }
    let source = model_name.and_then(|name| known_model_provider(Some(name)));
    let target = match provider.to_lowercase() {
        lower if !lower.is_empty() => Some(lower),
        _ => known_model_provider(Some(model_id)),
    };
    match (source, target) {
        (Some(source), Some(target)) if source != target => {}
        _ => return Content::List(blocks),
    }
    Content::List(
        blocks
            .into_iter()
            .filter(|b| !REASONING_BLOCK_TYPES.contains(&str_of(b.get("type"))))
            .collect(),
    )
}

/// `merge_content` of two consecutive messages of one type: lists merge
/// as `merge_lists` does, so blocks with the same `index` become one.
fn merge_content(first: Content, second: Content) -> Result<Content> {
    Ok(match (first, second) {
        (Content::Str(mut a), Content::Str(b)) => {
            if !a.is_empty() && !b.is_empty() {
                a.push('\n');
            }
            a.push_str(&b);
            Content::Str(a)
        }
        // `elif content:`: an empty list leaves the text as it is.
        (Content::Str(a), Content::List(b)) if b.is_empty() => Content::Str(a),
        (Content::Str(a), Content::List(b)) => {
            let mut merged = vec![Value::String(a)];
            merged.extend(b);
            Content::List(merged)
        }
        (Content::List(mut a), Content::Str(b)) => {
            if !b.is_empty() {
                match a.last_mut() {
                    Some(Value::String(last)) => last.push_str(&b),
                    _ => a.push(Value::String(b)),
                }
            }
            Content::List(a)
        }
        (Content::List(mut a), Content::List(b)) => {
            langchain_core::utils::merge_lists(&mut a, b)?;
            Content::List(a)
        }
    })
}

/// `trim_message_whitespace` then `merge_message_runs`.
fn trim_and_merge(mut messages: Vec<Prepared>) -> Result<Vec<Prepared>> {
    if let Some(last) = messages.last_mut()
        && last.kind == Kind::Ai
    {
        match &mut last.content {
            Content::Str(text) => *text = text.trim_end().to_owned(),
            Content::List(blocks) => {
                for block in blocks {
                    if str_of(block.get("type")) == "text"
                        && let Some(Value::String(text)) = block.get_mut("text")
                    {
                        *text = text.trim_end().to_owned();
                    }
                }
            }
        }
    }
    let mut merged: Vec<Prepared> = Vec::new();
    for message in messages {
        match merged.last_mut() {
            Some(last) if last.kind == message.kind && message.kind != Kind::Tool => {
                let first = std::mem::replace(&mut last.content, Content::Str(String::new()));
                last.content = merge_content(first, message.content)?;
                last.tool_calls.extend(message.tool_calls);
            }
            _ => merged.push(message),
        }
    }
    Ok(merged)
}

/// Messages and system blocks of a Converse request.
pub(crate) struct Converted {
    pub(crate) messages: Vec<Value>,
    pub(crate) system: Vec<Value>,
}

/// `_messages_to_bedrock`. `model_id` is the base model, `provider` the
/// model's provider. With `mid_conversation_system_messages`, a later
/// system message is sent in place after a user turn and before an AI
/// message, and hoisted into `system` otherwise.
pub(crate) fn messages_to_bedrock(
    messages: &[Message],
    system: &[Value],
    model_id: &str,
    provider: &str,
    mid_conversation_system_messages: bool,
) -> Result<Converted> {
    let prepared =
        messages.iter().map(|m| prepare(m, model_id, provider)).collect::<Result<Vec<_>>>()?;
    let prepared = trim_and_merge(prepared)?;
    let mut bedrock_system: Vec<Value> = system
        .iter()
        .map(|s| match s {
            Value::String(text) => single("text", Value::String(text.clone())),
            other => other.clone(),
        })
        .collect();
    let mut names = HashMap::new();
    let mut out: Vec<Value> = Vec::new();
    let kinds: Vec<Kind> = prepared.iter().map(|m| m.kind).collect();
    for (msg_idx, message) in prepared.into_iter().enumerate() {
        let drop_unsupported = message.kind == Kind::Ai;
        let content =
            lc_content_to_bedrock(&message.content, drop_unsupported, model_id, &mut names)?;
        match message.kind {
            Kind::Human => {
                if let Some(last) = out.last_mut().filter(|m| str_of(m.get("role")) == "user")
                    && let Some(Value::Array(existing)) = last.get_mut("content")
                {
                    existing.extend(content);
                } else {
                    out.push(json!({"role": "user", "content": content}));
                }
            }
            Kind::Ai => {
                let mut content = upsert_tool_calls(content, &message.tool_calls);
                if content.is_empty() {
                    tracing::warn!(
                        "Assistant message at index {msg_idx} has no content Bedrock can accept; \
                         sending '{EMPTY_CONTENT}' in its place."
                    );
                    content = empty_content_fallback(content);
                }
                out.push(json!({"role": "assistant", "content": content}));
            }
            Kind::System => {
                let next_is_ai = kinds[msg_idx + 1..]
                    .iter()
                    .find(|k| **k != Kind::System)
                    .is_some_and(|k| *k == Kind::Ai);
                if out.is_empty() {
                    bedrock_system.extend(content);
                } else if mid_conversation_system_messages
                    && out.last().is_some_and(|m| str_of(m.get("role")) == "user")
                    && next_is_ai
                    && content.iter().all(|b| {
                        b.as_object()
                            .is_some_and(|o| o.keys().all(|k| k == "text" || k == "cachePoint"))
                    })
                {
                    out.push(json!({"role": "system", "content": content}));
                } else {
                    if mid_conversation_system_messages {
                        tracing::warn!(
                            "A non-leading `SystemMessage` was moved to the top-level `system` \
                             field and now applies to the entire conversation. Converse sends a \
                             system message in place only after a human or tool message and \
                             before an AI message (model: '{model_id}')."
                        );
                    }
                    bedrock_system.extend(content);
                }
            }
            Kind::Tool => {
                let mut current = match out.last() {
                    Some(last) if str_of(last.get("role")) == "user" => {
                        out.pop().unwrap_or_else(|| json!({"role": "user", "content": []}))
                    }
                    _ => json!({"role": "user", "content": []}),
                };
                let hoist_images =
                    !provider.is_empty() && !["anthropic", "amazon", "meta"].contains(&provider);
                let mut special = Vec::new();
                let mut images = Vec::new();
                let mut result = Vec::new();
                for block in content {
                    if is_cache_point(&block) {
                        special.push(block);
                    } else if hoist_images && block.get("image").is_some() {
                        images.push(block);
                    } else {
                        result.push(block);
                    }
                }
                if let Some(Value::Array(existing)) = current.get_mut("content") {
                    existing.push(json!({"toolResult": {
                        "content": empty_content_fallback(result),
                        "toolUseId": message.tool_call_id,
                        "status": message.status,
                    }}));
                    existing.extend(images);
                    existing.extend(special);
                }
                out.push(current);
            }
        }
    }
    if out.is_empty() {
        out.push(json!({"role": "user", "content": [{"text": EMPTY_CONTENT}]}));
    }
    make_tool_use_names_valid(&mut out);
    Ok(Converted { messages: out, system: bedrock_system })
}

/// `_empty_content_fallback`.
fn empty_content_fallback(blocks: Vec<Value>) -> Vec<Value> {
    if blocks.is_empty() { vec![json!({"text": EMPTY_CONTENT})] } else { blocks }
}

/// `_is_cache_point`.
pub(crate) fn is_cache_point(block: &Value) -> bool {
    block
        .get("cachePoint")
        .is_some_and(|c| !c.is_null() && c.get("type").is_some_and(|t| !t.is_null()))
}

/// `_upsert_tool_calls_to_bedrock_content`.
fn upsert_tool_calls(
    mut content: Vec<Value>,
    tool_calls: &[(String, String, Value)],
) -> Vec<Value> {
    if !tool_calls.is_empty() && content == [json!({"text": EMPTY_CONTENT})] {
        content.clear();
    }
    let existing = content.len();
    for (id, name, args) in tool_calls {
        let found = content[..existing].iter_mut().find(|b| {
            b.get("toolUse").and_then(|t| t.get("toolUseId")).and_then(Value::as_str)
                == Some(id.as_str())
        });
        match found.and_then(|b| b.get_mut("toolUse")).and_then(Value::as_object_mut) {
            Some(tool_use) => {
                tool_use.insert("input".into(), args.clone());
                tool_use.insert("name".into(), Value::String(name.clone()));
            }
            None => content.push(json!({"toolUse": {
                "toolUseId": id, "input": args, "name": name,
            }})),
        }
    }
    content
}

/// `_make_tool_use_names_valid`: names may only have `[a-zA-Z0-9_-]`, at
/// most 64 of them.
fn make_tool_use_names_valid(messages: &mut [Value]) {
    for message in messages {
        let Some(Value::Array(content)) = message.get_mut("content") else { continue };
        for block in content {
            let Some(Value::String(name)) =
                block.get_mut("toolUse").and_then(|t| t.get_mut("name"))
            else {
                continue;
            };
            let mut valid: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                .take(64)
                .collect();
            if valid.is_empty() {
                valid.push('_');
            }
            *name = valid;
        }
    }
}

/// `is_data_content_block` of LangChain, on a snake case block.
fn is_data_content_block(block: &Value) -> bool {
    let kind = str_of(block.get("type"));
    if !["image", "video", "audio", "text-plain", "file"].contains(&kind) {
        return false;
    }
    if ["url", "base64", "file_id", "text"].iter().any(|k| block.get(*k).is_some()) {
        return true;
    }
    // `url` and `text` sources need `url`, found above.
    match str_of(block.get("source_type")) {
        "base64" => block.get("data").is_some(),
        "id" => block.get("id").is_some(),
        _ => false,
    }
}

/// `_mime_type_to_format`.
fn mime_type_to_format(mime: &str) -> Result<String> {
    let Some((_, subtype)) = mime.split_once('/') else {
        return Err(Error::InvalidInput(format!(
            "Invalid MIME type format: {mime}. Expected format: 'type/subtype'"
        )));
    };
    if let Some((_, format)) = MIME_TO_FORMAT.iter().find(|(m, _)| *m == mime) {
        return Ok((*format).to_owned());
    }
    if MIME_TO_FORMAT.iter().any(|(_, f)| *f == subtype) {
        return Ok(subtype.to_owned());
    }
    Err(Error::InvalidInput(format!(
        "Unsupported MIME type: {mime}. Please refer to the Bedrock Converse API documentation \
         for supported formats."
    )))
}

/// Base64 as botocore sends `bytes`: decoded (as Python's lenient
/// `b64decode`) and encoded again.
pub(crate) fn rebase64(data: &str) -> Result<(String, Vec<u8>)> {
    // `binascii.a2b_base64` without strict mode: other characters are
    // skipped, a pad completing a quad ends the data, and a quad left open
    // at the end is an error.
    let mut clean = String::new();
    let mut pads = 0;
    let mut padded_out = false;
    for c in data.chars() {
        if c == '=' {
            let quad = clean.len() % 4;
            if quad >= 2 {
                pads += 1;
                if quad + pads >= 4 {
                    padded_out = true;
                    break;
                }
            }
        } else if c.is_ascii_alphanumeric() || matches!(c, '+' | '/') {
            clean.push(c);
        }
    }
    if !padded_out && !clean.len().is_multiple_of(4) {
        return Err(Error::InvalidInput(if clean.len() % 4 == 1 {
            format!(
                "Invalid base64-encoded string: number of data characters ({}) cannot be 1 more \
                 than a multiple of 4",
                clean.len()
            )
        } else {
            "Incorrect padding".to_owned()
        }));
    }
    // Python ignores the unused bits of the last character.
    const LENIENT: base64::engine::GeneralPurpose = base64::engine::GeneralPurpose::new(
        &base64::alphabet::STANDARD,
        base64::engine::GeneralPurposeConfig::new().with_decode_allow_trailing_bits(true),
    );
    let padded = format!("{clean}{}", "=".repeat((4 - clean.len() % 4) % 4));
    let bytes = LENIENT
        .decode(padded)
        .map_err(|e| Error::InvalidInput(format!("Incorrect base64 data: {e}")))?;
    Ok((STANDARD.encode(&bytes), bytes))
}

/// `_fallback_document_name`.
fn fallback_document_name(bytes: &[u8], names: &mut HashMap<String, u32>) -> String {
    let digest = Sha256::digest(bytes);
    let name: String =
        digest.iter().map(|b| format!("{b:02x}")).collect::<String>()[..12].to_owned();
    let count = names.entry(name.clone()).or_insert(0);
    *count += 1;
    if *count == 1 { name } else { format!("{name}-{count}") }
}

/// `_format_data_content_block` of a camel case block.
fn format_data_content_block(block: &Value, names: &mut HashMap<String, u32>) -> Result<Value> {
    let kind = str_of(block.get("type"));
    let (label, key) = match kind {
        "image" => ("Image", "image"),
        "video" => ("Video", "video"),
        "file" => ("File", "document"),
        other => {
            return Err(Error::InvalidInput(format!(
                "Unsupported data content block type: '{other}'. Supported types are: 'image', \
                 'file', 'video'."
            )));
        }
    };
    if block.get("base64").is_none() && str_of(block.get("sourceType")) != "base64" {
        return Err(Error::InvalidInput(format!(
            "{label} data only supported through in-line base64 format."
        )));
    }
    let Some(mime) = block.get("mimeType").and_then(Value::as_str) else {
        return Err(Error::InvalidInput("mime_type key is required for base64 data.".into()));
    };
    let data = block
        .get("base64")
        .or_else(|| block.get("data"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let (data, bytes) = rebase64(data)?;
    if key != "document" {
        return Ok(single(
            key,
            json!({"format": mime_type_to_format(mime)?, "source": {"bytes": data}}),
        ));
    }
    let format = if !MIME_TO_FORMAT.iter().any(|(m, _)| *m == mime)
        && (mime.starts_with("text/") || mime == "application/xml")
    {
        "txt".to_owned()
    } else {
        mime_type_to_format(mime)?
    };
    let mut document = Map::new();
    document.insert("format".into(), Value::String(format));
    document.insert("source".into(), json!({"bytes": data}));
    if let Some(citations) = block.get("citations").filter(|c| truthy(Some(c))) {
        document.insert("citations".into(), citations.clone());
    }
    // `name`, `filename` (OpenAI's), then a `name` in truthy `metadata`
    // or `extras`, then `filename` in `extras`.
    let in_truthy = |key: &str, field: &str| {
        block.get(key).filter(|m| truthy(Some(m))).and_then(|m| m.get(field)).cloned()
    };
    let name = block
        .get("name")
        .filter(|n| truthy(Some(n)))
        .or_else(|| block.get("filename").filter(|n| truthy(Some(n))))
        .cloned()
        .or_else(|| in_truthy("metadata", "name"))
        .or_else(|| in_truthy("extras", "name"))
        .or_else(|| in_truthy("extras", "filename"));
    let name = match name {
        Some(name) => name,
        None => {
            tracing::warn!(
                "Bedrock Converse may require a filename for file inputs. Specify a filename in \
                 the content block: {{'type': 'file', 'mime_type': 'application/pdf', 'base64': \
                 '...', 'name': 'my-pdf'}}"
            );
            Value::String(fallback_document_name(&bytes, names))
        }
    };
    document.insert("name".into(), name);
    Ok(single("document", Value::Object(document)))
}

/// `_format_search_result_block`.
fn format_search_result_block(block: &Value) -> Result<Value> {
    let mut content = Vec::new();
    for item in block.get("content").and_then(Value::as_array).into_iter().flatten() {
        let kind = item.get("type").and_then(Value::as_str).unwrap_or("text");
        match item.get("text") {
            Some(text) if item.is_object() && kind == "text" => content.push(json!({"text": text})),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "search_result 'content' items must be text blocks ({{\"type\": \"text\", \
                     \"text\": ...}}); got: {item}"
                )));
            }
        }
    }
    let mut result = Map::new();
    result.insert("source".into(), required(block, "source")?.clone());
    result.insert("title".into(), required(block, "title")?.clone());
    result.insert("content".into(), Value::Array(content));
    if let Some(enabled) = block.get("citations").and_then(|c| c.get("enabled")) {
        result.insert("citations".into(), json!({"enabled": enabled}));
    }
    Ok(single("searchResult", Value::Object(result)))
}

/// `block[key]` of Python: a missing key is an error.
fn required<'a>(block: &'a Value, key: &str) -> Result<&'a Value> {
    block.get(key).ok_or_else(|| Error::InvalidInput(format!("KeyError: '{key}'")))
}

/// `_tool_input_to_bedrock`.
fn tool_input_to_bedrock(input: Option<&Value>) -> Value {
    match input {
        Some(Value::String(text)) if text.is_empty() => json!({}),
        Some(Value::String(text)) => match parse_partial_json(text) {
            Ok(value) if langchain_core::utils::python::is_dict(&value) => value,
            _ => json!({}),
        },
        Some(other) => other.clone(),
        None => Value::Null,
    }
}

/// `_inline_reasoning_tags`: Nova 1 models write their reasoning inline.
pub(crate) fn inline_reasoning_tags(
    provider: &str,
    model_id: &str,
) -> Option<(&'static str, &'static str)> {
    let model = model_id.to_lowercase();
    (provider == "amazon" && model.contains("nova") && !model.contains("nova-2"))
        .then_some(("<thinking>", "</thinking>"))
}

/// `_bedrock_reasoning_block`: reasoning sent back, where the model takes it.
fn bedrock_reasoning_block(reasoning: &Value, model_id: &str) -> Option<Value> {
    let model = model_id.to_lowercase();
    let provider = model.split('.').next().unwrap_or_default();
    if model.contains("deepseek.r1") || inline_reasoning_tags(provider, &model).is_some() {
        return None;
    }
    if let Some(redacted) = reasoning.get("redactedContent").filter(|r| truthy(Some(r))) {
        return Some(json!({"reasoningContent": {"redactedContent": redacted}}));
    }
    let text = str_of(reasoning.get("text"));
    let signature = str_of(reasoning.get("signature"));
    if signature.is_empty()
        && (text.is_empty() || !UNSIGNED_REASONING_MODELS.iter().any(|m| model.contains(m)))
    {
        return None;
    }
    let mut reasoning_text = Map::new();
    reasoning_text.insert("text".into(), text.into());
    if !signature.is_empty() {
        reasoning_text.insert("signature".into(), signature.into());
    }
    Some(json!({"reasoningContent": {"reasoningText": reasoning_text}}))
}

/// `_bedrock_non_standard_content_blocks`.
fn non_standard_blocks(value: &Value) -> Option<Vec<Value>> {
    let object = value.as_object().filter(|o| !o.is_empty())?;
    if !object.keys().all(|k| BEDROCK_CONTENT_BLOCK_KEYS.contains(&k.as_str())) {
        return None;
    }
    Some(object.iter().map(|(k, v)| single(k, v.clone())).collect())
}

/// `_dropped_block_key`: a `non_standard` block is keyed on its payload's
/// own type, so each kind of provider block is reported once.
fn dropped_block_key(block: &Value) -> String {
    let kind = str_of(block.get("type"));
    if kind != "non_standard" {
        return kind.to_owned();
    }
    let value = block.get("value");
    let inner = match value.and_then(|v| v.get("type")) {
        Some(Value::String(inner)) if value.is_some_and(Value::is_object) => inner.clone(),
        _ => crate::util::py_type_name(value.unwrap_or(&Value::Null)).to_owned(),
    };
    format!("non_standard:{inner}")
}

/// `_log_dropped_block`: the block at debug level, and a warning once per
/// kind of block in the process (`_warn_dropped_block_type`).
fn log_dropped_block(block: &Value) {
    static WARNED: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<String>>> =
        std::sync::OnceLock::new();
    tracing::debug!("Dropping unsupported content block: {block}");
    let key = dropped_block_key(block);
    let first = WARNED
        .get_or_init(Default::default)
        .lock()
        .map(|mut warned| warned.insert(key.clone()))
        .unwrap_or(true);
    if first {
        tracing::warn!(
            "Dropping unsupported content block of type '{key}': Bedrock has no equivalent, so \
             it cannot be sent. Further blocks of this type are logged at debug level."
        );
    }
}

/// `_lc_content_to_bedrock`.
fn lc_content_to_bedrock(
    content: &Content,
    drop_unsupported: bool,
    model_id: &str,
    names: &mut HashMap<String, u32>,
) -> Result<Vec<Value>> {
    let blocks = match content {
        Content::Str(text) if text.trim().is_empty() => {
            return Ok(vec![json!({"text": EMPTY_CONTENT})]);
        }
        Content::Str(text) => return Ok(vec![json!({"text": text})]),
        Content::List(blocks) if blocks.is_empty() => {
            vec![json!({"type": "text", "text": EMPTY_CONTENT})]
        }
        Content::List(blocks) => blocks.clone(),
    };
    let blocks = snake_to_camel_keys(&Value::Array(blocks), &["json"]);
    let mut out = Vec::new();
    for block in blocks.as_array().into_iter().flatten() {
        if let Value::String(text) = block {
            out.push(json!({"text": text}));
            continue;
        }
        let Some(kind) = block.get("type") else {
            out.push(block.clone());
            continue;
        };
        if is_data_content_block(&camel_to_snake_keys(block, &[])) {
            out.push(format_data_content_block(block, names)?);
            continue;
        }
        let kind = kind.as_str().unwrap_or_default();
        match kind {
            "text" => {
                let text = str_of(Some(required(block, "text")?));
                if text.trim().is_empty() {
                    out.push(json!({"text": EMPTY_CONTENT}));
                    continue;
                }
                let text_block = json!({"text": text});
                let citations = block.get("citations").and_then(Value::as_array);
                let with_source = citations
                    .is_some_and(|c| c.first().is_some_and(|f| f.get("sourceContent").is_some()));
                match citations.filter(|c| !c.is_empty() && with_source) {
                    Some(citations) => {
                        let kept: Vec<Value> = citations
                            .iter()
                            .filter(|c| {
                                c.get("location")
                                    .is_none_or(|l| l.get("searchResultLocation").is_none())
                            })
                            .cloned()
                            .collect();
                        if !kept.is_empty() && kept.iter().all(|c| c.get("sourceContent").is_some())
                        {
                            out.push(json!({"citationsContent": {
                                "content": [text_block], "citations": kept,
                            }}));
                        } else {
                            out.push(text_block);
                        }
                    }
                    None => out.push(text_block),
                }
            }
            "image" => match block.get("image") {
                Some(image) => out.push(json!({"image": image})),
                None => {
                    let source = required(block, "source")?;
                    let format = mime_type_to_format(str_of(Some(required(source, "mediaType")?)))?;
                    let (data, _) = rebase64(str_of(Some(required(source, "data")?)))?;
                    out.push(json!({"image": {"format": format, "source": {"bytes": data}}}));
                }
            },
            "image_url" => {
                let url = required(required(block, "imageUrl")?, "url")?;
                out.push(single("image", format_data_url(str_of(Some(url)), "image")?));
            }
            "video" => {
                if let Some(video) = block.get("video") {
                    out.push(json!({"video": video}));
                } else {
                    let source = required(block, "source")?;
                    // Any other source type adds nothing, as in Python.
                    match str_of(Some(required(source, "type")?)) {
                        "base64" => {
                            let format =
                                mime_type_to_format(str_of(Some(required(source, "mediaType")?)))?;
                            let (data, _) = rebase64(str_of(Some(required(source, "data")?)))?;
                            out.push(
                                json!({"video": {"format": format, "source": {"bytes": data}}}),
                            );
                        }
                        "s3Location" => {
                            let format =
                                mime_type_to_format(str_of(Some(required(source, "mediaType")?)))?;
                            let data = required(source, "data")?;
                            out.push(
                                json!({"video": {"format": format, "source": {"s3Location": data}}}),
                            );
                        }
                        _ => {}
                    }
                }
            }
            "video_url" => {
                let url = required(required(block, "videoUrl")?, "url")?;
                out.push(single("video", format_data_url(str_of(Some(url)), "video")?));
            }
            "document" => out.push(json!({"document": required(block, "document")?})),
            "search_result" => out.push(format_search_result_block(block)?),
            "invalid_tool_call" => {
                let id = str_of(block.get("id"));
                let name = str_of(block.get("name"));
                if !id.is_empty() && !name.is_empty() {
                    out.push(json!({"toolUse": {"toolUseId": id, "input": {}, "name": name}}));
                }
            }
            "tool_use" | "server_tool_use" => {
                let input = tool_input_to_bedrock(Some(required(block, "input")?));
                out.push(json!({"toolUse": {
                    "toolUseId": required(block, "id")?,
                    "input": input,
                    "name": required(block, "name")?,
                }}));
            }
            "tool_call" => out.push(json!({"toolUse": {
                "toolUseId": or_default(block.get("id"), json!("")),
                "input": or_default(block.get("args"), json!({})),
                "name": block.get("name").cloned().unwrap_or_else(|| json!("")),
            }})),
            "tool_result" | "server_tool_result" => {
                let tool_use_id = required(block, "toolUseId")?;
                let inner = match required(block, "content")? {
                    Value::String(text) => Content::Str(text.clone()),
                    Value::Array(items) => Content::List(items.clone()),
                    other => {
                        return Err(Error::InvalidInput(format!(
                            "Unsupported tool_result content:\n{other}"
                        )));
                    }
                };
                let content = lc_content_to_bedrock(&inner, drop_unsupported, model_id, names)?;
                out.push(json!({"toolResult": {
                    "toolUseId": tool_use_id,
                    "content": empty_content_fallback(content),
                    "status": if truthy(block.get("isError")) { "error" } else { "success" },
                }}));
            }
            "json" => out.push(json!({"json": required(block, "json")?})),
            "guard_content" => {
                out.push(json!({"guardContent": {"text": {"text": required(block, "text")?}}}));
            }
            "thinking" => {
                // `block.get("thinking", "")`: a present `None` stays `None`.
                let reasoning = json!({
                    "text": block.get("thinking").cloned().unwrap_or_else(|| "".into()),
                    "signature": block.get("signature").cloned().unwrap_or_else(|| "".into()),
                });
                out.extend(bedrock_reasoning_block(&reasoning, model_id));
            }
            "reasoning_content" => {
                let reasoning = block.get("reasoningContent").cloned().unwrap_or_else(|| json!({}));
                out.extend(bedrock_reasoning_block(&reasoning, model_id));
            }
            "non_standard" if block.get("value").is_some() => {
                let value = block.get("value").cloned().unwrap_or(Value::Null);
                match non_standard_blocks(&value) {
                    Some(native) => out.extend(native),
                    None if !drop_unsupported => out.push(value),
                    None => log_dropped_block(block),
                }
            }
            // A well-formed block with no Bedrock equivalent is dropped from
            // an assistant turn; a non-string `type`, or a `non_standard`
            // block without a `value`, is a bug and raises.
            _ if drop_unsupported
                && block.get("type").is_some_and(Value::is_string)
                && kind != "non_standard" =>
            {
                log_dropped_block(block);
            }
            _ => {
                return Err(Error::InvalidInput(format!(
                    "Unsupported content block type:\n{block}"
                )));
            }
        }
    }
    out.retain(|b| b.get("text").is_none_or(|t| truthy(Some(t))));
    Ok(out)
}

/// `_format_openai_image_url` and `_format_openai_video_url`.
fn format_data_url(url: &str, kind: &str) -> Result<Value> {
    let prefix = format!("data:{kind}/");
    // `^data:{kind}/(.+);base64,(.+)$`: `.` stops at a newline, `$` also
    // matches before a final one, and the greedy media type takes the last
    // `;base64,`.
    let url = url.strip_suffix('\n').unwrap_or(url);
    let parsed = url
        .strip_prefix(&prefix)
        .filter(|rest| !rest.contains('\n'))
        .and_then(|rest| rest.rsplit_once(";base64,"));
    match parsed {
        Some((media_type, data)) if !media_type.is_empty() && !data.is_empty() => {
            let (data, _) = rebase64(data)?;
            Ok(json!({"format": media_type, "source": {"bytes": data}}))
        }
        _ => Err(Error::InvalidInput(if kind == "image" {
            "The image URL provided is not supported. Expected image URL format is \
             base64-encoded images. Example: data:image/png;base64,'/9j/4AAQSk'..."
                .into()
        } else {
            "The video URL provided is not supported. Expected video URL format is \
             base64-encoded video. Example: data:video/mp4;base64,'/9j/4AAQSk'..."
                .into()
        })),
    }
}

/// `_has_tool_use_or_result_blocks`.
pub(crate) fn has_tool_blocks(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m.get("content").and_then(Value::as_array).is_some_and(|c| {
            c.iter().any(|b| b.get("toolUse").is_some() || b.get("toolResult").is_some())
        })
    })
}

/// `_convert_tool_blocks_to_text`.
pub(crate) fn tool_blocks_to_text(messages: Vec<Value>) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(messages.len());
    for message in messages {
        let mut content = Vec::new();
        for block in message.get("content").and_then(Value::as_array).into_iter().flatten() {
            if let Some(tool_use) = block.get("toolUse") {
                let name = tool_use.get("name").and_then(Value::as_str).unwrap_or("function");
                let input = tool_use.get("input").cloned().unwrap_or_else(|| json!({}));
                let text = if truthy(Some(&input)) {
                    format!(
                        "[Called {name} with parameters: {}]",
                        crate::util::py_dumps(&input, false)?
                    )
                } else {
                    format!("[Called {name}]")
                };
                content.push(json!({"text": text}));
            } else if let Some(result) = block.get("toolResult") {
                let mut parts = String::new();
                for item in result.get("content").and_then(Value::as_array).into_iter().flatten() {
                    if let Some(text) = item.get("text") {
                        parts.push_str(str_of(Some(text)));
                    } else if let Some(json) = item.get("json") {
                        parts.push_str(&crate::util::py_dumps(json, false)?);
                    }
                }
                if !parts.trim().is_empty() {
                    content.push(json!({"text": format!("[Tool output: {parts}]")}));
                }
            } else {
                content.push(block.clone());
            }
        }
        out.push(json!({"role": message.get("role"), "content": content}));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn names_documents_by_hash_and_formats_mime_types() {
        let mut names = HashMap::new();
        let first = fallback_document_name(b"abc", &mut names);
        assert_eq!(first, "ba7816bf8f01");
        assert_eq!(fallback_document_name(b"abc", &mut names), "ba7816bf8f01-2");
        assert_eq!(mime_type_to_format("image/png").unwrap(), "png");
        assert_eq!(mime_type_to_format("video/three_gp").unwrap(), "three_gp");
        assert!(mime_type_to_format("png").is_err());
        assert!(mime_type_to_format("audio/ogg").is_err());
    }

    fn convert(blocks: Value, drop_unsupported: bool) -> Result<Vec<Value>> {
        let blocks = blocks.as_array().cloned().unwrap();
        lc_content_to_bedrock(&Content::List(blocks), drop_unsupported, "", &mut HashMap::new())
    }

    #[test]
    fn malformed_blocks_raise_even_on_assistant_turns() {
        // A well-formed foreign block is dropped from an assistant turn.
        assert_eq!(convert(json!([{"type": "foo"}, "hi"]), true).unwrap(), [json!({"text": "hi"})]);
        // A `non_standard` block without `value` and a non-string type raise.
        let err = convert(json!([{"type": "non_standard"}]), true).unwrap_err();
        assert!(err.to_string().contains("Unsupported content block type:\n"), "{err}");
        assert!(convert(json!([{"type": 3}]), true).is_err());
        assert!(convert(json!([{"type": "foo"}]), false).is_err());
        // Missing keys are errors, as Python's `block[key]`.
        assert!(convert(json!([{"type": "document"}]), false).is_err());
        assert!(convert(json!([{"type": "tool_use", "id": "1", "name": "f"}]), false).is_err());
        assert!(
            convert(
                json!([{"type": "image_url", "image_url": "data:image/png;base64,AA=="}]),
                false
            )
            .is_err()
        );
    }

    #[test]
    fn video_with_unknown_source_type_adds_nothing() {
        let out = convert(
            json!([{"type": "video", "source": {"type": "url", "media_type": "bad"}}, "x"]),
            false,
        )
        .unwrap();
        assert_eq!(out, [json!({"text": "x"})]);
        let out = convert(
            json!([{"type": "video", "source": {"type": "s3Location", "media_type": "video/mp4",
                                                "data": {"uri": "s3://b/k"}}}]),
            false,
        )
        .unwrap();
        assert_eq!(
            out,
            [json!({"video": {"format": "mp4", "source": {"s3Location": {"uri": "s3://b/k"}}}})]
        );
    }

    #[test]
    fn base64_is_decoded_as_python_does() {
        // Unpadded data is an error; other characters are skipped; data
        // after the closing pad is ignored; unused bits are ignored.
        assert_eq!(rebase64("YWJj").unwrap().0, "YWJj");
        assert!(rebase64("YWI").unwrap_err().to_string().contains("Incorrect padding"));
        assert!(rebase64("YWJjZ").is_err());
        assert_eq!(rebase64("YW\nI=").unwrap().0, "YWI=");
        assert_eq!(rebase64("YQ==YWJj").unwrap().0, "YQ==");
        assert_eq!(rebase64("YR==").unwrap().0, "YQ==");
        // The greedy media type of the data URL regex takes the last marker.
        assert_eq!(
            format_data_url("data:image/png;base64,x;base64,YQ==", "image").unwrap(),
            json!({"format": "png;base64,x", "source": {"bytes": "YQ=="}})
        );
        assert!(format_data_url("data:image/png;base64,Y\nQ==", "image").is_err());
    }

    #[test]
    fn dropped_block_keys_name_the_payload_type() {
        assert_eq!(dropped_block_key(&json!({"type": "foo"})), "foo");
        assert_eq!(
            dropped_block_key(&json!({"type": "non_standard", "value": {"type": "bar"}})),
            "non_standard:bar"
        );
        assert_eq!(
            dropped_block_key(&json!({"type": "non_standard", "value": [1]})),
            "non_standard:list"
        );
    }
}
