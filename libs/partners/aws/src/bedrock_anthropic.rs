//! The Anthropic Messages API side of `ChatBedrock`: `_format_anthropic_messages`
//! (with `_merge_messages`, `trim_message_whitespace` and
//! `_convert_from_v1_to_anthropic`), `_apply_cache_control_to_messages`,
//! `_citations_enabled`, `get_system_message`, and LangChain's Anthropic
//! block translator for replies kept as content blocks.

use langchain_core::messages::{Annotation, Citation, ContentBlock, ReasoningContent, ToolCall};
use langchain_core::{Error, Message, Result};
use serde_json::{Map, Value, json};

use crate::util::{str_of, truthy};

/// Python message content: a string or a list of blocks.
#[derive(Debug, Clone)]
enum Content {
    Str(String),
    List(Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    System,
    Human,
    Ai,
}

#[derive(Debug, Clone)]
struct Msg {
    role: Role,
    content: Content,
    /// `tool_calls` of an AI message, as Anthropic `tool_use` blocks.
    tool_calls: Vec<Value>,
    /// `additional_kwargs["thinking"]` of an AI message.
    thinking: Option<Value>,
}

/// A block as the dict a Python caller would have written: a
/// non-standard block's value, `extras` (such as `cache_control`) on the
/// block itself, and an image URL as an OpenAI `image_url` block.
fn raw_block(block: &ContentBlock) -> Result<Value> {
    if let ContentBlock::NonStandard { value, .. } = block {
        return Ok(value.clone());
    }
    if let ContentBlock::Image(data) = block
        && data.base64.is_none()
        && let Some(url) = &data.url
    {
        return Ok(json!({"type": "image_url", "image_url": {"url": url}}));
    }
    let mut value = serde_json::to_value(block).map_err(|e| Error::InvalidInput(e.to_string()))?;
    if let Value::Object(object) = &mut value
        && let Some(Value::Object(extras)) = object.shift_remove("extras")
    {
        for (key, item) in extras {
            object.entry(key).or_insert(item);
        }
    }
    Ok(value)
}

fn raw_content(blocks: &[ContentBlock]) -> Result<Content> {
    match blocks {
        [ContentBlock::Text { text, annotations, extras, .. }]
            if annotations.is_empty() && extras.is_empty() =>
        {
            Ok(Content::Str(text.clone()))
        }
        [] => Ok(Content::Str(String::new())),
        blocks => Ok(Content::List(blocks.iter().map(raw_block).collect::<Result<_>>()?)),
    }
}

/// `_convert_annotation_from_v1_to_anthropic`.
fn annotation_from_v1(annotation: &Value) -> Value {
    let kind = str_of(annotation.get("type"));
    if kind == "non_standard_annotation" {
        return annotation.get("value").cloned().unwrap_or(Value::Null);
    }
    if kind != "citation" {
        return annotation.clone();
    }
    let empty = Map::new();
    let extras = annotation.get("extras").and_then(Value::as_object).unwrap_or(&empty);
    let cited = annotation.get("cited_text").filter(|c| truthy(Some(c))).cloned();
    let title = annotation.get("title").cloned().unwrap_or(Value::Null);
    let mut out = Map::new();
    if annotation.get("url").is_some() {
        if let Some(cited) = cited {
            out.insert("cited_text".into(), cited);
        }
        if let Some(index) = extras.get("encrypted_index") {
            out.insert("encrypted_index".into(), index.clone());
        }
        out.insert("title".into(), title);
        out.insert("type".into(), "web_search_result_location".into());
        out.insert("url".into(), annotation.get("url").cloned().unwrap_or(Value::Null));
        for (k, v) in extras {
            out.entry(k.clone()).or_insert_with(|| v.clone());
        }
        return Value::Object(out);
    }
    let overwrite = |out: &mut Map<String, Value>| {
        for (k, v) in extras {
            out.insert(k.clone(), v.clone());
        }
    };
    if extras.contains_key("start_char_index") || extras.contains_key("start_page_number") {
        let kind =
            if extras.contains_key("start_char_index") { "char_location" } else { "page_location" };
        out.insert("type".into(), kind.into());
        if let Some(cited) = cited {
            out.insert("cited_text".into(), cited);
        }
        out.insert("document_title".into(), title);
        overwrite(&mut out);
        return Value::Object(out);
    }
    if extras.contains_key("search_result_index") {
        out.insert("type".into(), "search_result_location".into());
        if let Some(cited) = cited {
            out.insert("cited_text".into(), cited);
        }
        out.insert("title".into(), title);
        overwrite(&mut out);
        return Value::Object(out);
    }
    if extras.contains_key("start_block_index") {
        if let Some(cited) = cited {
            out.insert("cited_text".into(), cited);
        }
        if let Some(index) = extras.get("document_index") {
            out.insert("document_index".into(), index.clone());
        }
        out.insert("document_title".into(), title);
        for (k, v) in extras {
            out.entry(k.clone()).or_insert_with(|| v.clone());
        }
        out.insert("type".into(), "content_block_location".into());
        return Value::Object(out);
    }
    annotation.clone()
}

/// `_convert_from_v1_to_anthropic`.
///
/// Only Bedrock's own reasoning becomes `thinking`; a `reasoning` block of
/// any other provider is sent as it is, and the API rejects it, as under
/// Python.
fn from_v1(content: Vec<Value>, model_provider: Option<&str>) -> Result<Vec<Value>> {
    let bedrock = model_provider == Some("bedrock");
    content
        .into_iter()
        .map(|block| {
            Ok(match str_of(block.get("type")) {
                "text" => {
                    if bedrock && let Some(annotations) = block.get("annotations") {
                        let mut out = Map::new();
                        out.insert("type".into(), "text".into());
                        let citations: Vec<Value> = annotations
                            .as_array()
                            .into_iter()
                            .flatten()
                            .map(annotation_from_v1)
                            .collect();
                        out.insert("citations".into(), Value::Array(citations));
                        if let Some(text) = block.get("text") {
                            out.insert("text".into(), text.clone());
                        }
                        Value::Object(out)
                    } else {
                        json!({"text": block.get("text").cloned().unwrap_or_else(|| "".into()),
                           "type": "text"})
                    }
                }
                "tool_call" => json!({
                    "type": "tool_use",
                    "name": block.get("name").cloned().unwrap_or_else(|| "".into()),
                    "input": block.get("args").cloned().unwrap_or_else(|| json!({})),
                    "id": block.get("id").cloned().unwrap_or_else(|| "".into()),
                }),
                "tool_call_chunk" => {
                    // `isinstance(block["args"], str)`.
                    let input = match block.get("args") {
                        None => return Err(Error::InvalidInput("KeyError: 'args'".into())),
                        Some(Value::String(args)) => {
                            let args = if args.is_empty() { "{}" } else { args.as_str() };
                            langchain_core::output_parsers::loads_strict(args)
                                .unwrap_or_else(|_| json!({}))
                        }
                        Some(args) if truthy(Some(args)) => args.clone(),
                        _ => json!({}),
                    };
                    json!({
                        "type": "tool_use",
                        "name": block.get("name").cloned().unwrap_or_else(|| "".into()),
                        "input": input,
                        "id": block.get("id").cloned().unwrap_or_else(|| "".into()),
                    })
                }
                "reasoning" if bedrock => {
                    let mut out = Map::new();
                    if let Some(reasoning) = block.get("reasoning") {
                        out.insert("thinking".into(), reasoning.clone());
                    }
                    out.insert("type".into(), "thinking".into());
                    if let Some(signature) = block
                        .get("extras")
                        .and_then(|e| e.get("signature"))
                        .filter(|s| truthy(Some(s)))
                    {
                        out.insert("signature".into(), signature.clone());
                    }
                    Value::Object(out)
                }
                "non_standard" if bedrock && block.get("value").is_some() => {
                    block.get("value").cloned().unwrap_or(Value::Null)
                }
                _ => block,
            })
        })
        .collect()
}

/// `_lc_tool_calls_to_anthropic_tool_use_blocks`.
fn tool_use(call: &ToolCall) -> Value {
    json!({"type": "tool_use", "name": call.name, "input": call.args, "id": call.id})
}

fn to_msg(message: &Message) -> Result<Option<Msg>> {
    let base = |role, content| Msg { role, content, tool_calls: Vec::new(), thinking: None };
    Ok(Some(match message {
        Message::System { content, content_blocks, list_content, .. } => {
            let content = if content_blocks.is_empty() && !list_content {
                Content::Str(content.clone())
            } else {
                raw_content(content_blocks)?
            };
            base(Role::System, content)
        }
        // No blocks is Python's empty list (`Message::human("")` is the
        // empty string).
        Message::Human { content, .. } if content.is_empty() => {
            base(Role::Human, Content::List(Vec::new()))
        }
        Message::Human { content, .. } => base(Role::Human, raw_content(content)?),
        Message::Tool(tool) => {
            // `_merge_messages`: a tool message becomes a human message.
            let content = if !tool.is_multimodal() {
                Content::Str(tool.content.clone())
            } else {
                raw_content(&tool.content_blocks)?
            };
            match content {
                Content::List(blocks)
                    if blocks.iter().all(|b| str_of(b.get("type")) == "tool_result") =>
                {
                    base(Role::Human, Content::List(blocks))
                }
                content => {
                    let content = match content {
                        Content::Str(s) => Value::String(s),
                        Content::List(l) => Value::Array(l),
                    };
                    base(
                        Role::Human,
                        Content::List(vec![json!({"type": "tool_result", "content": content,
                                                  "tool_use_id": tool.tool_call_id})]),
                    )
                }
            }
        }
        Message::Ai(ai) => {
            let model_provider = ai.response_metadata.get("model_provider").and_then(Value::as_str);
            let content = match raw_content(&ai.content)? {
                Content::List(_) => {
                    let metadata = |key| ai.response_metadata.get(key).and_then(Value::as_str);
                    // Messages here hold v1 blocks. Marked `output_version:
                    // "v1"`, they did in Python too; else Python's content was
                    // the provider's own (v0) form. Its text and tool calls
                    // translate alike, its reasoning does not.
                    let blocks = if metadata("output_version") == Some("v1")
                        || model_provider == Some("bedrock")
                    {
                        ai.content
                            .iter()
                            .map(|b| {
                                serde_json::to_value(b)
                                    .map_err(|e| Error::InvalidInput(e.to_string()))
                            })
                            .collect::<Result<Vec<_>>>()?
                    } else {
                        langchain_core::messages::python_v0_blocks(&ai.content, model_provider)?
                    };
                    Content::List(from_v1(blocks, model_provider)?)
                }
                text => text,
            };
            Msg {
                role: Role::Ai,
                content,
                tool_calls: ai.tool_calls().map(tool_use).collect(),
                thinking: ai.additional_kwargs.get("thinking").cloned(),
            }
        }
        Message::Remove(_) => return Ok(None),
    }))
}

/// `_merge_messages`: runs of system or human messages become one.
fn merge(messages: Vec<Msg>) -> Vec<Msg> {
    let mut merged: Vec<Msg> = Vec::new();
    for current in messages {
        if let Some(last) = merged.last_mut()
            && last.role == current.role
            && current.role != Role::Ai
        {
            let mut list = match std::mem::replace(&mut last.content, Content::List(Vec::new())) {
                Content::Str(s) => vec![json!({"type": "text", "text": s})],
                Content::List(l) => l,
            };
            match current.content {
                Content::Str(s) => list.push(json!({"type": "text", "text": s})),
                Content::List(l) => list.extend(l),
            }
            last.content = Content::List(list);
        } else {
            merged.push(current);
        }
    }
    merged
}

/// `is_data_content_block` of langchain-core.
fn is_data_content_block(block: &Value) -> bool {
    if !["image", "video", "audio", "text-plain", "file"].contains(&str_of(block.get("type"))) {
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

/// `_format_data_content_block` of `ChatBedrock`.
fn format_data_content_block(block: &Value) -> Result<Value> {
    let base64 = block.get("base64").is_some() || str_of(block.get("source_type")) == "base64";
    let data = block
        .get("base64")
        .filter(|b| truthy(Some(b)))
        .or_else(|| block.get("data"))
        .cloned()
        .unwrap_or_else(|| "".into());
    match str_of(block.get("type")) {
        "image" => {
            if !base64 {
                return Err(Error::InvalidInput(
                    "Image data only supported through in-line base64 format.".into(),
                ));
            }
            let Some(mime) = block.get("mime_type") else {
                return Err(Error::InvalidInput(
                    "mime_type key is required for base64 data.".into(),
                ));
            };
            Ok(json!({"type": "image",
                      "source": {"type": "base64", "media_type": mime, "data": data}}))
        }
        "file" => {
            if !base64 {
                return Err(Error::InvalidInput(
                    "File data only supported through in-line base64 format.".into(),
                ));
            }
            let mime = block
                .get("mime_type")
                .filter(|m| truthy(Some(m)))
                .cloned()
                .unwrap_or_else(|| "application/pdf".into());
            Ok(json!({"type": "document",
                      "source": {"type": "base64", "media_type": mime, "data": data}}))
        }
        other => Err(Error::InvalidInput(format!("Blocks of type {other} not supported."))),
    }
}

/// `_format_image`: `^data:(?P<media_type>image/.+);base64,(?P<data>.+)$`.
/// `.` stops at a newline and `$` also matches before a final one; the
/// greedy media type takes the last `;base64,` that leaves some data.
fn format_image(url: &str) -> Result<Value> {
    let parsed = url
        .strip_suffix('\n')
        .unwrap_or(url)
        .strip_prefix("data:image/")
        .filter(|rest| !rest.contains('\n'))
        .and_then(|rest| {
            rest.rmatch_indices(";base64,").find_map(|(at, sep)| {
                let (subtype, data) = (&rest[..at], &rest[at + sep.len()..]);
                (!subtype.is_empty() && !data.is_empty()).then_some((subtype, data))
            })
        });
    match parsed {
        Some((subtype, data)) => {
            Ok(json!({"type": "base64", "media_type": format!("image/{subtype}"), "data": data}))
        }
        None => Err(Error::InvalidInput(
            "Anthropic only supports base64-encoded images currently. Example: \
             data:image/png;base64,'/9j/4AAQSk'..."
                .into(),
        )),
    }
}

/// `item["image_url"]["url"]` of Python: missing keys are errors.
fn image_url_of(item: &Value) -> Result<&str> {
    let url = required(required(item, "image_url")?, "url")?;
    url.as_str().ok_or_else(|| {
        Error::InvalidInput(format!(
            "TypeError: expected string or bytes-like object, got '{}'",
            crate::util::py_type_name(url)
        ))
    })
}

/// `value[key]` of Python: a missing key (or a value that is no dict) is
/// an error.
fn required<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    match value {
        Value::Object(map) => {
            map.get(key).ok_or_else(|| Error::InvalidInput(format!("KeyError: '{key}'")))
        }
        Value::String(_) | Value::Array(_) => {
            Err(Error::InvalidInput("TypeError: string indices must be integers, not 'str'".into()))
        }
        other => Err(Error::InvalidInput(format!(
            "TypeError: '{}' object is not subscriptable",
            crate::util::py_type_name(other)
        ))),
    }
}

/// Python's `str.isspace`, which `strip` and `rstrip` remove: Unicode
/// white space and the separators U+001C to U+001F.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `trim_message_whitespace`: the final AI message without trailing
/// whitespace.
fn trim(messages: &mut [Msg]) {
    let Some(last) = messages.last_mut().filter(|m| m.role == Role::Ai) else { return };
    match &mut last.content {
        Content::Str(text) => *text = text.trim_end_matches(py_space).to_owned(),
        Content::List(blocks) => {
            for block in blocks {
                if str_of(block.get("type")) == "text"
                    && let Some(Value::String(text)) = block.get_mut("text")
                {
                    *text = text.trim_end_matches(py_space).to_owned();
                }
            }
        }
    }
}

fn system_of(content: Content) -> Result<Value> {
    let Content::List(items) = content else {
        let Content::Str(s) = content else { return Ok(Value::Null) };
        return Ok(Value::String(s));
    };
    let mut blocks = Vec::new();
    for item in items {
        match item {
            Value::String(s) => blocks.push(json!({"type": "text", "text": s})),
            Value::Object(item) => {
                if item.get("type").and_then(Value::as_str) != Some("text") {
                    return Err(Error::InvalidInput(
                        "System message content item must be type 'text'".into(),
                    ));
                }
                let Some(text) = item.get("text") else {
                    return Err(Error::InvalidInput(
                        "System message content item must have a 'text' key".into(),
                    ));
                };
                let mut block = json!({"type": "text", "text": text});
                if truthy(item.get("cache_control")) {
                    block["cache_control"] = json!({"type": "ephemeral"});
                }
                blocks.push(block);
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "System message content list must be a string or dict, instead was: {other}"
                )));
            }
        }
    }
    Ok(Value::Array(blocks))
}

/// `_format_anthropic_messages`: the system prompt and the messages of
/// the Messages API.
pub fn format_anthropic_messages(messages: &[Message]) -> Result<(Option<Value>, Vec<Value>)> {
    let mut converted = Vec::with_capacity(messages.len());
    for message in messages {
        converted.extend(to_msg(message)?);
    }
    trim(&mut converted);
    let merged = merge(converted);
    let mut system: Option<Value> = None;
    let mut formatted = Vec::new();
    for message in merged {
        if message.role == Role::System {
            if system.is_some() {
                return Err(Error::InvalidInput(
                    "Received multiple non-consecutive system messages.".into(),
                ));
            }
            system = Some(system_of(message.content)?);
            continue;
        }
        let ai = message.role == Role::Ai;
        let role = if ai { "assistant" } else { "user" };
        let final_content = match message.content {
            Content::List(items) => format_list(items, ai, &message.tool_calls)?,
            Content::Str(text) if ai => {
                let mut list = Vec::new();
                if let Some(Value::Object(thinking)) = &message.thinking
                    && let (Some(text), Some(signature)) =
                        (thinking.get("text"), thinking.get("signature"))
                {
                    list.push(json!({"type": "thinking", "thinking": text,
                                     "signature": signature}));
                }
                if !text.is_empty() {
                    list.push(json!({"type": "text", "text": text}));
                }
                list.extend(message.tool_calls.iter().cloned());
                // Thinking first.
                let (mut first, rest): (Vec<Value>, Vec<Value>) = list.into_iter().partition(|b| {
                    matches!(str_of(b.get("type")), "thinking" | "redacted_thinking")
                });
                first.extend(rest);
                Value::Array(first)
            }
            Content::Str(text) => Value::String(text),
        };
        let final_content = match final_content {
            Value::Array(list) if list.is_empty() => json!([{"type": "text", "text": "."}]),
            other => other,
        };
        formatted.push(json!({"role": role, "content": final_content}));
    }
    Ok((system, formatted))
}

fn format_list(items: Vec<Value>, ai: bool, tool_calls: &[Value]) -> Result<Value> {
    let mut thinking = Vec::new();
    let mut native = Vec::new();
    let mut tools: Vec<Value> = Vec::new();
    for item in items {
        let object = match item {
            Value::String(s) => {
                native.push(json!({"type": "text", "text": s}));
                continue;
            }
            Value::Object(object) => object,
            other => {
                return Err(Error::InvalidInput(format!(
                    "Content items must be str or dict, instead was: {other}"
                )));
            }
        };
        let item = Value::Object(object);
        let Some(kind) = item.get("type") else {
            return Err(Error::InvalidInput("Dict content item must have a type key".into()));
        };
        let kind = kind.as_str().unwrap_or_default().to_owned();
        if is_data_content_block(&item) {
            native.push(format_data_content_block(&item)?);
            continue;
        }
        match kind.as_str() {
            "image_url" => {
                native
                    .push(json!({"type": "image", "source": format_image(image_url_of(&item)?)?}));
            }
            "image" => native.push(item),
            "tool_result" => match required(&item, "content")? {
                Value::Array(list) => {
                    let mut processed = Vec::new();
                    for entry in list {
                        let entry_kind = str_of(entry.get("type"));
                        if entry.is_object() && entry_kind == "image_url" {
                            processed.push(
                                json!({"type": "image", "source": format_image(image_url_of(entry)?)?}),
                            );
                        } else if entry.is_object() && entry_kind == "text" {
                            let kept: Map<String, Value> = entry
                                .as_object()
                                .into_iter()
                                .flatten()
                                .filter(|(k, _)| {
                                    ["type", "text", "cache_control", "citations"]
                                        .contains(&k.as_str())
                                })
                                .map(|(k, v)| (k.clone(), v.clone()))
                                .collect();
                            processed.push(Value::Object(kept));
                        } else if entry.is_object() && is_data_content_block(entry) {
                            processed.push(format_data_content_block(entry)?);
                        } else {
                            processed.push(entry.clone());
                        }
                    }
                    tools.push(json!({
                        "type": "tool_result",
                        "tool_use_id": item.get("tool_use_id").cloned().unwrap_or(Value::Null),
                        "content": processed,
                    }));
                }
                _ => tools.push(item),
            },
            "tool_use" => {
                // Python reads `item["id"]` of AI messages only.
                let id = if ai { required(&item, "id")?.clone() } else { Value::Null };
                let overlapping: Vec<Value> =
                    tool_calls.iter().filter(|c| c.get("id") == Some(&id)).cloned().collect();
                if ai && !overlapping.is_empty() {
                    tools.extend(overlapping);
                } else if let Value::Object(mut object) = item {
                    for key in ["text", "index", "partial_json"] {
                        object.shift_remove(key);
                    }
                    tools.push(Value::Object(object));
                }
            }
            "thinking" | "redacted_thinking" => {
                if let Value::Object(mut object) = item {
                    object.shift_remove("index");
                    if kind == "thinking" && !object.contains_key("thinking") {
                        object.insert("thinking".into(), "".into());
                    }
                    thinking.push(Value::Object(object));
                }
            }
            "text" => {
                let text = str_of(item.get("text"));
                if !text.trim_matches(py_space).is_empty() {
                    let mut block = json!({"type": "text", "text": text});
                    if truthy(item.get("cache_control")) {
                        block["cache_control"] = json!({"type": "ephemeral"});
                    }
                    if let Some(citations) = item.get("citations").filter(|c| truthy(Some(c))) {
                        block["citations"] = citations.clone();
                    }
                    native.push(block);
                }
            }
            _ => tools.push(item),
        }
    }
    if ai && !tool_calls.is_empty() {
        let used: Vec<Value> = tools
            .iter()
            .filter(|b| str_of(b.get("type")) == "tool_use")
            .filter_map(|b| b.get("id").cloned())
            .collect();
        tools.extend(
            tool_calls.iter().filter(|c| c.get("id").is_none_or(|id| !used.contains(id))).cloned(),
        );
    }
    let mut content = thinking;
    if !ai && !tools.is_empty() && !native.is_empty() {
        // Tool results precede text.
        content.extend(tools);
        content.extend(native);
    } else {
        content.extend(native);
        content.extend(tools);
    }
    Ok(Value::Array(content))
}

/// `_apply_cache_control_to_messages`: `cache_control` on the last block
/// of the latest message with content.
pub(crate) fn apply_cache_control(cache_control: Option<&Value>, messages: &mut [Value]) {
    let Some(cache_control) = cache_control.filter(|c| truthy(Some(c))) else { return };
    for message in messages.iter_mut().rev() {
        match message.get_mut("content") {
            Some(Value::Array(content)) if !content.is_empty() => {
                if let Some(Value::Object(block)) = content.iter_mut().rev().find(|b| b.is_object())
                {
                    block.insert("cache_control".into(), cache_control.clone());
                }
                return;
            }
            Some(Value::String(text)) => {
                let text = std::mem::take(text);
                message["content"] =
                    json!([{"type": "text", "text": text, "cache_control": cache_control}]);
                return;
            }
            _ => {}
        }
    }
}

/// `_citations_enabled`: a document block with citations enabled.
pub(crate) fn citations_enabled(messages: &[Value]) -> bool {
    messages.iter().any(|m| {
        m.get("content").and_then(Value::as_array).is_some_and(|content| {
            content.iter().any(|b| {
                str_of(b.get("type")) == "document"
                    && truthy(b.get("citations").and_then(|c| c.get("enabled")))
            })
        })
    })
}

/// `_get_type` of a tool parameter.
fn parameter_type(parameter: &Value) -> Result<String> {
    if let Some(kind) = parameter.get("type") {
        return Ok(match kind {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        });
    }
    let value = if let Some(any) = parameter.get("anyOf") {
        json!({"anyOf": any})
    } else if let Some(all) = parameter.get("allOf") {
        json!({"allOf": all})
    } else {
        parameter.clone()
    };
    crate::util::py_dumps(&value, false)
}

/// `get_system_message`: tools described in the system prompt, for
/// Anthropic models without native tool use.
pub fn tools_system_prompt(tools: &[langchain_core::tools::ToolDefinition]) -> Result<String> {
    let mut formatted = Vec::new();
    for tool in tools {
        let mut parameters = Vec::new();
        for (name, parameter) in
            tool.parameters.get("properties").and_then(Value::as_object).into_iter().flatten()
        {
            let description = match parameter.get("description") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "None".into(),
            };
            parameters.push(format!(
                "<parameter>\n<name>{name}</name>\n<type>{}</type>\n<description>{description}\
                 </description>\n</parameter>",
                parameter_type(parameter)?
            ));
        }
        formatted.push(format!(
            "<tool_description>\n<tool_name>{}</tool_name>\n<description>{}</description>\n\
             <parameters>\n{}\n</parameters>\n</tool_description>",
            tool.name,
            tool.description,
            parameters.join("\n")
        ));
    }
    Ok(format!(
        "In this environment you have access to a set of tools you can use to answer the user's \
         question.\n\nYou may call them like this:\n<function_calls>\n<invoke>\n\
         <tool_name>$TOOL_NAME</tool_name>\n<parameters>\n\
         <$PARAMETER_NAME>$PARAMETER_VALUE</$PARAMETER_NAME>\n...\n</parameters>\n</invoke>\n\
         </function_calls>\n\nHere are the tools available:\n<tools>\n{}\n</tools>",
        formatted.join("\n")
    ))
}

/// The fields of `data` other than `known`, LangChain's `extras`.
fn extras_of(data: &Map<String, Value>, known: &[&str]) -> Map<String, Value> {
    data.iter()
        .filter(|(key, _)| !known.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

/// `_convert_citation_to_v1` of an Anthropic citation.
pub(crate) fn citation(raw: Value) -> Annotation {
    let Value::Object(fields) = raw else {
        return Annotation::NonStandardAnnotation { id: None, value: raw };
    };
    let text = |key: &str| fields.get(key).and_then(Value::as_str).map(str::to_owned);
    let has = |key: &str| fields.contains_key(key);
    match fields.get("type").and_then(Value::as_str) {
        Some("web_search_result_location") if has("cited_text") && has("url") => {
            Annotation::Citation(Citation {
                url: text("url"),
                title: text("title").filter(|t| !t.is_empty()),
                cited_text: text("cited_text"),
                extras: extras_of(
                    &fields,
                    &["type", "cited_text", "url", "title", "index", "extras"],
                ),
                ..Citation::default()
            })
        }
        Some(
            "char_location" | "content_block_location" | "page_location" | "search_result_location",
        ) if has("cited_text") => Annotation::Citation(Citation {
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

/// LangChain's Anthropic translator (`content_blocks`) of a reply block
/// kept as content: text with citations as annotations, thinking as
/// reasoning (its signature in `extras`), tool use as a tool call, and
/// anything else non-standard.
pub(crate) fn block_to_v1(mut data: Value) -> ContentBlock {
    let kind = str_of(data.get("type")).to_owned();
    let field = |name: &str| str_of(data.get(name)).to_owned();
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
        "tool_use" => ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: field("id"),
            name: field("name"),
            args: data.get("input").cloned().unwrap_or_else(|| json!({})),
        }),
        _ => ContentBlock::NonStandard { id: None, index: None, value: data },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn list(items: Value, ai: bool) -> Result<Value> {
        let Value::Array(items) = items else { return Ok(Value::Null) };
        format_list(items, ai, &[])
    }

    #[test]
    fn image_urls_parse_as_the_python_regex_does() {
        let image = |url: &str| format_image(url).ok();
        assert_eq!(
            image("data:image/png;base64,abc\n"),
            Some(json!({"type": "base64", "media_type": "image/png", "data": "abc"}))
        );
        // The greedy media type takes the last separator that leaves data.
        assert_eq!(
            image("data:image/png;base64,a;base64,b").unwrap()["media_type"],
            "image/png;base64,a"
        );
        assert_eq!(image("data:image/png;base64,a;base64,").unwrap()["data"], "a;base64,");
        assert_eq!(image("data:image/png;base64,a\nb"), None);
        assert_eq!(image("data:image/;base64,a"), None);
    }

    #[test]
    fn missing_keys_raise_as_in_python() {
        let error = |items: Value, ai: bool| list(items, ai).unwrap_err().to_string();
        assert!(error(json!([{"type": "image_url"}]), false).contains("KeyError: 'image_url'"));
        assert!(
            error(json!([{"type": "image_url", "image_url": {}}]), false)
                .contains("KeyError: 'url'")
        );
        assert!(error(json!([{"type": "tool_result"}]), false).contains("KeyError: 'content'"));
        assert!(error(json!([{"type": "tool_use", "name": "f"}]), true).contains("KeyError: 'id'"));
        // Outside AI messages a `tool_use` block keeps going without an id.
        assert_eq!(
            list(json!([{"type": "tool_use", "name": "f", "index": 0}]), false).unwrap(),
            json!([{"type": "tool_use", "name": "f"}])
        );
    }

    #[test]
    fn only_bedrock_s_reasoning_becomes_thinking() {
        let block = json!({"type": "reasoning", "reasoning": "r"});
        for provider in [None, Some("openai"), Some("anthropic")] {
            assert_eq!(from_v1(vec![block.clone()], provider).unwrap(), vec![block.clone()]);
        }
        assert_eq!(
            from_v1(vec![block], Some("bedrock")).unwrap(),
            vec![json!({"thinking": "r", "type": "thinking"})]
        );
    }

    #[test]
    fn tool_call_chunks_need_args() {
        let error = from_v1(vec![json!({"type": "tool_call_chunk", "id": "t"})], None).unwrap_err();
        assert!(error.to_string().contains("KeyError: 'args'"));
        assert_eq!(
            from_v1(vec![json!({"type": "tool_call_chunk", "args": ""})], None).unwrap(),
            vec![json!({"type": "tool_use", "name": "", "input": {}, "id": ""})]
        );
    }

    #[test]
    fn base64_source_blocks_need_their_data() {
        // `source_type` base64 without `data` is no data block: kept as is.
        let block = json!({"type": "image", "source_type": "base64", "mime_type": "image/png"});
        assert_eq!(list(json!([block.clone()]), false).unwrap(), json!([block]));
        // Python whitespace includes U+001C to U+001F.
        assert_eq!(list(json!([{"type": "text", "text": "\u{1f} "}]), false).unwrap(), json!([]));
    }
}
