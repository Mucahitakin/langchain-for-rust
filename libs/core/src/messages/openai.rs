//! `langchain_core.messages.utils.convert_to_openai_messages` with its
//! defaults (`text_format="string"`, `include_id=False`,
//! `pass_through_unknown_blocks=True`), and the reverse: `convert_to_messages`
//! of message dicts (`_convert_to_message`).
//!
//! Content blocks are the dictionaries a Python caller would have written:
//! a non-standard block is its value, every other block its LangChain v1
//! form. AI messages hold v1 content here, where Python's (v0) content
//! keeps tool calls outside it, so `tool_call` and `invalid_tool_call`
//! blocks of AI messages are left out (their tool calls travel in
//! `tool_calls`), and reasoning takes the form [`python_v0_blocks`] gives. An AI
//! message whose `response_metadata` has `output_version: "v1"` held v1
//! content in Python too, and keeps those blocks, as Python does.

use crate::utils::python::repr_value;
use crate::{ContentBlock, Error, Message, Result};
use serde_json::{Map, Value, json};

use super::python::python_json_dumps_with;

/// Python truthiness of a JSON value (`None` for a missing key).
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// A string value, or `""`.
fn str_of(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or_default()
}

/// `type(value).__name__` of the Python object a JSON value loads as.
fn py_type_name(value: &Value) -> &'static str {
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

/// `json.dumps(value)` (`ascii` true) or `json.dumps(value,
/// ensure_ascii=False)`.
fn py_dumps(value: &Value, ascii: bool) -> String {
    python_json_dumps_with(value, ascii)
}

/// `is_data_content_block` of langchain-core.
fn is_data_content_block(block: &Map<String, Value>) -> bool {
    let kind = block.get("type").and_then(Value::as_str).unwrap_or_default();
    if !["image", "video", "audio", "text-plain", "file"].contains(&kind) {
        return false;
    }
    if ["url", "base64", "file_id", "text"].iter().any(|k| block.contains_key(*k)) {
        return true;
    }
    match block.get("source_type").and_then(Value::as_str) {
        Some("base64") => block.contains_key("data"),
        Some("id") => block.contains_key("id"),
        _ => false,
    }
}

fn key_error(key: &str) -> Error {
    Error::InvalidInput(format!("KeyError: '{key}'"))
}

fn get<'a>(block: &'a Map<String, Value>, key: &str) -> Result<&'a Value> {
    block.get(key).ok_or_else(|| key_error(key))
}

/// Python's f-string of a value: the text of a string, else its repr.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => repr_value(other),
    }
}

/// `convert_to_openai_image_block`.
fn image_block(block: &Map<String, Value>) -> Result<Value> {
    let mut image_url = Map::new();
    if let Some(url) = block.get("url") {
        image_url.insert("url".into(), url.clone());
    } else if block.contains_key("base64") || str_of(block.get("source_type")) == "base64" {
        let Some(mime) = block.get("mime_type") else {
            return Err(Error::InvalidInput("mime_type key is required for base64 data.".into()));
        };
        let data = match block.get("data") {
            Some(data) => data,
            None => get(block, "base64")?,
        };
        image_url
            .insert("url".into(), format!("data:{};base64,{}", py_str(mime), py_str(data)).into());
    } else {
        return Err(Error::InvalidInput(
            "Unsupported source type. Only 'url' and 'base64' are supported.".into(),
        ));
    }
    if let Some(detail) =
        block.get("extras").and_then(|e| e.get("detail")).filter(|d| truthy(Some(d)))
    {
        image_url.insert("detail".into(), detail.clone());
    }
    Ok(json!({"type": "image_url", "image_url": image_url}))
}

/// `convert_to_openai_data_block` for Chat Completions.
fn data_block(block: &Map<String, Value>) -> Result<Value> {
    let kind = get(block, "type")?;
    let base64_data = |block: &Map<String, Value>| -> Result<Value> {
        if block.contains_key("source_type") {
            get(block, "data").cloned()
        } else {
            get(block, "base64").cloned()
        }
    };
    let is_base64 = block.contains_key("base64") || str_of(block.get("source_type")) == "base64";
    match kind.as_str() {
        Some("image") => image_block(block),
        Some("file") => {
            if is_base64 {
                let data = base64_data(block)?;
                let mime = get(block, "mime_type")?;
                let mut file = Map::new();
                file.insert(
                    "file_data".into(),
                    format!("data:{};base64,{}", py_str(mime), py_str(&data)).into(),
                );
                let filename = block
                    .get("filename")
                    .filter(|f| truthy(Some(f)))
                    .or_else(|| {
                        block
                            .get("extras")
                            .filter(|e| truthy(Some(e)))
                            .and_then(|e| e.get("filename"))
                    })
                    .or_else(|| {
                        block
                            .get("metadata")
                            .filter(|e| truthy(Some(e)))
                            .and_then(|e| e.get("filename"))
                    });
                match filename {
                    Some(name) => {
                        file.insert("filename".into(), name.clone());
                    }
                    None => {
                        file.insert("filename".into(), "LC_AUTOGENERATED".into());
                        tracing::warn!(
                            "OpenAI may require a filename for file uploads. Specify a filename \
                             in the content block, e.g.: {{'type': 'file', 'mime_type': '...', \
                             'base64': '...', 'filename': 'my-file.pdf'}}. Using placeholder \
                             filename 'LC_AUTOGENERATED'."
                        );
                    }
                }
                Ok(json!({"type": "file", "file": file}))
            } else if str_of(block.get("source_type")) == "id" || block.contains_key("file_id") {
                let id = if block.contains_key("source_type") {
                    get(block, "id")?
                } else {
                    get(block, "file_id")?
                };
                Ok(json!({"type": "file", "file": {"file_id": id}}))
            } else if block.contains_key("url") {
                Err(Error::InvalidInput(
                    "OpenAI Chat Completions does not support file URLs.".into(),
                ))
            } else {
                Err(Error::InvalidInput(
                    "Keys base64, url, or file_id required for file blocks.".into(),
                ))
            }
        }
        Some("audio") => {
            if !is_base64 {
                return Err(Error::InvalidInput("Key base64 is required for audio blocks.".into()));
            }
            let data = base64_data(block)?;
            let mime = py_str(get(block, "mime_type")?);
            let format = mime.rsplit('/').next().unwrap_or_default().to_owned();
            Ok(json!({"type": "input_audio", "input_audio": {"data": data, "format": format}}))
        }
        _ => Err(Error::InvalidInput(format!("Block of type {} is not supported.", py_str(kind)))),
    }
}

/// `_get_message_openai_role`.
fn role(message: &Message) -> Result<String> {
    Ok(match message {
        Message::Ai(_) => "assistant".into(),
        Message::Human { .. } => "user".into(),
        Message::Tool(_) => "tool".into(),
        Message::System { additional_kwargs, .. } => match additional_kwargs.get("__openai_role__")
        {
            None => "system".into(),
            Some(Value::String(role)) => role.clone(),
            Some(other) => {
                return Err(Error::InvalidInput(format!(
                    "Expected '__openai_role__' to be a str, got {}",
                    py_type_name(other)
                )));
            }
        },
        Message::Remove(_) => {
            return Err(Error::InvalidInput(
                "Unknown BaseMessage type <class 'langchain_core.messages.modifier.RemoveMessage'>."
                    .into(),
            ));
        }
    })
}

/// A block as the dictionary a Python caller would have written.
fn py_block(block: &ContentBlock) -> Result<Value> {
    if let ContentBlock::NonStandard { value, .. } = block {
        return Ok(value.clone());
    }
    serde_json::to_value(block).map_err(|e| Error::InvalidInput(e.to_string()))
}

/// The content of a message as Python's list (empty for empty content).
fn content_of(message: &Message) -> Result<Vec<Value>> {
    let (text, blocks): (Option<&str>, &[ContentBlock]) = match message {
        Message::System { content, content_blocks, .. } => (Some(content), content_blocks),
        Message::Tool(tool) => (Some(&tool.content), &tool.content_blocks),
        Message::Human { content, .. } => (None, content),
        Message::Ai(ai) => (None, &ai.content),
        Message::Remove(_) => (None, &[]),
    };
    if blocks.is_empty() {
        return Ok(match text {
            Some(text) if !text.is_empty() => vec![json!({"type": "text", "text": text})],
            _ => Vec::new(),
        });
    }
    let blocks = blocks.iter().filter(|b| !matches!(b, ContentBlock::Provider { .. }));
    let Message::Ai(ai) = message else { return blocks.map(py_block).collect() };
    let metadata = |key| ai.response_metadata.get(key).and_then(Value::as_str);
    // An AI message whose `response_metadata` says `output_version: "v1"`
    // held v1 content in Python as well, tool calls and reasoning included,
    // and Python passes those blocks on.
    if metadata("output_version") == Some("v1") {
        return blocks.map(py_block).collect();
    }
    let blocks = blocks
        .filter(|b| !matches!(b, ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. }));
    python_v0_blocks(blocks, metadata("model_provider"))
}

/// AI content as Python's chat model of `model_provider` keeps it by default
/// (LangChain's v0 content), where it differs from the v1 blocks kept here:
/// non-standard blocks are their value, and reasoning has the provider's own
/// form.
///
/// - Anthropic, Bedrock (InvokeModel), Gemini and Vertex AI: `thinking`;
/// - Mistral: `thinking` with a list of text parts;
/// - Bedrock Converse: `reasoning_content`;
/// - OpenAI's Responses API and Databricks: a `reasoning` item with its
///   `summary`;
/// - a message that names no provider was written by the caller: its v1 block;
/// - other providers keep reasoning in `additional_kwargs`, outside the
///   content, so it is left out.
pub fn python_v0_blocks<'a>(
    blocks: impl IntoIterator<Item = &'a ContentBlock>,
    model_provider: Option<&str>,
) -> Result<Vec<Value>> {
    let mut out: Vec<Value> = Vec::new();
    // The id of the Responses API item the last block belongs to.
    let mut open_item: Option<Option<&str>> = None;
    for block in blocks {
        let previous = open_item.take();
        let ContentBlock::Reasoning(r) = block else {
            out.push(py_block(block)?);
            continue;
        };
        let signature = r.extras.get("signature").filter(|s| truthy(Some(s)));
        let mut item = Map::new();
        match model_provider {
            None => item = object(py_block(block)?),
            Some("anthropic" | "bedrock" | "google_genai" | "google_vertexai") => {
                item.insert("type".into(), "thinking".into());
                item.insert("thinking".into(), r.reasoning.as_str().into());
                item.extend(signature.map(|s| ("signature".to_owned(), s.clone())));
            }
            Some("mistralai") => {
                item.insert("type".into(), "thinking".into());
                item.insert("thinking".into(), json!([{"type": "text", "text": r.reasoning}]));
            }
            Some("bedrock_converse") => {
                let mut inner = Map::new();
                inner.insert("text".into(), r.reasoning.as_str().into());
                inner.extend(signature.map(|s| ("signature".to_owned(), s.clone())));
                item.insert("type".into(), "reasoning_content".into());
                item.insert("reasoning_content".into(), Value::Object(inner));
            }
            Some("databricks") => {
                let mut part = object(json!({"type": "summary_text", "text": r.reasoning}));
                part.extend(signature.map(|s| ("signature".to_owned(), s.clone())));
                item.insert("type".into(), "reasoning".into());
                item.insert("summary".into(), json!([part]));
            }
            Some("openai" | "azure" | "azure_openai") => {
                let id = r.id.as_deref();
                open_item = Some(id);
                let part = json!({"type": "summary_text", "text": r.reasoning});
                // One item's summary parts are separate v1 blocks.
                if previous == Some(id)
                    && !r.reasoning.is_empty()
                    && let Some(summary) = out
                        .last_mut()
                        .and_then(|last| last.get_mut("summary"))
                        .and_then(Value::as_array_mut)
                {
                    summary.push(part);
                    continue;
                }
                item.insert("type".into(), "reasoning".into());
                item.extend(id.map(|id| ("id".to_owned(), id.into())));
                let summary = if r.reasoning.is_empty() { json!([]) } else { json!([part]) };
                item.insert("summary".into(), summary);
                item.extend(r.extras.clone());
            }
            Some(_) => continue,
        }
        out.push(Value::Object(item));
    }
    Ok(out)
}

fn object(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn unrecognized(i: usize, j: usize, what: &str, block: &Map<String, Value>) -> Error {
    Error::InvalidInput(format!(
        "Unrecognized content block at messages[{i}].content[{j}] {what}. Full content \
         block:\n\n{}",
        repr_value(&Value::Object(block.clone()))
    ))
}

fn missing(block: &Map<String, Value>, keys: &[&str]) -> Option<String> {
    let absent: Vec<Value> =
        keys.iter().filter(|k| !block.contains_key(**k)).map(|k| Value::from(*k)).collect();
    (!absent.is_empty()).then(|| repr_value(&Value::Array(absent)))
}

fn tool_call_json(id: &Value, name: &Value, arguments: Value) -> Value {
    json!({"type": "function", "id": id, "function": {"name": name, "arguments": arguments}})
}

/// `convert_to_openai_messages(messages)`.
pub fn convert_to_openai_messages(messages: &[Message]) -> Result<Vec<Value>> {
    let mut out = Vec::new();
    for (i, message) in messages.iter().enumerate() {
        let mut msg = Map::new();
        msg.insert("role".into(), role(message)?.into());
        let mut tool_messages = Vec::new();
        if let Some(name) = message.name().filter(|n| !n.is_empty()) {
            msg.insert("name".into(), name.into());
        }
        let ai_tool_calls: Vec<Value> = match message {
            Message::Ai(ai) => ai
                .tool_calls()
                .map(|c| {
                    Ok(tool_call_json(
                        &json!(c.id),
                        &json!(c.name),
                        py_dumps(&c.args, false).into(),
                    ))
                })
                .collect::<Result<_>>()?,
            _ => Vec::new(),
        };
        let ai_ids: Vec<Value> = match message {
            Message::Ai(ai) => ai.tool_calls().map(|c| json!(c.id)).collect(),
            _ => Vec::new(),
        };
        if !ai_tool_calls.is_empty() {
            msg.insert("tool_calls".into(), Value::Array(ai_tool_calls));
        }
        let kwargs = match message {
            Message::Ai(ai) => Some(&ai.additional_kwargs),
            other => other.additional_kwargs(),
        };
        if let Some(refusal) = kwargs.and_then(|k| k.get("refusal")).filter(|r| truthy(Some(r))) {
            msg.insert("refusal".into(), refusal.clone());
        }
        if let Message::Tool(tool) = message {
            msg.insert("tool_call_id".into(), tool.tool_call_id.clone().into());
        }
        let blocks = content_of(message)?;
        let has_content = !blocks.is_empty();
        let all_text = blocks
            .iter()
            .all(|b| b.is_string() || b.get("type").and_then(Value::as_str) == Some("text"));
        let content = if !has_content {
            Value::String(String::new())
        } else if all_text {
            let texts: Vec<String> = blocks
                .iter()
                .map(|b| match b {
                    Value::String(s) => Ok(s.clone()),
                    b => Ok(py_str(b.get("text").ok_or_else(|| key_error("text"))?)),
                })
                .collect::<Result<_>>()?;
            Value::String(texts.join("\n"))
        } else {
            let mut content: Vec<Value> = Vec::new();
            for (j, block) in blocks.iter().enumerate() {
                let block = match block {
                    Value::String(s) => {
                        content.push(json!({"type": "text", "text": s}));
                        continue;
                    }
                    Value::Object(block) => block,
                    other => {
                        return Err(Error::InvalidInput(format!(
                            "AttributeError: '{}' object has no attribute 'get'",
                            py_type_name(other)
                        )));
                    }
                };
                let kind = block.get("type").and_then(Value::as_str);
                if kind == Some("text") {
                    if let Some(keys) = missing(block, &["text"]) {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!("has 'type': 'text' but is missing expected key(s) {keys}"),
                            block,
                        ));
                    }
                    content.push(json!({"type": block["type"], "text": block["text"]}));
                } else if kind == Some("image_url") {
                    if let Some(keys) = missing(block, &["image_url"]) {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!(
                                "has 'type': 'image_url' but is missing expected key(s) {keys}"
                            ),
                            block,
                        ));
                    }
                    content.push(json!({"type": "image_url", "image_url": block["image_url"]}));
                } else if is_data_content_block(block) {
                    let mut formatted = data_block(block)?;
                    if formatted.get("type").and_then(Value::as_str) == Some("file")
                        && let Some(Value::Object(file)) = formatted.get_mut("file")
                        && !file.contains_key("filename")
                    {
                        tracing::info!("Generating a fallback filename.");
                        file.insert("filename".into(), "LC_AUTOGENERATED".into());
                    }
                    content.push(formatted);
                } else if kind == Some("image") || block.contains_key("image") {
                    if let Some(source) = block.get("source").filter(|s| truthy(Some(s))) {
                        let source = source.as_object().cloned().unwrap_or_default();
                        if let Some(keys) = missing(&source, &["media_type", "type", "data"]) {
                            return Err(unrecognized(
                                i,
                                j,
                                &format!(
                                    "has 'type': 'image' but 'source' is missing expected \
                                     key(s) {keys}"
                                ),
                                block,
                            ));
                        }
                        let url = format!(
                            "data:{};{},{}",
                            py_str(&source["media_type"]),
                            py_str(&source["type"]),
                            py_str(&source["data"])
                        );
                        content.push(json!({"type": "image_url", "image_url": {"url": url}}));
                    } else if let Some(image) = block.get("image").filter(|s| truthy(Some(s))) {
                        let image = image.as_object().cloned().unwrap_or_default();
                        if let Some(keys) = missing(&image, &["source", "format"]) {
                            return Err(unrecognized(
                                i,
                                j,
                                &format!(
                                    "has key 'image', but 'image' is missing expected key(s) \
                                     {keys}"
                                ),
                                block,
                            ));
                        }
                        // `base64.b64encode` of `image["source"]["bytes"]`, which
                        // JSON can only hold as text.
                        let _ = image["source"].get("bytes").ok_or_else(|| key_error("bytes"))?;
                        return Err(Error::InvalidInput(
                            "TypeError: a bytes-like object is required, not 'str'".into(),
                        ));
                    } else {
                        return Err(unrecognized(
                            i,
                            j,
                            "has 'type': 'image' but does not have a 'source' or 'image' key",
                            block,
                        ));
                    }
                } else if kind == Some("file")
                    && block.get("file").is_some_and(Value::is_object)
                    && block["file"].get("file_data").is_some_and(Value::is_string)
                {
                    if block["file"].get("filename").is_none_or(Value::is_null) {
                        tracing::info!("Generating a fallback filename.");
                        let mut formatted = block.clone();
                        if let Some(Value::Object(file)) = formatted.get_mut("file") {
                            file.insert("filename".into(), "LC_AUTOGENERATED".into());
                        }
                        content.push(Value::Object(formatted));
                    } else {
                        content.push(Value::Object(block.clone()));
                    }
                } else if kind == Some("input_audio")
                    && block.get("input_audio").is_some_and(Value::is_object)
                    && block["input_audio"].get("data").is_some_and(Value::is_string)
                    && block["input_audio"].get("format").is_some_and(Value::is_string)
                {
                    content.push(Value::Object(block.clone()));
                } else if kind == Some("tool_use") {
                    if let Some(keys) = missing(block, &["id", "name", "input"]) {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!(
                                "has 'type': 'tool_use', but is missing expected key(s) {keys}"
                            ),
                            block,
                        ));
                    }
                    if !ai_ids.contains(&block["id"]) {
                        let arguments = py_dumps(&block["input"], false);
                        push_tool_call(
                            &mut msg,
                            tool_call_json(&block["id"], &block["name"], arguments.into()),
                        );
                    }
                } else if kind == Some("function_call") {
                    let call_id = block.get("call_id").cloned().unwrap_or(Value::Null);
                    if !ai_ids.contains(&call_id) {
                        if let Some(keys) = missing(block, &["call_id", "name", "arguments"]) {
                            return Err(unrecognized(
                                i,
                                j,
                                &format!(
                                    "has 'type': 'tool_use', but is missing expected key(s) \
                                     {keys}"
                                ),
                                block,
                            ));
                        }
                        push_tool_call(
                            &mut msg,
                            tool_call_json(&call_id, &block["name"], block["arguments"].clone()),
                        );
                    }
                    content.push(Value::Object(block.clone()));
                } else if kind == Some("tool_result") {
                    if let Some(keys) = missing(block, &["content", "tool_use_id"]) {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!(
                                "has 'type': 'tool_result', but is missing expected key(s) {keys}"
                            ),
                            block,
                        ));
                    }
                    tool_messages.extend(tool_result_messages(block)?);
                } else if kind == Some("json") || block.contains_key("json") {
                    let Some(value) = block.get("json") else {
                        return Err(unrecognized(
                            i,
                            j,
                            "has 'type': 'json' but does not have a 'json' key",
                            block,
                        ));
                    };
                    content.push(json!({"type": "text", "text": py_dumps(value, true)}));
                } else if kind == Some("guard_content") || block.contains_key("guard_content") {
                    let text = block.get("guard_content").and_then(|g| g.get("text"));
                    let Some(text) = text else {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!(
                                "has 'type': 'guard_content' but does not have a \
                                 messages[{i}].content[{j}]['guard_content']['text'] key"
                            ),
                            block,
                        ));
                    };
                    let text = if text.is_object() { get_value(text, "text")? } else { text };
                    content.push(json!({"type": "text", "text": text}));
                } else if kind == Some("media") {
                    if let Some(keys) = missing(block, &["mime_type", "data"]) {
                        return Err(unrecognized(
                            i,
                            j,
                            &format!("has 'type': 'media' but does not have key(s) {keys}"),
                            block,
                        ));
                    }
                    let mime = py_str(&block["mime_type"]);
                    if !mime.contains("image") {
                        return Err(Error::InvalidInput(format!(
                            "OpenAI messages can only support text and image data. Received \
                             content block with media of type: {mime}"
                        )));
                    }
                    return Err(Error::InvalidInput(
                        "TypeError: a bytes-like object is required, not 'str'".into(),
                    ));
                } else if kind == Some("refusal") {
                    if let Some(refusal) = block.get("refusal").filter(|r| truthy(Some(r))) {
                        content.push(json!({"type": "refusal", "refusal": refusal}));
                    }
                } else {
                    // `pass_through_unknown_blocks`.
                    content.push(Value::Object(block.clone()));
                }
            }
            let only_text = content.iter().all(|b| b.get("type").is_some_and(|t| t == "text"));
            if only_text {
                let texts: Vec<String> =
                    content.iter().map(|b| py_str(b.get("text").unwrap_or(&Value::Null))).collect();
                Value::String(texts.join("\n"))
            } else {
                Value::Array(content)
            }
        };
        let empty = match &content {
            Value::String(s) => s.is_empty(),
            Value::Array(a) => a.is_empty(),
            _ => false,
        };
        msg.insert("content".into(), content);
        if has_content && empty && !tool_messages.is_empty() {
            out.extend(tool_messages);
        } else {
            out.push(Value::Object(msg));
            out.extend(tool_messages);
        }
    }
    Ok(out)
}

fn get_value<'a>(value: &'a Value, key: &str) -> Result<&'a Value> {
    value.get(key).ok_or_else(|| key_error(key))
}

fn push_tool_call(msg: &mut Map<String, Value>, call: Value) {
    match msg.entry("tool_calls").or_insert_with(|| Value::Array(Vec::new())) {
        Value::Array(calls) => calls.push(call),
        other => *other = Value::Array(vec![call]),
    }
}

/// The OpenAI messages of the `ToolMessage` a `tool_result` block makes.
fn tool_result_messages(block: &Map<String, Value>) -> Result<Vec<Value>> {
    let tool_call_id = match &block["tool_use_id"] {
        Value::String(id) => id.clone(),
        other => repr_value(other),
    };
    let (content, content_blocks) = match &block["content"] {
        Value::String(text) => (text.clone(), Vec::new()),
        Value::Array(items) => {
            let blocks = items
                .iter()
                .map(|item| match item {
                    Value::String(s) => Ok(ContentBlock::text(s.clone())),
                    other => Ok(serde_json::from_value::<ContentBlock>(other.clone())
                        .unwrap_or_else(|_| ContentBlock::NonStandard {
                            id: None,
                            value: other.clone(),
                            index: None,
                        })),
                })
                .collect::<Result<Vec<_>>>()?;
            (String::new(), blocks)
        }
        other => {
            return Err(Error::InvalidInput(format!(
                "ToolMessage content must be a str or list, got {}",
                py_type_name(other)
            )));
        }
    };
    let mut tool = super::ToolMessage::new(tool_call_id, "", content);
    tool.content_blocks = content_blocks;
    tool.is_error = truthy(block.get("is_error"));
    convert_to_openai_messages(&[Message::Tool(tool)])
}

fn coercion_error(message: &str) -> Error {
    Error::Value(crate::create_message(message, crate::ErrorCode::MessageCoercionFailure))
}

/// Python's `_create_message_from_message_type`: a message of
/// `message_type` with `content` and the given keyword arguments
/// (`name`, `tool_call_id`, `tool_calls`, `id`, and the rest, which become
/// `additional_kwargs`).
///
/// # Errors
///
/// [`Error::Value`] for an unknown type (and for `"function"`: LangChain
/// Rust has no `FunctionMessage`), [`Error::Parse`] for tool call
/// arguments that are not JSON, [`Error::InvalidInput`] for an OpenAI
/// tool call without `id` or `name` (Python's `KeyError`).
pub fn create_message_from_message_type(
    message_type: &str,
    content: Value,
    kwargs: Map<String, Value>,
) -> Result<Message> {
    let mut additional = kwargs;
    let name = additional.remove("name").filter(|v| !v.is_null());
    let tool_call_id = additional.remove("tool_call_id").filter(|v| !v.is_null());
    let tool_calls = additional.remove("tool_calls").filter(|v| !v.is_null());
    let id = additional.remove("id").filter(|v| !v.is_null());
    let mut data = Map::new();
    if let Some(name) = name {
        data.insert("name".into(), name);
    }
    if let Some(tool_call_id) = &tool_call_id {
        data.insert("tool_call_id".into(), tool_call_id.clone());
    }
    if !additional.is_empty() {
        if let Some(metadata) = additional.remove("response_metadata").filter(|m| truthy(Some(m))) {
            data.insert("response_metadata".into(), metadata);
        }
        if let Some(Value::Object(nested)) = additional.remove("additional_kwargs") {
            additional.extend(nested);
        }
    }
    if let Some(id) = &id {
        data.insert("id".into(), id.clone());
    }
    if let Some(tool_calls) = tool_calls {
        let mut calls = Vec::new();
        for call in tool_calls.as_array().into_iter().flatten() {
            let Some(function) = call.get("function") else {
                calls.push(call.clone());
                continue;
            };
            let mut args = get_value(function, "arguments")?.clone();
            if let Value::String(text) = &args {
                args =
                    crate::output_parsers::loads(text).map_err(|e| Error::Parse(e.to_string()))?;
            }
            calls.push(json!({
                "name": get_value(function, "name")?,
                "args": args,
                "id": get_value(call, "id")?,
                "type": "tool_call",
            }));
        }
        data.insert("tool_calls".into(), Value::Array(calls));
    }
    data.insert("content".into(), content);
    let kind = match message_type {
        "human" | "user" => {
            additional.remove("example");
            "human"
        }
        "ai" | "assistant" => {
            additional.remove("example");
            "ai"
        }
        "system" | "developer" => {
            if message_type == "developer" {
                additional.insert("__openai_role__".into(), json!("developer"));
            }
            "system"
        }
        "tool" => {
            if let Some(artifact) = additional.remove("artifact") {
                data.insert("artifact".into(), artifact);
            }
            if let Some(status) = additional.remove("status").filter(|s| !s.is_null()) {
                data.insert("status".into(), status);
            }
            if tool_call_id.is_none() {
                return Err(Error::Value(
                    "1 validation error for ToolMessage\ntool_call_id\n  Field required".into(),
                ));
            }
            "tool"
        }
        "function" => {
            return Err(Error::Value(
                "FunctionMessage (message type 'function') is not supported by LangChain Rust"
                    .into(),
            ));
        }
        "remove" => {
            return Ok(Message::remove(id.as_ref().map(py_str).unwrap_or_default()));
        }
        other => {
            return Err(coercion_error(&format!(
                "Unexpected message type: '{other}'. Use one of 'human', 'user', 'ai', \
                 'assistant', 'function', 'tool', 'system', or 'developer'."
            )));
        }
    };
    data.insert("additional_kwargs".into(), Value::Object(additional));
    super::python::message_from_python(kind, &data)
}

/// Class names of the `Serializable` constructor envelope that
/// [`convert_to_message`] unpacks, Python's `_LC_CONSTRUCTOR_NAME_TO_TYPE`.
fn lc_constructor_type(class: &str) -> Option<&'static str> {
    Some(match class {
        "HumanMessage" | "HumanMessageChunk" => "human",
        "AIMessage" | "AIMessageChunk" => "ai",
        "SystemMessage" | "SystemMessageChunk" => "system",
        "FunctionMessage" | "FunctionMessageChunk" => "function",
        "ToolMessage" | "ToolMessageChunk" => "tool",
        "RemoveMessage" => "remove",
        _ => return None,
    })
}

/// Python's `_convert_to_message` for the JSON forms of a message: a
/// string (a human message), a `[role, content]` pair, a dict with `role`
/// (or `type`) and `content` (such as an OpenAI chat message), or the
/// `Serializable` constructor envelope `{"lc": 1, "type": "constructor",
/// "id": [..., "<ClassName>"], "kwargs": {...}}`.
///
/// # Errors
///
/// [`Error::Value`] when the value is not a message in one of these forms,
/// as Python's `ValueError` / `NotImplementedError`; otherwise the errors
/// of [`create_message_from_message_type`].
pub fn convert_to_message(value: &Value) -> Result<Message> {
    match value {
        Value::String(text) => create_message_from_message_type("human", json!(text), Map::new()),
        Value::Array(items) => match items.as_slice() {
            [role, template] => {
                let role = role.as_str().map_or_else(|| py_str(role), str::to_owned);
                create_message_from_message_type(&role, template.clone(), Map::new())
            }
            _ => Err(Error::Value("Message as a sequence must be (role string, template)".into())),
        },
        Value::Object(message) => {
            if message.get("lc") == Some(&json!(1))
                && message.get("type") == Some(&json!("constructor"))
                && let (Some(Value::Array(id)), Some(Value::Object(kwargs))) =
                    (message.get("id"), message.get("kwargs"))
                && let Some(mapped) =
                    id.last().and_then(Value::as_str).and_then(lc_constructor_type)
            {
                let mut unpacked = Map::new();
                unpacked.insert("type".into(), json!(mapped));
                unpacked.extend(kwargs.clone());
                return convert_to_message(&Value::Object(unpacked));
            }
            let mut kwargs = message.clone();
            let kind = kwargs.remove("role").or_else(|| kwargs.remove("type"));
            let content = kwargs.remove("content");
            let (Some(kind), Some(content)) = (kind, content) else {
                return Err(coercion_error(&format!(
                    "Message dict must contain 'role' and 'content' keys, got {}",
                    repr_value(value)
                )));
            };
            let content = if truthy(Some(&content)) { content } else { json!("") };
            let kind = kind.as_str().map_or_else(|| py_str(&kind), str::to_owned);
            create_message_from_message_type(&kind, content, kwargs)
        }
        other => Err(coercion_error(&format!(
            "Unsupported message type: <class '{}'>",
            py_type_name(other)
        ))),
    }
}

/// Python's `convert_to_messages` for a list of the JSON forms
/// [`convert_to_message`] reads.
///
/// # Errors
///
/// The first error of [`convert_to_message`].
pub fn convert_to_messages(values: &[Value]) -> Result<Vec<Message>> {
    values.iter().map(convert_to_message).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::panic)]

    use super::*;

    #[test]
    fn v1_ai_content_keeps_its_reasoning_as_in_python() {
        let mut ai = crate::AiMessage::new("");
        ai.content = vec![
            ContentBlock::Reasoning(crate::messages::ReasoningContent {
                id: None,
                index: None,
                reasoning: "r".into(),
                extras: Map::new(),
            }),
            ContentBlock::text("a"),
        ];
        let mut v0 = |provider: &str| {
            ai.response_metadata.insert("model_provider".into(), provider.into());
            convert_to_openai_messages(&[Message::Ai(ai.clone())]).unwrap()[0]["content"].clone()
        };
        let text = json!({"type": "text", "text": "a"});
        // Kept in `additional_kwargs`, outside the content.
        assert_eq!(v0("deepseek"), "a");
        assert_eq!(v0("anthropic"), json!([{"type": "thinking", "thinking": "r"}, text]));
        assert_eq!(
            v0("mistralai"),
            json!([{"type": "thinking", "thinking": [{"type": "text", "text": "r"}]}, text])
        );
        assert_eq!(
            v0("openai"),
            json!([{"type": "reasoning", "summary": [{"type": "summary_text", "text": "r"}]}, text])
        );
        ai.response_metadata.insert("output_version".into(), "v1".into());
        let v1 = convert_to_openai_messages(&[Message::Ai(ai)]).unwrap();
        assert_eq!(
            v1,
            vec![json!({"role": "assistant", "content": [
                {"type": "reasoning", "reasoning": "r"}, {"type": "text", "text": "a"}]})]
        );
    }

    #[test]
    fn names_lists_and_tool_results_convert_as_in_python() {
        let human = Message::Human {
            content: vec![
                ContentBlock::text("a"),
                ContentBlock::NonStandard {
                    id: None,
                    value: json!({"type": "image_url", "image_url": {"url": "u"}}),
                    index: None,
                },
            ],
            name: Some("bob".into()),
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        };
        let texts = Message::Human {
            content: vec![ContentBlock::text("a"), ContentBlock::text("b")],
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        };
        let results = Message::Human {
            content: vec![ContentBlock::NonStandard {
                id: None,
                value: json!({"type": "tool_result", "tool_use_id": "t1", "content": "r"}),
                index: None,
            }],
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        };
        let converted = convert_to_openai_messages(&[human, texts, results]).unwrap();
        assert_eq!(
            converted,
            vec![
                json!({"role": "user", "name": "bob", "content": [
                    {"type": "text", "text": "a"},
                    {"type": "image_url", "image_url": {"url": "u"}}]}),
                json!({"role": "user", "content": "a\nb"}),
                json!({"role": "tool", "tool_call_id": "t1", "content": "r"}),
            ]
        );
        let bad = Message::Human {
            content: vec![ContentBlock::NonStandard {
                id: None,
                value: json!({"type": "tool_use", "id": "x"}),
                index: None,
            }],
            name: None,
            id: None,
            additional_kwargs: Map::new(),
            response_metadata: Map::new(),
        };
        let error = convert_to_openai_messages(&[bad]).unwrap_err().to_string();
        assert!(error.contains("is missing expected key(s) ['name', 'input']"), "{error}");
    }

    #[test]
    fn dicts_convert_to_messages_as_in_python() {
        let ai = convert_to_message(&json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{"type": "function", "id": "c1",
                "function": {"name": "f", "arguments": "{\"a\": \"x\ny\"}"}}],
            "refusal": "no",
        }))
        .unwrap();
        let Message::Ai(ai) = ai else { panic!("not ai") };
        let calls: Vec<_> = ai.tool_calls().collect();
        assert_eq!(calls[0].name, "f");
        assert_eq!(calls[0].args, json!({"a": "x\ny"}));
        assert_eq!(ai.additional_kwargs["refusal"], json!("no"));
        assert_eq!(ai.text(), "");

        let developer = convert_to_message(&json!({"role": "developer", "content": "d"})).unwrap();
        let Message::System { additional_kwargs, content, .. } = developer else { panic!() };
        assert_eq!(content, "d");
        assert_eq!(additional_kwargs["__openai_role__"], json!("developer"));

        let tool = convert_to_message(&json!({"type": "tool", "content": "r",
            "tool_call_id": "c1", "status": "error", "artifact": [1]}))
        .unwrap();
        let Message::Tool(tool) = tool else { panic!() };
        assert!(tool.is_error);
        assert_eq!(tool.artifact, Some(json!([1])));

        let pair = convert_to_message(&json!(["user", "hi"])).unwrap();
        assert!(matches!(pair, Message::Human { .. }));
        let lc = convert_to_message(&json!({"lc": 1, "type": "constructor",
            "id": ["langchain", "schema", "messages", "HumanMessage"],
            "kwargs": {"content": "h", "id": "1"}}))
        .unwrap();
        assert_eq!(lc.id(), Some("1"));

        let missing = convert_to_message(&json!({"role": "user"})).unwrap_err().to_string();
        assert!(missing.starts_with("Message dict must contain 'role' and 'content' keys, got"));
        assert!(missing.contains("MESSAGE_COERCION_FAILURE"));
        let unknown = convert_to_message(&json!({"role": "x", "content": ""})).unwrap_err();
        assert!(unknown.to_string().starts_with("Unexpected message type: 'x'."));
        assert!(convert_to_message(&json!({"role": "tool", "content": "r"})).is_err());
    }

    #[test]
    fn openai_round_trip_keeps_text_and_tool_calls() {
        let messages = vec![
            Message::human("hi"),
            Message::Ai(crate::AiMessage {
                content: vec![ContentBlock::ToolCall(crate::ToolCall {
                    extras: Map::new(),
                    id: "c1".into(),
                    name: "f".into(),
                    args: json!({"q": "é"}),
                })],
                ..crate::AiMessage::default()
            }),
        ];
        let openai = convert_to_openai_messages(&messages).unwrap();
        assert_eq!(openai[1]["tool_calls"][0]["function"]["arguments"], json!("{\"q\": \"é\"}"));
        let back = convert_to_messages(&openai).unwrap();
        assert_eq!(back[0].text(), "hi");
        assert_eq!(back[0].id(), None);
        let Message::Ai(ai) = &back[1] else { panic!() };
        assert_eq!(ai.tool_calls().next().unwrap().args, json!({"q": "é"}));
    }
}
