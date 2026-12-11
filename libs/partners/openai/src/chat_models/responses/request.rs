//! Request payloads, LangChain's `_construct_responses_api_payload` and
//! `_construct_responses_api_input`.

use std::collections::HashSet;

use langchain_core::language_models::{ChatRequest, ToolChoice, set_additional_properties_false};
use langchain_core::messages::DataContent;
use langchain_core::{AiMessage, ContentBlock, Error, Message, Result, ToolMessage};
use serde_json::{Map, Value, json};

use super::FUNCTION_CALL_IDS;
use crate::Compatibility;
use crate::pyjson::{self, COMPACT, UNICODE};

/// Prefix of the ids LangChain generates itself (`LC_AUTO_PREFIX`), which
/// the API would reject.
const LC_AUTO_PREFIX: &str = "lc_";

/// Python's `WellKnownTools`: a tool choice naming one of these, and no
/// function tool, picks the hosted tool.
pub(crate) const WELL_KNOWN_TOOLS: &[&str] = &[
    "file_search",
    "web_search_preview",
    "web_search",
    "computer_use_preview",
    "code_interpreter",
    "mcp",
    "image_generation",
    "tool_search",
    "apply_patch",
];

/// Input items of user and system messages that go to the top level of the
/// input instead of into the message.
const NON_MESSAGE_ITEM_TYPES: &[&str] = &[
    "mcp_approval_response",
    "tool_search_output",
    "apply_patch_call_output",
    "configuration_update",
];

/// Output items an assistant message sends back as they are.
const ECHOED_ITEM_TYPES: &[&str] = &[
    "compaction",
    "web_search_call",
    "file_search_call",
    "function_call",
    "computer_call",
    "custom_tool_call",
    "code_interpreter_call",
    "mcp_call",
    "mcp_list_tools",
    "mcp_approval_request",
    "tool_search_call",
    "tool_search_output",
    "apply_patch_call",
    "apply_patch_call_output",
];

const ADDITIONAL_TOOLS: &str = "additional_tools";

/// Everything a payload is built from.
pub(crate) struct Parts<'a> {
    pub model: &'a str,
    pub request: &'a ChatRequest,
    pub stream: bool,
    pub compat: &'a Compatibility,
    /// Model-level body fields (`model_kwargs` and the model's settings).
    pub body_fields: &'a Map<String, Value>,
    /// Request-level body fields from the provider options (invoke kwargs).
    pub request_fields: &'a Map<String, Value>,
    /// Hosted tools from the provider options.
    pub server_tools: &'a [Value],
    /// Tools sent with `defer_loading: true`.
    pub deferred: &'a [&'a str],
    pub use_previous_response_id: bool,
    /// `_default_strict_off`, unless `_leave_strict_unset` was given.
    pub default_strict_off: bool,
}

/// The payload of `responses.create`.
pub(crate) fn payload(parts: &Parts<'_>) -> Result<Map<String, Value>> {
    let request = parts.request;
    let mut payload = Map::new();
    payload.insert("model".into(), parts.model.into());
    if parts.stream {
        payload.insert("stream".into(), true.into());
    }
    // `_default_params`, then the request's own settings, then invoke kwargs.
    for (name, value) in parts.body_fields {
        payload.insert(name.clone(), value.clone());
    }
    if let Some(temperature) = request.temperature {
        payload.insert("temperature".into(), f32_value(temperature));
    }
    if let Some(max) = request.max_tokens {
        payload.insert("max_tokens".into(), max.into());
    }
    if let Some(parallel) = request.parallel_tool_calls {
        payload.insert("parallel_tool_calls".into(), parallel.into());
    }
    if request.logprobs.is_some() {
        // `responses.create` has no `logprobs` argument.
        return Err(Error::InvalidInput(
            "the Responses API has no `logprobs`; include \
             `message.output_text.logprobs` instead"
                .into(),
        ));
    }
    if let Some(top) = request.top_logprobs {
        payload.insert("top_logprobs".into(), top.into());
    }
    if let Some(effort) = &request.reasoning_effort {
        payload.insert("reasoning_effort".into(), effort.clone().into());
    }
    for (name, value) in parts.request_fields {
        payload.insert(name.clone(), value.clone());
    }

    // Legacy parameters.
    for legacy in ["max_tokens", "max_completion_tokens"] {
        if let Some(value) = payload.remove(legacy) {
            payload.insert("max_output_tokens".into(), value);
        }
    }
    if let Some(effort) = payload.remove("reasoning_effort")
        && !payload.contains_key("reasoning")
    {
        payload.insert("reasoning".into(), json!({"effort": effort}));
    }
    // No `stop` in the Responses API.
    payload.remove("stop");
    let effort_none = payload
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .is_some_and(|effort| effort == "none");
    if parts.model.starts_with("gpt-5") && !parts.model.contains("chat") && !effort_none {
        payload.remove("temperature");
    }

    let mut messages: &[Message] = &request.messages;
    if parts.use_previous_response_id
        && let Some((last, id)) = last_messages(messages)
    {
        payload.insert("previous_response_id".into(), id.into());
        messages = last;
    }
    let store = payload.get("store").and_then(Value::as_bool);
    payload.insert("input".into(), Value::Array(input(messages, store, parts.compat)?));

    let tools = tools(parts)?;
    if !tools.is_empty() {
        payload.insert("tools".into(), Value::Array(tools));
    }
    let choice = request.tool_choice.as_ref().and_then(|c| tool_choice(c, request));
    if let Some(choice) = choice {
        payload.insert("tool_choice".into(), choice);
    }

    if let Some(format) = text_format(request, parts.compat) {
        set_text_field(&mut payload, "format", format);
    }
    if let Some(verbosity) = payload.remove("verbosity")
        && !verbosity.is_null()
    {
        set_text_field(&mut payload, "verbosity", verbosity);
    }
    Ok(payload)
}

/// An `f32` as the decimal number it was written as, not its `f64` widening.
pub(crate) fn f32_value(value: f32) -> Value {
    value
        .to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// Sets `key` of the payload's `text` object, which is made an object if it
/// is missing or not one.
fn set_text_field(payload: &mut Map<String, Value>, key: &str, value: Value) {
    let mut text = match payload.remove("text") {
        Some(Value::Object(text)) => text,
        _ => Map::new(),
    };
    text.insert(key.into(), value);
    payload.insert("text".into(), Value::Object(text));
}

/// `text.format` of the request's output schema or JSON mode.
fn text_format(request: &ChatRequest, compat: &Compatibility) -> Option<Value> {
    match &request.output_schema {
        None if request.json_mode => Some(json!({"type": "json_object"})),
        None => None,
        Some(schema) => {
            let mut format = Map::new();
            format.insert("type".into(), "json_schema".into());
            if !request.output_schema_unnamed {
                format.insert("name".into(), Value::String(schema.name.clone()));
            }
            if let Some(description) = &request.output_schema_description {
                format.insert("description".into(), Value::String(description.clone()));
            }
            if let Some(strict) = request.output_schema_strict.or(compat.schema_strict) {
                format.insert("strict".into(), Value::Bool(strict));
            }
            format.insert("schema".into(), schema.schema.clone());
            Some(Value::Object(format))
        }
    }
}

/// Function tools in the Responses format, `strict: false` unless set, then
/// the hosted tools.
fn tools(parts: &Parts<'_>) -> Result<Vec<Value>> {
    let request = parts.request;
    let mut out = Vec::with_capacity(request.tools.len() + parts.server_tools.len());
    for tool in &request.tools {
        let extras = request.extras_of(&tool.name);
        if let Some(custom) =
            extras.and_then(|e| e.get(crate::CUSTOM_TOOL)).filter(|c| is_truthy(c))
        {
            // `convert_to_openai_tool` of a `custom_tool`.
            let mut object = Map::new();
            object.insert("type".into(), "custom".into());
            object.insert("name".into(), tool.name.clone().into());
            object.insert("description".into(), tool.description.clone().into());
            if custom.is_object() {
                object.insert("format".into(), custom.clone());
            }
            out.push(Value::Object(object));
            continue;
        }
        let mut parameters = tool.parameters.clone();
        if request.strict == Some(true) {
            set_additional_properties_false(&mut parameters);
        }
        let mut object = Map::new();
        object.insert("type".into(), "function".into());
        object.insert("name".into(), tool.name.clone().into());
        object.insert("description".into(), tool.description.clone().into());
        object.insert("parameters".into(), parameters);
        if let Some(strict) = request.strict {
            object.insert("strict".into(), strict.into());
        }
        let passthrough: Map<String, Value> = extras
            .into_iter()
            .flatten()
            .filter(|(key, _)| parts.compat.tool_extras.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        if parts.deferred.contains(&tool.name.as_str())
            && !passthrough.contains_key("defer_loading")
        {
            object.insert("defer_loading".into(), true.into());
        }
        object.extend(passthrough);
        out.push(default_strict_off(Value::Object(object), parts.default_strict_off));
    }
    for tool in parts.server_tools {
        out.push(server_tool(tool, parts.stream, parts.default_strict_off)?);
    }
    Ok(out)
}

/// A hosted tool as `_construct_responses_api_payload` sends it; function
/// tools in the Chat Completions format are flattened.
fn server_tool(tool: &Value, stream: bool, strict_off: bool) -> Result<Value> {
    let kind = tool.get("type").and_then(Value::as_str).unwrap_or_default();
    if kind == "function" {
        let Some(Value::Object(object)) = Some(tool.clone()) else { return Ok(tool.clone()) };
        let mut flat = Map::new();
        flat.insert("type".into(), "function".into());
        if let Some(Value::Object(function)) = object.get("function") {
            flat.extend(function.clone());
        }
        for (key, value) in object {
            if key != "type" && key != "function" {
                flat.insert(key, value);
            }
        }
        return Ok(default_strict_off(Value::Object(flat), strict_off));
    }
    if kind == "image_generation" {
        if tool.get("partial_images").is_some() {
            return Err(Error::InvalidInput(
                "Partial image generation is not yet supported via the LangChain ChatOpenAI \
                 client. Please drop the 'partial_images' key from the image_generation tool."
                    .into(),
            ));
        }
        if stream {
            // OpenAI requires it while streaming; partial images are ignored.
            let mut tool = tool.clone();
            if let Value::Object(object) = &mut tool {
                object.insert("partial_images".into(), 1.into());
            }
            return Ok(tool);
        }
    }
    Ok(tool.clone())
}

/// `_default_strict_off`, when `on`.
fn default_strict_off(mut tool: Value, on: bool) -> Value {
    if on
        && let Value::Object(object) = &mut tool
        && object.get("strict").is_none_or(Value::is_null)
    {
        object.insert("strict".into(), false.into());
    }
    tool
}

/// `tool_choice` in the Responses format.
pub(crate) fn tool_choice(choice: &ToolChoice, request: &ChatRequest) -> Option<Value> {
    Some(match choice {
        ToolChoice::Auto => "auto".into(),
        ToolChoice::None => "none".into(),
        ToolChoice::Required | ToolChoice::Any => "required".into(),
        ToolChoice::Tool(name) => {
            let is_function = request.tools.iter().any(|t| &t.name == name);
            if !is_function && WELL_KNOWN_TOOLS.contains(&name.as_str()) {
                json!({"type": name})
            } else {
                json!({"type": "function", "name": name})
            }
        }
        _ => return None,
    })
}

/// `_get_last_messages`: the messages after the last reply whose
/// `response_metadata["id"]` is a response id, and that id.
fn last_messages(messages: &[Message]) -> Option<(&[Message], String)> {
    for (i, message) in messages.iter().enumerate().rev() {
        if let Message::Ai(reply) = message
            && let Some(id) = reply.response_metadata.get("id").and_then(Value::as_str)
            && id.starts_with("resp_")
        {
            return Some((&messages[i + 1..], id.to_owned()));
        }
    }
    None
}

/// `_construct_responses_api_input`.
pub(crate) fn input(
    messages: &[Message],
    store: Option<bool>,
    compat: &Compatibility,
) -> Result<Vec<Value>> {
    let mut items: Vec<Value> = Vec::new();
    for message in messages {
        match message {
            Message::Ai(reply) => assistant(reply, store, &mut items)?,
            Message::Tool(result) => items.push(tool_output(result, compat)?),
            Message::System {
                content, content_blocks, list_content, additional_kwargs, ..
            } => {
                let role = additional_kwargs
                    .get("__openai_role__")
                    .and_then(Value::as_str)
                    .unwrap_or("system")
                    .to_owned();
                if content_blocks.is_empty() && !list_content {
                    items.push(json!({"content": content, "role": role, "type": "message"}));
                } else {
                    user_or_system(content_blocks, &role, true, compat, &mut items)?;
                }
            }
            Message::Human { content, .. } => match content.as_slice() {
                [ContentBlock::Text { text, extras, .. }]
                    if !extras.contains_key("prompt_cache_breakpoint") =>
                {
                    items.push(json!({"content": text, "role": "user", "type": "message"}));
                }
                blocks => user_or_system(blocks, "user", false, compat, &mut items)?,
            },
            Message::Remove(_) => {
                return Err(Error::InvalidInput(
                    "a RemoveMessage cannot be sent to a chat model".into(),
                ));
            }
        }
    }
    Ok(items)
}

/// A user or system message with list content.
fn user_or_system(
    blocks: &[ContentBlock],
    role: &str,
    system: bool,
    compat: &Compatibility,
    items: &mut Vec<Value>,
) -> Result<()> {
    let mut parts = Vec::with_capacity(blocks.len());
    for block in blocks {
        let raw = match block {
            ContentBlock::NonStandard { value, .. } => value.clone(),
            ContentBlock::Provider { .. } => continue,
            other => match input_part(other, compat)? {
                Some(part) => {
                    parts.push(part);
                    continue;
                }
                None => serde_json::to_value(other).unwrap_or(Value::Null),
            },
        };
        let kind = raw.get("type").and_then(Value::as_str).unwrap_or_default();
        if kind == ADDITIONAL_TOOLS && !system {
            return Err(Error::InvalidInput(
                "`additional_tools` must be carried on a `SystemMessage`. OpenAI restricts the \
                 input item to `role: \"developer\"`, so it cannot be sent on any other message."
                    .into(),
            ));
        }
        if matches!(kind, "input_text" | "input_image" | "input_file") {
            parts.push(raw);
        } else if NON_MESSAGE_ITEM_TYPES.contains(&kind) || (kind == ADDITIONAL_TOOLS && system) {
            items.push(raw);
        }
        // Anything else is dropped, as in LangChain.
    }
    if !parts.is_empty() {
        items.push(json!({"content": parts, "role": role, "type": "message"}));
    }
    Ok(())
}

/// A text or data block as a Responses input part: `input_text`,
/// `input_image` or `input_file`. Audio becomes `input_audio`, which the
/// Responses API has no place for, so it is dropped (`None`), as in
/// LangChain; so are blocks of other types.
fn input_part(block: &ContentBlock, compat: &Compatibility) -> Result<Option<Value>> {
    let breakpoint = |part: &mut Map<String, Value>, extras: &Map<String, Value>| {
        if compat.prompt_cache_breakpoints
            && let Some(value) = extras.get("prompt_cache_breakpoint")
        {
            part.insert("prompt_cache_breakpoint".into(), value.clone());
        }
    };
    let mut part = Map::new();
    match block {
        ContentBlock::Text { text, extras, .. } => {
            part.insert("type".into(), "input_text".into());
            part.insert("text".into(), text.clone().into());
            breakpoint(&mut part, extras);
        }
        ContentBlock::Image(data) => {
            part = input_image(data, compat)?;
            breakpoint(&mut part, &data.extras);
        }
        ContentBlock::File(data) => {
            part = input_file(data, compat)?;
            breakpoint(&mut part, &data.extras);
        }
        ContentBlock::Audio(data) => {
            if data.base64.is_none() {
                return invalid(compat, "Key base64 is required for audio blocks.");
            }
            return Ok(None);
        }
        ContentBlock::Video(data) if has_data(data) => {
            return invalid(compat, "Block of type video is not supported.");
        }
        ContentBlock::PlainText(p) if has_data(&p.data) => {
            return invalid(compat, "Block of type text-plain is not supported.");
        }
        _ => return Ok(None),
    }
    Ok(Some(Value::Object(part)))
}

fn has_data(data: &DataContent) -> bool {
    data.url.is_some() || data.base64.is_some() || data.file_id.is_some()
}

fn invalid<T>(compat: &Compatibility, message: &str) -> Result<T> {
    Err(Error::InvalidInput(format!("{}: {message}", compat.provider)))
}

/// `convert_to_openai_data_block(block, api="responses")` of an image.
fn input_image(data: &DataContent, compat: &Compatibility) -> Result<Map<String, Value>> {
    let url = if let Some(url) = &data.url {
        url.clone()
    } else if let Some(base64) = &data.base64 {
        let Some(mime) = &data.mime_type else {
            return invalid(compat, "mime_type key is required for base64 data.");
        };
        format!("data:{mime};base64,{base64}")
    } else {
        return invalid(compat, "Unsupported source type. Only 'url' and 'base64' are supported.");
    };
    let mut part = Map::new();
    part.insert("type".into(), "input_image".into());
    part.insert("image_url".into(), url.into());
    if let Some(detail) = data.extras.get("detail").filter(|d| is_truthy(d)) {
        part.insert("detail".into(), detail.clone());
    }
    Ok(part)
}

/// `convert_to_openai_data_block(block, api="responses")` of a file.
fn input_file(data: &DataContent, compat: &Compatibility) -> Result<Map<String, Value>> {
    let mut part = Map::new();
    part.insert("type".into(), "input_file".into());
    if let Some(base64) = &data.base64 {
        let Some(mime) = &data.mime_type else {
            return invalid(compat, "mime_type is required for base64 file data.");
        };
        part.insert("file_data".into(), format!("data:{mime};base64,{base64}").into());
        part.insert("filename".into(), data.filename().unwrap_or("LC_AUTOGENERATED").into());
    } else if let Some(file_id) = &data.file_id {
        part.insert("file_id".into(), file_id.clone().into());
    } else if let Some(url) = &data.url {
        part.insert("file_url".into(), url.clone().into());
    } else {
        return invalid(compat, "Keys base64, url, or file_id required for file blocks.");
    }
    Ok(part)
}

/// Python truthiness of a JSON value.
pub(crate) fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
    }
}

/// A tool result: a `computer_call_output`, a `custom_tool_call_output` or
/// a `function_call_output`.
fn tool_output(result: &ToolMessage, compat: &Compatibility) -> Result<Value> {
    if let Some(output) = computer_call_output(result) {
        return Ok(output);
    }
    if let Some(output) = custom_tool_output(result) {
        return Ok(output);
    }
    let output = if result.is_multimodal() {
        let mut parts = Vec::with_capacity(result.content_blocks.len());
        let mut valid = true;
        for block in &result.content_blocks {
            let part = match block {
                ContentBlock::NonStandard { value, .. } => value.clone(),
                ContentBlock::Audio(data) => {
                    let format =
                        data.mime_type.as_deref().map(|m| m.rsplit('/').next().unwrap_or(m));
                    json!({"type": "input_audio", "input_audio": {
                        "data": data.base64, "format": format}})
                }
                other => match input_part(other, compat)? {
                    Some(part) => part,
                    None => continue,
                },
            };
            let kind = part.get("type").and_then(Value::as_str).unwrap_or_default();
            valid &= matches!(kind, "input_text" | "input_image" | "input_file");
            parts.push(part);
        }
        if valid {
            Value::Array(parts)
        } else {
            // `_stringify`.
            Value::String(pyjson::dumps(&parts, UNICODE)?)
        }
    } else {
        // LangChain sends the content as it is: `status="error"` (here
        // `is_error`) is not sent, and the tool node already wrote the error
        // into the content.
        Value::String(result.content.clone())
    };
    Ok(json!({"type": "function_call_output", "output": output, "call_id": result.tool_call_id}))
}

/// `_make_computer_call_output_from_message`.
fn computer_call_output(result: &ToolMessage) -> Option<Value> {
    let flagged = result.additional_kwargs.get("type").and_then(Value::as_str)
        == Some("computer_call_output");
    let mut output = None;
    if result.is_multimodal() {
        for block in &result.content_blocks {
            let ContentBlock::NonStandard { value, .. } = block else { continue };
            let kind = value.get("type").and_then(Value::as_str);
            if flagged && kind == Some("input_image") {
                output = Some(json!({
                    "call_id": result.tool_call_id,
                    "type": "computer_call_output",
                    "output": value,
                }));
                break;
            }
            if kind == Some("computer_call_output") {
                output = Some(value.clone());
                break;
            }
        }
    } else if flagged {
        output = Some(json!({
            "call_id": result.tool_call_id,
            "type": "computer_call_output",
            "output": {"type": "input_image", "image_url": result.content},
        }));
    }
    let mut output = output?;
    if let (Some(checks), Value::Object(object)) =
        (result.additional_kwargs.get("acknowledged_safety_checks"), &mut output)
    {
        object.insert("acknowledged_safety_checks".into(), checks.clone());
    }
    Some(output)
}

/// `_make_custom_tool_output_from_message`.
fn custom_tool_output(result: &ToolMessage) -> Option<Value> {
    result.content_blocks.iter().find_map(|block| {
        let ContentBlock::NonStandard { value, .. } = block else { return None };
        if value.get("type").and_then(Value::as_str) != Some("custom_tool_call_output") {
            return None;
        }
        if value.get("call_id").is_some() {
            return Some(value.clone());
        }
        let output = value.get("output").filter(|o| is_truthy(o)).cloned();
        Some(json!({
            "type": "custom_tool_call_output",
            "call_id": result.tool_call_id,
            "output": output.unwrap_or_else(|| "".into()),
        }))
    })
}

/// An assistant message as output items: LangChain's v1 conversion
/// (`_convert_from_v1_to_responses`), then the items it sends back.
fn assistant(reply: &AiMessage, store: Option<bool>, items: &mut Vec<Value>) -> Result<()> {
    let ids = reply.additional_kwargs.get(FUNCTION_CALL_IDS).and_then(Value::as_object);
    let custom_calls: HashSet<&str> = reply
        .content
        .iter()
        .filter_map(|block| match block {
            ContentBlock::NonStandard { value, .. }
                if value.get("type").and_then(Value::as_str) == Some("custom_tool_call") =>
            {
                value.get("call_id").and_then(Value::as_str)
            }
            _ => None,
        })
        .collect();
    let mut v1 = Vec::with_capacity(reply.content.len());
    // Tool calls of the message (`message.tool_calls` and
    // `message.invalid_tool_calls`) for the function calls added at the end.
    let mut calls: Vec<(String, String, String)> = Vec::new();
    for block in &reply.content {
        match block {
            ContentBlock::Provider { .. } => {}
            ContentBlock::ToolCall(call) => {
                calls.push((
                    call.id.clone(),
                    call.name.clone(),
                    pyjson::dumps(&call.args, UNICODE)?,
                ));
                if custom_calls.contains(call.id.as_str()) {
                    continue;
                }
                // The block's `extras` (`item_id`, `status`, `namespace`,
                // `async`, ...); the item id also from LangChain's v0.3 map.
                let mut extras = call.extras.clone();
                if !extras.contains_key("item_id")
                    && let Some(id) = ids.and_then(|ids| ids.get(&call.id))
                {
                    extras.insert("item_id".into(), id.clone());
                }
                let mut value = json!({"type": "tool_call", "id": call.id, "name": call.name,
                                       "args": call.args});
                if !extras.is_empty() {
                    value["extras"] = Value::Object(extras);
                }
                v1.push(value);
            }
            ContentBlock::InvalidToolCall { id, name, args, .. } => {
                calls.push((id.clone(), name.clone(), args.clone()));
                v1.push(json!({"type": "invalid_tool_call"}));
            }
            ContentBlock::Text { text, extras, id, annotations, .. } => {
                // `_format_message_content` rewrites a text block with a
                // cache breakpoint, losing its id and annotations.
                if let Some(breakpoint) = extras.get("prompt_cache_breakpoint") {
                    v1.push(json!({"type": "text", "text": text,
                                   "prompt_cache_breakpoint": breakpoint}));
                    continue;
                }
                let mut value = json!({"type": "text", "text": text});
                if !annotations.is_empty() {
                    value["annotations"] = serde_json::to_value(annotations).unwrap_or_default();
                }
                if let Some(id) = id {
                    value["id"] = id.clone().into();
                }
                if let Some(phase) = extras.get("phase") {
                    value["phase"] = phase.clone();
                }
                if !extras.is_empty() {
                    value["extras"] = Value::Object(extras.clone());
                }
                v1.push(value);
            }
            block @ ContentBlock::ServerToolResult(result) => {
                let mut value = serde_json::to_value(block).unwrap_or_default();
                // A status in the extras means the item had no standard one.
                if result.extras.contains_key("status")
                    && let Value::Object(object) = &mut value
                {
                    object.remove("status");
                }
                v1.push(value);
            }
            block @ ContentBlock::ServerToolCall(call) => {
                let mut value = serde_json::to_value(block).unwrap_or_default();
                if call.args.is_null()
                    && let Value::Object(object) = &mut value
                {
                    object.remove("args");
                }
                v1.push(value);
            }
            other => v1.push(serde_json::to_value(other).unwrap_or_default()),
        }
    }
    let content = from_v1(v1, &calls)?;
    for block in content {
        let Some(kind) = block.get("type").and_then(Value::as_str).map(str::to_owned) else {
            continue;
        };
        match kind.as_str() {
            "text" | "output_text" | "refusal" => {
                let id = block.get("id").and_then(Value::as_str).map(str::to_owned);
                let phase = block.get("phase").cloned();
                let new_block = if kind == "refusal" {
                    json!({"type": "refusal", "refusal": block.get("refusal")})
                } else {
                    let Some(text) = block.get("text").filter(|t| !t.is_null()) else { continue };
                    let annotations: Vec<Value> = block
                        .get("annotations")
                        .and_then(Value::as_array)
                        .into_iter()
                        .flatten()
                        .map(annotation_from_lc)
                        .collect();
                    json!({"type": "output_text", "text": text, "annotations": annotations})
                };
                let existing = items.iter_mut().find(|item| {
                    item.get("id").and_then(Value::as_str).is_some_and(|i| Some(i) == id.as_deref())
                });
                if let Some(Value::Object(item)) = existing {
                    let content = item.entry("content").or_insert_with(|| Value::Array(Vec::new()));
                    if let Value::Array(content) = content {
                        content.push(new_block);
                    }
                    if let Some(phase) = phase.filter(|p| !p.is_null()) {
                        item.insert("phase".into(), phase);
                    }
                } else {
                    let mut item = Map::new();
                    item.insert("type".into(), "message".into());
                    item.insert("content".into(), Value::Array(vec![new_block]));
                    item.insert("role".into(), "assistant".into());
                    if store != Some(false)
                        && let Some(id) =
                            id.filter(|i| !i.is_empty() && !i.starts_with(LC_AUTO_PREFIX))
                    {
                        item.insert("id".into(), id.into());
                    }
                    if let Some(phase) = phase.filter(|p| !p.is_null()) {
                        item.insert("phase".into(), phase);
                    }
                    items.push(Value::Object(item));
                }
            }
            "reasoning" => {
                let encrypted = block.get("encrypted_content").is_some_and(is_truthy);
                if store != Some(false) || encrypted {
                    items.push(pop_index(block));
                }
            }
            "image_generation_call" => {
                if store != Some(false) {
                    items.push(json!({"type": "image_generation_call", "id": block.get("id")}));
                } else {
                    let call = pop_index(block);
                    let more = call
                        .as_object()
                        .is_some_and(|o| o.keys().any(|k| k != "type" && k != "id"));
                    if more {
                        items.push(call);
                    }
                }
            }
            kind if ECHOED_ITEM_TYPES.contains(&kind) => items.push(pop_index(block)),
            _ => {}
        }
    }
    // Function calls of tool calls not already sent.
    let sent: HashSet<String> = items
        .iter()
        .filter(|item| {
            matches!(
                item.get("type").and_then(Value::as_str),
                Some("function_call" | "custom_tool_call")
            )
        })
        .filter_map(|item| item.get("call_id").and_then(Value::as_str).map(str::to_owned))
        .collect();
    for (id, name, arguments) in calls {
        if !sent.contains(&id) {
            items.push(json!({"type": "function_call", "name": name, "arguments": arguments,
                              "call_id": id}));
        }
    }
    Ok(())
}

/// `_pop_index_and_sub_index`.
fn pop_index(mut block: Value) -> Value {
    if let Value::Object(object) = &mut block {
        object.remove("index");
        if let Some(Value::Array(summary)) = object.get_mut("summary") {
            for part in summary {
                if let Value::Object(part) = part {
                    part.remove("index");
                }
            }
        }
    }
    block
}

/// `_format_annotation_from_lc`.
fn annotation_from_lc(annotation: &Value) -> Value {
    let mut annotation = annotation.clone();
    if annotation.get("type").and_then(Value::as_str) == Some("file_citation")
        && let Value::Object(object) = &mut annotation
        && let Some(index) = object.remove("file_index")
    {
        object.insert("index".into(), index);
    }
    annotation
}

/// `_convert_annotation_from_v1`.
fn annotation_from_v1(annotation: &Value) -> Value {
    let get = |key: &str| annotation.get(key);
    match get("type").and_then(Value::as_str) {
        Some("citation") => {
            let mut out = Map::new();
            for field in ["end_index", "start_index"] {
                if let Some(value) = get(field) {
                    out.insert(field.into(), value.clone());
                }
            }
            let extras = get("extras").and_then(Value::as_object).filter(|e| !e.is_empty());
            if let Some(url) = get("url") {
                if let Some(title) = get("title") {
                    out.insert("title".into(), title.clone());
                }
                out.insert("type".into(), "url_citation".into());
                out.insert("url".into(), url.clone());
                if let Some(extras) = extras {
                    out.extend(extras.clone());
                }
            } else {
                out.insert("type".into(), "file_citation".into());
                if let Some(extras) = extras {
                    out.extend(extras.clone());
                }
                if let Some(title) = get("title") {
                    out.insert("filename".into(), title.clone());
                }
            }
            Value::Object(out)
        }
        Some("non_standard_annotation") => get("value").cloned().unwrap_or(Value::Null),
        _ => annotation.clone(),
    }
}

/// `_convert_from_v1_to_responses`. `calls` are the message's tool calls
/// (id, name, arguments).
fn from_v1(content: Vec<Value>, calls: &[(String, String, String)]) -> Result<Vec<Value>> {
    let mut out = Vec::with_capacity(content.len());
    for block in content {
        let Some(kind) = block.get("type").and_then(Value::as_str) else { continue };
        let extras = block.get("extras").and_then(Value::as_object).cloned().unwrap_or_default();
        match kind {
            "text" if block.get("annotations").is_some() => {
                let mut block = block.clone();
                let annotations: Vec<Value> = block["annotations"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(annotation_from_v1)
                    .collect();
                block["annotations"] = Value::Array(annotations);
                out.push(block);
            }
            "refusal" => {
                let refusal = block.get("refusal").filter(|r| is_truthy(r));
                let Some(refusal) = refusal else { continue };
                let mut new_block = json!({"type": "refusal", "refusal": refusal});
                if let Some(id) = block.get("id") {
                    new_block["id"] = id.clone();
                }
                if let Some(phase) = block.get("phase").or_else(|| extras.get("phase")) {
                    new_block["phase"] = phase.clone();
                }
                out.push(new_block);
            }
            "tool_call" => {
                let id = block.get("id").cloned().unwrap_or(Value::Null);
                let mut new_block = Map::new();
                new_block.insert("type".into(), "function_call".into());
                new_block.insert("call_id".into(), id.clone());
                if let Some(item_id) = extras.get("item_id") {
                    new_block.insert("id".into(), item_id.clone());
                }
                if let Some(name) = block.get("name") {
                    new_block.insert("name".into(), name.clone());
                }
                if let Some(arguments) = extras.get("arguments") {
                    new_block.insert("arguments".into(), arguments.clone());
                }
                if !new_block.contains_key("arguments") {
                    let args = block.get("args").cloned().unwrap_or(Value::Null);
                    let known = calls.iter().any(|(call, _, _)| Some(call.as_str()) == id.as_str());
                    if known {
                        new_block.insert("arguments".into(), pyjson::dumps(&args, COMPACT)?.into());
                    }
                }
                for key in ["status", "namespace", "async"] {
                    if let Some(value) = extras.get(key) {
                        new_block.insert(key.into(), value.clone());
                    }
                }
                out.push(Value::Object(new_block));
            }
            "server_tool_call"
                if block.get("name").and_then(Value::as_str) == Some("tool_search") =>
            {
                let mut new_block = Map::new();
                new_block.insert("id".into(), block.get("id").cloned().unwrap_or(Value::Null));
                if let Some(status) = extras.get("status").filter(|s| is_truthy(s)) {
                    new_block.insert("status".into(), status.clone());
                }
                new_block.insert("type".into(), "tool_search_call".into());
                if let Some(args) = block.get("args") {
                    new_block.insert("arguments".into(), args.clone());
                }
                if let Some(execution) = extras.get("execution").filter(|s| is_truthy(s)) {
                    new_block.insert("execution".into(), execution.clone());
                }
                out.push(Value::Object(new_block));
            }
            "server_tool_result"
                if extras.get("name").and_then(Value::as_str) == Some("tool_search") =>
            {
                let mut new_block = Map::new();
                let id = block.get("tool_call_id").cloned().unwrap_or_else(|| "".into());
                new_block.insert("id".into(), id);
                match block.get("status").and_then(Value::as_str) {
                    Some("success") => {
                        new_block.insert("status".into(), "completed".into());
                    }
                    Some("error") => {
                        new_block.insert("status".into(), "failed".into());
                    }
                    Some(status) if !status.is_empty() => {
                        new_block.insert("status".into(), status.into());
                    }
                    _ => {}
                }
                new_block.insert("type".into(), "tool_search_output".into());
                new_block.insert("execution".into(), "server".into());
                if let Some(tools) = block.get("output").and_then(|o| o.get("tools")) {
                    new_block.insert("tools".into(), tools.clone());
                }
                out.push(Value::Object(new_block));
            }
            "image"
                if block.get("base64").is_some()
                    && block
                        .get("id")
                        .and_then(Value::as_str)
                        .is_some_and(|i| i.starts_with("ig_")) =>
            {
                let mut new_block = Map::new();
                new_block.insert("type".into(), "image_generation_call".into());
                new_block.insert("result".into(), block["base64"].clone());
                for key in ["id", "status"] {
                    if let Some(value) = block.get(key).or_else(|| extras.get(key)) {
                        new_block.insert(key.into(), value.clone());
                    }
                }
                out.push(Value::Object(new_block));
            }
            "non_standard" if block.get("value").is_some() => out.push(block["value"].clone()),
            _ => out.push(block),
        }
    }
    let imploded = implode_reasoning(out);
    Ok(consolidate_calls(imploded))
}

/// Whether two reasoning fragments are of the same item.
fn same_reasoning_item(first: &Map<String, Value>, second: &Map<String, Value>) -> bool {
    match (first.get("id"), second.get("id")) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// `_implode_reasoning_blocks`.
fn implode_reasoning(blocks: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(blocks.len());
    let mut iter = blocks.into_iter().peekable();
    while let Some(block) = iter.next() {
        let Value::Object(object) = block else {
            out.push(block);
            continue;
        };
        let is_reasoning = object.get("type").and_then(Value::as_str) == Some("reasoning");
        if !is_reasoning || object.contains_key("summary") {
            out.push(Value::Object(object));
            continue;
        }
        if !object.contains_key("reasoning") {
            let mut item = object.clone();
            item.insert("summary".into(), Value::Array(Vec::new()));
            if let Some(Value::Object(extras)) = item.remove("extras") {
                item.extend(extras);
            }
            out.push(Value::Object(item));
            continue;
        }
        let text =
            |o: &Map<String, Value>| o.get("reasoning").cloned().unwrap_or_else(|| "".into());
        let mut summary = vec![json!({"type": "summary_text", "text": text(&object)})];
        let mut common: Map<String, Value> = object
            .iter()
            .filter(|(k, _)| *k != "reasoning")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        if let Some(Value::Object(extras)) = common.remove("extras") {
            common.extend(extras);
        }
        while let Some(Value::Object(next)) = iter.peek() {
            let joins = next.get("type").and_then(Value::as_str) == Some("reasoning")
                && next.contains_key("reasoning")
                && same_reasoning_item(&object, next);
            if !joins {
                break;
            }
            summary.push(json!({"type": "summary_text", "text": text(next)}));
            iter.next();
        }
        common.insert("summary".into(), Value::Array(summary));
        out.push(Value::Object(common));
    }
    out
}

/// LangChain's server tool status as the API's.
fn item_status(result: &Value) -> Option<Value> {
    match result.get("status").and_then(Value::as_str) {
        Some("success") => Some("completed".into()),
        Some("error") => Some("failed".into()),
        Some(_) => None,
        None => {
            result.get("extras").and_then(|e| e.get("status")).filter(|s| is_truthy(s)).cloned()
        }
    }
}

/// `_consolidate_calls`: a server tool call followed by its result becomes
/// one output item again.
fn consolidate_calls(items: Vec<Value>) -> Vec<Value> {
    let mut out = Vec::with_capacity(items.len());
    let mut iter = items.into_iter();
    while let Some(current) = iter.next() {
        if current.get("type").and_then(Value::as_str) != Some("server_tool_call") {
            out.push(current);
            continue;
        }
        let Some(next) = iter.next() else {
            out.push(current);
            break;
        };
        let pairs = next.get("type").and_then(Value::as_str) == Some("server_tool_result")
            && next.get("tool_call_id").is_some()
            && next.get("tool_call_id") == current.get("id");
        let collapsed = if pairs { collapse(&current, &next) } else { None };
        match collapsed {
            Some(item) => out.push(item),
            None => {
                out.push(current);
                out.push(next);
            }
        }
    }
    out
}

/// One item of a server tool call and its result.
fn collapse(call: &Value, result: &Value) -> Option<Value> {
    let id = call.get("id").cloned().unwrap_or(Value::Null);
    let extras = call.get("extras").and_then(Value::as_object).cloned().unwrap_or_default();
    let result_extras =
        result.get("extras").and_then(Value::as_object).cloned().unwrap_or_default();
    let mut item = Map::new();
    item.insert("id".into(), id);
    match call.get("name").and_then(Value::as_str)? {
        "web_search" => {
            if let Some(args) = call.get("args") {
                // Sources are not sent back: OpenAI rejects them.
                item.insert("action".into(), args.clone());
            }
            if let Some(status) = item_status(result) {
                item.insert("status".into(), status);
            }
            item.insert("type".into(), "web_search_call".into());
        }
        "file_search" => {
            if let Some(queries) = call.get("args").and_then(|a| a.get("queries")) {
                item.insert("queries".into(), queries.clone());
            }
            if let Some(output) = result.get("output") {
                item.insert("results".into(), output.clone());
            }
            if let Some(status) = item_status(result) {
                item.insert("status".into(), status);
            }
            item.insert("type".into(), "file_search_call".into());
        }
        "code_interpreter" => {
            if let Some(code) = call.get("args").and_then(|a| a.get("code")) {
                item.insert("code".into(), code.clone());
            }
            if let Some(container) = call.get("container_id").or_else(|| extras.get("container_id"))
            {
                item.insert("container_id".into(), container.clone());
            }
            if let Some(output) = result.get("output") {
                item.insert("outputs".into(), output.clone());
            }
            if let Some(status) = item_status(result) {
                item.insert("status".into(), status);
            }
            item.insert("type".into(), "code_interpreter_call".into());
        }
        "remote_mcp" => {
            if let Some(args) = call.get("args") {
                item.insert("arguments".into(), pyjson::dumps(args, COMPACT).ok()?.into());
            } else if let Some(arguments) = extras.get("arguments") {
                item.insert("arguments".into(), arguments.clone());
            }
            if let Some(name) = extras.get("tool_name").filter(|n| is_truthy(n)) {
                item.insert("name".into(), name.clone());
            }
            if let Some(label) = extras.get("server_label").filter(|n| is_truthy(n)) {
                item.insert("server_label".into(), label.clone());
            }
            item.insert("type".into(), "mcp_call".into());
            if let Some(approval) = extras.get("approval_request_id").filter(|n| is_truthy(n)) {
                item.insert("approval_request_id".into(), approval.clone());
            }
            if let Some(error) = result_extras.get("error").filter(|n| is_truthy(n)) {
                item.insert("error".into(), error.clone());
            }
            if let Some(output) = result.get("output") {
                item.insert("output".into(), output.clone());
            }
            for (key, value) in &extras {
                if !matches!(key.as_str(), "server_label" | "arguments" | "tool_name" | "error") {
                    item.insert(key.clone(), value.clone());
                }
            }
        }
        "mcp_list_tools" => {
            if let Some(label) = extras.get("server_label").filter(|n| is_truthy(n)) {
                item.insert("server_label".into(), label.clone());
            }
            if let Some(output) = result.get("output") {
                item.insert("tools".into(), output.clone());
            }
            item.insert("type".into(), "mcp_list_tools".into());
            if let Some(error) = result_extras.get("error").filter(|n| is_truthy(n)) {
                item.insert("error".into(), error.clone());
            }
            for (key, value) in &extras {
                if !matches!(key.as_str(), "server_label" | "error") {
                    item.insert(key.clone(), value.clone());
                }
            }
        }
        _ => return None,
    }
    Some(Value::Object(item))
}
