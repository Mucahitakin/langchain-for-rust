//! The Python objects LangGraph stores, in the MessagePack extension form of
//! Python's `JsonPlusSerializer` (`_msgpack_default` / `_msgpack_ext_hook`):
//! LangChain messages and documents as Pydantic v2 models
//! (`EXT_PYDANTIC_V2`), `Send` with positional arguments
//! (`EXT_CONSTRUCTOR_POS_ARGS`), and the dataclasses `Interrupt`, `Command`
//! and `TimeoutPolicy` with keyword arguments (`EXT_CONSTRUCTOR_KW_ARGS`).
//!
//! Values here are the JSON forms of the Rust types. A value is written as
//! a Python object only when reading that object back gives the same JSON,
//! so nothing a Rust value holds is lost on the way through Python's form.

use langchain_core::documents::Document;
use langchain_core::messages::{AiMessage, ContentBlock, Message, StopReason, ToolMessage, Usage};
use serde::Deserialize;
use serde_json::{Map, Value, json};

/// `EXT_CONSTRUCTOR_POS_ARGS`.
pub(crate) const EXT_CONSTRUCTOR_POS_ARGS: i8 = 1;
/// `EXT_CONSTRUCTOR_KW_ARGS`.
pub(crate) const EXT_CONSTRUCTOR_KW_ARGS: i8 = 2;
/// `EXT_PYDANTIC_V1`.
pub(crate) const EXT_PYDANTIC_V1: i8 = 4;
/// `EXT_PYDANTIC_V2`.
pub(crate) const EXT_PYDANTIC_V2: i8 = 5;

/// A Python object: extension code, module, class, arguments and, for
/// Pydantic v2 models, the method Python names.
pub(crate) struct PythonObject {
    pub code: i8,
    pub module: &'static str,
    pub class: &'static str,
    pub args: Value,
    pub method: Option<&'static str>,
}

/// The Python object `value` is the JSON form of, if any.
pub(crate) fn to_python(value: &Value) -> Option<PythonObject> {
    let Value::Object(map) = value else { return None };
    // What reading the object back must give: the value itself. Python's
    // `Interrupt` has no node, so only an interrupt with an empty node (as
    // Python's are read) is written as one; a dict with a node, which may be
    // the user's own, stays a dict.
    let object = if let Some(object) = other_message_to_python(map) {
        object
    } else if map.get("role").is_some_and(Value::is_string) {
        message_to_python(value)?
    } else if is_send(map) {
        let mut args = vec![map["node"].clone(), map["arg"].clone()];
        args.extend(map.get("timeout").cloned());
        PythonObject {
            code: EXT_CONSTRUCTOR_POS_ARGS,
            module: "langgraph.types",
            class: "Send",
            args: Value::Array(args),
            method: None,
        }
    } else if is_timeout_policy(map) {
        PythonObject {
            code: EXT_CONSTRUCTOR_KW_ARGS,
            module: "langgraph.types",
            class: "TimeoutPolicy",
            args: json!({
                "run_timeout": map["run_timeout"],
                "idle_timeout": map["idle_timeout"],
                "refresh_on": map["refresh_on"],
            }),
            method: None,
        }
    } else if is_interrupt(map) {
        // Python's dataclass fields.
        PythonObject {
            code: EXT_CONSTRUCTOR_KW_ARGS,
            module: "langgraph.types",
            class: "Interrupt",
            args: json!({
                "value": map["value"],
                "id": map["id"],
                "response_schema": map["response_schema"],
            }),
            method: None,
        }
    } else if let Some(object) = command_to_python(map) {
        object
    } else if is_document(map) {
        let document = Document::deserialize(value).ok()?;
        PythonObject {
            code: EXT_PYDANTIC_V2,
            module: "langchain_core.documents.base",
            class: "Document",
            args: json!({
                "id": document.id,
                "metadata": document.metadata,
                "page_content": document.page_content,
                "type": "Document",
            }),
            method: Some("model_validate_json"),
        }
    } else {
        return None;
    };
    // Only what comes back unchanged.
    (from_python(object.code, object.module, object.class, &object.args).as_ref() == Some(value))
        .then_some(object)
}

/// The fields of a `model_dump()` of LangChain's `ChatMessage` and
/// `FunctionMessage`, which Rust has no message type for and keeps as the
/// dump: `(type, module, class, fields)`.
const OTHER_MESSAGES: [(&str, &str, &str, &[&str]); 4] = [
    (
        "chat",
        "langchain_core.messages.chat",
        "ChatMessage",
        &["content", "additional_kwargs", "response_metadata", "type", "name", "id", "role"],
    ),
    (
        "function",
        "langchain_core.messages.function",
        "FunctionMessage",
        &["content", "additional_kwargs", "response_metadata", "type", "name", "id"],
    ),
    (
        "ChatMessageChunk",
        "langchain_core.messages.chat",
        "ChatMessageChunk",
        &["content", "additional_kwargs", "response_metadata", "type", "name", "id", "role"],
    ),
    (
        "FunctionMessageChunk",
        "langchain_core.messages.function",
        "FunctionMessageChunk",
        &["content", "additional_kwargs", "response_metadata", "type", "name", "id"],
    ),
];

/// The key that marks the JSON form of a message as one of LangChain's
/// chunk classes (`AIMessageChunk` and the others). Rust's [`Message`] has
/// no chunk variant and ignores the key, so a state typed with messages
/// reads a chunk as its message, as `add_messages` turns chunks into
/// messages; a state that keeps the JSON keeps the chunk.
pub(crate) const CHUNK: &str = "chunk";

/// Python's `json.dumps(value)`: [`json_dumps`] with every character
/// outside ASCII escaped (`ensure_ascii=True`).
fn python_json_dumps(value: &Value) -> String {
    let mut out = String::new();
    for c in langchain_core::utils::python::json_dumps(value).chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// A `ChatMessage` or `FunctionMessage` dump, as Python's model.
fn other_message_to_python(map: &Map<String, Value>) -> Option<PythonObject> {
    let kind = map.get("type")?.as_str()?;
    let (_, module, class, fields) = OTHER_MESSAGES.iter().find(|(other, ..)| *other == kind)?;
    if map.len() != fields.len() || !fields.iter().all(|field| map.contains_key(*field)) {
        return None;
    }
    let dump: Map<String, Value> =
        fields.iter().map(|field| ((*field).to_owned(), map[*field].clone())).collect();
    Some(PythonObject {
        code: EXT_PYDANTIC_V2,
        module,
        class,
        args: Value::Object(dump),
        method: Some("model_validate_json"),
    })
}

/// Rust's `Command` (`{"update", "goto"[, "graph"]}`, `goto` a list of
/// `{"Node": name}` and `{"Send": send}`) as Python's dataclass.
fn command_to_python(map: &Map<String, Value>) -> Option<PythonObject> {
    if !map.contains_key("update")
        || !map.keys().all(|key| matches!(key.as_str(), "update" | "goto" | "graph" | "resume"))
    {
        return None;
    }
    let goto: Vec<Value> = map
        .get("goto")?
        .as_array()?
        .iter()
        .map(|goto| match goto.as_object() {
            Some(tagged) if tagged.len() == 1 => match (tagged.get("Node"), tagged.get("Send")) {
                (Some(Value::String(node)), _) => Some(Value::String(node.clone())),
                (_, Some(send @ Value::Object(_))) => Some(send.clone()),
                _ => None,
            },
            _ => None,
        })
        .collect::<Option<_>>()?;
    Some(PythonObject {
        code: EXT_CONSTRUCTOR_KW_ARGS,
        module: "langgraph.types",
        class: "Command",
        args: json!({
            "graph": map.get("graph").cloned().unwrap_or(Value::Null),
            "update": map["update"],
            "resume": map.get("resume").cloned().unwrap_or(Value::Null),
            "goto": goto,
        }),
        method: None,
    })
}

/// Python's `Command.goto` (a node, a `Send` or a list of them) as Rust's
/// route.
fn goto_from_python(goto: &Value) -> Option<Vec<Value>> {
    let one = |goto: &Value| match goto {
        Value::String(node) => Some(json!({ "Node": node })),
        Value::Object(send) if send.get("node").is_some_and(Value::is_string) => {
            Some(json!({ "Send": send }))
        }
        _ => None,
    };
    match goto {
        Value::Null => Some(Vec::new()),
        Value::Array(items) => items.iter().map(one).collect(),
        other => Some(vec![one(other)?]),
    }
}

/// The JSON form of the Rust value for a Python object, if Rust has a type
/// for it.
pub(crate) fn from_python(code: i8, module: &str, class: &str, args: &Value) -> Option<Value> {
    match (code, module, class) {
        (EXT_CONSTRUCTOR_POS_ARGS, "langgraph.types", "Send") => {
            let args = args.as_array()?;
            let node = args.first()?.as_str()?;
            let mut send =
                json!({ "node": node, "arg": args.get(1).cloned().unwrap_or(Value::Null) });
            if let (Some(timeout), Value::Object(map)) = (args.get(2), &mut send)
                && !timeout.is_null()
            {
                map.insert("timeout".into(), timeout.clone());
            }
            Some(send)
        }
        (EXT_CONSTRUCTOR_KW_ARGS, "langgraph.types", "TimeoutPolicy") => {
            let args = args.as_object()?;
            Some(json!({
                "run_timeout": args.get("run_timeout").cloned().unwrap_or(Value::Null),
                "idle_timeout": args.get("idle_timeout").cloned().unwrap_or(Value::Null),
                "refresh_on": args.get("refresh_on").cloned().unwrap_or_else(|| json!("auto")),
            }))
        }
        (EXT_CONSTRUCTOR_KW_ARGS, "langgraph.types", "Command") => {
            let args = args.as_object()?;
            let mut command = Map::new();
            command.insert("update".into(), args.get("update").cloned().unwrap_or(Value::Null));
            let goto = goto_from_python(args.get("goto").unwrap_or(&Value::Null))?;
            command.insert("goto".into(), Value::Array(goto));
            for key in ["graph", "resume"] {
                if let Some(value) = args.get(key).filter(|value| !value.is_null()) {
                    command.insert(key.into(), value.clone());
                }
            }
            Some(Value::Object(command))
        }
        (EXT_CONSTRUCTOR_KW_ARGS, "langgraph.types", "Interrupt") => {
            let args = args.as_object()?;
            Some(json!({
                "id": args.get("id").cloned().unwrap_or_else(|| json!("placeholder-id")),
                // Python's interrupts do not name the node; the graph fills
                // it in from the task that asked.
                "node": args.get("node").cloned().unwrap_or_else(|| json!("")),
                "value": args.get("value").cloned().unwrap_or(Value::Null),
                "response_schema": args.get("response_schema").cloned().unwrap_or(Value::Null),
            }))
        }
        (EXT_PYDANTIC_V1 | EXT_PYDANTIC_V2, "langchain_core.documents.base", "Document") => {
            let args = args.as_object()?;
            let document = Document {
                id: args.get("id").and_then(Value::as_str).map(str::to_owned),
                page_content: args.get("page_content")?.as_str()?.to_owned(),
                metadata: args
                    .get("metadata")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default(),
            };
            serde_json::to_value(document).ok()
        }
        (EXT_PYDANTIC_V1 | EXT_PYDANTIC_V2, module, class)
            if module.starts_with("langchain_core.messages") =>
        {
            let dump = args.as_object()?;
            // Messages Rust has no type for stay their dump.
            if OTHER_MESSAGES.iter().any(|(_, _, other, _)| *other == class) {
                return Some(Value::Object(dump.clone()));
            }
            message_from_python(class, dump)
        }
        _ => None,
    }
}

fn is_send(map: &Map<String, Value>) -> bool {
    let timeout = match map.len() {
        2 => true,
        3 => map.get("timeout").is_some_and(Value::is_object),
        _ => false,
    };
    timeout && map.get("node").is_some_and(Value::is_string) && map.contains_key("arg")
}

/// Rust's `TimeoutPolicy`, Python's dataclass of the same fields.
fn is_timeout_policy(map: &Map<String, Value>) -> bool {
    let seconds =
        |key: &str| map.get(key).is_some_and(|value| value.is_null() || value.is_number());
    map.len() == 3
        && seconds("run_timeout")
        && seconds("idle_timeout")
        && matches!(map.get("refresh_on").and_then(Value::as_str), Some("auto" | "heartbeat"))
}

fn is_interrupt(map: &Map<String, Value>) -> bool {
    map.len() == 4
        && map.get("id").is_some_and(Value::is_string)
        && map.get("node").is_some_and(Value::is_string)
        && map.contains_key("value")
        && map.contains_key("response_schema")
}

fn is_document(map: &Map<String, Value>) -> bool {
    map.get("page_content").is_some_and(Value::is_string)
        && map.get("metadata").is_some_and(Value::is_object)
        && map.keys().all(|key| matches!(key.as_str(), "id" | "page_content" | "metadata"))
}

fn text_only(blocks: &[ContentBlock]) -> Option<&str> {
    match blocks {
        [ContentBlock::Text { text, annotations, id: None, index: None, extras }]
            if annotations.is_empty() && extras.is_empty() =>
        {
            Some(text)
        }
        _ => None,
    }
}

/// LangChain's `content`: the text of a single plain text block, or the
/// list of blocks.
fn content_of(blocks: &[ContentBlock]) -> Value {
    match text_only(blocks) {
        Some(text) => Value::String(text.to_owned()),
        None => serde_json::to_value(blocks).unwrap_or(Value::Null),
    }
}

/// Blocks of LangChain's `content`: a string is one text block, strings in
/// a list are text blocks, and dictionaries Rust has no block type for are
/// kept as `non_standard` blocks.
fn blocks_of(content: &Value) -> Vec<ContentBlock> {
    match content {
        Value::String(text) => vec![ContentBlock::text(text.clone())],
        Value::Array(items) => items
            .iter()
            .map(|item| match item {
                Value::String(text) => ContentBlock::text(text.clone()),
                other => ContentBlock::deserialize(other).unwrap_or_else(|_| {
                    ContentBlock::NonStandard { id: None, index: None, value: other.clone() }
                }),
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn optional(value: Option<&str>) -> Value {
    value.map_or(Value::Null, |text| Value::String(text.to_owned()))
}

/// A message's `model_dump()`, in the order of its Pydantic fields.
fn base(
    content: Value,
    additional_kwargs: &Map<String, Value>,
    response_metadata: &Map<String, Value>,
    kind: &str,
    name: Option<&str>,
    id: Option<&str>,
) -> Map<String, Value> {
    let mut dump = Map::new();
    dump.insert("content".into(), content);
    dump.insert("additional_kwargs".into(), Value::Object(additional_kwargs.clone()));
    dump.insert("response_metadata".into(), Value::Object(response_metadata.clone()));
    dump.insert("type".into(), kind.into());
    dump.insert("name".into(), optional(name));
    dump.insert("id".into(), optional(id));
    dump
}

fn message_to_python(value: &Value) -> Option<PythonObject> {
    let message = Message::deserialize(value).ok()?;
    let (module, class, dump) = match &message {
        Message::System {
            content,
            content_blocks,
            list_content,
            name,
            id,
            additional_kwargs,
            response_metadata,
        } => {
            let content = if content_blocks.is_empty() && !list_content {
                Value::String(content.clone())
            } else {
                serde_json::to_value(content_blocks).ok()?
            };
            let dump = base(
                content,
                additional_kwargs,
                response_metadata,
                "system",
                name.as_deref(),
                id.as_deref(),
            );
            ("langchain_core.messages.system", "SystemMessage", dump)
        }
        Message::Human { content, name, id, additional_kwargs, response_metadata } => {
            let dump = base(
                content_of(content),
                additional_kwargs,
                response_metadata,
                "human",
                name.as_deref(),
                id.as_deref(),
            );
            ("langchain_core.messages.human", "HumanMessage", dump)
        }
        Message::Ai(ai) => ("langchain_core.messages.ai", "AIMessage", ai_dump(ai)?),
        Message::Tool(tool) => {
            let content = if !tool.is_multimodal() {
                Value::String(tool.content.clone())
            } else {
                serde_json::to_value(&tool.content_blocks).ok()?
            };
            let name = Some(tool.name.as_str()).filter(|name| !name.is_empty());
            let mut dump = base(
                content,
                &tool.additional_kwargs,
                &tool.response_metadata,
                "tool",
                name,
                tool.id.as_deref(),
            );
            dump.insert("tool_call_id".into(), tool.tool_call_id.clone().into());
            dump.insert("artifact".into(), tool.artifact.clone().unwrap_or(Value::Null));
            dump.insert("status".into(), if tool.is_error { "error" } else { "success" }.into());
            ("langchain_core.messages.tool", "ToolMessage", dump)
        }
        Message::Remove(remove) => {
            let empty = Map::new();
            let dump = base("".into(), &empty, &empty, "remove", None, Some(&remove.id));
            ("langchain_core.messages.modifier", "RemoveMessage", dump)
        }
    };
    let (class, dump) = match value.get(CHUNK) {
        None => (class, dump),
        Some(Value::Bool(true)) => chunk_dump(class, dump, value)?,
        Some(_) => return None,
    };
    Some(PythonObject {
        code: EXT_PYDANTIC_V2,
        module,
        class,
        args: Value::Object(dump),
        method: Some("model_validate_json"),
    })
}

/// The dump of the chunk class of a message: its `type` is the class name,
/// and an `AIMessageChunk` adds `tool_call_chunks` (made from its tool
/// calls, as its validator makes them) and `chunk_position`.
fn chunk_dump(
    class: &'static str,
    mut dump: Map<String, Value>,
    value: &Value,
) -> Option<(&'static str, Map<String, Value>)> {
    let class = match class {
        "AIMessage" => "AIMessageChunk",
        "HumanMessage" => "HumanMessageChunk",
        "SystemMessage" => "SystemMessageChunk",
        "ToolMessage" => "ToolMessageChunk",
        _ => return None,
    };
    dump.insert("type".into(), class.into());
    if class == "AIMessageChunk" {
        // Its validator's `tool_call_chunks`: the tool calls with their
        // arguments as `json.dumps` text, then the invalid ones as they are.
        let calls = |key: &str| {
            dump.get(key).and_then(Value::as_array).cloned().unwrap_or_default().into_iter()
        };
        let chunks: Vec<Value> = calls("tool_calls")
            .map(|call| {
                json!({
                    "name": call["name"],
                    "args": python_json_dumps(&call["args"]),
                    "id": call["id"],
                    "index": null,
                    "type": "tool_call_chunk",
                })
            })
            .chain(calls("invalid_tool_calls").map(|call| {
                json!({
                    "name": call["name"],
                    "args": call["args"],
                    "id": call["id"],
                    "index": null,
                    "type": "tool_call_chunk",
                })
            }))
            .collect();
        dump.insert("tool_call_chunks".into(), Value::Array(chunks));
        dump.insert(
            "chunk_position".into(),
            value.get("chunk_position").cloned().unwrap_or(Value::Null),
        );
    } else if value.get("chunk_position").is_some() {
        return None;
    }
    Some((class, dump))
}

/// An `AIMessage`'s dump: the tool calls of the content go to `tool_calls`
/// and `invalid_tool_calls`, the model and the stop reason to
/// `response_metadata`, the usage to `usage_metadata`.
fn ai_dump(ai: &AiMessage) -> Option<Map<String, Value>> {
    let mut tool_calls = Vec::new();
    let mut invalid_tool_calls = Vec::new();
    let mut blocks = Vec::new();
    for block in &ai.content {
        match block {
            ContentBlock::ToolCall(call) => tool_calls.push(json!({
                "name": call.name,
                "args": call.args,
                "id": call.id,
                "type": "tool_call",
            })),
            ContentBlock::InvalidToolCall { id, name, args, error, index: None, extras } => {
                let mut call = json!({
                    "type": "invalid_tool_call",
                    "name": name,
                    "args": args,
                    "id": id,
                    "error": error,
                });
                // `InvalidToolCall.extras`, when there are any.
                if !extras.is_empty() {
                    call["extras"] = Value::Object(extras.clone());
                }
                invalid_tool_calls.push(call);
            }
            other => blocks.push(other.clone()),
        }
    }
    // Tool calls after the rest are LangChain's `tool_calls`; ones between
    // other blocks also keep their place in the content, as LangChain's v1
    // content blocks do.
    let is_call = |block: &ContentBlock| {
        matches!(block, ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. })
    };
    let trailing = ai.content.iter().skip_while(|block| !is_call(block)).all(is_call);
    let content = if !trailing {
        serde_json::to_value(&ai.content).ok()?
    } else if blocks.is_empty() {
        Value::String(String::new())
    } else {
        content_of(&blocks)
    };
    let mut metadata = ai.response_metadata.clone();
    if let Some(model) = &ai.model {
        metadata.insert("model_name".into(), model.clone().into());
    }
    if let Some(reason) = &ai.stop_reason {
        let reason = match serde_json::to_value(reason).ok()? {
            Value::Object(other) => other.get("other").cloned()?,
            plain => plain,
        };
        metadata.insert("stop_reason".into(), reason);
    }
    let mut dump =
        base(content, &ai.additional_kwargs, &metadata, "ai", ai.name.as_deref(), ai.id.as_deref());
    dump.insert("tool_calls".into(), Value::Array(tool_calls));
    dump.insert("invalid_tool_calls".into(), Value::Array(invalid_tool_calls));
    dump.insert(
        "usage_metadata".into(),
        ai.usage.as_ref().map_or(Ok(Value::Null), serde_json::to_value).ok()?,
    );
    Some(dump)
}

fn text(dump: &Map<String, Value>, key: &str) -> Option<String> {
    dump.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn object(dump: &Map<String, Value>, key: &str) -> Map<String, Value> {
    dump.get(key).and_then(Value::as_object).cloned().unwrap_or_default()
}

/// The Rust message for a LangChain message's dump. Chunks are read as
/// their messages; message types Rust does not have are not read.
fn message_from_python(class: &str, dump: &Map<String, Value>) -> Option<Value> {
    let content = dump.get("content").cloned().unwrap_or_else(|| Value::String(String::new()));
    let name = text(dump, "name");
    let id = text(dump, "id");
    let additional_kwargs = object(dump, "additional_kwargs");
    let mut response_metadata = object(dump, "response_metadata");
    let message = match class {
        "SystemMessage" | "SystemMessageChunk" => {
            let (text_content, content_blocks) = match &content {
                Value::String(text) => (text.clone(), Vec::new()),
                other => {
                    let blocks = blocks_of(other);
                    (langchain_core::messages::text_of(&blocks), blocks)
                }
            };
            Message::System {
                list_content: !content.is_string(),
                content: text_content,
                content_blocks,
                name,
                id,
                additional_kwargs,
                response_metadata,
            }
        }
        "HumanMessage" | "HumanMessageChunk" => Message::Human {
            content: blocks_of(&content),
            name,
            id,
            additional_kwargs,
            response_metadata,
        },
        "AIMessage" | "AIMessageChunk" => {
            let mut blocks = match &content {
                Value::String(text) if text.is_empty() => Vec::new(),
                other => blocks_of(other),
            };
            // Calls the content already holds in place are not added again.
            let placed: Vec<String> = blocks
                .iter()
                .filter_map(|block| match block {
                    ContentBlock::ToolCall(call) => Some(call.id.clone()),
                    ContentBlock::InvalidToolCall { id, .. } => Some(id.clone()),
                    _ => None,
                })
                .collect();
            let not_placed = |call: &&Value| {
                let id = call.get("id").and_then(Value::as_str).unwrap_or_default();
                !placed.iter().any(|placed| placed == id)
            };
            for call in dump
                .get("tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(not_placed)
            {
                blocks.push(ContentBlock::ToolCall(langchain_core::messages::ToolCall {
                    extras: Default::default(),
                    id: call.get("id").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    name: call.get("name").and_then(Value::as_str).unwrap_or_default().to_owned(),
                    args: call.get("args").cloned().unwrap_or_else(|| json!({})),
                }));
            }
            for call in dump
                .get("invalid_tool_calls")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(not_placed)
            {
                let field = |key: &str| match call.get(key) {
                    Some(Value::String(text)) => text.clone(),
                    Some(Value::Null) | None => String::new(),
                    Some(other) => other.to_string(),
                };
                blocks.push(ContentBlock::InvalidToolCall {
                    id: field("id"),
                    name: field("name"),
                    args: field("args"),
                    error: field("error"),
                    index: None,
                    extras: call
                        .get("extras")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default(),
                });
            }
            let model = match response_metadata.remove("model_name") {
                Some(Value::String(model)) => Some(model),
                Some(other) => {
                    response_metadata.insert("model_name".into(), other);
                    None
                }
                None => None,
            };
            let stop_reason = match response_metadata.remove("stop_reason") {
                Some(Value::String(reason)) => Some(
                    StopReason::deserialize(Value::String(reason.clone()))
                        .unwrap_or(StopReason::Other(reason)),
                ),
                Some(other) => {
                    response_metadata.insert("stop_reason".into(), other);
                    None
                }
                None => None,
            };
            let usage = match dump.get("usage_metadata") {
                None | Some(Value::Null) => None,
                Some(usage) => Some(Usage::deserialize(usage).ok()?),
            };
            Message::Ai(AiMessage {
                content: blocks,
                id,
                model,
                stop_reason,
                usage,
                name,
                additional_kwargs,
                response_metadata,
            })
        }
        "ToolMessage" | "ToolMessageChunk" => {
            let tool_call_id = text(dump, "tool_call_id")?;
            let mut tool = ToolMessage::new(tool_call_id, name.unwrap_or_default(), "");
            match &content {
                Value::String(text) => tool.content = text.clone(),
                other => tool = tool.with_blocks(blocks_of(other)),
            }
            tool.is_error = dump.get("status").and_then(Value::as_str) == Some("error");
            tool.artifact = dump.get("artifact").cloned().filter(|artifact| !artifact.is_null());
            tool.id = id;
            tool.additional_kwargs = additional_kwargs;
            tool.response_metadata = response_metadata;
            Message::Tool(tool)
        }
        "RemoveMessage" => Message::remove(id?),
        _ => return None,
    };
    let mut json = serde_json::to_value(message).ok()?;
    if let (true, Value::Object(map)) = (class.ends_with("Chunk"), &mut json) {
        map.insert(CHUNK.into(), Value::Bool(true));
        if let Some(position) = dump.get("chunk_position").filter(|position| !position.is_null()) {
            map.insert("chunk_position".into(), position.clone());
        }
    }
    Some(json)
}
