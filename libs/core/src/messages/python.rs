//! Messages as LangChain Python stores them: `message_to_dict`
//! (`{"type": ..., "data": message.model_dump()}`) and `messages_from_dict`,
//! for chat histories shared with Python processes.

use serde_json::{Map, Value, json};

use super::content::{ContentBlock, ToolCall};
use super::{AiMessage, Message, ToolMessage, Usage};
use crate::{Error, Result};

/// Python's `content`: a string for one plain text block (or none), else
/// the list of blocks.
fn content_value(blocks: &[ContentBlock]) -> Value {
    let values: Vec<Value> =
        blocks.iter().filter_map(|block| serde_json::to_value(block).ok()).collect();
    match values.as_slice() {
        [] => Value::String(String::new()),
        [only] if is_plain_text(only) => only["text"].clone(),
        _ => Value::Array(values),
    }
}

fn is_plain_text(block: &Value) -> bool {
    block.as_object().is_some_and(|object| {
        object.len() == 2
            && object.get("type") == Some(&json!("text"))
            && object["text"].is_string()
    })
}

fn blocks_value(blocks: &[ContentBlock]) -> Value {
    Value::Array(blocks.iter().filter_map(|block| serde_json::to_value(block).ok()).collect())
}

fn base(
    content: Value,
    kwargs: &Map<String, Value>,
    metadata: &Map<String, Value>,
    kind: &str,
    name: Option<&str>,
    id: Option<&str>,
) -> Map<String, Value> {
    let mut data = Map::new();
    data.insert("content".into(), content);
    data.insert("additional_kwargs".into(), Value::Object(kwargs.clone()));
    data.insert("response_metadata".into(), Value::Object(metadata.clone()));
    data.insert("type".into(), json!(kind));
    data.insert("name".into(), json!(name));
    data.insert("id".into(), json!(id));
    data
}

/// The message's `model_dump()`, LangChain Python's fields with their
/// defaults.
pub fn message_to_python(message: &Message) -> Value {
    let data = match message {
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
                blocks_value(content_blocks)
            };
            base(
                content,
                additional_kwargs,
                response_metadata,
                "system",
                name.as_deref(),
                id.as_deref(),
            )
        }
        // An empty list stays one: `Message::human("")` is the empty string.
        Message::Human { content, name, id, additional_kwargs, response_metadata } => base(
            if content.is_empty() { Value::Array(Vec::new()) } else { content_value(content) },
            additional_kwargs,
            response_metadata,
            "human",
            name.as_deref(),
            id.as_deref(),
        ),
        Message::Ai(reply) => {
            let (calls, rest): (Vec<&ContentBlock>, Vec<&ContentBlock>) =
                reply.content.iter().partition(|block| {
                    matches!(
                        block,
                        ContentBlock::ToolCall(_) | ContentBlock::InvalidToolCall { .. }
                    )
                });
            let rest: Vec<ContentBlock> = rest.into_iter().cloned().collect();
            let mut data = base(
                content_value(&rest),
                &reply.additional_kwargs,
                &reply.response_metadata,
                "ai",
                reply.name.as_deref(),
                reply.id.as_deref(),
            );
            let mut tool_calls = Vec::new();
            let mut invalid = Vec::new();
            for block in calls {
                match block {
                    ContentBlock::ToolCall(call) => tool_calls.push(json!({
                        "name": call.name, "args": call.args, "id": call.id, "type": "tool_call",
                    })),
                    ContentBlock::InvalidToolCall { id, name, args, error, .. } => {
                        invalid.push(json!({
                            "name": name, "args": args, "id": id, "error": error,
                            "type": "invalid_tool_call",
                        }));
                    }
                    _ => {}
                }
            }
            data.insert("tool_calls".into(), Value::Array(tool_calls));
            data.insert("invalid_tool_calls".into(), Value::Array(invalid));
            let usage = reply.usage.as_ref().and_then(|u| serde_json::to_value(u).ok());
            data.insert("usage_metadata".into(), usage.unwrap_or(Value::Null));
            data
        }
        Message::Tool(result) => {
            let content = if !result.is_multimodal() {
                Value::String(result.content.clone())
            } else {
                blocks_value(&result.content_blocks)
            };
            let name = (!result.name.is_empty()).then_some(result.name.as_str());
            let mut data = base(
                content,
                &result.additional_kwargs,
                &result.response_metadata,
                "tool",
                name,
                result.id.as_deref(),
            );
            data.insert("tool_call_id".into(), json!(result.tool_call_id));
            data.insert("artifact".into(), result.artifact.clone().unwrap_or(Value::Null));
            data.insert("status".into(), json!(if result.is_error { "error" } else { "success" }));
            data
        }
        Message::Remove(remove) => {
            let mut data =
                base(json!(""), &Map::new(), &Map::new(), "remove", None, Some(&remove.id));
            data.remove("name");
            data
        }
    };
    Value::Object(data)
}

/// Python's `message_to_dict`: `{"type": ..., "data": model_dump()}`.
pub fn message_to_dict(message: &Message) -> Value {
    let data = message_to_python(message);
    json!({"type": data["type"].clone(), "data": data})
}

/// Python's `messages_to_dict`.
pub fn messages_to_dict(messages: &[Message]) -> Vec<Value> {
    messages.iter().map(message_to_dict).collect()
}

/// Content as a list of blocks: a string is one text block, and strings in a
/// list are text blocks too.
fn blocks_from_python(content: Option<&Value>) -> Vec<ContentBlock> {
    match content {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) if text.is_empty() => Vec::new(),
        Some(Value::String(text)) => vec![ContentBlock::text(text.clone())],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(text) => Some(ContentBlock::text(text.clone())),
                other => serde_json::from_value(other.clone()).ok(),
            })
            .collect(),
        Some(other) => vec![ContentBlock::text(other.to_string())],
    }
}

/// A message from the `data` of `message_to_dict` (a `model_dump()`) of
/// this `kind`, Python's `_message_from_dict`.
///
/// # Errors
///
/// [`Error::Parse`] for a kind Python does not know either.
pub fn message_from_python(kind: &str, data: &Map<String, Value>) -> Result<Message> {
    let map = |key: &str| data.get(key).and_then(Value::as_object).cloned().unwrap_or_default();
    let text = |key: &str| data.get(key).and_then(Value::as_str).map(str::to_owned);
    let content = blocks_from_python(data.get("content"));
    let message = match kind {
        "human" | "HumanMessageChunk" => Message::Human {
            // The empty string is one empty text block, as `Message::human("")`
            // makes it; an empty list is no blocks.
            content: match data.get("content") {
                Some(Value::String(text)) if text.is_empty() => vec![ContentBlock::text("")],
                _ => content,
            },
            name: text("name"),
            id: text("id"),
            additional_kwargs: map("additional_kwargs"),
            response_metadata: map("response_metadata"),
        },
        "ai" | "AIMessageChunk" => {
            let mut content = content;
            for call in data.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let id = call.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
                let name = call.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                let args = call.get("args").cloned().unwrap_or_else(|| json!({}));
                content.push(ContentBlock::ToolCall(ToolCall {
                    extras: Default::default(),
                    id,
                    name,
                    args,
                }));
            }
            for call in
                data.get("invalid_tool_calls").and_then(Value::as_array).into_iter().flatten()
            {
                let mut block = call.clone();
                if let Some(object) = block.as_object_mut() {
                    object.insert("type".into(), json!("invalid_tool_call"));
                }
                if let Ok(block) = serde_json::from_value::<ContentBlock>(block) {
                    content.push(block);
                }
            }
            let usage = data
                .get("usage_metadata")
                .filter(|u| !u.is_null())
                .and_then(|u| serde_json::from_value::<Usage>(u.clone()).ok());
            Message::Ai(AiMessage {
                content,
                id: text("id"),
                name: text("name"),
                usage,
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
                ..AiMessage::default()
            })
        }
        "system" | "SystemMessageChunk" => {
            let plain = content.iter().all(|b| matches!(b, ContentBlock::Text { .. }));
            let joined = content.iter().filter_map(ContentBlock::as_text).collect::<String>();
            // A list stays one (`[]` included); a string is plain text.
            let list = data.get("content").is_some_and(Value::is_array);
            Message::System {
                content: joined,
                content_blocks: if plain && !list { Vec::new() } else { content },
                list_content: list,
                name: text("name"),
                id: text("id"),
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
            }
        }
        "tool" | "ToolMessageChunk" => {
            let list = data.get("content").is_some_and(Value::is_array);
            let plain = content.iter().all(|b| matches!(b, ContentBlock::Text { .. }));
            let joined = content.iter().filter_map(ContentBlock::as_text).collect::<String>();
            Message::Tool(ToolMessage {
                tool_call_id: text("tool_call_id").unwrap_or_default(),
                name: text("name").unwrap_or_default(),
                content: joined,
                content_blocks: if plain && !list { Vec::new() } else { content },
                list_content: list,
                is_error: text("status").as_deref() == Some("error"),
                artifact: data.get("artifact").filter(|a| !a.is_null()).cloned(),
                id: text("id"),
                additional_kwargs: map("additional_kwargs"),
                response_metadata: map("response_metadata"),
            })
        }
        "remove" => Message::remove(text("id").unwrap_or_default()),
        other => {
            return Err(Error::Parse(format!("Got unexpected message type: {other}")));
        }
    };
    Ok(message)
}

/// Python's `messages_from_dict` for one stored `{"type", "data"}` dict.
///
/// # Errors
///
/// [`Error::Parse`] when the dict is not a stored message.
pub fn message_from_dict(value: &Value) -> Result<Message> {
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Parse("a stored message has no `type`".into()))?;
    let data = value
        .get("data")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Parse("a stored message has no `data`".into()))?;
    message_from_python(kind, data)
}

/// Python's `messages_from_dict`.
///
/// # Errors
///
/// [`Error::Parse`] when one of the dicts is not a stored message.
pub fn messages_from_dict(values: &[Value]) -> Result<Vec<Message>> {
    values.iter().map(message_from_dict).collect()
}

/// Fields whose default is an empty dict or list: `_is_field_useful` drops
/// them when empty.
const EMPTY_DEFAULTS: [&str; 4] =
    ["additional_kwargs", "response_metadata", "tool_calls", "invalid_tool_calls"];

fn lc_constructor(namespace: &[&str], class: &str, kwargs: Map<String, Value>) -> Value {
    let mut id: Vec<Value> = namespace.iter().map(|part| json!(part)).collect();
    id.push(json!(class));
    json!({"lc": 1, "type": "constructor", "id": id, "kwargs": kwargs})
}

/// `Serializable.to_json()` of a message, the form LangChain Python's
/// `dumps` writes: `{"lc": 1, "type": "constructor", "id": [...],
/// "kwargs": {...}}`, with only the fields `_is_field_useful` keeps (an
/// empty dict or list, or `None`, is left out) and, for an AI message,
/// `tool_calls` and `invalid_tool_calls` always present (its
/// `lc_attributes`).
pub fn message_to_lc(message: &Message) -> Value {
    let class = match message {
        Message::System { .. } => "SystemMessage",
        Message::Human { .. } => "HumanMessage",
        Message::Ai(_) => "AIMessage",
        Message::Tool(_) => "ToolMessage",
        Message::Remove(_) => "RemoveMessage",
    };
    let Value::Object(data) = message_to_python(message) else {
        return Value::Null;
    };
    let mut kwargs = Map::new();
    for (key, value) in &data {
        let empty = match value {
            Value::Null => true,
            Value::Object(map) => map.is_empty() && EMPTY_DEFAULTS.contains(&key.as_str()),
            Value::Array(items) => items.is_empty() && EMPTY_DEFAULTS.contains(&key.as_str()),
            _ => false,
        };
        if !empty {
            kwargs.insert(key.clone(), value.clone());
        }
    }
    if matches!(message, Message::Ai(_)) {
        for key in ["tool_calls", "invalid_tool_calls"] {
            let value = data.get(key).cloned().unwrap_or_else(|| json!([]));
            kwargs.insert(key.into(), value);
        }
    }
    lc_constructor(&["langchain", "schema", "messages"], class, kwargs)
}

/// A message from its `Serializable.to_json()` form, as `loads` (with the
/// core objects allowed) revives it.
///
/// # Errors
///
/// [`Error::Parse`] when the value is not a serialized message.
pub fn message_from_lc(value: &Value) -> Result<Message> {
    let bad = || Error::Parse("not a serialized LangChain message".into());
    if value.get("type").and_then(Value::as_str) != Some("constructor") {
        return Err(bad());
    }
    let class = value
        .get("id")
        .and_then(Value::as_array)
        .and_then(|id| id.last())
        .and_then(Value::as_str)
        .ok_or_else(bad)?;
    let kwargs = value.get("kwargs").and_then(Value::as_object).ok_or_else(bad)?;
    let kind = match class {
        "AIMessage" | "AIMessageChunk" => "ai",
        "HumanMessage" | "HumanMessageChunk" => "human",
        "SystemMessage" | "SystemMessageChunk" => "system",
        "ToolMessage" | "ToolMessageChunk" => "tool",
        "RemoveMessage" => "remove",
        other => return Err(Error::Parse(format!("Got unexpected message type: {other}"))),
    };
    message_from_python(kind, kwargs)
}

/// The `prompt` LangChain Python's chat models give a cache:
/// `dumps([message.model_copy(update={"id": None}) for message in
/// messages])`.
pub fn cache_prompt(messages: &[Message]) -> String {
    let values: Vec<Value> = messages
        .iter()
        .map(|message| {
            let mut value = message_to_lc(message);
            if let Some(kwargs) = value.get_mut("kwargs").and_then(Value::as_object_mut) {
                kwargs.remove("id");
            }
            value
        })
        .collect();
    python_json_dumps(&Value::Array(values))
}

/// [`cache_prompt`] of the messages of a cache key's request.
///
/// # Errors
///
/// [`Error::Parse`] when the key does not hold a request's messages.
pub fn cache_prompt_of(key: &crate::caches::CacheKey) -> Result<String> {
    let request: Value = serde_json::from_str(key.prompt())
        .map_err(|e| Error::Parse(format!("a cache key is not JSON: {e}")))?;
    let messages: Vec<Message> =
        serde_json::from_value(request.get("messages").cloned().unwrap_or(Value::Null))
            .map_err(|e| Error::Parse(format!("a cache key holds no messages: {e}")))?;
    Ok(cache_prompt(&messages))
}

/// The `ChatGeneration` of a reply, as `to_json()` writes it.
pub fn chat_generation_to_lc(reply: &AiMessage) -> Value {
    let mut kwargs = Map::new();
    let text = reply.text();
    if !text.is_empty() {
        kwargs.insert("text".into(), json!(text));
    }
    kwargs.insert("type".into(), json!("ChatGeneration"));
    kwargs.insert("message".into(), message_to_lc(&Message::Ai(reply.clone())));
    lc_constructor(&["langchain", "schema", "output"], "ChatGeneration", kwargs)
}

/// What LangChain Python's caches store for a reply (`_dumps_generations`
/// in langchain-mongodb, `_serialize_generations` in langchain-redis):
/// `json.dumps([dumps(generation)])`, a JSON list of serialized
/// generations, each itself a JSON string.
pub fn dumps_generations(reply: &AiMessage) -> String {
    let generation = python_json_dumps(&chat_generation_to_lc(reply));
    python_json_dumps(&Value::Array(vec![Value::String(generation)]))
}

/// The reply in a stored generations list (`_loads_generations`): each
/// item a `dumps` string or, in the legacy layout, a `Generation` dict; a
/// `Generation` becomes an AI message with its text, as
/// `_convert_cached_generations` makes it. `None` when unreadable.
pub fn loads_generations(text: &str) -> Option<AiMessage> {
    // Python's `json.loads`, which accepts `NaN` and the infinities.
    let items: Value = crate::output_parsers::loads_strict(text).ok()?;
    let first = items.as_array()?.first()?;
    let generation: Value = match first {
        Value::String(text) => crate::output_parsers::loads_strict(text).ok()?,
        Value::Object(fields) => {
            let text = fields.get("text").and_then(Value::as_str)?;
            return Some(AiMessage::new(text));
        }
        _ => return None,
    };
    let class = generation.get("id")?.as_array()?.last()?.as_str()?;
    let kwargs = generation.get("kwargs")?.as_object()?;
    match class {
        "ChatGeneration" | "ChatGenerationChunk" => {
            match message_from_lc(kwargs.get("message")?).ok()? {
                Message::Ai(reply) => Some(reply),
                _ => None,
            }
        }
        "Generation" | "GenerationChunk" => {
            Some(AiMessage::new(kwargs.get("text").and_then(Value::as_str).unwrap_or_default()))
        }
        _ => None,
    }
}

/// `json.dumps(value)` with Python's defaults: `", "` and `": "` as
/// separators, every character outside printable ASCII escaped
/// (`ensure_ascii`), and floats as Python's `repr`.
pub fn python_json_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_python_json(&mut out, value, true);
    out
}

/// `json.dumps(value, ensure_ascii=ensure_ascii)`: [`python_json_dumps`]
/// that, when `ensure_ascii` is false, writes characters outside ASCII as
/// they are (control characters are still escaped).
pub fn python_json_dumps_with(value: &Value, ensure_ascii: bool) -> String {
    let mut out = String::new();
    write_python_json(&mut out, value, ensure_ascii);
    out
}

fn write_python_json(out: &mut String, value: &Value, ascii: bool) {
    if let Some(float) = crate::utils::python::non_finite_float(value) {
        out.push_str(&python_float(float));
        return;
    }
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(number) => match (number.as_i64(), number.as_u64(), number.as_f64()) {
            (Some(i), _, _) => out.push_str(&i.to_string()),
            (_, Some(u), _) => out.push_str(&u.to_string()),
            (_, _, Some(f)) => out.push_str(&python_float(f)),
            _ => out.push_str(&number.to_string()),
        },
        Value::String(text) => write_python_string(out, text, ascii),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_json(out, item, ascii);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_python_string(out, key, ascii);
                out.push_str(": ");
                write_python_json(out, item, ascii);
            }
            out.push('}');
        }
    }
}

fn write_python_string(out: &mut String, text: &str, ascii: bool) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            c if !ascii && c >= ' ' => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// Python's `repr` of a float, as `json.dumps` writes it.
fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "NaN".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
            return format!("{sign}0.{zeros}{digits}");
        }
        let point = usize::try_from(point).unwrap_or(0);
        if digits.len() <= point {
            return format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()));
        }
        return format!("{sign}{}.{}", &digits[..point], &digits[point..]);
    }
    let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{}{rest}e{exponent_sign}{:02}", &digits[..1], exponent.unsigned_abs())
}

#[cfg(test)]
mod lc_tests {
    use super::*;

    #[test]
    fn writes_langchain_s_serialized_form() {
        let prompt = cache_prompt(&[Message::human("héllo")]);
        assert_eq!(
            prompt,
            "[{\"lc\": 1, \"type\": \"constructor\", \"id\": [\"langchain\", \"schema\", \
             \"messages\", \"HumanMessage\"], \"kwargs\": {\"content\": \"h\\u00e9llo\", \
             \"type\": \"human\"}}]"
        );
        let reply = AiMessage::new("hi");
        let stored = dumps_generations(&reply);
        let inner = "{\"lc\": 1, \"type\": \"constructor\", \"id\": [\"langchain\", \"schema\", \
                     \"output\", \"ChatGeneration\"], \"kwargs\": {\"text\": \"hi\", \"type\": \
                     \"ChatGeneration\", \"message\": {\"lc\": 1, \"type\": \"constructor\", \
                     \"id\": [\"langchain\", \"schema\", \"messages\", \"AIMessage\"], \
                     \"kwargs\": {\"content\": \"hi\", \"type\": \"ai\", \"tool_calls\": [], \
                     \"invalid_tool_calls\": []}}}}";
        assert_eq!(stored, python_json_dumps(&json!([inner])));
        assert_eq!(loads_generations(&stored), Some(reply));
        assert_eq!(loads_generations("[{\"text\": \"old\"}]"), Some(AiMessage::new("old")));
        assert_eq!(
            python_json_dumps(&json!({"a": [1.0, 1e-5, 0.1]})),
            "{\"a\": [1.0, 1e-05, 0.1]}"
        );
        assert_eq!(python_json_dumps(&json!("\u{1F600}")), "\"\\ud83d\\ude00\"");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_list_and_an_empty_string_stay_apart() {
        let string = message_to_python(&Message::human(""));
        assert_eq!(string["content"], json!(""));
        let list = message_to_python(&Message::human_blocks(Vec::new()));
        assert_eq!(list["content"], json!([]));
        for data in [string, list] {
            let back = message_from_python("human", data.as_object().unwrap()).unwrap();
            assert_eq!(message_to_python(&back)["content"], data["content"]);
        }
    }

    #[test]
    fn system_and_tool_keep_an_empty_list_apart_from_an_empty_string() {
        let tool = |list: bool| {
            let tool = ToolMessage::new("c", "t", "");
            Message::Tool(if list { tool.with_blocks(Vec::new()) } else { tool })
        };
        let cases = [
            (Message::system(""), json!("")),
            (Message::system_blocks(Vec::new()), json!([])),
            (tool(false), json!("")),
            (tool(true), json!([])),
        ];
        for (message, content) in cases {
            let data = message_to_python(&message);
            assert_eq!(data["content"], content);
            let kind = data["type"].as_str().unwrap().to_owned();
            let back = message_from_python(&kind, data.as_object().unwrap()).unwrap();
            assert_eq!(back, message);
            let json = serde_json::to_value(&back).unwrap();
            assert_eq!(serde_json::from_value::<Message>(json).unwrap(), message);
        }
        // A one-block list stays a list.
        let data = json!({"content": [{"type": "text", "text": "x"}], "tool_call_id": "c"});
        let back = message_from_python("tool", data.as_object().unwrap()).unwrap();
        assert!(back.is_list_content());
    }

    #[test]
    fn round_trips_through_python_dicts() {
        let human = Message::human("hi");
        let stored = message_to_dict(&human);
        assert_eq!(
            stored,
            json!({"type": "human", "data": {"content": "hi", "additional_kwargs": {},
                "response_metadata": {}, "type": "human", "name": null, "id": null}})
        );
        assert_eq!(message_from_dict(&stored).unwrap(), human);
        let python = json!({"type": "ai", "data": {"content": "", "tool_calls": [
            {"name": "f", "args": {"a": 1}, "id": "c1", "type": "tool_call"}],
            "usage_metadata": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}}});
        let Message::Ai(reply) = message_from_dict(&python).unwrap() else { panic!() };
        assert_eq!(reply.tool_calls().count(), 1);
        assert_eq!(reply.usage.as_ref().map(|u| u.total_tokens), Some(3));
        let back = message_to_dict(&Message::Ai(reply));
        assert_eq!(back["data"]["tool_calls"][0]["id"], "c1");
        assert!(message_from_dict(&json!({"type": "nope", "data": {}})).is_err());
    }
}
