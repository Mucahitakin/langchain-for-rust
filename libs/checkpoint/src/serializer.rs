//! Turning stored values into bytes and back. Mirrors Python's
//! `langgraph.checkpoint.serde`.
//!
//! | Python                                   | Rust                          |
//! |------------------------------------------|-------------------------------|
//! | `SerializerProtocol`                     | [`Serializer`]                |
//! | `JsonPlusSerializer`                     | [`JsonPlusSerializer`]        |
//! | `dumps_typed` / `loads_typed`            | the methods of [`Serializer`] |
//!
//! [`JsonPlusSerializer`] writes MessagePack tagged `"msgpack"`, `None` as
//! `"null"`, and reads `"json"`, `"bytes"` and `"bytearray"` too, so entries
//! written as JSON by earlier versions stay readable.
//!
//! Python writes objects as MessagePack extension types. Those Rust has
//! types for are written and read in Python's form: LangChain messages
//! (`HumanMessage`, `AIMessage`, `SystemMessage`, `ToolMessage`,
//! `RemoveMessage`) and `Document`s as Pydantic v2 models, `Send` and
//! `Interrupt` as LangGraph's constructors, so a thread written by either
//! language loads in the other. A Rust value is written in that form only
//! when it reads back unchanged. Other objects (Pydantic models,
//! dataclasses, dates, ...) are read as plain data, like Python's
//! `_msgpack_ext_hook_to_json`: the keyword arguments of a model, the
//! argument of a single-argument constructor, the text of a UUID.

use langchain_core::{Error, Result};
use rmpv::Value as Msgpack;
use serde_json::{Map, Value};

/// Turns values into tagged bytes and back. Python `SerializerProtocol`'s
/// `dumps_typed` / `loads_typed`.
pub trait Serializer: Send + Sync {
    /// The encoding name and the bytes of `value`.
    fn dumps_typed(&self, value: &Value) -> Result<(String, Vec<u8>)>;

    /// Reads bytes written by [`Serializer::dumps_typed`].
    fn loads_typed(&self, encoding: &str, data: &[u8]) -> Result<Value>;
}

/// JSON bytes tagged `"json"`. Reads what [`JsonPlusSerializer`] reads.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonSerializer;

impl Serializer for JsonSerializer {
    fn dumps_typed(&self, value: &Value) -> Result<(String, Vec<u8>)> {
        // `NaN` and the infinities as Python's `json` writes them.
        let data = if langchain_core::utils::python::has_non_finite(value) {
            langchain_core::utils::python::json_dumps(value).into_bytes()
        } else {
            serde_json::to_vec(value)
                .map_err(|e| Error::Parse(format!("cannot serialize value: {e}")))?
        };
        Ok(("json".into(), data))
    }

    fn loads_typed(&self, encoding: &str, data: &[u8]) -> Result<Value> {
        JsonPlusSerializer.loads_typed(encoding, data)
    }
}

/// MessagePack tagged `"msgpack"`, with `"null"` for `null`. Python
/// `JsonPlusSerializer`, the default serializer of every saver and cache.
#[derive(Debug, Clone, Copy, Default)]
pub struct JsonPlusSerializer;

impl Serializer for JsonPlusSerializer {
    fn dumps_typed(&self, value: &Value) -> Result<(String, Vec<u8>)> {
        if value.is_null() {
            return Ok(("null".into(), Vec::new()));
        }
        Ok(("msgpack".into(), to_msgpack(value)?))
    }

    fn loads_typed(&self, encoding: &str, data: &[u8]) -> Result<Value> {
        match encoding {
            "null" => Ok(Value::Null),
            // Python's `json.loads`, which reads `NaN` and the infinities.
            "json" => std::str::from_utf8(data)
                .map_err(|e| e.to_string())
                .and_then(|text| {
                    langchain_core::output_parsers::loads_strict(text).map_err(|e| e.to_string())
                })
                .map_err(|e| Error::Parse(format!("stored JSON is not readable: {e}"))),
            "msgpack" => from_msgpack(data),
            "bytes" | "bytearray" => Ok(bytes(data)),
            other => Err(Error::Parse(format!("unknown serialization type `{other}`"))),
        }
    }
}

/// MessagePack bytes of a JSON value, as Python's `ormsgpack.packb` writes
/// the same data.
pub fn to_msgpack(value: &Value) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &from_json(value))
        .map_err(|e| Error::Parse(format!("cannot serialize value: {e}")))?;
    Ok(out)
}

/// Reads MessagePack bytes as JSON. Extension types become plain data as in
/// Python's `_msgpack_ext_hook_to_json`.
pub fn from_msgpack(data: &[u8]) -> Result<Value> {
    let mut reader = data;
    let value = rmpv::decode::read_value(&mut reader)
        .map_err(|e| Error::Parse(format!("stored MessagePack is not readable: {e}")))?;
    if !reader.is_empty() {
        return Err(Error::Parse("stored MessagePack has trailing bytes".into()));
    }
    Ok(to_json(value))
}

/// The key of the JSON form of Python's `_DeltaSnapshot`, a `DeltaChannel`'s
/// stored value: `{"__delta_snapshot__": value}`, MessagePack extension 7
/// (`EXT_DELTA_SNAPSHOT`) in Python's format.
pub const DELTA_SNAPSHOT: &str = "__delta_snapshot__";

/// Python's extension code of `_DeltaSnapshot`.
const EXT_DELTA_SNAPSHOT: i8 = 7;

/// Whether `value` is the JSON form of a `_DeltaSnapshot`.
pub fn is_delta_snapshot(value: &Value) -> bool {
    matches!(value, Value::Object(map) if map.len() == 1 && map.contains_key(DELTA_SNAPSHOT))
}

fn from_json(value: &Value) -> Msgpack {
    if let Value::Object(map) = value
        && is_delta_snapshot(value)
        && let Some(inner) = map.get(DELTA_SNAPSHOT)
    {
        let mut payload = Vec::new();
        if rmpv::encode::write_value(&mut payload, &from_json(inner)).is_ok() {
            return Msgpack::Ext(EXT_DELTA_SNAPSHOT, payload);
        }
    }
    if let Some(object) = crate::python_types::to_python(value) {
        let mut parts = vec![
            Msgpack::from(object.module),
            Msgpack::from(object.class),
            // The arguments themselves are not taken for an object.
            plain(&object.args),
        ];
        parts.extend(object.method.map(Msgpack::from));
        let mut payload = Vec::new();
        if rmpv::encode::write_value(&mut payload, &Msgpack::Array(parts)).is_ok() {
            return Msgpack::Ext(object.code, payload);
        }
    }
    plain(value)
}

/// `value` as MessagePack, its items and fields as in [`from_json`].
fn plain(value: &Value) -> Msgpack {
    if let Some(f) = langchain_core::utils::python::non_finite_float(value) {
        return Msgpack::F64(f);
    }
    match value {
        Value::Null => Msgpack::Nil,
        Value::Bool(b) => Msgpack::Boolean(*b),
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                Msgpack::from(u)
            } else if let Some(i) = n.as_i64() {
                Msgpack::from(i)
            } else {
                Msgpack::F64(n.as_f64().unwrap_or(f64::NAN))
            }
        }
        Value::String(s) => Msgpack::from(s.as_str()),
        Value::Array(items) => Msgpack::Array(items.iter().map(from_json).collect()),
        Value::Object(map) => Msgpack::Map(
            map.iter().map(|(k, v)| (Msgpack::from(k.as_str()), from_json(v))).collect(),
        ),
    }
}

/// Python `bytes` as Rust keeps bytes in JSON values: standard base64 text
/// (as the QuickJS snapshot in the agent state).
fn bytes(data: &[u8]) -> Value {
    use base64::Engine as _;
    Value::String(base64::engine::general_purpose::STANDARD.encode(data))
}

/// A float; `NaN` and the infinities as the `{"$python_float": ...}` object
/// of [`float_value`](langchain_core::utils::python::float_value), written
/// back as the float.
fn float(f: f64) -> Value {
    langchain_core::utils::python::float_value(f)
}

fn key(value: Msgpack) -> String {
    match value {
        Msgpack::String(s) => s.into_str().unwrap_or_default(),
        other => match to_json(other) {
            Value::String(s) => s,
            other => other.to_string(),
        },
    }
}

fn to_json(value: Msgpack) -> Value {
    match value {
        Msgpack::Nil => Value::Null,
        Msgpack::Boolean(b) => Value::Bool(b),
        Msgpack::Integer(i) => match (i.as_u64(), i.as_i64()) {
            (Some(u), _) => Value::from(u),
            (None, Some(i)) => Value::from(i),
            _ => Value::Null,
        },
        Msgpack::F32(f) => float(f64::from(f)),
        Msgpack::F64(f) => float(f),
        Msgpack::String(s) => match s.into_str() {
            Some(s) => Value::String(s),
            None => Value::Null,
        },
        Msgpack::Binary(data) => bytes(&data),
        Msgpack::Array(items) => Value::Array(items.into_iter().map(to_json).collect()),
        Msgpack::Map(pairs) => Value::Object(
            pairs.into_iter().map(|(k, v)| (key(k), to_json(v))).collect::<Map<_, _>>(),
        ),
        Msgpack::Ext(code, data) => extension(code, &data),
    }
}

/// Python's `_msgpack_ext_hook_to_json`: the payload is a tuple of module,
/// name, argument(s) and, for some codes, a method.
fn extension(code: i8, data: &[u8]) -> Value {
    if code == EXT_DELTA_SNAPSHOT {
        let value = from_msgpack(data).unwrap_or(Value::Null);
        return Value::Object(Map::from_iter([(DELTA_SNAPSHOT.to_owned(), value)]));
    }
    let Ok(Value::Array(mut parts)) = from_msgpack(data) else { return Value::Null };
    // Objects Rust has types for: messages, documents, `Send`, `Interrupt`.
    if let (Some(module), Some(class), Some(args)) =
        (parts.first().and_then(Value::as_str), parts.get(1).and_then(Value::as_str), parts.get(2))
        && let Some(value) = crate::python_types::from_python(code, module, class, args)
    {
        return value;
    }
    match code {
        // Constructor with one argument: a UUID is shown as its text.
        0 => {
            let is_uuid = parts.first().and_then(Value::as_str) == Some("uuid")
                && parts.get(1).and_then(Value::as_str) == Some("UUID");
            match (is_uuid, parts.get(2).and_then(Value::as_str)) {
                (true, Some(hex)) if hex.len() == 32 && hex.is_ascii() => Value::String(format!(
                    "{}-{}-{}-{}-{}",
                    &hex[..8],
                    &hex[8..12],
                    &hex[12..16],
                    &hex[16..20],
                    &hex[20..]
                )),
                _ if parts.len() > 2 => parts.swap_remove(2),
                _ => Value::Null,
            }
        }
        // Positional or keyword arguments, a method's argument, a Pydantic
        // model's fields: the third element.
        1..=5 if parts.len() > 2 => parts.swap_remove(2),
        // NumPy arrays have no plain form here.
        _ => Value::Null,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn msgpack_round_trips_and_reads_json() {
        let value = json!({"a": u64::MAX, "b": -3, "c": 1.5, "d": [null, true, "ğ"], "e": {}});
        let (encoding, data) = JsonPlusSerializer.dumps_typed(&value).unwrap();
        assert_eq!(encoding, "msgpack");
        assert_eq!(JsonPlusSerializer.loads_typed(&encoding, &data).unwrap(), value);
        assert_eq!(JsonPlusSerializer.dumps_typed(&Value::Null).unwrap(), ("null".into(), vec![]));
        let (encoding, data) = JsonSerializer.dumps_typed(&value).unwrap();
        assert_eq!(JsonPlusSerializer.loads_typed(&encoding, &data).unwrap(), value);
        assert!(JsonPlusSerializer.loads_typed("pickle", &data).is_err());
        assert!(JsonPlusSerializer.loads_typed("msgpack", b"\x92\x01").is_err());
    }

    #[test]
    fn python_s_non_finite_floats_round_trip() {
        // ormsgpack.packb([float("nan"), float("inf"), float("-inf")])
        let packed = b"\x93\xcb\x7f\xf8\x00\x00\x00\x00\x00\x00\xcb\x7f\xf0\x00\x00\x00\x00\x00\x00\xcb\xff\xf0\x00\x00\x00\x00\x00\x00";
        let value = JsonPlusSerializer.loads_typed("msgpack", packed).unwrap();
        assert_eq!(
            value,
            json!([{"$python_float": "NaN"}, {"$python_float": "Infinity"},
                   {"$python_float": "-Infinity"}])
        );
        assert_eq!(to_msgpack(&value).unwrap(), packed);
        // json.dumps([float("nan"), float("inf"), float("-inf")])
        let json = JsonPlusSerializer.loads_typed("json", b"[NaN, Infinity, -Infinity]").unwrap();
        assert_eq!(json, value);
        let (_, data) = JsonSerializer.dumps_typed(&value).unwrap();
        assert_eq!(data, b"[NaN, Infinity, -Infinity]");
    }

    #[test]
    fn matches_python_bytes() {
        // ormsgpack.packb({"a": [1, "x"]})
        assert_eq!(to_msgpack(&json!({"a": [1, "x"]})).unwrap(), b"\x81\xa1a\x92\x01\xa1x");
    }

    #[test]
    fn python_bytes_read_as_base64() {
        // ormsgpack.packb(["snap", b"\x00\xffab"])
        let packed = b"\x92\xa4snap\xc4\x04\x00\xffab";
        assert_eq!(from_msgpack(packed).unwrap(), json!(["snap", "AP9hYg=="]));
        let serializer = JsonPlusSerializer;
        assert_eq!(serializer.loads_typed("bytes", b"\x00\xffab").unwrap(), json!("AP9hYg=="));
    }

    #[test]
    fn reads_python_extension_types() {
        let ext = |code: i8, payload: Value| {
            let mut out = Vec::new();
            rmpv::encode::write_value(&mut out, &Msgpack::Ext(code, to_msgpack(&payload).unwrap()))
                .unwrap();
            from_msgpack(&out).unwrap()
        };
        let hex = "0123456789abcdef0123456789abcdef";
        assert_eq!(
            ext(0, json!(["uuid", "UUID", hex])),
            json!("01234567-89ab-cdef-0123-456789abcdef")
        );
        assert_eq!(ext(5, json!(["m", "Model", {"x": 1}, "model_validate"])), json!({"x": 1}));
        assert_eq!(
            ext(1, json!(["langgraph.types", "Send", ["n", {"a": 1}]])),
            json!({"node": "n", "arg": {"a": 1}})
        );
        assert_eq!(ext(1, json!(["pathlib", "PosixPath", ["/", "x"]])), json!(["/", "x"]));
        assert_eq!(ext(6, json!(["<f8", [1], "C", []])), Value::Null);
        // `_DeltaSnapshot([1, 2])`: extension 7 around the value, both ways.
        assert_eq!(ext(7, json!([1, 2])), json!({"__delta_snapshot__": [1, 2]}));
        let packed = to_msgpack(&json!({"__delta_snapshot__": [1, 2]})).unwrap();
        assert_eq!(packed, b"\xc7\x03\x07\x92\x01\x02");
        assert_eq!(to_msgpack(&json!({"__delta_snapshot__": 1, "x": 2})).unwrap()[0], 0x82);
    }

    /// MessagePack written by hand, as `ormsgpack.packb` writes it.
    mod py {
        pub fn s(text: &str) -> Vec<u8> {
            let mut out = match text.len() {
                n if n < 32 => vec![0xa0 | u8::try_from(n).unwrap()],
                n => vec![0xd9, u8::try_from(n).unwrap()],
            };
            out.extend(text.as_bytes());
            out
        }
        pub fn map(pairs: &[(&str, Vec<u8>)]) -> Vec<u8> {
            let mut out = vec![0x80 | u8::try_from(pairs.len()).unwrap()];
            for (key, value) in pairs {
                out.extend(s(key));
                out.extend(value);
            }
            out
        }
        pub fn array(items: &[Vec<u8>]) -> Vec<u8> {
            let mut out = vec![0x90 | u8::try_from(items.len()).unwrap()];
            for item in items {
                out.extend(item);
            }
            out
        }
        pub fn ext(code: u8, payload: &[u8]) -> Vec<u8> {
            let mut out = match payload.len() {
                n if n < 256 => vec![0xc7, u8::try_from(n).unwrap(), code],
                n => {
                    let n = u16::try_from(n).unwrap().to_be_bytes();
                    vec![0xc8, n[0], n[1], code]
                }
            };
            out.extend(payload);
            out
        }
        pub fn model(module: &str, class: &str, dump: Vec<u8>) -> Vec<u8> {
            ext(5, &array(&[s(module), s(class), dump, s("model_validate_json")]))
        }
        pub const NIL: u8 = 0xc0;
        pub fn empty() -> Vec<u8> {
            vec![0x80]
        }
    }

    #[test]
    fn messages_and_documents_are_pythons_pydantic_models() {
        use langchain_core::messages::{
            AiMessage, ContentBlock, Message, ToolCall, ToolMessage, Usage,
        };
        use py::*;
        // HumanMessage(content="hi", id="1")
        let human = model(
            "langchain_core.messages.human",
            "HumanMessage",
            map(&[
                ("content", s("hi")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("human")),
                ("name", vec![NIL]),
                ("id", s("1")),
            ]),
        );
        let rust = serde_json::to_value(Message::human("hi").with_id("1")).unwrap();
        assert_eq!(from_msgpack(&human).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), human);
        // AIMessage(content="", tool_calls=[...], usage_metadata=...,
        // response_metadata={"model_name": "m"}, id="2")
        let ai = model(
            "langchain_core.messages.ai",
            "AIMessage",
            map(&[
                ("content", s("")),
                ("additional_kwargs", empty()),
                ("response_metadata", map(&[("model_name", s("m"))])),
                ("type", s("ai")),
                ("name", vec![NIL]),
                ("id", s("2")),
                (
                    "tool_calls",
                    array(&[map(&[
                        ("name", s("search")),
                        ("args", map(&[("q", s("x"))])),
                        ("id", s("c1")),
                        ("type", s("tool_call")),
                    ])]),
                ),
                ("invalid_tool_calls", array(&[])),
                (
                    "usage_metadata",
                    map(&[
                        ("input_tokens", vec![1]),
                        ("output_tokens", vec![2]),
                        ("total_tokens", vec![3]),
                    ]),
                ),
            ]),
        );
        let rust = serde_json::to_value(Message::Ai(AiMessage {
            content: vec![ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "search".into(),
                args: json!({"q": "x"}),
            })],
            id: Some("2".into()),
            model: Some("m".into()),
            usage: Some(Usage::new(1, 2)),
            ..AiMessage::default()
        }))
        .unwrap();
        assert_eq!(from_msgpack(&ai).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), ai);
        // ToolMessage(content="ok", tool_call_id="c1", name="search", id="3")
        let tool = model(
            "langchain_core.messages.tool",
            "ToolMessage",
            map(&[
                ("content", s("ok")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("tool")),
                ("name", s("search")),
                ("id", s("3")),
                ("tool_call_id", s("c1")),
                ("artifact", vec![NIL]),
                ("status", s("success")),
            ]),
        );
        let mut message = ToolMessage::new("c1", "search", "ok");
        message.id = Some("3".into());
        let rust = serde_json::to_value(Message::Tool(message)).unwrap();
        assert_eq!(from_msgpack(&tool).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), tool);
        // SystemMessage(content="be brief")
        let system = model(
            "langchain_core.messages.system",
            "SystemMessage",
            map(&[
                ("content", s("be brief")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("system")),
                ("name", vec![NIL]),
                ("id", vec![NIL]),
            ]),
        );
        let rust = serde_json::to_value(Message::system("be brief")).unwrap();
        assert_eq!(from_msgpack(&system).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), system);
        // Document(page_content="x", metadata={"k": 1})
        let document = model(
            "langchain_core.documents.base",
            "Document",
            map(&[
                ("id", vec![NIL]),
                ("metadata", map(&[("k", vec![1])])),
                ("page_content", s("x")),
                ("type", s("Document")),
            ]),
        );
        let rust = json!({"page_content": "x", "metadata": {"k": 1}});
        assert_eq!(from_msgpack(&document).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), document);
        // A list of messages, as a `messages` channel holds them.
        let list = array(&[human.clone(), ai.clone()]);
        let values = from_msgpack(&list).unwrap();
        assert_eq!(to_msgpack(&values).unwrap(), list);
        // Python's chunks are read as messages marked as chunks.
        let chunk = model(
            "langchain_core.messages.ai",
            "AIMessageChunk",
            map(&[("content", s("yo")), ("type", s("AIMessageChunk")), ("id", s("4"))]),
        );
        let mut expected = serde_json::to_value(Message::ai("yo").with_id("4")).unwrap();
        expected["chunk"] = json!(true);
        assert_eq!(from_msgpack(&chunk).unwrap(), expected);
        // What would not come back unchanged stays plain data.
        let plain = json!({"role": "human", "content": "hi"});
        assert_eq!(to_msgpack(&plain).unwrap()[0], 0x82);
        let unknown =
            model("langchain_core.messages.chat", "ChatMessage", map(&[("content", s("c"))]));
        assert_eq!(from_msgpack(&unknown).unwrap(), json!({"content": "c"}));
    }

    #[test]
    fn sends_and_interrupts_are_pythons_objects() {
        use py::*;
        // Send("n", {"a": 1})
        let send = ext(
            1,
            &array(&[s("langgraph.types"), s("Send"), array(&[s("n"), map(&[("a", vec![1])])])]),
        );
        let rust = json!({"node": "n", "arg": {"a": 1}});
        assert_eq!(from_msgpack(&send).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), send);
        // Interrupt(value="q", id="i"): the node comes from the task.
        let interrupt = ext(
            2,
            &array(&[
                s("langgraph.types"),
                s("Interrupt"),
                map(&[("value", s("q")), ("id", s("i")), ("response_schema", vec![NIL])]),
            ]),
        );
        let read = from_msgpack(&interrupt).unwrap();
        assert_eq!(read, json!({"id": "i", "node": "", "value": "q", "response_schema": null}));
        let open: crate::checkpoint::Interrupt = serde_json::from_value(read).unwrap();
        assert_eq!((open.id.as_str(), open.node.as_str()), ("i", ""));
        // Rust saves interrupts without their node, as Python's; the graph
        // names it from the task that asked.
        let rust = json!({"id": "i", "node": "", "value": "q", "response_schema": null});
        assert_eq!(to_msgpack(&rust).unwrap(), interrupt);
        // A dict of that shape with a node may be the user's own: it stays a
        // dict, as it would not read back the same.
        let user = json!({"id": "i", "node": "ask", "value": "q", "response_schema": null});
        assert_eq!(from_msgpack(&to_msgpack(&user).unwrap()).unwrap(), user);
        // Send("n", 1, timeout=TimeoutPolicy(run_timeout=2.5)).
        let mut seconds = vec![0xcb];
        seconds.extend(2.5f64.to_be_bytes());
        let policy = ext(
            2,
            &array(&[
                s("langgraph.types"),
                s("TimeoutPolicy"),
                map(&[
                    ("run_timeout", seconds),
                    ("idle_timeout", vec![NIL]),
                    ("refresh_on", s("auto")),
                ]),
            ]),
        );
        let timed =
            ext(1, &array(&[s("langgraph.types"), s("Send"), array(&[s("n"), vec![1], policy])]));
        let rust = json!({
            "node": "n",
            "arg": 1,
            "timeout": {"run_timeout": 2.5, "idle_timeout": null, "refresh_on": "auto"},
        });
        assert_eq!(from_msgpack(&timed).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), timed);
    }

    #[test]
    fn commands_are_pythons_dataclass() {
        use py::*;
        // Command(update={"x": 1}, goto=["a", Send("b", 2)])
        let send = ext(1, &array(&[s("langgraph.types"), s("Send"), array(&[s("b"), vec![2]])]));
        let command = ext(
            2,
            &array(&[
                s("langgraph.types"),
                s("Command"),
                map(&[
                    ("graph", vec![NIL]),
                    ("update", map(&[("x", vec![1])])),
                    ("resume", vec![NIL]),
                    ("goto", array(&[s("a"), send])),
                ]),
            ]),
        );
        let rust = json!({
            "update": {"x": 1},
            "goto": [{"Node": "a"}, {"Send": {"node": "b", "arg": 2}}],
        });
        assert_eq!(from_msgpack(&command).unwrap(), rust);
        assert_eq!(to_msgpack(&rust).unwrap(), command);
        // Command(graph=Command.PARENT, goto="a", resume="r") from Python.
        let parent = ext(
            2,
            &array(&[
                s("langgraph.types"),
                s("Command"),
                map(&[
                    ("graph", s("__parent__")),
                    ("update", vec![NIL]),
                    ("resume", s("r")),
                    ("goto", s("a")),
                ]),
            ]),
        );
        assert_eq!(
            from_msgpack(&parent).unwrap(),
            json!({"update": null, "goto": [{"Node": "a"}], "graph": "__parent__", "resume": "r"})
        );
        // A map with other keys stays a map.
        assert_eq!(to_msgpack(&json!({"update": 1, "goto": [], "x": 0})).unwrap()[0], 0x83);
    }

    #[test]
    fn chat_and_function_messages_and_placed_tool_calls_are_pythons() {
        use py::*;
        let chat = model(
            "langchain_core.messages.chat",
            "ChatMessage",
            map(&[
                ("content", s("c")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("chat")),
                ("name", vec![NIL]),
                ("id", vec![NIL]),
                ("role", s("critic")),
            ]),
        );
        let read = from_msgpack(&chat).unwrap();
        assert_eq!(read["role"], "critic");
        assert_eq!(to_msgpack(&read).unwrap(), chat);
        let function = model(
            "langchain_core.messages.function",
            "FunctionMessage",
            map(&[
                ("content", s("42")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("function")),
                ("name", s("f")),
                ("id", vec![NIL]),
            ]),
        );
        let read = from_msgpack(&function).unwrap();
        assert_eq!(read["name"], "f");
        assert_eq!(to_msgpack(&read).unwrap(), function);
        // A tool call before text keeps its place in the content (LangChain's
        // v1 blocks) and is in `tool_calls` too; read back, it is not added
        // twice.
        let message = json!({
            "role": "ai",
            "content": [
                {"type": "tool_call", "id": "c1", "name": "t", "args": {}},
                {"type": "text", "text": "after"},
            ],
        });
        let written = to_msgpack(&message).unwrap();
        assert_eq!(written[0], 0xc8);
        let read = from_msgpack(&written).unwrap();
        assert_eq!(
            read,
            serde_json::to_value(
                serde_json::from_value::<langchain_core::messages::Message>(message).unwrap()
            )
            .unwrap()
        );
    }

    #[test]
    fn message_chunks_are_pythons_chunk_classes() {
        use langchain_core::messages::Message;
        use py::*;
        // AIMessageChunk(content="", tool_calls=[...], chunk_position="last"):
        // its validator adds `tool_call_chunks` with `json.dumps` arguments.
        let chunk = model(
            "langchain_core.messages.ai",
            "AIMessageChunk",
            map(&[
                ("content", s("")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("AIMessageChunk")),
                ("name", vec![NIL]),
                ("id", s("2")),
                (
                    "tool_calls",
                    array(&[map(&[
                        ("name", s("search")),
                        ("args", map(&[("q", s("\u{e9}"))])),
                        ("id", s("c1")),
                        ("type", s("tool_call")),
                    ])]),
                ),
                ("invalid_tool_calls", array(&[])),
                ("usage_metadata", vec![NIL]),
                (
                    "tool_call_chunks",
                    array(&[map(&[
                        ("name", s("search")),
                        ("args", s("{\"q\": \"\\u00e9\"}")),
                        ("id", s("c1")),
                        ("index", vec![NIL]),
                        ("type", s("tool_call_chunk")),
                    ])]),
                ),
                ("chunk_position", s("last")),
            ]),
        );
        let read = from_msgpack(&chunk).unwrap();
        assert_eq!(read["chunk"], json!(true));
        assert_eq!(read["chunk_position"], json!("last"));
        // A state of messages reads it as its message.
        let message: Message = serde_json::from_value(read.clone()).unwrap();
        assert!(matches!(message, Message::Ai(_)));
        assert_eq!(to_msgpack(&read).unwrap(), chunk);
        // HumanMessageChunk.
        let human = model(
            "langchain_core.messages.human",
            "HumanMessageChunk",
            map(&[
                ("content", s("hi")),
                ("additional_kwargs", empty()),
                ("response_metadata", empty()),
                ("type", s("HumanMessageChunk")),
                ("name", vec![NIL]),
                ("id", vec![NIL]),
            ]),
        );
        let read = from_msgpack(&human).unwrap();
        let mut expected = serde_json::to_value(Message::human("hi")).unwrap();
        expected["chunk"] = json!(true);
        assert_eq!(read, expected);
        assert_eq!(to_msgpack(&read).unwrap(), human);
        // Invalid tool calls follow the valid ones in `tool_call_chunks`,
        // with their text as it is.
        let mut invalid = serde_json::to_value(Message::Ai(langchain_core::messages::AiMessage {
            content: vec![langchain_core::messages::ContentBlock::InvalidToolCall {
                extras: Default::default(),
                id: "c2".into(),
                name: "t".into(),
                args: "{oops".into(),
                error: "bad".into(),
                index: None,
            }],
            ..Default::default()
        }))
        .unwrap();
        invalid["chunk"] = json!(true);
        let written = to_msgpack(&invalid).unwrap();
        assert_eq!(from_msgpack(&written).unwrap(), invalid);
        let chunk_bytes = map(&[
            ("name", s("t")),
            ("args", s("{oops")),
            ("id", s("c2")),
            ("index", vec![NIL]),
            ("type", s("tool_call_chunk")),
        ]);
        assert!(written.windows(chunk_bytes.len()).any(|w| w == chunk_bytes));
        // The message itself stays the message class.
        let plain = to_msgpack(&serde_json::to_value(Message::human("hi")).unwrap()).unwrap();
        assert!(plain.windows(12).any(|w| w == b"HumanMessage"));
        assert!(!plain.windows(17).any(|w| w == b"HumanMessageChunk"));
    }
}
