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
//! written as JSON by earlier versions stay readable. Values written by
//! Python with MessagePack extension types (Pydantic models, dataclasses,
//! dates, `Send`, ...) are read as plain data, like Python's
//! `_msgpack_ext_hook_to_json`: the keyword arguments of a model, the
//! argument of a single-argument constructor, the text of a UUID.

use langchain_core::{Error, Result};
use rmpv::Value as Msgpack;
use serde_json::{Map, Number, Value};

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
        let data = serde_json::to_vec(value)
            .map_err(|e| Error::Parse(format!("cannot serialize value: {e}")))?;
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
            "json" => serde_json::from_slice(data)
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

fn from_json(value: &Value) -> Msgpack {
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

fn bytes(data: &[u8]) -> Value {
    Value::Array(data.iter().map(|b| Value::from(*b)).collect())
}

fn float(f: f64) -> Value {
    Number::from_f64(f).map_or(Value::Null, Value::Number)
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
    let Ok(Value::Array(mut parts)) = from_msgpack(data) else { return Value::Null };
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
        // NumPy arrays and delta snapshots have no plain form here.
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
    fn matches_python_bytes() {
        // ormsgpack.packb({"a": [1, "x"]})
        assert_eq!(to_msgpack(&json!({"a": [1, "x"]})).unwrap(), b"\x81\xa1a\x92\x01\xa1x");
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
            json!(["n", {"a": 1}])
        );
        assert_eq!(ext(6, json!(["<f8", [1], "C", []])), Value::Null);
    }
}
