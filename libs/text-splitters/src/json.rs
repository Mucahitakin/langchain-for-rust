//! Splitting JSON objects into smaller objects (Python's `json.py`).

use std::fmt::Write as _;

use langchain_core::{Document, Error, Result};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

/// A JSON value whose objects keep insertion order, like a Python `dict`.
#[derive(Debug, Clone, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<Self>),
    Object(Vec<(String, Self)>),
}

impl Json {
    fn from_value(value: &Value) -> Self {
        match value {
            Value::Null => Self::Null,
            Value::Bool(b) => Self::Bool(*b),
            Value::Number(n) => Self::Number(n.clone()),
            Value::String(s) => Self::String(s.clone()),
            Value::Array(items) => Self::Array(items.iter().map(Self::from_value).collect()),
            Value::Object(map) => {
                Self::Object(map.iter().map(|(k, v)| (k.clone(), Self::from_value(v))).collect())
            }
        }
    }

    fn into_value(self) -> Value {
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(b),
            Self::Number(n) => Value::Number(n),
            Self::String(s) => Value::String(s),
            Self::Array(items) => Value::Array(items.into_iter().map(Self::into_value).collect()),
            Self::Object(entries) => {
                Value::Object(entries.into_iter().map(|(k, v)| (k, v.into_value())).collect())
            }
        }
    }

    fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "NoneType",
            Self::Bool(_) => "bool",
            Self::Number(n) => {
                if n.is_f64() {
                    "float"
                } else {
                    "int"
                }
            }
            Self::String(_) => "str",
            Self::Array(_) => "list",
            Self::Object(_) => "dict",
        }
    }

    /// Python's `dict[key] = value`: replaces in place or appends.
    fn insert(entries: &mut Vec<(String, Self)>, key: &str, value: Self) {
        match entries.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => entries.push((key.to_owned(), value)),
        }
    }
}

impl<'de> Deserialize<'de> for Json {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct JsonVisitor;

        impl<'de> Visitor<'de> for JsonVisitor {
            type Value = Json;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("any JSON value")
            }

            fn visit_bool<E>(self, v: bool) -> std::result::Result<Json, E> {
                Ok(Json::Bool(v))
            }

            fn visit_i64<E>(self, v: i64) -> std::result::Result<Json, E> {
                Ok(Json::Number(v.into()))
            }

            fn visit_u64<E>(self, v: u64) -> std::result::Result<Json, E> {
                Ok(Json::Number(v.into()))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Json, E> {
                Number::from_f64(v).map(Json::Number).ok_or_else(|| E::custom("non-finite number"))
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Json, E> {
                Ok(Json::String(v.to_owned()))
            }

            fn visit_string<E>(self, v: String) -> std::result::Result<Json, E> {
                Ok(Json::String(v))
            }

            fn visit_unit<E>(self) -> std::result::Result<Json, E> {
                Ok(Json::Null)
            }

            fn visit_none<E>(self) -> std::result::Result<Json, E> {
                Ok(Json::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Json, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(Json::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Json, A::Error> {
                let mut entries = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, Json>()? {
                    // Like `json.loads`: a repeated key keeps its first place
                    // and its last value.
                    Json::insert(&mut entries, &key, value);
                }
                Ok(Json::Object(entries))
            }
        }

        deserializer.deserialize_any(JsonVisitor)
    }
}

/// Python's `json.dumps(value, ensure_ascii=...)` with default separators.
fn dumps(value: &Json, ensure_ascii: bool) -> String {
    let mut out = String::new();
    write_json(&mut out, value, ensure_ascii);
    out
}

fn write_json(out: &mut String, value: &Json, ensure_ascii: bool) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Number(n) => match n.as_f64().filter(|_| n.is_f64()) {
            Some(f) => out.push_str(&python_float_repr(f)),
            None => out.push_str(&n.to_string()),
        },
        Json::String(s) => write_string(out, s, ensure_ascii),
        Json::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(out, item, ensure_ascii);
            }
            out.push(']');
        }
        Json::Object(entries) => {
            out.push('{');
            for (i, (key, item)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_string(out, key, ensure_ascii);
                out.push_str(": ");
                write_json(out, item, ensure_ascii);
            }
            out.push('}');
        }
    }
}

fn write_string(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if u32::from(c) < 0x20 || (ensure_ascii && !(' '..='~').contains(&c)) => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)`: shortest round-trip digits, scientific notation
/// below 1e-4 and from 1e16 on.
fn python_float_repr(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{f:e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |rest| ("-", rest));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(usize::try_from(-point).unwrap_or(0)))
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        format!("{sign}{body}")
    } else {
        let mantissa =
            if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exponent.unsigned_abs())
    }
}

/// Splits JSON objects into smaller objects that keep their nesting
/// (Python's `RecursiveJsonSplitter`).
///
/// Sizes are the length of `json.dumps(chunk)`. Object key order follows the
/// input: the `*_str` methods keep the order of the JSON text exactly as
/// Python's `json.loads` does; the [`Value`] methods follow the order of
/// `serde_json::Map` (sorted by key unless serde_json's `preserve_order`
/// feature is on).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecursiveJsonSplitter {
    /// The maximum size of a chunk.
    pub max_chunk_size: usize,
    /// The size a chunk must reach before a new one is started.
    pub min_chunk_size: usize,
}

impl Default for RecursiveJsonSplitter {
    /// Python's defaults: 2000, with a minimum of 1800.
    fn default() -> Self {
        Self::new(2000, None)
    }
}

impl RecursiveJsonSplitter {
    /// Creates a splitter. `min_chunk_size` defaults to
    /// `max(max_chunk_size - 200, 50)`.
    pub fn new(max_chunk_size: usize, min_chunk_size: Option<usize>) -> Self {
        let min_chunk_size = min_chunk_size.unwrap_or(max_chunk_size.saturating_sub(200).max(50));
        Self { max_chunk_size, min_chunk_size }
    }

    fn json_size(data: &Json) -> usize {
        dumps(data, true).chars().count()
    }

    fn set_nested(chunk: &mut Vec<(String, Json)>, path: &[String], value: Json) {
        let Some((last, parents)) = path.split_last() else { return };
        let mut entries = chunk;
        for key in parents {
            // Python's `d.setdefault(key, {})`.
            let at = match entries.iter().position(|(k, _)| k == key) {
                Some(at) => at,
                None => {
                    entries.push((key.clone(), Json::Object(Vec::new())));
                    entries.len() - 1
                }
            };
            let slot = &mut entries[at].1;
            if !matches!(slot, Json::Object(_)) {
                *slot = Json::Object(Vec::new());
            }
            let Json::Object(next) = slot else { return };
            entries = next;
        }
        Json::insert(entries, last, value);
    }

    fn list_to_dict(data: Json) -> Json {
        match data {
            Json::Object(entries) => {
                Json::Object(entries.into_iter().map(|(k, v)| (k, Self::list_to_dict(v))).collect())
            }
            Json::Array(items) => Json::Object(
                items
                    .into_iter()
                    .enumerate()
                    .map(|(i, v)| (i.to_string(), Self::list_to_dict(v)))
                    .collect(),
            ),
            other => other,
        }
    }

    fn json_split(&self, data: &Json, path: &[String], chunks: &mut Vec<Vec<(String, Json)>>) {
        match data {
            Json::Object(entries) if !entries.is_empty() => {
                for (key, value) in entries {
                    let mut new_path = path.to_vec();
                    new_path.push(key.clone());
                    let current = chunks.last().map(|c| Json::Object(c.clone()));
                    let chunk_size = current.as_ref().map_or(2, Self::json_size);
                    let size = Self::json_size(&Json::Object(vec![(key.clone(), value.clone())]));
                    let remaining = self.max_chunk_size.checked_sub(chunk_size);
                    if remaining.is_some_and(|remaining| size < remaining) {
                        if let Some(chunk) = chunks.last_mut() {
                            Self::set_nested(chunk, &new_path, value.clone());
                        }
                    } else {
                        if chunk_size >= self.min_chunk_size {
                            chunks.push(Vec::new());
                        }
                        self.json_split(value, &new_path, chunks);
                    }
                }
            }
            _ if !path.is_empty() => {
                if let Some(chunk) = chunks.last_mut() {
                    Self::set_nested(chunk, path, data.clone());
                }
            }
            _ => {}
        }
    }

    fn split(&self, data: Json, convert_lists: bool) -> Result<Vec<Vec<(String, Json)>>> {
        let is_list_input = matches!(data, Json::Array(_));
        let data = if convert_lists { Self::list_to_dict(data) } else { data };
        if !matches!(data, Json::Null | Json::Object(_)) {
            let mut message = format!("json_data must be a dict, got {}.", data.type_name());
            if is_list_input && !convert_lists {
                message.push_str(" Top-level lists can be split by passing convert_lists=True.");
            }
            return Err(Error::InvalidInput(message));
        }
        let mut chunks = vec![Vec::new()];
        self.json_split(&data, &[], &mut chunks);
        if chunks.last().is_some_and(Vec::is_empty) {
            chunks.pop();
        }
        Ok(chunks)
    }

    fn parse(json: &str) -> Result<Json> {
        serde_json::from_str(json).map_err(|e| Error::InvalidInput(format!("invalid JSON: {e}")))
    }

    /// Splits a JSON object into smaller objects (Python's `split_json`).
    /// `null` gives no chunks; other non-objects fail, except arrays when
    /// `convert_lists` turns lists into objects keyed `"0"`, `"1"`, ….
    pub fn split_json(&self, json_data: &Value, convert_lists: bool) -> Result<Vec<Value>> {
        let chunks = self.split(Json::from_value(json_data), convert_lists)?;
        Ok(chunks.into_iter().map(|c| Json::Object(c).into_value()).collect())
    }

    /// Splits a JSON object into JSON strings (Python's `split_text`).
    pub fn split_text(
        &self,
        json_data: &Value,
        convert_lists: bool,
        ensure_ascii: bool,
    ) -> Result<Vec<String>> {
        let chunks = self.split(Json::from_value(json_data), convert_lists)?;
        Ok(chunks.into_iter().map(|c| dumps(&Json::Object(c), ensure_ascii)).collect())
    }

    /// Like [`split_text`](Self::split_text) for JSON text, keeping the key
    /// order of the text as Python's `json.loads` does.
    pub fn split_text_str(
        &self,
        json: &str,
        convert_lists: bool,
        ensure_ascii: bool,
    ) -> Result<Vec<String>> {
        let chunks = self.split(Self::parse(json)?, convert_lists)?;
        Ok(chunks.into_iter().map(|c| dumps(&Json::Object(c), ensure_ascii)).collect())
    }

    /// Splits each JSON object into documents carrying a copy of the matching
    /// metadata (Python's `create_documents`).
    pub fn create_documents(
        &self,
        texts: &[Value],
        convert_lists: bool,
        ensure_ascii: bool,
        metadatas: Option<&[Map<String, Value>]>,
    ) -> Result<Vec<Document>> {
        let metadatas = metadatas.filter(|m| !m.is_empty());
        let mut documents = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let metadata = match metadatas {
                Some(all) => all.get(i).cloned().ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "got {} metadatas for {} texts",
                        all.len(),
                        texts.len()
                    ))
                })?,
                None => Map::new(),
            };
            for chunk in self.split_text(text, convert_lists, ensure_ascii)? {
                let mut document = Document::new(chunk);
                document.metadata = metadata.clone();
                documents.push(document);
            }
        }
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn dumps_like_python() {
        let value: Json =
            serde_json::from_str(r#"{"b": [1, 2.5, 1e20, 1e-7, 100.0], "a": "ç\n🦀", "n": null}"#)
                .unwrap();
        assert_eq!(
            dumps(&value, true),
            "{\"b\": [1, 2.5, 1e+20, 1e-07, 100.0], \"a\": \"\\u00e7\\n\\ud83e\\udd80\", \"n\": null}"
        );
        assert_eq!(
            dumps(&value, false),
            "{\"b\": [1, 2.5, 1e+20, 1e-07, 100.0], \"a\": \"ç\\n🦀\", \"n\": null}"
        );
        assert_eq!(python_float_repr(1e16), "1e+16");
        assert_eq!(python_float_repr(123456789012345.6), "123456789012345.6");
        assert_eq!(python_float_repr(0.0001), "0.0001");
        assert_eq!(python_float_repr(-1.5e-5), "-1.5e-05");
    }

    #[test]
    fn repeated_keys_keep_first_place_last_value() {
        let value: Json = serde_json::from_str(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        assert_eq!(dumps(&value, true), r#"{"a": 3, "b": 2}"#);
    }
}
