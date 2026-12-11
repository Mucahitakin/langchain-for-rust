//! Helpers shared by the chat models and embeddings: key case conversion,
//! model ids, JSON text as Python writes it, and `None` dropping.

use langchain_core::{Error, Result};
use serde::Serialize;
use serde_json::{Map, Value};

/// Geographic prefixes of cross-region inference profile ids
/// (`MODEL_ID_GEO_PREFIXES`).
pub(crate) const MODEL_ID_GEO_PREFIXES: &[&str] =
    &["eu", "us", "us-gov", "apac", "sa", "amer", "global", "jp", "au", "ca", "in"];

/// `count_tokens_api_supported_for_model`: models the `CountTokens` API
/// takes.
pub(crate) fn count_tokens_api_supported_for_model(model: &str) -> bool {
    ["claude-3-5-", "claude-3-7-", "claude-opus-4-", "claude-sonnet-4-", "claude-haiku-4-"]
        .iter()
        .any(|m| model.contains(m))
}

/// `BaseLanguageModel.get_num_tokens_from_messages` without a custom
/// tokenizer, shared with the other integrations.
pub use langchain_core::language_models::gpt2_num_tokens_from_messages;

/// `parse_model_provider`: the provider part of a model id, after a
/// geographic prefix (`us.anthropic.claude-…` gives `anthropic`).
pub fn parse_model_provider(model_id: &str) -> String {
    let mut parts = model_id.splitn(3, '.');
    let first = parts.next().unwrap_or_default();
    match parts.next() {
        Some(second) if MODEL_ID_GEO_PREFIXES.contains(&first.to_lowercase().as_str()) => {
            second.to_owned()
        }
        _ => first.to_owned(),
    }
}

/// Python's `str.title()`: the first cased letter after a non-letter is
/// upper case, the others lower case.
fn title(part: &str) -> String {
    let mut out = String::with_capacity(part.len());
    let mut previous_cased = false;
    for c in part.chars() {
        if previous_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        previous_cased = c.is_alphabetic();
    }
    out
}

/// `_snake_to_camel`: `tool_use_id` gives `toolUseId`.
pub(crate) fn snake_to_camel(text: &str) -> String {
    let mut parts = text.split('_');
    let mut out = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        out.push_str(&title(part));
    }
    out
}

/// `_camel_to_snake`: an underscore between a lower case and an upper case
/// letter, and before an upper case letter followed by a lower case one
/// after an upper case letter; then all lower case.
pub(crate) fn camel_to_snake(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 4);
    for (i, &c) in chars.iter().enumerate() {
        if i > 0 {
            let previous = chars[i - 1];
            let next = chars.get(i + 1).copied();
            let boundary = (previous.is_ascii_lowercase() && c.is_ascii_uppercase())
                || (previous.is_ascii_uppercase()
                    && c.is_ascii_uppercase()
                    && next.is_some_and(|n| n.is_ascii_lowercase()));
            if boundary {
                out.push('_');
            }
        }
        out.extend(c.to_lowercase());
    }
    out
}

fn convert_keys(value: &Value, excluded: &[&str], convert: fn(&str) -> String) -> Value {
    match value {
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| convert_keys(v, excluded, convert)).collect())
        }
        Value::Object(object) => Value::Object(
            object
                .iter()
                .map(|(k, v)| {
                    if excluded.contains(&k.as_str()) {
                        (k.clone(), v.clone())
                    } else {
                        (convert(k), convert_keys(v, excluded, convert))
                    }
                })
                .collect(),
        ),
        other => other.clone(),
    }
}

/// `_snake_to_camel_keys`: keys in `excluded` keep their name and value.
pub(crate) fn snake_to_camel_keys(value: &Value, excluded: &[&str]) -> Value {
    convert_keys(value, excluded, snake_to_camel)
}

/// `_camel_to_snake_keys`: keys in `excluded` keep their name and value.
pub(crate) fn camel_to_snake_keys(value: &Value, excluded: &[&str]) -> Value {
    convert_keys(value, excluded, camel_to_snake)
}

/// `_drop_none`: `null` values of objects are removed, recursively through
/// objects (not lists).
pub(crate) fn drop_none(value: Value) -> Value {
    match value {
        Value::Object(object) => Value::Object(
            object
                .into_iter()
                .map(|(k, v)| (k, drop_none(v)))
                .filter(|(_, v)| !v.is_null())
                .collect(),
        ),
        other => other,
    }
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(value: Option<&Value>) -> bool {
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
pub(crate) fn str_of(value: Option<&Value>) -> &str {
    value.and_then(Value::as_str).unwrap_or_default()
}

/// `type(value).__name__` of the Python object a JSON value loads as.
pub(crate) fn py_type_name(value: &Value) -> &'static str {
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

/// An object with one key.
pub(crate) fn single(key: &str, value: Value) -> Value {
    let mut object = Map::new();
    object.insert(key.to_owned(), value);
    Value::Object(object)
}

/// `json.dumps(value)` (`ascii` true) or `json.dumps(value,
/// ensure_ascii=False)`: `", "` and `": "` separators.
pub(crate) fn py_dumps(value: &impl Serialize, ascii: bool) -> Result<String> {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, PyFormatter { ascii });
    value.serialize(&mut serializer).map_err(|e| Error::InvalidInput(e.to_string()))?;
    String::from_utf8(out).map_err(|e| Error::InvalidInput(e.to_string()))
}

struct PyFormatter {
    ascii: bool,
}

impl serde_json::ser::Formatter for PyFormatter {
    fn begin_array_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        first: bool,
    ) -> std::io::Result<()> {
        if first { Ok(()) } else { writer.write_all(b", ") }
    }

    fn begin_object_value<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
    ) -> std::io::Result<()> {
        writer.write_all(b": ")
    }

    fn write_string_fragment<W: ?Sized + std::io::Write>(
        &mut self,
        writer: &mut W,
        fragment: &str,
    ) -> std::io::Result<()> {
        if !self.ascii {
            return writer.write_all(fragment.as_bytes());
        }
        for c in fragment.chars() {
            if c.is_ascii() {
                writer.write_all(&[c as u8])?;
            } else {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    write!(writer, "\\u{unit:04x}")?;
                }
            }
        }
        Ok(())
    }
}

/// botocore's `percent_encode` of a URI label: every byte but
/// `A-Z a-z 0-9 - _ . ~` as `%XX`.
pub(crate) fn encode_label(label: &str) -> String {
    let mut out = String::with_capacity(label.len());
    for byte in label.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn converts_keys_as_python() {
        assert_eq!(snake_to_camel("tool_use_id"), "toolUseId");
        assert_eq!(snake_to_camel("s3_location"), "s3Location");
        assert_eq!(snake_to_camel("cachePoint"), "cachePoint");
        assert_eq!(camel_to_snake("toolUseId"), "tool_use_id");
        assert_eq!(camel_to_snake("XMLParser"), "xml_parser");
        assert_eq!(camel_to_snake("s3Location"), "s3location");
        assert_eq!(
            snake_to_camel_keys(&json!({"a_b": {"c_d": 1}, "json": {"e_f": 2}}), &["json"]),
            json!({"aB": {"cD": 1}, "json": {"e_f": 2}})
        );
        assert_eq!(parse_model_provider("us.anthropic.claude-3"), "anthropic");
        assert_eq!(parse_model_provider("amazon.nova-pro-v1:0"), "amazon");
        assert_eq!(encode_label("arn:aws:x/y"), "arn%3Aaws%3Ax%2Fy");
        assert_eq!(py_dumps(&json!({"a": [1, "é"]}), true).unwrap(), "{\"a\": [1, \"\\u00e9\"]}");
        assert_eq!(drop_none(json!({"a": null, "b": {"c": null}})), json!({"b": {}}));
    }
}
