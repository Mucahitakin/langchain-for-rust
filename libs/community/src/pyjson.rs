//! JSON values that keep the order of object keys, as Python's `json`
//! module does, and their text as Python's `str` and `repr` print it.
//!
//! The integrations ported from LangChain Python whose output is built
//! from a reply with `str(dict)`, f-strings or loops over dictionaries
//! read replies into [`PyJson`], so their text matches Python's (key
//! order, `True`, `None`, quoting, float formatting).

// Each helper is compiled only for the integrations that use it.
#![cfg_attr(not(feature = "all"), allow(dead_code))]

use std::fmt::{self, Write as _};

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};

/// A JSON value whose objects keep their keys in the order they came in.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) enum PyJson {
    /// `null`, Python's `None`.
    #[default]
    Null,
    /// `true` or `false`.
    Bool(bool),
    /// An integer.
    Int(i128),
    /// A number with a fraction or exponent.
    Float(f64),
    /// A string.
    Str(String),
    /// An array, Python's `list`.
    List(Vec<PyJson>),
    /// An object, Python's `dict`, in key order.
    Dict(Vec<(String, PyJson)>),
}

impl PyJson {
    /// The value of `key`, when this is an object that has it.
    pub(crate) fn get(&self, key: &str) -> Option<&PyJson> {
        match self {
            Self::Dict(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Item `index`, when this is a list long enough.
    pub(crate) fn at(&self, index: usize) -> Option<&PyJson> {
        match self {
            Self::List(items) => items.get(index),
            _ => None,
        }
    }

    /// The text, when this is a string.
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    /// The items, when this is a list.
    pub(crate) fn as_list(&self) -> Option<&[PyJson]> {
        match self {
            Self::List(items) => Some(items),
            _ => None,
        }
    }

    /// The entries, when this is an object.
    pub(crate) fn as_dict(&self) -> Option<&[(String, PyJson)]> {
        match self {
            Self::Dict(entries) => Some(entries),
            _ => None,
        }
    }

    /// The number as a float, when this is a number.
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            #[allow(clippy::cast_precision_loss)]
            Self::Int(n) => Some(*n as f64),
            Self::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// The value as a `serde_json::Value` (whose objects sort their keys).
    pub(crate) fn to_value(&self) -> serde_json::Value {
        use serde_json::Value;
        match self {
            Self::Null => Value::Null,
            Self::Bool(b) => Value::Bool(*b),
            Self::Int(n) => i64::try_from(*n)
                .map(Value::from)
                .or_else(|_| u64::try_from(*n).map(Value::from))
                .unwrap_or(Value::Null),
            Self::Float(f) => serde_json::Number::from_f64(*f).map_or(Value::Null, Value::Number),
            Self::Str(s) => Value::String(s.clone()),
            Self::List(items) => Value::Array(items.iter().map(Self::to_value).collect()),
            Self::Dict(entries) => {
                Value::Object(entries.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
            }
        }
    }

    /// Python's truth value: empty containers, `""`, `0` and `None` are
    /// false.
    pub(crate) fn is_truthy(&self) -> bool {
        match self {
            Self::Null => false,
            Self::Bool(b) => *b,
            Self::Int(n) => *n != 0,
            Self::Float(f) => *f != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::List(items) => !items.is_empty(),
            Self::Dict(entries) => !entries.is_empty(),
        }
    }

    /// Python's `str(value)`: strings as they are, everything else as
    /// [`py_repr`](Self::py_repr).
    pub(crate) fn py_str(&self) -> String {
        match self {
            Self::Str(text) => text.clone(),
            other => other.py_repr(),
        }
    }

    /// Python's `repr(value)`, such as `{'a': [1, True, None]}`.
    pub(crate) fn py_repr(&self) -> String {
        let mut out = String::new();
        // Nesting is bounded by the JSON parser's recursion limit.
        self.write_repr(&mut out);
        out
    }

    fn write_repr(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("None"),
            Self::Bool(true) => out.push_str("True"),
            Self::Bool(false) => out.push_str("False"),
            Self::Int(n) => {
                let _ = write!(out, "{n}");
            }
            Self::Float(f) => out.push_str(&py_float(*f)),
            Self::Str(text) => out.push_str(&py_quote(text)),
            Self::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_repr(out);
                }
                out.push(']');
            }
            Self::Dict(entries) => {
                out.push('{');
                for (i, (key, value)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&py_quote(key));
                    out.push_str(": ");
                    value.write_repr(out);
                }
                out.push('}');
            }
        }
    }

    /// LangChain's `stringify_dict`: `key: value` lines, nested objects on
    /// the following lines, list items one per line.
    pub(crate) fn stringify_dict(entries: &[(String, PyJson)]) -> String {
        let mut text = String::new();
        for (key, value) in entries {
            text.push_str(key);
            text.push_str(": ");
            text.push_str(&value.stringify_value());
            text.push('\n');
        }
        text
    }

    /// LangChain's `stringify_value`.
    fn stringify_value(&self) -> String {
        match self {
            Self::Str(text) => text.clone(),
            Self::Dict(entries) => format!("\n{}", Self::stringify_dict(entries)),
            Self::List(items) => {
                items.iter().map(Self::stringify_value).collect::<Vec<_>>().join("\n")
            }
            other => other.py_repr(),
        }
    }
}

/// Python's `repr` of a float: the shortest text that reads back, with
/// `.0` on whole numbers and an exponent below `1e-4` and from `1e16`.
pub(crate) fn py_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let magnitude = value.abs();
    if !(1e-4..1e16).contains(&magnitude) {
        let text = format!("{value:e}");
        if let Some((mantissa, exponent)) = text.split_once('e')
            && let Ok(exponent) = exponent.parse::<i32>()
        {
            let sign = if exponent < 0 { '-' } else { '+' };
            return format!("{mantissa}e{sign}{:02}", exponent.unsigned_abs());
        }
        return text;
    }
    let text = format!("{value}");
    if text.contains('.') { text } else { format!("{text}.0") }
}

/// Python's `repr` of a string: single quotes unless the text has some and
/// no double quotes, with control characters escaped.
pub(crate) fn py_quote(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(text.len() + 2);
    out.push(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

impl<'de> Deserialize<'de> for PyJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(PyJsonVisitor)
    }
}

struct PyJsonVisitor;

impl<'de> Visitor<'de> for PyJsonVisitor {
    type Value = PyJson;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, value: bool) -> Result<PyJson, E> {
        Ok(PyJson::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<PyJson, E> {
        Ok(PyJson::Int(i128::from(value)))
    }

    fn visit_u64<E>(self, value: u64) -> Result<PyJson, E> {
        Ok(PyJson::Int(i128::from(value)))
    }

    fn visit_f64<E>(self, value: f64) -> Result<PyJson, E> {
        Ok(PyJson::Float(value))
    }

    fn visit_str<E>(self, value: &str) -> Result<PyJson, E> {
        Ok(PyJson::Str(value.to_owned()))
    }

    fn visit_string<E>(self, value: String) -> Result<PyJson, E> {
        Ok(PyJson::Str(value))
    }

    fn visit_unit<E>(self) -> Result<PyJson, E> {
        Ok(PyJson::Null)
    }

    fn visit_none<E>(self) -> Result<PyJson, E> {
        Ok(PyJson::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, deserializer: D) -> Result<PyJson, D::Error> {
        PyJson::deserialize(deserializer)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<PyJson, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(PyJson::List(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<PyJson, A::Error> {
        let mut entries: Vec<(String, PyJson)> = Vec::new();
        while let Some((key, value)) = map.next_entry::<String, PyJson>()? {
            // Like Python's `json`: a repeated key keeps its first place and
            // its last value.
            match entries.iter_mut().find(|(k, _)| *k == key) {
                Some(entry) => entry.1 = value,
                None => entries.push((key, value)),
            }
        }
        Ok(PyJson::Dict(entries))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn prints_like_python() {
        let value: PyJson =
            serde_json::from_str(r#"{"b": [1, 2.5, true, null], "a": "it's", "c": {"x": 1.0}}"#)
                .unwrap();
        assert_eq!(value.py_repr(), r#"{'b': [1, 2.5, True, None], 'a': "it's", 'c': {'x': 1.0}}"#);
        assert_eq!(py_float(50.0), "50.0");
        assert_eq!(py_float(1e16), "1e+16");
        assert_eq!(py_float(0.00001), "1e-05");
        assert_eq!(py_float(-2.5e-7), "-2.5e-07");
        assert_eq!(py_float(0.1 + 0.2), "0.30000000000000004");
        assert_eq!(py_quote("a'b\"c\n"), "'a\\'b\"c\\n'");
        let entries = value.as_dict().unwrap();
        assert_eq!(
            PyJson::stringify_dict(entries),
            "b: 1\n2.5\nTrue\nNone\na: it's\nc: \nx: 1.0\n\n"
        );
        let repeated: PyJson = serde_json::from_str(r#"{"a": 1, "b": 2, "a": 3}"#).unwrap();
        assert_eq!(repeated.py_repr(), "{'a': 3, 'b': 2}");
        assert!(!PyJson::Dict(Vec::new()).is_truthy());
    }
}
