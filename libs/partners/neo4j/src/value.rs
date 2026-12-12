//! Values of the Query API, turned into the plain data that the Python
//! driver's `Record.data()` returns, and Python's `repr` of such data, which
//! LangChain puts in prompts.

use std::fmt::Write as _;

use serde_json::{Map, Number, Value};

/// Converts one value of the typed JSON format
/// (`application/vnd.neo4j.query`) into plain JSON, as `Record.data()` of
/// the Python driver does:
///
/// - a node becomes the map of its properties;
/// - a relationship becomes `[{start properties}, type, {end properties}]`;
///   the Query API does not send the properties of the end nodes, so they
///   are empty maps here;
/// - a path becomes `[node, type, node, type, node, …]`;
/// - integers and floats become numbers (NaN and infinities become the
///   `{"$python_float": ...}` object of
///   [`float_value`](langchain_core::utils::python::float_value));
/// - temporal values, durations, points and byte arrays become their text.
pub(crate) fn from_typed(value: &Value) -> Value {
    let Some(object) = value.as_object() else {
        // Not typed JSON: kept as it is.
        return value.clone();
    };
    let (Some(kind), Some(inner)) =
        (object.get("$type").and_then(Value::as_str), object.get("_value"))
    else {
        return value.clone();
    };
    match kind {
        "Null" => Value::Null,
        "Boolean" | "String" => inner.clone(),
        "Integer" => match inner {
            Value::String(text) => {
                text.parse::<i64>().map(Value::from).unwrap_or_else(|_| inner.clone())
            }
            other => other.clone(),
        },
        "Float" => match inner {
            Value::String(text) => match text.parse::<f64>() {
                Ok(number) => langchain_core::utils::python::float_value(number),
                Err(_) => inner.clone(),
            },
            other => other.clone(),
        },
        "List" => Value::Array(inner.as_array().into_iter().flatten().map(from_typed).collect()),
        "Map" => Value::Object(map_from_typed(inner)),
        "Node" => Value::Object(properties(inner)),
        "Relationship" => Value::Array(vec![
            Value::Object(Map::new()),
            inner.get("_type").cloned().unwrap_or(Value::Null),
            Value::Object(Map::new()),
        ]),
        "Path" => Value::Array(
            inner
                .as_array()
                .into_iter()
                .flatten()
                .map(|element| match element.get("$type").and_then(Value::as_str) {
                    Some("Relationship") => {
                        element.pointer("/_value/_type").cloned().unwrap_or(Value::Null)
                    }
                    _ => from_typed(element),
                })
                .collect(),
        ),
        // Date, Time, LocalTime, DateTime, OffsetDateTime, ZonedDateTime,
        // LocalDateTime, Duration, Point, Base64 and future types.
        _ => inner.clone(),
    }
}

fn map_from_typed(value: &Value) -> Map<String, Value> {
    value
        .as_object()
        .into_iter()
        .flatten()
        .map(|(key, value)| (key.clone(), from_typed(value)))
        .collect()
}

fn properties(node: &Value) -> Map<String, Value> {
    node.get("_properties").map(map_from_typed).unwrap_or_default()
}

/// Python's `repr` of plain data: `{'a': 1, 'b': [True, None, 'x']}`.
/// Integers print without a fraction and floats with one (`1.0`), as in
/// Python.
pub fn py_repr(value: &Value) -> String {
    let mut out = String::new();
    write_repr(&mut out, value);
    out
}

/// Python's `repr` of a list of rows, keeping the order of `fields` (the
/// order of the columns, as Python's dictionaries do).
pub(crate) fn py_repr_rows(fields: &[String], rows: &[Map<String, Value>]) -> String {
    let mut out = String::from("[");
    for (i, row) in rows.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('{');
        let mut first = true;
        let ordered = fields.iter().filter_map(|f| row.get(f).map(|v| (f.as_str(), v)));
        let rest = row.iter().filter(|(k, _)| !fields.contains(k)).map(|(k, v)| (k.as_str(), v));
        for (key, value) in ordered.chain(rest) {
            if !first {
                out.push_str(", ");
            }
            first = false;
            write_str_repr(&mut out, key);
            out.push_str(": ");
            write_repr(&mut out, value);
        }
        out.push('}');
    }
    out.push(']');
    out
}

fn write_repr(out: &mut String, value: &Value) {
    if let Some(float) = langchain_core::utils::python::non_finite_float(value) {
        out.push_str(&langchain_core::utils::python::repr_float(float));
        return;
    }
    match value {
        Value::Null => out.push_str("None"),
        Value::Bool(true) => out.push_str("True"),
        Value::Bool(false) => out.push_str("False"),
        Value::Number(number) => write_number(out, number),
        Value::String(text) => write_str_repr(out, text),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_repr(out, item);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str_repr(out, key);
                out.push_str(": ");
                write_repr(out, item);
            }
            out.push('}');
        }
    }
}

fn write_number(out: &mut String, number: &Number) {
    if number.is_f64() {
        let float = number.as_f64().unwrap_or_default();
        if float.is_finite() && float.fract() == 0.0 && float.abs() < 1e16 {
            let _ = write!(out, "{float:.1}");
        } else if float.is_finite() && float != 0.0 && !(1e-4..1e16).contains(&float.abs()) {
            out.push_str(&python_exponent(float));
        } else {
            let _ = write!(out, "{float}");
        }
    } else {
        let _ = write!(out, "{number}");
    }
}

/// Python's scientific notation: `1e-05`, `1.5e+20`.
fn python_exponent(float: f64) -> String {
    let text = format!("{float:e}");
    match text.split_once('e') {
        Some((mantissa, exponent)) => {
            let (sign, digits) = match exponent.strip_prefix('-') {
                Some(digits) => ('-', digits),
                None => ('+', exponent),
            };
            format!("{mantissa}e{sign}{digits:0>2}")
        }
        None => text,
    }
}

/// Python's `repr` of a string: single quotes unless the text holds a single
/// quote and no double quote.
fn write_str_repr(out: &mut String, text: &str) {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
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
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push(quote);
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn decodes_typed_json() {
        let typed = json!({"$type": "Map", "_value": {
            "n": {"$type": "Node", "_value": {"_element_id": "4:x:1", "_labels": ["Person"],
                "_properties": {"name": {"$type": "String", "_value": "Ada"},
                                "age": {"$type": "Integer", "_value": "36"}}}},
            "f": {"$type": "Float", "_value": "1.5"},
            "nan": {"$type": "Float", "_value": "NaN"},
            "l": {"$type": "List", "_value": [{"$type": "Null", "_value": null},
                                               {"$type": "Boolean", "_value": true}]},
            "d": {"$type": "Date", "_value": "2024-01-02"},
            "r": {"$type": "Relationship", "_value": {"_type": "KNOWS", "_properties": {}}}
        }});
        assert_eq!(
            from_typed(&typed),
            json!({"n": {"name": "Ada", "age": 36}, "f": 1.5,
                   "nan": {"$python_float": "NaN"}, "l": [null, true],
                   "d": "2024-01-02", "r": [{}, "KNOWS", {}]})
        );
    }

    #[test]
    fn prints_like_python() {
        let value = json!({"a": [1, 2.0, 0.5, null, true, false], "b": "it's", "c": "x'\"y\n"});
        assert_eq!(
            py_repr(&value),
            r#"{'a': [1, 2.0, 0.5, None, True, False], 'b': "it's", 'c': 'x\'"y\n'}"#
        );
        assert_eq!(py_repr(&json!(0.00001)), "1e-05");
        let rows = vec![json!({"b": 1, "a": "x"}).as_object().cloned().unwrap_or_default()];
        assert_eq!(py_repr_rows(&["b".into(), "a".into()], &rows), "[{'b': 1, 'a': 'x'}]");
    }
}
