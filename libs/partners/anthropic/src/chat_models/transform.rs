//! The Anthropic SDK's `transform_schema`, which LangChain's
//! `_convert_to_anthropic_output_config_format` applies to the schema of
//! `output_config.format`.

use langchain_core::utils::python::repr_value;
use langchain_core::{Error, Result};
use serde_json::{Map, Value};

/// String formats the API takes; other formats go to the description.
const SUPPORTED_STRING_FORMATS: [&str; 10] =
    ["date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"];

/// `json_schema` as the API accepts it: only the keywords it supports, every
/// object closed (`additionalProperties: false`), and the other keywords
/// written into the description, so that the model might follow them.
pub(super) fn transform_schema(json_schema: &Value) -> Result<Value> {
    let mut json_schema = match json_schema {
        Value::Object(map) => map.clone(),
        other => return Err(Error::InvalidInput(format!("schema must be an object, got {other}"))),
    };
    let mut strict = Map::new();

    // `$defs` first, so that a root `$ref` keeps its definitions.
    if let Some(defs) = json_schema.shift_remove("$defs") {
        let mut strict_defs = Map::new();
        if let Value::Object(defs) = defs {
            for (name, schema) in &defs {
                strict_defs.insert(name.clone(), transform_schema(schema)?);
            }
        }
        strict.insert("$defs".into(), Value::Object(strict_defs));
    }

    if let Some(reference) = json_schema.shift_remove("$ref") {
        strict.insert("$ref".into(), reference);
        if let Some(description) = json_schema.shift_remove("description").filter(|d| !d.is_null())
        {
            strict.insert("description".into(), description);
        }
        return Ok(Value::Object(strict));
    }

    let mut type_ = json_schema.shift_remove("type").filter(|t| !t.is_null());
    let any_of = json_schema.shift_remove("anyOf");
    let one_of = json_schema.shift_remove("oneOf");
    let all_of = json_schema.shift_remove("allOf");

    if let Some(Value::Array(values)) = json_schema.get("enum")
        && !values.is_empty()
        && values.iter().all(is_primitive)
        && let Some(values) = json_schema.shift_remove("enum")
    {
        strict.insert("enum".into(), values);
    }
    if json_schema.get("const").is_some_and(is_primitive)
        && let Some(value) = json_schema.shift_remove("const")
    {
        strict.insert("const".into(), value);
    }
    let has_literals = strict.contains_key("enum") || strict.contains_key("const");
    if has_literals {
        type_ = None;
    }

    let variants = |list: &Vec<Value>| -> Result<Value> {
        Ok(Value::Array(list.iter().map(transform_schema).collect::<Result<_>>()?))
    };
    if let Some(Value::Array(list)) = &any_of {
        strict.insert("anyOf".into(), variants(list)?);
    } else if let Some(Value::Array(list)) = &one_of {
        strict.insert("anyOf".into(), variants(list)?);
    } else if let Some(Value::Array(list)) = &all_of {
        strict.insert("allOf".into(), variants(list)?);
    } else if !has_literals {
        let Some(type_) = &type_ else {
            return Err(Error::InvalidInput(
                "Schema must have a 'type', 'anyOf', 'oneOf', or 'allOf' field, or a 'const' or \
                 non-empty 'enum' of strings, numbers, booleans, or null."
                    .into(),
            ));
        };
        strict.insert("type".into(), type_.clone());
    }

    if let Some(description) = json_schema.shift_remove("description").filter(|d| !d.is_null()) {
        strict.insert("description".into(), description);
    }
    if let Some(title) = json_schema.shift_remove("title").filter(|t| !t.is_null()) {
        strict.insert("title".into(), title);
    }

    match type_.as_ref().and_then(Value::as_str) {
        Some("object") => {
            let mut properties = Map::new();
            if let Some(Value::Object(props)) = json_schema.shift_remove("properties") {
                for (key, schema) in &props {
                    properties.insert(key.clone(), transform_schema(schema)?);
                }
            }
            strict.insert("properties".into(), Value::Object(properties));
            json_schema.shift_remove("additionalProperties");
            strict.insert("additionalProperties".into(), Value::Bool(false));
            if let Some(required) = json_schema.shift_remove("required").filter(|r| !r.is_null()) {
                strict.insert("required".into(), required);
            }
        }
        Some("string") => {
            if let Some(format) = json_schema.shift_remove("format") {
                match format.as_str() {
                    Some(name) if SUPPORTED_STRING_FORMATS.contains(&name) => {
                        strict.insert("format".into(), format);
                    }
                    // Falsy formats are dropped, as in Python.
                    Some("") | None if is_falsy(&format) => {}
                    _ => {
                        json_schema.insert("format".into(), format);
                    }
                }
            }
        }
        Some("array") => {
            if let Some(items) = json_schema.shift_remove("items").filter(|i| !i.is_null()) {
                strict.insert("items".into(), transform_schema(&items)?);
            }
            if let Some(min_items) = json_schema.shift_remove("minItems").filter(|m| !m.is_null()) {
                if matches!(min_items.as_f64(), Some(n) if n == 0.0 || n == 1.0) {
                    strict.insert("minItems".into(), min_items);
                } else {
                    json_schema.insert("minItems".into(), min_items);
                }
            }
        }
        _ => {}
    }

    // In the schema's order, with a re-added `format` or `minItems` last,
    // as in Python (`shift_remove` keeps the order of the rest).
    if !json_schema.is_empty() {
        let extras = json_schema
            .iter()
            .map(|(key, value)| format!("{key}: {}", python_str(value)))
            .collect::<Vec<_>>()
            .join(", ");
        let description = match strict.get("description").and_then(Value::as_str) {
            Some(description) => format!("{description}\n\n{{{extras}}}"),
            None => format!("{{{extras}}}"),
        };
        strict.insert("description".into(), Value::String(description));
    }
    Ok(Value::Object(strict))
}

/// Python's `is_primitive`: `None`, a string, a number or a boolean.
fn is_primitive(value: &Value) -> bool {
    !matches!(value, Value::Array(_) | Value::Object(_))
}

/// Python's truthiness, for the values a schema keyword can hold.
fn is_falsy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// Python's `str()` of a decoded JSON value: strings as they are, the rest
/// as `repr()`.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => repr_value(other),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::transform_schema;

    #[test]
    fn closes_objects_and_moves_unsupported_keywords_to_the_description() {
        let schema = json!({
            "title": "Answer",
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": 1, "maximum": 10, "description": "A number"},
                "s": {"type": "string", "format": "email"},
                "u": {"type": "string", "format": "phone"},
                "l": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "e": {"enum": ["a", "b"], "type": "string"},
            },
            "required": ["n"],
            "additionalProperties": true,
        });
        let out = transform_schema(&schema).unwrap();
        assert_eq!(out["additionalProperties"], false);
        assert_eq!(out["title"], "Answer");
        assert_eq!(out["required"], json!(["n"]));
        let props = &out["properties"];
        assert_eq!(props["n"]["description"], "A number\n\n{minimum: 1, maximum: 10}");
        assert_eq!(props["s"]["format"], "email");
        assert_eq!(props["u"], json!({"type": "string", "description": "{format: phone}"}));
        assert_eq!(props["l"]["description"], "{minItems: 2}");
        assert_eq!(props["e"], json!({"enum": ["a", "b"]}));
    }

    #[test]
    fn leftover_keywords_keep_python_order() {
        // `format` is put back after the other leftovers, as Python re-adds
        // it to the end of the dict.
        let schema = json!({"type": "string", "format": "phone", "pattern": "^a", "maxLength": 3});
        let out = transform_schema(&schema).unwrap();
        assert_eq!(out["description"], "{pattern: ^a, maxLength: 3, format: phone}");
    }

    #[test]
    fn keeps_definitions_of_a_root_reference_and_requires_a_type() {
        let schema = json!({"$ref": "#/$defs/X", "$defs": {"X": {"type": "object"}}});
        let out = transform_schema(&schema).unwrap();
        assert_eq!(out["$ref"], "#/$defs/X");
        assert_eq!(out["$defs"]["X"]["additionalProperties"], false);
        let oneof = transform_schema(&json!({"oneOf": [{"type": "null"}]})).unwrap();
        assert_eq!(oneof, json!({"anyOf": [{"type": "null"}]}));
        let error = transform_schema(&json!({"description": "x"})).unwrap_err();
        assert!(error.to_string().contains("Schema must have a 'type'"));
    }
}
