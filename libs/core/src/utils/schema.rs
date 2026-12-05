//! JSON Schema generation for tools and structured output.

use schemars::JsonSchema;
use serde_json::{Map, Value};

use crate::{Error, Result};

/// Schema of `T` as generated, without the `$schema` marker.
pub(crate) fn plain_schema<T: JsonSchema>() -> Value {
    let mut schema = schemars::schema_for!(T).to_value();
    if let Some(object) = schema.as_object_mut() {
        object.remove("$schema");
    }
    schema
}

/// A named schema that constrains the model's final answer.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputSchema {
    /// Short name, letters, digits, `_` and `-`.
    pub name: String,
    /// JSON Schema in the strict subset providers accept.
    pub schema: Value,
}

impl OutputSchema {
    /// Derives a strict schema from a Rust type.
    ///
    /// Every object is closed and every property required (an `Option` stays
    /// nullable). Value constraints that providers reject are dropped; the
    /// reply is still checked when it is deserialized into `T`.
    pub fn of<T: JsonSchema>(name: impl Into<String>) -> Result<Self> {
        let mut schema = plain_schema::<T>();
        if schema.get("type").and_then(Value::as_str) != Some("object") {
            return Err(Error::InvalidInput(
                "structured output needs a struct with named fields at the top level".into(),
            ));
        }
        make_strict(&mut schema)?;
        Ok(Self { name: name.into(), schema })
    }
}

const UNSUPPORTED: &[&str] = &[
    "default",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "uniqueItems",
    "pattern",
];

fn make_strict(schema: &mut Value) -> Result<()> {
    let Some(object) = schema.as_object_mut() else { return Ok(()) };
    for key in UNSUPPORTED {
        object.remove(*key);
    }
    if let Some(one_of) = object.remove("oneOf") {
        object.insert("anyOf".into(), one_of);
    }

    let is_object = match object.get("type") {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds.iter().any(|k| k == "object"),
        _ => object.contains_key("properties"),
    };
    if is_object {
        if object.get("additionalProperties").is_some_and(|v| v != &Value::Bool(false)) {
            return Err(Error::InvalidInput(
                "maps and flattened fields cannot be used in structured output; \
                 use a list of key/value structs"
                    .into(),
            ));
        }
        let properties = object
            .entry("properties")
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object()
            .map(|p| p.keys().cloned().map(Value::String).collect::<Vec<_>>())
            .unwrap_or_default();
        object.insert("required".into(), Value::Array(properties));
        object.insert("additionalProperties".into(), Value::Bool(false));
    }

    for key in ["properties", "$defs"] {
        if let Some(Value::Object(children)) = object.get_mut(key) {
            children.values_mut().try_for_each(make_strict)?;
        }
    }
    for key in ["anyOf", "allOf", "prefixItems"] {
        if let Some(Value::Array(children)) = object.get_mut(key) {
            children.iter_mut().try_for_each(make_strict)?;
        }
    }
    if let Some(items) = object.get_mut("items") {
        make_strict(items)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[derive(JsonSchema)]
    #[allow(dead_code)]
    struct Inner {
        // A property that shares its name with a removed keyword.
        format: String,
    }

    #[derive(JsonSchema)]
    #[allow(dead_code)]
    struct Outer {
        count: u32,
        note: Option<String>,
        inner: Vec<Inner>,
    }

    #[derive(JsonSchema)]
    #[allow(dead_code)]
    struct WithMap {
        map: HashMap<String, String>,
    }

    #[test]
    fn closes_objects_and_requires_everything() {
        let schema = OutputSchema::of::<Outer>("outer").unwrap().schema;
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["required"].as_array().unwrap().len(), 3);
        assert!(schema["properties"]["count"].get("minimum").is_none());
        let inner = &schema["$defs"]["Inner"];
        assert_eq!(inner["additionalProperties"], false);
        assert_eq!(inner["properties"]["format"]["type"], "string");
    }

    #[test]
    fn rejects_shapes_that_cannot_be_strict() {
        assert!(OutputSchema::of::<WithMap>("m").is_err());
        assert!(OutputSchema::of::<Vec<String>>("v").is_err());
    }
}
