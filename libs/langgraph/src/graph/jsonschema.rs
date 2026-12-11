//! JSON schemas of a graph's input, output, and context, Python's
//! `get_input_jsonschema`, `get_output_jsonschema`, and
//! `get_context_jsonschema`.
//!
//! Python builds them with pydantic from the state's class. Here they come
//! from the [`JsonSchema`] of the Rust types, rewritten the way pydantic
//! writes a schema: each property titled after its name
//! (`"agent_outcome"` → `"Agent Outcome"`), a nullable type as an `anyOf`
//! with `{"type": "null"}`, no `format` for numbers (Python's `int` and
//! `float` have none), and keys sorted except those of `properties`.

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use super::{Graph, State, StateGraph};

/// A schema generator for a type given to the builder.
pub(crate) type SchemaFn = fn() -> Value;

/// Schemas the builder was given, Python's `input_schema`,
/// `output_schema`, and `context_schema` classes.
#[derive(Clone, Copy, Default)]
pub(crate) struct Schemas {
    pub input: Option<SchemaFn>,
    pub output: Option<SchemaFn>,
    pub context: Option<SchemaFn>,
}

/// The schema of `T` as schemars generates it, without `$schema`.
fn generate<T: JsonSchema>() -> Value {
    let mut schema = schemars::schema_for!(T).to_value();
    if let Some(object) = schema.as_object_mut() {
        object.remove("$schema");
    }
    schema
}

impl<S: State> StateGraph<S> {
    /// [`input_schema`](Self::input_schema) for a type with a JSON schema,
    /// which [`Graph::get_input_jsonschema`] then returns, as Python's
    /// `StateGraph(State, input_schema=I)`.
    #[must_use]
    pub fn input_schema_json<I: DeserializeOwned + JsonSchema>(mut self) -> Self {
        self.schemas.input = Some(generate::<I>);
        self.input_schema::<I>()
    }

    /// [`output_schema`](Self::output_schema) for a type with a JSON
    /// schema, which [`Graph::get_output_jsonschema`] then returns, as
    /// Python's `StateGraph(State, output_schema=O)`.
    #[must_use]
    pub fn output_schema_json<O: DeserializeOwned + JsonSchema>(mut self) -> Self {
        self.schemas.output = Some(generate::<O>);
        self.output_schema::<O>()
    }

    /// The type of the run context nodes read, Python's
    /// `StateGraph(State, context_schema=C)`; only for
    /// [`Graph::get_context_jsonschema`]: the context itself is given with
    /// the run's config.
    #[must_use]
    pub fn context_schema<C: JsonSchema>(mut self) -> Self {
        self.schemas.context = Some(generate::<C>);
        self
    }
}

impl<S: State> Graph<S> {
    /// Python's `get_name(suffix)`: the graph's name with the suffix,
    /// title-cased after a capital and joined with `_` otherwise.
    pub fn get_name(&self, suffix: Option<&str>) -> String {
        let name = &self.0.name;
        match suffix {
            None => name.clone(),
            Some(suffix) if name.chars().next().is_some_and(char::is_uppercase) => {
                format!("{name}{}", python_title(suffix))
            }
            Some(suffix) => format!("{name}_{}", suffix.to_lowercase()),
        }
    }

    /// The JSON schema of the graph's input, Python's
    /// `get_input_jsonschema()`: that of the type given to
    /// [`StateGraph::input_schema_json`], else of the state.
    pub fn get_input_jsonschema(&self) -> Value
    where
        S: JsonSchema,
    {
        self.schema_of(self.0.schemas.input, "Input")
    }

    /// The JSON schema of the graph's output, Python's
    /// `get_output_jsonschema()`: that of the type given to
    /// [`StateGraph::output_schema_json`], else of the state.
    pub fn get_output_jsonschema(&self) -> Value
    where
        S: JsonSchema,
    {
        self.schema_of(self.0.schemas.output, "Output")
    }

    /// The JSON schema of the run context, Python's
    /// `get_context_jsonschema()`: `None` unless the builder was given one
    /// with [`StateGraph::context_schema`].
    pub fn get_context_jsonschema(&self) -> Option<Value> {
        self.0.schemas.context.map(|schema| pydantic(schema()))
    }

    fn schema_of(&self, given: Option<SchemaFn>, suffix: &str) -> Value
    where
        S: JsonSchema,
    {
        let schema = given.map_or_else(generate::<S>, |schema| schema());
        if is_object(&schema) {
            return pydantic(schema);
        }
        // Python's state of one channel, `__root__`, is described by
        // `create_model(name, root=(type, None))`.
        let mut field = schema;
        let defs = field.as_object_mut().and_then(|object| {
            object.remove("title");
            object.remove("description");
            object.remove("$defs")
        });
        let mut field = match field {
            Value::Object(object) => object,
            Value::Bool(_) => Map::new(),
            other => {
                let mut object = Map::new();
                object.insert("const".into(), other);
                object
            }
        };
        field.insert("default".into(), Value::Null);
        let mut properties = Map::new();
        properties.insert("root".into(), Value::Object(field));
        let mut model = Map::new();
        if let Some(defs) = defs {
            model.insert("$defs".into(), defs);
        }
        model.insert("properties".into(), Value::Object(properties));
        model.insert("title".into(), self.get_name(Some(suffix)).into());
        model.insert("type".into(), "object".into());
        pydantic(Value::Object(model))
    }
}

/// The schema of `T` as Python describes a single-channel input or output
/// (an entrypoint's): pydantic's `RootModel` named `title`. A struct is
/// referenced from `$defs`; anything else is titled itself.
pub(crate) fn root_model<T: JsonSchema>(title: &str) -> Value {
    let mut schema = generate::<T>();
    let Value::Object(object) = &mut schema else { return schema };
    let mut defs = match object.remove("$defs") {
        Some(Value::Object(defs)) => defs,
        _ => Map::new(),
    };
    let named = object.get("title").and_then(Value::as_str).map(str::to_owned);
    let mut out = Map::new();
    match named {
        Some(name) if is_object(&Value::Object(object.clone())) => {
            defs.insert(name.clone(), Value::Object(std::mem::take(object)));
            out.insert("$ref".into(), format!("#/$defs/{name}").into());
        }
        _ => {
            object.remove("title");
            out.extend(std::mem::take(object));
        }
    }
    if !defs.is_empty() {
        out.insert("$defs".into(), Value::Object(defs));
    }
    out.insert("title".into(), title.into());
    pydantic(Value::Object(out))
}

fn is_object(schema: &Value) -> bool {
    schema.get("type").and_then(Value::as_str) == Some("object")
        && schema.get("properties").is_some()
}

/// Python's `str.title()`: each run of letters starts upper case and goes
/// on lower case.
fn python_title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut previous_cased = false;
    for c in text.chars() {
        let cased = c.is_uppercase() || c.is_lowercase();
        if cased && !previous_cased {
            out.extend(c.to_uppercase());
        } else if cased {
            out.extend(c.to_lowercase());
        } else {
            out.push(c);
        }
        previous_cased = cased;
    }
    out
}

/// pydantic's default title of a field.
fn field_title(name: &str) -> String {
    python_title(name).replace('_', " ").trim().to_owned()
}

/// A schemars schema written as pydantic writes it.
fn pydantic(mut schema: Value) -> Value {
    rewrite(&mut schema);
    sort(schema, None)
}

/// Titles, nullable types, and number formats.
fn rewrite(schema: &mut Value) {
    let Value::Object(object) = schema else { return };
    // `Option<T>`: `{"type": [T, "null"], ...}`.
    if let Some(Value::Array(kinds)) = object.get("type").cloned()
        && kinds.len() > 1
    {
        let mut branch = std::mem::take(object);
        let mut outer = Map::new();
        for key in ["title", "description", "default"] {
            if let Some(value) = branch.remove(key) {
                outer.insert(key.into(), value);
            }
        }
        branch.remove("type");
        let mut any_of = Vec::new();
        for kind in kinds {
            if kind == "null" {
                let mut null = Map::new();
                null.insert("type".into(), kind);
                any_of.push(Value::Object(null));
            } else {
                let mut typed = branch.clone();
                typed.insert("type".into(), kind);
                any_of.push(Value::Object(typed));
            }
        }
        outer.insert("anyOf".into(), Value::Array(any_of));
        *object = outer;
    }
    if let Some(Value::String(kind)) = object.get("type")
        && (kind == "integer" || kind == "number")
    {
        object.remove("format");
    }
    if let Some(Value::Object(properties)) = object.get_mut("properties") {
        for (name, property) in properties.iter_mut() {
            if let Value::Bool(true) = property {
                *property = Value::Object(Map::new());
            }
            if let Value::Object(fields) = property
                && !fields.contains_key("$ref")
                && !fields.contains_key("title")
            {
                fields.insert("title".into(), field_title(name).into());
            }
        }
    }
    for (key, value) in object.iter_mut() {
        match key.as_str() {
            "default" | "const" | "enum" | "examples" => {}
            "properties" | "$defs" | "definitions" | "patternProperties" => {
                if let Value::Object(children) = value {
                    children.values_mut().for_each(rewrite);
                }
            }
            _ => match value {
                Value::Array(items) => items.iter_mut().for_each(rewrite),
                Value::Object(_) => rewrite(value),
                _ => {}
            },
        }
    }
}

/// pydantic's `GenerateJsonSchema.sort`: keys sorted, except those of
/// `properties` and `default` values.
fn sort(value: Value, parent: Option<&str>) -> Value {
    match value {
        Value::Object(object) => {
            let mut entries: Vec<(String, Value)> = object.into_iter().collect();
            if !matches!(parent, Some("properties" | "default")) {
                entries.sort_by(|a, b| a.0.cmp(&b.0));
            }
            let mut out = Map::new();
            for (key, value) in entries {
                let value = sort(value, Some(&key));
                out.insert(key, value);
            }
            Value::Object(out)
        }
        Value::Array(items) => {
            Value::Array(items.into_iter().map(|item| sort(item, parent)).collect())
        }
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn titles_like_python() {
        assert_eq!(field_title("agent_outcome"), "Agent Outcome");
        assert_eq!(field_title("val0a"), "Val0A");
        assert_eq!(field_title("_private"), "Private");
        assert_eq!(python_title("input"), "Input");
    }
}
