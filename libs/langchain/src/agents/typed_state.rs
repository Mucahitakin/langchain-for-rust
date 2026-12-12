//! Typed extra state, LangChain's `stateSchema`.
//!
//! The fields of a declared type live as top-level entries of
//! [`AgentState::data`](super::AgentState::data), so typed and untyped code see
//! the same values.

use std::collections::BTreeMap;

use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

/// Entries of [`AgentState::data`](super::AgentState::data) that the agent and
/// its built-in parts use themselves; a [`StateSchema`] cannot declare them.
pub const RESERVED_STATE_KEYS: &[&str] = &[
    "messages",
    "jump_to",
    super::structured::RESPONSE_KEY,
    super::multi_agent::KEY,
    super::middleware::MODEL_ROUTE_KEY,
    super::state::PROGRESS_KEY,
];

/// How deeply references to definitions are inlined; deeper ones, which only
/// recursive types reach, are kept as references.
const MAX_INLINE_DEPTH: usize = 16;

/// Fields an agent or middleware keeps in the state, with their JSON Schemas.
///
/// Made from a Rust type with [`of`](Self::of) or from a JSON Schema with
/// [`from_json_schema`](Self::from_json_schema). References to definitions are
/// inlined, so every field schema stands alone.
///
/// A field can be left out of the agent's input or output, Python's
/// `OmitFromInput`, `OmitFromOutput`, and `PrivateStateAttr` annotations: see
/// [`private`](Self::private), [`omit_from_input`](Self::omit_from_input), and
/// [`omit_from_output`](Self::omit_from_output).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StateSchema {
    fields: BTreeMap<String, Value>,
    /// Fields left out of the input or output.
    omitted: BTreeMap<String, Omit>,
    /// Fields that are never saved, Python's `UntrackedValue`.
    untracked: std::collections::BTreeSet<String>,
}

/// Where a state field is left out, Python's `OmitFromSchema(input, output)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Omit {
    /// Not taken from the input of a run.
    pub input: bool,
    /// Not part of the output of a run.
    pub output: bool,
}

impl StateSchema {
    /// The fields of a struct with named fields.
    pub fn of<S: JsonSchema>() -> Result<Self> {
        Self::from_json_schema(schemars::schema_for!(S).to_value())
            .map_err(|e| Error::Config(format!("{}: {e}", std::any::type_name::<S>())))
    }

    /// The properties of an object schema. `$ref`s to its `$defs` or
    /// `definitions` are inlined.
    pub fn from_json_schema(schema: Value) -> Result<Self> {
        let properties = schema.get("properties").and_then(Value::as_object);
        let Some(properties) = properties.filter(|_| object_typed(&schema)) else {
            return Err(Error::Config("a state schema must be an object with named fields".into()));
        };
        let empty = Map::new();
        let defs = ["$defs", "definitions"]
            .iter()
            .find_map(|key| schema.get(*key).and_then(Value::as_object))
            .unwrap_or(&empty);
        let fields =
            properties.iter().map(|(name, field)| (name.clone(), inline(field, defs, 0))).collect();
        Ok(Self { fields, ..Self::default() })
    }

    /// Keeps a field private, Python's `PrivateStateAttr`: a run's input
    /// cannot set it and its output does not show it, so only the agent's
    /// steps see it. Fails at [`build`](super::AgentBuilder::build) if the
    /// schema has no such field.
    #[must_use]
    pub fn private(self, field: &str) -> Self {
        self.omit(field, Omit { input: true, output: true })
    }

    /// Leaves a field out of a run's input, Python's `OmitFromInput`: values
    /// for it in the input are ignored.
    #[must_use]
    pub fn omit_from_input(self, field: &str) -> Self {
        self.omit(field, Omit { input: true, output: false })
    }

    /// Leaves a field out of a run's output, Python's `OmitFromOutput`: the
    /// state of an [`AgentOutcome`](super::AgentOutcome) and the state events
    /// of the agent's streams do not show it.
    #[must_use]
    pub fn omit_from_output(self, field: &str) -> Self {
        self.omit(field, Omit { input: false, output: true })
    }

    /// Never saves a field, Python's `Annotated[T, UntrackedValue]`: its
    /// channel keeps the last value written during a run, but checkpoints
    /// leave it out, so it is empty again whenever a run loads one (with
    /// the next input on a thread, or after an interrupt). Fails at
    /// [`build`](super::AgentBuilder::build) if the schema has no such
    /// field.
    #[must_use]
    pub fn untracked(mut self, field: &str) -> Self {
        self.untracked.insert(field.to_owned());
        self
    }

    /// Whether a field is never saved; see [`untracked`](Self::untracked).
    pub fn is_untracked(&self, field: &str) -> bool {
        self.untracked.contains(field)
    }

    fn omit(mut self, field: &str, omit: Omit) -> Self {
        let entry = self.omitted.entry(field.to_owned()).or_default();
        entry.input |= omit.input;
        entry.output |= omit.output;
        self
    }

    /// Where a field is left out; the default for fields that are not.
    pub fn omitted(&self, field: &str) -> Omit {
        self.omitted.get(field).copied().unwrap_or_default()
    }

    /// Fields left out of the input of a run.
    pub fn omitted_from_input(&self) -> impl Iterator<Item = &str> {
        self.omitted.iter().filter(|(_, omit)| omit.input).map(|(field, _)| field.as_str())
    }

    /// Fields left out of the output of a run.
    pub fn omitted_from_output(&self) -> impl Iterator<Item = &str> {
        self.omitted.iter().filter(|(_, omit)| omit.output).map(|(field, _)| field.as_str())
    }

    /// Fails for a field marked as omitted that the schema does not have.
    fn check_omitted(&self, owner: &str) -> Result<()> {
        if let Some(field) = self.untracked.iter().find(|field| !self.fields.contains_key(*field)) {
            return Err(Error::Config(format!(
                "{owner} marks the state field `{field}` as untracked, but declares no such field"
            )));
        }
        match self.omitted.keys().find(|field| !self.fields.contains_key(*field)) {
            Some(field) => Err(Error::Config(format!(
                "{owner} marks the state field `{field}` as omitted, but declares no such field"
            ))),
            None => Ok(()),
        }
    }

    /// Names of the fields.
    pub fn fields(&self) -> impl Iterator<Item = &str> {
        self.fields.keys().map(String::as_str)
    }

    /// Schema of one field.
    pub fn field(&self, name: &str) -> Option<&Value> {
        self.fields.get(name)
    }

    /// Whether there are no fields.
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Adds the fields of `other`, declared by `owner`, checking that none is
    /// reserved and that a field both declare has the same schema, apart from
    /// descriptions, titles, defaults, and examples.
    pub(crate) fn merge(
        &mut self,
        other: &Self,
        owner: &str,
        owners: &mut BTreeMap<String, String>,
    ) -> Result<()> {
        other.check_omitted(owner)?;
        for (name, schema) in &other.fields {
            if RESERVED_STATE_KEYS.contains(&name.as_str()) {
                return Err(Error::Config(format!(
                    "{owner} declares the state field `{name}`, which is reserved"
                )));
            }
            match self.fields.get(name) {
                Some(old) if normalized(old) != normalized(schema) => {
                    let first = owners.get(name).map_or("another part", String::as_str);
                    return Err(Error::Config(format!(
                        "the state field `{name}` is declared by {first} and by {owner} with \
                         different schemas"
                    )));
                }
                // As in Python's `_resolve_schema`, a field is left out only
                // if every declaration of it leaves it out.
                Some(_) => {
                    let mine = self.omitted(name);
                    let theirs = other.omitted(name);
                    let both = Omit {
                        input: mine.input && theirs.input,
                        output: mine.output && theirs.output,
                    };
                    self.omitted.remove(name);
                    if both != Omit::default() {
                        self.omitted.insert(name.clone(), both);
                    }
                }
                None => {
                    self.fields.insert(name.clone(), schema.clone());
                    owners.insert(name.clone(), owner.to_owned());
                    if other.untracked.contains(name) {
                        self.untracked.insert(name.clone());
                    }
                    if let Some(omit) = other.omitted.get(name) {
                        self.omitted.insert(name.clone(), *omit);
                    }
                }
            }
        }
        Ok(())
    }
}

fn object_typed(schema: &Value) -> bool {
    match schema.get("type") {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "object"),
        _ => true,
    }
}

fn inline(schema: &Value, defs: &Map<String, Value>, depth: usize) -> Value {
    match schema {
        Value::Object(object) => {
            let target = object.get("$ref").and_then(Value::as_str).and_then(|reference| {
                let name = reference
                    .strip_prefix("#/$defs/")
                    .or_else(|| reference.strip_prefix("#/definitions/"))?;
                defs.get(name)
            });
            if let Some(target) = target.filter(|_| depth < MAX_INLINE_DEPTH) {
                let mut resolved = inline(target, defs, depth + 1);
                // Keywords next to a `$ref` apply too.
                if let Value::Object(resolved) = &mut resolved {
                    for (key, value) in object.iter().filter(|(key, _)| *key != "$ref") {
                        resolved.insert(key.clone(), inline(value, defs, depth));
                    }
                }
                return resolved;
            }
            Value::Object(
                object
                    .iter()
                    .map(|(key, value)| (key.clone(), inline(value, defs, depth)))
                    .collect(),
            )
        }
        Value::Array(items) => {
            Value::Array(items.iter().map(|item| inline(item, defs, depth)).collect())
        }
        other => other.clone(),
    }
}

/// A schema without the keywords that do not change what is valid.
fn normalized(schema: &Value) -> Value {
    match schema {
        Value::Object(object) => Value::Object(
            object
                .iter()
                .filter(|(key, _)| {
                    !matches!(key.as_str(), "description" | "title" | "default" | "examples")
                })
                .map(|(key, value)| (key.clone(), normalized(value)))
                .collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(normalized).collect()),
        other => other.clone(),
    }
}

/// Reads a typed view of `data`: declared fields that are missing or `null`
/// take their value from `S::default()`.
pub(crate) fn read<S>(data: &BTreeMap<String, Value>) -> Result<S>
where
    S: DeserializeOwned + Serialize + JsonSchema + Default,
{
    let name = std::any::type_name::<S>();
    let Value::Object(defaults) = to_value(&S::default())? else {
        return Err(Error::InvalidInput(format!("{name} is not a struct with named fields")));
    };
    let mut keys: Vec<String> = defaults.keys().cloned().collect();
    if let Ok(schema) = StateSchema::of::<S>() {
        keys.extend(schema.fields.into_keys().filter(|key| !defaults.contains_key(key)));
    }
    let present: Vec<(&String, &Value)> = keys
        .iter()
        .filter_map(|key| data.get_key_value(key))
        .filter(|(_, value)| !value.is_null())
        .collect();
    let mut merged = defaults.clone();
    merged.extend(present.iter().map(|(key, value)| ((*key).clone(), (*value).clone())));
    match langchain_core::utils::python::from_value(Value::Object(merged)) {
        Ok(state) => Ok(state),
        Err(error) => {
            // Names the first field that does not fit on its own.
            let culprit = present.iter().find_map(|(key, value)| {
                let mut one = defaults.clone();
                one.insert((*key).clone(), (*value).clone());
                langchain_core::utils::python::from_value::<S>(Value::Object(one))
                    .err()
                    .map(|e| (key, e))
            });
            Err(Error::InvalidInput(match culprit {
                Some((key, e)) => format!("the state field `{key}` does not fit {name}: {e}"),
                None => format!("the state does not fit {name}: {error}"),
            }))
        }
    }
}

/// The fields of a typed state.
pub(crate) fn fields<S: Serialize>(state: &S) -> Result<Map<String, Value>> {
    match to_value(state)? {
        Value::Object(fields) => Ok(fields),
        _ => Err(Error::InvalidInput(format!(
            "{} is not a struct with named fields",
            std::any::type_name::<S>()
        ))),
    }
}

pub(crate) fn to_value(value: &impl Serialize) -> Result<Value> {
    langchain_core::utils::python::to_value(value).map_err(|e| Error::InvalidInput(e.to_string()))
}
