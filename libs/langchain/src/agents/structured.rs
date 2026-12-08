//! Structured final answers: by the provider or through a tool call.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::Arc;

use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::{ChatModel, Error, Result, ToolCall, ToolMessage};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

/// Key of [`AgentState::data`](super::AgentState::data) holding the structured
/// answer as `{"name": schema name, "value": answer}`.
pub(crate) const RESPONSE_KEY: &str = "structured_response";
/// Key of [`AgentState::data`](super::AgentState::data) counting failed
/// structured answers in the current run.
pub(crate) const RETRIES_KEY: &str = "structured_output_retries";

type Check = Arc<dyn Fn(&Value) -> std::result::Result<(), String> + Send + Sync>;
type Handler = Arc<dyn Fn(&StructuredOutputError) -> Result<String> + Send + Sync>;

/// A schema the final answer may follow, with an optional check of the answer.
#[derive(Clone)]
pub struct ResponseSchema {
    /// Name and JSON Schema. With [`ToolStrategy`] the name is the tool's.
    pub schema: OutputSchema,
    /// Tool description shown to the model by [`ToolStrategy`].
    pub description: Option<String>,
    check: Option<Check>,
}

impl fmt::Debug for ResponseSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponseSchema")
            .field("schema", &self.schema)
            .field("description", &self.description)
            .field("typed", &self.check.is_some())
            .finish()
    }
}

impl ResponseSchema {
    /// Derives the schema from a Rust type; answers are also checked by
    /// deserializing them into `T`, which catches what the schema cannot say.
    pub fn of<T: JsonSchema + DeserializeOwned + 'static>(name: impl Into<String>) -> Result<Self> {
        let check: Check =
            Arc::new(|value: &Value| T::deserialize(value).map(drop).map_err(|e| e.to_string()));
        Ok(Self { schema: OutputSchema::of::<T>(name)?, description: None, check: Some(check) })
    }

    /// Sets the description of the tool offered by [`ToolStrategy`].
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }

    /// Checks an answer against the JSON Schema and, for [`of`](Self::of),
    /// the Rust type. The error describes the first problem.
    pub fn validate(&self, value: &Value) -> std::result::Result<(), String> {
        check(&self.schema.schema, &self.schema.schema, value, "arguments", 0)?;
        match &self.check {
            Some(check) => check(value),
            None => Ok(()),
        }
    }

    fn definition(&self) -> ToolDefinition {
        let name = &self.schema.name;
        ToolDefinition {
            name: name.clone(),
            description: self.description.clone().unwrap_or_else(|| {
                format!(
                    "Gives the final answer in the `{name}` format. Call it exactly once, \
                     when you are done, instead of answering in text."
                )
            }),
            parameters: self.schema.schema.clone(),
        }
    }
}

impl From<OutputSchema> for ResponseSchema {
    fn from(schema: OutputSchema) -> Self {
        Self { schema, description: None, check: None }
    }
}

/// Why a structured answer given through a tool call was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructuredOutputError {
    /// One reply called several structured-answer tools.
    Multiple {
        /// Names of the tools called, in order.
        names: Vec<String>,
    },
    /// The arguments do not follow the schema.
    Invalid {
        /// Name of the schema.
        name: String,
        /// What is wrong.
        error: String,
    },
}

impl fmt::Display for StructuredOutputError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Multiple { names } => write!(
                f,
                "Error: Model incorrectly returned multiple structured responses ({}) when only \
                 1 is expected.\n Please fix your mistakes.",
                names.join(", ")
            ),
            Self::Invalid { name, error } => write!(
                f,
                "Error: Failed to parse structured output for tool '{name}': {error}.\n \
                 Please fix your mistakes."
            ),
        }
    }
}

impl std::error::Error for StructuredOutputError {}

#[derive(Clone)]
enum OnError {
    Retry,
    Fail,
    Message(String),
    Handler(Handler),
}

/// Offers the schemas to the model as tools. A valid call of one of them is
/// the structured answer and ends the run; a refused one is answered with an
/// error message so that the model can try again.
///
/// Works with every model that calls tools. While it is in use the model must
/// call some tool in every reply.
#[derive(Clone)]
#[must_use]
pub struct ToolStrategy {
    schemas: Vec<ResponseSchema>,
    on_error: OnError,
    max_retries: Option<u64>,
    tool_message: Option<String>,
}

impl fmt::Debug for ToolStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ToolStrategy")
            .field("schemas", &self.schemas)
            .field("max_retries", &self.max_retries)
            .field("tool_message", &self.tool_message)
            .finish_non_exhaustive()
    }
}

impl ToolStrategy {
    /// Answers in one format.
    pub fn new(schema: impl Into<ResponseSchema>) -> Self {
        Self::union([schema])
    }

    /// Lets the model pick one of several formats; read which with
    /// [`AgentOutcome::structured_response_name`](super::AgentOutcome::structured_response_name).
    pub fn union<S: Into<ResponseSchema>>(schemas: impl IntoIterator<Item = S>) -> Self {
        Self {
            schemas: schemas.into_iter().map(Into::into).collect(),
            on_error: OnError::Retry,
            max_retries: None,
            tool_message: None,
        }
    }

    /// Adds another format the model may pick.
    pub fn or(mut self, schema: impl Into<ResponseSchema>) -> Self {
        self.schemas.push(schema.into());
        self
    }

    /// The formats.
    pub fn schemas(&self) -> &[ResponseSchema] {
        &self.schemas
    }

    /// Replaces the result the model is shown for an accepted answer, which is
    /// `Returning structured response: <answer>` by default.
    pub fn with_tool_message(mut self, text: impl Into<String>) -> Self {
        self.tool_message = Some(text.into());
        self
    }

    /// Allows this many refused answers in one run; the next one fails the
    /// run. Without it, only the turn limit stops retries.
    pub fn with_max_retries(mut self, retries: u64) -> Self {
        self.max_retries = Some(retries);
        self
    }

    /// Fails the run at the first refused answer instead of retrying.
    pub fn fail_on_error(mut self) -> Self {
        self.on_error = OnError::Fail;
        self
    }

    /// Tells the model this text, instead of the error, when an answer is refused.
    pub fn with_error_message(mut self, text: impl Into<String>) -> Self {
        self.on_error = OnError::Message(text.into());
        self
    }

    /// Lets code write what the model is told when an answer is refused. An
    /// error from the handler fails the run.
    pub fn with_error_handler(
        mut self,
        handler: impl Fn(&StructuredOutputError) -> Result<String> + Send + Sync + 'static,
    ) -> Self {
        self.on_error = OnError::Handler(Arc::new(handler));
        self
    }

    pub(crate) fn definitions(&self) -> Vec<ToolDefinition> {
        self.schemas.iter().map(ResponseSchema::definition).collect()
    }

    pub(crate) fn offers(&self, name: &str) -> bool {
        self.schemas.iter().any(|s| s.schema.name == name)
    }

    /// Judges the structured-answer calls of one reply, of which there is at
    /// least one. `retries` counts refusals earlier in the run.
    pub(crate) fn judge(&self, calls: &[&ToolCall], retries: u64) -> Result<Judgement> {
        let problem = match calls {
            [call] => {
                let schema = self.schemas.iter().find(|s| s.schema.name == call.name);
                match schema.map(|s| s.validate(&call.args)) {
                    Some(Ok(())) => {
                        let content = match &self.tool_message {
                            Some(text) => text.clone(),
                            None => format!("Returning structured response: {}", call.args),
                        };
                        return Ok(Judgement::Accepted {
                            name: call.name.clone(),
                            value: call.args.clone(),
                            message: Box::new(ToolMessage {
                                tool_call_id: call.id.clone(),
                                name: call.name.clone(),
                                content,
                                content_blocks: Vec::new(),
                                is_error: false,
                                artifact: None,
                            }),
                        });
                    }
                    Some(Err(error)) => {
                        StructuredOutputError::Invalid { name: call.name.clone(), error }
                    }
                    None => StructuredOutputError::Invalid {
                        name: call.name.clone(),
                        error: "unknown format".into(),
                    },
                }
            }
            _ => StructuredOutputError::Multiple {
                names: calls.iter().map(|c| c.name.clone()).collect(),
            },
        };
        if self.max_retries.is_some_and(|max| retries >= max) {
            return Err(Error::Parse(format!("structured output failed too often: {problem}")));
        }
        let content = match &self.on_error {
            OnError::Retry => problem.to_string(),
            OnError::Fail => return Err(Error::Parse(problem.to_string())),
            OnError::Message(text) => text.clone(),
            OnError::Handler(handler) => handler(&problem)?,
        };
        let messages = calls
            .iter()
            .map(|call| ToolMessage {
                tool_call_id: call.id.clone(),
                name: call.name.clone(),
                content: content.clone(),
                content_blocks: Vec::new(),
                is_error: true,
                artifact: None,
            })
            .collect();
        Ok(Judgement::Refused(messages))
    }
}

/// Outcome of [`ToolStrategy::judge`].
pub(crate) enum Judgement {
    /// The run ends with this answer.
    Accepted { name: String, value: Value, message: Box<ToolMessage> },
    /// One error result per call.
    Refused(Vec<ToolMessage>),
}

/// How an agent produces a structured final answer; read it with
/// [`AgentOutcome::parse`](super::AgentOutcome::parse).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ResponseFormat {
    /// The provider constrains the reply to the schema. Models without that
    /// ability may ignore it.
    Provider(OutputSchema),
    /// The schemas are offered as tools.
    Tool(ToolStrategy),
    /// [`Provider`](Self::Provider) if the model
    /// [supports it](ChatModel::supports_native_structured_output) and there
    /// is one schema, otherwise [`Tool`](Self::Tool).
    Auto(ToolStrategy),
}

impl From<OutputSchema> for ResponseFormat {
    fn from(schema: OutputSchema) -> Self {
        Self::Auto(ToolStrategy::new(schema))
    }
}

impl From<ResponseSchema> for ResponseFormat {
    fn from(schema: ResponseSchema) -> Self {
        Self::Auto(ToolStrategy::new(schema))
    }
}

impl From<ToolStrategy> for ResponseFormat {
    fn from(strategy: ToolStrategy) -> Self {
        Self::Tool(strategy)
    }
}

/// A [`ResponseFormat`] decided for a model.
#[derive(Clone, Default)]
pub(crate) enum Structured {
    #[default]
    None,
    Provider(OutputSchema),
    Tool(ToolStrategy),
}

impl Structured {
    /// Picks the strategy and checks the schemas against the tool names.
    pub fn resolve(
        format: Option<ResponseFormat>,
        model: &dyn ChatModel,
        tools: &BTreeSet<&str>,
    ) -> Result<Self> {
        let strategy = match format {
            None => return Ok(Self::None),
            Some(ResponseFormat::Provider(schema)) => return Ok(Self::Provider(schema)),
            Some(ResponseFormat::Auto(strategy))
                if strategy.schemas.len() == 1 && model.supports_native_structured_output() =>
            {
                return Ok(strategy
                    .schemas
                    .into_iter()
                    .next()
                    .map_or(Self::None, |s| Self::Provider(s.schema)));
            }
            Some(ResponseFormat::Auto(strategy) | ResponseFormat::Tool(strategy)) => strategy,
        };
        if strategy.schemas.is_empty() {
            return Err(Error::Config("a tool strategy needs at least one schema".into()));
        }
        let mut names = BTreeSet::new();
        for definition in strategy.definitions() {
            definition.validate()?;
            if tools.contains(definition.name.as_str()) || !names.insert(definition.name.clone()) {
                return Err(Error::Config(format!(
                    "the structured output tool `{}` has the name of another tool",
                    definition.name
                )));
            }
        }
        Ok(Self::Tool(strategy))
    }

    /// Tools to offer the model.
    pub fn tools(&self) -> Vec<ToolDefinition> {
        match self {
            Self::Tool(strategy) => strategy.definitions(),
            _ => Vec::new(),
        }
    }
}

/// The value stored under [`RESPONSE_KEY`].
pub(crate) fn stored(name: &str, value: Value) -> Value {
    json!({ "name": name, "value": value })
}

/// Checks `value` against the subset of JSON Schema that structured output
/// uses. Unknown keywords are ignored.
fn check(
    schema: &Value,
    root: &Value,
    value: &Value,
    path: &str,
    depth: usize,
) -> std::result::Result<(), String> {
    if depth > 64 {
        return Ok(());
    }
    let schema = match schema {
        Value::Bool(false) => return Err(format!("`{path}` is not allowed")),
        Value::Object(schema) => schema,
        _ => return Ok(()),
    };
    if let Some(Value::String(reference)) = schema.get("$ref") {
        let target = reference
            .strip_prefix('#')
            .and_then(|pointer| root.pointer(pointer))
            .ok_or_else(|| format!("unknown reference `{reference}`"))?;
        check(target, root, value, path, depth + 1)?;
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = schema.get(key)
            && !options.iter().any(|option| check(option, root, value, path, depth + 1).is_ok())
        {
            return Err(format!("`{path}` matches none of the allowed shapes"));
        }
    }
    if let Some(Value::Array(all)) = schema.get("allOf") {
        for part in all {
            check(part, root, value, path, depth + 1)?;
        }
    }
    let kinds: Vec<&str> = match schema.get("type") {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    };
    if !kinds.is_empty() && !kinds.iter().any(|kind| has_type(value, kind)) {
        return Err(format!("`{path}` should be {}, not {}", kinds.join(" or "), type_of(value)));
    }
    if let Some(Value::Array(allowed)) = schema.get("enum")
        && !allowed.contains(value)
    {
        return Err(format!("`{path}` should be one of {}", Value::Array(allowed.clone())));
    }
    if let Some(expected) = schema.get("const")
        && expected != value
    {
        return Err(format!("`{path}` should be {expected}"));
    }
    match value {
        Value::Object(fields) => {
            if let Some(Value::Array(required)) = schema.get("required") {
                for name in required.iter().filter_map(Value::as_str) {
                    if !fields.contains_key(name) {
                        return Err(format!("`{path}` lacks the field `{name}`"));
                    }
                }
            }
            let properties = schema.get("properties").and_then(Value::as_object);
            for (name, field) in fields {
                let child = format!("{path}.{name}");
                match (properties.and_then(|p| p.get(name)), schema.get("additionalProperties")) {
                    (Some(inner), _) => check(inner, root, field, &child, depth + 1)?,
                    (None, Some(Value::Bool(false))) => {
                        return Err(format!("`{path}` has the unexpected field `{name}`"));
                    }
                    (None, Some(extra @ Value::Object(_))) => {
                        check(extra, root, field, &child, depth + 1)?;
                    }
                    (None, _) => {}
                }
            }
        }
        Value::Array(items) => {
            if let Some(item) = schema.get("items").filter(|item| item.is_object()) {
                for (index, element) in items.iter().enumerate() {
                    check(item, root, element, &format!("{path}[{index}]"), depth + 1)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn has_type(value: &Value, kind: &str) -> bool {
    match kind {
        "object" => value.is_object(),
        "array" => value.is_array(),
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "number" => value.is_number(),
        "integer" => {
            value.is_i64() || value.is_u64() || value.as_f64().is_some_and(|f| f.fract() == 0.0)
        }
        _ => true,
    }
}

fn type_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}
