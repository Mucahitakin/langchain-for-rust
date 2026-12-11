//! Structured final answers: by the provider or through a tool call.

use std::collections::BTreeSet;
use std::fmt;
use std::sync::{Arc, LazyLock};

use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::utils::python::repr_value;
use langchain_core::{AiMessage, ChatModel, Error, Result, ToolCall, ToolMessage};
use regex::Regex;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

/// Key of [`AgentState::data`](super::AgentState::data) holding the structured
/// answer itself, as Python's `structured_response`; the name of its schema
/// is [`AgentState::response_name`](super::AgentState::response_name).
pub(crate) const RESPONSE_KEY: &str = "structured_response";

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

    /// Checks an answer of a schema made with [`of`](Self::of) against the
    /// JSON Schema and the Rust type, as Python validates a Pydantic model,
    /// dataclass or `TypedDict`. A raw JSON Schema (made from an
    /// [`OutputSchema`]) is not checked: as in Python's `_parse_with_schema`,
    /// its answers are taken as they are. The error describes the first
    /// problem.
    pub fn validate(&self, value: &Value) -> std::result::Result<(), String> {
        match &self.check {
            Some(check) => {
                self::check(&self.schema.schema, &self.schema.schema, value, "arguments", 0)?;
                check(value)
            }
            None => Ok(()),
        }
    }

    /// Whether answers are checked, Python's schema kinds other than
    /// `json_schema`.
    fn typed(&self) -> bool {
        self.check.is_some()
    }

    /// Python's `_parse_with_schema`: the answer, or
    /// `Failed to parse data to {name}: {error}` for a typed schema it does
    /// not fit.
    fn parse(&self, value: &Value) -> std::result::Result<(), String> {
        self.validate(value)
            .map_err(|error| format!("Failed to parse data to {}: {error}", self.schema.name))
    }

    /// The tool's description, Python's `_SchemaSpec.description`: the one
    /// given, else the schema's own `description`, else empty.
    fn tool_description(&self) -> String {
        self.description
            .clone()
            .filter(|description| !description.is_empty())
            .or_else(|| {
                self.schema.schema.get("description").and_then(Value::as_str).map(str::to_owned)
            })
            .unwrap_or_default()
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: self.schema.name.clone(),
            description: self.tool_description(),
            parameters: self.schema.schema.clone(),
        }
    }
}

impl From<OutputSchema> for ResponseSchema {
    fn from(schema: OutputSchema) -> Self {
        Self { schema, description: None, check: None }
    }
}

/// Python's `_iter_variants` of `ToolStrategy`: a raw JSON Schema whose
/// top level is a `oneOf` is one schema per member (recursively), each
/// named by its `title` or, without one, `response_format_` and four random
/// characters, as `_SchemaSpec` names a dict. Typed schemas are kept whole,
/// as Python keeps a class.
fn variants(schema: ResponseSchema) -> Vec<ResponseSchema> {
    let members = match schema.schema.schema.get("oneOf") {
        Some(Value::Array(members)) if schema.check.is_none() => members.clone(),
        Some(_) if schema.check.is_none() => Vec::new(),
        _ => return vec![schema],
    };
    members
        .into_iter()
        .flat_map(|member| {
            let name = match member.get("title") {
                Some(title) => langchain_core::utils::python::str_value(title),
                None => {
                    let id = langchain_core::utils::uuid4();
                    format!("response_format_{}", id.chars().take(4).collect::<String>())
                }
            };
            variants(ResponseSchema::from(OutputSchema { name, schema: member }))
        })
        .collect()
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
            // Python's `MultipleStructuredOutputsError`.
            Self::Multiple { names } => write!(
                f,
                "Model incorrectly returned multiple structured responses ({}) when only one is \
                 expected.",
                names.join(", ")
            ),
            // Python's `StructuredOutputValidationError`.
            Self::Invalid { name, error } => {
                write!(f, "Failed to parse structured output for tool '{name}': {error}.")
            }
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
    /// The schemas as given: Python's `schema`.
    given: Vec<ResponseSchema>,
    /// One per tool: Python's `schema_specs`.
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
    /// A raw JSON Schema whose top level is a `oneOf` offers one tool per
    /// member, as Python's `ToolStrategy` does.
    pub fn union<S: Into<ResponseSchema>>(schemas: impl IntoIterator<Item = S>) -> Self {
        let given: Vec<ResponseSchema> = schemas.into_iter().map(Into::into).collect();
        Self {
            schemas: given.iter().cloned().flat_map(variants).collect(),
            given,
            on_error: OnError::Retry,
            max_retries: None,
            tool_message: None,
        }
    }

    /// Adds another format the model may pick.
    pub fn or(mut self, schema: impl Into<ResponseSchema>) -> Self {
        let schema = schema.into();
        self.schemas.extend(variants(schema.clone()));
        self.given.push(schema);
        self
    }

    /// The formats, one per tool.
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

    /// Python's `_handle_structured_output_error`: what the model is told
    /// about a refused answer, or the error the run fails with.
    fn handle_error(&self, problem: &StructuredOutputError) -> Result<String> {
        match &self.on_error {
            OnError::Retry => Ok(format!("Error: {problem}\n Please fix your mistakes.")),
            OnError::Fail => Err(Error::Parse(problem.to_string())),
            OnError::Message(text) => Ok(text.clone()),
            OnError::Handler(handler) => handler(problem),
        }
    }
}

/// The structured output of one model reply, Python's
/// `_handle_model_output`.
#[derive(Default)]
pub(crate) struct Handled {
    /// Results that follow the reply: the accepted answer's, or one error
    /// per refused call.
    pub messages: Vec<ToolMessage>,
    /// The answer, with the name of its schema.
    pub response: Option<(String, Value)>,
}

/// What the agent was made with, Python's `initial_response_format`, and
/// the tools its structured answers may come through, Python's
/// `structured_output_tools`: those of a tool strategy, or of an automatic
/// one (which may still use the provider).
#[derive(Clone, Default)]
pub(crate) struct StructuredSetup {
    pub initial: Option<ResponseFormat>,
    pub tools: Option<ToolStrategy>,
}

impl StructuredSetup {
    /// Checks the schemas against the tool names.
    pub fn new(format: Option<ResponseFormat>, tools: &BTreeSet<&str>) -> Result<Self> {
        let strategy = match &format {
            Some(ResponseFormat::Auto(strategy) | ResponseFormat::Tool(strategy)) => {
                Some(strategy.clone())
            }
            _ => None,
        };
        if let Some(strategy) = &strategy {
            if strategy.schemas.is_empty() {
                return Err(Error::Config("a tool strategy needs at least one schema".into()));
            }
            let mut names = BTreeSet::new();
            for definition in strategy.definitions() {
                definition.validate()?;
                if tools.contains(definition.name.as_str())
                    || !names.insert(definition.name.clone())
                {
                    return Err(Error::Config(format!(
                        "the structured output tool `{}` has the name of another tool",
                        definition.name
                    )));
                }
            }
        }
        Ok(Self { initial: format, tools: strategy })
    }

    /// Whether `name` is a structured-output tool.
    pub fn offers(&self, name: &str) -> bool {
        self.tools.as_ref().is_some_and(|strategy| strategy.offers(name))
    }

    /// Whether answers may come through tools.
    pub fn has_tools(&self) -> bool {
        self.tools.is_some()
    }

    /// The strategy a model call uses, Python's `_get_bound_model`: an
    /// automatic format becomes the provider's if the model supports it,
    /// else a tool strategy; a tool strategy may only use the tools the agent
    /// was made with.
    pub fn effective(
        &self,
        format: Option<&ResponseFormat>,
        model: &dyn ChatModel,
        has_tools: bool,
    ) -> Result<Structured> {
        let strategy = match format {
            None => return Ok(Structured::None),
            Some(ResponseFormat::Provider(strategy)) => {
                return Ok(Structured::Provider(strategy.clone()));
            }
            // Python's `ProviderStrategy(schema=response_format.schema)`:
            // several schemas, Python's `Union`, are refused by its
            // `_SchemaSpec`, as a type it does not support.
            Some(ResponseFormat::Auto(strategy))
                if supports_provider_strategy(model, has_tools) =>
            {
                return match strategy.given.as_slice() {
                    [] => Ok(Structured::None),
                    [schema] => Ok(Structured::Provider(ProviderStrategy::from(schema.clone()))),
                    _ => Err(Error::Value(
                        "Unsupported schema type: <class 'types.UnionType'>. Supported types: \
                         Pydantic models, dataclasses, TypedDicts, and JSON schema dicts."
                            .into(),
                    )),
                };
            }
            Some(ResponseFormat::Auto(strategy) | ResponseFormat::Tool(strategy)) => strategy,
        };
        for schema in &strategy.schemas {
            if !self.offers(&schema.schema.name) {
                return Err(Error::InvalidInput(format!(
                    "ToolStrategy specifies tool '{}' which wasn't declared in the original \
                     response format when creating the agent.",
                    schema.schema.name
                )));
            }
        }
        Ok(Structured::Tool(strategy.clone()))
    }

    /// Python's `_handle_model_output`: the structured answer of a reply,
    /// if any, with the results that follow it. `retries` counts refusals
    /// earlier in the run (its replies since the last user message that
    /// called a structured-output tool), for
    /// [`ToolStrategy::with_max_retries`]. `invalid`
    /// is set when the error is Python's `StructuredOutputValidationError`.
    pub fn handle(
        &self,
        effective: &Structured,
        reply: &AiMessage,
        retries: u64,
        invalid: &mut bool,
    ) -> Result<Handled> {
        match effective {
            Structured::None => Ok(Handled::default()),
            Structured::Provider(strategy) => {
                if reply.tool_calls().next().is_some() {
                    return Ok(Handled::default());
                }
                // Python's `getattr(schema, "__name__", "response_format")`:
                // the type's name, which raw JSON Schemas and unions lack.
                let display = strategy.display_name();
                let text = reply.text();
                let parsed = serde_json::from_str::<Value>(&text)
                    .map_err(|e| {
                        format!(
                            "Native structured output expected valid JSON for {display}, but \
                             parsing failed: {e}."
                        )
                    })
                    .and_then(|value| strategy.parse(value));
                match parsed {
                    Ok((name, value)) => {
                        Ok(Handled { response: Some((name, value)), ..Handled::default() })
                    }
                    Err(error) => {
                        let problem = StructuredOutputError::Invalid { name: display, error };
                        *invalid = true;
                        Err(Error::structured_output_validation(problem.to_string(), reply.clone()))
                    }
                }
            }
            Structured::Tool(strategy) => {
                let calls: Vec<&ToolCall> =
                    reply.tool_calls().filter(|call| self.offers(&call.name)).collect();
                if calls.is_empty() {
                    return Ok(Handled::default());
                }
                let problem = match &calls[..] {
                    [call] => {
                        let schema = self
                            .tools
                            .iter()
                            .flat_map(|setup| &setup.schemas)
                            .find(|s| s.schema.name == call.name);
                        match schema.map(|s| s.parse(&call.args)) {
                            Some(Ok(())) => {
                                let content = match &strategy.tool_message {
                                    Some(text) => text.clone(),
                                    None => format!(
                                        "Returning structured response: {}",
                                        repr_value(&call.args)
                                    ),
                                };
                                return Ok(Handled {
                                    messages: vec![ToolMessage::new(
                                        call.id.clone(),
                                        call.name.clone(),
                                        content,
                                    )],
                                    response: Some((call.name.clone(), call.args.clone())),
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
                *invalid = matches!(problem, StructuredOutputError::Invalid { .. });
                if strategy.max_retries.is_some_and(|max| retries >= max) {
                    return Err(Error::Parse(format!(
                        "structured output failed too often: {problem}"
                    )));
                }
                let content = match strategy.handle_error(&problem) {
                    Ok(content) => content,
                    Err(error) => {
                        // Only Python's own error is `StructuredOutputValidationError`.
                        *invalid &= matches!(strategy.on_error, OnError::Fail);
                        return Err(match error {
                            Error::Parse(message) if *invalid => {
                                Error::structured_output_validation(message, reply.clone())
                            }
                            other => other,
                        });
                    }
                };
                *invalid = false;
                // Python's `ToolMessage(content=error_message, ...)`, whose
                // status stays "success".
                let messages = calls
                    .iter()
                    .map(|call| {
                        ToolMessage::new(call.id.clone(), call.name.clone(), content.clone())
                    })
                    .collect();
                Ok(Handled { messages, response: None })
            }
        }
    }
}

/// The provider constrains the reply to a schema, Python's
/// `ProviderStrategy`.
#[derive(Clone)]
pub struct ProviderStrategy {
    /// Name and JSON Schema.
    pub schema: OutputSchema,
    /// Whether the provider must enforce the schema strictly, Python's
    /// `strict`. As in Python, only `Some(true)` is sent; otherwise the
    /// provider's default applies.
    pub strict: Option<bool>,
    /// The schemas the answer is parsed with: one typed schema (see
    /// [`ResponseSchema::of`]), or none for a raw
    /// JSON Schema, whose answers are taken as they are.
    variants: Vec<ResponseSchema>,
}

impl fmt::Debug for ProviderStrategy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProviderStrategy")
            .field("schema", &self.schema)
            .field("strict", &self.strict)
            .field("variants", &self.variants)
            .finish()
    }
}

impl ProviderStrategy {
    /// A strategy for this raw JSON Schema; answers are not checked against
    /// it, as in Python.
    pub fn new(schema: OutputSchema) -> Self {
        Self { schema, strict: None, variants: Vec::new() }
    }

    /// The name Python reports in errors: the type's, or `response_format`.
    fn display_name(&self) -> String {
        match self.variants.as_slice() {
            [single] if single.typed() => self.schema.name.clone(),
            _ => "response_format".into(),
        }
    }

    /// Python's `ProviderStrategyBinding.parse` after the JSON is read:
    /// the answer with the name of the schema.
    fn parse(&self, value: Value) -> std::result::Result<(String, Value), String> {
        if let [single] = self.variants.as_slice() {
            single.parse(&value)?;
        }
        Ok((self.schema.name.clone(), value))
    }

    /// Sets [`strict`](Self::strict).
    #[must_use]
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }
}

impl From<OutputSchema> for ProviderStrategy {
    fn from(schema: OutputSchema) -> Self {
        Self::new(schema)
    }
}

impl From<ResponseSchema> for ProviderStrategy {
    /// Answers of a schema made with [`ResponseSchema::of`] are checked, as
    /// Python validates a Pydantic model.
    fn from(schema: ResponseSchema) -> Self {
        let typed = schema.typed();
        Self {
            schema: schema.schema.clone(),
            strict: None,
            variants: if typed { vec![schema] } else { Vec::new() },
        }
    }
}

impl From<ProviderStrategy> for ResponseFormat {
    fn from(strategy: ProviderStrategy) -> Self {
        Self::Provider(strategy)
    }
}

/// How an agent produces a structured final answer; read it with
/// [`AgentOutcome::parse`](super::AgentOutcome::parse).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ResponseFormat {
    /// The provider constrains the reply to the schema. Models without that
    /// ability may ignore it.
    Provider(ProviderStrategy),
    /// The schemas are offered as tools.
    Tool(ToolStrategy),
    /// [`Provider`](Self::Provider) if the model supports it as LangChain's
    /// `_supports_provider_strategy` decides (see
    /// [`supports_provider_strategy`]), with several schemas as one that
    /// accepts any of them; otherwise [`Tool`](Self::Tool).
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

/// LangChain's `FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT`: if a model's profile
/// does not say it supports native structured output, model names matching
/// these patterns are assumed to. They are regexes so matches stay bounded to
/// model-name segments instead of arbitrary substrings.
pub const FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT: &[&str] = &[
    r"(^|[/:.])gpt-4\.1($|[-/:])",
    r"(^|[/:.])gpt-4o($|[-/:])",
    r"(^|[/:.])gpt-5($|[-/:])",
    r"(^|[/:.])gpt-5\.1($|[-/:])",
    r"(^|[/:.])gpt-5\.2(-\d{4}-\d{2}-\d{2})?($|[/:])",
    r"(^|[/:.])gpt-5\.2-(chat|codex)($|[-/:])",
    r"(^|[/:.])gpt-5\.3($|[-/:])",
    r"(^|[/:.])gpt-5\.4(-\d{4}-\d{2}-\d{2})?($|[/:])",
    r"(^|[/:.])gpt-5\.4-(mini|nano)($|[-/:])",
    r"(^|[/:.])gpt-5\.5($|[-/:])",
    r"(^|[/:.])gpt-6-(astra|luna|sol)($|[-/:])",
    r"(^|[/:.])claude-(fable|mythos)-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-haiku-4-5(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-opus-4-(5|6|7|8)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])claude-sonnet-4-(5|6)(?:-\d{8})?(?:-v\d(?::\d)?)?($|[/:])",
    r"(^|[/:.])grok-4($|[-.:/])",
    r"(^|[/:.])grok-build($|[-/:])",
];

static FALLBACK_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT.iter().filter_map(|p| Regex::new(p).ok()).collect()
});

/// Whether `model` supports provider-native structured output, LangChain's
/// `_supports_provider_strategy(model, tools)`. `has_tools` says whether the
/// agent offers the model tools, which Gemini models before the 3 series
/// cannot use together with structured output.
///
/// True when the model's [profile](ChatModel::profile) has
/// `structured_output` (except for such a Gemini model with tools);
/// otherwise when the lowercased [model name](ChatModel::model_name)
/// matches one of [`FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT`].
pub fn supports_provider_strategy(model: &dyn ChatModel, has_tools: bool) -> bool {
    let name = model.model_name().to_lowercase();
    if model.profile().is_some_and(|profile| profile.structured_output == Some(true))
        && !(has_tools && name.contains("gemini") && !name.contains("gemini-3"))
    {
        return true;
    }
    !name.is_empty() && FALLBACK_PATTERNS.iter().any(|pattern| pattern.is_match(&name))
}

/// The strategy of one model call, Python's `effective_response_format`.
#[derive(Clone, Default)]
pub(crate) enum Structured {
    #[default]
    None,
    Provider(ProviderStrategy),
    Tool(ToolStrategy),
}

impl Structured {
    /// Tools to offer the model.
    pub fn tools(&self) -> Vec<ToolDefinition> {
        match self {
            Self::Tool(strategy) => strategy.definitions(),
            _ => Vec::new(),
        }
    }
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
