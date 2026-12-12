//! `with_structured_output`: a model whose replies are parsed into a schema,
//! as LangChain's `BaseChatModel.with_structured_output` and the provider
//! integrations' overrides do.
//!
//! The schema is a Rust type ([`StructuredSchema::of`], Python's Pydantic
//! class) or a JSON dictionary ([`StructuredSchema::from_value`]: an OpenAI
//! function or tool, an Anthropic tool, a JSON Schema with a top-level
//! `title`, or an OpenAI `response_format`). Each model says how it does
//! structured output with [`ChatModel::structured_output_style`]: its
//! default [`StructuredOutputMethod`], how it forces the tool call, and how
//! it treats `strict`, as its LangChain integration does.

use std::marker::PhantomData;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value, json};

use super::{ChatModel, ChatRequest, ToolChoice};
use futures::StreamExt;
use futures::stream::BoxStream;

use crate::messages::{AiMessage, ContentBlock, Message, MessageAccumulator};
use crate::output_parsers::{parse_partial_json, parse_partial_value, raise_if_refused};
use crate::runnables::{Runnable, StreamRunnable};
use crate::tools::ToolDefinition;
use crate::utils::python::repr_value;
use crate::utils::{OutputSchema, plain_schema};
use crate::{Error, Result};

/// How a model is made to answer in a schema, Python's `method=`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructuredOutputMethod {
    /// `"function_calling"`: the schema is a tool the model must call.
    FunctionCalling,
    /// `"json_mode"`: the provider's JSON mode, without a schema; the
    /// prompt must describe the format.
    JsonMode,
    /// `"json_schema"`: the provider constrains the reply to the schema.
    JsonSchema,
}

impl StructuredOutputMethod {
    /// Python's name of the method.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::FunctionCalling => "function_calling",
            Self::JsonMode => "json_mode",
            Self::JsonSchema => "json_schema",
        }
    }

    /// The method with this Python name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "function_calling" => Some(Self::FunctionCalling),
            "json_mode" => Some(Self::JsonMode),
            "json_schema" => Some(Self::JsonSchema),
            _ => None,
        }
    }
}

/// Provider option that `with_structured_output` sets for models with
/// `BaseChatOpenAI`'s structured output (an
/// [`openai_response_format`](StructuredOutputStyle::openai_response_format))
/// when function calling has no `strict`, LangChain's private
/// `_leave_strict_unset` kwarg: the Responses API then gets the tool without
/// `strict`.
pub const LEAVE_STRICT_UNSET: &str = "_leave_strict_unset";

/// How [`StructuredOutputMethod::FunctionCalling`] makes the model call the
/// schema's tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StructuredToolChoice {
    /// Some tool must be called ([`ToolChoice::Any`], Python's
    /// `tool_choice="any"`), as `BaseChatModel` and `ChatMistralAI` do.
    Any,
    /// The schema's tool must be called ([`ToolChoice::Tool`]), as most
    /// integrations do.
    Named,
    /// No tool choice is sent, and a reply without tool calls that is not a
    /// refusal fails with [`Error::Parse`], as `ChatAnthropic` does when
    /// thinking is on or the model cannot be forced to call a tool.
    Unforced,
    /// No tool choice is sent and no tool call is required: a reply without
    /// one parses to nothing, as with `ChatGoogleGenerativeAI` on models whose
    /// profile has no `tool_choice`.
    Auto,
}

/// How a model does structured output; see
/// [`ChatModel::structured_output_style`]. Start from one of the constants
/// and change what differs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuredOutputStyle {
    /// The method used when none is asked for (Python's default `method`).
    pub default_method: StructuredOutputMethod,
    /// How function calling forces the tool call.
    pub tool_choice: StructuredToolChoice,
    /// `parallel_tool_calls` sent with function calling (`Some(false)` for
    /// `BaseChatOpenAI`).
    pub parallel_tool_calls: Option<bool>,
    /// What [`FunctionCalling`](StructuredOutputMethod::FunctionCalling)
    /// becomes: itself, or JSON schema where the integration has no function
    /// calling for structured output (`ChatPerplexity`).
    pub function_calling: Option<StructuredOutputMethod>,
    /// What [`JsonMode`](StructuredOutputMethod::JsonMode) becomes: itself
    /// where the provider has a JSON mode, another method where the
    /// integration treats it as an alias, or `None` where it is refused.
    pub json_mode: Option<StructuredOutputMethod>,
    /// What [`JsonSchema`](StructuredOutputMethod::JsonSchema) becomes, as
    /// for [`json_mode`](Self::json_mode).
    pub json_schema: Option<StructuredOutputMethod>,
    /// Whether `strict` is passed on to the schema's tool with function
    /// calling (as [`ChatRequest::strict`]); integrations without it drop it.
    pub strict_tools: bool,
    /// Whether `strict` is passed on to the schema with JSON schema (as
    /// [`ChatRequest::output_schema_strict`]).
    pub strict_schema: bool,
    /// `strict` used for JSON schema whatever the caller asks, as
    /// `ChatMistralAI` always uses `strict=True`.
    pub forced_strict: Option<bool>,
    /// Whether JSON schema leaves the schema's name out of the request
    /// ([`ChatRequest::output_schema_unnamed`]), as `ChatPerplexity` does.
    pub unnamed_schema: bool,
    /// Whether JSON schema builds OpenAI's `response_format` the way
    /// `BaseChatOpenAI` does (`_convert_to_openai_response_format`: a
    /// dictionary's own `name`, `description` and `strict`, `strict`
    /// defaulting to `false`, and the tools of the request made strict as
    /// asked). Otherwise the schema is Python's `convert_to_json_schema` of
    /// it, named after its title.
    pub openai_response_format: bool,
    /// Whether `strict` with JSON mode is an error, as in `BaseChatOpenAI`.
    pub strict_rejected_with_json_mode: bool,
    /// Whether a refusal is checked the way `BaseChatOpenAI` checks it
    /// before parsing: the refusal text alone is the error message, and a
    /// reply stopped by a content filter is a refusal too.
    pub openai_refusals: bool,
    /// Whether JSON schema ignores `strict=true` (as if `strict` were not
    /// given) while an explicit `false` is kept, as `ChatGroq` does on
    /// models outside its `_STRICT_STRUCTURED_OUTPUT_MODELS`.
    pub strict_true_ignored: bool,
    /// The error function calling with a [typed](StructuredSchema::of)
    /// schema fails with, as `ChatHuggingFace` raises `NotImplementedError`
    /// for a Pydantic schema there.
    pub typed_function_calling_error: Option<&'static str>,
    /// Whether an explicit `method` is an unsupported argument, as for
    /// `ChatLlamaCpp`, whose `with_structured_output` takes no `method`.
    pub method_unsupported: bool,
    /// Whether an explicit `strict` is an unsupported argument, as for
    /// `ChatLlamaCpp` and `ChatWriter`, whose `with_structured_output` takes
    /// no `strict`.
    pub strict_unsupported: bool,
    /// Whether JSON schema with a [typed](StructuredSchema::of) schema sends
    /// its plain (not strict) JSON Schema with no `strict`, as
    /// `ChatWatsonx` sends a Pydantic class's `model_json_schema()`.
    pub typed_plain_schema: bool,
    /// With [`Unforced`](StructuredToolChoice::Unforced), the error a reply
    /// without tool calls fails with, refusal or not, where the integration
    /// words it itself (`ChatBedrockConverse`). `None` uses
    /// `ChatAnthropic`'s, which lets a refusal through.
    pub unforced_admonition: Option<&'static str>,
    /// Whether JSON schema sends a dictionary schema as given, with no
    /// `strict`, as `ChatBedrockConverse` does (`copy.deepcopy(schema)`).
    pub dict_schema_as_given: bool,
    /// The error every method fails with, where the integration has no
    /// structured output for the model (`ChatBedrock` outside Claude).
    pub unsupported: Option<&'static str>,
    /// Whether `strict` with a method other than function calling is
    /// ignored with `ChatBedrockConverse`'s warning.
    pub warn_strict_outside_function_calling: bool,
}

impl StructuredOutputStyle {
    /// `BaseChatModel.with_structured_output`: always function calling with
    /// `tool_choice="any"`, whatever method is asked for.
    pub const LANGCHAIN_CORE: Self = Self {
        default_method: StructuredOutputMethod::FunctionCalling,
        tool_choice: StructuredToolChoice::Any,
        parallel_tool_calls: None,
        function_calling: Some(StructuredOutputMethod::FunctionCalling),
        json_mode: Some(StructuredOutputMethod::FunctionCalling),
        json_schema: Some(StructuredOutputMethod::FunctionCalling),
        strict_tools: false,
        strict_schema: false,
        forced_strict: None,
        unnamed_schema: false,
        openai_response_format: false,
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        strict_true_ignored: false,
        typed_function_calling_error: None,
        method_unsupported: false,
        strict_unsupported: false,
        typed_plain_schema: false,
        unforced_admonition: None,
        dict_schema_as_given: false,
        unsupported: None,
        warn_strict_outside_function_calling: false,
    };

    /// `BaseChatOpenAI.with_structured_output`, inherited by the
    /// integrations built on it (`ChatXAI`, `ChatDeepSeek`, ...): function
    /// calling by default, the tool named in `tool_choice` with
    /// `parallel_tool_calls=False`, all three methods, and `strict`.
    pub const BASE_OPENAI: Self = Self {
        default_method: StructuredOutputMethod::FunctionCalling,
        tool_choice: StructuredToolChoice::Named,
        parallel_tool_calls: Some(false),
        function_calling: Some(StructuredOutputMethod::FunctionCalling),
        json_mode: Some(StructuredOutputMethod::JsonMode),
        json_schema: Some(StructuredOutputMethod::JsonSchema),
        strict_tools: true,
        strict_schema: true,
        forced_strict: None,
        unnamed_schema: false,
        openai_response_format: true,
        strict_rejected_with_json_mode: true,
        openai_refusals: true,
        strict_true_ignored: false,
        typed_function_calling_error: None,
        method_unsupported: false,
        strict_unsupported: false,
        typed_plain_schema: false,
        unforced_admonition: None,
        dict_schema_as_given: false,
        unsupported: None,
        warn_strict_outside_function_calling: false,
    };

    /// `ChatOpenAI` and `AzureChatOpenAI`: as
    /// [`BASE_OPENAI`](Self::BASE_OPENAI) with `json_schema` by default.
    pub const OPENAI: Self =
        Self { default_method: StructuredOutputMethod::JsonSchema, ..Self::BASE_OPENAI };

    /// The method `requested` (or the default) resolves to.
    pub fn resolve(
        &self,
        requested: Option<StructuredOutputMethod>,
    ) -> Result<StructuredOutputMethod> {
        if let Some(message) = self.unsupported {
            return Err(Error::InvalidInput(message.into()));
        }
        let method = requested.unwrap_or(self.default_method);
        let resolved = match method {
            StructuredOutputMethod::FunctionCalling => self.function_calling,
            StructuredOutputMethod::JsonMode => self.json_mode,
            StructuredOutputMethod::JsonSchema => self.json_schema,
        };
        resolved.ok_or_else(|| {
            Error::InvalidInput(format!(
                "Unrecognized structured output method '{}'.",
                method.as_str()
            ))
        })
    }
}

impl Default for StructuredOutputStyle {
    fn default() -> Self {
        Self::LANGCHAIN_CORE
    }
}

/// Where a [`StructuredSchema`] came from.
#[derive(Debug, Clone)]
enum Source {
    /// A Rust type: the arguments of its tool, and its strict schema.
    Typed { description: Option<String>, parameters: Value, strict_schema: Value, plain: Value },
    /// A JSON dictionary, as given.
    Dict(Map<String, Value>),
}

/// The schema of [`with_structured_output`]: a Rust type, or a JSON
/// dictionary as Python accepts one.
#[derive(Debug, Clone)]
pub struct StructuredSchema {
    name: String,
    source: Source,
}

/// An OpenAI function description, Python's `convert_to_openai_function`.
#[derive(Debug, Clone, PartialEq)]
struct Function {
    name: String,
    description: Option<String>,
    parameters: Option<Value>,
    strict: Option<bool>,
}

impl StructuredSchema {
    /// The schema of the type `T`, Python's Pydantic class: its tool is named
    /// `name` and described by `T`'s doc comment, and
    /// [`JsonSchema`](StructuredOutputMethod::JsonSchema) sends its strict
    /// schema (see [`OutputSchema::of`]).
    pub fn of<T: JsonSchema>(name: impl Into<String>) -> Result<Self> {
        let name = name.into();
        let strict_schema = OutputSchema::of::<T>(name.clone())?.schema;
        let plain = plain_schema::<T>();
        let mut parameters = plain.clone();
        let mut description = None;
        if let Some(object) = parameters.as_object_mut() {
            object.remove("title");
            description = object.remove("description").and_then(|d| d.as_str().map(str::to_owned));
        }
        Ok(Self { name, source: Source::Typed { description, parameters, strict_schema, plain } })
    }

    /// A dictionary schema, as Python's `convert_to_openai_tool` reads one: an
    /// OpenAI tool (`{"type": "function", "function": {...}}`), an OpenAI
    /// function (`{"name", "description", "parameters", "strict"}`), an
    /// Anthropic tool (`{"name", "input_schema", "description"}`), a JSON
    /// Schema with a top-level `title` (and `description`), or an OpenAI
    /// `json_schema` (`{"name", "schema", "strict", "description"}`), which
    /// `json_schema` sends as it is. A whole `response_format`
    /// (`{"type": "json_schema", ...}`) is refused, as Python's
    /// `convert_to_openai_tool` refuses it. Results are JSON values, not
    /// validated.
    pub fn from_value(schema: Value) -> Result<Self> {
        let Value::Object(dict) = schema else {
            return Err(unsupported_function(&schema));
        };
        let schema = Self { name: String::new(), source: Source::Dict(dict) };
        let name = schema.tool_name()?;
        Ok(Self { name, ..schema })
    }

    /// The name of the schema's tool, Python's
    /// `convert_to_openai_tool(schema)["function"]["name"]`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Whether the schema is a Rust type.
    pub fn is_typed(&self) -> bool {
        matches!(self.source, Source::Typed { .. })
    }

    fn tool_name(&self) -> Result<String> {
        match &self.source {
            Source::Typed { .. } => Ok(self.name.clone()),
            Source::Dict(dict) => {
                if dict.get("type").and_then(Value::as_str) == Some("function")
                    && let Some(Value::Object(function)) = dict.get("function")
                {
                    return function
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .ok_or_else(|| unsupported_function(&Value::Object(dict.clone())));
                }
                Ok(self.function(None)?.name)
            }
        }
    }

    /// Python's `convert_to_openai_function(schema, strict=strict)`.
    fn function(&self, strict: Option<bool>) -> Result<Function> {
        let mut function = match &self.source {
            Source::Typed { description, parameters, .. } => Function {
                name: self.name.clone(),
                description: description.clone(),
                parameters: Some(parameters.clone()),
                strict: None,
            },
            Source::Dict(dict) => dict_function(dict)?,
        };
        if let Some(strict) = strict {
            if let Some(existing) = function.strict
                && existing != strict
            {
                return Err(Error::InvalidInput(format!(
                    "Tool/function already has a 'strict' key with value {} which is different \
                     from the explicit `strict` arg received strict={}.",
                    py_bool(existing),
                    py_bool(strict)
                )));
            }
            function.strict = Some(strict);
            if strict && let Some(parameters) = &mut function.parameters {
                set_additional_properties_false(parameters);
            }
        }
        Ok(function)
    }

    /// The tool of [`StructuredOutputMethod::FunctionCalling`], Python's
    /// `convert_to_openai_tool(schema)`, and the `strict` it carries.
    fn tool(&self) -> Result<(ToolDefinition, Option<bool>)> {
        if let Source::Dict(dict) = &self.source
            && dict.get("type").and_then(Value::as_str) == Some("function")
            && let Some(Value::Object(function)) = dict.get("function")
        {
            // An OpenAI tool is used as it is.
            let function = Function {
                name: self.name.clone(),
                description: function.get("description").and_then(Value::as_str).map(str::to_owned),
                parameters: function.get("parameters").cloned(),
                strict: function.get("strict").and_then(Value::as_bool),
            };
            return Ok((tool_definition(&function), function.strict));
        }
        let function = self.function(None)?;
        Ok((tool_definition(&function), function.strict))
    }

    /// The JSON Schema of the reply, Python's
    /// `convert_to_json_schema(schema, strict=strict)`: the title (the tool's
    /// name), the description, and the parameters of the schema's tool,
    /// closed when `strict` is `true`.
    fn json_schema(&self, strict: Option<bool>) -> Result<Value> {
        let function = match &self.source {
            // An OpenAI tool is used as it is, `strict` ignored.
            Source::Dict(dict)
                if dict.get("type").and_then(Value::as_str) == Some("function")
                    && dict.get("function").is_some_and(Value::is_object) =>
            {
                let function = dict.get("function").and_then(Value::as_object);
                Function {
                    name: self.name.clone(),
                    description: function
                        .and_then(|f| f.get("description"))
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    parameters: function.and_then(|f| f.get("parameters")).cloned(),
                    strict: None,
                }
            }
            _ => self.function(strict)?,
        };
        let mut schema = Map::new();
        schema.insert("title".into(), Value::String(function.name));
        if let Some(description) = function.description {
            schema.insert("description".into(), Value::String(description));
        }
        if let Some(Value::Object(parameters)) = function.parameters {
            schema.extend(parameters);
        }
        Ok(Value::Object(schema))
    }

    /// The `response_format` of `BaseChatOpenAI` for
    /// [`StructuredOutputMethod::JsonSchema`], Python's
    /// `_convert_to_openai_response_format(schema, strict=strict)`: the
    /// schema, its description, and its `strict` (`None` for a type, whose
    /// schema is always strict).
    fn openai_response_format(
        &self,
        strict: Option<bool>,
    ) -> Result<(OutputSchema, Option<String>, Option<bool>)> {
        let dict = match &self.source {
            Source::Typed { strict_schema, .. } => {
                let schema =
                    OutputSchema { name: self.name.clone(), schema: strict_schema.clone() };
                return Ok((schema, None, None));
            }
            Source::Dict(dict) => dict,
        };
        let text = |object: &Map<String, Value>, key: &str| {
            object.get(key).and_then(Value::as_str).map(str::to_owned)
        };
        let format = |object: &Map<String, Value>| {
            (
                OutputSchema {
                    name: text(object, "name").unwrap_or_default(),
                    schema: object.get("schema").cloned().unwrap_or(Value::Null),
                },
                text(object, "description"),
                // An absent `strict` is OpenAI's default, `false`.
                Some(object.get("strict").and_then(Value::as_bool).unwrap_or(false)),
            )
        };
        if dict.contains_key("name") && dict.contains_key("schema") {
            // Python wraps it as `{"type": "json_schema", "json_schema":
            // schema}` and keeps the schema's own `strict`: its conflict
            // check only looks at `schema["json_schema"]`, which such a
            // dictionary lacks, so an explicit `strict` is ignored here.
            return Ok(format(dict));
        }
        let strict =
            strict.or_else(|| dict.get("strict").and_then(Value::as_bool)).unwrap_or(false);
        let function = self.function(Some(strict))?;
        Ok((
            OutputSchema {
                name: function.name,
                schema: function.parameters.unwrap_or(Value::Null),
            },
            function.description,
            function.strict,
        ))
    }
}

/// The branches of Python's `convert_to_openai_function` for dictionaries.
fn dict_function(dict: &Map<String, Value>) -> Result<Function> {
    let text = |key: &str| dict.get(key).and_then(Value::as_str).map(str::to_owned);
    if let (Some(name), Some(input_schema)) = (text("name"), dict.get("input_schema")) {
        // An Anthropic tool.
        return Ok(Function {
            name,
            description: text("description"),
            parameters: Some(input_schema.clone()),
            strict: None,
        });
    }
    if let Some(name) = text("name") {
        // Already an OpenAI function.
        return Ok(Function {
            name,
            description: text("description"),
            parameters: dict.get("parameters").cloned(),
            strict: dict.get("strict").and_then(Value::as_bool),
        });
    }
    if let Some(title) = text("title") {
        // A JSON Schema with a title and a description.
        let mut rest = dict.clone();
        rest.remove("title");
        let description = rest.remove("description").and_then(|d| d.as_str().map(str::to_owned));
        let parameters = rest.contains_key("properties").then_some(Value::Object(rest));
        return Ok(Function { name: title, description, parameters, strict: None });
    }
    Err(unsupported_function(&Value::Object(dict.clone())))
}

fn unsupported_function(schema: &Value) -> Error {
    let is_schema = schema.get("type").is_some() || schema.get("properties").is_some();
    let text = repr_value(schema);
    Error::InvalidInput(if is_schema {
        format!(
            "Unsupported function\n\n{text}\n\nTo use a JSON schema as a function, it must have \
             a top-level 'title' key to be used as the function name."
        )
    } else {
        format!(
            "Unsupported function\n\n{text}\n\nFunctions must be passed in as Dict, \
             pydantic.BaseModel, or Callable. If they're a dict they must either be in OpenAI \
             function format or valid JSON schema with top-level 'title' key."
        )
    })
}

fn tool_definition(function: &Function) -> ToolDefinition {
    ToolDefinition {
        name: function.name.clone(),
        description: function.description.clone().unwrap_or_default(),
        parameters: function
            .parameters
            .clone()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
    }
}

fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Closes every object of a JSON Schema for OpenAI's strict mode, Python's
/// `_recursive_set_additional_properties_false`: an object with properties
/// requires them all, and an object with `required`, with empty
/// `properties`, or with `additionalProperties` gets
/// `"additionalProperties": false`; `anyOf`, `allOf`, `properties`, `items`,
/// `$defs` and `definitions` are walked.
pub fn set_additional_properties_false(schema: &mut Value) {
    let Value::Object(object) = schema else { return };
    if let Some(Value::Object(properties)) = object.get("properties")
        && !properties.is_empty()
    {
        let required = properties.keys().cloned().map(Value::String).collect();
        object.insert("required".into(), Value::Array(required));
    }
    let empty_properties =
        matches!(object.get("properties"), Some(Value::Object(p)) if p.is_empty());
    if object.contains_key("required")
        || empty_properties
        || object.contains_key("additionalProperties")
    {
        object.insert("additionalProperties".into(), Value::Bool(false));
    }
    for key in ["anyOf", "allOf"] {
        if let Some(Value::Array(children)) = object.get_mut(key) {
            children.iter_mut().for_each(set_additional_properties_false);
        }
    }
    if let Some(Value::Object(properties)) = object.get_mut("properties") {
        properties.values_mut().for_each(set_additional_properties_false);
    }
    if let Some(items) = object.get_mut("items") {
        set_additional_properties_false(items);
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(definitions)) = object.get_mut(key) {
            definitions.values_mut().for_each(set_additional_properties_false);
        }
    }
}

/// Options of [`with_structured_output`].
#[derive(Debug, Clone, Default)]
pub struct StructuredOutputOptions {
    /// Python's `method`; `None` is the model's default.
    pub method: Option<StructuredOutputMethod>,
    /// Python's `strict`.
    pub strict: Option<bool>,
}

impl StructuredOutputOptions {
    /// Sets the method.
    #[must_use]
    pub fn method(mut self, method: StructuredOutputMethod) -> Self {
        self.method = Some(method);
        self
    }

    /// Sets `strict`.
    #[must_use]
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }
}

/// What a model call returned with `include_raw=True`: the reply, the
/// parsed value (`None` when parsing failed or no tool was called), and the
/// parsing error.
#[derive(Debug)]
pub struct StructuredOutputResult<T> {
    /// The model's reply, Python's `raw`.
    pub raw: AiMessage,
    /// The parsed value, Python's `parsed`.
    pub parsed: Option<T>,
    /// Why parsing failed, Python's `parsing_error`. A refusal is an
    /// [`Error::ModelRefusal`].
    pub parsing_error: Option<Error>,
}

/// How the reply is parsed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Parse {
    /// The arguments of the first call to the tool, or nothing.
    Tool,
    /// The reply text as JSON.
    Json,
    /// `_oai_structured_outputs_parser` of a type: nothing when the model
    /// called a tool, the text otherwise.
    OpenAiTyped,
}

/// The request and parser of one structured call.
struct Plan {
    request: ChatRequest,
    parse: Parse,
    unforced: bool,
    unforced_admonition: Option<&'static str>,
    openai_refusals: bool,
}

/// A model whose replies are parsed into a schema, from
/// [`with_structured_output`]. Its output is `None` when function calling
/// was used and the model called no tool, as in Python.
pub struct StructuredOutput<T> {
    model: Arc<dyn ChatModel>,
    schema: StructuredSchema,
    options: StructuredOutputOptions,
    bound: ChatRequest,
    output: PhantomData<fn() -> T>,
}

impl<T> Clone for StructuredOutput<T> {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            schema: self.schema.clone(),
            options: self.options.clone(),
            bound: self.bound.clone(),
            output: PhantomData,
        }
    }
}

/// LangChain's `model.with_structured_output(schema, method=..., strict=...)`.
/// The method, tool choice and `strict` handling follow the model's
/// [`structured_output_style`](ChatModel::structured_output_style). Use
/// `T = serde_json::Value` for a dictionary schema, as Python returns a
/// `dict`, and [`StructuredOutput::include_raw`] for Python's
/// `include_raw=True`.
///
/// Errors Python raises when the runnable is built (an unknown method,
/// `strict` with JSON mode, conflicting `strict` values) are returned here
/// for the model's default request, and again from each call.
pub fn with_structured_output<T>(
    model: Arc<dyn ChatModel>,
    schema: StructuredSchema,
    options: StructuredOutputOptions,
) -> Result<StructuredOutput<T>> {
    let structured = StructuredOutput {
        model,
        schema,
        options,
        bound: ChatRequest::default(),
        output: PhantomData,
    };
    structured.plan(Vec::new())?;
    Ok(structured)
}

impl<T> StructuredOutput<T> {
    /// Sends every call with the settings of `request` (temperature,
    /// configurable values, extra tools for JSON schema, ...); its messages
    /// are ignored, and the structured output settings win. Python's
    /// `**kwargs` and `tools=`.
    #[must_use]
    pub fn bind(mut self, request: ChatRequest) -> Self {
        self.bound = ChatRequest { messages: Vec::new(), ..request };
        self
    }

    /// Sends every call with these configurable values, Python's
    /// `with_config(configurable=...)`.
    #[must_use]
    pub fn with_configurable(mut self, configurable: Map<String, Value>) -> Self {
        self.bound.configurable.extend(configurable);
        self
    }

    /// Returns the reply, the parsed value and the parsing error instead of
    /// failing on a parsing error, Python's `include_raw=True`.
    pub fn include_raw(self) -> StructuredOutputWithRaw<T> {
        StructuredOutputWithRaw { inner: self }
    }

    /// The request of a call and how to parse its reply.
    fn plan(&self, messages: Vec<Message>) -> Result<Plan> {
        let mut request = ChatRequest { messages, ..self.bound.clone() };
        let style = self.model.structured_output_style(&request);
        let mut unsupported = Vec::new();
        if style.method_unsupported
            && let Some(method) = self.options.method
        {
            unsupported.push(format!("'method': '{}'", method.as_str()));
        }
        if style.strict_unsupported
            && let Some(strict) = self.options.strict
        {
            unsupported.push(format!("'strict': {}", py_bool(strict)));
        }
        if !unsupported.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Received unsupported arguments {{{}}}",
                unsupported.join(", ")
            )));
        }
        let strict = self.options.strict;
        let requested = self.options.method.unwrap_or(style.default_method);
        if style.warn_strict_outside_function_calling
            && strict.is_some()
            && requested != StructuredOutputMethod::FunctionCalling
        {
            tracing::warn!(
                "The 'strict' parameter only applies to method='function_calling'; it is \
                 ignored for method='{}'.",
                requested.as_str()
            );
        }
        let method = style.resolve(self.options.method)?;
        let parse = match method {
            StructuredOutputMethod::FunctionCalling => {
                if let Some(message) = style.typed_function_calling_error
                    && self.schema.is_typed()
                {
                    return Err(Error::InvalidInput(message.into()));
                }
                let (tool, tool_strict) = self.schema.tool()?;
                request.tool_choice = match style.tool_choice {
                    StructuredToolChoice::Any => Some(ToolChoice::Any),
                    StructuredToolChoice::Named => Some(ToolChoice::Tool(tool.name.clone())),
                    StructuredToolChoice::Unforced | StructuredToolChoice::Auto => None,
                };
                request.tools = vec![tool];
                if style.strict_tools {
                    request.strict = strict.or(tool_strict);
                }
                if let Some(parallel) = style.parallel_tool_calls {
                    request.parallel_tool_calls = Some(parallel);
                }
                if style.openai_response_format && strict.is_none() {
                    // `BaseChatOpenAI.with_structured_output`'s private
                    // `_leave_strict_unset` kwarg: the Responses API keeps
                    // its implicit strict mode for this tool.
                    let provider = self.model.provider().to_owned();
                    let options = request
                        .provider_options
                        .entry(provider)
                        .or_insert_with(|| Value::Object(serde_json::Map::new()));
                    if let Value::Object(options) = options {
                        options.insert(LEAVE_STRICT_UNSET.into(), Value::Bool(true));
                    }
                }
                Parse::Tool
            }
            StructuredOutputMethod::JsonMode => {
                if self.options.strict.is_some() && style.strict_rejected_with_json_mode {
                    return Err(Error::InvalidInput(
                        "Argument `strict` is not supported with `method`='json_mode'".into(),
                    ));
                }
                request.json_mode = true;
                Parse::Json
            }
            StructuredOutputMethod::JsonSchema => {
                let strict = strict.filter(|s| !(style.strict_true_ignored && *s));
                if style.typed_plain_schema
                    && let Source::Typed { description, plain, .. } = &self.schema.source
                {
                    request.output_schema = Some(OutputSchema {
                        name: self.schema.name.clone(),
                        schema: plain.clone(),
                    });
                    request.output_schema_description.clone_from(description);
                    request.output_schema_strict = None;
                } else if style.dict_schema_as_given
                    && let Source::Dict(dict) = &self.schema.source
                {
                    request.output_schema = Some(OutputSchema {
                        name: self.schema.name.clone(),
                        schema: Value::Object(dict.clone()),
                    });
                    request.output_schema_description = None;
                    request.output_schema_strict = None;
                } else if style.openai_response_format {
                    let strict = style.forced_strict.or(strict.filter(|_| style.strict_schema));
                    let (schema, description, schema_strict) =
                        self.schema.openai_response_format(strict)?;
                    request.output_schema = Some(schema);
                    request.output_schema_description = description;
                    request.output_schema_strict = schema_strict;
                    if style.strict_tools {
                        // `tools=` of `BaseChatOpenAI`'s JSON schema method.
                        request.strict = strict;
                    }
                } else {
                    let strict = style.forced_strict.or(strict.filter(|_| style.strict_schema));
                    let schema = self.schema.json_schema(strict)?;
                    let name = schema
                        .get("title")
                        .and_then(Value::as_str)
                        .map_or_else(|| self.schema.name.clone(), str::to_owned);
                    request.output_schema = Some(OutputSchema { name, schema });
                    request.output_schema_strict = strict;
                    request.output_schema_unnamed = style.unnamed_schema;
                }
                if style.openai_refusals && self.schema.is_typed() {
                    Parse::OpenAiTyped
                } else {
                    Parse::Json
                }
            }
        };
        let unforced = method == StructuredOutputMethod::FunctionCalling
            && style.tool_choice == StructuredToolChoice::Unforced;
        Ok(Plan {
            request,
            parse,
            unforced,
            unforced_admonition: style.unforced_admonition,
            openai_refusals: style.openai_refusals,
        })
    }

    /// Calls the model; a reply without tool calls is an error where the
    /// tool call is not forced.
    async fn call(&self, plan: &Plan) -> Result<AiMessage> {
        let reply = super::invoke_chat_model(&*self.model, &plan.request).await?;
        if plan.unforced {
            if let Some(admonition) = plan.unforced_admonition {
                if reply.tool_calls().next().is_none() {
                    return Err(Error::Parse(admonition.to_owned()));
                }
                return Ok(reply);
            }
            let refused = reply.response_metadata.get("stop_reason").and_then(Value::as_str)
                == Some("refusal");
            if reply.tool_calls().next().is_none() && !refused {
                return Err(Error::Parse(thinking_admonition(self.model.model_name())));
            }
        }
        Ok(reply)
    }
}

/// `ChatAnthropic`'s warning and error when the tool call cannot be forced.
fn thinking_admonition(model: &str) -> String {
    format!(
        "You are attempting to use structured output via forced tool calling, which is not \
         supported when `thinking` is enabled or on {model}. This method will raise an \
         OutputParserException if tool calls are not generated. Consider \
         `method='json_schema'`, disabling `thinking` where supported, or adjusting your \
         prompt to ensure the tool is called."
    )
}

/// `_raise_on_refusal` of `langchain_openai`: the text of the first
/// refusal block of the reply's standard content (a
/// [`ContentBlock::Refusal`](crate::messages::ContentBlock::Refusal), then a
/// truthy `additional_kwargs["refusal"]`) alone, the default message for an
/// empty one, or a content filter.
fn raise_on_openai_refusal(reply: &AiMessage) -> Result<()> {
    let block = reply.content.iter().find_map(|block| match block {
        crate::messages::ContentBlock::Refusal(r) => Some(Value::String(r.refusal.clone())),
        _ => None,
    });
    let kwarg = || {
        reply
            .additional_kwargs
            .get("refusal")
            .filter(|refusal| crate::utils::python::truthy(refusal))
            .cloned()
    };
    if let Some(refusal) = block.or_else(kwarg) {
        return Err(if crate::utils::python::truthy(&refusal) {
            Error::model_refusal(crate::utils::python::str_value(&refusal), Some(reply.clone()))
        } else {
            Error::model_refusal(crate::error::MODEL_REFUSAL_MESSAGE, Some(reply.clone()))
        });
    }
    let metadata = &reply.response_metadata;
    let finish_reason = metadata.get("finish_reason").and_then(Value::as_str);
    let incomplete_reason =
        metadata.get("incomplete_details").and_then(|d| d.get("reason")).and_then(Value::as_str);
    if finish_reason == Some("content_filter") || incomplete_reason == Some("content_filter") {
        return Err(Error::model_refusal(
            "Model output was stopped by a content filter",
            Some(reply.clone()),
        ));
    }
    Ok(())
}

impl<T: DeserializeOwned> StructuredOutput<T> {
    fn parse(&self, plan: &Plan, reply: &AiMessage) -> Result<Option<T>> {
        if plan.openai_refusals {
            raise_on_openai_refusal(reply)?;
        }
        raise_if_refused(reply)?;
        let value = match plan.parse {
            // `PydanticToolsParser(first_tool_only=True)`: the first call,
            // which must be to the schema's tool.
            Parse::Tool if self.schema.is_typed() => {
                let Some(call) = reply.tool_calls().next() else { return Ok(None) };
                if !call.args.is_object() {
                    return Err(Error::InvalidInput(format!(
                        "Tool arguments must be specified as a dict, received: {}",
                        crate::utils::python::str_value(&call.args)
                    )));
                }
                if call.name != self.schema.name {
                    return Err(self.unknown_tool(&call.name));
                }
                call.args.clone()
            }
            // `JsonOutputKeyToolsParser(first_tool_only=True)`: the first
            // call to the schema's tool.
            Parse::Tool => {
                let call = reply.tool_calls().find(|call| call.name == self.schema.name);
                match call {
                    None => return Ok(None),
                    Some(call) => call.args.clone(),
                }
            }
            Parse::OpenAiTyped if reply.tool_calls().next().is_some() => return Ok(None),
            Parse::OpenAiTyped | Parse::Json => {
                let text = reply.text();
                let text = text.trim();
                crate::output_parsers::parse_json_markdown(text)
                    .map_err(|_| Error::Parse(format!("Invalid json output: {text}")))?
            }
        };
        crate::utils::python::from_value(value).map(Some).map_err(|e| Error::Parse(e.to_string()))
    }
}

impl<T: DeserializeOwned + Send> Runnable for StructuredOutput<T> {
    type Input = Vec<Message>;
    type Output = Option<T>;

    async fn invoke(&self, input: Vec<Message>) -> Result<Option<T>> {
        let plan = self.plan(input)?;
        let reply = self.call(&plan).await?;
        self.parse(&plan, &reply)
    }
}

impl<T: DeserializeOwned> StructuredOutput<T> {
    /// `PydanticToolsParser`'s error for a call to another tool.
    fn unknown_tool(&self, name: &str) -> Error {
        Error::Parse(format!(
            "Unknown tool type: {}. Available tools: {}",
            crate::utils::python::repr_str(name),
            self.schema.name
        ))
    }

    /// The parser's `parse_result(..., partial=True)` on the reply so far:
    /// the parsed value (compared between chunks, as Python compares
    /// results) and its conversion, or `None` while nothing parses.
    fn parse_partial(&self, plan: &Plan, reply: &AiMessage) -> Result<Option<(Value, T)>> {
        raise_if_refused(reply)?;
        // The tool calls of an `AIMessageChunk`: arguments parsed with
        // `parse_partial_json` (none is `{}`), calls whose arguments are not
        // an object left out.
        let calls = || {
            reply.content.iter().filter_map(|block| match block {
                ContentBlock::ToolCall(call) => Some((call.name.as_str(), call.args.clone())),
                ContentBlock::InvalidToolCall { name, args, .. } => {
                    let parsed = if args.is_empty() {
                        Ok(Value::Object(Map::new()))
                    } else {
                        parse_partial_json(args)
                    };
                    match parsed {
                        Ok(value) if crate::utils::python::is_dict(&value) => {
                            Some((name.as_str(), value))
                        }
                        _ => None,
                    }
                }
                _ => None,
            })
        };
        let value = match plan.parse {
            Parse::Tool if self.schema.is_typed() => {
                let Some((name, args)) = calls().next() else { return Ok(None) };
                if name != self.schema.name {
                    return Err(self.unknown_tool(name));
                }
                args
            }
            Parse::Tool => match calls().find(|(name, _)| *name == self.schema.name) {
                Some((_, args)) => args,
                None => return Ok(None),
            },
            Parse::OpenAiTyped if calls().next().is_some() => return Ok(None),
            Parse::OpenAiTyped | Parse::Json => match parse_partial_value(reply.text().trim()) {
                Some(value) => value,
                None => return Ok(None),
            },
        };
        // A partial value the type does not accept yet is skipped, as a
        // Pydantic parser returns `None` for a partial object that fails
        // validation.
        Ok(crate::utils::python::from_value::<T>(value.clone()).ok().map(|parsed| (value, parsed)))
    }
}

impl<T: DeserializeOwned + Send + 'static> StreamRunnable for StructuredOutput<T> {
    type Chunk = T;

    /// Python's `(llm | output_parser).stream(...)`: each new partial
    /// result while the reply streams. Refusals are raised from the chunk
    /// that carries them. Where the tool call is not forced, the reply is
    /// collected and checked first (a `RunnableLambda` does not stream), so
    /// at most one result comes.
    async fn stream(&self, input: Vec<Message>) -> Result<BoxStream<'static, Result<T>>> {
        let plan = self.plan(input)?;
        let this = self.clone();
        if plan.unforced {
            let reply = self.call(&plan).await?;
            let parsed = this.parse_partial(&plan, &reply)?;
            return Ok(futures::stream::iter(parsed.map(|(_, value)| Ok(value))).boxed());
        }
        let chunks = self.model.stream(&plan.request).await?;
        let state = (chunks, MessageAccumulator::default(), None::<Value>, this, plan);
        Ok(futures::stream::unfold(Some(state), |state| async move {
            let (mut chunks, mut accumulator, mut previous, this, plan) = state?;
            loop {
                let chunk = match chunks.next().await? {
                    Ok(chunk) => chunk,
                    Err(error) => return Some((Err(error), None)),
                };
                if plan.openai_refusals {
                    let alone = AiMessage {
                        additional_kwargs: chunk.additional_kwargs.clone(),
                        response_metadata: chunk.response_metadata.clone(),
                        ..AiMessage::default()
                    };
                    if let Err(error) = raise_on_openai_refusal(&alone) {
                        return Some((Err(error), None));
                    }
                }
                if let Err(error) = accumulator.push(chunk) {
                    return Some((Err(error), None));
                }
                let reply = accumulator.clone().finish();
                match this.parse_partial(&plan, &reply) {
                    Err(error) => return Some((Err(error), None)),
                    Ok(None) => {}
                    Ok(Some((value, _))) if previous.as_ref() == Some(&value) => {}
                    Ok(Some((value, parsed))) => {
                        previous = Some(value);
                        return Some((
                            Ok(parsed),
                            Some((chunks, accumulator, previous, this, plan)),
                        ));
                    }
                }
            }
        })
        .boxed())
    }
}

/// [`StructuredOutput`] with Python's `include_raw=True`.
pub struct StructuredOutputWithRaw<T> {
    inner: StructuredOutput<T>,
}

impl<T> Clone for StructuredOutputWithRaw<T> {
    fn clone(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl<T: DeserializeOwned + Send> Runnable for StructuredOutputWithRaw<T> {
    type Input = Vec<Message>;
    type Output = StructuredOutputResult<T>;

    async fn invoke(&self, input: Vec<Message>) -> Result<StructuredOutputResult<T>> {
        let plan = self.inner.plan(input)?;
        let raw = self.inner.call(&plan).await?;
        Ok(match self.inner.parse(&plan, &raw) {
            Ok(parsed) => StructuredOutputResult { raw, parsed, parsing_error: None },
            Err(error) => StructuredOutputResult { raw, parsed: None, parsing_error: Some(error) },
        })
    }
}

impl<T: DeserializeOwned + Send + 'static> StreamRunnable for StructuredOutputWithRaw<T> {
    type Chunk = StructuredOutputResult<T>;

    /// Python's stream of `RunnableMap(raw=llm) | parser_with_fallback`:
    /// the fallbacks do not stream, so the one result comes at the end.
    async fn stream(
        &self,
        input: Vec<Message>,
    ) -> Result<BoxStream<'static, Result<StructuredOutputResult<T>>>> {
        let result = self.invoke(input).await?;
        Ok(futures::stream::once(async move { Ok(result) }).boxed())
    }
}
