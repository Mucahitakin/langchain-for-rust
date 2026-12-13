//! What LangChain Python's `BaseChatModel._get_llm_string` returns for the
//! models built on [`ChatOpenAi`](crate::ChatOpenAi), for
//! [`ChatModel::llm_string`](langchain_core::ChatModel::llm_string).
//!
//! An integration takes the constructor arguments of its Python class from
//! [`ChatOpenAi::constructor_arguments`](crate::ChatOpenAi::constructor_arguments),
//! applies the class's defaults and validators with the methods of
//! [`Arguments`], and adds the keyword arguments of the call, as the class's
//! `bind_tools` and `with_structured_output` bind them, with a [`Binding`].
//! Everything that Python would write differently for two requests that are
//! the same here gives `None`.

use langchain_core::language_models::{
    ChatRequest, LEAVE_STRICT_UNSET, SerializedModel, ToolChoice, params_llm_string, python_float,
    set_additional_properties_false,
};
use serde_json::{Map, Value, json};

use crate::chat_models::responses::request::WELL_KNOWN_TOOLS;
use crate::{CUSTOM_TOOL, DEFER_LOADING, SERVER_TOOLS};

/// Looks up an environment variable.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The variables of this process.
pub fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// The fields of `BaseChatOpenAI` that are serialized.
const BASE_FIELDS: &[&str] = &[
    "model_name",
    "temperature",
    "openai_api_base",
    "openai_organization",
    "openai_proxy",
    "request_timeout",
    "stream_usage",
    "max_retries",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "streaming",
    "n",
    "top_p",
    "max_tokens",
    "reasoning_effort",
    "reasoning",
    "verbosity",
    "tiktoken_model_name",
    "default_headers",
    "default_query",
    "stop",
    "extra_body",
    "include_response_headers",
    "disabled_params",
    "context_management",
    "include",
    "prompt_cache_options",
    "service_tier",
    "store",
    "truncation",
    "use_previous_response_id",
    "use_responses_api",
    "output_version",
];

/// The fields of every class whose type is `float`.
const FLOATS: &[&str] =
    &["temperature", "presence_penalty", "frequency_penalty", "top_p", "request_timeout"];

/// Fields of every class whose default is `False`.
const FALSE_BY_DEFAULT: &[&str] =
    &["streaming", "include_response_headers", "use_previous_response_id"];

/// `_RESPONSES_API_ONLY_PREFIXES`
const RESPONSES_ONLY_PREFIXES: &[&str] =
    &["gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro", "gpt-5.6-sol"];

/// The parameters of the `openai` SDK's `chat.completions.create` and
/// `responses.create` that are not fields of `BaseChatOpenAI`. Python can
/// only send others in `extra_body`.
const SDK_PARAMETERS: &[&str] = &[
    "audio",
    "background",
    "conversation",
    "extra_headers",
    "extra_query",
    "function_call",
    "functions",
    "instructions",
    "max_completion_tokens",
    "max_output_tokens",
    "max_tool_calls",
    "metadata",
    "modalities",
    "moderation",
    "parallel_tool_calls",
    "prediction",
    "previous_response_id",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_retention",
    "response_format",
    "safety_identifier",
    "stream_options",
    "text",
    "timeout",
    "tool_choice",
    "tools",
    "user",
    "web_search_options",
];

/// `exclude_if_none` of `BaseChatOpenAI._default_params`, without `stop`.
const DEFAULT_PARAMS: &[&str] = &[
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "top_p",
    "logprobs",
    "top_logprobs",
    "logit_bias",
    "max_tokens",
    "extra_body",
    "n",
    "temperature",
    "reasoning_effort",
    "reasoning",
    "verbosity",
    "context_management",
    "include",
    "prompt_cache_options",
    "service_tier",
    "truncation",
    "store",
];

/// The fields of a Python chat model, by Python's field names. `null` is
/// `None`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Arguments(Map<String, Value>);

impl Arguments {
    /// Arguments by field name.
    pub fn new(values: Map<String, Value>) -> Self {
        Self(values)
    }

    /// The field `name`, unless it is absent or `None`.
    pub fn get(&self, name: &str) -> Option<&Value> {
        self.0.get(name).filter(|v| !v.is_null())
    }

    /// The field `name`, `null` when absent.
    pub fn value(&self, name: &str) -> Value {
        self.0.get(name).cloned().unwrap_or(Value::Null)
    }

    /// Takes the field `name` out, unless it is absent or `None`.
    pub fn take(&mut self, name: &str) -> Option<Value> {
        self.0.shift_remove(name).filter(|v| !v.is_null())
    }

    /// Sets the field `name`.
    #[must_use]
    pub fn set(mut self, name: &str, value: impl Into<Value>) -> Self {
        self.0.insert(name.to_owned(), value.into());
        self
    }

    /// Gives the field `from` the name `to`.
    #[must_use]
    pub fn rename(mut self, from: &str, to: &str) -> Self {
        match self.0.shift_remove(from) {
            Some(value) => self.set(to, value),
            None => self,
        }
    }

    /// The default of the field `name`.
    #[must_use]
    pub fn or(self, name: &str, default: impl Into<Value>) -> Self {
        if self.0.contains_key(name) { self } else { self.set(name, default) }
    }

    /// `default_factory=from_env(variable, default=None)`
    #[must_use]
    pub fn or_env(self, name: &str, variable: &str, env: Env<'_>) -> Self {
        match env(variable) {
            Some(value) => self.or(name, value),
            None => self,
        }
    }

    /// Drops `base_url` (see [`base_url`](Self::base_url)), moves the
    /// arguments the class does not declare to `model_kwargs`
    /// (`build_extra`) and makes the numbers of float fields floats.
    #[must_use]
    pub fn declare(self, fields: &[&str]) -> Self {
        let this = self.rename(EXPLICIT_RETRIES, "max_retries");
        let mut model_kwargs = match this.0.get("model_kwargs") {
            Some(Value::Object(map)) => map.clone(),
            _ => Map::new(),
        };
        let mut declared = Map::new();
        for (name, value) in this.0 {
            // The client's address, where the class has no field for it.
            if name == "model_kwargs" || name == "base_url" {
                continue;
            }
            if !fields.contains(&name.as_str()) {
                model_kwargs.insert(name, value);
                continue;
            }
            let value = match value.as_f64() {
                Some(number) if FLOATS.contains(&name.as_str()) => Value::from(number),
                _ => value,
            };
            declared.insert(name, value);
        }
        declared.insert("model_kwargs".into(), Value::Object(model_kwargs));
        Self(declared)
    }

    /// Moves `base_url` to `field`: the address given, unless it is
    /// `integration_default` (this crate's default, Python's "not given"),
    /// else the first non-empty of `variables`, else `default`. `None` when
    /// the LangSmith gateway of the environment would decide it.
    pub fn base_url(
        mut self,
        field: &str,
        integration_default: &str,
        variables: &[&str],
        default: Option<&str>,
        env: Env<'_>,
    ) -> Option<Self> {
        let given = self.take("base_url").filter(|url| url != integration_default);
        // One given by its own name is explicit, whatever its value.
        if self.get(field).is_some() {
            return Some(self);
        }
        let value = given.or_else(|| {
            variables.iter().find_map(|v| env(v).filter(|v| !v.is_empty())).map(Value::from)
        });
        match value {
            Some(value) => Some(self.set(field, value)),
            None if gateway_enabled(env) => None,
            None => Some(match default {
                Some(default) => self.set(field, default),
                None => self,
            }),
        }
    }

    /// The fields and validators of `BaseChatOpenAI` itself, for a class
    /// that also declares `more` fields. Body fields that are neither fields
    /// nor parameters of the `openai` SDK become `extra_body`. `None` for a
    /// `logit_bias`, whose integer keys JSON cannot hold.
    pub fn base_chat_openai(mut self, more: &[&str], env: Env<'_>) -> Option<Self> {
        let fields: Vec<&str> = BASE_FIELDS.iter().chain(more).copied().collect();
        // The SDK's own default, which `max_retries=None` leaves in place.
        if self.0.get("max_retries") == Some(&json!(SDK_MAX_RETRIES)) {
            self.0.shift_remove("max_retries");
        }
        self = self.unknown_to_extra_body(&fields)?.declare(&fields);
        if self.get("logit_bias").is_some() {
            return None;
        }
        let model = self.get("model_name").and_then(Value::as_str).unwrap_or("").to_owned();
        // `validate_temperature`
        let lower = model.to_lowercase();
        if lower.starts_with("o1") {
            self = self.or("temperature", 1.0);
        }
        let effort = self.get("reasoning").and_then(|r| r.get("effort")).and_then(Value::as_str);
        if lower.starts_with("gpt-5")
            && !lower.contains("chat")
            && self.get("reasoning_effort").and_then(Value::as_str) != Some("none")
            && effort != Some("none")
            && self.get("temperature").and_then(Value::as_f64) != Some(1.0)
        {
            self.0.shift_remove("temperature");
        }
        self = self.or_env("output_version", "LC_OUTPUT_VERSION", env);
        // `_infer_use_responses_api`
        let responses = self.get("output_version").and_then(Value::as_str) == Some("responses/v1")
            || ["context_management", "include", "reasoning", "truncation"]
                .iter()
                .any(|name| self.get(name).is_some())
            || self.get("use_previous_response_id") == Some(&Value::Bool(true))
            || RESPONSES_ONLY_PREFIXES.iter().any(|prefix| model.starts_with(prefix))
            || model.contains("codex");
        if responses && self.get("use_responses_api").is_none() {
            self = self.set("use_responses_api", true);
        }
        Some(self)
    }

    /// Moves what the `openai` SDK does not take to `extra_body`.
    fn unknown_to_extra_body(mut self, fields: &[&str]) -> Option<Self> {
        let known = |name: &str| {
            fields.contains(&name)
                || SDK_PARAMETERS.contains(&name)
                || ["model_kwargs", "base_url", EXPLICIT_RETRIES].contains(&name)
        };
        let unknown: Vec<String> = self.0.keys().filter(|name| !known(name)).cloned().collect();
        if unknown.is_empty() {
            return Some(self);
        }
        let mut body = match self.take("extra_body") {
            None => Map::new(),
            Some(Value::Object(body)) => body,
            Some(_) => return None,
        };
        for name in unknown {
            if let Some(value) = self.0.shift_remove(&name) {
                body.entry(name).or_insert(value);
            }
        }
        Some(self.set("extra_body", body))
    }

    /// The `openai-organization` header as the `openai_organization` field,
    /// which Python's client sends as that header.
    #[must_use]
    pub fn organization_from_headers(mut self) -> Self {
        let Some(Value::Object(mut headers)) = self.take("default_headers") else { return self };
        let organization = headers.shift_remove("openai-organization");
        if !headers.is_empty() {
            self = self.set("default_headers", headers);
        }
        match organization {
            Some(value) => self.set("openai_organization", value),
            None => self,
        }
    }

    /// `openai_organization or OPENAI_ORG_ID or OPENAI_ORGANIZATION`
    #[must_use]
    pub fn organization_from_env(self, env: Env<'_>) -> Self {
        if self.get("openai_organization").is_some_and(|v| v != "") {
            return self;
        }
        let set = |name| env(name).filter(|v: &String| !v.is_empty());
        // The last one is kept even when it is empty.
        match set("OPENAI_ORG_ID").or_else(|| env("OPENAI_ORGANIZATION")) {
            Some(value) => self.set("openai_organization", value),
            None => self,
        }
    }

    /// `BaseChatOpenAI._identifying_params`
    pub fn base_chat_openai_params(&self) -> Map<String, Value> {
        let mut params = Map::new();
        params.insert("model_name".into(), self.value("model_name"));
        params.insert("model".into(), self.value("model_name"));
        params.insert("stream".into(), self.get("streaming").cloned().unwrap_or(false.into()));
        for name in DEFAULT_PARAMS {
            if let Some(value) = self.get(name) {
                params.insert((*name).to_owned(), value.clone());
            }
        }
        if let Some(stop) = self.get("stop").filter(|s| **s != json!([]) && **s != json!("")) {
            params.insert("stop".into(), stop.clone());
        }
        params.extend(self.model_kwargs());
        params
    }

    /// The `model_kwargs` field.
    pub fn model_kwargs(&self) -> Map<String, Value> {
        match self.get("model_kwargs") {
            Some(Value::Object(map)) => map.clone(),
            _ => Map::new(),
        }
    }

    /// The serialized model of the class: every field that is set, without
    /// falsy ones at their default (`_is_field_useful`).
    pub fn serialized(self, namespace: &[&str], class: &str) -> SerializedModel {
        let mut model = SerializedModel::new(namespace, class);
        for (name, value) in self.0 {
            let default = value.is_null()
                || (value == false && FALSE_BY_DEFAULT.contains(&name.as_str()))
                || (name == "model_kwargs" && value == json!({}));
            if !default {
                model = model.field(&name, Some(value));
            }
        }
        model
    }
}

/// The name under which an explicit `max_retries` is kept apart from the one
/// of the client settings, whose default may mean "not given".
pub(crate) const EXPLICIT_RETRIES: &str = "max_retries=";

/// `max_retries` of the `openai` SDK.
const SDK_MAX_RETRIES: u32 = 2;

/// `_resolve_gateway_base_url`: whether `LANGSMITH_GATEWAY` is on.
fn gateway_enabled(env: Env<'_>) -> bool {
    env("LANGSMITH_GATEWAY").is_some_and(|value| {
        !matches!(value.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "no")
    })
}

/// How a class's `bind_tools` turns a `tool_choice` string into the one it
/// binds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// `BaseChatOpenAI`: the name of a tool becomes a dictionary, as does
    /// the type of a hosted tool; `any` becomes `required`.
    BaseOpenAi,
    /// The name of a tool becomes a dictionary; other strings are kept.
    ToolNames,
    /// Every string but these becomes a dictionary naming a tool.
    Keywords(&'static [&'static str]),
    /// Every string is kept.
    Unchanged,
}

/// What a class's `bind_tools` does with `strict`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strict {
    /// Passes it to `convert_to_openai_tool`.
    InTools,
    /// Binds it as a keyword argument.
    Bound,
    /// Drops it.
    Dropped,
}

/// The `response_format` of a class's `with_structured_output` with
/// `method="json_schema"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SchemaFormat {
    /// None, or one that depends on how the schema was given
    /// (`_convert_to_openai_response_format`).
    Unknown,
    /// `{"type": "json_schema", "json_schema": {"name", "schema", "strict"?}}`
    Named,
    /// `{"type": "json_schema", "json_schema": {"schema"}}`
    Unnamed,
    /// `{"type": "json_object", "schema"}`
    JsonObject,
}

/// How a class's `bind_tools` and `with_structured_output` write the
/// keyword arguments of a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Binding {
    /// How `tool_choice` strings are bound.
    pub choice: Choice,
    /// Whether `any` is first turned into `required`.
    pub any_is_required: bool,
    /// Whether a `tool_choice` that names no tool is an error.
    pub choice_must_exist: bool,
    /// Whether `tool_choice` is bound with every tool list, `None` included.
    pub choice_always: bool,
    /// What becomes of `strict`.
    pub strict: Strict,
    /// How an output schema is bound.
    pub schema: SchemaFormat,
}

impl Binding {
    /// `BaseChatOpenAI`
    pub const BASE_OPENAI: Self = Self {
        choice: Choice::BaseOpenAi,
        any_is_required: true,
        choice_must_exist: false,
        choice_always: false,
        strict: Strict::InTools,
        schema: SchemaFormat::Unknown,
    };

    /// `ChatGroq`, and what most classes with their own `bind_tools` do.
    pub const KEYWORDS: Self = Self {
        choice: Choice::Keywords(&["auto", "none", "required"]),
        any_is_required: true,
        choice_must_exist: false,
        choice_always: false,
        strict: Strict::Bound,
        schema: SchemaFormat::Unknown,
    };

    /// The keyword arguments of `call`, whose provider options are those of
    /// `provider`.
    pub fn kwargs(&self, call: &ChatRequest, provider: &str) -> Option<Map<String, Value>> {
        let base_openai = self.choice == Choice::BaseOpenAi;
        let mut kwargs = Map::new();
        let mut deferred: &[Value] = &[];
        let mut server_tools: &[Value] = &[];
        if let Some(options) = call.provider_options.get(provider) {
            for (name, value) in options.as_object()? {
                match (name.as_str(), value) {
                    (DEFER_LOADING, Value::Array(names)) => deferred = names,
                    (SERVER_TOOLS, Value::Array(tools)) => server_tools = tools,
                    (DEFER_LOADING | SERVER_TOOLS, Value::Null) => {}
                    (DEFER_LOADING | SERVER_TOOLS | "logit_bias", _) => return None,
                    (LEAVE_STRICT_UNSET, _) if !base_openai => {}
                    _ => {
                        kwargs.insert(name.clone(), value.clone());
                    }
                }
            }
        }
        if call.tools.is_empty() && server_tools.is_empty() {
            if call.strict.is_some() || !deferred.is_empty() {
                return None;
            }
        } else {
            let mut tools = self.tools(call, deferred)?;
            tools.extend(server_tools.iter().cloned());
            kwargs.insert("tools".into(), Value::Array(tools));
            if let (Strict::Bound, Some(strict)) = (self.strict, call.strict) {
                kwargs.insert("strict".into(), strict.into());
            }
        }
        let choice = match &call.tool_choice {
            Some(choice) => Some(self.tool_choice(choice, call, server_tools)?),
            None if self.choice_always && kwargs.contains_key("tools") => Some(Value::Null),
            None => None,
        };
        if let Some(choice) = choice {
            kwargs.insert("tool_choice".into(), choice);
        }
        if let Some(format) = self.response_format(call, base_openai)? {
            kwargs.insert("response_format".into(), format);
        }
        let set = [
            ("temperature", call.temperature.map(python_float)),
            ("max_tokens", call.max_tokens.map(Value::from)),
            ("parallel_tool_calls", call.parallel_tool_calls.map(Value::from)),
            ("logprobs", call.logprobs.map(Value::from)),
            ("top_logprobs", call.top_logprobs.map(Value::from)),
            ("reasoning_effort", call.reasoning_effort.clone().map(Value::from)),
        ];
        kwargs.extend(set.into_iter().filter_map(|(name, v)| v.map(|v| (name.to_owned(), v))));
        Some(kwargs)
    }

    /// `convert_to_openai_tool` of every tool.
    fn tools(&self, call: &ChatRequest, deferred: &[Value]) -> Option<Vec<Value>> {
        let base_openai = self.choice == Choice::BaseOpenAi;
        if !deferred.is_empty() && !base_openai {
            return None;
        }
        // The tool of a schema with its own `strict`: whether its parameters
        // were closed depends on where `strict` came from.
        let own_strict = call
            .provider_options
            .values()
            .any(|o| o.get(LEAVE_STRICT_UNSET) == Some(&Value::Bool(true)))
            || (!base_openai && one_forced_tool(call));
        if own_strict && call.strict.is_some() {
            return None;
        }
        let strict = call.strict.filter(|_| self.strict == Strict::InTools);
        call.tools
            .iter()
            .map(|tool| {
                // A schema without a description has none in Python when it
                // is a dictionary, and an empty one when it is a class.
                if tool.description.is_empty() {
                    return None;
                }
                let mut parameters = tool.parameters.clone();
                let mut function = json!({"name": tool.name, "description": tool.description});
                if strict == Some(true) {
                    set_additional_properties_false(&mut parameters);
                }
                function["parameters"] = parameters;
                if let Some(strict) = strict {
                    function["strict"] = strict.into();
                }
                let mut formatted = json!({"type": "function", "function": function});
                let extras = call.extras_of(&tool.name);
                if extras.is_some_and(|e| e.contains_key(CUSTOM_TOOL)) {
                    return None;
                }
                if base_openai {
                    // `_TOOL_EXTRAS_PASSTHROUGH`
                    for key in [DEFER_LOADING, "async"] {
                        if let Some(value) = extras.and_then(|e| e.get(key)) {
                            formatted[key] = value.clone();
                        } else if key == DEFER_LOADING
                            && deferred.iter().any(|name| *name == tool.name)
                        {
                            formatted[key] = true.into();
                        }
                    }
                }
                Some(formatted)
            })
            .collect()
    }

    fn tool_choice(
        &self,
        choice: &ToolChoice,
        call: &ChatRequest,
        server_tools: &[Value],
    ) -> Option<Value> {
        let text = match choice {
            ToolChoice::Auto => "auto",
            ToolChoice::None => "none",
            ToolChoice::Required => "required",
            ToolChoice::Any => "any",
            ToolChoice::Tool(name) => name,
            _ => return None,
        };
        if call.tools.is_empty() && server_tools.is_empty() {
            // Without `bind_tools`, the caller's string is kept.
            return (!matches!(choice, ToolChoice::Tool(_))).then(|| text.into());
        }
        let is_tool = call.tools.iter().any(|t| t.name == text)
            || server_tools.iter().any(|t| {
                t.get("function").unwrap_or(t).get("name").and_then(Value::as_str) == Some(text)
            });
        if self.choice_must_exist && !is_tool && matches!(choice, ToolChoice::Tool(_)) {
            return None;
        }
        let named = json!({"type": "function", "function": {"name": text}});
        let any = text == "any" && self.any_is_required;
        Some(match self.choice {
            Choice::BaseOpenAi | Choice::ToolNames if is_tool => named,
            Choice::BaseOpenAi if WELL_KNOWN_TOOLS.contains(&text) => json!({"type": text}),
            _ if any => "required".into(),
            Choice::Keywords(keywords) if !keywords.contains(&text) => named,
            _ => text.into(),
        })
    }

    #[allow(clippy::option_option)]
    fn response_format(&self, call: &ChatRequest, base_openai: bool) -> Option<Option<Value>> {
        let Some(output) = &call.output_schema else {
            // `BaseChatOpenAI.bind_tools` takes no `json_object` format.
            let unknown = call.json_mode && base_openai && !call.tools.is_empty();
            return (!unknown).then(|| call.json_mode.then(|| json!({"type": "json_object"})));
        };
        let schema = &output.schema;
        // `convert_to_json_schema`; the description as in `tools`.
        let converted = schema.get("title").and_then(Value::as_str) == Some(&output.name)
            && schema.get("description").is_some()
            && call.output_schema_description.is_none();
        if !converted || !call.tools.is_empty() {
            return None;
        }
        Some(Some(match self.schema {
            SchemaFormat::Unknown => return None,
            SchemaFormat::Named => {
                let mut named = json!({"name": output.name, "schema": schema});
                if let Some(strict) = call.output_schema_strict {
                    named["strict"] = strict.into();
                }
                json!({"type": "json_schema", "json_schema": named})
            }
            SchemaFormat::Unnamed => {
                json!({"type": "json_schema", "json_schema": {"schema": schema}})
            }
            SchemaFormat::JsonObject => json!({"type": "json_object", "schema": schema}),
        }))
    }

    /// The string of a class that is LangChain-serializable.
    pub fn serialized(
        &self,
        model: SerializedModel,
        call: &ChatRequest,
        provider: &str,
    ) -> Option<String> {
        Some(model.llm_string(self.kwargs(call, provider)?, &call.stop))
    }

    /// The string of another class, with `params` its `_identifying_params`
    /// and `llm_type` its `_llm_type`.
    pub fn params(
        &self,
        params: Map<String, Value>,
        llm_type: &str,
        call: &ChatRequest,
        provider: &str,
    ) -> Option<String> {
        Some(finish_params(params, llm_type, self.kwargs(call, provider)?, &call.stop))
    }
}

/// [`Binding::params`] with the keyword arguments given.
pub fn finish_params(
    mut params: Map<String, Value>,
    llm_type: &str,
    mut kwargs: Map<String, Value>,
    stop: &[String],
) -> String {
    params.insert("_type".into(), llm_type.into());
    // `_default_params` come after the call's `stop`.
    if let Some(stop) = params.get("stop") {
        kwargs.entry("stop").or_insert_with(|| stop.clone());
    }
    params_llm_string(params, kwargs, stop)
}

/// Whether a model's constructor can hold `settings`: it takes neither
/// `strict` nor extras of tools.
pub fn constructor_takes(settings: &ChatRequest) -> bool {
    settings.strict.is_none() && settings.tool_extras.is_empty()
}

/// Whether the request may come from `with_structured_output` with function
/// calling: one tool, which must be called.
pub fn one_forced_tool(call: &ChatRequest) -> bool {
    call.tools.len() == 1 && matches!(call.tool_choice, Some(ToolChoice::Tool(_) | ToolChoice::Any))
}

#[cfg(test)]
mod tests {
    use langchain_core::SecretString;

    use super::*;
    use crate::{AzureApi, AzureChatOpenAi, AzureCredential, ChatOpenAi, HttpConfig};

    /// The kwargs of the serialized model with `variables` set.
    fn kwargs(
        variables: &[(&str, &str)],
        string: impl Fn(&ChatRequest, &ChatRequest, Env<'_>) -> Option<String>,
    ) -> Option<Value> {
        let env = |name: &str| {
            variables.iter().find(|(n, _)| *n == name).map(|(_, value)| (*value).to_owned())
        };
        let default = ChatRequest::default();
        let string = string(&default, &default, &env)?;
        let json: Value = serde_json::from_str(string.split_once("---")?.0).ok()?;
        Some(json["kwargs"].clone())
    }

    #[test]
    fn chat_openai_environment() {
        let key = SecretString::new("k");
        let model = ChatOpenAi::new("m", &key).unwrap();
        let of = |variables: &[(&str, &str)]| {
            kwargs(variables, |call, settings, env| model.chat_openai_string(call, settings, env))
        };
        let base = json!({
            "model_name": "m",
            "openai_api_key": {"id": ["OPENAI_API_KEY"], "lc": 1, "type": "secret"},
        });
        let with = |fields: Value| {
            let mut expected = base.clone();
            for (name, value) in fields.as_object().unwrap() {
                expected[name] = value.clone();
            }
            Some(expected)
        };
        assert_eq!(of(&[]), with(json!({"stream_usage": true})));
        assert_eq!(of(&[("OPENAI_BASE_URL", "")]), with(json!({})));
        assert_eq!(
            of(&[("OPENAI_API_BASE", "https://b/v1"), ("LANGSMITH_GATEWAY", "true")]),
            with(json!({"openai_api_base": "https://b/v1"}))
        );
        assert_eq!(
            of(&[("OPENAI_PROXY", "http://p"), ("LANGSMITH_GATEWAY", "false")]),
            with(json!({"openai_proxy": "http://p"}))
        );
        assert_eq!(
            of(&[
                ("OPENAI_ORG_ID", ""),
                ("OPENAI_ORGANIZATION", "org"),
                ("LC_OUTPUT_VERSION", "responses/v1"),
            ]),
            with(json!({
                "openai_organization": "org", "output_version": "responses/v1",
                "stream_usage": true, "use_responses_api": true,
            }))
        );
        assert_eq!(of(&[("LANGSMITH_GATEWAY", "1")]), None);
        let given = ChatOpenAi::with_config("m", &key, HttpConfig::new("https://c/v1")).unwrap();
        assert_eq!(
            kwargs(&[("LANGSMITH_GATEWAY", "1")], |call, settings, env| {
                given.chat_openai_string(call, settings, env)
            }),
            with(json!({"openai_api_base": "https://c/v1"}))
        );
    }

    #[test]
    fn azure_environment() {
        let token = AzureCredential::BearerToken(SecretString::new("t"));
        let api = AzureApi::Versioned("2024-10-21".into());
        let model = AzureChatOpenAi::new("https://r.example", "gpt-4o", api, &token).unwrap();
        let variables = [("OPENAI_API_KEY", "k"), ("OPENAI_API_TYPE", "azure_ad")];
        assert_eq!(
            kwargs(&variables, |call, settings, env| model.string(call, settings, env)),
            Some(json!({
                "azure_ad_token": {"id": ["AZURE_OPENAI_AD_TOKEN"], "lc": 1, "type": "secret"},
                "azure_endpoint": "https://r.example",
                "deployment_name": "gpt-4o",
                "disabled_params": {"parallel_tool_calls": null},
                "openai_api_key": {"id": ["AZURE_OPENAI_API_KEY"], "lc": 1, "type": "secret"},
                "openai_api_type": "azure_ad",
                "openai_api_version": "2024-10-21",
                "stream_usage": true,
                "validate_base_url": true,
            }))
        );
    }
}
