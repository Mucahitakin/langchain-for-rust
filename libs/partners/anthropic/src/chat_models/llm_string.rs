//! `_get_llm_string` of `ChatAnthropic` and `ChatAnthropicVertex`.

use langchain_core::language_models::{
    ChatRequest, SerializedModel, params_llm_string, python_float, set_additional_properties_false,
};
use langchain_core::tools::ToolDefinition;
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use super::ChatAnthropic;
use super::request::{
    Options, PROVIDER_TOOL_DEFINITION, TOOL_EXTRAS, drop_root_composition_tools, output_format,
    server_tools, wire_tool_choice,
};
use crate::{
    CACHE_CONTROL, CONTAINER, CONTEXT_MANAGEMENT, DEFER_LOADING, MCP_SERVERS, OUTPUT_CONFIG,
    PROVIDER, SERVER_TOOLS, USER_PROFILE_ID,
};

/// Constructor arguments of `ChatAnthropic` the HTTP client holds.
#[derive(Debug, Clone)]
pub(super) struct ClientFields {
    /// `anthropic_api_url`
    base_url: String,
    /// `default_request_timeout`; `None` at the client's default, which is
    /// the SDK's.
    timeout: Option<f64>,
    max_retries: u32,
    has_key: bool,
}

impl ClientFields {
    pub fn new(config: &HttpConfig, has_key: bool) -> Self {
        let default = HttpConfig::new(String::new()).timeout;
        Self {
            base_url: config.base_url.clone(),
            timeout: (config.timeout != default).then_some(config.timeout.as_secs_f64()),
            max_retries: config.retry.max_retries,
            has_key,
        }
    }
}

/// Server tools `bind_tools` passes on as given, `_BUILTIN_TOOL_PREFIXES`.
const BUILTIN_TOOL_PREFIXES: [&str; 10] = [
    "text_editor_",
    "computer_",
    "bash_",
    "web_search_",
    "web_fetch_",
    "code_execution_",
    "mcp_toolset",
    "memory_",
    "tool_search_",
    "advisor_",
];

/// This crate's options of a request; `None` when they are not an object.
fn provider_options(request: &ChatRequest) -> Option<Map<String, Value>> {
    match request.provider_options.get(PROVIDER) {
        None => Some(Map::new()),
        Some(Value::Object(options)) => Some(options.clone()),
        Some(_) => None,
    }
}

/// Settings without a Python argument that does the same.
fn unsupported(request: &ChatRequest) -> bool {
    request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.reasoning_effort.is_some()
        || request.json_mode
}

impl ChatAnthropic {
    pub(super) fn python_llm_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
    ) -> Option<String> {
        if unsupported(call)
            || unsupported(settings)
            || settings.strict.is_some()
            || settings.parallel_tool_calls.is_some()
            || !settings.tool_extras.is_empty()
        {
            return None;
        }
        // The fallback model is this crate's own setting.
        if self.options.refusal_fallback && self.vertex.is_none() {
            return None;
        }
        let mut defaults = provider_options(settings)?;
        defaults.retain(|_, value| !value.is_null());
        if self.vertex.is_some() {
            let params = self.vertex_params(settings, defaults);
            return Some(params_llm_string(params, self.vertex_kwargs(call)?, &call.stop));
        }
        let Some(client) = &self.client else { return None };
        // `build_extra` moves an unknown argument to `model_kwargs`.
        let cache_control = defaults
            .shift_remove(CACHE_CONTROL)
            .or_else(|| self.options.prompt_caching.then(|| json!({"type": "ephemeral"})));
        let model_kwargs = cache_control.map(|value| json!({ CACHE_CONTROL: value }));
        let mut field = |name: &str, own: Option<Value>| defaults.shift_remove(name).or(own);
        let options = &self.options;
        let context_management = field(CONTEXT_MANAGEMENT, options.context_management.clone());
        let mcp_servers = field(MCP_SERVERS, options.mcp_servers.clone().map(Value::Array));
        let container = field(CONTAINER, options.container.clone());
        let user_profile_id =
            field(USER_PROFILE_ID, options.user_profile_id.clone().map(Value::from));
        // The defaults' entries are added to the model's, as in the request.
        let mut output_config = options.output_config.clone();
        match defaults.shift_remove(OUTPUT_CONFIG) {
            None => {}
            Some(Value::Object(config)) => {
                output_config.get_or_insert_default().extend(config);
            }
            Some(_) => return None,
        }
        if !defaults.is_empty() {
            return None;
        }
        let temperature = settings.temperature.or(options.temperature);
        let max_tokens = settings.max_tokens.unwrap_or(options.max_tokens);
        let stop = (!settings.stop.is_empty()).then(|| json!(settings.stop));
        let effort = options.effort.and_then(|effort| serde_json::to_value(effort).ok());
        let mut model =
            SerializedModel::new(&["langchain", "chat_models", "anthropic"], "ChatAnthropic")
                .field("model", Some(self.model.as_str()))
                .field("max_tokens", Some(max_tokens))
                .field("temperature", temperature.map(python_float))
                .field("top_k", options.top_k)
                .field("top_p", options.top_p.map(python_float))
                .field("default_request_timeout", client.timeout)
                .field("max_retries", Some(client.max_retries))
                .field("stop_sequences", stop)
                .field("anthropic_api_url", Some(client.base_url.as_str()))
                .field("betas", (!self.own_betas.is_empty()).then(|| json!(self.own_betas)))
                .field("model_kwargs", model_kwargs)
                .field("stream_usage", Some(true))
                .field("thinking", options.thinking.map(super::Thinking::to_value))
                .field("output_config", output_config.map(Value::Object))
                .field("reasoning_effort", effort)
                .field("context_management", context_management)
                .field("container", container)
                .field("reuse_last_container", options.reuse_last_container.then_some(true))
                .field("inference_geo", options.inference_geo.clone())
                .field("user_profile_id", user_profile_id);
        if client.has_key {
            model = model.secret("anthropic_api_key", "ANTHROPIC_API_KEY");
        }
        if mcp_servers.is_some() {
            model = model.secret("mcp_servers", "ANTHROPIC_MCP_SERVERS");
        }
        for (name, value) in &self.arguments {
            model = model.field(name, Some(value.clone()));
        }
        Some(model.llm_string(self.kwargs(call)?, &call.stop))
    }

    /// The keyword arguments `bind_tools`, `with_structured_output` and
    /// `invoke` bind for a call.
    fn kwargs(&self, call: &ChatRequest) -> Option<Map<String, Value>> {
        let mut options = provider_options(call)?;
        let mut kwargs = Map::new();
        if let Some(max_tokens) = call.max_tokens {
            kwargs.insert("max_tokens".into(), max_tokens.into());
        }
        if let Some(temperature) = call.temperature {
            kwargs.insert("temperature".into(), python_float(temperature));
        }
        let tools = bound_tools(call, &self.options)?;
        if tools.is_empty() {
            if call.tool_choice.is_some()
                || call.parallel_tool_calls.is_some()
                || call.strict.is_some()
            {
                return None;
            }
        } else {
            kwargs.insert("tools".into(), Value::Array(tools));
            if let Some(choice) = wire_tool_choice(call, &self.options) {
                kwargs.insert("tool_choice".into(), choice);
            }
        }
        if let Some(schema) = &call.output_schema {
            if kwargs.contains_key("tools") {
                // An agent's `ProviderStrategy.to_model_kwargs`.
                let mut inner = json!({"name": schema.name, "schema": schema.schema});
                if call.output_schema_strict == Some(true) {
                    inner["strict"] = Value::Bool(true);
                }
                kwargs.insert(
                    "response_format".into(),
                    json!({"type": "json_schema", "json_schema": inner}),
                );
            } else {
                // `with_structured_output(method="json_schema")`
                if options.contains_key(OUTPUT_CONFIG) || call.output_schema_strict.is_some() {
                    return None;
                }
                let format = output_format(schema).ok()?;
                kwargs.insert(OUTPUT_CONFIG.into(), json!({ "format": format }));
            }
        }
        options.shift_remove(DEFER_LOADING);
        options.shift_remove(SERVER_TOOLS);
        for (key, value) in options {
            if ![
                CACHE_CONTROL,
                CONTEXT_MANAGEMENT,
                MCP_SERVERS,
                CONTAINER,
                USER_PROFILE_ID,
                OUTPUT_CONFIG,
            ]
            .contains(&key.as_str())
            {
                return None;
            }
            kwargs.insert(key, value);
        }
        Some(kwargs)
    }

    /// `_identifying_params` and `_type` of `ChatAnthropicVertex`.
    /// `defaults` are extra constructor arguments, which go to
    /// `model_kwargs`. Its `stop`, retries, timeout and endpoint are not in
    /// them.
    fn vertex_params(
        &self,
        settings: &ChatRequest,
        defaults: Map<String, Value>,
    ) -> Map<String, Value> {
        let options = &self.options;
        let mut params = Map::new();
        let temperature = settings.temperature.or(options.temperature);
        params.insert("model_name".into(), self.model.as_str().into());
        params.insert("model".into(), self.model.as_str().into());
        params
            .insert("max_tokens".into(), settings.max_tokens.unwrap_or(options.max_tokens).into());
        params.insert("temperature".into(), temperature.map_or(Value::Null, python_float));
        params.insert("top_k".into(), json!(options.top_k));
        params.insert("top_p".into(), options.top_p.map_or(Value::Null, python_float));
        // `model_kwargs`
        if let Some(thinking) = options.thinking {
            params.insert("thinking".into(), thinking.to_value());
        }
        if options.prompt_caching {
            params.insert(CACHE_CONTROL.into(), json!({"type": "ephemeral"}));
        }
        if !self.own_betas.is_empty() {
            params.insert("betas".into(), json!(self.own_betas));
        }
        params.extend(defaults);
        params.insert("_type".into(), "anthropic-chat-vertexai".into());
        params
    }

    /// The keyword arguments of a call to `ChatAnthropicVertex`, whose
    /// `bind_tools` knows neither built-in tools nor extras.
    fn vertex_kwargs(&self, call: &ChatRequest) -> Option<Map<String, Value>> {
        let mut kwargs = provider_options(call)?;
        if kwargs.contains_key(DEFER_LOADING)
            || kwargs.contains_key(SERVER_TOOLS)
            || call.output_schema.is_some()
            || call.strict.is_some()
            || call
                .tools
                .iter()
                .any(|tool| call.extras_of(&tool.name).is_some_and(|e| !e.is_empty()))
        {
            return None;
        }
        if let Some(max_tokens) = call.max_tokens {
            kwargs.insert("max_tokens".into(), max_tokens.into());
        }
        if let Some(temperature) = call.temperature {
            kwargs.insert("temperature".into(), python_float(temperature));
        }
        if let Some(parallel) = call.parallel_tool_calls {
            kwargs.insert("parallel_tool_calls".into(), parallel.into());
        }
        if call.tools.is_empty() {
            return call.tool_choice.is_none().then_some(kwargs);
        }
        let tools = call
            .tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters,
                })
            })
            .collect();
        kwargs.insert("tools".into(), Value::Array(tools));
        if let Some(choice) = wire_tool_choice(call, &self.options) {
            kwargs.insert("tool_choice".into(), choice);
        }
        Some(kwargs)
    }
}

/// The tools `ChatAnthropic.bind_tools` binds, with the marks the tool
/// search and prompt caching middleware put in a tool's extras.
fn bound_tools(call: &ChatRequest, options: &Options) -> Option<Vec<Value>> {
    let own = provider_options(call)?;
    let deferred: Vec<&str> = match own.get(DEFER_LOADING) {
        None | Some(Value::Null) => Vec::new(),
        Some(names) => names.as_array()?.iter().map(Value::as_str).collect::<Option<_>>()?,
    };
    let is_deferred = |tool: &ToolDefinition| deferred.contains(&tool.name.as_str());
    let (client, server) =
        drop_root_composition_tools(call, options, server_tools(call).ok()?).ok()?;
    let last = client.iter().rposition(|tool| !is_deferred(tool));
    let cache_control = own.get(CACHE_CONTROL).filter(|value| !value.is_null());
    let mut tools: Vec<Value> = Vec::with_capacity(client.len() + server.len());
    for (at, tool) in client.into_iter().enumerate() {
        let extras = call.extras_of(&tool.name);
        if let Some(definition) = extras.and_then(|e| e.get(PROVIDER_TOOL_DEFINITION)) {
            tools.push(definition.clone());
            continue;
        }
        // `convert_to_anthropic_tool`'s order of keys.
        let mut parameters = tool.parameters.clone();
        if call.strict == Some(true) {
            set_additional_properties_false(&mut parameters);
        }
        let mut formatted = Map::new();
        formatted.insert("name".into(), tool.name.as_str().into());
        formatted.insert("input_schema".into(), parameters);
        formatted.insert("description".into(), tool.description.as_str().into());
        if let Some(strict) = call.strict {
            formatted.insert("strict".into(), strict.into());
        }
        for (key, value) in extras.into_iter().flatten() {
            if TOOL_EXTRAS.contains(&key.as_str()) {
                formatted.insert(key.clone(), value.clone());
            }
        }
        if is_deferred(tool) {
            formatted.entry(DEFER_LOADING).or_insert(Value::Bool(true));
        }
        if let Some(cache_control) = cache_control.filter(|_| Some(at) == last) {
            formatted.entry(CACHE_CONTROL).or_insert_with(|| cache_control.clone());
        }
        tools.push(Value::Object(formatted));
    }
    for tool in server {
        let builtin = tool.get("type").and_then(Value::as_str).is_some_and(|kind| {
            BUILTIN_TOOL_PREFIXES.iter().any(|prefix| kind.starts_with(prefix))
        });
        let anthropic =
            ["name", "description", "input_schema"].iter().all(|key| tool.get(key).is_some());
        if !builtin && !anthropic {
            return None;
        }
        tools.push(tool.clone());
    }
    Some(tools)
}
