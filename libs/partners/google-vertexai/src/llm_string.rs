//! `_get_llm_string` of `ChatVertexAI`.

use langchain_core::language_models::{ChatRequest, SerializedModel, ToolChoice, python_float};
use langchain_google_genai::gemini::GeminiSettings;
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use crate::PROVIDER;

/// Constructor arguments as given.
#[derive(Debug, Clone)]
pub(crate) struct Arguments {
    model: String,
    project: String,
    location: String,
    /// Whether the endpoint is the location's.
    own_endpoint: bool,
    timeout: Option<f64>,
    max_retries: u32,
}

impl Arguments {
    /// `endpoint` is the location's.
    pub fn new(
        model: &str,
        project: &str,
        location: &str,
        endpoint: &str,
        config: &HttpConfig,
    ) -> Self {
        let default = HttpConfig::new(endpoint);
        let retries = config.retry.max_retries;
        Self {
            model: model.to_owned(),
            project: project.to_owned(),
            location: location.to_owned(),
            own_endpoint: config.base_url.trim_end_matches('/') == endpoint,
            timeout: (config.timeout != default.timeout).then_some(config.timeout.as_secs_f64()),
            // Python's own default is 6.
            max_retries: if retries == default.retry.max_retries { 6 } else { retries },
        }
    }

    /// `to_json()` of the model with `given` and the defaults of `request`.
    pub fn serialized(
        &self,
        given: &GeminiSettings,
        request: &ChatRequest,
        generation_config: Option<&Map<String, Value>>,
        thinking_budget: Option<i64>,
        include_thoughts: Option<bool>,
    ) -> Option<SerializedModel> {
        // `api_endpoint` has no version, and these are not sent by Python's
        // model (`model_kwargs`) or are numbers of an SDK enum.
        if !self.own_endpoint
            || unsupported(request)
            || request.strict.is_some()
            || given.tools.is_some()
            || given.tool_config.is_some()
            || given.media_resolution.is_some()
            || given.response_modalities.is_some()
            || given.safety_settings.is_some()
        {
            return None;
        }
        let generation_config = given.generation_config.as_ref().or(generation_config);
        // The default is `False`, which 0 equals.
        let logprobs = given
            .logprobs
            .clone()
            .filter(|value| value != &json!(false) && value.as_u64() != Some(0));
        Some(
            SerializedModel::new(&["langchain", "chat_models", "vertexai"], "ChatVertexAI")
                .field("project", Some(self.project.as_str()))
                .field("location", Some(self.location.as_str()))
                .field("request_parallelism", Some(5))
                .field("max_retries", Some(self.max_retries))
                .field("stop", (!request.stop.is_empty()).then(|| json!(request.stop)))
                .field("model_name", Some(self.model.as_str()))
                // A tuple, which the default empty list is not equal to.
                .field("default_metadata", Some(json!([])))
                .field("endpoint_version", Some("v1beta1"))
                .field("temperature", request.temperature.map(python_float))
                .field("frequency_penalty", given.frequency_penalty.map(python_float))
                .field("presence_penalty", given.presence_penalty.map(python_float))
                .field("max_output_tokens", request.max_tokens)
                .field("top_p", given.top_p.map(python_float))
                .field("top_k", given.top_k)
                .field("n", Some(given.candidate_count.unwrap_or(1)))
                .field("seed", given.seed)
                .field("thinking_budget", thinking_budget)
                .field("include_thoughts", include_thoughts)
                .field("audio_timestamp", given.audio_timestamp)
                .field("timeout", self.timeout)
                .field("cached_content", given.cached_content.as_deref())
                .field("logprobs", logprobs)
                .field("labels", given.labels.clone().map(Value::Object))
                .field(
                    "model_kwargs",
                    generation_config.map(|config| json!({"generation_config": config})),
                ),
        )
    }
}

/// Request fields the model does not read.
fn unsupported(request: &ChatRequest) -> bool {
    request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.reasoning_effort.is_some()
        || request.parallel_tool_calls.is_some()
        || request.json_mode
        || !request.tool_extras.is_empty()
}

/// The keyword arguments `bind_tools`, `with_structured_output` and
/// `invoke` bind for a call.
pub(crate) fn bound_kwargs(call: &ChatRequest) -> Option<Map<String, Value>> {
    if unsupported(call) {
        return None;
    }
    let mut kwargs = match call.provider_options.get(PROVIDER) {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(options)) => options.clone(),
        Some(_) => return None,
    };
    // `n` is a constructor argument only.
    if kwargs.contains_key("n") {
        return None;
    }
    if let Some(max_tokens) = call.max_tokens {
        kwargs.insert("max_output_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = call.temperature {
        kwargs.insert("temperature".into(), python_float(temperature));
    }
    if call.tools.is_empty() {
        if call.tool_choice.is_some() || call.strict.is_some() {
            return None;
        }
        // `method="json_mode"`; `strict` is dropped.
        if let Some(schema) = &call.output_schema {
            // `replace_defs_in_schema` and `_strip_nullable_anyof` would
            // change these.
            if has_key(&schema.schema, "$defs") || has_key(&schema.schema, "anyOf") {
                return None;
            }
            kwargs.insert("response_mime_type".into(), "application/json".into());
            kwargs.insert("response_schema".into(), schema.schema.clone());
        }
        return Some(kwargs);
    }
    // With a built-in tool, `bind_tools` binds an SDK object. A schema with
    // tools is no argument `ChatVertexAI` reads.
    if kwargs.contains_key("tools") || call.output_schema.is_some() {
        return None;
    }
    // `convert_to_openai_tool`
    let tools: Vec<_> = call
        .tools
        .iter()
        .map(|tool| {
            json!({"type": "function", "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }})
        })
        .collect();
    kwargs.insert("tools".into(), Value::Array(tools));
    if let Some(choice) = &call.tool_choice {
        if kwargs.contains_key("tool_config") {
            return None;
        }
        let choice = match choice {
            ToolChoice::Auto => "auto",
            ToolChoice::Any => "any",
            ToolChoice::Required => "required",
            ToolChoice::None => "none",
            ToolChoice::Tool(name) => name,
            _ => return None,
        };
        kwargs.insert("tool_choice".into(), choice.into());
    }
    if let Some(strict) = call.strict {
        kwargs.insert("strict".into(), strict.into());
    }
    Some(kwargs)
}

/// Whether an object in `value` has `key`.
fn has_key(value: &Value, key: &str) -> bool {
    match value {
        Value::Object(map) => map.contains_key(key) || map.values().any(|v| has_key(v, key)),
        Value::Array(items) => items.iter().any(|v| has_key(v, key)),
        _ => false,
    }
}
