//! `_get_llm_string` of `ChatGoogleGenerativeAI`.

use langchain_core::language_models::{ChatRequest, SerializedModel, ToolChoice, python_float};
use langchain_http::HttpConfig;
use serde_json::{Map, Value, json};

use super::{ChatGoogleGenerativeAi, GeminiSettings, is_gemini_3_or_later, serving_model};
use crate::{BASE_URL, PROVIDER};

/// `API_VERSION` of [`BASE_URL`].
const DEFAULT_API_VERSION: &str = "v1beta";

/// Constructor arguments the HTTP client holds.
#[derive(Debug, Clone)]
pub(super) struct ClientFields {
    /// The model name as given, with its `models/` prefix.
    model: String,
    /// `base_url` and `api_version`; `None` for an URL without a version,
    /// which Python always adds.
    endpoint: Option<(Option<String>, Option<String>)>,
    timeout: Option<f64>,
    max_retries: u32,
}

impl ClientFields {
    pub fn new(model: &str, config: &HttpConfig) -> Self {
        let default = HttpConfig::new(BASE_URL);
        let host = |url: &str| -> Option<(String, String)> {
            let (host, version) = url.trim_end_matches('/').rsplit_once('/')?;
            let digits = version.strip_prefix('v')?;
            digits.starts_with(|c: char| c.is_ascii_digit()).then(|| (host.into(), version.into()))
        };
        let default_host = host(BASE_URL).map(|(host, _)| host);
        let endpoint = host(&config.base_url).map(|(host, version)| {
            (
                Some(host).filter(|host| Some(host) != default_host.as_ref()),
                Some(version).filter(|version| version != DEFAULT_API_VERSION),
            )
        });
        let retries = config.retry.max_retries;
        Self {
            model: model.to_owned(),
            endpoint,
            timeout: (config.timeout != default.timeout).then_some(config.timeout.as_secs_f64()),
            // Python's own default is 6.
            max_retries: if retries == default.retry.max_retries { 6 } else { retries },
        }
    }
}

/// Request fields Gemini models do not read.
fn unsupported(request: &ChatRequest) -> bool {
    request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.reasoning_effort.is_some()
        || request.parallel_tool_calls.is_some()
        || request.json_mode
        || !request.tool_extras.is_empty()
}

/// Whether each name is as the SDK's enums spell it; they change the case
/// of others.
fn upper<'a>(mut names: impl Iterator<Item = &'a str>) -> bool {
    names.all(|name| !name.chars().any(|c| c.is_ascii_lowercase()))
}

impl ChatGoogleGenerativeAi {
    pub(super) fn python_llm_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
    ) -> Option<String> {
        if unsupported(call) || unsupported(settings) || settings.strict.is_some() {
            return None;
        }
        let model = self.serialized(settings)?;
        Some(model.llm_string(self.bound_kwargs(call)?, &call.stop))
    }

    /// `to_json()`
    fn serialized(&self, request: &ChatRequest) -> Option<SerializedModel> {
        let given = self.settings.for_request(request, PROVIDER).ok()?;
        let GeminiSettings {
            top_p,
            top_k,
            seed,
            candidate_count,
            presence_penalty,
            frequency_penalty,
            response_modalities,
            media_resolution,
            safety_settings,
            cached_content,
            tools,
            labels,
            tool_config,
            logprobs,
            audio_timestamp,
            generation_config,
        } = given;
        // Python moves these to `model_kwargs`, which it does not send.
        if tools.is_some()
            || tool_config.is_some()
            || logprobs.is_some()
            || audio_timestamp.is_some()
        {
            return None;
        }
        let names = response_modalities
            .iter()
            .flatten()
            .chain(&media_resolution)
            .map(String::as_str)
            .chain(safety_settings.iter().flatten().flat_map(|(category, threshold)| {
                [category.as_str(), threshold.as_str().unwrap_or("?")]
            }));
        if !upper(names) {
            return None;
        }
        let generation_config = generation_config.or_else(|| self.generation_config.clone());
        let (base_url, api_version) = self.client.endpoint.clone()?;
        // The default is 0.7, or `None` with Gemini 3 and later.
        let temperature = match request.temperature {
            Some(temperature) => python_float(temperature),
            None if is_gemini_3_or_later(serving_model(&self.model)) => Value::Null,
            None => json!(0.7),
        };
        let effort = self.thinking.level.and_then(|level| serde_json::to_value(level).ok());
        let effort = effort.as_ref().and_then(Value::as_str).map(str::to_lowercase);
        let model = SerializedModel::new(
            &["langchain_google_genai", "chat_models"],
            "ChatGoogleGenerativeAI",
        )
        .secret("google_api_key", "GOOGLE_API_KEY")
        .field("base_url", base_url)
        .field("api_version", api_version)
        .field("model", Some(self.client.model.as_str()))
        .field("temperature", Some(temperature))
        .field("frequency_penalty", frequency_penalty.map(python_float))
        .field("presence_penalty", presence_penalty.map(python_float))
        .field("top_p", top_p.map(python_float))
        .field("top_k", top_k)
        .field("max_output_tokens", request.max_tokens)
        .field("n", Some(candidate_count.unwrap_or(1)))
        .field("max_retries", Some(self.client.max_retries))
        .field("timeout", self.client.timeout)
        .field("response_modalities", response_modalities.map(|names| json!(names)))
        .field("media_resolution", media_resolution)
        .field("thinking_budget", self.thinking.budget)
        .field("include_thoughts", self.thinking.include_thoughts)
        .field("safety_settings", safety_settings.map(Value::Object))
        .field("seed", seed)
        .field("labels", labels.map(Value::Object))
        // Set from `additional_headers`; not the default, even when empty.
        .field("default_metadata", Some(json!([])))
        .field("model_kwargs", generation_config.map(|config| json!({"generation_config": config})))
        .field("stop", (!request.stop.is_empty()).then(|| json!(request.stop)))
        .field("reasoning_effort", effort)
        .field("cached_content", cached_content);
        Some(model)
    }

    /// The keyword arguments `bind_tools`, `with_structured_output` and
    /// `invoke` bind for a call.
    fn bound_kwargs(&self, call: &ChatRequest) -> Option<Map<String, Value>> {
        // The settings a call may have, checked as for a request.
        self.settings.for_request(call, PROVIDER).ok()?;
        let mut kwargs = match call.provider_options.get(PROVIDER) {
            None | Some(Value::Null) => Map::new(),
            Some(Value::Object(options)) => options.clone(),
            Some(_) => return None,
        };
        // `n` is a constructor argument only; Python takes the modalities
        // of a call as enum members.
        if kwargs.contains_key("n")
            || kwargs.get("response_modalities").is_some_and(|names| !names.is_null())
        {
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
            // `strict` is dropped.
            if let Some(schema) = &call.output_schema {
                kwargs.insert("response_mime_type".into(), "application/json".into());
                kwargs.insert("response_json_schema".into(), schema.schema.clone());
            }
            return Some(kwargs);
        }
        let mut tools = Vec::new();
        if let Some(builtin) = kwargs.get("tools").filter(|tools| !tools.is_null()) {
            for tool in builtin.as_array()? {
                // `bind_tools` writes a tool without a type as all the
                // fields of the SDK's `Tool`.
                tool.get("type")?;
                tools.push(tool.clone());
            }
        }
        // `convert_to_openai_tool`
        tools.extend(call.tools.iter().map(|tool| {
            json!({"type": "function", "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            }})
        }));
        kwargs.insert("tools".into(), Value::Array(tools));
        if let Some(choice) = &call.tool_choice {
            kwargs.insert("tool_choice".into(), tool_choice(choice)?);
        }
        if let Some(strict) = call.strict {
            kwargs.insert("strict".into(), strict.into());
        }
        // An agent's `ProviderStrategy`.
        if let Some(schema) = &call.output_schema {
            let mut inner = Map::new();
            inner.insert("name".into(), schema.name.as_str().into());
            inner.insert("schema".into(), schema.schema.clone());
            if call.output_schema_strict == Some(true) {
                inner.insert("strict".into(), true.into());
            }
            kwargs.insert(
                "response_format".into(),
                json!({"type": "json_schema", "json_schema": inner}),
            );
        }
        Some(kwargs)
    }
}

/// `tool_choice` as `bind_tools` takes it.
fn tool_choice(choice: &ToolChoice) -> Option<Value> {
    Some(match choice {
        ToolChoice::Auto => "auto".into(),
        ToolChoice::Any => "any".into(),
        ToolChoice::Required => "required".into(),
        ToolChoice::None => "none".into(),
        ToolChoice::Tool(name) => name.as_str().into(),
        _ => return None,
    })
}
