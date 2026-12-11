//! Generation settings beyond the provider-neutral ones of a [`ChatRequest`]:
//! LangChain's `top_p`, `top_k`, `seed`, `n`, penalties,
//! `response_modalities`, `media_resolution`, `safety_settings`,
//! `cached_content`, `labels` and built-in tools.

use langchain_core::{ChatRequest, Error, Result};
use serde::Deserialize;
use serde_json::{Map, Value};

/// Settings of a Gemini request that [`ChatRequest`] has no field for, as
/// LangChain's `ChatGoogleGenerativeAI` and `ChatVertexAI` take them.
///
/// Set them on the model (`with_settings`), or per call under the provider's
/// key of [`ChatRequest::provider_options`] as an object with the same
/// snake-case field names, for example
/// `{"google_genai": {"top_k": 40, "safety_settings": {"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}}}`.
/// A field given per call wins over the model's, as LangChain's call
/// keyword arguments do.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[non_exhaustive]
pub struct GeminiSettings {
    /// Nucleus sampling, LangChain's `top_p`, in `[0, 1]`.
    pub top_p: Option<f32>,
    /// Top-k sampling, LangChain's `top_k`, positive.
    pub top_k: Option<u32>,
    /// Sampling seed, LangChain's `seed`.
    pub seed: Option<i64>,
    /// How many candidates to generate, LangChain's `n` (`candidate_count`).
    /// Only the first is read.
    #[serde(alias = "n")]
    pub candidate_count: Option<u32>,
    /// LangChain's `presence_penalty`, in `[-2, 2]`.
    pub presence_penalty: Option<f32>,
    /// LangChain's `frequency_penalty`, in `[-2, 2]`.
    pub frequency_penalty: Option<f32>,
    /// Output modalities such as `TEXT`, `IMAGE` or `AUDIO`, LangChain's
    /// `response_modalities`. An empty list sends none. Text-to-speech models
    /// (whose name ends in `-tts` or contains `-tts-`) get `["AUDIO"]` when
    /// none is set, as in LangChain.
    pub response_modalities: Option<Vec<String>>,
    /// Media resolution such as `MEDIA_RESOLUTION_LOW`, LangChain's
    /// `media_resolution`.
    pub media_resolution: Option<String>,
    /// Harm category to block threshold, for example
    /// `{"HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_ONLY_HIGH"}`, LangChain's
    /// `safety_settings`; sent as a list in this order.
    pub safety_settings: Option<Map<String, Value>>,
    /// Name of cached content, LangChain's `cached_content`. With it, tools,
    /// the tool config and the system instruction are not sent (they must be
    /// in the cache); a warning names what was left out.
    pub cached_content: Option<String>,
    /// Built-in tools, such as `{"google_search": {}}`, `{"code_execution": {}}`,
    /// `{"url_context": {}}`, `{"google_maps": {}}`, `{"file_search": {...}}` or
    /// `{"google_search_retrieval": {...}}` (snake or camel case). Each goes
    /// as a tool of its own, in this order, before the one with the function
    /// declarations, as LangChain's `convert_to_genai_function_declarations`
    /// sends them.
    pub tools: Option<Vec<Value>>,
    /// Request labels, LangChain's `labels`; Vertex AI only.
    pub labels: Option<Map<String, Value>>,
    /// LangChain's `tool_config`, such as
    /// `{"retrieval_config": {"lat_lng": {"latitude": 1.0, "longitude": 2.0}}}`.
    /// Its `function_calling_config` cannot be given with a tool choice.
    pub tool_config: Option<Value>,
    /// Log probabilities, `ChatVertexAI`'s `logprobs`: `true` for the chosen
    /// tokens, a number for that many top candidates too; returned in
    /// `response_metadata["logprobs_result"]`. Vertex AI only.
    pub logprobs: Option<Value>,
    /// `ChatVertexAI`'s `audio_timestamp`. Vertex AI only.
    pub audio_timestamp: Option<bool>,
    /// `ChatGoogleGenerativeAI`'s per-call `generation_config`: fields of the
    /// SDK's `GenerationConfig` (snake or camel case), such as
    /// `{"speech_config": {"voice_config": {"prebuilt_voice_config": {"voice_name": "Puck"}}}}`,
    /// merged over the generation config built from the other settings
    /// (a `null` removes a field). As in LangChain, it is read per call only:
    /// on the model it is left out with a warning (LangChain moves it to
    /// `model_kwargs`, which it does not send), and `ChatVertexAI` ignores it.
    pub generation_config: Option<Map<String, Value>>,
}

/// Keys of a built-in tool in a plain dict, in snake case, and their wire
/// names, LangChain's `special_tool_types`.
const BUILTIN_TOOLS: [(&str, &str); 12] = [
    ("google_search_retrieval", "googleSearchRetrieval"),
    ("google_search", "googleSearch"),
    ("google_maps", "googleMaps"),
    ("code_execution", "codeExecution"),
    ("url_context", "urlContext"),
    ("computer_use", "computerUse"),
    ("enterprise_web_search", "enterpriseWebSearch"),
    ("file_search", "fileSearch"),
    ("retrieval", "retrieval"),
    ("parallel_ai_search", "parallelAiSearch"),
    ("exa_ai_search", "exaAiSearch"),
    ("mcp_servers", "mcpServers"),
];

/// Camel-case keys LangChain renames to snake case.
const CAMEL_ALIASES: [(&str, &str); 9] = [
    ("googleSearch", "google_search"),
    ("googleSearchRetrieval", "google_search_retrieval"),
    ("googleMaps", "google_maps"),
    ("codeExecution", "code_execution"),
    ("urlContext", "url_context"),
    ("computerUse", "computer_use"),
    ("enterpriseWebSearch", "enterprise_web_search"),
    ("fileSearch", "file_search"),
    ("mcpServers", "mcp_servers"),
];

/// An Interactions-API tool such as `{"type": "google_search"}` on
/// `generateContent`, LangChain's `_interactions_builtin_tool_to_genai`;
/// `None` for another type.
fn interactions_tool(tool: &Map<String, Value>) -> Result<Option<Value>> {
    let Some(kind) = tool.get("type").and_then(Value::as_str) else { return Ok(None) };
    let copy = |names: &[&str]| -> Map<String, Value> {
        names
            .iter()
            .filter_map(|name| {
                let value = tool.get(*name).filter(|v| !v.is_null())?;
                Some(((*name).to_owned(), value.clone()))
            })
            .collect()
    };
    let wire = |key: &str, config: Map<String, Value>| {
        let mut out = Map::new();
        out.insert(key.into(), camel_keys(&Value::Object(config)));
        Some(Value::Object(out))
    };
    Ok(match kind {
        "mcp_server" | "file_search" | "retrieval" => {
            return Err(Error::InvalidInput(format!(
                "Tool type '{kind}' requires the Gemini Interactions API \
                 (use_interactions_api=True) and is not supported on generateContent \
                 (use_interactions_api=False)."
            )));
        }
        "google_search" => {
            let enterprise =
                tool.get("search_types").and_then(Value::as_array).is_some_and(|types| {
                    types.len() == 1
                        && types[0].as_str().map(str::to_lowercase).as_deref()
                            == Some("enterprise_web_search")
                });
            if enterprise {
                wire("enterpriseWebSearch", Map::new())
            } else {
                wire(
                    "googleSearch",
                    copy(&["exclude_domains", "time_range_filter", "blocking_confidence"]),
                )
            }
        }
        "google_maps" => {
            let mut config = Map::new();
            if let Some(widget) = tool.get("enable_widget").filter(|v| !v.is_null()) {
                config.insert("enable_widget".into(), truthy(widget).into());
            }
            wire("googleMaps", config)
        }
        "code_execution" => wire("codeExecution", Map::new()),
        "url_context" => wire("urlContext", Map::new()),
        "computer_use" => {
            let mut config = copy(&[
                "environment",
                "excluded_predefined_functions",
                "enable_prompt_injection_detection",
                "disabled_safety_policies",
            ]);
            if let Some(Value::String(environment)) = config.get("environment") {
                let upper = environment.to_uppercase();
                let normalized = if upper.starts_with("ENVIRONMENT_") {
                    upper
                } else {
                    format!("ENVIRONMENT_{upper}")
                };
                config.insert("environment".into(), normalized.into());
            }
            if let Some(Value::Array(policies)) = config.get_mut("disabled_safety_policies") {
                for policy in policies.iter_mut() {
                    if let Value::String(text) = policy {
                        *text = text.to_uppercase();
                    }
                }
            }
            wire("computerUse", config)
        }
        _ => None,
    })
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

impl GeminiSettings {
    /// The settings of `request` under `provider`, over these.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] when the provider options are not valid
    /// settings or a value is out of range.
    pub fn for_request(&self, request: &ChatRequest, provider: &str) -> Result<Self> {
        let merged = match request.provider_options.get(provider) {
            None | Some(Value::Null) => self.clone(),
            Some(value) => {
                let call: Self = serde_json::from_value(value.clone()).map_err(|e| {
                    Error::InvalidInput(format!("invalid `{provider}` provider options: {e}"))
                })?;
                call.or(self)
            }
        };
        merged.validate()?;
        Ok(merged)
    }

    fn or(self, model: &Self) -> Self {
        let model = model.clone();
        Self {
            top_p: self.top_p.or(model.top_p),
            top_k: self.top_k.or(model.top_k),
            seed: self.seed.or(model.seed),
            candidate_count: self.candidate_count.or(model.candidate_count),
            presence_penalty: self.presence_penalty.or(model.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(model.frequency_penalty),
            response_modalities: self.response_modalities.or(model.response_modalities),
            media_resolution: self.media_resolution.or(model.media_resolution),
            safety_settings: self.safety_settings.or(model.safety_settings),
            cached_content: self.cached_content.or(model.cached_content),
            tools: self.tools.or(model.tools),
            labels: self.labels.or(model.labels),
            tool_config: self.tool_config.or(model.tool_config),
            logprobs: self.logprobs.or(model.logprobs),
            audio_timestamp: self.audio_timestamp.or(model.audio_timestamp),
            // A call keyword argument only.
            generation_config: self.generation_config,
        }
    }

    /// LangChain's field validators.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] with LangChain's message for a value out of range.
    pub fn validate(&self) -> Result<()> {
        let fail = |message: &str| Err(Error::InvalidInput(message.into()));
        if self.top_p.is_some_and(|p| !(0.0..=1.0).contains(&p)) {
            return fail("top_p must be in the range [0.0, 1.0]");
        }
        if self.top_k == Some(0) {
            return fail("top_k must be positive");
        }
        if self.frequency_penalty.is_some_and(|p| !(-2.0..=2.0).contains(&p)) {
            return fail("frequency_penalty must be in the range [-2.0, 2.0]");
        }
        if self.presence_penalty.is_some_and(|p| !(-2.0..=2.0).contains(&p)) {
            return fail("presence_penalty must be in the range [-2.0, 2.0]");
        }
        if let Some(settings) = &self.safety_settings
            && settings.values().any(|v| !v.is_string())
        {
            return fail("safety_settings must be: dict[HarmCategory, HarmBlockThreshold]");
        }
        if let Some(logprobs) = &self.logprobs
            && !(logprobs.is_boolean() || logprobs.is_u64())
        {
            return fail("logprobs must be a boolean or a non-negative integer");
        }
        Ok(())
    }

    /// `responseLogprobs` and `logprobs` of the generation config,
    /// `ChatVertexAI`'s `_generation_config_gemini`.
    pub(crate) fn logprobs_wire(&self) -> (Option<bool>, Option<u64>) {
        match &self.logprobs {
            Some(Value::Bool(true)) => (Some(true), None),
            Some(Value::Number(n)) => match n.as_u64() {
                Some(0) | None => (None, None),
                Some(n) => (Some(true), Some(n)),
            },
            _ => (None, None),
        }
    }

    /// How many top candidates the reply's log probabilities list: `Some(0)`
    /// for `true`, `None` when off.
    pub fn logprobs_top(&self) -> Option<u64> {
        match self.logprobs_wire() {
            (Some(true), top) => Some(top.unwrap_or(0)),
            _ => None,
        }
    }

    /// The `safetySettings` list, `None` when there are none.
    pub(crate) fn safety_settings_wire(&self) -> Option<Vec<Value>> {
        let settings = self.safety_settings.as_ref().filter(|s| !s.is_empty())?;
        Some(
            settings
                .iter()
                .map(|(category, threshold)| {
                    serde_json::json!({"category": category, "threshold": threshold})
                })
                .collect(),
        )
    }

    /// The built-in tools on the wire, each a tool of its own, as
    /// LangChain's `convert_to_genai_function_declarations` builds them:
    /// Interactions-API dicts (`{"type": "google_search"}`) first, then
    /// dicts with one special key (camel-case keys renamed), whose value must
    /// not be null.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] with LangChain's messages for a dict with
    /// several special keys, more than one `google_search_retrieval`, or an
    /// Interactions-only type; also for a tool that is no built-in tool
    /// (function tools go in the request's tools).
    pub(crate) fn builtin_tools_wire(&self) -> Result<Vec<Value>> {
        let Some(tools) = &self.tools else { return Ok(Vec::new()) };
        let mut retrievals = 0;
        let mut out = Vec::with_capacity(tools.len());
        for tool in tools {
            let Some(fields) = tool.as_object() else {
                return Err(Error::InvalidInput(format!(
                    "a built-in tool must be an object, got {tool}"
                )));
            };
            if let Some(wire) = interactions_tool(fields)? {
                out.push(wire);
                continue;
            }
            let renamed: Map<String, Value> =
                if fields.keys().any(|key| CAMEL_ALIASES.iter().any(|(camel, _)| camel == key)) {
                    fields
                        .iter()
                        .map(|(key, value)| {
                            let key = CAMEL_ALIASES
                                .iter()
                                .find(|(camel, _)| camel == key)
                                .map_or(key.as_str(), |(_, snake)| snake);
                            (key.to_owned(), value.clone())
                        })
                        .collect()
                } else {
                    fields.clone()
                };
            let special: Vec<_> = BUILTIN_TOOLS
                .iter()
                .filter(|(name, _)| renamed.get(*name).is_some_and(|v| !v.is_null()))
                .collect();
            match special.as_slice() {
                [(name, wire)] => {
                    if *name == "google_search_retrieval" {
                        retrievals += 1;
                    }
                    let mut tool = Map::new();
                    tool.insert((*wire).to_owned(), camel_keys(&renamed[*name]));
                    out.push(Value::Object(tool));
                }
                [] => {
                    return Err(Error::InvalidInput(format!(
                        "unsupported built-in tool {tool}; function tools go in the request's tools"
                    )));
                }
                several => {
                    let names: Vec<String> =
                        several.iter().map(|(name, _)| format!("'{name}'")).collect();
                    return Err(Error::InvalidInput(format!(
                        "A single tool dict cannot have multiple special tool types. Found: \
                         [{}]. Each special tool type must be in a separate dict or Tool object.",
                        names.join(", ")
                    )));
                }
            }
        }
        if retrievals > 1 {
            return Err(Error::InvalidInput(
                "Providing multiple google_search_retrieval tools is not supported. Only one \
                 google_search_retrieval tool can be used at a time."
                    .into(),
            ));
        }
        Ok(out)
    }

    /// The tool config, LangChain's `tool_config`; without one, the
    /// latitude and longitude of an Interactions-API `google_maps` tool as
    /// `retrievalConfig.latLng`, as `_prepare_request` bridges them.
    pub(crate) fn tool_config_wire(&self) -> Option<Value> {
        if let Some(config) = self.tool_config.as_ref().filter(|c| truthy(c)) {
            return Some(camel_keys(config));
        }
        let maps = self.tools.iter().flatten().find(|tool| {
            tool.get("type").and_then(Value::as_str) == Some("google_maps")
                && tool.get("latitude").is_some_and(|v| !v.is_null())
                && tool.get("longitude").is_some_and(|v| !v.is_null())
        })?;
        let coordinate = |name: &str| maps.get(name).and_then(Value::as_f64).map(Value::from);
        Some(serde_json::json!({"retrievalConfig": {"latLng": {
            "latitude": coordinate("latitude")?,
            "longitude": coordinate("longitude")?,
        }}}))
    }
}

/// Whether `model` is a text-to-speech model, as LangChain tells.
pub(crate) fn is_tts_model(model: &str) -> bool {
    model.ends_with("-tts") || model.contains("-tts-")
}

/// A snake-case name in camel case, as the SDK's alias generator makes it.
pub(crate) fn camel_case(key: &str) -> String {
    let mut camel = String::with_capacity(key.len());
    let mut upper = false;
    for c in key.chars() {
        if c == '_' && !camel.is_empty() {
            upper = true;
        } else if upper {
            camel.push(c.to_ascii_uppercase());
            upper = false;
        } else {
            camel.push(c);
        }
    }
    camel
}

/// The fields of the SDK's `GenerationConfig`, which forbids others.
const GENERATION_CONFIG_FIELDS: &[&str] = &[
    "model_selection_config",
    "response_json_schema",
    "audio_timestamp",
    "candidate_count",
    "enable_affective_dialog",
    "frequency_penalty",
    "logprobs",
    "max_output_tokens",
    "media_resolution",
    "presence_penalty",
    "response_logprobs",
    "response_mime_type",
    "response_modalities",
    "response_schema",
    "routing_config",
    "seed",
    "speech_config",
    "stop_sequences",
    "temperature",
    "thinking_config",
    "top_k",
    "top_p",
    "enable_enhanced_civic_answers",
    "response_format",
    "translation_config",
    "audio_transcription_config",
];

/// The SDK's `Modality` members.
const MODALITIES: &[&str] = &["MODALITY_UNSPECIFIED", "TEXT", "IMAGE", "AUDIO", "VIDEO"];

/// A per-call `generation_config` as the SDK sends it: camel-case keys
/// (values too, except a raw `response_json_schema`), checked as
/// `_merge_generation_config` and `GenerationConfig.model_validate` do.
pub(crate) fn generation_config_wire(config: &Map<String, Value>) -> Result<Map<String, Value>> {
    let mut out = Map::new();
    for (key, value) in config {
        let camel = camel_case(key);
        let Some(field) = GENERATION_CONFIG_FIELDS.iter().find(|f| camel_case(f) == camel) else {
            return Err(Error::InvalidInput(format!(
                "1 validation error for GenerationConfig\n{key}\n  Extra inputs are not permitted"
            )));
        };
        let value = match (*field, value) {
            ("response_json_schema", value) => value.clone(),
            ("response_modalities", Value::Array(items)) => {
                Value::Array(modalities(key == "response_modalities", items)?)
            }
            (_, value) => camel_keys(value),
        };
        out.insert(camel, value);
    }
    Ok(out)
}

/// `response_modalities` names. Under the snake-case key LangChain looks
/// each string up with `getattr(Modality, name)`; otherwise the SDK's
/// case-insensitive enum takes it, and keeps an unknown one with a warning.
fn modalities(snake: bool, items: &[Value]) -> Result<Vec<Value>> {
    if snake && items.first().is_some_and(Value::is_string) {
        return items
            .iter()
            .map(|item| match item.as_str() {
                Some(name) if MODALITIES.contains(&name) => Ok(item.clone()),
                other => Err(Error::InvalidInput(format!(
                    "Invalid response modality: type object 'Modality' has no attribute {}",
                    other.map_or_else(|| item.to_string(), |name| format!("'{name}'"))
                ))),
            })
            .collect();
    }
    Ok(items
        .iter()
        .map(|item| match item.as_str() {
            Some(name) => {
                let upper = name.to_ascii_uppercase();
                if MODALITIES.contains(&upper.as_str()) {
                    upper.into()
                } else {
                    tracing::warn!("{name} is not a valid Modality");
                    item.clone()
                }
            }
            None => item.clone(),
        })
        .collect())
}

/// Snake-case keys in camel case, as the SDK serializes its types.
fn camel_keys(value: &Value) -> Value {
    match value {
        Value::Object(fields) => Value::Object(
            fields.iter().map(|(key, value)| (camel_case(key), camel_keys(value))).collect(),
        ),
        Value::Array(items) => Value::Array(items.iter().map(camel_keys).collect()),
        other => other.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn builtin_tools_go_one_per_tool_in_camel_case() {
        let settings = GeminiSettings {
            tools: Some(vec![
                json!({"google_search": {}}),
                json!({"codeExecution": {}}),
                json!({"google_search_retrieval": {"dynamic_retrieval_config": {"mode": "MODE_DYNAMIC", "dynamic_threshold": 0.5}}}),
            ]),
            ..GeminiSettings::default()
        };
        assert_eq!(
            settings.builtin_tools_wire().unwrap(),
            vec![
                json!({"googleSearch": {}}),
                json!({"codeExecution": {}}),
                json!({"googleSearchRetrieval": {"dynamicRetrievalConfig": {"mode": "MODE_DYNAMIC", "dynamicThreshold": 0.5}}}),
            ]
        );
        let bad = GeminiSettings {
            tools: Some(vec![json!({"google_search": {}, "url_context": {}})]),
            ..GeminiSettings::default()
        };
        let error = bad.builtin_tools_wire().unwrap_err().to_string();
        assert!(error.contains("Found: ['google_search', 'url_context']"), "{error}");
        let none = GeminiSettings {
            tools: Some(vec![json!({"google_search": null})]),
            ..GeminiSettings::default()
        };
        assert!(none.builtin_tools_wire().is_err());
    }

    #[test]
    fn interactions_tools_and_the_maps_bridge() {
        let settings = GeminiSettings {
            tools: Some(vec![
                json!({"type": "google_search", "exclude_domains": ["a.com"], "search_types": ["web_search"]}),
                json!({"type": "google_search", "search_types": ["Enterprise_Web_Search"]}),
                json!({"type": "google_maps", "enable_widget": 1, "latitude": 1, "longitude": 2.5}),
                json!({"type": "computer_use", "environment": "browser",
                       "disabled_safety_policies": ["x"]}),
                json!({"type": "url_context"}),
            ]),
            ..GeminiSettings::default()
        };
        assert_eq!(
            settings.builtin_tools_wire().unwrap(),
            vec![
                json!({"googleSearch": {"excludeDomains": ["a.com"]}}),
                json!({"enterpriseWebSearch": {}}),
                json!({"googleMaps": {"enableWidget": true}}),
                json!({"computerUse": {"environment": "ENVIRONMENT_BROWSER",
                                       "disabledSafetyPolicies": ["X"]}}),
                json!({"urlContext": {}}),
            ]
        );
        assert_eq!(
            settings.tool_config_wire(),
            Some(json!({"retrievalConfig": {"latLng": {"latitude": 1.0, "longitude": 2.5}}}))
        );
        let mcp = GeminiSettings {
            tools: Some(vec![json!({"type": "mcp_server"})]),
            ..GeminiSettings::default()
        };
        assert!(
            mcp.builtin_tools_wire()
                .unwrap_err()
                .to_string()
                .contains("Tool type 'mcp_server' requires the Gemini Interactions API")
        );
    }

    #[test]
    fn validates_like_langchain() {
        let s = GeminiSettings { top_p: Some(1.5), ..GeminiSettings::default() };
        assert!(s.validate().unwrap_err().to_string().contains("top_p must be"));
        let s = GeminiSettings { top_k: Some(0), ..GeminiSettings::default() };
        assert!(s.validate().is_err());
        let s = GeminiSettings { presence_penalty: Some(-3.0), ..GeminiSettings::default() };
        assert!(s.validate().is_err());
        assert!(is_tts_model("gemini-2.5-flash-preview-tts"));
        assert!(!is_tts_model("gemini-2.5-flash"));
    }
}
