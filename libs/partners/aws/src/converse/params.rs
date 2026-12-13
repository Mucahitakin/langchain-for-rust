//! The request body of `Converse` and `ConverseStream`, as
//! `ChatBedrockConverse._converse_params` and `_prepare` build it.

use langchain_core::language_models::set_additional_properties_false as close_strict;
use langchain_core::language_models::{ChatRequest, ToolChoice};
use langchain_core::{Error, Result};
use serde_json::{Map, Value, json};

use super::messages::{self, is_cache_point};
use super::{ChatBedrockConverse, ServiceTier};
use crate::PROVIDER;
use crate::util::{drop_none, py_dumps, single, snake_to_camel_keys, str_of, truthy};

/// Keyword arguments `_converse_params` takes, in camel case.
const PARAMS: &[&str] = &[
    "stopSequences",
    "maxTokens",
    "temperature",
    "topP",
    "tools",
    "toolChoice",
    "toolConfig",
    "additionalModelRequestFields",
    "additionalModelResponseFieldPaths",
    "guardrailConfig",
    "performanceConfig",
    "serviceTier",
    "requestMetadata",
    "outputConfig",
    "modelId",
    "inferenceConfig",
    "stream",
];

/// Nova system tools `bind_tools` recognizes by name.
const NOVA_SYSTEM_TOOLS: &[&str] = &["nova_grounding", "nova_code_interpreter"];

/// `_MAX_CACHE_POINTS`.
const MAX_CACHE_POINTS: usize = 4;

/// The body of one call and the model id of its path.
pub(crate) struct Prepared {
    pub(crate) model_id: String,
    pub(crate) body: Map<String, Value>,
    /// Whether the call has a `tools` keyword argument, which turns
    /// streaming off for models that stream only without tools
    /// (system tools go in `toolConfig` instead).
    pub(crate) has_tools: bool,
}

/// `thinking_in_params`.
fn thinking_in_params(params: &Map<String, Value>) -> bool {
    matches!(
        params.get("thinking").and_then(|t| t.get("type")).and_then(Value::as_str),
        Some("enabled" | "adaptive")
    )
}

/// `thinking_enabled_in_params`.
pub(crate) fn thinking_enabled(model: &str, params: &Map<String, Value>) -> bool {
    if model.contains("deepseek.v3") {
        let effort = params.get("reasoning_effort");
        return truthy(effort)
            && !["none", "low", "medium"].contains(&py_str(effort).to_lowercase().as_str());
    }
    thinking_in_params(params)
}

fn py_str(value: Option<&Value>) -> String {
    match value {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// `forced_tool_choice_unsupported`.
pub(crate) fn forced_tool_choice_unsupported(model: &str) -> bool {
    ["claude-fable-5-1", "claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5"]
        .iter()
        .any(|m| model.contains(m))
}

/// `thinking_forced_tool_use_unsupported`.
pub(crate) fn thinking_forced_tool_use_unsupported(model: &str) -> bool {
    if model.contains("claude-opus-4-8") {
        return false;
    }
    ["claude-3-7-", "claude-sonnet-4", "claude-opus-4", "claude-haiku-4", "deepseek.v3"]
        .iter()
        .any(|m| model.contains(m))
}

/// The tool choices a model takes when none are configured, as
/// `validate_environment` infers `supports_tool_choice_values`.
pub(crate) fn inferred_tool_choice_values(
    base_model: &str,
    additional: &Map<String, Value>,
) -> Vec<&'static str> {
    let all = vec!["auto", "any", "tool"];
    // Python matches the base model id as it is, not lower-cased.
    let base = base_model;
    if base.contains("claude") {
        if forced_tool_choice_unsupported(base)
            || (thinking_forced_tool_use_unsupported(base) && thinking_in_params(additional))
        {
            return vec!["auto"];
        }
        return all;
    }
    if base.contains("grok")
        || base.starts_with("zai.glm-")
        || (base.starts_with("openai.gpt-") && !base.contains("gpt-oss"))
    {
        return all;
    }
    if base.contains("llama4") {
        return vec!["auto"];
    }
    if base.contains("llama3") {
        if base.contains("llama3-1") || base.contains("llama3-3") {
            return vec!["auto"];
        }
        if base.contains("llama3-2") && (base.contains("11b") || base.contains("90b")) {
            return vec!["auto"];
        }
        return Vec::new();
    }
    if base.contains("mistral-large") {
        return vec!["auto", "any"];
    }
    if base.contains("nova") || base.starts_with("amazon.ergo") {
        return all;
    }
    if base.contains("deepseek") && !base.contains("r1-v1") {
        if thinking_enabled(base, additional) {
            return vec!["auto"];
        }
        return all;
    }
    Vec::new()
}

/// `reasoning_effort_additional_fields`.
/// `warn`: log when the model takes no effort.
pub(crate) fn reasoning_effort_fields(
    base_model: &str,
    effort: &str,
    warn: bool,
) -> Map<String, Value> {
    let model = base_model.to_lowercase();
    let value = if model.starts_with("amazon.nova-2") {
        json!({"reasoningConfig": {"type": "enabled", "maxReasoningEffort": effort}})
    } else if model.contains("claude") {
        json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}})
    } else if model.starts_with("openai.gpt-oss") {
        json!({"reasoning_effort": effort})
    } else if model.starts_with("openai.gpt-") {
        json!({"reasoning": {"effort": effort}})
    } else if ["moonshot.", "moonshotai.", "zai.glm-"].iter().any(|p| model.starts_with(p)) {
        json!({"reasoning_effort": effort})
    } else {
        if warn {
            tracing::warn!("reasoning_effort is not supported for model {base_model}; ignoring.");
        }
        json!({})
    };
    match value {
        Value::Object(fields) => fields,
        _ => Map::new(),
    }
}

/// `_format_tool_choice`.
fn format_tool_choice(choice: &Value) -> Value {
    match choice {
        Value::String(kind) if kind == "auto" || kind == "any" => single(kind, json!({})),
        Value::String(name) => json!({"tool": {"name": name}}),
        other => other.clone(),
    }
}

/// `_format_tools`.
fn format_tools(tools: &[Value]) -> Vec<Value> {
    let mut out = Vec::with_capacity(tools.len());
    for tool in tools {
        if is_cache_point(tool) {
            out.push(tool.clone());
            continue;
        }
        let mut formatted = if tool.get("toolSpec").is_some() {
            tool.clone()
        } else {
            let mut spec = tool.get("function").cloned().unwrap_or_else(|| tool.clone());
            if let Value::Object(spec) = &mut spec {
                let parameters = spec.shift_remove("parameters").unwrap_or(Value::Null);
                spec.insert("inputSchema".into(), json!({"json": parameters}));
            }
            json!({"toolSpec": spec})
        };
        if let Some(Value::Object(spec)) = formatted.get_mut("toolSpec") {
            let name = spec.get("name").cloned().unwrap_or(Value::Null);
            if !truthy(spec.get("description")) {
                spec.insert("description".into(), name);
            }
        }
        out.push(formatted);
    }
    out
}

/// `convert_to_openai_tool(tool, strict=strict)` of a request's tool.
fn openai_tool(tool: &langchain_core::tools::ToolDefinition, strict: Option<bool>) -> Value {
    let mut function = Map::new();
    function.insert("name".into(), tool.name.clone().into());
    function.insert("description".into(), tool.description.clone().into());
    let mut parameters = tool.parameters.clone();
    if strict == Some(true) {
        close_strict(&mut parameters);
    }
    function.insert("parameters".into(), parameters);
    if let Some(strict) = strict {
        function.insert("strict".into(), strict.into());
    }
    json!({"type": "function", "function": function})
}

/// `_set_additional_properties_false` of `ChatBedrockConverse`.
pub(crate) fn set_additional_properties_false(schema: &mut Value) {
    let Value::Object(object) = schema else { return };
    if object.get("type").and_then(Value::as_str) == Some("object") {
        object.insert("additionalProperties".into(), Value::Bool(false));
        if let Some(Value::Object(properties)) = object.get_mut("properties") {
            properties.values_mut().for_each(set_additional_properties_false);
        }
    }
    if let Some(items @ Value::Object(_)) = object.get_mut("items") {
        set_additional_properties_false(items);
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(definitions)) = object.get_mut(key) {
            definitions.values_mut().for_each(set_additional_properties_false);
        }
    }
    for key in ["allOf", "anyOf", "oneOf"] {
        if let Some(Value::Array(children)) = object.get_mut(key) {
            children.iter_mut().for_each(set_additional_properties_false);
        }
    }
}

/// `outputConfig` of a JSON schema, as `with_structured_output(method=
/// "json_schema")` and `_response_format_to_output_config` build it
/// (`json.dumps(..., ensure_ascii=False)`: `ascii` false).
fn output_config(mut schema: Value, name: &str, description: &str, ascii: bool) -> Result<Value> {
    set_additional_properties_false(&mut schema);
    Ok(json!({"textFormat": {
        "type": "json_schema",
        "structure": {"jsonSchema": {
            "schema": py_dumps(&schema, ascii)?,
            "name": name,
            "description": description,
        }},
    }}))
}

/// `_response_format_to_output_config`.
fn response_format_to_output_config(format: &Value) -> Result<Value> {
    if str_of(format.get("type")) != "json_schema" {
        return Err(Error::InvalidInput(format!(
            "Unsupported response_format type: {}. Only 'json_schema' is supported.",
            py_str(format.get("type"))
        )));
    }
    let empty = json!({});
    let block = format.get("jsonSchema").or_else(|| format.get("json_schema")).unwrap_or(&empty);
    let mut schema = block.get("schema").cloned().unwrap_or_else(|| json!({}));
    if let Value::String(text) = &schema {
        schema = serde_json::from_str(text).map_err(|e| Error::InvalidInput(e.to_string()))?;
    }
    let name = block.get("name").and_then(Value::as_str).unwrap_or("output_schema");
    let description = block.get("description").and_then(Value::as_str).unwrap_or(name);
    output_config(schema, name, description, false)
}

impl ChatBedrockConverse {
    /// `_resolve_tool_choice`.
    fn resolve_tool_choice(&self, choice: &ToolChoice) -> Result<Value> {
        let choice = match choice {
            ToolChoice::Auto => json!("auto"),
            ToolChoice::Any | ToolChoice::Required => json!("any"),
            ToolChoice::None => json!("none"),
            ToolChoice::Tool(name) => json!(name),
            other => {
                return Err(Error::InvalidInput(format!("unsupported tool choice {other:?}")));
            }
        };
        let formatted = format_tool_choice(&choice);
        let kind = formatted.as_object().and_then(|o| o.keys().next()).cloned().unwrap_or_default();
        let supported = self.tool_choice_values();
        if supported.contains(&kind) {
            return Ok(formatted);
        }
        let base = self.base_model();
        if thinking_enabled(&base, &self.additional_fields())
            && supported.iter().any(|s| s == "auto")
        {
            let requested = langchain_core::utils::python::repr_value(&choice);
            tracing::warn!(
                "tool_choice={requested} is not supported when thinking is enabled. Downgrading \
                 to tool_choice='auto'. The model will decide whether to call tools."
            );
            return Ok(json!({"auto": {}}));
        }
        let message = if supported.is_empty() {
            format!("Model {base} does not currently support tool_choice.")
        } else {
            // Python prints the tuple: `('auto',)` or `('auto', 'any')`.
            let items: Vec<String> = supported.iter().map(|s| format!("'{s}'")).collect();
            let tuple = if items.len() == 1 {
                format!("({},)", items[0])
            } else {
                format!("({})", items.join(", "))
            };
            format!(
                "Model {base} does not currently support tool_choice of type {kind}. The \
                 following tool_choice types are supported: {tuple}."
            )
        };
        Err(Error::InvalidInput(format!(
            "{message} Please see \
             https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html \
             for the latest documentation on models that support tool choice."
        )))
    }

    /// The keyword arguments of a call: the provider options, then what
    /// the request sets, as `bind`, `bind_tools` and `invoke` give them.
    pub(super) fn kwargs(&self, request: &ChatRequest) -> Result<Map<String, Value>> {
        let mut kwargs = match request.provider_options.get(PROVIDER) {
            Some(Value::Object(options)) => options.clone(),
            Some(Value::Null) | None => Map::new(),
            Some(_) => {
                return Err(Error::InvalidInput(format!(
                    "provider_options[{PROVIDER:?}] must be an object"
                )));
            }
        };
        let server_tools = kwargs.shift_remove("server_tools");
        if let Some(max) = request.max_tokens {
            kwargs.insert("max_tokens".into(), max.into());
        }
        if let Some(temperature) = request.temperature {
            kwargs.insert("temperature".into(), crate::converse::f32_value(temperature));
        }
        if let Some(effort) = &request.reasoning_effort {
            kwargs.insert("reasoning_effort".into(), effort.clone().into());
        }
        if let Some(schema) = &request.output_schema
            && !kwargs.contains_key("output_config")
        {
            // `str(schema.get("title", schema.get("name", "output_schema")))`
            // and `str(schema.get("description", schema_name))`: a key that
            // is present is used whatever its value.
            let name = schema
                .schema
                .get("title")
                .or_else(|| schema.schema.get("name"))
                .map(|t| py_str(Some(t)))
                .unwrap_or_else(|| "output_schema".into());
            let description = schema
                .schema
                .get("description")
                .map(|d| py_str(Some(d)))
                .or_else(|| request.output_schema_description.clone())
                .unwrap_or_else(|| name.clone());
            kwargs.insert(
                "output_config".into(),
                output_config(schema.schema.clone(), &name, &description, false)?,
            );
        }
        let system_tools: Vec<Value> = match server_tools {
            Some(Value::Array(tools)) => tools
                .into_iter()
                .map(|t| match t {
                    Value::String(name) if NOVA_SYSTEM_TOOLS.contains(&name.as_str()) => {
                        json!({"systemTool": {"name": name}})
                    }
                    Value::String(name) => single("systemTool", json!({"name": name})),
                    other => other,
                })
                .collect(),
            Some(Value::Null) | None => Vec::new(),
            Some(_) => return Err(Error::InvalidInput("`server_tools` must be a list".into())),
        };
        let mut tool_choice = match &request.tool_choice {
            Some(choice) if !request.tools.is_empty() || !system_tools.is_empty() => {
                Some(self.resolve_tool_choice(choice)?)
            }
            _ => None,
        };
        if !system_tools.is_empty() {
            // `bind_tools` binds `disable_streaming=True`, which
            // `BaseChatModel` does not read: the call still streams.
            kwargs.insert("disable_streaming".into(), true.into());
            let base = self.base_model().to_lowercase();
            if request.tools.is_empty()
                && base.contains("nova")
                && tool_choice
                    .as_ref()
                    .is_some_and(|c| c.get("any").is_some() || c.get("tool").is_some())
            {
                let kind = if tool_choice.as_ref().is_some_and(|c| c.get("any").is_some()) {
                    "any"
                } else {
                    "tool"
                };
                tracing::warn!(
                    "tool_choice={kind} is not supported when using only systemTools. \
                     Downgrading to tool_choice='auto'."
                );
                tool_choice = Some(json!({"auto": {}}));
            }
            let custom: Vec<Value> = request.tools.iter().map(|t| openai_tool(t, None)).collect();
            let mut tools = format_tools(&custom);
            if let Some(strict) = request.strict {
                for tool in &mut tools {
                    if let Some(Value::Object(spec)) = tool.get_mut("toolSpec") {
                        spec.insert("strict".into(), strict.into());
                    }
                }
            }
            tools.extend(system_tools);
            let mut config = Map::new();
            config.insert("tools".into(), Value::Array(tools));
            if let Some(choice) = tool_choice {
                config.insert("toolChoice".into(), choice);
            }
            kwargs.insert("tool_config".into(), Value::Object(config));
        } else if !request.tools.is_empty() {
            let tools: Vec<Value> =
                request.tools.iter().map(|t| openai_tool(t, request.strict)).collect();
            kwargs.insert("tools".into(), Value::Array(tools));
            if let Some(choice) = tool_choice {
                kwargs.insert("tool_choice".into(), choice);
            }
        }
        Ok(kwargs)
    }

    /// `_prepare` and `_converse_params`: the request body of a call.
    pub(crate) fn prepare(&self, request: &ChatRequest) -> Result<Prepared> {
        // `validate_environment`'s checks, again: the base model, provider
        // or profile may have been set after the fields they decide.
        if let Some(effort) = &self.reasoning_effort {
            self.reasoning_effort_fields(effort, false)?;
        }
        self.validate_nova_reasoning_config()?;
        self.validate_guard_last_turn_only()?;
        self.warn_if_streaming_disabled();
        let base = self.base_model();
        let (mut messages, mut system) = match &self.raw_blocks {
            Some(blocks) => (blocks.clone(), Vec::new()),
            None => {
                let converted = messages::messages_to_bedrock(
                    &request.messages,
                    &self.system,
                    &base,
                    &self.provider,
                    self.model_profile().mid_conversation_system_messages.unwrap_or(false),
                )?;
                (converted.messages, converted.system)
            }
        };
        if self.guard_last_turn_only {
            apply_guard_last_turn_only(&mut messages);
        }
        let mut kwargs = self.kwargs(request)?;
        kwargs.shift_remove("disable_streaming");
        let has_tools = kwargs.get("tools").is_some_and(|t| truthy(Some(t)));
        let mut additional = match kwargs.shift_remove("additional_model_request_fields") {
            Some(Value::Object(fields)) => Some(fields),
            _ => None,
        };
        if let Some(effort) = kwargs.shift_remove("reasoning_effort").filter(|e| !e.is_null()) {
            let fields = self.reasoning_effort_fields(&py_str(Some(&effort)), true)?;
            if !fields.is_empty() {
                let mut merged = fields;
                merged.extend(additional.unwrap_or_default());
                additional = Some(merged);
            }
        }
        if let Some(format) = kwargs.shift_remove("response_format").filter(|f| truthy(Some(f)))
            && !kwargs.contains_key("output_config")
        {
            kwargs.insert("output_config".into(), response_format_to_output_config(&format)?);
        }
        let cache_control = kwargs.shift_remove("cache_control");
        let camel =
            snake_to_camel_keys(&Value::Object(kwargs), &["inputSchema", "properties", "thinking"]);
        let mut params = match camel {
            Value::Object(params) => params,
            _ => Map::new(),
        };
        if let Some(unknown) = params.keys().find(|k| !PARAMS.contains(&k.as_str())) {
            return Err(Error::InvalidInput(format!(
                "ChatBedrockConverse._converse_params() got an unexpected keyword argument \
                 '{unknown}'"
            )));
        }
        let mut params = self.converse_params(&mut params, &request.stop, additional)?;
        apply_cache_points(self, cache_control.as_ref(), &mut system, &mut messages, &mut params);
        if params.get("toolConfig").is_none() && messages::has_tool_blocks(&messages) {
            tracing::warn!(
                "Tool messages (toolUse/toolResult) detected without toolConfig. Converting tool \
                 blocks to text format to avoid ValidationException."
            );
            tracing::warn!(
                "Tool messages were passed without toolConfig, converting to text format"
            );
            messages = messages::tool_blocks_to_text(messages)?;
        }
        let model_id = match params.shift_remove("modelId") {
            Some(Value::String(id)) => id,
            _ => self.model_id.clone(),
        };
        let mut body = Map::new();
        body.insert("messages".into(), Value::Array(messages));
        body.insert("system".into(), Value::Array(system));
        body.extend(params);
        Ok(Prepared { model_id, body, has_tools })
    }

    /// `_converse_params`.
    fn converse_params(
        &self,
        params: &mut Map<String, Value>,
        stop: &[String],
        additional: Option<Map<String, Value>>,
    ) -> Result<Map<String, Value>> {
        let mut take = |key: &str| params.shift_remove(key).filter(|v| !v.is_null());
        let mut inference_config = take("inferenceConfig").filter(|c| truthy(Some(c)));
        let tools = take("tools");
        let tool_choice = take("toolChoice");
        let mut tool_config = take("toolConfig").filter(|c| truthy(Some(c)));
        let own_fields = self.additional_fields();
        if inference_config.is_none() {
            let final_fields = match &additional {
                Some(fields) if !fields.is_empty() => fields.clone(),
                _ => own_fields.clone(),
            };
            let reasoning = final_fields.get("reasoningConfig");
            let unset_max = reasoning.and_then(|r| r.get("type")).and_then(Value::as_str)
                == Some("enabled")
                && reasoning.and_then(|r| r.get("maxReasoningEffort")).and_then(Value::as_str)
                    == Some("high");
            let max_tokens = if unset_max {
                Value::Null
            } else {
                take("maxTokens")
                    .filter(|m| truthy(Some(m)))
                    .or_else(|| self.max_tokens.map(Value::from))
                    .unwrap_or(Value::Null)
            };
            let mut temperature = take("temperature")
                .or_else(|| self.temperature.map(crate::converse::f32_value))
                .unwrap_or(Value::Null);
            let mut top_p = take("topP")
                .or_else(|| self.top_p.map(crate::converse::f32_value))
                .unwrap_or(Value::Null);
            // Models whose profile has `temperature: false` reject both.
            if self.model_profile().temperature == Some(false) {
                let mut ignored = Vec::new();
                if !temperature.is_null() {
                    ignored.push("temperature");
                }
                if !top_p.is_null() {
                    ignored.push("top_p");
                }
                if !ignored.is_empty() {
                    tracing::warn!(
                        "Model {} does not support {}; ignoring the provided value{}.",
                        self.base_model(),
                        ignored.join(" or "),
                        if ignored.len() > 1 { "s" } else { "" }
                    );
                }
                temperature = Value::Null;
                top_p = Value::Null;
            }
            let stop_sequences = if !stop.is_empty() {
                json!(stop)
            } else {
                take("stopSequences")
                    .filter(|s| truthy(Some(s)))
                    .or_else(|| self.stop_sequences.clone().map(Value::from))
                    .unwrap_or(Value::Null)
            };
            inference_config = Some(json!({
                "maxTokens": max_tokens,
                "temperature": temperature,
                "topP": top_p,
                "stopSequences": stop_sequences,
            }));
        }
        if tool_config.is_none()
            && let Some(Value::Array(tools)) = tools.filter(|t| truthy(Some(t)))
        {
            let choice = tool_choice.filter(|c| truthy(Some(c))).map(|c| format_tool_choice(&c));
            tool_config = Some(json!({
                "tools": format_tools(&tools),
                "toolChoice": choice,
            }));
        }
        // `serviceTier or self.service_tier`.
        let mut tier = take("serviceTier")
            .filter(|t| truthy(Some(t)))
            .map(|t| py_str(Some(&t)))
            .or_else(|| self.service_tier.map(|t| t.as_str().to_owned()));
        let mut merged = own_fields;
        merged.extend(additional.unwrap_or_default());
        if tier.as_deref() == Some(ServiceTier::Ultrafast.as_str()) {
            merged.entry("service_tier").or_insert_with(|| "ultrafast".into());
            tier = None;
        }
        let guardrail = take("guardrailConfig")
            .filter(|g| truthy(Some(g)))
            .or_else(|| self.guardrail_config.clone())
            .map(|g| snake_to_camel_keys(&g, &[]));
        let mut out = Map::new();
        out.insert(
            "modelId".into(),
            take("modelId")
                .filter(|m| truthy(Some(m)))
                .unwrap_or_else(|| self.model_id.clone().into()),
        );
        out.insert("inferenceConfig".into(), inference_config.unwrap_or(Value::Null));
        out.insert("toolConfig".into(), tool_config.unwrap_or(Value::Null));
        out.insert(
            "additionalModelRequestFields".into(),
            if merged.is_empty() { Value::Null } else { Value::Object(merged) },
        );
        out.insert(
            "additionalModelResponseFieldPaths".into(),
            take("additionalModelResponseFieldPaths")
                .filter(|p| truthy(Some(p)))
                .or_else(|| self.additional_model_response_field_paths.clone().map(Value::from))
                .unwrap_or(Value::Null),
        );
        out.insert("guardrailConfig".into(), guardrail.unwrap_or(Value::Null));
        out.insert(
            "performanceConfig".into(),
            take("performanceConfig")
                .filter(|p| truthy(Some(p)))
                .or_else(|| self.performance_config.clone())
                .unwrap_or(Value::Null),
        );
        out.insert(
            "serviceTier".into(),
            tier.filter(|t| !t.is_empty()).map_or(Value::Null, |t| json!({"type": t})),
        );
        out.insert(
            "requestMetadata".into(),
            take("requestMetadata")
                .filter(|m| truthy(Some(m)))
                .or_else(|| self.request_metadata.clone().map(Value::Object))
                .unwrap_or(Value::Null),
        );
        out.insert(
            "outputConfig".into(),
            take("outputConfig")
                .filter(|c| truthy(Some(c)))
                .or_else(|| self.output_config.clone())
                .unwrap_or(Value::Null),
        );
        match drop_none(Value::Object(out)) {
            Value::Object(out) => Ok(out),
            _ => Ok(Map::new()),
        }
    }
}

/// `_apply_guard_last_turn_only`: the text of the last user turn becomes
/// guard content, so guardrails check only it.
fn apply_guard_last_turn_only(messages: &mut [Value]) {
    let Some(message) = messages.iter_mut().rev().find(|m| str_of(m.get("role")) == "user") else {
        return;
    };
    let Some(Value::Array(content)) = message.get_mut("content") else { return };
    let mut has_text = false;
    for block in content.iter_mut() {
        if let Some(text) = block.get("text").cloned() {
            has_text = true;
            *block = json!({"guardContent": {"text": {"text": text}}});
        }
    }
    if !has_text {
        content.push(json!({"guardContent": {"text": {"text": "[tool_result]"}}}));
    }
}

fn has_cache_point(blocks: &[Value]) -> bool {
    blocks.iter().any(is_cache_point)
}

/// `_apply_cache_points`: cache points at the end of the system prompt,
/// the last message, the tools, and (for Anthropic models) the message
/// before the last, up to four in all.
fn apply_cache_points(
    model: &ChatBedrockConverse,
    cache_control: Option<&Value>,
    system: &mut Vec<Value>,
    messages: &mut [Value],
    params: &mut Map<String, Value>,
) {
    let Some(cache_control) = cache_control.filter(|c| truthy(Some(c))) else { return };
    let base = model.base_model().to_lowercase();
    let is_nova = base.contains("amazon.nova");
    let is_anthropic = model.provider == "anthropic" || base.contains("anthropic");
    let mut cache_point = Map::new();
    cache_point.insert("type".into(), "default".into());
    if let Some(ttl) = cache_control.get("ttl").filter(|t| truthy(Some(t)))
        && ttl.as_str() != Some("5m")
        && !is_nova
    {
        cache_point.insert("ttl".into(), ttl.clone());
    }
    let block = json!({"cachePoint": cache_point});
    let count = |blocks: Option<&Vec<Value>>| {
        blocks.map_or(0, |b| b.iter().filter(|x| is_cache_point(x)).count())
    };
    let tools_count =
        count(params.get("toolConfig").and_then(|c| c.get("tools")).and_then(Value::as_array));
    let manual = count(Some(system))
        + tools_count
        + messages.iter().map(|m| count(m.get("content").and_then(Value::as_array))).sum::<usize>();
    if manual >= MAX_CACHE_POINTS {
        tracing::debug!("{manual} cache points already set; adding none");
        return;
    }
    let mut budget = MAX_CACHE_POINTS - manual;
    if budget > 0 && !system.is_empty() && !has_cache_point(system) {
        system.push(block.clone());
        budget -= 1;
    }
    if budget > 0
        && let Some(Value::Array(last)) = messages.last_mut().and_then(|m| m.get_mut("content"))
    {
        let tool_blocks =
            last.iter().any(|b| b.get("toolResult").is_some() || b.get("toolUse").is_some());
        if !(is_nova && tool_blocks) && !has_cache_point(last) {
            last.push(block.clone());
            budget -= 1;
        }
    }
    if budget > 0
        && !is_nova
        && let Some(Value::Array(tools)) =
            params.get_mut("toolConfig").and_then(|c| c.get_mut("tools"))
        && !tools.is_empty()
        && !has_cache_point(tools)
    {
        tools.push(block.clone());
        budget -= 1;
    }
    let len = messages.len();
    if budget > 0
        && is_anthropic
        && !is_nova
        && manual == 0
        && len >= 2
        && let Some(Value::Array(penultimate)) = messages[len - 2].get_mut("content")
        && !has_cache_point(penultimate)
        && penultimate.last().is_none_or(|b| b.get("reasoningContent").is_none())
    {
        penultimate.push(block);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closes_objects_and_formats_tools() {
        let mut schema = json!({"type": "object", "properties": {"a": {"type": "object"}},
                                "anyOf": [{"type": "object"}]});
        set_additional_properties_false(&mut schema);
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["properties"]["a"]["additionalProperties"], false);
        assert_eq!(schema["anyOf"][0]["additionalProperties"], false);
        let tools = format_tools(&[json!({"type": "function", "function": {
            "name": "t", "description": "", "parameters": {"type": "object"}}})]);
        assert_eq!(
            tools,
            vec![json!({"toolSpec": {
            "name": "t", "description": "t", "inputSchema": {"json": {"type": "object"}}}})]
        );
        assert_eq!(format_tool_choice(&json!("any")), json!({"any": {}}));
        assert_eq!(format_tool_choice(&json!("t")), json!({"tool": {"name": "t"}}));
    }
}
