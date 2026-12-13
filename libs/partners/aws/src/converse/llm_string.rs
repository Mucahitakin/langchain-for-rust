//! `_get_llm_string` of `ChatBedrockConverse`.

use langchain_core::language_models::{ChatRequest, SerializedModel};
use serde_json::{Map, Value, json};

use super::{ChatBedrockConverse, Streaming, f32_value};
use crate::PROVIDER;
use crate::llm_string::{ignored_settings, provider_options, unsupported_defaults};

impl ChatBedrockConverse {
    pub(crate) fn python_llm_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
    ) -> Option<String> {
        if ignored_settings(call) || unsupported_defaults(settings) {
            return None;
        }
        let model = self.with_settings(settings)?;
        Some(model.serialized()?.llm_string(model.bound_kwargs(call)?, &call.stop))
    }

    /// The model built with `settings` as constructor arguments.
    fn with_settings(&self, settings: &ChatRequest) -> Option<Self> {
        let mut model = self.clone();
        model.max_tokens = settings.max_tokens.or(model.max_tokens);
        model.temperature = settings.temperature.or(model.temperature);
        if !settings.stop.is_empty() {
            model.stop_sequences = Some(settings.stop.clone());
        }
        if let Some(effort) = &settings.reasoning_effort {
            model.reasoning_effort = Some(effort.clone());
        }
        for (key, value) in provider_options(settings, PROVIDER)? {
            match (key.as_str(), value) {
                (_, Value::Null) => {}
                ("additional_model_request_fields", Value::Object(fields)) => {
                    model.additional_model_request_fields.get_or_insert_default().extend(fields);
                }
                ("guardrail_config", value @ Value::Object(_)) => {
                    model.guardrail_config = Some(value);
                }
                ("performance_config", value @ Value::Object(_)) => {
                    model.performance_config = Some(value);
                }
                ("output_config", value @ Value::Object(_)) => model.output_config = Some(value),
                ("request_metadata", Value::Object(metadata)) => {
                    model.request_metadata = Some(metadata);
                }
                _ => return None,
            }
        }
        Some(model)
    }

    /// `to_json()`
    fn serialized(&self) -> Option<SerializedModel> {
        // What `validate_environment` refuses.
        if self.provider.is_empty() {
            return None;
        }
        if let Some(effort) = &self.reasoning_effort {
            self.reasoning_effort_fields(effort, false).ok()?;
        }
        self.validate_nova_reasoning_config().ok()?;
        self.validate_guard_last_turn_only().ok()?;
        // Python looks the base model up when the model is built; here it
        // is known after the first call.
        let base = self.base_model_id.as_ref().or(self.profile_base.get());
        if base.is_none() && self.model_id.contains("application-inference-profile") {
            return None;
        }
        let additional = self.additional_fields();
        let disable_streaming = match self.streaming() {
            Streaming::Enabled => None,
            Streaming::WithoutTools => Some(json!("tool_calling")),
            Streaming::Disabled => Some(json!(true)),
        };
        let model = SerializedModel::new(&["langchain_aws", "chat_models"], "ChatBedrockConverse")
            .field("model_id", Some(self.model_id.as_str()))
            .field("base_model_id", base.map(String::as_str))
            .field("system", (!self.system.is_empty()).then(|| json!(self.system)))
            .field("max_tokens", self.max_tokens)
            .field("stop_sequences", self.stop_sequences.as_ref().map(|stop| json!(stop)))
            .field("temperature", self.temperature.map(f32_value))
            .field("top_p", self.top_p.map(f32_value))
            .field("provider", Some(self.provider.as_str()))
            .field("streaming", self.streaming_field.then_some(true))
            .field("default_headers", self.default_headers.clone().map(Value::Object))
            .field("guardrail_config", self.guardrail_config.clone())
            .field(
                "additional_model_request_fields",
                (!additional.is_empty()).then_some(Value::Object(additional)),
            )
            .field("reasoning_effort", self.reasoning_effort.as_deref())
            .field(
                "additional_model_response_field_paths",
                self.additional_model_response_field_paths.as_ref().map(|paths| json!(paths)),
            )
            .field("supports_tool_choice_values", Some(json!(self.tool_choice_values())))
            .field("performance_config", self.performance_config.clone())
            .field("service_tier", self.service_tier.map(super::ServiceTier::as_str))
            .field("output_config", self.output_config.clone())
            .field("request_metadata", self.request_metadata.clone().map(Value::Object))
            .field("guard_last_turn_only", self.guard_last_turn_only.then_some(true))
            .field("raw_blocks", self.raw_blocks.as_ref().map(|blocks| json!(blocks)))
            .field("disable_streaming", disable_streaming);
        self.client.add_to(model)
    }

    /// The keyword arguments `bind_tools`, `with_structured_output` and
    /// `invoke` bind for a call.
    fn bound_kwargs(&self, call: &ChatRequest) -> Option<Map<String, Value>> {
        let options = provider_options(call, PROVIDER)?;
        let system_tools = options.contains_key("server_tools");
        if call.tools.is_empty()
            && !system_tools
            && (call.tool_choice.is_some() || call.strict.is_some())
        {
            return None;
        }
        // With tools, the schema is an agent's `ProviderStrategy`, which
        // `_generate` turns into `output_config`.
        let response_format = match &call.output_schema {
            Some(_) if options.contains_key("output_config") => return None,
            Some(schema) if !call.tools.is_empty() => {
                let mut inner = Map::new();
                inner.insert("name".into(), schema.name.as_str().into());
                inner.insert("schema".into(), schema.schema.clone());
                if call.output_schema_strict == Some(true) {
                    inner.insert("strict".into(), true.into());
                }
                Some(json!({"type": "json_schema", "json_schema": inner}))
            }
            Some(_) if call.output_schema_strict.is_some() => return None,
            _ => None,
        };
        let mut kwargs = self.kwargs(call).ok()?;
        if let Some(format) = response_format {
            kwargs.shift_remove("output_config");
            kwargs.insert("response_format".into(), format);
        }
        if system_tools && let Some(config) = kwargs.shift_remove("tool_config") {
            kwargs.insert("toolConfig".into(), config);
        } else if !call.tools.is_empty() {
            // `bind(tool_choice=resolved_tool_choice)`, also when `None`.
            kwargs.entry("tool_choice").or_insert(Value::Null);
        }
        Some(kwargs)
    }
}
