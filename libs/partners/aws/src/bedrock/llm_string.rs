//! `_get_llm_string` of `ChatBedrock`.

use langchain_core::language_models::{ChatRequest, SerializedModel};
use serde_json::{Map, Value, json};

use super::{ChatBedrock, PROVIDER};
use crate::bedrock_anthropic::tools_system_prompt;
use crate::converse::f32_value;
use crate::llm_string::{ignored_settings, provider_options, unsupported_defaults};

/// Constructor arguments; another one goes to `model_kwargs`.
const FIELDS: [&str; 31] = [
    "name",
    "cache",
    "callbacks",
    "tags",
    "metadata",
    "rate_limiter",
    "disable_streaming",
    "output_version",
    "profile",
    "system_prompt_with_tools",
    "beta_use_converse_api",
    "stop_sequences",
    "stop",
    "region_name",
    "region",
    "credentials_profile_name",
    "config",
    "timeout",
    "max_retries",
    "provider",
    "model_id",
    "model",
    "base_model_id",
    "base_model",
    "model_kwargs",
    "endpoint_url",
    "streaming",
    "guardrails",
    "service_tier",
    "request_metadata",
    // Put on the last message here, a raw body field in Python.
    "cache_control",
];

impl ChatBedrock {
    pub(super) fn python_llm_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
    ) -> Option<String> {
        if ignored_settings(call)
            || unsupported_defaults(settings)
            || settings.reasoning_effort.is_some()
        {
            return None;
        }
        let mut model = self.clone();
        model.max_tokens = settings.max_tokens.or(model.max_tokens);
        model.temperature = settings.temperature.or(model.temperature);
        if !settings.stop.is_empty() {
            model.stop_sequences = Some(settings.stop.clone());
        }
        for (key, value) in provider_options(settings, PROVIDER)? {
            if FIELDS.contains(&key.as_str()) {
                return None;
            }
            model.model_kwargs.insert(key, value);
        }
        // An application inference profile is looked up when the Python
        // model is built.
        if model.base_model_id.is_none() && model.model_id.contains("application-inference-profile")
        {
            return None;
        }
        let converse = model.use_converse?;
        // `trace=False` and no `trace` are the same here.
        if matches!(model.guardrails, Some((_, _, false))) {
            return None;
        }
        let mut kwargs = provider_options(call, PROVIDER)?;
        if converse {
            // These calls do not read the options.
            if !kwargs.is_empty() {
                return None;
            }
            if !call.tools.is_empty() || call.output_schema.is_some() {
                // `bind_tools` and `with_structured_output` bind the
                // Converse model.
                let converse = model.as_converse().ok()??;
                let converse = converse.with_client_fields(model.client.as_converse());
                return converse.python_llm_string(call, &ChatRequest::default());
            }
        }
        if call.output_schema.is_some() || call.reasoning_effort.is_some() {
            return None;
        }
        if call.tools.is_empty() {
            if call.tool_choice.is_some() || call.strict.is_some() {
                return None;
            }
        } else if model.provider == "anthropic" {
            model.check_forced_tool_use(call.tool_choice.as_ref()).ok()?;
            if model.base_model().contains("claude-") {
                kwargs.insert("tools".into(), Value::Array(super::anthropic_tools(&call.tools)));
                if let Some(choice) = &call.tool_choice {
                    kwargs.insert("tool_choice".into(), super::anthropic_tool_choice(choice).ok()?);
                }
            } else {
                // `set_system_prompt_with_tools`; nothing is bound.
                model.system_prompt_with_tools = tools_system_prompt(&call.tools).ok()?;
            }
        }
        if let Some(max_tokens) = call.max_tokens {
            kwargs.insert("max_tokens".into(), max_tokens.into());
        }
        if let Some(temperature) = call.temperature {
            kwargs.insert("temperature".into(), f32_value(temperature));
        }
        Some(model.serialized(converse)?.llm_string(kwargs, &call.stop))
    }

    /// `to_json()`
    fn serialized(&self, converse: bool) -> Option<SerializedModel> {
        // A required provider is missing, or `ultrafast`, which is no
        // value of this class's `service_tier`.
        if self.provider.is_empty()
            || self.service_tier == Some(crate::converse::ServiceTier::Ultrafast)
        {
            return None;
        }
        // `validate_environment` moves these out of `model_kwargs`.
        let mut model_kwargs: Map<String, Value> = self.model_kwargs.clone();
        let mut temperature = self.temperature.map(f32_value);
        if let Some(value) = model_kwargs.shift_remove("temperature") {
            temperature = temperature.or(Some(value).filter(|v| !v.is_null()));
        }
        let mut max_tokens = self.max_tokens.map(Value::from);
        if let Some(value) = model_kwargs.shift_remove("max_tokens")
            && self.max_tokens.is_none_or(|tokens| tokens == 0)
        {
            max_tokens = Some(value).filter(|v| !v.is_null());
        }
        let guardrails = match &self.guardrails {
            Some((identifier, version, trace)) => json!({
                "guardrailIdentifier": identifier, "guardrailVersion": version, "trace": trace,
            }),
            None => {
                json!({"trace": null, "guardrailIdentifier": null, "guardrailVersion": null})
            }
        };
        let stop_keys = self.stop_sequence_keys.clone().map_or_else(
            || {
                json!({
                    "anthropic": "stop_sequences",
                    "amazon": "stopSequences",
                    "ai21": "stop_sequences",
                    "cohere": "stop_sequences",
                    "mistral": "stop_sequences",
                    "nova": "stopSequences",
                })
            },
            Value::Object,
        );
        let system = Some(self.system_prompt_with_tools.as_str()).filter(|s| !s.is_empty());
        let model = SerializedModel::new(&["langchain", "chat_models", "bedrock"], "ChatBedrock")
            .field("system_prompt_with_tools", system)
            .field("beta_use_converse_api", converse.then_some(true))
            .field("stop_sequences", self.stop_sequences.as_ref().map(|stop| json!(stop)))
            .field("provider", self.given_provider.then_some(self.provider.as_str()))
            .field("model_id", Some(self.model_id.as_str()))
            .field("base_model_id", self.base_model_id.as_deref())
            // `build_extra` always sets it.
            .field("model_kwargs", Some(Value::Object(model_kwargs)))
            .field("streaming", self.streaming.then_some(true))
            .field("provider_stop_sequence_key_name_map", Some(stop_keys))
            .field(
                "provider_stop_reason_key_map",
                Some(json!({
                    "anthropic": "stop_reason",
                    "amazon": "completionReason",
                    "ai21": "finishReason",
                    "cohere": "finish_reason",
                    "mistral": "stop_reason",
                })),
            )
            .field("guardrails", Some(guardrails))
            .field("temperature", temperature)
            .field("max_tokens", max_tokens)
            .field("service_tier", self.service_tier.map(crate::converse::ServiceTier::as_str))
            .field("request_metadata", self.request_metadata.clone().map(Value::Object));
        self.client.add_to(model)
    }
}
