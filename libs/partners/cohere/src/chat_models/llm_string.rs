//! `_get_llm_string` of `ChatCohere`, which is not LangChain-serializable.

use langchain_core::language_models::{ChatRequest, params_llm_string, python_float};
use serde_json::{Map, Value, json};

use super::ChatCohere;
use crate::{CITATION_OPTIONS, DOCUMENTS, PROVIDER, SAFETY_MODE, THINKING};

/// Request fields without a `ChatCohere` argument.
fn unsupported(request: &ChatRequest) -> bool {
    request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.reasoning_effort.is_some()
        || request.parallel_tool_calls.is_some()
        || request.strict.is_some()
        || request.tool_choice.is_some()
        || !request.tool_extras.is_empty()
}

impl ChatCohere {
    pub(super) fn python_llm_string(
        &self,
        call: &ChatRequest,
        settings: &ChatRequest,
    ) -> Option<String> {
        // `ChatCohere` takes `stop` but does not send it, and has none of
        // the other settings.
        let defaults = settings.provider_options.get(PROVIDER).filter(|options| !options.is_null());
        if unsupported(settings)
            || settings.max_tokens.is_some()
            || !settings.stop.is_empty()
            || settings.json_mode
            || defaults.is_some()
            || self.options.is_set()
        {
            return None;
        }
        let mut params = Map::new();
        params.insert("model".into(), self.model.as_str().into());
        if let Some(temperature) = settings.temperature {
            params.insert("temperature".into(), python_float(temperature));
        }
        params.insert("_type".into(), "cohere-chat".into());
        Some(params_llm_string(params, bound_kwargs(call)?, &call.stop))
    }
}

/// The keyword arguments `with_structured_output` and `invoke` bind for a
/// call. `bind_tools` binds objects of the Cohere SDK, whose `repr` is not
/// reproduced.
fn bound_kwargs(call: &ChatRequest) -> Option<Map<String, Value>> {
    if unsupported(call) || !call.tools.is_empty() {
        return None;
    }
    let mut kwargs = match call.provider_options.get(PROVIDER) {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(options)) => options.clone(),
        Some(_) => return None,
    };
    let known = [DOCUMENTS, CITATION_OPTIONS, SAFETY_MODE, THINKING];
    if kwargs.keys().any(|key| !known.contains(&key.as_str())) {
        return None;
    }
    if let Some(max_tokens) = call.max_tokens {
        kwargs.insert("max_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = call.temperature {
        kwargs.insert("temperature".into(), python_float(temperature));
    }
    if let Some(schema) = &call.output_schema {
        let format = json!({"type": "json_object", "schema": schema.schema});
        kwargs.insert("response_format".into(), format);
    } else if call.json_mode {
        kwargs.insert("response_format".into(), json!({"type": "json_object"}));
    }
    Some(kwargs)
}
