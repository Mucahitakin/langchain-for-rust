//! `_get_llm_string` of `ChatOllama`.

use langchain_core::language_models::{ChatRequest, ToolChoice, params_llm_string};
use serde_json::{Map, Value, json};

use crate::PROVIDER;

/// Request fields the model does not read.
fn unsupported(request: &ChatRequest) -> bool {
    request.logprobs.is_some()
        || request.top_logprobs.is_some()
        || request.reasoning_effort.is_some()
        || request.parallel_tool_calls.is_some()
        || !request.tool_extras.is_empty()
}

/// `ChatOllama` is not serializable and has no `_identifying_params`, so
/// its string names only the class and the call's arguments. Python's models
/// with other names or options share it, and so do these.
pub(super) fn python_llm_string(call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
    if unsupported(settings) || settings.strict.is_some() || settings.json_mode {
        return None;
    }
    let mut params = Map::new();
    params.insert("_type".into(), "chat-ollama".into());
    Some(params_llm_string(params, bound_kwargs(call)?, &call.stop))
}

/// The keyword arguments `bind_tools`, `with_structured_output` and
/// `invoke` bind for a call.
fn bound_kwargs(call: &ChatRequest) -> Option<Map<String, Value>> {
    // Python's call arguments have only `options`, which replace the
    // model's; these change single ones.
    if unsupported(call) || call.max_tokens.is_some() || call.temperature.is_some() {
        return None;
    }
    let mut kwargs = match call.provider_options.get(PROVIDER) {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(options)) => options.clone(),
        Some(_) => return None,
    };
    if call.tools.is_empty() {
        if call.tool_choice.is_some() || call.strict.is_some() {
            return None;
        }
        // `strict` is dropped.
        if let Some(schema) = &call.output_schema {
            kwargs.insert("format".into(), schema.schema.clone());
        } else if call.json_mode {
            kwargs.insert("format".into(), "json".into());
        }
        return Some(kwargs);
    }
    // `bind_tools` drops the choice and sends the tools; here `None` sends
    // no tools.
    if matches!(call.tool_choice, Some(ToolChoice::None))
        || call.json_mode
        || kwargs.contains_key("tools")
    {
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
    if let Some(strict) = call.strict {
        kwargs.insert("strict".into(), strict.into());
    }
    // An agent's `ProviderStrategy`, which loses to `format`.
    if let Some(schema) = &call.output_schema {
        if kwargs.contains_key("format") {
            return None;
        }
        let mut inner = Map::new();
        inner.insert("name".into(), schema.name.as_str().into());
        inner.insert("schema".into(), schema.schema.clone());
        if call.output_schema_strict == Some(true) {
            inner.insert("strict".into(), true.into());
        }
        kwargs
            .insert("response_format".into(), json!({"type": "json_schema", "json_schema": inner}));
    }
    Some(kwargs)
}
