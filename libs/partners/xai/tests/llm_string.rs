//! `llm_string` against what `_get_llm_string` of `ChatXAI` gives.
//! `snapshot` holds the serialized model of the package's own tests
//! (`__snapshots__`).
//! None of the variables LangChain reads are expected to be set.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_xai::*;
use serde_json::{Map, Value, json};

fn key() -> SecretString {
    SecretString::new("k")
}

fn string(model: &dyn ChatModel, call: &ChatRequest) -> Option<String> {
    model.llm_string(call, &ChatRequest::default())
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

/// `convert_to_openai_tool` of [`weather`].
const WEATHER: &str = concat!(
    "{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather.', ",
    "'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}",
);
const NAMED: &str = "{'type': 'function', 'function': {'name': 'get_weather'}}";

fn tools(choice: Option<ToolChoice>) -> ChatRequest {
    ChatRequest { tool_choice: choice, ..ChatRequest::default().with_tools(vec![weather()]) }
}

/// The serialized model of a string, and its call.
fn parts(string: &str) -> (Value, &str) {
    let (model, call) = string.split_once("---").unwrap();
    (serde_json::from_str(model).unwrap(), call)
}

/// The settings of `ChatModelUnitTests`: `temperature=0`, `max_tokens=100`.
fn standard_settings() -> ChatRequest {
    ChatRequest::default().with_temperature(0.0).with_max_tokens(100)
}

const DEFAULT: &str = concat!(
    r#"{"id": ["langchain_xai", "chat_models", "ChatXAI"], "kwargs": {"model_name": "grok-4", "#,
    r#""stream_usage": true, "xai_api_base": "https://api.x.ai/v1/", "xai_api_key": "#,
    r#"{"id": ["XAI_API_KEY"], "lc": 1, "type": "secret"}}, "lc": 1, "name": "ChatXAI", "#,
    r#""type": "constructor"}---"#,
);

#[test]
fn default_stop_and_tools() {
    let model = ChatXai::new("grok-4", &key()).unwrap();
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        format!("{DEFAULT}[('stop', None)]")
    );
    let call = ChatRequest::default().with_stop(["x"]);
    assert_eq!(string(&model, &call).unwrap(), format!("{DEFAULT}[('stop', ['x'])]"));
    let mut call = tools(Some(ToolChoice::Tool("get_weather".into())));
    assert_eq!(
        string(&model, &call).unwrap(),
        format!("{DEFAULT}[('stop', None), ('tool_choice', {NAMED}), ('tools', [{WEATHER}])]")
    );
    // `with_structured_output`; its mark is missing with `strict=True`.
    call.parallel_tool_calls = Some(false);
    assert_eq!(string(&model, &call), None);
    call.provider_options =
        Map::from_iter([(model.provider().to_owned(), json!({"_leave_strict_unset": true}))]);
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            "{DEFAULT}[('_leave_strict_unset', True), ('parallel_tool_calls', False), \
             ('stop', None), ('tool_choice', {NAMED}), ('tools', [{WEATHER}])]"
        )
    );
}

#[test]
fn fields() {
    let model = ChatXai::with_config("grok-4", &key(), HttpConfig::new("https://p.example/v1"))
        .and_then(|m| m.with_reasoning_effort("low"))
        .and_then(|m| m.with_body_field("search_parameters", json!({"mode": "auto"})))
        .unwrap();
    let string = string(&model, &ChatRequest::default()).unwrap();
    assert_eq!(
        parts(&string).0["kwargs"],
        json!({
            "model_name": "grok-4",
            "reasoning_effort": "low",
            "search_parameters": {"mode": "auto"},
            "stream_usage": true,
            "xai_api_base": "https://p.example/v1",
            "xai_api_key": {"id": ["XAI_API_KEY"], "lc": 1, "type": "secret"},
        })
    );
}

#[test]
fn snapshot() {
    let mut config = HttpConfig::new("https://api.x.ai/v1");
    config.timeout = Duration::from_secs(60);
    let model = ChatXai::with_config("grok-4", &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]))
        .with_constructor_argument("max_retries", json!(2));
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert_eq!(
        parts(&string).0,
        json!({
            "id": ["langchain_xai", "chat_models", "ChatXAI"],
            "kwargs": {
                "max_retries": 2,
                "max_tokens": 100,
                "model_name": "grok-4",
                "request_timeout": 60.0,
                "stop": [],
                "stream_usage": true,
                "temperature": 0.0,
                "xai_api_base": "https://api.x.ai/v1/",
                "xai_api_key": {"id": ["XAI_API_KEY"], "lc": 1, "type": "secret"},
            },
            "lc": 1,
            "name": "ChatXAI",
            "type": "constructor",
        })
    );
}
