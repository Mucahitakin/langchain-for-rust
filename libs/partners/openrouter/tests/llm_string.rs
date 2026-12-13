//! `llm_string` against what `_get_llm_string` of `ChatOpenRouter` gives.
//! `snapshot` holds the serialized model of the package's own tests
//! (`__snapshots__`).
//! None of the variables LangChain reads are expected to be set.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_openrouter::*;
use serde_json::{Value, json};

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

/// An output schema as `convert_to_json_schema` gives it.
fn answer() -> ChatRequest {
    ChatRequest::default().with_output_schema(OutputSchema {
        name: "Answer".into(),
        schema: json!({
            "title": "Answer", "description": "An answer.", "type": "object",
            "properties": {"text": {"type": "string"}},
        }),
    })
}

const DEFAULT: &str = concat!(
    r#"{"id": ["langchain_openrouter", "chat_models", "ChatOpenRouter"], "kwargs": "#,
    r#"{"app_title": "LangChain", "app_url": "https://docs.langchain.com", "max_retries": 2, "#,
    r#""model_name": "m", "n": 1, "openrouter_api_key": {"id": ["OPENROUTER_API_KEY"], "lc": 1, "#,
    r#""type": "secret"}, "stream_usage": true}, "lc": 1, "name": "ChatOpenRouter", "#,
    r#""type": "constructor"}---"#,
);

#[test]
fn default_stop_and_tools() {
    let model = ChatOpenRouter::new("m", &key()).unwrap();
    let call = ChatRequest::default().with_stop(["x"]);
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        format!("{DEFAULT}[('stop', None)]")
    );
    assert_eq!(string(&model, &call).unwrap(), format!("{DEFAULT}[('stop', ['x'])]"));
    assert_eq!(
        string(&model, &tools(Some(ToolChoice::Tool("get_weather".into())))).unwrap(),
        format!("{DEFAULT}[('stop', None), ('tool_choice', {NAMED}), ('tools', [{WEATHER}])]")
    );
    assert_eq!(
        string(&model, &tools(Some(ToolChoice::Auto)).with_strict(false)).unwrap(),
        format!(
            "{DEFAULT}[('stop', None), ('tool_choice', 'auto'), ('tools', [{}, 'strict': False}}}}])]",
            WEATHER.strip_suffix("}}").unwrap()
        )
    );
}

#[test]
fn structured_output() {
    let model = ChatOpenRouter::new("m", &key()).unwrap();
    assert_eq!(
        string(&model, &answer()).unwrap(),
        format!(
            "{DEFAULT}[('response_format', {{'type': 'json_schema', 'json_schema': {{'name': \
             'Answer', 'schema': {{'title': 'Answer', 'description': 'An answer.', 'type': \
             'object', 'properties': {{'text': {{'type': 'string'}}}}}}}}}}), ('stop', None)]"
        )
    );
}

#[test]
fn fields() {
    let config = ChatOpenRouter::http_config("https://p.example/v1", 3);
    let preferences = ProviderPreferences { allow_fallbacks: Some(false), ..Default::default() };
    let model = ChatOpenRouter::with_config("m", &key(), config)
        .and_then(|m| m.with_app(Some("https://app.example"), Some("App")))
        .and_then(|m| m.with_provider_preferences(&preferences))
        .and_then(|m| m.with_fallback_models(&["b".to_owned()]))
        .and_then(|m| m.with_reasoning_effort("low"))
        .and_then(|m| m.with_body_field("top_p", json!(1)))
        .unwrap();
    let string = string(&model, &ChatRequest::default()).unwrap();
    assert_eq!(
        parts(&string).0["kwargs"],
        json!({
            "app_title": "App",
            "app_url": "https://app.example",
            "max_retries": 3,
            "model_kwargs": {"models": ["b"]},
            "model_name": "m",
            "n": 1,
            "openrouter_api_base": "https://p.example/v1",
            "openrouter_api_key": {"id": ["OPENROUTER_API_KEY"], "lc": 1, "type": "secret"},
            "openrouter_provider": {"allow_fallbacks": false},
            "reasoning": {"effort": "low"},
            "stream_usage": true,
            "top_p": 1.0,
        })
    );
}

/// `max_retries` 0 and 24 give the same client.
#[test]
fn ambiguous_retries() {
    let config = ChatOpenRouter::http_config("https://openrouter.ai/api/v1", 0);
    let model = ChatOpenRouter::with_config("m", &key(), config).unwrap();
    assert_eq!(string(&model, &ChatRequest::default()), None);
    let model = model.with_constructor_argument("max_retries", json!(0));
    let string = string(&model, &ChatRequest::default()).unwrap();
    assert_eq!(parts(&string).0["kwargs"]["max_retries"], json!(0));
}

#[test]
fn snapshot() {
    // `timeout=60`, in milliseconds.
    let mut config = ChatOpenRouter::http_config("https://openrouter.ai/api/v1", 2);
    config.timeout = Duration::from_millis(60);
    let model = ChatOpenRouter::with_config("openai/gpt-5.5", &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]));
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert_eq!(
        parts(&string).0,
        json!({
            "id": ["langchain_openrouter", "chat_models", "ChatOpenRouter"],
            "kwargs": {
                "app_title": "LangChain",
                "app_url": "https://docs.langchain.com",
                "max_retries": 2,
                "max_tokens": 100,
                "model_name": "openai/gpt-5.5",
                "n": 1,
                "openrouter_api_key": {"id": ["OPENROUTER_API_KEY"], "lc": 1, "type": "secret"},
                "request_timeout": 60,
                "stop": [],
                "stream_usage": true,
                "temperature": 0.0,
            },
            "lc": 1,
            "name": "ChatOpenRouter",
            "type": "constructor",
        })
    );
}
