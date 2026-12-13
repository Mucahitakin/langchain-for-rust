//! `llm_string` against what `_get_llm_string` of `ChatMistralAI` gives.
//! `snapshot` holds the serialized model of the package's own tests
//! (`__snapshots__`).
//! None of the variables LangChain reads are expected to be set.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_mistralai::*;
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
    r#"{"id": ["langchain", "chat_models", "mistralai", "ChatMistralAI"], "kwargs": "#,
    r#"{"endpoint": "https://api.mistral.ai/v1", "max_concurrent_requests": 64, "#,
    r#""max_retries": 5, "mistral_api_key": {"id": ["MISTRAL_API_KEY"], "lc": 1, "type": "#,
    r#""secret"}, "model": "m", "temperature": 0.7, "timeout": 120, "top_p": 1}, "lc": 1, "#,
    r#""name": "ChatMistralAI", "type": "constructor"}---"#,
);

#[test]
fn default_stop_and_tools() {
    let model = ChatMistralAi::new("m", &key()).unwrap();
    let call = ChatRequest::default().with_stop(["x"]);
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        format!("{DEFAULT}[('stop', None)]")
    );
    assert_eq!(string(&model, &call).unwrap(), format!("{DEFAULT}[('stop', ['x'])]"));
    for (choice, bound) in [
        (ToolChoice::Tool("get_weather".into()), NAMED),
        (ToolChoice::Any, "'any'"),
        (ToolChoice::Required, "'required'"),
        (ToolChoice::Tool("other".into()), "'other'"),
    ] {
        assert_eq!(
            string(&model, &tools(Some(choice))).unwrap(),
            format!("{DEFAULT}[('stop', None), ('tool_choice', {bound}), ('tools', [{WEATHER}])]")
        );
    }
    assert_eq!(
        string(&model, &tools(None).with_strict(true)).unwrap(),
        format!("{DEFAULT}[('stop', None), ('strict', True), ('tools', [{WEATHER}])]")
    );
    assert_eq!(string(&model, &answer()), None);
    // The client settings of `HttpConfig::new` are nobody's choice.
    let config = HttpConfig::new("https://api.mistral.ai/v1");
    let model = ChatMistralAi::with_config("m", &key(), config).unwrap();
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        format!("{DEFAULT}[('stop', None)]")
    );
}

#[test]
fn fields() {
    let mut config = ChatMistralAi::http_config("https://p.example/v1");
    config.retry.max_retries = 0;
    config.timeout = Duration::from_secs(9);
    let model = ChatMistralAi::with_config("m", &key(), config.clone())
        .and_then(|m| m.with_top_p(0.9))
        .and_then(|m| m.with_random_seed(3))
        .and_then(|m| m.with_safe_mode(false))
        .and_then(|m| m.with_reasoning_effort("high"))
        .and_then(|m| m.with_body_field("prompt_mode", json!("reasoning")))
        .unwrap()
        .with_stop(["y"]);
    let string = string(&model, &ChatRequest::default()).unwrap();
    assert_eq!(
        parts(&string).0["kwargs"],
        json!({
            "endpoint": "https://p.example/v1",
            "max_concurrent_requests": 64,
            "max_retries": 1,
            "mistral_api_key": {"id": ["MISTRAL_API_KEY"], "lc": 1, "type": "secret"},
            "model": "m",
            "model_kwargs": {"prompt_mode": "reasoning"},
            "random_seed": 3,
            "reasoning_effort": "high",
            "safe_mode": false,
            "stop": ["y"],
            "temperature": 0.7,
            "timeout": 9,
            "top_p": 0.9,
        })
    );
    // Python's `timeout` is an `int`.
    config.timeout = Duration::from_millis(1500);
    let model = ChatMistralAi::with_config("m", &key(), config).unwrap();
    assert_eq!(model.llm_string(&ChatRequest::default(), &ChatRequest::default()), None);
}

#[test]
fn snapshot() {
    let mut config = ChatMistralAi::http_config("https://api.mistral.ai/v1");
    config.timeout = Duration::from_secs(60);
    config.retry.max_retries = 1;
    let model = ChatMistralAi::with_config("mistral-small", &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]));
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert_eq!(
        parts(&string).0,
        json!({
            "id": ["langchain", "chat_models", "mistralai", "ChatMistralAI"],
            "kwargs": {
                "endpoint": "https://api.mistral.ai/v1",
                "max_concurrent_requests": 64,
                "max_retries": 2,
                "max_tokens": 100,
                "mistral_api_key": {"id": ["MISTRAL_API_KEY"], "lc": 1, "type": "secret"},
                "model": "mistral-small",
                "stop": [],
                "temperature": 0.0,
                "timeout": 60,
                "top_p": 1,
            },
            "lc": 1,
            "name": "ChatMistralAI",
            "type": "constructor",
        })
    );
}
