//! `llm_string` against what `_get_llm_string` of `ChatGroq` gives.
//! `snapshot` holds the serialized model of the package's own tests
//! (`__snapshots__`).
//! None of the variables LangChain reads are expected to be set.

#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_groq::*;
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
    r#"{"id": ["langchain_groq", "chat_models", "ChatGroq"], "kwargs": {"groq_api_key": "#,
    r#"{"id": ["GROQ_API_KEY"], "lc": 1, "type": "secret"}, "max_retries": 2, "#,
    r#""model_name": "m", "n": 1, "service_tier": "on_demand", "temperature": 0.7}, "lc": 1, "#,
    r#""name": "ChatGroq", "type": "constructor"}---"#,
);

#[test]
fn default_stop_and_tools() {
    let model = ChatGroq::new("m", &key()).unwrap();
    let call = ChatRequest::default().with_stop(["x"]);
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        format!("{DEFAULT}[('stop', None)]")
    );
    assert_eq!(string(&model, &call).unwrap(), format!("{DEFAULT}[('stop', ['x'])]"));
    for (choice, bound) in [
        (ToolChoice::Tool("get_weather".into()), NAMED),
        (ToolChoice::Any, "'required'"),
        (ToolChoice::Auto, "'auto'"),
    ] {
        assert_eq!(
            string(&model, &tools(Some(choice))).unwrap(),
            format!("{DEFAULT}[('stop', None), ('tool_choice', {bound}), ('tools', [{WEATHER}])]")
        );
    }
    // `bind_tools` drops `strict`.
    assert_eq!(
        string(&model, &tools(None).with_strict(true)).unwrap(),
        format!("{DEFAULT}[('stop', None), ('tools', [{WEATHER}])]")
    );
}

#[test]
fn structured_output() {
    let model = ChatGroq::new("m", &key()).unwrap();
    let mut call = answer();
    const SCHEMA: &str = concat!(
        "{'title': 'Answer', 'description': 'An answer.', 'type': 'object', ",
        "'properties': {'text': {'type': 'string'}}}",
    );
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            "{DEFAULT}[('response_format', {{'type': 'json_schema', 'json_schema': \
             {{'name': 'Answer', 'schema': {SCHEMA}}}}}), ('stop', None)]"
        )
    );
    call.output_schema_strict = Some(true);
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            "{DEFAULT}[('response_format', {{'type': 'json_schema', 'json_schema': \
             {{'name': 'Answer', 'schema': {SCHEMA}, 'strict': True}}}}), ('stop', None)]"
        )
    );
    let call = ChatRequest { json_mode: true, ..ChatRequest::default() };
    assert_eq!(
        string(&model, &call).unwrap(),
        format!("{DEFAULT}[('response_format', {{'type': 'json_object'}}), ('stop', None)]")
    );
}

#[test]
fn fields() {
    let model = ChatGroq::with_config("m", &key(), HttpConfig::new("https://p.example/v1"))
        .and_then(|m| m.with_reasoning_format(ReasoningFormat::Parsed))
        .and_then(|m| m.with_reasoning_effort("low"))
        .and_then(|m| m.with_body_field("top_p", json!(0.5)))
        .unwrap();
    let string = string(&model, &ChatRequest::default()).unwrap();
    assert_eq!(
        parts(&string).0["kwargs"],
        json!({
            "groq_api_base": "https://p.example/v1",
            "groq_api_key": {"id": ["GROQ_API_KEY"], "lc": 1, "type": "secret"},
            "max_retries": 2,
            "model_kwargs": {"top_p": 0.5},
            "model_name": "m",
            "n": 1,
            "reasoning_effort": "low",
            "reasoning_format": "parsed",
            "service_tier": "on_demand",
            "temperature": 0.7,
        })
    );
}

#[test]
fn snapshot() {
    let mut config = HttpConfig::new("https://api.groq.com/openai/v1");
    config.timeout = Duration::from_secs(60);
    let model = ChatGroq::with_config("openai/gpt-oss-20b", &key(), config)
        .unwrap()
        .with_constructor_argument("stop", json!([]));
    let string = model.llm_string(&ChatRequest::default(), &standard_settings()).unwrap();
    assert!(string.contains(r#""temperature": 1e-08"#), "{string}");
    assert_eq!(
        parts(&string).0,
        json!({
            "id": ["langchain_groq", "chat_models", "ChatGroq"],
            "kwargs": {
                "groq_api_key": {"id": ["GROQ_API_KEY"], "lc": 1, "type": "secret"},
                "max_retries": 2,
                "max_tokens": 100,
                "model_name": "openai/gpt-oss-20b",
                "n": 1,
                "request_timeout": 60.0,
                "service_tier": "on_demand",
                "stop": [],
                "temperature": 1e-08,
            },
            "lc": 1,
            "name": "ChatGroq",
            "type": "constructor",
        })
    );
}
