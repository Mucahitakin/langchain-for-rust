//! `llm_string` against what `ChatGoogleGenerativeAI._get_llm_string` gives.
#![allow(clippy::unwrap_used)]

use std::time::Duration;

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_google_genai::{ChatGoogleGenerativeAi, GeminiSettings, HttpConfig, ThinkingLevel};
use serde_json::{Value, json};

fn model(name: &str) -> ChatGoogleGenerativeAi {
    ChatGoogleGenerativeAi::new(name, &"key".into()).unwrap()
}

fn settings(value: Value) -> GeminiSettings {
    serde_json::from_value(value).unwrap()
}

fn options(value: Value) -> ChatRequest {
    let mut request = ChatRequest::default();
    request.provider_options.insert("google_genai".into(), value);
    request
}

fn string(model: &ChatGoogleGenerativeAi, call: &ChatRequest) -> Option<String> {
    model.llm_string(call, &ChatRequest::default())
}

fn weather() -> ToolDefinition {
    ToolDefinition {
        name: "get_weather".into(),
        description: "Weather.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}),
    }
}

const DEFAULT: &str = concat!(
    r#"{"id": ["langchain_google_genai", "chat_models", "ChatGoogleGenerativeAI"], "#,
    r#""kwargs": {"default_metadata": [], "google_api_key": {"id": ["GOOGLE_API_KEY"], "#,
    r#""lc": 1, "type": "secret"}, "max_retries": 6, "model": "gemini-3.5-flash", "n": 1, "#,
    r#""temperature": null}, "lc": 1, "name": "ChatGoogleGenerativeAI", "#,
    r#""type": "constructor"}---"#,
);

#[test]
fn default_configuration() {
    let call = ChatRequest::default();
    let default = string(&model("gemini-3.5-flash"), &call).unwrap();
    assert_eq!(default, format!("{DEFAULT}[('stop', None)]"));
    // Older models keep the default temperature.
    let older = string(&model("models/gemini-2.0-flash"), &call).unwrap();
    assert!(older.contains(r#""model": "models/gemini-2.0-flash", "n": 1, "temperature": 0.7}"#));
}

#[test]
fn constructor_arguments() {
    let mut config = HttpConfig::new("https://proxy.example.com/v1");
    config.timeout = Duration::from_secs(30);
    config.retry.max_retries = 1;
    let model = ChatGoogleGenerativeAi::with_config("gemini-2.5-flash-lite", &"k".into(), config)
        .unwrap()
        .with_reasoning_effort(ThinkingLevel::High)
        .with_include_thoughts(false)
        .with_settings(settings(json!({
            "top_p": 1, "top_k": 4, "n": 2, "seed": 0, "response_modalities": ["TEXT"],
            "safety_settings": {"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"},
            "labels": {}, "generation_config": {"seed": 1}
        })))
        .unwrap();
    let mut defaults = options(json!({"cached_content": "cachedContents/a"}))
        .with_temperature(0.0)
        .with_max_tokens(5);
    defaults.stop = vec!["x".into()];
    assert_eq!(
        model.llm_string(&ChatRequest::default(), &defaults).unwrap(),
        concat!(
            r#"{"id": ["langchain_google_genai", "chat_models", "ChatGoogleGenerativeAI"], "#,
            r#""kwargs": {"api_version": "v1", "base_url": "https://proxy.example.com", "#,
            r#""cached_content": "cachedContents/a", "default_metadata": [], "#,
            r#""google_api_key": {"id": ["GOOGLE_API_KEY"], "lc": 1, "type": "secret"}, "#,
            r#""include_thoughts": false, "labels": {}, "max_output_tokens": 5, "#,
            r#""max_retries": 1, "model": "gemini-2.5-flash-lite", "#,
            r#""model_kwargs": {"generation_config": {"seed": 1}}, "n": 2, "#,
            r#""reasoning_effort": "high", "response_modalities": ["TEXT"], "#,
            r#""safety_settings": {"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}, "seed": 0, "#,
            r#""stop": ["x"], "temperature": 0.0, "timeout": 30.0, "top_k": 4, "top_p": 1.0}, "#,
            r#""lc": 1, "name": "ChatGoogleGenerativeAI", "type": "constructor"}"#,
            "---[('stop', None)]",
        )
    );
}

#[test]
fn call_arguments() {
    let mut call = options(json!({"top_k": 3, "tools": [{"google_search": {}}]}))
        .with_temperature(0.2)
        .with_max_tokens(9);
    call.stop = vec!["a".into()];
    assert_eq!(
        string(&model("gemini-3.5-flash"), &call).unwrap(),
        format!(
            "{DEFAULT}{}",
            concat!(
                "[('max_output_tokens', 9), ('stop', ['a']), ('temperature', 0.2), ",
                "('tools', [{'google_search': {}}]), ('top_k', 3)]"
            )
        )
    );
}

#[test]
fn tools_and_structured_output() {
    let model = model("gemini-3.5-flash");
    let tools = ChatRequest::default().with_tools(vec![weather()]);
    let call = tools.clone().with_tool_choice(ToolChoice::Tool("get_weather".into()));
    let bound = concat!(
        "('tools', [{'type': 'function', 'function': {'name': 'get_weather', ",
        "'description': 'Weather.', 'parameters': {'type': 'object', 'properties': ",
        "{'city': {'type': 'string'}}}}}])]"
    );
    assert_eq!(
        string(&model, &call).unwrap(),
        format!("{DEFAULT}[('stop', None), ('tool_choice', 'get_weather'), {bound}")
    );
    let schema = OutputSchema {
        name: "Answer".into(),
        schema: json!({"title": "Answer", "type": "object"}),
    };
    let call = ChatRequest::default().with_output_schema(schema.clone());
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            "{DEFAULT}{}",
            concat!(
                "[('response_json_schema', {'title': 'Answer', 'type': 'object'}), ",
                "('response_mime_type', 'application/json'), ('stop', None)]"
            )
        )
    );
    let call = tools.with_output_schema(schema);
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            "{DEFAULT}{}{bound}",
            concat!(
                "[('response_format', {'type': 'json_schema', 'json_schema': {'name': 'Answer', ",
                "'schema': {'title': 'Answer', 'type': 'object'}}}), ('stop', None), "
            )
        )
    );
}

#[test]
fn unknown_configurations() {
    let none = ChatRequest::default();
    let gemini = model("gemini-3.5-flash");
    let tools = gemini.clone().with_settings(settings(json!({"tools": [{"google_search": {}}]})));
    assert_eq!(string(&tools.unwrap(), &none), None);
    let call = options(json!({"tools": [{"google_search": {}}]})).with_tools(vec![weather()]);
    assert_eq!(string(&gemini, &call), None);
    let config = HttpConfig::new("https://proxy.example.com");
    let proxy = ChatGoogleGenerativeAi::with_config("gemini-3.5-flash", &"k".into(), config);
    assert_eq!(string(&proxy.unwrap(), &none), None);
}
