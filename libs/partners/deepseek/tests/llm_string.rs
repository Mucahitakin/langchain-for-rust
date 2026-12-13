//! `llm_string` against what `_get_llm_string` of `ChatDeepSeek` gives.
//! None of the variables LangChain reads are expected to be set.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_deepseek::*;
use serde_json::{Map, json};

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

#[test]
fn configurations() {
    let model = ChatDeepSeek::new("deepseek-chat", &key()).unwrap();
    assert_eq!(
        string(&model, &ChatRequest::default()).unwrap(),
        concat!(
            "[('_type', 'chat-deepseek'), ('model', 'deepseek-chat'), ",
            "('model_name', 'deepseek-chat'), ('stop', None), ('stream', False)]",
        )
    );
    let model = model
        .with_thinking(false)
        .and_then(|m| m.with_reasoning_effort("high"))
        .and_then(|m| m.with_body_field("user", json!("u")))
        .unwrap();
    let settings = ChatRequest::default().with_temperature(0.7).with_max_tokens(9);
    let call = ChatRequest::default().with_stop(["x"]).with_temperature(0.0);
    assert_eq!(
        model.llm_string(&call, &settings).unwrap(),
        concat!(
            "[('_type', 'chat-deepseek'), ('extra_body', {'thinking': {'type': 'disabled'}}), ",
            "('max_tokens', 9), ('model', 'deepseek-chat'), ('model_name', 'deepseek-chat'), ",
            "('reasoning_effort', 'high'), ('stop', ['x']), ('stream', False), ",
            "('temperature', 0.0), ('user', 'u')]",
        )
    );
}

#[test]
fn tools_and_structured_output() {
    let model = ChatDeepSeek::new("deepseek-chat", &key()).unwrap();
    let mut call = tools(Some(ToolChoice::Tool("get_weather".into())));
    call.parallel_tool_calls = Some(false);
    call.provider_options =
        Map::from_iter([(model.provider().to_owned(), json!({"_leave_strict_unset": true}))]);
    assert_eq!(
        string(&model, &call).unwrap(),
        format!(
            concat!(
                "[('_leave_strict_unset', True), ('_type', 'chat-deepseek'), ",
                "('model', 'deepseek-chat'), ('model_name', 'deepseek-chat'), ",
                "('parallel_tool_calls', False), ('stop', None), ('stream', False), ",
                "('tool_choice', {NAMED}), ('tools', [{WEATHER}])]",
            ),
            NAMED = NAMED,
            WEATHER = WEATHER
        )
    );
    // `strict=True` moves to the beta address, which no parameter shows.
    let call = tools(Some(ToolChoice::Any)).with_strict(true);
    assert_eq!(
        string(&model, &call).unwrap(),
        concat!(
            "[('_type', 'chat-deepseek'), ('model', 'deepseek-chat'), ",
            "('model_name', 'deepseek-chat'), ('stop', None), ('stream', False), ",
            "('tool_choice', 'required'), ('tools', [{'type': 'function', 'function': ",
            "{'name': 'get_weather', 'description': 'Weather.', 'parameters': ",
            "{'type': 'object', 'properties': {'city': {'type': 'string'}}, ",
            "'required': ['city'], 'additionalProperties': False}, 'strict': True}}])]",
        )
    );
}
