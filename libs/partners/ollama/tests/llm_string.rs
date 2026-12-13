//! `llm_string` against what `ChatOllama._get_llm_string` gives.
#![allow(clippy::unwrap_used)]

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_ollama::ChatOllama;
use serde_json::{Value, json};

fn string(call: &ChatRequest) -> Option<String> {
    ChatOllama::new("llama3.1").unwrap().llm_string(call, &ChatRequest::default())
}

fn options(value: Value) -> ChatRequest {
    let mut request = ChatRequest::default();
    request.provider_options.insert("ollama".into(), value);
    request
}

#[test]
fn the_model_and_its_settings_are_not_named() {
    let expected = "[('_type', 'chat-ollama'), ('stop', None)]";
    let none = ChatRequest::default();
    assert_eq!(string(&none).unwrap(), expected);
    let model = ChatOllama::new("qwen3").unwrap().with_num_ctx(4096).with_reasoning(true);
    let defaults = ChatRequest::default().with_temperature(0.1).with_max_tokens(4);
    assert_eq!(model.llm_string(&none, &defaults).unwrap(), expected);
}

#[test]
fn bound_arguments() {
    let call = options(json!({"reasoning": true, "options": {"num_ctx": 8}})).with_stop(["a"]);
    assert_eq!(
        string(&call).unwrap(),
        concat!(
            "[('_type', 'chat-ollama'), ('options', {'num_ctx': 8}), ('reasoning', True), ",
            "('stop', ['a'])]"
        )
    );
    let call = ChatRequest::default()
        .with_tools(vec![ToolDefinition {
            name: "f".into(),
            description: "d".into(),
            parameters: json!({"type": "object", "properties": {}}),
        }])
        .with_tool_choice(ToolChoice::Any);
    assert_eq!(
        string(&call).unwrap(),
        concat!(
            "[('_type', 'chat-ollama'), ('stop', None), ('tools', [{'type': 'function', ",
            "'function': {'name': 'f', 'description': 'd', 'parameters': {'type': 'object', ",
            "'properties': {}}}}])]"
        )
    );
    let schema = OutputSchema { name: "A".into(), schema: json!({"title": "A"}) };
    assert_eq!(
        string(&ChatRequest::default().with_output_schema(schema)).unwrap(),
        "[('_type', 'chat-ollama'), ('format', {'title': 'A'}), ('stop', None)]"
    );
    let json_mode = ChatRequest { json_mode: true, ..ChatRequest::default() };
    assert_eq!(
        string(&json_mode).unwrap(),
        "[('_type', 'chat-ollama'), ('format', 'json'), ('stop', None)]"
    );
}

#[test]
fn single_options_of_a_call_have_no_python_argument() {
    assert_eq!(string(&ChatRequest::default().with_temperature(0.5)), None);
    assert_eq!(string(&ChatRequest::default().with_max_tokens(5)), None);
}
