//! `llm_string` against what `ChatCohere._get_llm_string` gives.
#![allow(clippy::unwrap_used)]

use langchain_cohere::ChatCohere;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::json;

fn model() -> ChatCohere {
    ChatCohere::new("command-a-03-2025", &"key".into()).unwrap()
}

fn string(call: &ChatRequest) -> Option<String> {
    model().llm_string(call, &ChatRequest::default())
}

#[test]
fn configurations() {
    let mut call = ChatRequest::default();
    assert_eq!(
        string(&call).unwrap(),
        "[('_type', 'cohere-chat'), ('model', 'command-a-03-2025'), ('stop', None)]"
    );
    let defaults = ChatRequest::default().with_temperature(0.3);
    call.provider_options.insert("cohere".into(), json!({"safety_mode": "STRICT"}));
    let call = call.with_max_tokens(7).with_stop(["a"]);
    assert_eq!(
        model().llm_string(&call, &defaults).unwrap(),
        concat!(
            "[('_type', 'cohere-chat'), ('max_tokens', 7), ('model', 'command-a-03-2025'), ",
            "('safety_mode', 'STRICT'), ('stop', ['a']), ('temperature', 0.3)]"
        )
    );
}

#[test]
fn structured_output() {
    let schema = OutputSchema { name: "A".into(), schema: json!({"title": "A"}) };
    assert_eq!(
        string(&ChatRequest::default().with_output_schema(schema)).unwrap(),
        concat!(
            "[('_type', 'cohere-chat'), ('model', 'command-a-03-2025'), ('response_format', ",
            "{'type': 'json_object', 'schema': {'title': 'A'}}), ('stop', None)]"
        )
    );
    let json_mode = ChatRequest { json_mode: true, ..ChatRequest::default() };
    assert_eq!(
        string(&json_mode).unwrap(),
        concat!(
            "[('_type', 'cohere-chat'), ('model', 'command-a-03-2025'), ('response_format', ",
            "{'type': 'json_object'}), ('stop', None)]"
        )
    );
}

#[test]
fn tools_are_sdk_objects_in_python() {
    let tool = ToolDefinition {
        name: "f".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    };
    assert_eq!(string(&ChatRequest::default().with_tools(vec![tool])), None);
    let none = ChatRequest::default();
    assert_eq!(model().with_seed(1).llm_string(&none, &none), None);
}
