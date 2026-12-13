//! `llm_string` against what `ChatDatabricks._get_llm_string` gives.

#![cfg(feature = "databricks")]
#![allow(clippy::unwrap_used)]

use langchain_community::chat_models::ChatDatabricks;
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::{Value, json};

fn model() -> ChatDatabricks {
    ChatDatabricks::new("databricks-x", "https://example.com", &"key".into()).unwrap()
}

fn string(call: &ChatRequest) -> Option<String> {
    model().llm_string(call, &ChatRequest::default())
}

const DEFAULT: &str = "('_type', 'chat-databricks'), ('extra_params', {}), ";

#[test]
fn configurations() {
    assert_eq!(
        string(&ChatRequest::default()).unwrap(),
        format!("[{DEFAULT}('model', 'databricks-x'), ('n', 1), ('stop', None)]")
    );
    let Value::Object(extra) = json!({"top_p": 0.5}) else { unreachable!() };
    let model = model().with_extra_params(extra).with_n(2).with_stop(vec!["lost".into()]);
    let settings = ChatRequest::default().with_temperature(0.2).with_max_tokens(9);
    let mut call = ChatRequest::default().with_max_tokens(3);
    call.provider_options.insert("databricks".into(), json!({"custom_inputs": {"a": 1}}));
    assert_eq!(
        model.llm_string(&call, &settings).unwrap(),
        concat!(
            "[('_type', 'chat-databricks'), ('custom_inputs', {'a': 1}), ",
            "('extra_params', {'top_p': 0.5}), ('max_tokens', 3), ('model', 'databricks-x'), ",
            "('n', 2), ('stop', None), ('temperature', 0.2)]"
        )
    );
}

#[test]
fn bound_arguments() {
    let call = ChatRequest::default()
        .with_tools(vec![ToolDefinition {
            name: "f".into(),
            description: "d".into(),
            parameters: json!({"type": "object", "properties": {}}),
        }])
        .with_tool_choice(ToolChoice::Any);
    assert_eq!(
        string(&call).unwrap(),
        format!(
            "[{DEFAULT}{}",
            concat!(
                "('model', 'databricks-x'), ('n', 1), ('stop', None), ('tool_choice', 'required'), ",
                "('tools', [{'type': 'function', 'function': {'name': 'f', 'description': 'd', ",
                "'parameters': {'type': 'object', 'properties': {}}}}])]"
            )
        )
    );
    let schema = OutputSchema {
        name: "A".into(),
        schema: json!({
            "title": "A", "description": "An a.", "type": "object",
            "properties": {"a": {"type": "string"}},
        }),
    };
    assert_eq!(
        string(&ChatRequest::default().with_output_schema(schema)).unwrap(),
        format!(
            "[{DEFAULT}{}",
            concat!(
                "('model', 'databricks-x'), ('n', 1), ('response_format', {'type': 'json_schema', ",
                "'json_schema': {'name': 'A', 'description': 'An a.', 'strict': True, 'schema': ",
                "{'type': 'object', 'properties': {'a': {'type': 'string'}}, 'required': ['a'], ",
                "'additionalProperties': False}}}), ('stop', None)]"
            )
        )
    );
}
