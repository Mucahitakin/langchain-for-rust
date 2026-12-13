//! `llm_string` against what `ChatCloudflareWorkersAI._get_llm_string` gives.
#![allow(clippy::unwrap_used)]

use langchain_cloudflare::ChatCloudflareWorkersAI;
use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use serde_json::json;

fn string(model: &str, call: &ChatRequest, settings: &ChatRequest) -> Option<String> {
    let account = "0123456789abcdef0123456789abcdef";
    let model = ChatCloudflareWorkersAI::new(model, account, &"token".into()).unwrap();
    model.with_top_p(0.5).llm_string(call, settings)
}

const LLAMA: &str = "@cf/meta/llama-3.3-70b-instruct-fp8-fast";
const GPT_OSS: &str = "@cf/openai/gpt-oss-120b";

#[test]
fn the_model_and_its_settings_are_not_named() {
    let defaults = ChatRequest::default().with_temperature(0.1).with_max_tokens(4);
    assert_eq!(
        string(LLAMA, &ChatRequest::default(), &defaults).unwrap(),
        "[('_type', 'cloudflare-workers-ai-chat'), ('stop', None)]"
    );
    let call = ChatRequest::default().with_temperature(0.5).with_max_tokens(8).with_stop(["a"]);
    assert_eq!(
        string(LLAMA, &call, &defaults).unwrap(),
        concat!(
            "[('_type', 'cloudflare-workers-ai-chat'), ('max_tokens', 8), ('stop', ['a']), ",
            "('temperature', 0.5)]"
        )
    );
}

#[test]
fn tools() {
    let call = ChatRequest::default()
        .with_tools(vec![ToolDefinition {
            name: "f".into(),
            description: "d".into(),
            parameters: json!({"type": "object", "properties": {}}),
        }])
        .with_tool_choice(ToolChoice::Tool("f".into()));
    assert_eq!(
        string(LLAMA, &call, &ChatRequest::default()).unwrap(),
        concat!(
            "[('_type', 'cloudflare-workers-ai-chat'), ('stop', None), ('tool_choice', ",
            "{'type': 'function', 'function': {'name': 'f'}}), ('tools', [{'type': 'function', ",
            "'function': {'name': 'f', 'description': 'd', 'parameters': {'type': 'object', ",
            "'properties': {}, '$schema': 'http://json-schema.org/draft-07/schema#', ",
            "'additionalProperties': False}}}])]"
        )
    );
}

#[test]
fn structured_output() {
    let schema = OutputSchema { name: "A".into(), schema: json!({"title": "A"}) };
    let call = ChatRequest::default().with_output_schema(schema);
    let none = ChatRequest::default();
    assert_eq!(
        string(GPT_OSS, &call, &none).unwrap(),
        concat!(
            "[('_type', 'cloudflare-workers-ai-chat'), ('max_tokens', 4096), ",
            "('response_format', {'type': 'json_schema', 'json_schema': {'title': 'A'}}), ",
            "('stop', None)]"
        )
    );
    let limited = string(GPT_OSS, &call, &ChatRequest::default().with_max_tokens(9)).unwrap();
    assert!(!limited.contains("max_tokens"));
    // The schema goes into the prompt in Python.
    assert_eq!(string(LLAMA, &call, &none), None);
}
