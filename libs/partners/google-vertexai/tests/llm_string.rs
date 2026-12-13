//! `llm_string` against what `ChatVertexAI._get_llm_string` gives.
#![allow(clippy::unwrap_used)]

use langchain_core::language_models::ToolChoice;
use langchain_core::tools::ToolDefinition;
use langchain_core::utils::OutputSchema;
use langchain_core::*;
use langchain_google_vertexai::{ChatVertexAi, GoogleCredentials, HttpConfig};
use serde_json::{Value, json};

fn model() -> ChatVertexAi {
    let credentials = GoogleCredentials::from_access_token("token".into());
    ChatVertexAi::new("gemini-2.5-flash", "my-proj", "us-central1", &credentials).unwrap()
}

fn options(value: Value) -> ChatRequest {
    let mut request = ChatRequest::default();
    request.provider_options.insert("google_vertexai".into(), value);
    request
}

fn string(call: &ChatRequest) -> Option<String> {
    model().llm_string(call, &ChatRequest::default())
}

const DEFAULT: &str = concat!(
    r#"{"id": ["langchain", "chat_models", "vertexai", "ChatVertexAI"], "kwargs": "#,
    r#"{"default_metadata": [], "endpoint_version": "v1beta1", "location": "us-central1", "#,
    r#""max_retries": 6, "model_name": "gemini-2.5-flash", "n": 1, "project": "my-proj", "#,
    r#""request_parallelism": 5}, "lc": 1, "name": "ChatVertexAI", "type": "constructor"}---"#,
);

#[test]
fn default_configuration() {
    assert_eq!(string(&ChatRequest::default()).unwrap(), format!("{DEFAULT}[('stop', None)]"));
}

#[test]
fn constructor_arguments() {
    let mut defaults = options(json!({"top_p": 0.9, "seed": 0, "logprobs": true, "labels": {}}))
        .with_temperature(1.0)
        .with_max_tokens(5);
    defaults.stop = vec!["x".into()];
    let model = model().with_thinking_budget(0).with_include_thoughts(true);
    assert_eq!(
        model.llm_string(&ChatRequest::default(), &defaults).unwrap(),
        concat!(
            r#"{"id": ["langchain", "chat_models", "vertexai", "ChatVertexAI"], "kwargs": "#,
            r#"{"default_metadata": [], "endpoint_version": "v1beta1", "include_thoughts": true, "#,
            r#""labels": {}, "location": "us-central1", "logprobs": true, "#,
            r#""max_output_tokens": 5, "max_retries": 6, "model_name": "gemini-2.5-flash", "#,
            r#""n": 1, "project": "my-proj", "request_parallelism": 5, "seed": 0, "stop": ["x"], "#,
            r#""temperature": 1.0, "thinking_budget": 0, "top_p": 0.9}, "lc": 1, "#,
            r#""name": "ChatVertexAI", "type": "constructor"}---[('stop', None)]"#,
        )
    );
}

#[test]
fn bound_arguments() {
    let call = options(json!({"top_k": 2}))
        .with_tools(vec![ToolDefinition {
            name: "f".into(),
            description: "d".into(),
            parameters: json!({"type": "object", "properties": {}}),
        }])
        .with_tool_choice(ToolChoice::Any);
    assert_eq!(
        string(&call).unwrap(),
        format!(
            "{DEFAULT}{}",
            concat!(
                "[('stop', None), ('tool_choice', 'any'), ('tools', [{'type': 'function', ",
                "'function': {'name': 'f', 'description': 'd', 'parameters': {'type': 'object', ",
                "'properties': {}}}}]), ('top_k', 2)]"
            )
        )
    );
    let mut schema = OutputSchema {
        name: "A".into(),
        schema: json!({"title": "A", "type": "object", "properties": {"a": {"type": "string"}}}),
    };
    let call = ChatRequest::default().with_output_schema(schema.clone()).with_stop(["s"]);
    assert_eq!(
        string(&call).unwrap(),
        format!(
            "{DEFAULT}{}",
            concat!(
                "[('response_mime_type', 'application/json'), ('response_schema', ",
                "{'title': 'A', 'type': 'object', 'properties': {'a': {'type': 'string'}}}), ",
                "('stop', ['s'])]"
            )
        )
    );
    schema.schema = json!({"properties": {"a": {"anyOf": [{"type": "null"}]}}});
    assert_eq!(string(&ChatRequest::default().with_output_schema(schema)), None);
}

#[test]
fn unknown_configurations() {
    let none = ChatRequest::default();
    let config = HttpConfig::new("https://proxy.example.com/v1");
    let credentials = GoogleCredentials::from_access_token("token".into());
    let proxy = ChatVertexAi::with_config("m", "my-proj", "us-central1", &credentials, config);
    assert_eq!(proxy.unwrap().llm_string(&none, &none), None);
    let modalities = options(json!({"response_modalities": ["TEXT"]}));
    assert_eq!(model().llm_string(&none, &modalities), None);
}
