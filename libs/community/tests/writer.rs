//! Writer against a local server.

#![cfg(feature = "writer")]
#![allow(clippy::unwrap_used)]

mod common;

use common::*;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatWriter;
use langchain_core::*;
use serde_json::json;

fn model(server: &wiremock::MockServer) -> ChatWriter {
    ChatWriter::with_config("palmyra-x5", &KEY.into(), HttpConfig::new(server.uri())).unwrap()
}

#[tokio::test]
async fn replies_on_the_chat_path() {
    let server = serve("/chat", Some(KEY), text_reply("Hi there")).await;
    let model = model(&server);
    assert_eq!(model.provider(), "writer");
    let body = check_reply(&model, &server, 0).await;
    assert_eq!(body["max_tokens"], 64);
}

#[tokio::test]
async fn streams_with_usage() {
    let server = serve("/chat", Some(KEY), text_stream()).await;
    let body = check_stream(&model(&server), &server, 0).await;
    assert_eq!(body["stream_options"], json!({"include_usage": true}));
}

#[tokio::test]
async fn calls_tools_and_sends_built_in_tools() {
    let server = serve("/chat", Some(KEY), tool_reply()).await;
    let model = model(&server);
    check_tool_call(&model, &server).await;
    let graph = json!({"type": "graph", "function": {"graph_ids": ["g1"], "subqueries": false}});
    let mut request = ask("What do our docs say?");
    request.provider_options.insert("writer".into(), json!({"server_tools": [graph.clone()]}));
    model.generate(&request).await.unwrap();
    let body = sent(&server, 2).await;
    assert_eq!(body["tools"], json!([graph]));
}

#[tokio::test]
async fn errors_hide_the_key() {
    let server = serve("/chat", None, unauthorized()).await;
    check_error_hides_key(&model(&server), "writer").await;
}

#[tokio::test]
async fn structured_output_matches_chat_writer() {
    use langchain_core::language_models::StructuredOutputMethod as M;
    let server = serve("/chat", Some(KEY), structured_reply()).await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(model(&server));
    let (parsed, body) = structured_call(model.clone(), &server, None, None).await.unwrap();
    assert_eq!(parsed, json!({"a": 1}));
    assert_eq!(body["tool_choice"], json!({"type": "function", "function": {"name": "A"}}));
    assert!(body.get("parallel_tool_calls").is_none());
    // JSON schema and JSON mode both send
    // `_convert_to_openai_response_format(schema, strict=True)`.
    let expected = json!({"type": "json_schema", "json_schema": {
        "name": "A", "strict": true,
        "schema": {"type": "object", "properties": {"a": {"type": "integer"}},
                   "required": ["a"], "additionalProperties": false}
    }});
    for method in [M::JsonSchema, M::JsonMode] {
        let (_, body) = structured_call(model.clone(), &server, Some(method), None).await.unwrap();
        assert_eq!(body["response_format"], expected);
    }
    // `strict` is an unsupported argument, checked before sending.
    let sent_before = server.received_requests().await.unwrap().len();
    let error = structured_call(model, &server, None, Some(true)).await.unwrap_err();
    assert!(
        matches!(&error, Error::InvalidInput(message)
            if message == "Received unsupported arguments {'strict': True}"),
        "{error:?}"
    );
    assert_eq!(server.received_requests().await.unwrap().len(), sent_before);
}
