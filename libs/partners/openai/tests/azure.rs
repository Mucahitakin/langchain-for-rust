//! Azure URL styles, authentication and decoding against a local server.

#![allow(clippy::unwrap_used)]

use langchain_core::language_models::collect_stream;
use langchain_core::tools::ToolDefinition;
use langchain_core::*;
use langchain_openai::{
    AzureApi, AzureChatOpenAi, AzureCredential, AzureOpenAiEmbeddings, HttpConfig,
};
use serde_json::{Value, json};
use wiremock::matchers::{header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

const KEY: &str = "azure-secret-key-123";

fn key() -> AzureCredential {
    AzureCredential::ApiKey(KEY.into())
}

fn reply(message: Value, finish: &str) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "id": "r1", "model": "gpt-4o-2024-11-20",
        "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}],
        "choices": [{"index": 0, "finish_reason": finish, "message": message,
                     "content_filter_results": {}}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
    }))
}

async fn sent(server: &MockServer) -> Value {
    server.received_requests().await.unwrap()[0].body_json().unwrap()
}

#[tokio::test]
async fn versioned_api_uses_the_deployment_path_and_key_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/my-gpt/chat/completions"))
        .and(query_param("api-version", "2024-10-21"))
        .and(header("api-key", KEY))
        .respond_with(reply(json!({"role": "assistant", "content": "hi"}), "stop"))
        .expect(1)
        .mount(&server)
        .await;
    // A trailing slash on the endpoint is fine.
    let model = AzureChatOpenAi::with_config(
        "my-gpt",
        AzureApi::Versioned("2024-10-21".into()),
        &key(),
        HttpConfig::new(format!("{}/", server.uri())),
    )
    .unwrap();
    let reply = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap();
    assert_eq!(reply.text(), "hi");
    assert_eq!(reply.stop_reason, Some(StopReason::EndTurn));
    assert_eq!(model.provider(), "azure_openai");
    assert_eq!(model.model_name(), "my-gpt");
    assert!(model.supports_native_structured_output());
    let request = &server.received_requests().await.unwrap()[0];
    assert!(request.headers.get("authorization").is_none());
    assert_eq!(sent(&server).await["model"], "my-gpt");
}

#[tokio::test]
async fn v1_api_with_a_bearer_token_returns_tool_calls() {
    let server = MockServer::start().await;
    Mock::given(path("/openai/v1/chat/completions"))
        .and(header("authorization", "Bearer entra-token"))
        .respond_with(reply(
            json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function",
                 "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}]}),
            "tool_calls",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let token = AzureCredential::BearerToken("entra-token".into());
    // An endpoint copied with the v1 suffix is accepted as well.
    let endpoint = format!("{}/openai/v1/", server.uri());
    let model = AzureChatOpenAi::new(&endpoint, "dep", AzureApi::V1, &token).unwrap();
    let request =
        ChatRequest::new(vec![Message::human("weather?")]).with_tools(vec![ToolDefinition {
            name: "weather".into(),
            description: "d".into(),
            parameters: json!({"type": "object"}),
        }]);
    let reply = model.generate(&request).await.unwrap();
    let call = reply.tool_calls().next().unwrap();
    assert_eq!((call.id.as_str(), &call.args), ("call_1", &json!({"city": "Oslo"})));
    assert_eq!(reply.stop_reason, Some(StopReason::ToolUse));
    let request = &server.received_requests().await.unwrap()[0];
    assert!(request.headers.get("api-key").is_none());
    assert!(request.url.query().is_none());
}

#[tokio::test]
async fn streams_past_filter_only_chunks() {
    let events = [
        // Azure sends the prompt filter results first, without choices.
        json!({"id": "", "model": "", "choices": [],
               "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}]}),
        json!({"id": "r", "model": "m", "choices": [{"index": 0,
               "delta": {"role": "assistant", "content": "Mer"}, "finish_reason": null}]}),
        json!({"id": "r", "model": "m", "choices": [{"index": 0,
               "delta": {"content": "haba"}, "finish_reason": "stop"}]}),
        json!({"id": "r", "model": "m", "choices": [],
               "usage": {"prompt_tokens": 1, "completion_tokens": 2}}),
    ];
    let mut body: String = events.iter().map(|e| format!("data: {e}\n\n")).collect();
    body.push_str("data: [DONE]\n\n");
    let server = MockServer::start().await;
    Mock::given(path("/openai/v1/chat/completions"))
        .and(header("api-key", KEY))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;
    let model = AzureChatOpenAi::new(&server.uri(), "dep", AzureApi::V1, &key()).unwrap();
    let request = ChatRequest::new(vec![Message::human("h")]);
    let reply = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
    assert_eq!(reply.text(), "Merhaba");
    assert_eq!(reply.usage.unwrap().total(), 3);
    assert_eq!(sent(&server).await["stream_options"]["include_usage"], true);
}

#[tokio::test]
async fn errors_never_show_the_key() {
    let server = MockServer::start().await;
    Mock::given(path("/openai/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"code": "401", "message": format!("Access denied for key {KEY}")}
        })))
        .mount(&server)
        .await;
    let model = AzureChatOpenAi::new(&server.uri(), "dep", AzureApi::V1, &key()).unwrap();
    let error = model.generate(&ChatRequest::new(vec![Message::human("h")])).await.unwrap_err();
    assert!(matches!(&error, Error::Provider { provider, status: Some(401), .. }
        if provider == "azure_openai"));
    let shown = format!("{error} {error:?}");
    assert!(!shown.contains(KEY), "{shown}");
}

#[tokio::test]
async fn rejects_unsafe_deployment_names() {
    let error = AzureChatOpenAi::new("https://r.openai.azure.com", "../x", AzureApi::V1, &key())
        .err()
        .unwrap();
    assert!(matches!(error, Error::Config(_)));
}

#[tokio::test]
async fn embeds_with_a_versioned_deployment() {
    let server = MockServer::start().await;
    Mock::given(path("/openai/deployments/emb/embeddings"))
        .and(query_param("api-version", "2024-10-21"))
        .and(header("api-key", KEY))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"index": 1, "embedding": [2.0]}, {"index": 0, "embedding": [1.0]}]
        })))
        .mount(&server)
        .await;
    let embeddings = AzureOpenAiEmbeddings::new(
        &server.uri(),
        "emb",
        AzureApi::Versioned("2024-10-21".into()),
        &key(),
    )
    .unwrap();
    let vectors = embeddings.embed_documents(&["a".into(), "b".into()]).await.unwrap();
    assert_eq!(vectors, [vec![1.0], vec![2.0]]);
    assert_eq!(sent(&server).await["model"], "emb");
}
