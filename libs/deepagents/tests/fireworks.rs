//! Python's `FireworksPromptCachingMiddleware`, which `create_deep_agent`
//! adds when `langchain-fireworks` is installed.

#![cfg(feature = "fireworks")]
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use deepagents::create_deep_agent;
use langchain::Message;
use langchain::agents::middleware::UnsupportedModel;
use langchain_community::HttpConfig;
use langchain_community::chat_models::ChatFireworks;
use langgraph::{InMemorySaver, RunConfig};
use serde_json::json;
use sha2::{Digest, Sha256};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

async fn server() -> MockServer {
    let server = MockServer::start().await;
    let reply = json!({
        "id": "x",
        "object": "chat.completion",
        "model": "m",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    });
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply))
        .mount(&server)
        .await;
    server
}

fn model(server: &MockServer) -> Arc<ChatFireworks> {
    let config = HttpConfig::new(server.uri());
    Arc::new(
        ChatFireworks::with_config("accounts/fireworks/models/m", &"k".into(), config).unwrap(),
    )
}

#[tokio::test]
async fn fireworks_calls_get_the_threads_session_affinity() {
    let server = server().await;
    let agent = create_deep_agent(model(&server))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("thread-1").unwrap();
    let _ = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let expected: String =
        Sha256::digest(b"thread-1").iter().map(|byte| format!("{byte:02x}")).collect();
    let request = &server.received_requests().await.unwrap()[0];
    let header = request.headers.get("x-session-affinity").unwrap().to_str().unwrap();
    assert_eq!(header, expected);
    let body: serde_json::Value = request.body_json().unwrap();
    assert_eq!(body["prompt_cache_key"], json!(expected));

    // Without a thread there is no affinity.
    let server = self::server().await;
    let _ = create_deep_agent(model(&server)).build().unwrap().run("go").await.unwrap();
    let request = &server.received_requests().await.unwrap()[0];
    assert!(request.headers.get("x-session-affinity").is_none());
}

#[tokio::test]
async fn other_models_are_refused_only_when_asked() {
    use deepagents::middleware::FireworksPromptCaching;
    let fake = Arc::new(langchain::testing::FakeChatModel::new(vec![
        Ok(langchain::AiMessage::new("ok")),
        Ok(langchain::AiMessage::new("ok")),
    ]));
    let strict = FireworksPromptCaching::new().with_unsupported_model(UnsupportedModel::Raise);
    let agent = langchain::agents::Agent::builder(fake.clone()).middleware(strict).build().unwrap();
    let error = agent.run("go").await.err().unwrap();
    assert!(
        error.to_string().contains("FireworksPromptCachingMiddleware only supports ChatFireworks")
    );
    let lenient = FireworksPromptCaching::new().with_unsupported_model(UnsupportedModel::Ignore);
    let agent = langchain::agents::Agent::builder(fake).middleware(lenient).build().unwrap();
    assert!(agent.run("go").await.is_ok());
}
