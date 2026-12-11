//! ChatGPT OAuth and `ChatOpenAiCodex`, against mocked endpoints and a
//! temporary token store. No browser is opened and OpenAI is never
//! contacted.
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use langchain_core::*;
use langchain_openai::ChatOpenAiCodex;
use langchain_openai::chatgpt_oauth::*;
use serde_json::{Value, json};
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn temp_store() -> PathBuf {
    std::env::temp_dir().join(format!("lc-codex-{}", uuid_like())).join("chatgpt-auth.json")
}

fn uuid_like() -> String {
    token_urlsafe(12).unwrap().replace(['-', '_'], "x")
}

fn id_token(account: &str) -> String {
    let claims = json!({CHATGPT_AUTH_CLAIMS_NAMESPACE: {
        "chatgpt_account_id": account, "chatgpt_plan_type": "pro"}});
    let engine = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    format!("h.{}.s", engine.encode(claims.to_string()))
}

fn write_store(path: &PathBuf, expires_at: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let data = json!({"access_token": "old-access", "refresh_token": "old-refresh",
                      "expires_at": expires_at, "account_id": "acc-1"});
    std::fs::write(path, data.to_string()).unwrap();
}

#[tokio::test]
async fn refreshes_an_expired_token_and_keeps_the_refresh_token() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/oauth/token"))
        .and(body_string_contains("grant_type=refresh_token"))
        .and(body_string_contains("refresh_token=old-refresh"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "new-access", "expires_in": 3600, "id_token": id_token("acc-2")})))
        .expect(1)
        .mount(&server)
        .await;
    let store = temp_store();
    write_store(&store, "2000-01-01T00:00:00+00:00");
    let provider = FileChatGptTokenProvider::new(&store)
        .with_token_url(format!("{}/oauth/token", server.uri()));
    let token = provider.get_token().await.unwrap();
    assert_eq!(token.access_token(), "new-access");
    assert_eq!(token.refresh_token(), "old-refresh");
    assert_eq!(token.account_id.as_deref(), Some("acc-2"));
    // Written back, and served from the cache without another refresh.
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(&store).unwrap()).unwrap();
    assert_eq!(saved["access_token"], "new-access");
    assert_eq!(saved["plan_type"], "pro");
    assert_eq!(provider.get_access_token().await.unwrap(), "new-access");
    let _ = std::fs::remove_dir_all(store.parent().unwrap());
}

#[tokio::test]
async fn a_rejected_refresh_or_missing_store_is_reported() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"error": "invalid_grant"})))
        .mount(&server)
        .await;
    let store = temp_store();
    let provider = FileChatGptTokenProvider::new(&store).with_token_url(server.uri());
    assert!(matches!(provider.get_token().await, Err(OAuthError::NotFound(_))));
    write_store(&store, "2000-01-01T00:00:00");
    let error = provider.get_token().await.unwrap_err();
    assert!(matches!(error, OAuthError::Refresh(_)), "{error}");
    std::fs::write(&store, "not json").unwrap();
    let error = FileChatGptTokenProvider::new(&store).read_from_disk().unwrap_err();
    assert!(error.to_string().contains("is not valid JSON"), "{error}");
    let _ = std::fs::remove_dir_all(store.parent().unwrap());
}

#[tokio::test]
async fn the_device_flow_polls_then_exchanges_the_code() {
    let server = MockServer::start().await;
    Mock::given(path("/usercode"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "device_code": "dev", "user_code": "ABCD", "verification_uri": "https://example.test/device"})))
        .mount(&server)
        .await;
    Mock::given(path("/devtoken"))
        .respond_with(
            ResponseTemplate::new(400).set_body_json(json!({"error": "authorization_pending"})),
        )
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(path("/devtoken"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"authorization_code": "authcode"})),
        )
        .mount(&server)
        .await;
    Mock::given(path("/token"))
        .and(body_string_contains("code=authcode"))
        .and(body_string_contains(
            "redirect_uri=https%3A%2F%2Fauth.openai.com%2Fdeviceauth%2Fcallback",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "a", "refresh_token": "r", "expires_in": 60})))
        .mount(&server)
        .await;
    let store = temp_store();
    let options = DeviceLoginOptions {
        store_path: Some(store.clone()),
        poll_interval: Duration::from_millis(10),
        timeout: Duration::from_secs(10),
        endpoints: OAuthEndpoints {
            authorize_url: format!("{}/authorize", server.uri()),
            token_url: format!("{}/token", server.uri()),
            device_code_url: format!("{}/usercode", server.uri()),
            device_token_url: format!("{}/devtoken", server.uri()),
        },
        ..DeviceLoginOptions::default()
    };
    let provider = login_chatgpt_device(options).await.unwrap();
    assert_eq!(provider.read_from_disk().unwrap().unwrap().access_token(), "a");
    let _ = std::fs::remove_dir_all(store.parent().unwrap());
}

#[tokio::test]
async fn the_loopback_flow_checks_the_state() {
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let options = LoginOptions {
        store_path: Some(temp_store()),
        host: "127.0.0.1".into(),
        port,
        open_browser: false,
        timeout: Duration::from_secs(10),
        ..LoginOptions::default()
    };
    let login = tokio::spawn(login_chatgpt(options));
    let url = format!("http://127.0.0.1:{port}");
    let mut status = 0;
    for _ in 0..50 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        let client = reqwest_like::get(&format!("{url}/elsewhere")).await;
        if let Some(code) = client {
            status = code;
            break;
        }
    }
    assert_eq!(status, 404);
    assert_eq!(
        reqwest_like::get(&format!("{url}/auth/callback?code=c&state=forged")).await,
        Some(200)
    );
    let error = login.await.unwrap().unwrap_err();
    assert_eq!(error.to_string(), "ChatGPT OAuth callback state mismatch.");
    assert!(matches!(validate_loopback_host("0.0.0.0"), Err(OAuthError::Value(_))));
}

/// A raw HTTP GET's status, as a browser following the redirect sends it.
mod reqwest_like {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    pub async fn get(url: &str) -> Option<u16> {
        let rest = url.strip_prefix("http://")?;
        let (host, target) = rest.split_once('/').map(|(h, t)| (h, format!("/{t}")))?;
        let mut stream = tokio::net::TcpStream::connect(host).await.ok()?;
        let request = format!("GET {target} HTTP/1.1\r\nHost: {host}\r\n\r\n");
        stream.write_all(request.as_bytes()).await.ok()?;
        let mut response = String::new();
        stream.read_to_string(&mut response).await.ok()?;
        response.split(' ').nth(1)?.parse().ok()
    }
}

struct Fixed(ChatGptToken);

#[async_trait::async_trait]
impl ChatGptTokenProvider for Fixed {
    async fn get_token(&self) -> Result<ChatGptToken, OAuthError> {
        Ok(self.0.clone())
    }
}

fn sse(events: &[Value]) -> ResponseTemplate {
    let body: String = events
        .iter()
        .map(|e| format!("event: {}\ndata: {e}\n\n", e["type"].as_str().unwrap()))
        .collect();
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body)
}

#[tokio::test]
async fn codex_streams_with_oauth_headers_and_a_developer_prompt() {
    let server = MockServer::start().await;
    let completed = json!({"id": "resp_1", "object": "response", "created_at": 1, "status": "completed",
        "model": "gpt-6.2-sol", "output": [{"type": "message", "id": "m1", "role": "assistant",
        "content": [{"type": "output_text", "text": "Hi", "annotations": []}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}});
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(sse(&[
            json!({"type": "response.output_text.delta", "item_id": "m1", "output_index": 0,
                   "content_index": 0, "delta": "Hi"}),
            json!({"type": "response.completed", "response": completed}),
        ]))
        .mount(&server)
        .await;
    let mut token = ChatGptToken::new("access-1", "refresh-1", chrono::Utc::now()).unwrap();
    token.account_id = Some("acc-9".into());
    let config = langchain_openai::HttpConfig::new(server.uri());
    let model = ChatOpenAiCodex::with_config("gpt-6.2-sol", Arc::new(Fixed(token)), config)
        .unwrap()
        .with_session_id(Some("thread-1"))
        .unwrap();
    let request = ChatRequest::new(vec![
        Message::system("Be terse."),
        Message::human("hello"),
        Message::system("Answer in French."),
    ]);
    let reply = model.generate(&request).await.unwrap();
    assert_eq!(reply.text(), "Hi");
    let sent = &server.received_requests().await.unwrap()[0];
    assert_eq!(sent.headers["authorization"], "Bearer access-1");
    assert_eq!(sent.headers["chatgpt-account-id"], "acc-9");
    assert_eq!(sent.headers["originator"], "langchain");
    assert_eq!(sent.headers["session-id"], "thread-1");
    let body: Value = sent.body_json().unwrap();
    assert_eq!(body["store"], false);
    assert_eq!(body["stream"], true);
    assert_eq!(
        body["input"][0],
        json!({"type": "message", "role": "developer", "content": "Be terse.\n\nAnswer in French."})
    );
    assert_eq!(body["input"].as_array().unwrap().len(), 2);
    assert!(body.get("instructions").is_none());
    // Without system messages, the default prompt; without an originator, no header.
    let quiet = model.clone().with_originator(None).unwrap().with_instructions("Review code.");
    quiet.generate(&ChatRequest::new(vec![Message::human("x")])).await.unwrap();
    let sent = &server.received_requests().await.unwrap()[1];
    assert!(!sent.headers.contains_key("originator"));
    let body: Value = sent.body_json().unwrap();
    assert_eq!(body["input"][0]["content"], "Review code.");
    let profile = model.profile();
    assert!(profile.is_none_or(|p| p.mid_conversation_tools == Some(false)));
}

#[tokio::test]
async fn max_retries_sets_the_sdk_client_retries() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({"error": {"message": "x"}})))
        .mount(&server)
        .await;
    let token = ChatGptToken::new("a", "r", chrono::Utc::now()).unwrap();
    let config = langchain_openai::sdk_http_config(server.uri());
    let request = ChatRequest::new(vec![Message::human("x")]);
    for (retries, attempts) in [(0, 1), (1, 3)] {
        let model =
            ChatOpenAiCodex::with_config("m", Arc::new(Fixed(token.clone())), config.clone())
                .unwrap()
                .with_body_field("max_retries", json!(retries))
                .unwrap();
        assert!(model.generate(&request).await.is_err());
        assert_eq!(server.received_requests().await.unwrap().len(), attempts);
    }
    let model = ChatOpenAiCodex::with_config("m", Arc::new(Fixed(token)), config).unwrap();
    assert!(model.with_body_field("max_retries", json!("two")).is_err());
}

#[test]
fn codex_refuses_other_endpoints() {
    let token = ChatGptToken::new("a", "r", chrono::Utc::now()).unwrap();
    let config = langchain_openai::HttpConfig::new("https://attacker.example/v1");
    let error = ChatOpenAiCodex::with_config("m", Arc::new(Fixed(token)), config).err().unwrap();
    assert!(
        error.to_string().contains("requires `base_url='https://chatgpt.com/backend-api/codex'`")
    );
}
