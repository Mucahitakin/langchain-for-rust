//! Tests of the `2026-07-28` protocol (`server/discover`, input-required
//! results), FastMCP's client and client group, and OAuth, against mock
//! HTTP servers.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::Error;
use langchain_mcp_adapters::oauth::{
    AuthorizationCode, InMemoryTokenStorage, OAuthClientMetadata, OAuthClientProvider,
    OAuthInteraction, TokenStorage,
};
use langchain_mcp_adapters::rmcp::model::CallToolResponse;
use langchain_mcp_adapters::{
    CacheMode, ClientGroup, ConnectMode, Connection, HttpConnection, McpClient, McpLimits,
    McpSession, ResponseCacheConfig, SessionOptions,
};
use serde_json::{Value, json};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn reply(id: &Value, result: Value) -> ResponseTemplate {
    let body = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
    ResponseTemplate::new(200).set_body_raw(body, "application/json")
}

fn error(id: &Value, code: i64, message: &str) -> ResponseTemplate {
    let body = json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
        .to_string();
    ResponseTemplate::new(200).set_body_raw(body, "application/json")
}

fn tool(name: &str) -> Value {
    json!({"name": name, "description": format!("The {name} tool."),
           "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}}})
}

/// A modern server: `server/discover`, tools `ask` (asks for a name first)
/// and `hello`.
fn modern(request: &Request, tools: &[&str]) -> ResponseTemplate {
    let message: Value = serde_json::from_slice(&request.body).unwrap();
    let Some(id) = message.get("id") else { return ResponseTemplate::new(202) };
    let params = &message["params"];
    match message["method"].as_str().unwrap() {
        "server/discover" => reply(
            id,
            json!({
                "resultType": "complete",
                "supportedVersions": ["2026-07-28"],
                "capabilities": {"tools": {}},
                "ttlMs": 0,
                "cacheScope": "public",
                "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "modern", "version": "2"}},
            }),
        ),
        "tools/list" => {
            let tools: Vec<Value> = tools.iter().map(|t| tool(t)).collect();
            reply(id, json!({"resultType": "complete", "tools": tools}))
        }
        "tools/call" if params["name"] == "ask" => match params.get("inputResponses") {
            None => reply(
                id,
                json!({
                    "resultType": "input_required",
                    "inputRequests": {"q1": {"method": "elicitation/create", "params": {
                        "mode": "form", "message": "Your name?",
                        "requestedSchema": {"type": "object",
                            "properties": {"name": {"type": "string"}}}}}},
                    "requestState": "opaque-1",
                }),
            ),
            Some(responses) => {
                assert_eq!(params["requestState"], "opaque-1");
                let name = responses["q1"]["content"]["name"].as_str().unwrap_or("nobody");
                reply(
                    id,
                    json!({"resultType": "complete",
                           "content": [{"type": "text", "text": format!("hello {name}")}]}),
                )
            }
        },
        "tools/call" => reply(
            id,
            json!({"resultType": "complete",
                   "content": [{"type": "text", "text": format!("called {}", params["name"])}]}),
        ),
        _ => error(id, -32601, "Method not found"),
    }
}

async fn modern_server(tools: &'static [&'static str]) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(move |request: &Request| modern(request, tools))
        .mount(&server)
        .await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    server
}

fn limits() -> McpLimits {
    McpLimits {
        startup_timeout: Duration::from_secs(20),
        call_timeout: Duration::from_secs(10),
        ..McpLimits::default()
    }
}

fn http(server: &MockServer, mode: ConnectMode) -> Connection {
    HttpConnection::new(format!("{}/mcp", server.uri()))
        .session_kwargs(SessionOptions::new().mode(mode))
        .into()
}

#[tokio::test]
async fn discovers_a_modern_server_and_answers_input_required_rounds() {
    let server = modern_server(&["ask", "hello"]).await;
    let session =
        McpSession::connect("m", &http(&server, ConnectMode::Auto), limits()).await.unwrap();
    assert_eq!(session.protocol_version().unwrap().as_str(), "2026-07-28");
    assert!(session.is_modern());
    let discovered = session.discover().await.unwrap();
    assert_eq!(discovered.supported_versions[0].as_str(), "2026-07-28");

    let first = session.call_tool_once("ask", None, None, None).await.unwrap();
    let CallToolResponse::InputRequired(round) = first else { panic!("expected input") };
    assert_eq!(round.request_state.as_deref(), Some("opaque-1"));
    let responses =
        [("q1".to_owned(), json!({"action": "accept", "content": {"name": "Ada"}}))].into();
    let done = session
        .call_tool_once("ask", None, Some(responses), round.request_state.clone())
        .await
        .unwrap();
    let CallToolResponse::Complete(result) = done else { panic!("expected a result") };
    assert_eq!(result.content[0].as_text().unwrap().text, "hello Ada");
    session.close().await;

    let methods: Vec<String> = server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .filter_map(|r| serde_json::from_slice::<Value>(&r.body).ok())
        .filter_map(|m| m["method"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(methods[0], "server/discover");
    assert!(!methods.iter().any(|m| m == "initialize"), "{methods:?}");
}

#[tokio::test]
async fn auto_mode_falls_back_to_initialize_for_a_legacy_server() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(|request: &Request| {
            let message: Value = serde_json::from_slice(&request.body).unwrap();
            let Some(id) = message.get("id") else { return ResponseTemplate::new(202) };
            match message["method"].as_str().unwrap() {
                "initialize" => reply(
                    id,
                    json!({"protocolVersion": message["params"]["protocolVersion"],
                           "capabilities": {"tools": {}},
                           "serverInfo": {"name": "legacy", "version": "1"}}),
                ),
                "tools/list" => reply(id, json!({"tools": [tool("old")]})),
                _ => error(id, -32601, "Method not found"),
            }
        })
        .mount(&server)
        .await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;

    let client = McpClient::new("legacy", http(&server, ConnectMode::Legacy))
        .with_limits(limits())
        .with_mode(ConnectMode::Auto);
    client.enter().await.unwrap();
    assert_eq!(client.protocol_version().await.unwrap().as_str(), "2025-11-25");
    let tools = client.list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(tools[0].name, "old");
    client.exit().await;
    assert!(!client.is_connected().await);
}

#[tokio::test]
async fn a_client_is_reentrant_and_its_copies_are_independent() {
    let server = modern_server(&["hello"]).await;
    let client = McpClient::new("m", http(&server, ConnectMode::Legacy)).with_limits(limits());
    client.enter().await.unwrap();
    client.enter().await.unwrap();
    client.exit().await;
    assert!(client.is_connected().await);
    let copy = client.new_client();
    assert!(!copy.is_connected().await);
    assert!(!client.has_elicitation_handler());
    let armed = client.arm_for_interrupts();
    assert!(armed.has_elicitation_handler() && armed.is_armed_for_interrupts());
    client.exit().await;
    assert!(!client.is_connected().await);
    assert_eq!(client.server_info().await, None);
}

#[tokio::test]
async fn a_group_namespaces_and_routes_tools() {
    let one = modern_server(&["hello", "ask"]).await;
    let two = modern_server(&["hello"]).await;
    let group = ClientGroup::new([
        ("one", McpClient::new("one", http(&one, ConnectMode::Auto)).with_limits(limits())),
        ("two", McpClient::new("two", http(&two, ConnectMode::Auto)).with_limits(limits())),
    ])
    .unwrap();
    group.enter().await.unwrap();
    // Lazily loads the catalog.
    let route = group.resolve_tool("two_hello").await.unwrap();
    assert_eq!((route.server_name.as_str(), route.upstream_name.as_str()), ("two", "hello"));
    let tools = group.list_tools(CacheMode::Refresh).await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    assert_eq!(names, ["one_hello", "one_ask", "two_hello"]);
    let result = group.call_tool("one_hello", json!({})).await.unwrap();
    assert_eq!(result.content[0].as_text().unwrap().text, "called \"hello\"");
    let unknown = group.resolve_tool("three_x").await.unwrap_err();
    assert!(unknown.to_string().contains("Unknown tool: 'three_x'"), "{unknown}");
    group.exit().await;
    // A known route needs its own client connected.
    let error = group.resolve_tool("one_hello").await.unwrap_err();
    assert!(
        error.to_string().contains("ClientGroup client for server 'one' is not connected"),
        "{error}"
    );

    let x_y = modern_server(&["x_y"]).await;
    let y = modern_server(&["y"]).await;
    let collision = ClientGroup::new([
        ("a", McpClient::new("a", http(&x_y, ConnectMode::Auto)).with_limits(limits())),
        ("a_x", McpClient::new("a_x", http(&y, ConnectMode::Auto)).with_limits(limits())),
    ])
    .unwrap();
    // Discovery needs every member connected, as FastMCP's `_require_connected`.
    let error = collision.list_tools(CacheMode::Refresh).await.unwrap_err();
    assert!(
        error.to_string().contains("ClientGroup clients are not connected: 'a', 'a_x'"),
        "{error}"
    );
    collision.enter().await.unwrap();
    let error = collision.list_tools(CacheMode::Refresh).await.unwrap_err();
    assert!(error.to_string().contains("Tool name collision: 'a_x_y'"), "{error}");
    collision.exit().await;
    let empty: Vec<(String, McpClient)> = Vec::new();
    assert!(ClientGroup::new(empty).is_err());
}

fn methods_sent(requests: &[Request]) -> Vec<String> {
    requests
        .iter()
        .filter_map(|r| serde_json::from_slice::<Value>(&r.body).ok())
        .filter_map(|m| m["method"].as_str().map(str::to_owned))
        .collect()
}

async fn count(server: &MockServer, wanted: &str) -> usize {
    let requests = server.received_requests().await.unwrap();
    methods_sent(&requests).iter().filter(|m| *m == wanted).count()
}

/// A modern server whose tool list may be cached for a minute.
async fn caching_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(|request: &Request| {
            let message: Value = serde_json::from_slice(&request.body).unwrap();
            if message["method"] == "tools/list" {
                let id = &message["id"];
                return reply(
                    id,
                    json!({"resultType": "complete", "tools": [tool("hello")],
                           "ttlMs": 60_000, "cacheScope": "private"}),
                );
            }
            modern(request, &["hello"])
        })
        .mount(&server)
        .await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    server
}

#[tokio::test]
async fn the_response_cache_belongs_to_the_client_and_follows_the_cache_mode() {
    let server = caching_server().await;
    let client = McpClient::new("m", http(&server, ConnectMode::Legacy))
        .with_limits(limits())
        .with_cache(ResponseCacheConfig::new());
    client.enter().await.unwrap();
    client.list_tools(CacheMode::Use).await.unwrap();
    client.list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 1);
    // `refresh` asks and stores; the next `use` is served from the cache.
    client.list_tools(CacheMode::Refresh).await.unwrap();
    client.list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 2);
    client.list_tools(CacheMode::Bypass).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 3);
    client.exit().await;

    // The cache outlives the session...
    client.list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 3);
    // ...and a copy starts with an empty one.
    client.new_client().list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 4);
    // Without a cache, every listing asks.
    let plain = McpClient::new("m", http(&server, ConnectMode::Legacy)).with_limits(limits());
    plain.list_tools(CacheMode::Use).await.unwrap();
    plain.list_tools(CacheMode::Use).await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 6);
}

#[tokio::test]
async fn a_session_reads_no_cache() {
    let server = caching_server().await;
    let session =
        McpSession::connect("m", &http(&server, ConnectMode::Auto), limits()).await.unwrap();
    session.list_tools().await.unwrap();
    session.list_tools().await.unwrap();
    assert_eq!(count(&server, "tools/list").await, 2);
    session.close().await;
}

#[tokio::test]
async fn a_pinned_version_adopts_it_without_discovery() {
    let server = modern_server(&["hello"]).await;
    let version = ConnectMode::parse("2026-07-28").unwrap();
    let session = McpSession::connect("m", &http(&server, version), limits()).await.unwrap();
    assert_eq!(session.protocol_version().unwrap().as_str(), "2026-07-28");
    assert_eq!(session.list_tools().await.unwrap().len(), 1);
    session.close().await;
    let requests = server.received_requests().await.unwrap();
    let methods = methods_sent(&requests);
    assert_eq!(methods, ["tools/list"], "{methods:?}");
    let header = requests[0].headers.get("mcp-protocol-version").unwrap();
    assert_eq!(header.to_str().unwrap(), "2026-07-28");
}

#[tokio::test]
async fn an_exit_for_a_closed_session_does_not_release_a_new_one() {
    let server = modern_server(&["hello"]).await;
    let client = McpClient::new("m", http(&server, ConnectMode::Auto)).with_limits(limits());
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let (exit_tx, exit_rx) = tokio::sync::oneshot::channel::<()>();
    let other = client.clone();
    let task = tokio::spawn(async move {
        other.enter().await.unwrap();
        entered_tx.send(()).unwrap();
        exit_rx.await.unwrap();
        other.exit().await;
    });
    entered_rx.await.unwrap();
    client.close().await;
    client.enter().await.unwrap();
    exit_tx.send(()).unwrap();
    task.await.unwrap();
    // The task held the closed session; the new one is still held here.
    assert!(client.is_connected().await);
    client.exit().await;
    assert!(!client.is_connected().await);
}

#[tokio::test]
async fn a_group_exit_releases_holds_taken_in_another_task() {
    let server = modern_server(&["hello"]).await;
    let client = McpClient::new("m", http(&server, ConnectMode::Auto)).with_limits(limits());
    let group = ClientGroup::new([("m", client.clone())]).unwrap();
    let entering = group.clone();
    tokio::spawn(async move { entering.enter().await.unwrap() }).await.unwrap();
    assert!(client.is_connected().await);
    group.exit().await;
    assert!(!client.is_connected().await);
}

#[tokio::test]
async fn pagination_stops_at_a_repeated_cursor() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(|request: &Request| {
            let message: Value = serde_json::from_slice(&request.body).unwrap();
            if message["method"] == "tools/list" {
                return reply(
                    &message["id"],
                    json!({"resultType": "complete", "tools": [tool("a")], "nextCursor": "same"}),
                );
            }
            modern(request, &[])
        })
        .mount(&server)
        .await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    let client = McpClient::new("m", http(&server, ConnectMode::Auto)).with_limits(limits());
    assert_eq!(client.list_tools(CacheMode::Use).await.unwrap().len(), 2);
    let error = client.list_tools_with_max_pages(CacheMode::Use, 1).await.unwrap_err();
    assert!(error.to_string().contains("Reached auto-pagination limit (1 pages)"), "{error}");
}

/// Answers the authorization request at once, as a browser would.
struct Browser {
    seen: Mutex<Option<String>>,
}

#[async_trait]
impl OAuthInteraction for Browser {
    async fn redirect(&self, authorization_url: &str) -> langchain_core::Result<()> {
        *self.seen.lock().unwrap() = Some(authorization_url.to_owned());
        Ok(())
    }

    async fn callback(&self) -> langchain_core::Result<AuthorizationCode> {
        let url = self.seen.lock().unwrap().clone().unwrap();
        let state = url::Url::parse(&url)
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned());
        Ok(AuthorizationCode { code: "code-1".into(), state, iss: None })
    }
}

#[tokio::test]
async fn oauth_discovers_registers_authorizes_and_retries() {
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-protected-resource/mcp"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "resource": format!("{base}/mcp"),
            "authorization_servers": [base.clone()],
            "scopes_supported": ["tools"],
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": base.clone(),
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
            "registration_endpoint": format!("{base}/register"),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "client_id": "client-1", "client_secret": "secret-1",
            "redirect_uris": ["http://localhost:3000/callback"],
            "token_endpoint_auth_method": "client_secret_post",
            "issuer": "https://evil.example",
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "access_token": "at-1", "token_type": "Bearer", "expires_in": 3600,
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/mcp"))
        .respond_with(move |request: &Request| {
            let authorized = request
                .headers
                .get("authorization")
                .is_some_and(|v| v.to_str().unwrap() == "Bearer at-1");
            if !authorized {
                return ResponseTemplate::new(401).insert_header("WWW-Authenticate", "Bearer");
            }
            modern(request, &["hello"])
        })
        .mount(&server)
        .await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    Mock::given(method("GET"))
        .and(path("/mcp"))
        .respond_with(ResponseTemplate::new(405))
        .mount(&server)
        .await;

    let storage = Arc::new(InMemoryTokenStorage::new());
    let browser = Arc::new(Browser { seen: Mutex::new(None) });
    let provider = OAuthClientProvider::new(
        format!("{base}/mcp"),
        OAuthClientMetadata::new("http://localhost:3000/callback"),
        storage.clone(),
        browser.clone(),
    )
    .unwrap();
    let connection: Connection = HttpConnection::new(format!("{base}/mcp"))
        .auth(Arc::new(provider))
        .session_kwargs(SessionOptions::new().mode(ConnectMode::Auto))
        .into();
    let session = McpSession::connect("secured", &connection, limits()).await.unwrap();
    assert_eq!(session.list_tools().await.unwrap().len(), 1);
    session.close().await;

    let url = browser.seen.lock().unwrap().clone().unwrap();
    let query: Vec<(String, String)> =
        url::Url::parse(&url).unwrap().query_pairs().into_owned().collect();
    let keys: Vec<&str> = query.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
            "response_type",
            "client_id",
            "redirect_uri",
            "state",
            "code_challenge",
            "code_challenge_method",
            "resource",
            "scope"
        ]
    );
    assert!(url.starts_with(&format!("{base}/authorize?")));
    assert_eq!(query[6].1, format!("{base}/mcp"));
    assert_eq!(query[7].1, "tools");

    let client = storage.get_client_info().await.unwrap().unwrap();
    assert_eq!(client.client_id, "client-1");
    assert_eq!(client.issuer.as_deref(), Some(base.as_str()));
    assert_eq!(storage.get_tokens().await.unwrap().unwrap().access_token, "at-1");

    let requests = server.received_requests().await.unwrap();
    let token = requests.iter().find(|r| r.url.path() == "/token").unwrap();
    let form: Vec<(String, String)> =
        url::form_urlencoded::parse(&token.body).into_owned().collect();
    let keys: Vec<&str> = form.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
            "grant_type",
            "code",
            "redirect_uri",
            "client_id",
            "code_verifier",
            "resource",
            "client_secret"
        ]
    );
    let registration = requests.iter().find(|r| r.url.path() == "/register").unwrap();
    let body: Value = serde_json::from_slice(&registration.body).unwrap();
    assert_eq!(body["redirect_uris"], json!(["http://localhost:3000/callback"]));
    assert_eq!(body["grant_types"], json!(["authorization_code", "refresh_token"]));
    assert_eq!(body["scope"], "tools");
}

#[tokio::test]
async fn without_a_provider_a_refused_session_fails() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(401).insert_header("WWW-Authenticate", "Bearer"))
        .mount(&server)
        .await;
    let result = McpSession::connect("x", &http(&server, ConnectMode::Legacy), limits()).await;
    assert!(matches!(result, Err(Error::Transport { .. })), "{result:?}");
}

#[tokio::test]
async fn oauth_answers_a_refusal_in_the_middle_of_a_session() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let server = MockServer::start().await;
    let base = server.uri();
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-protected-resource/mcp"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "resource": format!("{base}/mcp"),
            "authorization_servers": [base.clone()],
        })))
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/.well-known/oauth-authorization-server"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "issuer": base.clone(),
            "authorization_endpoint": format!("{base}/authorize"),
            "token_endpoint": format!("{base}/token"),
            "registration_endpoint": format!("{base}/register"),
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/register"))
        .respond_with(ResponseTemplate::new(201).set_body_json(json!({
            "client_id": "client-1",
            "redirect_uris": ["http://localhost:3000/callback"],
        })))
        .mount(&server)
        .await;
    let issued = Arc::new(AtomicUsize::new(0));
    let counter = issued.clone();
    Mock::given(method("POST"))
        .and(path("/token"))
        .respond_with(move |_: &Request| {
            let n = counter.fetch_add(1, Ordering::SeqCst) + 1;
            ResponseTemplate::new(200).set_body_json(json!({
                "access_token": format!("at-{n}"), "token_type": "Bearer",
            }))
        })
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/mcp"))
        .respond_with(move |request: &Request| {
            let token = request
                .headers
                .get("authorization")
                .map(|v| v.to_str().unwrap().to_owned())
                .unwrap_or_default();
            let message: Value = serde_json::from_slice(&request.body).unwrap();
            // The first token opens the session; listing needs the second.
            let wanted =
                if message["method"] == "tools/list" { "Bearer at-2" } else { "Bearer at-1" };
            if token != wanted && !(message["method"] != "tools/list" && token == "Bearer at-2") {
                return ResponseTemplate::new(401).insert_header("WWW-Authenticate", "Bearer");
            }
            modern(request, &["hello"])
        })
        .mount(&server)
        .await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    Mock::given(method("GET"))
        .and(path("/mcp"))
        .respond_with(ResponseTemplate::new(405))
        .mount(&server)
        .await;

    let browser = Arc::new(Browser { seen: Mutex::new(None) });
    let provider = OAuthClientProvider::new(
        format!("{base}/mcp"),
        OAuthClientMetadata::new("http://localhost:3000/callback"),
        Arc::new(InMemoryTokenStorage::new()),
        browser,
    )
    .unwrap();
    let connection: Connection = HttpConnection::new(format!("{base}/mcp"))
        .auth(Arc::new(provider))
        .session_kwargs(SessionOptions::new().mode(ConnectMode::Auto))
        .into();
    let session = McpSession::connect("secured", &connection, limits()).await.unwrap();
    assert_eq!(session.list_tools().await.unwrap().len(), 1);
    session.close().await;
    assert_eq!(issued.load(Ordering::SeqCst), 2);

    let requests = server.received_requests().await.unwrap();
    for discovery in requests.iter().filter(|r| r.url.path().starts_with("/.well-known/")) {
        let version = discovery.headers.get("mcp-protocol-version").unwrap();
        assert_eq!(version.to_str().unwrap(), "2026-07-28");
    }
    // With protected resource metadata, every token request names the resource.
    for token in requests.iter().filter(|r| r.url.path() == "/token") {
        let form: Vec<(String, String)> =
            url::form_urlencoded::parse(&token.body).into_owned().collect();
        assert!(form.iter().any(|(k, v)| k == "resource" && *v == format!("{base}/mcp")));
    }
}
