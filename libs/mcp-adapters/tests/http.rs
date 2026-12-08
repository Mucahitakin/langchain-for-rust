//! Tests of the Streamable HTTP transport against a mock server.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;

use langchain_core::tools::Tool;
use langchain_core::{Error, SecretString};
use langchain_mcp_adapters::{
    Connection, HttpConnection, McpLimits, McpSession, McpToolCallHandler, McpToolCallRequest,
    McpToolCallResult, McpToolOptions, MultiServerMcpClient, ToolCallInterceptor,
    load_mcp_tools_with,
};
use serde_json::{Value, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const TOKEN: &str = "tok-secret-123";
const SESSION: &str = "session-1";

fn reply(id: &Value, result: Value) -> String {
    json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string()
}

fn respond(request: &Request) -> ResponseTemplate {
    let message: Value = serde_json::from_slice(&request.body).unwrap();
    let Some(id) = message.get("id") else {
        return ResponseTemplate::new(202);
    };
    let params = &message["params"];
    let json = |body: String| ResponseTemplate::new(200).set_body_raw(body, "application/json");
    match message["method"].as_str().unwrap() {
        "initialize" => json(reply(
            id,
            json!({
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock", "version": "1"},
            }),
        ))
        .insert_header("Mcp-Session-Id", SESSION),
        "tools/list" if params.get("cursor").is_none() => {
            json(reply(id, json!({"tools": [tool("echo")], "nextCursor": "2"})))
        }
        "tools/list" => json(reply(id, json!({"tools": [tool("leak"), tool("fail")]}))),
        "tools/call" => match params["name"].as_str().unwrap() {
            // A stream with a notification before the result.
            "echo" => {
                let progress = json!({"jsonrpc": "2.0", "method": "notifications/message",
                    "params": {"level": "info", "data": "working"}});
                let text = params["arguments"]["text"].clone();
                let result = reply(id, json!({"content": [{"type": "text", "text": text}]}));
                let body = format!(
                    "event: message\ndata: {progress}\n\nid: 1\nevent: message\ndata: {result}\n\n"
                );
                ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
            }
            "fail" => json(reply(
                id,
                json!({"content": [{"type": "text", "text": "no"}], "isError": true}),
            )),
            _ => ResponseTemplate::new(500)
                .set_body_raw(format!("your token Bearer {TOKEN} is wrong"), "text/plain"),
        },
        _ => ResponseTemplate::new(404),
    }
}

fn tool(name: &str) -> Value {
    json!({
        "name": name,
        "description": format!("The {name} tool."),
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
    })
}

async fn mock() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST")).respond_with(respond).mount(&server).await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    server
}

fn connection(server: &MockServer) -> HttpConnection {
    HttpConnection::new(format!("{}/mcp", server.uri()))
        .header("X-Client", "tests")
        .bearer_token(&SecretString::new(TOKEN))
}

fn limits() -> McpLimits {
    McpLimits {
        startup_timeout: Duration::from_secs(10),
        call_timeout: Duration::from_secs(10),
        ..McpLimits::default()
    }
}

#[tokio::test]
async fn lists_and_calls_tools_over_json_and_sse() {
    let server = mock().await;
    let session = McpSession::connect("mock", &connection(&server).into(), limits()).await.unwrap();
    let tools = session.tools(Some("mock")).await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(names, ["mock_echo", "mock_leak", "mock_fail"]);
    assert_eq!(tools[0].remote_name(), "echo");
    assert_eq!(tools[0].call(json!({"text": "hi"})).await.unwrap(), "hi");
    assert!(matches!(tools[2].call(json!({})).await, Err(Error::Tool(t)) if t == "no"));
    session.close().await;

    let requests = server.received_requests().await.unwrap();
    let posts: Vec<&Request> = requests.iter().filter(|r| r.method.as_str() == "POST").collect();
    assert!(posts.len() >= 5, "{}", posts.len());
    for (i, request) in posts.iter().enumerate() {
        let header = |name: &str| request.headers.get(name).map(|v| v.to_str().unwrap());
        assert_eq!(header("authorization"), Some(format!("Bearer {TOKEN}").as_str()));
        assert_eq!(header("x-client"), Some("tests"));
        let accept = header("accept").unwrap();
        assert!(accept.contains("application/json") && accept.contains("text/event-stream"));
        if i == 0 {
            assert_eq!(header("mcp-session-id"), None);
        } else {
            assert_eq!(header("mcp-session-id"), Some(SESSION), "request {i}");
        }
    }
}

#[tokio::test]
async fn keeps_secrets_out_of_errors_and_debug_output() {
    let server = mock().await;
    let connection = connection(&server);
    assert!(!format!("{connection:?}").contains(TOKEN));
    let client = MultiServerMcpClient::new([("mock", Connection::from(connection))]).unwrap();
    assert!(!format!("{client:?}").contains(TOKEN));

    let session = client.session("mock").await.unwrap();
    let error = session.call_tool("leak", json!({})).await.unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(!text.contains(TOKEN), "{text}");
    session.close().await;

    // A server that refuses the handshake and echoes the credential.
    let refusing = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(
            ResponseTemplate::new(400)
                .set_body_raw(format!(r#"{{"error": "bad Bearer {TOKEN}"}}"#), "application/json"),
        )
        .mount(&refusing)
        .await;
    let error = McpSession::connect("refusing", &self::connection(&refusing).into(), limits())
        .await
        .unwrap_err();
    let text = format!("{error} {error:?}");
    assert!(text.contains("[REDACTED]"), "{text}");
    assert!(text.contains("could not be started") && !text.contains(TOKEN), "{text}");
}

#[tokio::test]
async fn refuses_plain_http_to_other_hosts() {
    let connection = HttpConnection::new("http://mcp.example.com/mcp");
    let error = McpSession::connect("remote", &connection.into(), limits()).await.unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

#[tokio::test]
async fn times_out_a_server_that_never_answers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_delay(Duration::from_secs(30)))
        .mount(&server)
        .await;
    let limits = McpLimits { startup_timeout: Duration::from_millis(500), ..limits() };
    let error = McpSession::connect("slow", &connection(&server).into(), limits).await.unwrap_err();
    assert!(error.to_string().contains("no answer"), "{error}");
}

/// Sets headers for every call, as Python's `request.override(headers=...)`.
struct Tenant;

#[async_trait]
impl ToolCallInterceptor for Tenant {
    async fn intercept(
        &self,
        mut request: McpToolCallRequest,
        handler: McpToolCallHandler<'_>,
    ) -> langchain_core::Result<McpToolCallResult> {
        request.headers = Some(BTreeMap::from([
            ("X-Tenant".to_owned(), "t1".to_owned()),
            ("x-client".to_owned(), "override".to_owned()),
        ]));
        handler.call(request).await
    }
}

/// The POST requests received, as (method, x-tenant, x-client).
async fn received(server: &MockServer) -> Vec<(String, Option<String>, Option<String>)> {
    let requests = server.received_requests().await.unwrap();
    requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| {
            let message: Value = serde_json::from_slice(&r.body).unwrap();
            let header = |name: &str| r.headers.get(name).map(|v| v.to_str().unwrap().to_owned());
            (message["method"].as_str().unwrap().to_owned(), header("x-tenant"), header("x-client"))
        })
        .collect()
}

#[tokio::test]
async fn opens_a_session_per_call_with_the_headers_of_interceptors() {
    let server = mock().await;
    let client = MultiServerMcpClient::new([("mock", Connection::from(connection(&server)))])
        .unwrap()
        .with_limits(limits())
        .with_tool_interceptors([Arc::new(Tenant) as Arc<dyn ToolCallInterceptor>]);
    let tools = client.tools().await.unwrap();
    let initializations = |posts: &[(String, Option<String>, Option<String>)]| {
        posts.iter().filter(|(method, ..)| method == "initialize").count()
    };
    assert_eq!(initializations(&received(&server).await), 1, "one session to list the tools");
    for _ in 0..2 {
        assert_eq!(tools[0].call(json!({"text": "hi"})).await.unwrap(), "hi");
    }
    let posts = received(&server).await;
    assert_eq!(initializations(&posts), 3, "a new session for each call: {posts:?}");
    let calls: Vec<_> = posts.iter().filter(|(method, ..)| method == "tools/call").collect();
    assert_eq!(calls.len(), 2);
    for (_, tenant, client) in calls {
        assert_eq!((tenant.as_deref(), client.as_deref()), (Some("t1"), Some("override")));
    }
    let listing = posts.iter().find(|(method, ..)| method == "tools/list").unwrap();
    assert_eq!((listing.1.as_deref(), listing.2.as_deref()), (None, Some("tests")));

    // In an explicit session, headers of interceptors are ignored, as in Python.
    let server = mock().await;
    let client = MultiServerMcpClient::new([("mock", Connection::from(connection(&server)))])
        .unwrap()
        .with_limits(limits());
    let session = client.session("mock").await.unwrap();
    let options =
        McpToolOptions { interceptors: vec![Arc::new(Tenant)], ..McpToolOptions::default() };
    let tools = load_mcp_tools_with(&session, &options).await.unwrap();
    for _ in 0..2 {
        assert_eq!(tools[0].call(json!({"text": "hi"})).await.unwrap(), "hi");
    }
    session.close().await;
    let posts = received(&server).await;
    assert_eq!(initializations(&posts), 1, "{posts:?}");
    for (_, tenant, client) in &posts {
        assert_eq!((tenant.as_deref(), client.as_deref()), (None, Some("tests")));
    }
}
