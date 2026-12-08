//! Tests of the SSE and WebSocket transports, sampling and roots requests,
//! tools of the same name from two servers, and tool annotations, against
//! `rmcp` servers run in this process.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, deprecated)]

use std::collections::{BTreeMap, HashMap};
use std::convert::Infallible;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::channel::mpsc;
use futures::{SinkExt, StreamExt};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Empty, StreamBody};
use hyper::body::{Frame, Incoming};
use hyper::{Request, Response};
use langchain_core::tools::{Tool, ToolDefinition, ToolResponseFormat, ToolRuntime};
use langchain_core::{Error, SecretString};
use langchain_mcp_adapters::rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ClientJsonRpcMessage, ContentBlock,
    CreateMessageRequestParams, CreateMessageResult, ErrorData, ListRootsResult, ListToolsResult,
    MetaObject, PaginatedRequestParams, Role, Root, SamplingMessage, SamplingMessageContentBlock,
    ServerCapabilities, ServerConfig, ServerJsonRpcMessage, Tool as RemoteTool, ToolAnnotations,
};
use langchain_mcp_adapters::rmcp::service::{NotificationContext, RequestContext};
use langchain_mcp_adapters::rmcp::{RoleClient, RoleServer, ServerHandler, ServiceExt};
use langchain_mcp_adapters::{
    CallbackContext, Connection, HttpClientFactory, ListRootsCallback, McpAuth, McpSession,
    MultiServerMcpClient, SamplingCallback, SessionOptions, SseConnection, WebsocketConnection,
    to_fastmcp,
};
use serde_json::{Map, Value, json};

/// A server with three tools: `echo` (with annotations and `_meta`), `ask`
/// (asks the client for a completion and its roots) and `caps` (the
/// client's capabilities).
#[derive(Clone, Default)]
struct TestServer {
    roots_changed: Arc<AtomicUsize>,
}

fn object(value: Value) -> Arc<Map<String, Value>> {
    let Value::Object(map) = value else { panic!("not an object") };
    Arc::new(map)
}

fn listed_tools() -> Vec<RemoteTool> {
    let schema = object(json!({"type": "object", "properties": {"text": {"type": "string"}}}));
    let mut annotations = ToolAnnotations::default();
    annotations.title = Some("Echo".into());
    annotations.read_only_hint = Some(true);
    annotations.open_world_hint = Some(false);
    let mut meta = MetaObject::default();
    meta.0.insert("ui".into(), json!({"hidden": false}));
    vec![
        RemoteTool::new("echo", "Echoes.", Arc::clone(&schema))
            .with_annotations(annotations)
            .with_meta(meta),
        RemoteTool::new("ask", "Asks the client.", object(json!({"type": "object"}))),
        RemoteTool::new("caps", "Client capabilities.", object(json!({"type": "object"}))),
    ]
}

impl ServerHandler for TestServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, ErrorData> {
        Ok(ListToolsResult::with_all_items(listed_tools()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, ErrorData> {
        let text = match request.name.as_ref() {
            "echo" => {
                let args = request.arguments.unwrap_or_default();
                args.get("text").and_then(Value::as_str).unwrap_or_default().to_owned()
            }
            "ask" => {
                let message =
                    SamplingMessage::new(Role::User, SamplingMessageContentBlock::text("hello"));
                let params = CreateMessageRequestParams::new(vec![message], 10);
                let sampled = match context.peer.create_message(params).await {
                    Ok(result) => serde_json::to_string(&result.message).unwrap(),
                    Err(error) => error.to_string(),
                };
                let roots = match context.peer.list_roots().await {
                    Ok(result) => {
                        result.roots.iter().map(|r| r.uri.clone()).collect::<Vec<_>>().join(",")
                    }
                    Err(error) => error.to_string(),
                };
                format!("sampled: {sampled}; roots: {roots}")
            }
            "caps" => {
                let info = context.peer.peer_info().unwrap();
                serde_json::to_string(&info.capabilities).unwrap()
            }
            other => return Err(ErrorData::invalid_params(format!("unknown tool {other}"), None)),
        };
        Ok(CallToolResult::success(vec![ContentBlock::text(text)]).into())
    }

    async fn on_roots_list_changed(&self, _context: NotificationContext<RoleServer>) {
        self.roots_changed.fetch_add(1, Ordering::SeqCst);
    }
}

type Body = BoxBody<Bytes, Infallible>;
type Sessions = Arc<Mutex<HashMap<String, mpsc::Sender<ClientJsonRpcMessage>>>>;

/// What the SSE server saw.
#[derive(Clone, Default)]
struct Seen {
    authorization: Arc<Mutex<Vec<String>>>,
    factory: Arc<AtomicUsize>,
}

/// Serves `server` over HTTP with SSE on a free loopback port, like
/// FastMCP's `sse_app()`; `endpoint` replaces the endpoint it names.
async fn serve_sse(server: TestServer, endpoint: Option<&'static str>) -> (String, Seen) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let sessions = Sessions::default();
    let next = Arc::new(AtomicUsize::new(0));
    let seen = Seen::default();
    let state = seen.clone();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let (server, sessions, next, seen) =
                (server.clone(), sessions.clone(), next.clone(), state.clone());
            let service = hyper::service::service_fn(move |request| {
                let (server, sessions, next, seen) =
                    (server.clone(), sessions.clone(), next.clone(), seen.clone());
                async move {
                    Ok::<_, Infallible>(sse(request, server, sessions, next, seen, endpoint).await)
                }
            });
            let connection = hyper::server::conn::http1::Builder::new()
                .serve_connection(hyper_util::rt::TokioIo::new(stream), service);
            tokio::spawn(connection);
        }
    });
    (format!("http://{address}/sse"), seen)
}

async fn sse(
    request: Request<Incoming>,
    server: TestServer,
    sessions: Sessions,
    next: Arc<AtomicUsize>,
    seen: Seen,
    endpoint: Option<&'static str>,
) -> Response<Body> {
    if request.headers().contains_key("x-from-factory") {
        seen.factory.fetch_add(1, Ordering::SeqCst);
    }
    if let Some(value) = request.headers().get("authorization") {
        seen.authorization.lock().unwrap().push(value.to_str().unwrap().to_owned());
    }
    let status = |code: u16| Response::builder().status(code).body(Empty::new().boxed()).unwrap();
    match (request.method().as_str(), request.uri().path()) {
        ("GET", "/sse") => {
            let id = next.fetch_add(1, Ordering::SeqCst).to_string();
            let (in_tx, in_rx) = mpsc::channel::<ClientJsonRpcMessage>(16);
            let (out_tx, out_rx) = mpsc::channel::<ServerJsonRpcMessage>(16);
            sessions.lock().unwrap().insert(id.clone(), in_tx);
            tokio::spawn(async move {
                if let Ok(running) = server.serve((out_tx, in_rx)).await {
                    let _ = running.waiting().await;
                }
            });
            let endpoint =
                endpoint.map_or_else(|| format!("/messages?session_id={id}"), str::to_owned);
            let first = futures::stream::once(async move {
                format!(": hello\n\nevent: endpoint\ndata: {endpoint}\n\n")
            });
            let rest = out_rx.map(|message| {
                format!(
                    "event: message\r\ndata: {}\r\n\r\n",
                    serde_json::to_string(&message).unwrap()
                )
            });
            let frames =
                first.chain(rest).map(|text| Ok::<_, Infallible>(Frame::data(Bytes::from(text))));
            Response::builder()
                .header("content-type", "text/event-stream")
                .body(BodyExt::boxed(StreamBody::new(frames)))
                .unwrap()
        }
        ("POST", "/messages") => {
            let query = request.uri().query().unwrap_or_default().to_owned();
            let id = query.strip_prefix("session_id=").unwrap_or_default().to_owned();
            let body = request.into_body().collect().await.unwrap().to_bytes();
            let Ok(message) = serde_json::from_slice::<ClientJsonRpcMessage>(&body) else {
                return status(400);
            };
            let sender = sessions.lock().unwrap().get(&id).cloned();
            match sender {
                Some(mut sender) => {
                    let _ = sender.send(message).await;
                    status(202)
                }
                None => status(404),
            }
        }
        _ => status(404),
    }
}

struct FreshToken;

#[async_trait]
impl McpAuth for FreshToken {
    async fn headers(&self) -> langchain_core::Result<BTreeMap<String, SecretString>> {
        Ok(BTreeMap::from([("Authorization".to_owned(), SecretString::new("Bearer fresh-1"))]))
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn sse_round_trip_with_annotations_and_auth() {
    let (url, seen) = serve_sse(TestServer::default(), None).await;
    let factory = HttpClientFactory::new(|builder| {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("x-from-factory", reqwest::header::HeaderValue::from_static("1"));
        builder.default_headers(headers)
    });
    let connection = SseConnection::new(url)
        .header("x-test", "1")
        .auth(Arc::new(FreshToken))
        .http_client_factory(factory);
    let client = MultiServerMcpClient::new([("sse", Connection::from(connection))]).unwrap();
    let tools = client.tools().await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(names, ["echo", "ask", "caps"]);

    let echo = &tools[0];
    assert_eq!(echo.response_format(), ToolResponseFormat::ContentAndArtifact);
    let expected = json!({
        "title": "Echo",
        "readOnlyHint": true,
        "destructiveHint": null,
        "idempotentHint": null,
        "openWorldHint": false,
        "_meta": {"ui": {"hidden": false}},
    });
    assert_eq!(echo.metadata().map(|m| Value::Object(m.clone())), Some(expected));
    assert_eq!(tools[1].metadata(), None);

    let answer =
        echo.call_with_runtime(json!({"text": "hi"}), ToolRuntime::default()).await.unwrap();
    assert_eq!(answer.content, "hi");

    // The credentials of the hook went with the stream and every message.
    let authorization = seen.authorization.lock().unwrap().clone();
    assert!(authorization.len() >= 4, "{authorization:?}");
    assert!(authorization.iter().all(|a| a == "Bearer fresh-1"), "{authorization:?}");
    assert_eq!(seen.factory.load(Ordering::SeqCst), authorization.len());
}

#[tokio::test(flavor = "multi_thread")]
async fn sse_refuses_an_endpoint_of_another_origin() {
    let (url, _) = serve_sse(TestServer::default(), Some("http://127.0.0.2:9/messages")).await;
    let error = McpSession::connect("sse", &SseConnection::new(url).into(), Default::default())
        .await
        .unwrap_err();
    assert!(error.to_string().contains("origin"), "{error}");
    let insecure = SseConnection::new("http://mcp.example.com/sse");
    let error = McpSession::connect("sse", &insecure.into(), Default::default()).await.unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

struct Model;

#[async_trait]
impl SamplingCallback for Model {
    async fn create_message(
        &self,
        _request: RequestContext<RoleClient>,
        params: CreateMessageRequestParams,
        context: &CallbackContext,
    ) -> Result<CreateMessageResult, ErrorData> {
        let asked = serde_json::to_string(&params.messages).unwrap();
        let text = format!("model of {} saw {}", context.server_name, asked.contains("hello"));
        let message =
            SamplingMessage::new(Role::Assistant, SamplingMessageContentBlock::text(text));
        Ok(CreateMessageResult::new(message, "test-model".into()))
    }
}

struct Roots;

#[async_trait]
impl ListRootsCallback for Roots {
    async fn list_roots(
        &self,
        _request: RequestContext<RoleClient>,
        _context: &CallbackContext,
    ) -> Result<ListRootsResult, ErrorData> {
        Ok(ListRootsResult::new(vec![Root::new("file:///project"), Root::new("file:///data")]))
    }
}

async fn call_text(session: &McpSession, name: &str) -> String {
    let result = session.call_tool(name, json!({})).await.unwrap();
    result.content[0].as_text().unwrap().text.clone()
}

#[tokio::test(flavor = "multi_thread")]
async fn sampling_and_roots_requests() {
    let server = TestServer::default();
    let changed = Arc::clone(&server.roots_changed);
    let (url, _) = serve_sse(server, None).await;

    // Without callbacks nothing is declared and the requests are refused.
    let plain =
        McpSession::connect("s", &SseConnection::new(url.clone()).into(), Default::default())
            .await
            .unwrap();
    let caps: Value = serde_json::from_str(&call_text(&plain, "caps").await).unwrap();
    assert!(caps.get("sampling").is_none() && caps.get("roots").is_none(), "{caps}");
    let asked = call_text(&plain, "ask").await;
    assert!(asked.contains("Sampling not supported"), "{asked}");
    assert!(asked.contains("List roots not supported"), "{asked}");
    plain.close().await;

    let options = SessionOptions::new()
        .sampling_callback(Arc::new(Model))
        .list_roots_callback(Arc::new(Roots));
    let connection = SseConnection::new(url).session_kwargs(options);
    let session = McpSession::connect("s", &connection.into(), Default::default()).await.unwrap();
    let caps: Value = serde_json::from_str(&call_text(&session, "caps").await).unwrap();
    assert_eq!(caps["sampling"], json!({}));
    assert_eq!(caps["roots"], json!({"listChanged": true}));
    let asked = call_text(&session, "ask").await;
    assert!(asked.contains("model of s saw true"), "{asked}");
    assert!(asked.contains("roots: file:///project,file:///data"), "{asked}");

    session.send_roots_list_changed().await.unwrap();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while changed.load(Ordering::SeqCst) == 0 {
        assert!(tokio::time::Instant::now() < deadline, "no roots/list_changed");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    session.close().await;
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_of_the_same_name_from_two_servers_are_all_returned() {
    let (first, _) = serve_sse(TestServer::default(), None).await;
    let (second, _) = serve_sse(TestServer::default(), None).await;
    let servers = || {
        [
            ("one", Connection::from(SseConnection::new(first.clone()))),
            ("two", Connection::from(SseConnection::new(second.clone()))),
        ]
    };
    let client = MultiServerMcpClient::new(servers()).unwrap();
    let tools = client.tools().await.unwrap();
    let names: Vec<(&str, &str)> =
        tools.iter().map(|t| (t.server_name(), t.definition().name.as_str())).collect();
    assert_eq!(
        names,
        [
            ("one", "echo"),
            ("one", "ask"),
            ("one", "caps"),
            ("two", "echo"),
            ("two", "ask"),
            ("two", "caps")
        ]
    );
    let client = MultiServerMcpClient::new(servers()).unwrap().with_tool_name_prefix(true);
    let names: Vec<String> =
        client.tools().await.unwrap().iter().map(|t| t.definition().name.clone()).collect();
    assert_eq!(names, ["one_echo", "one_ask", "one_caps", "two_echo", "two_ask", "two_caps"]);
}

/// A core tool with metadata.
struct Annotated {
    definition: ToolDefinition,
    metadata: Map<String, Value>,
}

#[async_trait]
impl Tool for Annotated {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn metadata(&self) -> Option<&Map<String, Value>> {
        Some(&self.metadata)
    }

    async fn call(&self, _args: Value) -> langchain_core::Result<String> {
        Ok("done".into())
    }
}

#[test]
fn to_fastmcp_sends_no_metadata_like_python() {
    let mut metadata = Map::new();
    metadata.insert("readOnlyHint".into(), json!(true));
    metadata.insert("_meta".into(), json!({"a": 1}));
    let definition = ToolDefinition {
        name: "noop".into(),
        description: "Does nothing.".into(),
        parameters: json!({"type": "object"}),
    };
    let tool = Annotated { definition, metadata };
    let route = to_fastmcp::<()>(Arc::new(tool)).unwrap();
    assert_eq!(route.attr.annotations, None);
    assert_eq!(route.attr.meta, None);
    assert_eq!(route.attr.title, None);
}

/// Serves `server` over WebSockets with the `mcp` subprotocol.
async fn serve_websocket(server: TestServer) -> String {
    use tokio_tungstenite::tungstenite::Message;
    use tokio_tungstenite::tungstenite::handshake::server::{Request, Response};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let server = server.clone();
            tokio::spawn(async move {
                let callback = |request: &Request, mut response: Response| {
                    let protocol = request.headers().get("sec-websocket-protocol").cloned();
                    assert_eq!(protocol.unwrap(), "mcp");
                    response.headers_mut().insert("sec-websocket-protocol", "mcp".parse().unwrap());
                    Ok(response)
                };
                let socket = tokio_tungstenite::accept_hdr_async(stream, callback).await.unwrap();
                let (sink, stream) = socket.split();
                let sink = sink.with(async |message: ServerJsonRpcMessage| {
                    let text = serde_json::to_string(&message).unwrap();
                    Ok::<_, tokio_tungstenite::tungstenite::Error>(Message::text(text))
                });
                let stream = stream.filter_map(async |message| match message {
                    Ok(Message::Text(text)) => serde_json::from_str(text.as_str()).ok(),
                    _ => None,
                });
                if let Ok(running) = server.serve((Box::pin(sink), Box::pin(stream))).await {
                    let _ = running.waiting().await;
                }
            });
        }
    });
    format!("ws://{address}/ws")
}

#[cfg(feature = "websocket")]
#[tokio::test(flavor = "multi_thread")]
async fn websocket_round_trip() {
    let url = serve_websocket(TestServer::default()).await;
    let client =
        MultiServerMcpClient::new([("ws", Connection::from(WebsocketConnection::new(url)))])
            .unwrap();
    let tools = client.tools().await.unwrap();
    assert_eq!(tools.len(), 3);
    let answer = tools[0]
        .call_with_runtime(json!({"text": "over ws"}), ToolRuntime::default())
        .await
        .unwrap();
    assert_eq!(answer.content, "over ws");

    let insecure = WebsocketConnection::new("ws://mcp.example.com/ws");
    let error = McpSession::connect("ws", &insecure.into(), Default::default()).await.unwrap_err();
    assert!(matches!(error, Error::Config(_)), "{error}");
}

#[cfg(not(feature = "websocket"))]
#[tokio::test(flavor = "multi_thread")]
async fn websocket_needs_its_feature() {
    let url = serve_websocket(TestServer::default()).await;
    let error =
        McpSession::connect("ws", &WebsocketConnection::new(url).into(), Default::default())
            .await
            .unwrap_err();
    assert!(error.to_string().contains("`websocket` feature"), "{error}");
}
