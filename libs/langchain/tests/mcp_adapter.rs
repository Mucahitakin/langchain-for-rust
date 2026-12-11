//! `langchain::mcp::McpAdapter` against a mock `2026-07-28` MCP server:
//! tool conversion, metadata, error answers and elicitation as an
//! interrupt that resumes the run.

#![cfg(feature = "mcp")]
#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain::agents::*;
use langchain::mcp::{CacheMode, McpAdapter};
use langchain::testing::FakeChatModel;
use langchain::*;
use langgraph::{Answers, InMemorySaver, Input, RunConfig};
use serde_json::{Value, json};
use wiremock::matchers::method;
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn reply(id: &Value, result: Value) -> ResponseTemplate {
    let body = json!({"jsonrpc": "2.0", "id": id, "result": result}).to_string();
    ResponseTemplate::new(200).set_body_raw(body, "application/json")
}

fn respond(request: &Request) -> ResponseTemplate {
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
                "_meta": {"io.modelcontextprotocol/serverInfo":
                    {"name": "mock", "version": "2", "websiteUrl": "https://mock.example"}},
            }),
        ),
        "tools/list" => reply(
            id,
            json!({"resultType": "complete", "tools": [
                {"name": "ask", "description": "Asks a name.",
                 "inputSchema": {"type": "object", "properties": {"opts": {"type": "object"}}},
                 "annotations": {"readOnlyHint": true}, "_meta": {"k": "v"}},
                {"name": "broken", "inputSchema": {"type": "object"}},
                {"name": "rpc", "inputSchema": {"type": "object"}},
            ]}),
        ),
        "tools/call" if params["name"] == "broken" => {
            reply(id, json!({"resultType": "complete", "isError": true, "content": []}))
        }
        "tools/call" if params["name"] == "rpc" => {
            let body = json!({"jsonrpc": "2.0", "id": id,
                              "error": {"code": -32602, "message": "secret detail"}});
            ResponseTemplate::new(200).set_body_raw(body.to_string(), "application/json")
        }
        "tools/call" => match params.get("inputResponses") {
            None => reply(
                id,
                json!({
                    "resultType": "input_required",
                    "inputRequests": {"q1": {"method": "elicitation/create", "params": {
                        "mode": "form", "message": "Your name?",
                        "requestedSchema": {"type": "object",
                            "properties": {"name": {"type": "string"}}}}}},
                    "requestState": "state-1",
                }),
            ),
            Some(responses) => {
                let answer = &responses["q1"];
                let text = match answer["action"].as_str().unwrap() {
                    "accept" => format!("hello {}", answer["content"]["name"].as_str().unwrap()),
                    other => other.to_owned(),
                };
                reply(
                    id,
                    json!({"resultType": "complete", "content": [{"type": "text", "text": text}],
                           "structuredContent": {"greeting": text}}),
                )
            }
        },
        _ => {
            let body = json!({"jsonrpc": "2.0", "id": id,
                              "error": {"code": -32601, "message": "Method not found"}});
            ResponseTemplate::new(200).set_body_raw(body.to_string(), "application/json")
        }
    }
}

async fn server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("POST")).respond_with(respond).mount(&server).await;
    Mock::given(method("GET")).respond_with(ResponseTemplate::new(405)).mount(&server).await;
    Mock::given(method("DELETE")).respond_with(ResponseTemplate::new(200)).mount(&server).await;
    server
}

#[tokio::test]
async fn converts_tools_with_metadata_and_errors() {
    let server = server().await;
    let adapter = McpAdapter::new(format!("{}/mcp", server.uri())).unwrap();
    let tools = adapter.list_tools(CacheMode::Use).await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(names, ["ask", "broken", "rpc"]);
    let ask = &tools[0];
    assert!(ask.drives_interrupts());
    assert_eq!(ask.definition().parameters["properties"]["opts"]["additionalProperties"], true);
    assert_eq!(tools[1].definition().description, "");
    let metadata = Value::Object(ask.metadata().unwrap().clone());
    assert_eq!(
        metadata,
        json!({"mcp": {
            "tool": {"annotations": {"read_only_hint": true}, "_meta": {"k": "v"}},
            "server": {"name": "mock", "version": "2", "website_url": "https://mock.example"},
        }})
    );
    assert_eq!(
        ask.response_format(),
        langchain_core::tools::ToolResponseFormat::ContentAndArtifact
    );

    // Called outside a graph, the stay after the adapter's context ended.
    let broken = tools[1].call_with_runtime(json!({}), Default::default()).await.unwrap();
    assert!(broken.is_error);
    assert_eq!(broken.content, "The MCP tool reported an error with empty content.");
    let rpc = tools[2].call_with_runtime(json!({}), Default::default()).await.unwrap();
    assert!(rpc.is_error);
    assert_eq!(rpc.content, "MCP tool 'rpc' failed with JSON-RPC error -32602.");
    // An interrupt needs a graph run.
    assert!(ask.call_with_runtime(json!({}), Default::default()).await.is_err());
}

#[tokio::test]
async fn elicitation_interrupts_the_run_and_resumes_it() {
    let server = server().await;
    let adapter = McpAdapter::new(format!("{}/mcp", server.uri())).unwrap();
    let tools = adapter.list_tools(CacheMode::Use).await.unwrap();
    let ask = tools.into_iter().next().unwrap();
    let model = Arc::new(FakeChatModel::new(vec![
        Ok(AiMessage {
            content: vec![ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "c1".into(),
                name: "ask".into(),
                args: json!({}),
            })],
            stop_reason: Some(StopReason::ToolUse),
            ..Default::default()
        }),
        Ok(AiMessage {
            content: vec![ContentBlock::text("done")],
            stop_reason: Some(StopReason::EndTurn),
            ..Default::default()
        }),
    ]));
    let agent = Agent::builder(model)
        .tool(ask)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("hi")], &thread).await.unwrap();
    let [interrupt] = &outcome.interrupts[..] else { panic!("expected one interrupt") };
    assert_eq!(
        interrupt.value,
        json!({"type": "mcp_elicitation", "tool_name": "ask", "requests": [{
            "key": "q1", "message": "Your name?", "mode": "form",
            "requested_schema": {"type": "object", "properties": {"name": {"type": "string"}}},
        }]})
    );
    let resume = json!({"responses": {"q1": {"action": "accept", "content": {"name": "Ada"}}}});
    let outcome = agent.resume(Input::Resume(Answers::One(resume)), &thread).await.unwrap();
    let tool = outcome
        .messages()
        .iter()
        .find_map(|m| match m {
            Message::Tool(t) => Some(t.clone()),
            _ => None,
        })
        .unwrap();
    assert_eq!(tool.content, "hello Ada");
    assert_eq!(tool.artifact, Some(json!({"structured_content": {"greeting": "hello Ada"}})));
}
