//! Tests of core tools offered by an MCP server (`to_fastmcp`), over
//! Streamable HTTP and stdio, called with this crate's `rmcp` client.
//!
//! The test binary is also the stdio server: started with
//! `--mcp-tool-server` it serves the tools on its standard streams, which is
//! why this file has its own `main` instead of the test harness.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolCommand, ToolDefinition, ToolRuntime};
use langchain_core::{ContentBlock, Error, Result};
use langchain_mcp_adapters::{
    Connection, HttpConnection, McpToolServer, MultiServerMcpClient, StdioConnection, to_fastmcp,
};
use serde_json::{Value, json};

const SERVER_FLAG: &str = "--mcp-tool-server";

type Test = fn() -> Pin<Box<dyn Future<Output = ()>>>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
    if args.first().map(String::as_str) == Some(SERVER_FLAG) {
        runtime.block_on(server().serve_stdio()).unwrap();
        return;
    }
    let tests: &[(&str, Test)] = &[
        ("round_trip_over_streamable_http", || Box::pin(http_round_trip())),
        ("round_trip_over_stdio", || Box::pin(stdio_round_trip())),
        ("refuses_tools_it_cannot_offer", || Box::pin(refusals())),
    ];
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let mut failed = Vec::new();
    let mut ran = 0;
    for (name, test) in tests {
        if !filters.is_empty() && !filters.iter().any(|f| name.contains(f.as_str())) {
            continue;
        }
        ran += 1;
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| runtime.block_on(test())));
        println!("test {name} ... {}", if outcome.is_ok() { "ok" } else { "FAILED" });
        if outcome.is_err() {
            failed.push(*name);
        }
    }
    println!("\n{} passed; {} failed", ran - failed.len(), failed.len());
    if !failed.is_empty() {
        std::process::exit(1);
    }
}

/// A tool with a JSON schema and a plain function.
struct Simple {
    definition: ToolDefinition,
    run: fn(&Value) -> Result<ToolCommand>,
    approval: bool,
}

fn simple(name: &str, properties: Value, run: fn(&Value) -> Result<ToolCommand>) -> Arc<dyn Tool> {
    Arc::new(Simple {
        definition: ToolDefinition {
            name: name.to_owned(),
            description: format!("The {name} tool."),
            parameters: json!({"type": "object", "properties": properties}),
        },
        run,
        approval: false,
    })
}

#[async_trait]
impl Tool for Simple {
    fn definition(&self) -> &ToolDefinition {
        &self.definition
    }

    fn requires_approval(&self) -> bool {
        self.approval
    }

    async fn call(&self, args: Value) -> Result<String> {
        Ok(self.call_with_runtime(args, ToolRuntime::default()).await?.content)
    }

    async fn call_with_runtime(&self, args: Value, _runtime: ToolRuntime) -> Result<ToolCommand> {
        (self.run)(&args)
    }
}

fn tools() -> Vec<Arc<dyn Tool>> {
    let number = json!({"type": "integer"});
    vec![
        simple("add", json!({"a": number, "b": number}), |args| {
            let (Some(a), Some(b)) = (args["a"].as_i64(), args["b"].as_i64()) else {
                return Err(Error::InvalidInput("a and b must be integers".into()));
            };
            Ok(ToolCommand::new((a + b).to_string()))
        }),
        simple("lookup", json!({}), |_| ToolCommand::new("found").with_artifact(json!({"id": 1}))),
        simple("picture", json!({}), |_| Ok(ToolCommand::blocks(picture()))),
        simple("boom", json!({}), |_| Err(Error::Tool("nope".into()))),
        simple("secret", json!({}), |_| Err(Error::Config("password=hunter2".into()))),
        simple("stateful", json!({}), |_| {
            let mut command = ToolCommand::new("changed");
            command.update.insert("count".into(), json!(1));
            Ok(command)
        }),
    ]
}

fn picture() -> Vec<ContentBlock> {
    vec![ContentBlock::text("caption"), ContentBlock::image_base64("image/png", "iVBORw==")]
}

fn server() -> McpToolServer {
    McpToolServer::new("calc", tools()).unwrap().with_instructions("Adds numbers.")
}

/// Serves `server` over Streamable HTTP on a free loopback port.
async fn serve_http(server: &McpToolServer) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let service = hyper_util::service::TowerToHyperService::new(server.streamable_http_service());
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let connection = hyper::server::conn::http1::Builder::new()
                .serve_connection(hyper_util::rt::TokioIo::new(stream), service.clone());
            tokio::spawn(connection);
        }
    });
    format!("http://{address}/mcp")
}

async fn check(client: &MultiServerMcpClient) {
    let tools = client.tools().await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert_eq!(
        names,
        ["add", "lookup", "picture", "boom", "secret", "stateful"],
        "in the given order"
    );
    let find = |name: &str| tools.iter().find(|t| t.definition().name == name).unwrap();
    let add = find("add");
    assert_eq!(add.definition().description, "The add tool.");
    assert_eq!(add.definition().parameters, tools_schema("add"));

    let call = |name: &str, args: Value| find(name).call_with_runtime(args, ToolRuntime::default());
    let answer = call("add", json!({"a": 1, "b": 2})).await.unwrap();
    assert_eq!((answer.content.as_str(), answer.is_error), ("3", false));
    let answer = call("add", json!({"a": "x"})).await.unwrap();
    assert!(answer.is_error);
    assert_eq!(answer.content, "Error executing tool add: a and b must be integers");
    // As with FastMCP, the artifact is not sent: no structured content.
    let answer = call("lookup", json!({})).await.unwrap();
    assert_eq!((answer.content.as_str(), answer.artifact), ("found", None));
    // Blocks travel as MCP content and come back as blocks.
    let answer = call("picture", json!({})).await.unwrap();
    assert_eq!(answer.content_blocks, picture());
    let answer = call("boom", json!({})).await.unwrap();
    assert_eq!(
        (answer.content.as_str(), answer.is_error),
        ("Error executing tool boom: nope", true)
    );
    let answer = call("secret", json!({})).await.unwrap();
    assert_eq!(answer.content, "Error executing tool secret: the tool failed");
    let answer = call("stateful", json!({})).await.unwrap();
    assert!(answer.is_error && answer.content.contains("not supported"), "{answer:?}");

    let session = client.session("calc").await.unwrap();
    let info = session.server_info().unwrap();
    assert_eq!(info.server_info.as_ref().unwrap().name, "calc");
    assert_eq!(info.instructions.as_deref(), Some("Adds numbers."));
    let missing = session.call_tool("missing", json!({})).await.unwrap();
    assert_eq!(missing.is_error, Some(true));
    assert!(format!("{:?}", missing.content).contains("Unknown tool: missing"));
    session.close().await;
}

fn tools_schema(name: &str) -> Value {
    tools()
        .into_iter()
        .find(|t| t.definition().name == name)
        .unwrap()
        .definition()
        .parameters
        .clone()
}

async fn http_round_trip() {
    let server = server();
    let url = serve_http(&server).await;
    let client =
        MultiServerMcpClient::new([("calc", Connection::from(HttpConnection::new(url)))]).unwrap();
    check(&client).await;
}

async fn stdio_round_trip() {
    let exe = std::env::current_exe().unwrap();
    let connection = StdioConnection::new(exe, [SERVER_FLAG]);
    let client = MultiServerMcpClient::new([("calc", Connection::from(connection))]).unwrap();
    check(&client).await;
    // One session for several calls works as well.
    let session = client.session("calc").await.unwrap();
    let result = session.call_tool("add", json!({"a": 2, "b": 2})).await.unwrap();
    assert!(format!("{:?}", result.content).contains('4'));
    session.close().await;
}

async fn refusals() {
    let mut approved = Simple {
        definition: ToolDefinition {
            name: "pay".into(),
            description: "Pays.".into(),
            parameters: json!({"type": "object"}),
        },
        run: |_| Ok(ToolCommand::new("paid")),
        approval: true,
    };
    let error = to_fastmcp::<()>(Arc::new(clone(&approved))).unwrap_err();
    assert!(error.to_string().contains("approved"), "{error}");
    approved.approval = false;
    let route = to_fastmcp::<()>(Arc::new(approved)).unwrap();
    assert_eq!(route.attr.name, "pay");
    assert_eq!(route.attr.description.as_deref(), Some("Pays."));

    let twice = [tools()[0].clone(), tools()[0].clone()];
    assert!(McpToolServer::new("dup", twice).is_err());
}

fn clone(tool: &Simple) -> Simple {
    Simple { definition: tool.definition.clone(), run: tool.run, approval: tool.approval }
}
