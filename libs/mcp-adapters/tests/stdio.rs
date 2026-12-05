//! Tests of the stdio transport against a small MCP server.
//!
//! The test binary is its own server: started with `--mcp-test-server` it
//! answers JSON-RPC on its standard streams. That is why this file has its own
//! `main` instead of the test harness, which would write to standard output.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::future::Future;
use std::io::{BufRead, Write};
use std::panic::AssertUnwindSafe;
use std::pin::Pin;
use std::time::{Duration, Instant};

use langchain_core::Error;
use langchain_core::tools::Tool;
use langchain_mcp_adapters::{
    Connection, McpLimits, McpSession, MultiServerMcpClient, StdioConnection,
};
use serde_json::{Value, json};

const SERVER_FLAG: &str = "--mcp-test-server";

type Test = fn() -> Pin<Box<dyn Future<Output = ()>>>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some(SERVER_FLAG) {
        serve();
        return;
    }
    let tests: &[(&str, Test)] = &[
        ("lists_tools_across_pages_and_calls_them", || Box::pin(lists_and_calls())),
        ("does_not_inherit_the_environment", || Box::pin(environment())),
        ("times_out_slow_calls", || Box::pin(timeout())),
        ("bounds_results_and_messages", || Box::pin(oversized())),
        ("bounds_tool_lists", || Box::pin(too_many_tools())),
        ("handles_name_collisions", || Box::pin(collisions())),
        ("kills_a_server_that_does_not_start", || Box::pin(startup_timeout())),
        ("kills_the_process_tree_on_close", || Box::pin(close_kills_tree())),
        ("keeps_the_end_of_stderr", || Box::pin(stderr())),
        ("reads_resources", || Box::pin(resources())),
    ];
    let filters: Vec<&String> = args.iter().filter(|a| !a.starts_with('-')).collect();
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build().unwrap();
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

fn server(mode: &str) -> StdioConnection {
    let exe = std::env::current_exe().unwrap();
    StdioConnection::new(exe, [SERVER_FLAG]).env("MCP_TEST_MODE", mode)
}

async fn connect(mode: &str, limits: McpLimits) -> McpSession {
    McpSession::connect("test", &Connection::Stdio(server(mode)), limits).await.unwrap()
}

async fn lists_and_calls() {
    let session = connect("", McpLimits::default()).await;
    let tools = session.list_tools().await.unwrap();
    assert_eq!(tools.len(), 10, "both pages are read");

    let tools = session.tools(None).await.unwrap();
    let names: Vec<&str> = tools.iter().map(|t| t.definition().name.as_str()).collect();
    assert!(names.contains(&"echo") && names.contains(&"dotted_name"), "{names:?}");
    let echo = tools.iter().find(|t| t.definition().name == "echo").unwrap();
    assert_eq!(echo.definition().description, "Repeats text.");
    assert_eq!(echo.definition().parameters["required"], json!(["text"]));
    assert_eq!(echo.call(json!({"text": "hi"})).await.unwrap(), "hi");
    let dotted = tools.iter().find(|t| t.definition().name == "dotted_name").unwrap();
    assert_eq!(dotted.remote_name(), "dotted.name");
    assert_eq!(dotted.call(json!({})).await.unwrap(), "dotted");

    let call = |name: &'static str| session.call_tool(name, json!({}));
    assert_eq!(
        call("picture").await.unwrap(),
        "caption\n[image: image/png, about 6 bytes, not shown]"
    );
    assert_eq!(call("structured").await.unwrap(), r#"{"a":1}"#);
    assert!(matches!(call("fail").await, Err(Error::Tool(t)) if t == "bad things"));
    assert!(matches!(call("missing").await, Err(Error::Tool(t)) if t.contains("unknown tool")));
    assert!(matches!(session.call_tool("echo", json!([1])).await, Err(Error::InvalidInput(_))));
    session.close().await;
}

async fn environment() {
    // Cargo sets these for the tests; they are not on the whitelist.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some(), "run this test with cargo");
    let connection = server("").env("MCP_GIVEN", "yes").inherit_env("CARGO_PKG_NAME");
    let session = McpSession::connect("env", &Connection::Stdio(connection), McpLimits::default())
        .await
        .unwrap();
    let get = |name: &str| session.call_tool("env", json!({ "name": name }));
    assert_eq!(get("CARGO_MANIFEST_DIR").await.unwrap(), "<unset>");
    assert_eq!(get("MCP_GIVEN").await.unwrap(), "yes");
    assert_eq!(get("CARGO_PKG_NAME").await.unwrap(), "langchain-mcp-adapters");
    assert_ne!(get("PATH").await.unwrap(), "<unset>");
    session.close().await;
}

async fn timeout() {
    let limits = McpLimits { call_timeout: Duration::from_millis(300), ..McpLimits::default() };
    let session = connect("", limits).await;
    let started = Instant::now();
    let result = session.call_tool("sleep", json!({"ms": 5000})).await;
    assert!(matches!(result, Err(Error::Tool(t)) if t.contains("did not answer")));
    assert!(started.elapsed() < Duration::from_secs(3));
    session.close().await;
}

async fn oversized() {
    let limits = McpLimits {
        max_result_bytes: 1000,
        max_message_bytes: 20_000,
        call_timeout: Duration::from_secs(3),
        ..McpLimits::default()
    };
    let session = connect("", limits).await;
    let text = session.call_tool("big", json!({"n": 5000})).await.unwrap();
    assert_eq!(text, format!("{}\n[output truncated]", "x".repeat(1000)));
    assert!(session.call_tool("big", json!({"n": 50_000})).await.is_err());
    session.close().await;
}

async fn too_many_tools() {
    let session = connect("", McpLimits { max_tools: 3, ..McpLimits::default() }).await;
    assert!(matches!(session.list_tools().await, Err(Error::LimitExceeded(_))));
    session.close().await;
    let session = connect("", McpLimits { max_pages: 1, ..McpLimits::default() }).await;
    assert!(matches!(session.list_tools().await, Err(Error::LimitExceeded(_))));
    session.close().await;
}

async fn collisions() {
    let servers = || [("a", Connection::from(server("a"))), ("b", Connection::from(server("b")))];
    let client = MultiServerMcpClient::new(servers()).unwrap();
    let error = client.tools().await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput(m) if m.contains("both offer")), "{error}");
    client.close().await;

    let client = MultiServerMcpClient::new(servers()).unwrap().with_tool_name_prefix(true);
    let tools = client.tools().await.unwrap();
    assert_eq!(tools.len(), 20);
    for server in ["a", "b"] {
        let name = format!("{server}__whoami");
        let tool = tools.iter().find(|t| t.definition().name == name).unwrap();
        assert_eq!(tool.call(json!({})).await.unwrap(), server);
    }
    client.close().await;

    assert!(MultiServerMcpClient::new([("bad name", Connection::from(server("")))]).is_err());
    let twice = [("a", Connection::from(server(""))), ("a", Connection::from(server("")))];
    assert!(MultiServerMcpClient::new(twice).is_err());
}

async fn startup_timeout() {
    let limits = McpLimits { startup_timeout: Duration::from_millis(1500), ..McpLimits::default() };
    let started = Instant::now();
    let error = McpSession::connect("slow", &Connection::Stdio(server("hang")), limits)
        .await
        .unwrap_err()
        .to_string();
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(error.contains("could not be started"), "{error}");
    assert!(error.contains("hanging on purpose"), "stderr is part of the error: {error}");
}

async fn close_kills_tree() {
    let session = connect("", McpLimits::default()).await;
    let pid: u32 = session.call_tool("spawn", json!({})).await.unwrap().parse().unwrap();
    assert!(alive(pid), "the grandchild runs");
    session.close().await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while alive(pid) {
        assert!(Instant::now() < deadline, "process {pid} survived close");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(session.call_tool("echo", json!({"text": "x"})).await.is_err());
}

fn alive(pid: u32) -> bool {
    if cfg!(windows) {
        let output = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/NH", "/FO", "CSV"])
            .output()
            .unwrap();
        String::from_utf8_lossy(&output.stdout).contains(&format!("\"{pid}\""))
    } else {
        std::process::Command::new("kill")
            .args(["-0", &pid.to_string()])
            .status()
            .is_ok_and(|s| s.success())
    }
}

async fn stderr() {
    let session =
        connect("noisy", McpLimits { max_stderr_bytes: 1000, ..McpLimits::default() }).await;
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let text = session.stderr().unwrap();
        if text.ends_with("end of noise\n") {
            assert_eq!(text.len(), 1000);
            break;
        }
        assert!(Instant::now() < deadline, "stderr: {text:?}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    session.close().await;
}

async fn resources() {
    let session = connect("", McpLimits::default()).await;
    let resources = session.list_resources().await.unwrap();
    assert_eq!(resources.len(), 1);
    assert_eq!(session.read_resource(&resources[0].uri).await.unwrap(), "resource text");
    session.close().await;
}

// The server.

fn tool(name: &str, description: &str, properties: Value) -> Value {
    let required: Vec<&String> = properties.as_object().unwrap().keys().collect();
    json!({
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": required},
    })
}

fn text(text: impl Into<String>) -> Value {
    json!({"content": [{"type": "text", "text": text.into()}]})
}

fn serve() {
    let mode = std::env::var("MCP_TEST_MODE").unwrap_or_default();
    if mode == "hang" {
        eprintln!("hanging on purpose");
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    if mode == "noisy" {
        eprintln!("{}", "noise ".repeat(20_000));
        eprintln!("end of noise");
    }
    let first_page = json!([
        tool("echo", "Repeats text.", json!({"text": {"type": "string"}})),
        tool("fail", "Always fails.", json!({})),
        tool("whoami", "Names the server.", json!({})),
    ]);
    let second_page = json!([
        tool("env", "Reads a variable.", json!({"name": {"type": "string"}})),
        tool("sleep", "Waits.", json!({"ms": {"type": "integer"}})),
        tool("big", "Returns n bytes.", json!({"n": {"type": "integer"}})),
        tool("picture", "Returns an image.", json!({})),
        tool("structured", "Returns JSON.", json!({})),
        tool("dotted.name", "Has a dot.", json!({})),
        tool("spawn", "Starts a grandchild.", json!({})),
    ]);
    let mut out = std::io::stdout().lock();
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
        let Some(id) = message.get("id").cloned() else { continue };
        if message.get("method").is_none() {
            continue; // a response
        }
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match message["method"].as_str().unwrap_or_default() {
            "initialize" => Ok(json!({
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "test", "version": "1"},
            })),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(if params["cursor"] == "two" {
                json!({"tools": second_page})
            } else {
                json!({"tools": first_page, "nextCursor": "two"})
            }),
            "tools/call" => call(&mode, &params),
            "resources/list" => Ok(json!({"resources": [{"uri": "mem://a", "name": "a"}]})),
            "resources/read" => {
                Ok(json!({"contents": [{"uri": params["uri"], "text": "resource text"}]}))
            }
            _ => Err("method not found"),
        };
        let reply = match result {
            Ok(result) => json!({"jsonrpc": "2.0", "id": id, "result": result}),
            Err(message) => json!({
                "jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": message},
            }),
        };
        if writeln!(out, "{reply}").and_then(|()| out.flush()).is_err() {
            break;
        }
    }
}

fn call(mode: &str, params: &Value) -> Result<Value, &'static str> {
    let args = &params["arguments"];
    Ok(match params["name"].as_str().unwrap_or_default() {
        "echo" => text(args["text"].as_str().unwrap_or_default()),
        "fail" => json!({"content": [{"type": "text", "text": "bad things"}], "isError": true}),
        "whoami" => text(mode),
        "env" => {
            let name = args["name"].as_str().unwrap_or_default();
            text(std::env::var(name).unwrap_or_else(|_| "<unset>".into()))
        }
        "sleep" => {
            std::thread::sleep(Duration::from_millis(args["ms"].as_u64().unwrap_or(0)));
            text("done")
        }
        "big" => text("x".repeat(usize::try_from(args["n"].as_u64().unwrap_or(0)).unwrap())),
        "picture" => json!({"content": [
            {"type": "text", "text": "caption"},
            {"type": "image", "data": "iVBORw==", "mimeType": "image/png"},
        ]}),
        "structured" => json!({"content": [], "structuredContent": {"a": 1}}),
        "dotted.name" => text("dotted"),
        "spawn" => {
            // Left running on purpose: the test checks that closing the session stops it.
            #[allow(clippy::zombie_processes)]
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .arg(SERVER_FLAG)
                .env("MCP_TEST_MODE", "hang")
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap();
            text(child.id().to_string())
        }
        _ => return Err("unknown tool"),
    })
}
