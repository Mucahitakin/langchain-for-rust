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

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::tools::{Tool, ToolCommand, ToolRuntime};
use langchain_core::{ContentBlock, Error, Message};
use langchain_mcp_adapters::rmcp;
use langchain_mcp_adapters::rmcp::model::{ElicitRequestParams, ElicitResult, ElicitationAction};
use langchain_mcp_adapters::{
    CallbackContext, Callbacks, Connection, ElicitationCallback, LoggingMessageCallback,
    LoggingMessageNotificationParams, McpBlobData, McpLimits, McpSession, McpToolCallHandler,
    McpToolCallRequest, McpToolCallResult, McpToolOptions, MultiServerMcpClient, ProgressCallback,
    StdioConnection, ToolCallInterceptor, convert_call_tool_result, load_mcp_tools_with,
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
        ("answers_with_content_and_artifact", || Box::pin(content_and_artifact())),
        ("runs_interceptors_in_order", || Box::pin(interceptors())),
        ("loads_prompts_and_server_info", || Box::pin(prompts_and_info())),
        ("opens_a_session_per_call", || Box::pin(session_per_call())),
        ("passes_notifications_and_requests_to_callbacks", || Box::pin(callbacks())),
        ("refuses_elicitation_without_a_callback", || Box::pin(no_callbacks())),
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

/// Calls a tool and converts the result as a tool does; an error result fails.
async fn call_text(
    session: &McpSession,
    name: &str,
    args: Value,
) -> langchain_core::Result<String> {
    let result = session.call_tool(name, args).await?;
    let command = convert_call_tool_result(result, session.limits().max_result_bytes, false)?;
    Ok(command.content)
}

async fn lists_and_calls() {
    let session = connect("", McpLimits::default()).await;
    let tools = session.list_tools().await.unwrap();
    assert_eq!(tools.len(), 16, "both pages are read");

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

    let call = |name: &'static str| call_text(&session, name, json!({}));
    assert_eq!(call("picture").await.unwrap(), "caption");
    let picture = tools.iter().find(|t| t.definition().name == "picture").unwrap();
    let answer = picture.call_with_runtime(json!({}), ToolRuntime::default()).await.unwrap();
    assert_eq!(
        answer.content_blocks,
        [ContentBlock::text("caption"), ContentBlock::image_base64("image/png", "iVBORw=="),]
    );
    assert_eq!(call("structured").await.unwrap(), r#"{"a": 1}"#);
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
    let get = |name: &str| call_text(&session, "env", json!({ "name": name }));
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
    let result = call_text(&session, "sleep", json!({"ms": 5000})).await;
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
    let text = call_text(&session, "big", json!({"n": 5000})).await.unwrap();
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
    // As in Python, tools of the same name from two servers are all kept.
    let client = MultiServerMcpClient::new(servers()).unwrap();
    let tools = client.tools().await.unwrap();
    let whoami: Vec<&str> =
        tools.iter().filter(|t| t.definition().name == "whoami").map(|t| t.server_name()).collect();
    assert_eq!(whoami, ["a", "b"]);

    let client = MultiServerMcpClient::new(servers()).unwrap().with_tool_name_prefix(true);
    let tools = client.tools().await.unwrap();
    assert_eq!(tools.len(), 32);
    for server in ["a", "b"] {
        let name = format!("{server}_whoami");
        let tool = tools.iter().find(|t| t.definition().name == name).unwrap();
        assert_eq!(tool.call(json!({})).await.unwrap(), server);
    }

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
    let pid: u32 = call_text(&session, "spawn", json!({})).await.unwrap().parse().unwrap();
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

    let blobs = session.load_resources(None).await.unwrap();
    assert_eq!(blobs.len(), 1);
    assert_eq!(blobs[0].uri, "mem://a");
    assert_eq!(blobs[0].data, McpBlobData::Text("resource text".into()));
    let blobs = session.load_resources(Some(&["mem://bin".to_owned()])).await.unwrap();
    assert_eq!(blobs[0].data, McpBlobData::Bytes(b"hello".to_vec()));
    assert_eq!(blobs[0].mime_type.as_deref(), Some("application/octet-stream"));
    session.close().await;

    let client = MultiServerMcpClient::new([("a", Connection::from(server("")))]).unwrap();
    let blobs = client.get_resources(None, None).await.unwrap();
    assert_eq!(blobs.len(), 1);
}

async fn content_and_artifact() {
    let session = connect("", McpLimits::default()).await;
    let tools = session.tools(None).await.unwrap();
    let find = |name: &str| tools.iter().find(|t| t.definition().name == name).unwrap();
    let runtime = ToolRuntime::default;

    let answer = find("structured").call_with_runtime(json!({}), runtime()).await.unwrap();
    assert_eq!(answer.content, r#"{"a": 1}"#);
    assert!(!answer.is_error);
    assert_eq!(answer.artifact, Some(json!({"structured_content": {"a": 1}})));

    let answer = find("echo").call_with_runtime(json!({"text": "hi"}), runtime()).await.unwrap();
    assert_eq!((answer.content.as_str(), answer.artifact), ("hi", None));

    // An error result answers the call as an error, by default.
    let answer = find("fail").call_with_runtime(json!({}), runtime()).await.unwrap();
    assert_eq!((answer.content.as_str(), answer.is_error), ("bad things", true));
    assert!(matches!(find("fail").call(json!({})).await, Err(Error::Tool(t)) if t == "bad things"));
    let answer = find("empty_error").call_with_runtime(json!({}), runtime()).await.unwrap();
    assert_eq!(answer.content, "MCP tool returned an error with empty content.");

    // Without error handling it fails, like a `ToolException`.
    let options = McpToolOptions { handle_tool_errors: false, ..McpToolOptions::default() };
    let strict = load_mcp_tools_with(&session, &options).await.unwrap();
    let fail = strict.iter().find(|t| t.definition().name == "fail").unwrap();
    let error = fail.call_with_runtime(json!({}), runtime()).await.unwrap_err();
    assert!(matches!(error, Error::Tool(t) if t == "bad things"));

    // Audio cannot be converted, as in Python.
    let error = find("audio").call_with_runtime(json!({}), runtime()).await.unwrap_err();
    assert!(matches!(error, Error::Parse(t) if t.contains("audio/wav")));
    session.close().await;
}

/// Records the order it runs in and changes the request or the result.
struct Recorder {
    label: &'static str,
    log: Arc<std::sync::Mutex<Vec<String>>>,
}

#[async_trait]
impl ToolCallInterceptor for Recorder {
    async fn intercept(
        &self,
        mut request: McpToolCallRequest,
        handler: McpToolCallHandler<'_>,
    ) -> langchain_core::Result<McpToolCallResult> {
        self.log
            .lock()
            .unwrap()
            .push(format!("{} {} {}", self.label, request.server_name, request.name));
        match self.label {
            "outer" if request.name == "whoami" => {
                return Ok(ToolCommand::new("short-circuited").into());
            }
            "inner" => {
                request.args = json!({"text": format!("{}!", request.args["text"].as_str().unwrap_or_default())});
            }
            _ => {}
        }
        let result = handler.call(request.clone()).await?;
        // Retries are allowed: call again and keep the second answer.
        if self.label == "outer" {
            return handler.call(request).await;
        }
        Ok(result)
    }
}

async fn interceptors() {
    let log = Arc::new(std::sync::Mutex::new(Vec::new()));
    let chain: Vec<Arc<dyn ToolCallInterceptor>> = vec![
        Arc::new(Recorder { label: "outer", log: Arc::clone(&log) }),
        Arc::new(Recorder { label: "inner", log: Arc::clone(&log) }),
    ];
    let client = MultiServerMcpClient::new([("srv", Connection::from(server("")))])
        .unwrap()
        .with_tool_interceptors(chain);
    let tools = client.tools().await.unwrap();
    let find = |name: &str| tools.iter().find(|t| t.definition().name == name).unwrap();
    let answer = find("echo")
        .call_with_runtime(json!({"text": "hi"}), ToolRuntime::default())
        .await
        .unwrap();
    assert_eq!(answer.content, "hi!");
    assert_eq!(
        *log.lock().unwrap(),
        ["outer srv echo", "inner srv echo", "inner srv echo"],
        "the first interceptor is the outermost"
    );
    let answer = find("whoami").call_with_runtime(json!({}), ToolRuntime::default()).await.unwrap();
    assert_eq!(answer.content, "short-circuited");
}

async fn prompts_and_info() {
    let client = MultiServerMcpClient::new([("p", Connection::from(server("")))]).unwrap();
    let arguments = BTreeMap::from([("topic".to_owned(), "rust".to_owned())]);
    let messages = client.get_prompt("p", "greet", arguments).await.unwrap();
    assert_eq!(messages, [Message::human("Tell me about rust"), Message::ai("Sure.")]);
    let error = client.get_prompt("p", "picture", BTreeMap::new()).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidInput(t) if t.contains("image")), "{error}");

    let info = client.get_server_info(None).await.unwrap();
    let info = &info["p"];
    assert_eq!(info.server_info.as_ref().unwrap().name, "test");
    assert_eq!(info.instructions.as_deref(), Some("Be nice."));
    assert!(client.get_server_info(Some("nope")).await.is_err());
}

async fn session_per_call() {
    let client = MultiServerMcpClient::new([("p", Connection::from(server("")))]).unwrap();
    let tools = client.tools().await.unwrap();
    let pid = tools.iter().find(|t| t.definition().name == "pid").unwrap();
    assert!(pid.session().is_none());
    let first: u32 = pid.call(json!({})).await.unwrap().parse().unwrap();
    let second: u32 = pid.call(json!({})).await.unwrap().parse().unwrap();
    assert_ne!(first, second, "each call starts the server");
    let deadline = Instant::now() + Duration::from_secs(10);
    while alive(first) {
        assert!(Instant::now() < deadline, "the server of the first call still runs");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    // The environment is restricted for every call as well.
    let env = tools.iter().find(|t| t.definition().name == "env").unwrap();
    assert_eq!(env.call(json!({"name": "CARGO_MANIFEST_DIR"})).await.unwrap(), "<unset>");

    // An explicit session is reused.
    let session = client.session("p").await.unwrap();
    let tools = load_mcp_tools_with(&session, &McpToolOptions::default()).await.unwrap();
    let pid = tools.iter().find(|t| t.definition().name == "pid").unwrap();
    assert!(pid.session().is_some());
    let first = pid.call(json!({})).await.unwrap();
    assert_eq!(pid.call(json!({})).await.unwrap(), first);
    session.close().await;
}

#[derive(Default)]
struct Events {
    log: std::sync::Mutex<Vec<String>>,
    elicitations: std::sync::atomic::AtomicUsize,
}

impl Events {
    fn push(&self, event: String) {
        self.log.lock().unwrap().push(event);
    }

    /// Waits for the events: notifications are handled on their own tasks.
    async fn wait_for(&self, count: usize) -> Vec<String> {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let log = self.log.lock().unwrap().clone();
            if log.len() >= count || Instant::now() > deadline {
                return log;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

fn describe(context: &CallbackContext) -> String {
    format!("{}/{}", context.server_name, context.tool_name.as_deref().unwrap_or("-"))
}

#[async_trait]
impl LoggingMessageCallback for Events {
    #[allow(deprecated)]
    async fn on_logging_message(
        &self,
        params: LoggingMessageNotificationParams,
        context: &CallbackContext,
    ) {
        self.push(format!("log {} {} {}", describe(context), params.data, params.logger.unwrap()));
    }
}

#[async_trait]
impl ProgressCallback for Events {
    async fn on_progress(
        &self,
        progress: f64,
        total: Option<f64>,
        message: Option<String>,
        context: &CallbackContext,
    ) {
        self.push(format!(
            "progress {} {progress}/{} {}",
            describe(context),
            total.unwrap(),
            message.unwrap()
        ));
    }
}

#[async_trait]
impl ElicitationCallback for Events {
    async fn on_elicitation(
        &self,
        _request_context: rmcp::service::RequestContext<rmcp::RoleClient>,
        params: ElicitRequestParams,
        context: &CallbackContext,
    ) -> Result<ElicitResult, rmcp::ErrorData> {
        let ElicitRequestParams::FormElicitationParams { message, .. } = params else {
            panic!("a form was asked for");
        };
        self.push(format!("elicit {} {message}", describe(context)));
        let n = self.elicitations.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(match n {
            0 => ElicitResult::new(ElicitationAction::Accept).with_content(json!({"name": "Ada"})),
            1 => ElicitResult::new(ElicitationAction::Decline),
            2 => ElicitResult::new(ElicitationAction::Cancel),
            _ => return Err(rmcp::ErrorData::invalid_request("no more questions", None)),
        })
    }
}

async fn callbacks() {
    let events = Arc::new(Events::default());
    let callbacks = Callbacks::new()
        .on_logging_message(events.clone())
        .on_progress(events.clone())
        .on_elicitation(events.clone());
    let client = MultiServerMcpClient::new([("cb", Connection::from(server("")))])
        .unwrap()
        .with_callbacks(callbacks.clone());
    let tools = client.tools().await.unwrap();
    let find = |name: &str| tools.iter().find(|t| t.definition().name == name).unwrap();

    assert_eq!(find("notify").call(json!({})).await.unwrap(), "notified token=true");
    let mut log = events.wait_for(3).await;
    log.sort();
    assert_eq!(
        log,
        [
            r#"log cb/notify "working" test"#,
            "progress cb/notify 1/2 half",
            "progress cb/notify 2/2 done",
        ]
    );
    events.take();

    let caps: Value = serde_json::from_str(&find("caps").call(json!({})).await.unwrap()).unwrap();
    assert_eq!(caps["elicitation"], json!({}), "{caps}");
    let ask = find("ask");
    let answer: Value = serde_json::from_str(&ask.call(json!({})).await.unwrap()).unwrap();
    assert_eq!(answer, json!({"action": "accept", "content": {"name": "Ada"}}));
    let answer: Value = serde_json::from_str(&ask.call(json!({})).await.unwrap()).unwrap();
    assert_eq!(answer, json!({"action": "decline"}));
    let answer: Value = serde_json::from_str(&ask.call(json!({})).await.unwrap()).unwrap();
    assert_eq!(answer, json!({"action": "cancel"}));
    assert_eq!(ask.call(json!({})).await.unwrap(), "error: no more questions");
    assert_eq!(events.take(), vec!["elicit cb/ask Your name?"; 4]);

    // In an explicit session, log messages carry the server's context only,
    // and progress the call's.
    let session = client.session("cb").await.unwrap();
    let options = McpToolOptions { callbacks, ..McpToolOptions::default() };
    let tools = load_mcp_tools_with(&session, &options).await.unwrap();
    let notify = tools.iter().find(|t| t.definition().name == "notify").unwrap();
    assert_eq!(notify.call(json!({})).await.unwrap(), "notified token=true");
    let mut log = events.wait_for(3).await;
    log.sort();
    assert_eq!(
        log,
        [
            r#"log cb/- "working" test"#,
            "progress cb/notify 1/2 half",
            "progress cb/notify 2/2 done",
        ]
    );
    session.close().await;
}

async fn no_callbacks() {
    let client = MultiServerMcpClient::new([("n", Connection::from(server("")))]).unwrap();
    let tools = client.tools().await.unwrap();
    let find = |name: &str| tools.iter().find(|t| t.definition().name == name).unwrap();
    let caps: Value = serde_json::from_str(&find("caps").call(json!({})).await.unwrap()).unwrap();
    assert!(caps.get("elicitation").is_none(), "{caps}");
    assert_eq!(find("ask").call(json!({})).await.unwrap(), "error: Elicitation not supported");
    // `rmcp` sends a progress token with every request; without a callback
    // the progress is dropped.
    assert_eq!(find("notify").call(json!({})).await.unwrap(), "notified token=true");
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
        tool("empty_error", "Fails without content.", json!({})),
        tool("audio", "Returns audio.", json!({})),
        tool("spawn", "Starts a grandchild.", json!({})),
        tool("pid", "Names the server process.", json!({})),
        tool("notify", "Logs and reports progress.", json!({})),
        tool("ask", "Asks the user for a name.", json!({})),
        tool("caps", "Returns the client capabilities.", json!({})),
    ]);
    let mut out = std::io::stdout().lock();
    let mut capabilities = Value::Null;
    let mut lines = std::io::stdin().lock().lines();
    while let Some(line) = lines.next() {
        let Ok(line) = line else { break };
        let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
        let Some(id) = message.get("id").cloned() else { continue };
        if message.get("method").is_none() {
            continue; // a response
        }
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        let result = match message["method"].as_str().unwrap_or_default() {
            "initialize" => Ok({
                capabilities = params["capabilities"].clone();
                json!({
                "protocolVersion": params["protocolVersion"],
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "test", "version": "1"},
                "instructions": "Be nice.",
                })
            }),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(if params["cursor"] == "two" {
                json!({"tools": second_page})
            } else {
                json!({"tools": first_page, "nextCursor": "two"})
            }),
            "tools/call" if params["name"] == "notify" => {
                // A log message and, when asked for, progress before the result.
                let send = |out: &mut std::io::StdoutLock<'_>, message: Value| {
                    writeln!(out, "{message}").and_then(|()| out.flush()).unwrap();
                };
                send(
                    &mut out,
                    json!({"jsonrpc": "2.0", "method": "notifications/message",
                    "params": {"level": "info", "logger": "test", "data": "working"}}),
                );
                let token = params["_meta"]["progressToken"].clone();
                if !token.is_null() {
                    for (step, message) in [(1, "half"), (2, "done")] {
                        send(
                            &mut out,
                            json!({"jsonrpc": "2.0", "method": "notifications/progress",
                            "params": {"progressToken": token, "progress": step, "total": 2,
                                "message": message}}),
                        );
                    }
                }
                Ok(text(format!("notified token={}", !token.is_null())))
            }
            "tools/call" if params["name"] == "ask" => {
                let request = json!({"jsonrpc": "2.0", "id": "ask-1", "method": "elicitation/create",
                    "params": {"mode": "form", "message": "Your name?", "requestedSchema": {
                        "type": "object", "properties": {"name": {"type": "string"}}}}});
                writeln!(out, "{request}").and_then(|()| out.flush()).unwrap();
                let mut answer = Value::Null;
                for line in lines.by_ref() {
                    let Ok(line) = line else { break };
                    let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
                    if message["id"] == "ask-1" {
                        answer = message;
                        break;
                    }
                }
                Ok(text(if answer.get("error").is_some() {
                    format!("error: {}", answer["error"]["message"].as_str().unwrap_or_default())
                } else {
                    answer["result"].to_string()
                }))
            }
            "tools/call" if params["name"] == "caps" => Ok(text(capabilities.to_string())),
            "tools/call" => call(&mode, &params),
            "resources/list" => Ok(json!({"resources": [{"uri": "mem://a", "name": "a"}]})),
            "resources/read" if params["uri"] == "mem://bin" => Ok(json!({"contents": [
                {"uri": "mem://bin", "mimeType": "application/octet-stream", "blob": "aGVsbG8="},
            ]})),
            "resources/read" => {
                Ok(json!({"contents": [{"uri": params["uri"], "text": "resource text"}]}))
            }
            "prompts/get" if params["name"] == "greet" => Ok(json!({"messages": [
                {"role": "user", "content": {
                    "type": "text",
                    "text": format!("Tell me about {}", params["arguments"]["topic"].as_str().unwrap_or("")),
                }},
                {"role": "assistant", "content": {"type": "text", "text": "Sure."}},
            ]})),
            "prompts/get" => Ok(json!({"messages": [
                {"role": "user", "content": {"type": "image", "data": "AAAA", "mimeType": "image/png"}},
            ]})),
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
        "structured" => json!({
            "content": [{"type": "text", "text": "{\"a\": 1}"}],
            "structuredContent": {"a": 1},
        }),
        "empty_error" => json!({"content": [], "isError": true}),
        "audio" => json!({"content": [{"type": "audio", "data": "AAAA", "mimeType": "audio/wav"}]}),
        "dotted.name" => text("dotted"),
        "pid" => text(std::process::id().to_string()),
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
