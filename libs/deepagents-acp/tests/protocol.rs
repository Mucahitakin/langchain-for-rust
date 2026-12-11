//! The ACP server driven as an editor drives it: JSON-RPC over in-process
//! pipes, and the server's methods with a fake client, with fake models.
#![allow(clippy::unwrap_used)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use deepagents::create_deep_agent;
use deepagents_acp::schema::{
    ContentBlock, PermissionOption, PermissionOutcome, RequestError, RequestPermissionResponse,
    SessionMode, SessionModeState, SessionUpdate, StopReason, ToolCallUpdate,
};
use deepagents_acp::{
    AgentServerAcp, AgentSessionContext, AgentSource, Client, ModelOption, run_agent,
};
use futures::{StreamExt, stream};
use langchain::agents::Agent;
use langchain::language_models::{ChatModel, ChatRequest, ChunkStream, FakeListChatModel};
use langchain::messages::{
    AiMessage, AiMessageChunk, ContentBlock as LcBlock, ContentDelta, ToolCall,
};
use langgraph::{CheckpointSaver, InMemorySaver, Interrupt};
use serde_json::{Value, json};
use tokio::io::{
    AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf,
};

/// Replies in order; streams text word by word and each tool call as one
/// chunk, like the Python tests' `GenericFakeChatModel`.
struct Scripted(Mutex<VecDeque<AiMessage>>);

impl Scripted {
    fn new(replies: impl IntoIterator<Item = AiMessage>) -> Arc<Self> {
        Arc::new(Self(Mutex::new(replies.into_iter().collect())))
    }

    fn next(&self) -> langchain::Result<AiMessage> {
        self.0
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| langchain::Error::InvalidInput("no more replies".into()))
    }
}

#[async_trait]
impl ChatModel for Scripted {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        "scripted"
    }

    async fn generate(&self, _request: &ChatRequest) -> langchain::Result<AiMessage> {
        self.next()
    }

    async fn stream(&self, _request: &ChatRequest) -> langchain::Result<ChunkStream> {
        let reply = self.next()?;
        let mut chunks = Vec::new();
        let text = reply.text();
        let mut words: Vec<String> = Vec::new();
        for (i, word) in text.split(' ').enumerate() {
            if i > 0 {
                words.push(" ".into());
            }
            words.push(word.into());
        }
        for word in words.into_iter().filter(|word| !word.is_empty()) {
            chunks.push(AiMessageChunk {
                deltas: vec![ContentDelta::Text { index: 0, text: word }],
                ..AiMessageChunk::default()
            });
        }
        for (index, call) in reply.tool_calls().enumerate() {
            chunks.push(AiMessageChunk {
                deltas: vec![ContentDelta::ToolCall {
                    index: u32::try_from(index).unwrap() + 1,
                    id: Some(call.id.clone()),
                    name: Some(call.name.clone()),
                    args: call.args.to_string(),
                }],
                ..AiMessageChunk::default()
            });
        }
        Ok(stream::iter(chunks.into_iter().map(Ok)).boxed())
    }
}

fn calls(name: &str, args: Value) -> AiMessage {
    AiMessage {
        content: vec![LcBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "call_1".into(),
            name: name.into(),
            args,
        })],
        ..AiMessage::default()
    }
}

fn saver() -> Arc<dyn CheckpointSaver> {
    Arc::new(InMemorySaver::new())
}

fn deep_agent(model: Arc<dyn ChatModel>) -> Agent {
    create_deep_agent(model).checkpointer(saver()).build().unwrap()
}

/// The editor's end of the pipes.
struct Editor {
    writer: WriteHalf<DuplexStream>,
    lines: Lines<BufReader<ReadHalf<DuplexStream>>>,
    next_id: i64,
    /// Options chosen for permission requests, in order.
    choices: VecDeque<Value>,
    notifications: Vec<Value>,
    permission_requests: Vec<Value>,
}

impl Editor {
    fn start(server: AgentServerAcp) -> Self {
        let (editor, agent) = tokio::io::duplex(1 << 20);
        let (agent_read, agent_write) = tokio::io::split(agent);
        tokio::spawn(run_agent(Arc::new(server), agent_read, agent_write));
        let (read, writer) = tokio::io::split(editor);
        Self {
            writer,
            lines: BufReader::new(read).lines(),
            next_id: 0,
            choices: VecDeque::new(),
            notifications: Vec::new(),
            permission_requests: Vec::new(),
        }
    }

    async fn send(&mut self, message: &Value) {
        self.send_raw(&message.to_string()).await;
    }

    async fn send_raw(&mut self, line: &str) {
        self.writer.write_all(format!("{line}\n").as_bytes()).await.unwrap();
        self.writer.flush().await.unwrap();
    }

    async fn read(&mut self) -> Value {
        let line = tokio::time::timeout(Duration::from_secs(20), self.lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        serde_json::from_str(&line).unwrap()
    }

    /// Sends a request and answers what the server asks until its response.
    async fn request(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params })).await;
        self.until_response(id).await
    }

    async fn until_response(&mut self, id: i64) -> Value {
        loop {
            let message = self.read().await;
            if message.get("method").is_some() && message.get("id").is_some() {
                assert_eq!(message["method"], "session/request_permission");
                self.permission_requests.push(message["params"].clone());
                let choice = self.choices.pop_front().unwrap_or(json!("approve"));
                let outcome = if choice.is_null() {
                    json!({ "outcome": "cancelled" })
                } else {
                    json!({ "outcome": "selected", "optionId": choice })
                };
                let reply = json!({ "jsonrpc": "2.0", "id": message["id"], "result": { "outcome": outcome } });
                self.send(&reply).await;
            } else if message.get("method").is_some() {
                self.notifications.push(message);
            } else if message["id"] == id {
                return message;
            }
        }
    }

    fn updates(&self) -> Vec<Value> {
        self.notifications.iter().map(|n| n["params"]["update"].clone()).collect()
    }

    fn texts(&self, kind: &str) -> Vec<String> {
        self.updates()
            .into_iter()
            .filter(|u| u["sessionUpdate"] == kind)
            .map(|u| u["content"]["text"].as_str().unwrap().to_owned())
            .collect()
    }
}

#[tokio::test]
async fn initialize_and_new_session_over_pipes() {
    let factory = AgentSource::Factory(Arc::new(|_: &AgentSessionContext| {
        Err(langchain::Error::Config("the handshake must not build the agent".into()))
    }));
    let mut editor = Editor::start(AgentServerAcp::new(factory, None, None, false).unwrap());
    let init = editor
        .request(
            "initialize",
            json!({ "protocolVersion": 1, "clientCapabilities": {}, "clientInfo": { "name": "test", "version": "0" } }),
        )
        .await;
    assert_eq!(
        init,
        json!({ "jsonrpc": "2.0", "id": 0, "result": {
            "protocolVersion": 1,
            "agentCapabilities": { "loadSession": false, "promptCapabilities": { "image": true } },
        }})
    );
    let session = editor.request("session/new", json!({ "cwd": "/tmp", "mcpServers": [] })).await;
    let id = session["result"]["sessionId"].as_str().unwrap();
    assert_eq!(id.len(), 32);
    assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(session["result"].as_object().unwrap().len(), 1, "{session}");
}

#[tokio::test]
async fn protocol_errors_match_python() {
    let mut editor = Editor::start(AgentServerAcp::compiled(deep_agent(Scripted::new([]))));
    let missing = editor.request("foo/bar", json!({})).await;
    assert_eq!(
        missing["error"],
        json!({ "code": -32601, "message": "Method not found", "data": { "method": "foo/bar" } })
    );
    let unstable = editor.request("session/fork", json!({})).await;
    assert_eq!(unstable["error"]["code"], -32601);
    let auth = editor.request("authenticate", json!({ "methodId": "x" })).await;
    assert_eq!(auth["result"], json!({}));
    let listed = editor.request("session/list", json!({})).await;
    assert_eq!(listed["result"], Value::Null);
    let invalid = editor.request("session/new", json!({ "cwd": 5 })).await;
    assert_eq!(invalid["error"]["code"], -32602);
    assert_eq!(invalid["error"]["message"], "Invalid params");

    editor.send_raw("{not json").await;
    let error = editor.read().await;
    assert_eq!(
        error,
        json!({ "jsonrpc": "2.0", "id": null, "error": { "code": -32700, "message": "Parse error", "data": null } })
    );
    editor.send_raw("[]").await;
    assert_eq!(editor.read().await["error"]["code"], -32600);
}

#[tokio::test]
async fn prompt_streams_text_with_the_source() {
    let agent = deep_agent(Scripted::new([AiMessage::new("Hello world!")]));
    let mut editor = Editor::start(AgentServerAcp::compiled(agent));
    let session = editor.request("session/new", json!({ "cwd": "/tmp", "mcpServers": [] })).await;
    let session_id = session["result"]["sessionId"].clone();
    let response = editor
        .request(
            "session/prompt",
            json!({ "sessionId": session_id, "prompt": [{ "type": "text", "text": "Hi" }] }),
        )
        .await;
    assert_eq!(response["result"], json!({ "stopReason": "end_turn" }));
    assert_eq!(editor.texts("agent_message_chunk"), ["Hello", " ", "world!"]);
    let first = &editor.notifications[0];
    assert_eq!(first["method"], "session/update");
    assert_eq!(first["params"]["sessionId"], session_id);
    assert_eq!(first["params"]["_meta"], json!({ "source": "DeepAgent" }));
    assert_eq!(
        first["params"]["update"],
        json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": "Hello" } })
    );
}

#[tokio::test]
async fn approval_is_requested_and_tool_calls_are_reported() {
    let model = Scripted::new([
        calls("write_file", json!({ "file_path": "/x.txt", "content": "hi" })),
        AiMessage::new("done"),
    ]);
    let agent = create_deep_agent(model)
        .approve_tools(["write_file"])
        .approve_by_interrupt()
        .checkpointer(saver())
        .build()
        .unwrap();
    let mut editor = Editor::start(AgentServerAcp::compiled(agent));
    let session = editor.request("session/new", json!({ "cwd": "/tmp", "mcpServers": [] })).await;
    let session_id = session["result"]["sessionId"].clone();
    let response = editor
        .request(
            "session/prompt",
            json!({ "sessionId": session_id, "prompt": [{ "type": "text", "text": "go" }] }),
        )
        .await;
    assert_eq!(response["result"]["stopReason"], "end_turn");

    let updates = editor.updates();
    let start = updates.iter().find(|u| u["sessionUpdate"] == "tool_call").unwrap();
    assert_eq!(
        *start,
        json!({
            "sessionUpdate": "tool_call",
            "toolCallId": "call_1",
            "title": "Write `/x.txt`",
            "kind": "edit",
            "status": "pending",
            "rawInput": { "file_path": "/x.txt", "content": "hi" },
        })
    );
    let done = updates.iter().find(|u| u["sessionUpdate"] == "tool_call_update").unwrap();
    assert_eq!(done["status"], "completed");
    assert_eq!(done["toolCallId"], "call_1");

    assert_eq!(editor.permission_requests.len(), 1);
    let request = &editor.permission_requests[0];
    assert_eq!(request["sessionId"], session_id);
    assert_eq!(request["toolCall"]["title"], "Write `/x.txt`");
    assert_eq!(request["toolCall"]["rawInput"], json!({ "file_path": "/x.txt", "content": "hi" }));
    assert_eq!(
        request["options"],
        json!([
            { "optionId": "approve", "name": "Approve", "kind": "allow_once" },
            { "optionId": "reject", "name": "Reject", "kind": "reject_once" },
            { "optionId": "approve_always", "name": "Always allow write_file commands", "kind": "allow_always" },
        ])
    );
    assert_eq!(editor.texts("agent_message_chunk"), ["done"]);
}

#[tokio::test]
async fn cancel_stops_a_running_prompt() {
    let model = Arc::new(
        FakeListChatModel::new(["a long answer that streams slowly"])
            .with_sleep(Duration::from_millis(30)),
    );
    let mut editor = Editor::start(AgentServerAcp::compiled(deep_agent(model)));
    let session = editor.request("session/new", json!({ "cwd": "/tmp", "mcpServers": [] })).await;
    let session_id = session["result"]["sessionId"].clone();
    editor
        .send(&json!({ "jsonrpc": "2.0", "id": 7, "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "go" }] } }))
        .await;
    // Wait for the first chunk, then cancel.
    loop {
        let message = editor.read().await;
        if message["method"] == "session/update" {
            break;
        }
    }
    editor
        .send(&json!({ "jsonrpc": "2.0", "method": "session/cancel", "params": { "sessionId": session_id } }))
        .await;
    let response = editor.until_response(7).await;
    assert_eq!(response["result"], json!({ "stopReason": "cancelled" }));
}

#[tokio::test]
async fn cancel_request_cancels_the_handler() {
    let model = Arc::new(FakeListChatModel::new(["slow"]).with_sleep(Duration::from_millis(400)));
    let mut editor = Editor::start(AgentServerAcp::compiled(deep_agent(model)));
    let session = editor.request("session/new", json!({ "cwd": "/tmp", "mcpServers": [] })).await;
    let session_id = session["result"]["sessionId"].clone();
    editor
        .send(&json!({ "jsonrpc": "2.0", "id": "p", "method": "session/prompt",
            "params": { "sessionId": session_id, "prompt": [{ "type": "text", "text": "go" }] } }))
        .await;
    editor.send(&json!({ "jsonrpc": "2.0", "method": "$/cancel_request", "params": { "requestId": "p" } })).await;
    let response = loop {
        let message = editor.read().await;
        if message["id"] == "p" {
            break message;
        }
    };
    assert_eq!(
        response["error"],
        json!({ "code": -32800, "message": "Request cancelled", "data": null })
    );
}

/// A client that records what it is sent and answers permission requests
/// with the given options, as the Python tests' `FakeACPClient`.
#[derive(Default)]
struct FakeClient {
    updates: Mutex<Vec<SessionUpdate>>,
    requests: Mutex<Vec<(ToolCallUpdate, Vec<PermissionOption>)>>,
    outcomes: Mutex<VecDeque<String>>,
}

#[async_trait]
impl Client for FakeClient {
    async fn session_update(
        &self,
        _: &str,
        update: SessionUpdate,
        source: &str,
    ) -> Result<(), RequestError> {
        assert_eq!(source, "DeepAgent");
        self.updates.lock().unwrap().push(update);
        Ok(())
    }

    async fn request_permission(
        &self,
        _: &str,
        tool_call: ToolCallUpdate,
        options: Vec<PermissionOption>,
    ) -> Result<RequestPermissionResponse, RequestError> {
        self.requests.lock().unwrap().push((tool_call, options));
        let option_id =
            self.outcomes.lock().unwrap().pop_front().unwrap_or_else(|| "approve".into());
        Ok(RequestPermissionResponse { outcome: PermissionOutcome::Selected { option_id } })
    }
}

fn connect(server: &AgentServerAcp, outcomes: &[&str]) -> Arc<FakeClient> {
    let client = Arc::new(FakeClient::default());
    client.outcomes.lock().unwrap().extend(outcomes.iter().map(|o| (*o).to_owned()));
    server.on_connect(client.clone());
    client
}

#[tokio::test]
async fn load_session_replays_persisted_history() {
    let checkpointer = saver();
    let build = |replies: Vec<AiMessage>| {
        create_deep_agent(Scripted::new(replies))
            .checkpointer(Arc::clone(&checkpointer))
            .build()
            .unwrap()
    };
    let first = AgentServerAcp::new(
        AgentSource::Compiled(build(vec![AiMessage::new("Pong")])),
        None,
        None,
        true,
    )
    .unwrap();
    let _ = connect(&first, &[]);
    let session = first.new_session("/tmp", Vec::new()).await.unwrap();
    first.prompt(&[ContentBlock::text("Ping")], &session.session_id).await.unwrap();

    let restarted =
        AgentServerAcp::new(AgentSource::Compiled(build(Vec::new())), None, None, true).unwrap();
    let client = connect(&restarted, &[]);
    assert!(restarted.initialize(1).agent_capabilities.load_session);
    restarted.load_session("/tmp", &session.session_id, Vec::new()).await.unwrap();
    let updates = client.updates.lock().unwrap().clone();
    let text = |update: &SessionUpdate| match update {
        SessionUpdate::UserMessageChunk(chunk) | SessionUpdate::AgentMessageChunk(chunk) => {
            match &chunk.content {
                ContentBlock::Text(text) => text.text.clone(),
                other => panic!("{other:?}"),
            }
        }
        other => panic!("{other:?}"),
    };
    let user: Vec<String> = updates
        .iter()
        .filter(|u| matches!(u, SessionUpdate::UserMessageChunk(_)))
        .map(text)
        .collect();
    let agent: Vec<String> = updates
        .iter()
        .filter(|u| matches!(u, SessionUpdate::AgentMessageChunk(_)))
        .map(text)
        .collect();
    assert_eq!(user, ["Ping"]);
    assert_eq!(agent, ["Pong"]);
    // Replayed chunks carry the persisted message ids.
    assert!(updates.iter().all(|u| match u {
        SessionUpdate::UserMessageChunk(chunk) | SessionUpdate::AgentMessageChunk(chunk) =>
            chunk.message_id.is_some(),
        _ => true,
    }));

    // Another working directory, and sessions it did not create, are refused.
    let error =
        restarted.load_session("/elsewhere", &session.session_id, Vec::new()).await.unwrap_err();
    assert_eq!(error.code, -32602);
    assert_eq!(
        error.data,
        Some(json!({ "cwd": "must match the working directory used to create the session" }))
    );
    let error = restarted.load_session("/tmp", "unknown", Vec::new()).await.unwrap_err();
    assert_eq!(error.code, -32002);
    assert_eq!(error.data, Some(json!({ "uri": "unknown" })));
}

#[tokio::test]
async fn load_session_needs_the_capability() {
    let server = AgentServerAcp::compiled(deep_agent(Scripted::new([])));
    let error = server.load_session("/tmp", "x", Vec::new()).await.unwrap_err();
    assert_eq!(error, RequestError::method_not_found("session/load"));
}

fn modes() -> SessionModeState {
    let mode =
        |id: &str, name: &str| SessionMode { id: id.into(), name: name.into(), description: None };
    SessionModeState {
        current_mode_id: "ask".into(),
        available_modes: vec![mode("ask", "Ask"), mode("auto", "Auto")],
    }
}

fn models() -> Vec<ModelOption> {
    vec![
        ModelOption { value: "a:one".into(), name: "One".into(), description: None },
        ModelOption {
            value: "b:two".into(),
            name: "Two".into(),
            description: Some("second".into()),
        },
    ]
}

#[tokio::test]
async fn config_options_switch_modes_and_models() {
    let seen: Arc<Mutex<Vec<AgentSessionContext>>> = Arc::default();
    let record = Arc::clone(&seen);
    let factory = AgentSource::Factory(Arc::new(move |context: &AgentSessionContext| {
        record.lock().unwrap().push(context.clone());
        Ok(deep_agent(Scripted::new([])))
    }));
    let server = AgentServerAcp::new(factory, Some(modes()), Some(models()), false).unwrap();
    let session = server.new_session("/work", Vec::new()).await.unwrap();
    let wire = serde_json::to_value(&session).unwrap();
    assert_eq!(
        wire["modes"],
        json!({ "currentModeId": "ask", "availableModes": [
        { "id": "ask", "name": "Ask" }, { "id": "auto", "name": "Auto" } ] })
    );
    assert_eq!(
        wire["configOptions"],
        json!([
            { "id": "mode", "name": "Session Mode", "description": "Controls how the agent requests permission",
              "category": "mode", "type": "select", "currentValue": "ask",
              "options": [{ "value": "ask", "name": "Ask" }, { "value": "auto", "name": "Auto" }] },
            { "id": "model", "name": "Model", "description": "The LLM model to use for this session",
              "category": "model", "type": "select", "currentValue": "a:one",
              "options": [{ "value": "a:one", "name": "One", "description": "" },
                          { "value": "b:two", "name": "Two", "description": "second" }] },
        ])
    );
    let id = &session.session_id;
    let changed = server.set_config_option("model", id, &json!("b:two")).await.unwrap();
    assert_eq!(changed.config_options[1].current_value, "b:two");
    server.set_config_option("mode", id, &json!("auto")).await.unwrap();
    let contexts = seen.lock().unwrap().clone();
    assert_eq!(
        contexts.last().unwrap(),
        &AgentSessionContext {
            cwd: "/work".into(),
            mode: "auto".into(),
            model: Some("b:two".into())
        }
    );

    let error = server.set_config_option("model", id, &json!("c:three")).await.unwrap_err();
    assert_eq!((error.code, error.message.as_str()), (-32602, "Invalid model: c:three"));
    let error = server.set_config_option("mode", id, &json!("yolo")).await.unwrap_err();
    assert_eq!(error.message, "Invalid mode: yolo");
    let error = server.set_config_option("model", id, &json!(true)).await.unwrap_err();
    assert_eq!(error.message, "Config option 'model' expects a string value, got bool");
    let error = server.set_config_option("speed", id, &json!("x")).await.unwrap_err();
    assert_eq!(error.message, "Unknown config option: speed");
}

#[test]
fn modes_and_models_need_a_factory() {
    let agent = AgentSource::Compiled(deep_agent(Scripted::new([])));
    let error = AgentServerAcp::new(agent.clone(), Some(modes()), None, false).err().unwrap();
    assert_eq!(error, "modes can only be provided when agent is a factory");
    let error = AgentServerAcp::new(agent, None, Some(models()), false).err().unwrap();
    assert_eq!(error, "models can only be provided when agent is a factory");
}

fn interrupt(id: &str, value: Value) -> Interrupt {
    Interrupt {
        id: id.into(),
        node: "HumanInTheLoopMiddleware.after_model".into(),
        value,
        response_schema: None,
    }
}

#[tokio::test]
async fn approve_always_is_remembered_per_session() {
    let server = AgentServerAcp::compiled(deep_agent(Scripted::new([])));
    let client = connect(&server, &["approve_always"]);
    let session = server.new_session("/tmp", Vec::new()).await.unwrap();
    let id = &session.session_id;
    let ask = interrupt(
        "int_1",
        json!({ "action_requests": [{ "name": "execute", "args": { "command": "python -m pytest -q" } }] }),
    );
    let decisions = server.handle_interrupts(None, id, std::slice::from_ref(&ask)).await.unwrap();
    assert_eq!(decisions, [json!({ "type": "approve" })]);
    {
        let requests = client.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].0.title.as_deref(), Some("Execute: `python -m pytest -q`"));
        assert_eq!(
            requests[0].1.last().unwrap().name,
            "Always allow this exact command in this session"
        );
    }
    assert!(server.execute_always_allowed(id));
    // The same command is approved without asking; another one is not.
    let decisions = server.handle_interrupts(None, id, &[ask]).await.unwrap();
    assert_eq!(decisions, [json!({ "type": "approve" })]);
    assert_eq!(client.requests.lock().unwrap().len(), 1);
    let other = interrupt(
        "int_3",
        json!({ "action_requests": [{ "name": "execute", "args": { "command": "rm -rf /" } }] }),
    );
    server.handle_interrupts(None, id, &[other]).await.unwrap();
    assert_eq!(client.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn plans_are_reviewed_and_rejections_clear_them() {
    let server = AgentServerAcp::compiled(deep_agent(Scripted::new([])));
    let client = connect(&server, &["reject", "approve"]);
    let session = server.new_session("/tmp", Vec::new()).await.unwrap();
    let id = &session.session_id;
    let todos = json!({ "todos": [{ "content": "first", "status": "pending" }, { "content": "second", "status": "pending" }] });
    let plan =
        interrupt("int", json!({ "action_requests": [{ "name": "write_todos", "args": todos }] }));
    let decisions = server.handle_interrupts(None, id, std::slice::from_ref(&plan)).await.unwrap();
    assert_eq!(decisions[0]["type"], "reject");
    assert!(decisions[0]["feedback"].as_str().unwrap().starts_with("The user rejected the plan."));
    {
        let updates = client.updates.lock().unwrap();
        assert!(matches!(&updates[0], SessionUpdate::AgentMessageChunk(chunk)
            if chunk.content == ContentBlock::text("## Plan\n\n1. first\n2. second\n")));
        assert!(matches!(&updates[1], SessionUpdate::Plan(plan) if plan.entries.is_empty()));
        assert_eq!(client.requests.lock().unwrap()[0].0.title.as_deref(), Some("Review Plan"));
    }
    let decisions = server.handle_interrupts(None, id, std::slice::from_ref(&plan)).await.unwrap();
    assert_eq!(decisions, [json!({ "type": "approve" })]);
    // While the approved plan is unfinished, updates to it are approved without asking.
    server.handle_interrupts(None, id, &[plan]).await.unwrap();
    assert_eq!(client.requests.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn free_form_interrupts_are_refused() {
    let server = AgentServerAcp::compiled(deep_agent(Scripted::new([])));
    let _ = connect(&server, &[]);
    let session = server.new_session("/tmp", Vec::new()).await.unwrap();
    // Not a review request: nothing is asked.
    let decisions = server
        .handle_interrupts(None, &session.session_id, &[interrupt("i", json!({ "question": "?" }))])
        .await
        .unwrap();
    assert!(decisions.is_empty());
}

#[tokio::test]
async fn write_todos_calls_become_plan_updates() {
    let model = Scripted::new([
        calls(
            "write_todos",
            json!({ "todos": [{ "content": "step", "status": "in_progress" }, { "content": "odd", "status": "weird" }] }),
        ),
        AiMessage::new("ok"),
    ]);
    let agent = create_deep_agent(model).planning().checkpointer(saver()).build().unwrap();
    let server = AgentServerAcp::compiled(agent);
    let client = connect(&server, &[]);
    let session = server.new_session("/tmp", Vec::new()).await.unwrap();
    let response = server.prompt(&[ContentBlock::text("plan")], &session.session_id).await.unwrap();
    assert_eq!(response.stop_reason, StopReason::EndTurn);
    let updates = client.updates.lock().unwrap();
    let plans: Vec<Value> = updates
        .iter()
        .filter_map(|u| match u {
            SessionUpdate::Plan(plan) => Some(serde_json::to_value(plan).unwrap()),
            _ => None,
        })
        .collect();
    let expected = json!({ "entries": [
        { "content": "step", "priority": "medium", "status": "in_progress" },
        { "content": "odd", "priority": "medium", "status": "pending" },
    ] });
    assert!(!plans.is_empty());
    assert!(plans.iter().all(|plan| *plan == expected), "{plans:?}");
}

#[test]
fn frames_escape_non_ascii_like_json_dumps() {
    let text = deepagents_acp::jsonrpc::dumps(&json!({ "a": "é😀", "b": [1, 2] }));
    let expected = r#"{"a":""#.to_owned()
        + &["u00e9", "ud83d", "ude00"].map(|u| format!("{}{u}", '\\')).concat()
        + r#"","b":[1,2]}"#;
    assert_eq!(text, expected);
}
