//! The JavaScript interpreter, ported from Python's `langchain_quickjs`
//! tests (`test_end_to_end_async.py`, `test_fs.py`,
//! `test_snapshot_persistence.py`).

#![allow(clippy::unwrap_used)]

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::*;
use deepagents::backends::{Backend, FilesystemBackend, StateBackend};
use deepagents::code_interpreter::{
    CodeInterpreter, PersistenceMode, SLOT_ID_KEY, SNAPSHOT_HMAC_KEY, SNAPSHOT_PAYLOAD_KEY,
};
use deepagents::*;
use langchain::Message;
use langchain::tools::FnTool;
use langgraph::RunConfig;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Label {
    value: String,
}

#[derive(Deserialize, JsonSchema)]
struct Nothing {}

fn evals(codes: &[&str], last: &str) -> Vec<langchain::Result<langchain::AiMessage>> {
    let mut script: Vec<_> =
        codes.iter().map(|code| calls(&[("eval", json!({ "code": code }))])).collect();
    script.push(says(last));
    script
}

/// The `eval` results of a run, Python's `results`: a `<result>` holding
/// JSON is parsed, anything else is kept as text.
fn eval_results(messages: &[Message]) -> Vec<Value> {
    let unescape = |text: &str| {
        text.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&amp;", "&")
    };
    messages
        .iter()
        .filter_map(|message| match message {
            Message::Tool(result) if result.name == "eval" => Some(result.content.clone()),
            _ => None,
        })
        .map(|content| {
            content
                .strip_prefix("<result>")
                .and_then(|rest| rest.strip_suffix("</result>"))
                .map(|inner| {
                    let inner = unescape(inner);
                    serde_json::from_str(&inner).unwrap_or(Value::String(inner))
                })
                .unwrap_or(Value::String(content))
        })
        .collect()
}

async fn run(interpreter: CodeInterpreter, builder: DeepAgentBuilder) -> Vec<Value> {
    let agent = builder.middleware(interpreter).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    eval_results(outcome.messages())
}

fn agent(codes: &[&str]) -> DeepAgentBuilder {
    create_deep_agent(fake(evals(codes, "done")))
}

#[tokio::test]
async fn an_expression_is_the_result() {
    let found = run(CodeInterpreter::new(), agent(&["6 * 7"])).await;
    assert_eq!(found, [json!(42)]);
}

#[tokio::test]
async fn console_output_comes_before_the_result() {
    let code = "console.log('a', 1); console.error('b'); 'x'";
    let model = fake(evals(&[code], "done"));
    let agent = create_deep_agent(model).middleware(CodeInterpreter::new()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let found = results(outcome.messages());
    assert_eq!(found, ["<stdout>\na 1\nb\n</stdout>\n<result>x</result>"]);
}

#[tokio::test]
async fn names_last_across_calls_in_thread_mode_only() {
    let codes = ["var kept = 5; 'set'", "typeof kept === 'undefined' ? 'gone' : kept"];
    for (mode, expected) in
        [(PersistenceMode::Thread, json!(5)), (PersistenceMode::Call, json!("gone"))]
    {
        let interpreter = CodeInterpreter::new().with_mode(mode);
        let found = run(interpreter, agent(&codes)).await;
        assert_eq!(found, [json!("set"), expected], "{mode:?}");
    }
}

#[tokio::test]
async fn tools_are_called_from_code() {
    let ids = || {
        FnTool::new("list_user_ids", "Return user ids.", |_: Nothing| async {
            Ok(json!(["user_1", "user_2", "user_3"]).to_string())
        })
        .unwrap()
    };
    let label = || {
        FnTool::new("sync_label", "Label a value.", |args: Label| async move {
            Ok(format!("sync:{}", args.value))
        })
        .unwrap()
    };
    let code = "const ids = JSON.parse(await tools.listUserIds({}));\n\
                const l = await tools.syncLabel({value: 'left'});\n\
                ids.join(',') + '|' + l";
    let interpreter =
        CodeInterpreter::new().with_ptc_names(["list_user_ids", "sync_label"]).unwrap();
    let found = run(interpreter, agent(&[code]).tool(ids()).tool(label())).await;
    assert_eq!(found, [json!("user_1,user_2,user_3|sync:left")]);
}

#[tokio::test]
async fn the_call_budget_ends_the_eval() {
    let label = FnTool::new("sync_label", "Label a value.", |args: Label| async move {
        Ok(format!("sync:{}", args.value))
    })
    .unwrap();
    let code = "await tools.syncLabel({value: 'a'});\nawait tools.syncLabel({value: 'b'});\n'done'";
    let interpreter = CodeInterpreter::new()
        .with_ptc_names(["sync_label"])
        .unwrap()
        .with_max_ptc_calls(Some(1))
        .unwrap();
    let found = run(interpreter, agent(&[code]).tool(label)).await;
    let text = found[0].as_str().unwrap();
    assert!(text.contains("<error type=\"PTCCallBudgetExceeded\">"), "{text}");
    assert!(text.contains("limit=1"), "{text}");
}

#[tokio::test]
async fn an_endless_loop_times_out() {
    let interpreter = CodeInterpreter::new().with_timeout(Some(Duration::from_secs(1))).unwrap();
    let found = run(interpreter, agent(&["while (true) {}"])).await;
    let text = found[0].as_str().unwrap();
    assert!(text.contains("<error type=\"Timeout\">"), "{text}");
}

#[tokio::test]
async fn a_thrown_error_is_reported() {
    let code = "throw new TypeError('bad')";
    let found = run(CodeInterpreter::new(), agent(&[code])).await;
    let text = found[0].as_str().unwrap();
    assert!(text.starts_with("<error type=\"TypeError\">bad"), "{text}");
}

// test_snapshot_persistence.py

const COUNTER: &str = "const counter = (() => { let n = 0; return () => ++n; })(); counter()";

/// A run on a saved state, as another process would load the thread: the
/// state is written to the channels of a new thread (private keys too, which
/// no input sets, as Python's `REPLState` keys are private), and the state
/// the run saves comes back, as Python's `get_state(config).values`.
async fn run_on(
    interpreter: CodeInterpreter,
    codes: &[&str],
    state: &serde_json::Map<String, Value>,
) -> (Vec<Value>, serde_json::Map<String, Value>) {
    let agent = agent(codes)
        .middleware(interpreter)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    if !state.is_empty() {
        let update = langchain::agents::AgentUpdate {
            replace_data: state.clone().into_iter().collect(),
            ..Default::default()
        };
        agent.graph().update_state(&config, update, Some("model")).await.unwrap();
    }
    let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
    let saved = agent.graph().get_state(&config).await.unwrap().unwrap();
    let data = saved.state.data.into_iter().collect();
    (eval_results(outcome.messages()), data)
}

/// The saved state of a thread, without its slot: no process has its
/// context. The snapshot is written as a channel write is, an anchor
/// record (Python's `("snap", payload)`); a bare snapshot is skipped, as
/// Python's `coerce_record` skips bytes.
fn saved(data: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut state = data.clone();
    state.retain(|key, _| key.starts_with("_quickjs_snapshot"));
    if let Some(payload) = state.get_mut(SNAPSHOT_PAYLOAD_KEY)
        && payload.is_string()
    {
        *payload = json!(["snap", payload.clone()]);
    }
    state
}

#[tokio::test]
async fn a_thread_is_restored_in_a_process_without_its_context() {
    let (found, data) = run_on(CodeInterpreter::new(), &[COUNTER], &Default::default()).await;
    assert_eq!(found, [json!(1)]);
    assert!(data[SNAPSHOT_PAYLOAD_KEY].is_string(), "{data:?}");
    assert!(data[SLOT_ID_KEY].is_string());

    let (found, data) =
        run_on(CodeInterpreter::new(), &["counter()", "counter()"], &saved(&data)).await;
    assert_eq!(found, [json!(2), json!(3)]);
    let (found, _) = run_on(CodeInterpreter::new(), &["counter()"], &saved(&data)).await;
    assert_eq!(found, [json!(4)]);
}

#[tokio::test]
async fn other_modes_save_nothing() {
    for mode in [PersistenceMode::Turn, PersistenceMode::Call] {
        let interpreter = CodeInterpreter::new().with_mode(mode);
        let (_, data) = run_on(interpreter, &[COUNTER], &Default::default()).await;
        assert!(data.get(SNAPSHOT_PAYLOAD_KEY).is_none_or(Value::is_null), "{mode:?}");
    }
}

#[tokio::test]
async fn a_snapshot_over_the_limit_is_dropped() {
    let interpreter = CodeInterpreter::new().with_max_snapshot_bytes(Some(1)).unwrap();
    let (found, data) = run_on(interpreter, &[COUNTER], &Default::default()).await;
    assert_eq!(found, [json!(1)]);
    assert!(data.get(SNAPSHOT_PAYLOAD_KEY).is_none_or(Value::is_null), "{data:?}");
    assert!(CodeInterpreter::new().with_max_snapshot_bytes(Some(0)).is_err());
    assert!(CodeInterpreter::new().with_snapshot_signing_key("").is_err());
}

#[tokio::test]
async fn a_bad_snapshot_is_cleared_and_the_code_does_not_run() {
    let mut state = serde_json::Map::new();
    state.insert(SNAPSHOT_PAYLOAD_KEY.into(), json!(["snap", "UUZHUwEAAAA="]));
    let (found, data) =
        run_on(CodeInterpreter::new(), &["globalThis.ran = 1", "typeof ran"], &state).await;
    assert_eq!(
        found,
        [
            json!(
                "<error type=\"_SnapshotRestoreError\">Failed to restore JavaScript state; saved \
                 state was cleared. The requested code was not executed.</error>"
            ),
            json!("undefined"),
        ]
    );
    // The fresh context of the second call is what the turn saves.
    let (found, _) = run_on(CodeInterpreter::new(), &["typeof ran"], &saved(&data)).await;
    assert_eq!(found, [json!("undefined")]);
}

#[tokio::test]
async fn signed_snapshots_are_restored_only_with_their_signature() {
    let signed = || CodeInterpreter::new().with_snapshot_signing_key("secret").unwrap();
    let (_, data) = run_on(signed(), &[COUNTER], &Default::default()).await;
    assert!(data[SNAPSHOT_HMAC_KEY].is_string(), "{data:?}");
    // The signature binds the slot, so the slot comes along.
    let mut state = saved(&data);
    state.insert(SLOT_ID_KEY.into(), data[SLOT_ID_KEY].clone());
    let (found, _) = run_on(signed(), &["counter()"], &state).await;
    assert_eq!(found, [json!(2)]);
    // Under another slot the signature does not hold: the state is cleared.
    let mut moved = state.clone();
    moved.insert(SLOT_ID_KEY.into(), json!("qjs_elsewhere"));
    let (found, data) = run_on(signed(), &["typeof counter"], &moved).await;
    assert_eq!(found, [json!("undefined")]);
    assert_ne!(data[SNAPSHOT_HMAC_KEY], state[SNAPSHOT_HMAC_KEY]);
    // Nor with another key.
    let resign = CodeInterpreter::new().with_snapshot_signing_key("other").unwrap();
    let (found, _) = run_on(resign, &["typeof counter"], &state).await;
    assert_eq!(found, [json!("undefined")]);
}

// test_fs.py

const CODE_OF: &str = "const codeOf = (f) => f().then(() => 'ok', (e) => e.code);\n";

#[tokio::test]
async fn writes_lists_and_deletes_files_in_agent_state() {
    let code = r#"const out = {};
    await fs.writeFile("/docs/a.md", "hello\nworld");
    await fs.writeFile("/docs/b.txt", "plain");
    await fs.writeFile("/w/new.txt", "made");
    out.readBack = await fs.readFile("/w/new.txt");
    out.listed = (await fs.readdir("/docs")).sort();
    out.exists = await fs.access("/docs/a.md").then(() => true, () => false);
    out.root = await fs.access("/").then(() => true, () => false);
    out.mode = await fs.access("/docs/a.md", fs.constants.R_OK).then(
      () => [fs.constants.F_OK, fs.promises.constants.W_OK],
    );
    await fs.rm("/docs/b.txt");
    out.deleted = await fs.access("/docs/b.txt").then(() => "kept", (e) => e.code);
    JSON.stringify(out)"#;
    let backend: Arc<dyn Backend> = Arc::new(StateBackend);
    let model = fake(evals(&[code], "done"));
    let agent = create_deep_agent(model)
        .backend(Arc::clone(&backend))
        .middleware(CodeInterpreter::new().with_fs(backend))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let found = eval_results(outcome.messages());
    let expected = json!({
        "readBack": "made",
        "listed": ["a.md", "b.txt"],
        "exists": true,
        "root": true,
        "mode": [0, 2],
        "deleted": "ENOENT",
    });
    assert_eq!(found, [expected]);
    let files = &outcome.state.data["files"];
    assert_eq!(files["/w/new.txt"]["content"], json!("made"));
    assert!(files.get("/docs/b.txt").is_none());
}

#[tokio::test]
async fn failures_are_node_errors() {
    let dir = TempDir::new();
    std::fs::create_dir(dir.0.join("docs")).unwrap();
    std::fs::write(dir.0.join("docs/a.md"), "hello").unwrap();
    std::fs::write(dir.0.join("latin1.txt"), [b'c', b'a', b'f', 0xe9]).unwrap();
    let code = format!(
        "{CODE_OF}{}",
        r#"JSON.stringify({
      missing: await codeOf(() => fs.readFile("/missing.txt")),
      readDirectory: await codeOf(() => fs.readFile("/docs")),
      underAFile: await codeOf(() => fs.readFile("/docs/a.md/x")),
      trailingSlash: await codeOf(() => fs.readFile("/docs/a.md/")),
      notUtf8: await codeOf(() => fs.readFile("/latin1.txt")),
      listFile: await codeOf(() => fs.readdir("/docs/a.md")),
      listMissing: await codeOf(() => fs.readdir("/nope/deeper")),
      accessUnderFile: await codeOf(() => fs.access("/docs/a.md/x")),
      accessFileAsDirectory: await codeOf(() => fs.access("/docs/a.md/")),
      writeDirectory: await codeOf(() => fs.writeFile("/docs", "x")),
      writeDirectoryPath: await codeOf(() => fs.writeFile("/new/", "x")),
      rmMissing: await codeOf(() => fs.rm("/missing.txt")),
      rmMissingForced: await codeOf(() => fs.rm("/missing.txt", { force: true })),
      rmDirectory: await codeOf(() => fs.rm("/docs")),
      rmDirectoryRecursive: await codeOf(() => fs.rm("/docs", { recursive: true })),
    })"#
    );
    let backend: Arc<dyn Backend> = Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let found =
        run(CodeInterpreter::new().with_fs(Arc::clone(&backend)), agent(&[&code]).backend(backend))
            .await;
    assert_eq!(
        found[0],
        json!({
            "missing": "ENOENT",
            "readDirectory": "EISDIR",
            "underAFile": "ENOENT",
            "trailingSlash": "ENOTDIR",
            "notUtf8": "ERR_ENCODING_INVALID_ENCODED_DATA",
            "listFile": "ENOTDIR",
            "listMissing": "ENOENT",
            "accessUnderFile": "ENOENT",
            "accessFileAsDirectory": "ENOTDIR",
            "writeDirectory": "EISDIR",
            "writeDirectoryPath": "EISDIR",
            "rmMissing": "ENOENT",
            "rmMissingForced": "ok",
            "rmDirectory": "ERR_FS_EISDIR",
            "rmDirectoryRecursive": "ok",
        })
    );
    assert_eq!(std::fs::read(dir.0.join("latin1.txt")).unwrap(), [b'c', b'a', b'f', 0xe9]);
    assert!(!dir.0.join("docs").exists());
    assert!(!dir.0.join("new").exists());
}

/// Python's `call_subagent_task_tool` events: `start`, then `complete` (or
/// `error`), keyed by a dispatch id derived from the eval's call id.
#[tokio::test]
async fn task_emits_subagent_lifecycle_events() {
    use futures::StreamExt;
    use langgraph::{EventKind, Input, StreamItem, StreamMode};
    let worker = fake(vec![says("found it")]);
    let code = r#"await task({description: "Find  the\nbug", subagentType: "worker", label: " bug hunt "})"#;
    let agent = agent(&[code])
        .subagent(SubAgent::new("worker", "Works.", "Work.").with_model(worker))
        .middleware(CodeInterpreter::new())
        .build()
        .unwrap();
    let input = Input::New(langchain::agents::Agent::new_run(vec![Message::human("go")]));
    let mut stream = agent.stream(input, &RunConfig::default(), &[StreamMode::Custom]);
    let mut events = Vec::new();
    while let Some(item) = stream.next().await {
        if let StreamItem::Event(event) = item.unwrap()
            && let EventKind::Custom(value) = event.kind
            && value["type"] == "subagent"
        {
            events.push(value);
        }
    }
    assert_eq!(events.len(), 2, "{events:?}");
    let id = events[0]["id"].as_str().unwrap().to_owned();
    assert!(id.starts_with("ptc_task_") && id.len() == "ptc_task_".len() + 32, "{id}");
    assert_eq!(
        events[0],
        json!({
            "type": "subagent", "phase": "start", "id": id, "subagent_type": "worker",
            "label": "bug hunt", "description": "Find  the\nbug", "eval_id": "c0",
        })
    );
    assert_eq!(events[1]["phase"], "complete");
    assert_eq!(events[1]["id"], json!(id));
    assert_eq!(events[1]["eval_id"], "c0");
    assert!(events[1]["duration_ms"].is_u64());
}
