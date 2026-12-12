//! Claude's text editor, memory, and bash tools, and searching state files.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::*;
use serde_json::{Value, json};

/// A shell that runs here: Python's default `/bin/bash` does not exist on
/// Windows, where `cmd.exe` is given instead.
fn host_shell() -> Shell {
    if cfg!(windows) {
        let program = std::env::var("ComSpec").unwrap();
        Shell::new().shell_command([program, "/Q".into(), "/D".into()])
    } else {
        Shell::new()
    }
}

/// A scripted model that reports a provider name.
struct Named {
    provider: &'static str,
    inner: Arc<FakeChatModel>,
}

#[async_trait]
impl ChatModel for Named {
    fn provider(&self) -> &str {
        self.provider
    }

    fn model_name(&self) -> &str {
        "named"
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(request).await
    }
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
}

/// One model turn per group of calls, then an answer.
fn turns(groups: Vec<Vec<ContentBlock>>) -> Arc<FakeChatModel> {
    let mut replies: Vec<Result<AiMessage>> = groups
        .into_iter()
        .map(|content| {
            Ok(AiMessage { content, stop_reason: Some(StopReason::ToolUse), ..Default::default() })
        })
        .collect();
    replies.push(Ok(AiMessage {
        content: vec![ContentBlock::text("done")],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    }));
    Arc::new(FakeChatModel::new(replies))
}

/// One model turn per call.
fn script(calls: Vec<ContentBlock>) -> Arc<FakeChatModel> {
    turns(calls.into_iter().map(|call| vec![call]).collect())
}

fn named(provider: &'static str, inner: &Arc<FakeChatModel>) -> Arc<Named> {
    Arc::new(Named { provider, inner: Arc::clone(inner) })
}

fn results(outcome: &AgentOutcome) -> BTreeMap<String, (String, bool)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), (t.content.clone(), t.is_error))),
            _ => None,
        })
        .collect()
}

fn limits() -> AgentLimits {
    AgentLimits { max_turns: 40, ..AgentLimits::default() }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lc-claude-{name}-{:016x}", fastrand::u64(..)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

const EDIT: &str = TEXT_EDITOR_TOOL_NAME;

#[tokio::test]
async fn state_text_editor_runs_every_command() {
    let model = script(vec![
        call(
            "create",
            EDIT,
            json!({"command": "create", "path": "/src/a.py", "file_text": "one\ntwo\nthree\n"}),
        ),
        call("view", EDIT, json!({"command": "view", "path": "src/a.py"})),
        call("range", EDIT, json!({"command": "view", "path": "/src/a.py", "view_range": [2, -1]})),
        call(
            "replace",
            EDIT,
            json!({"command": "str_replace", "path": "/src/a.py", "old_str": "two", "new_str": "TWO"}),
        ),
        call(
            "missing_text",
            EDIT,
            json!({"command": "str_replace", "path": "/src/a.py", "old_str": "four"}),
        ),
        call(
            "insert",
            EDIT,
            json!({"command": "insert", "path": "/src/a.py", "insert_line": 0, "insert_text": "zero"}),
        ),
        call(
            "bad_line",
            EDIT,
            json!({"command": "insert", "path": "/src/a.py", "insert_line": 9, "insert_text": "x"}),
        ),
        call(
            "dup",
            EDIT,
            json!({"command": "create", "path": "/src/b.py", "file_text": "x = 1\nx = 1\n"}),
        ),
        call(
            "twice",
            EDIT,
            json!({"command": "str_replace", "path": "/src/b.py", "old_str": "x = 1", "new_str": "y"}),
        ),
        call("dir", EDIT, json!({"command": "view", "path": "/"})),
        call(
            "rename",
            EDIT,
            json!({"command": "rename", "old_path": "/src/b.py", "new_path": "/lib/b.py"}),
        ),
        call(
            "rename_taken",
            EDIT,
            json!({"command": "rename", "old_path": "/src/a.py", "new_path": "/lib/b.py"}),
        ),
        call("delete", EDIT, json!({"command": "delete", "path": "/lib"})),
        call("gone", EDIT, json!({"command": "view", "path": "/lib/b.py"})),
        call("escape", EDIT, json!({"command": "view", "path": "/src/../../etc/passwd"})),
        call("unknown", EDIT, json!({"command": "undo_edit", "path": "/src/a.py"})),
    ]);
    let agent = create_agent(model)
        .middleware(StateClaudeTextEditor::new())
        .limits(limits())
        .build()
        .unwrap();
    let outcome = agent.run("edit").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let r = results(&outcome);
    let ok = |id: &str| {
        assert!(!r[id].1, "{id} failed: {}", r[id].0);
        r[id].0.clone()
    };
    let failed = |id: &str| {
        assert!(r[id].1, "{id} should fail: {}", r[id].0);
        r[id].0.clone()
    };
    assert_eq!(ok("create"), "File created successfully at: /src/a.py");
    assert_eq!(
        ok("view"),
        "Here's the content of /src/a.py with line numbers:\n     1\tone\n     2\ttwo\n     3\tthree"
    );
    assert_eq!(
        ok("range"),
        "Here's the content of /src/a.py with line numbers:\n     2\ttwo\n     3\tthree"
    );
    assert!(ok("replace").starts_with("The file /src/a.py has been edited."));
    assert!(ok("replace").contains("     2\tTWO"));
    assert!(failed("missing_text").contains("did not appear verbatim in /src/a.py"));
    assert!(ok("insert").contains("     1\tzero"));
    assert!(failed("bad_line").contains("[0, 4]"));
    assert!(failed("twice").contains("Multiple occurrences of old_str `x = 1` in lines: 1, 2"));
    let listing = ok("dir");
    assert!(listing.starts_with("Here're the files and directories up to 2 levels deep in /"));
    assert!(listing.contains("\t/src\n") && listing.contains("\t/src/a.py"), "{listing}");
    assert_eq!(ok("rename"), "Successfully renamed /src/b.py to /lib/b.py");
    assert!(failed("rename_taken").contains("already exists"));
    assert_eq!(ok("delete"), "Successfully deleted /lib");
    assert!(failed("gone").contains("does not exist"));
    assert!(failed("escape").contains("`..`"));
    assert!(failed("unknown").contains("undo_edit"));

    let files = StateClaudeTextEditor::files(&outcome.state).unwrap();
    assert_eq!(files.keys().collect::<Vec<_>>(), ["/src/a.py"]);
    let file = &files["/src/a.py"];
    assert_eq!(file.text(), "zero\none\nTWO\nthree\n");
    assert_eq!(file.content, ["zero", "one", "TWO", "three", ""]);
    assert!(file.created_at <= file.modified_at && file.created_at.ends_with("+00:00"));
}

#[tokio::test]
async fn state_files_of_parallel_calls_are_all_kept_and_prefixes_apply() {
    let model = turns(vec![
        vec![
            call(
                "a",
                EDIT,
                json!({"command": "create", "path": "/project/a.txt", "file_text": "a"}),
            ),
            call(
                "b",
                EDIT,
                json!({"command": "create", "path": "/project/b.txt", "file_text": "b"}),
            ),
            call(
                "out",
                EDIT,
                json!({"command": "create", "path": "/other/c.txt", "file_text": "c"}),
            ),
            call(
                "sibling",
                EDIT,
                json!({"command": "create", "path": "/project2/c.txt", "file_text": "c"}),
            ),
        ],
        vec![call(
            "big",
            EDIT,
            json!({"command": "create", "path": "/project/big.txt", "file_text": "x".repeat(20)}),
        )],
        vec![call("view", EDIT, json!({"command": "view", "path": "/project/a.txt"}))],
    ]);
    let editor = StateClaudeTextEditor::new()
        .allowed_path_prefixes(["/project"])
        .max_file_size(10)
        .max_characters(5);
    let agent = create_agent(model).middleware(editor).limits(limits()).build().unwrap();
    let outcome = agent.run("edit").await.unwrap();
    let r = results(&outcome);
    assert!(!r["a"].1 && !r["b"].1);
    assert!(r["out"].1 && r["out"].0.contains("outside the allowed paths"));
    assert!(r["sibling"].1);
    assert!(r["big"].1 && r["big"].0.contains("limit of 10 bytes"));
    assert!(r["view"].0.contains("truncated"), "{}", r["view"].0);
    let files = StateClaudeTextEditor::files(&outcome.state).unwrap();
    assert_eq!(files.keys().collect::<Vec<_>>(), ["/project/a.txt", "/project/b.txt"]);
}

#[tokio::test]
async fn anthropic_gets_native_tools_and_others_get_schemas() {
    let inner = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new("ok"))]));
    let agent = Agent::builder(named("anthropic", &inner))
        .middleware(StateClaudeTextEditor::new().max_characters(500))
        .middleware(StateClaudeMemory::new())
        .middleware(ClaudeBash::new(host_shell()))
        .middleware(StateFileSearch::new())
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    let request = &inner.requests()[0];
    let names: Vec<&str> = request.tools.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, ["glob_search", "grep_search"]);
    assert_eq!(
        request.provider_options["anthropic"],
        json!({"server_tools": [
            {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool", "max_characters": 500},
            {"type": "memory_20250818", "name": "memory"},
            {"type": "bash_20250124", "name": "bash"},
        ]})
    );
    assert!(request.messages[0].text().contains("MEMORY PROTOCOL"));

    let inner = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new("ok"))]));
    let agent = Agent::builder(named("openai", &inner))
        .middleware(StateClaudeTextEditor::new())
        .middleware(StateClaudeMemory::new().without_system_prompt())
        .middleware(ClaudeBash::new(host_shell()))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    let request = &inner.requests()[0];
    let mut names: Vec<&str> = request.tools.iter().map(|tool| tool.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["bash", "memory", "str_replace_based_edit_tool"]);
    let editor = request.tools.iter().find(|tool| tool.name == EDIT).unwrap();
    assert!(editor.parameters["properties"]["old_str"].is_object());
    assert!(request.provider_options.is_empty());
    assert!(!request.messages.iter().any(|m| m.text().contains("MEMORY PROTOCOL")));
}

#[tokio::test]
async fn state_memory_stays_in_its_directory_and_can_be_searched() {
    let mem = MEMORY_TOOL_NAME;
    let model = script(vec![
        call("empty", mem, json!({"command": "view", "path": "/memories"})),
        call(
            "create",
            mem,
            json!({"command": "create", "path": "/memories/notes.md", "file_text": "user likes tea\n"}),
        ),
        call(
            "create2",
            mem,
            json!({"command": "create", "path": "/memories/p/todo.md", "file_text": "- buy tea\n- call\n"}),
        ),
        call("outside", mem, json!({"command": "create", "path": "/notes.md", "file_text": "x"})),
        call("root", mem, json!({"command": "delete", "path": "/memories"})),
        call(
            "move_root",
            mem,
            json!({"command": "rename", "old_path": "/memories", "new_path": "/memories/x"}),
        ),
        call(
            "replace",
            mem,
            json!({"command": "str_replace", "path": "/memories/notes.md", "old_str": "tea", "new_str": "coffee"}),
        ),
        call("glob", "glob_search", json!({"pattern": "**/*.md", "path": "/memories"})),
        call("grep", "grep_search", json!({"pattern": "tea", "output_mode": "content"})),
        call(
            "count",
            "grep_search",
            json!({"pattern": "^-", "output_mode": "count", "include": "*.md"}),
        ),
        call("nothing", "grep_search", json!({"pattern": "zzz"})),
    ]);
    let agent = create_agent(model)
        .middleware(StateClaudeMemory::new())
        .middleware(StateFileSearch::new().state_key(MEMORY_FILES_KEY))
        .limits(limits())
        .build()
        .unwrap();
    let outcome = agent.run("remember").await.unwrap();
    let r = results(&outcome);
    assert_eq!(
        r["empty"],
        (
            "Here're the files and directories up to 2 levels deep in /memories, excluding hidden \
             items and node_modules:\n0B\t/memories"
                .into(),
            false
        )
    );
    assert!(r["outside"].1);
    assert!(r["root"].1 && r["root"].0.contains("Cannot delete"));
    assert!(r["move_root"].1);
    assert!(r["replace"].0.starts_with("The memory file has been edited."));
    let mut globbed: Vec<&str> = r["glob"].0.lines().collect();
    globbed.sort_unstable();
    assert_eq!(globbed, ["/memories/notes.md", "/memories/p/todo.md"]);
    assert_eq!(r["grep"].0, "/memories/p/todo.md:1:- buy tea");
    assert_eq!(r["count"].0, "/memories/p/todo.md:2");
    assert_eq!(r["nothing"].0, "No matches found.");
    let files = StateClaudeMemory::files(&outcome.state).unwrap();
    assert_eq!(files["/memories/notes.md"].text(), "user likes coffee\n");
}

#[tokio::test]
async fn filesystem_text_editor_is_confined_to_its_root() {
    let base = temp_dir("fs-editor");
    let root = base.join("root");
    std::fs::create_dir_all(base.join("outside")).unwrap();
    std::fs::write(base.join("outside/secret.txt"), "secret").unwrap();
    let model = script(vec![
        call(
            "create",
            EDIT,
            json!({"command": "create", "path": "/src/main.rs", "file_text": "fn main() {}\n"}),
        ),
        call(
            "replace",
            EDIT,
            json!({"command": "str_replace", "path": "/src/main.rs", "old_str": "{}", "new_str": "{ run(); }"}),
        ),
        call(
            "insert",
            EDIT,
            json!({"command": "insert", "path": "/src/main.rs", "insert_line": 1, "insert_text": "fn run() {}"}),
        ),
        call("view", EDIT, json!({"command": "view", "path": "/src/main.rs"})),
        call("dir", EDIT, json!({"command": "view", "path": "/"})),
        call("up", EDIT, json!({"command": "view", "path": "../outside/secret.txt"})),
        call("absolute", EDIT, json!({"command": "view", "path": "C:/Windows/win.ini"})),
        call("encoded", EDIT, json!({"command": "view", "path": "/%2e%2e/outside/secret.txt"})),
        call(
            "big",
            EDIT,
            json!({"command": "create", "path": "/big.txt", "file_text": "x".repeat(100)}),
        ),
        call(
            "rename",
            EDIT,
            json!({"command": "rename", "old_path": "/src", "new_path": "/lib/src"}),
        ),
        call(
            "into_file",
            EDIT,
            json!({"command": "create", "path": "/lib/src/main.rs/x", "file_text": "x"}),
        ),
        call("delete_root", EDIT, json!({"command": "delete", "path": "/"})),
    ]);
    let editor = FilesystemClaudeTextEditor::new(&root).unwrap().max_file_size(64);
    let agent = create_agent(model).middleware(editor).limits(limits()).build().unwrap();
    let outcome = agent.run("edit").await.unwrap();
    let r = results(&outcome);
    for id in ["create", "replace", "insert", "view", "dir", "rename"] {
        assert!(!r[id].1, "{id} failed: {}", r[id].0);
    }
    assert_eq!(
        r["view"].0,
        "Here's the content of /src/main.rs with line numbers:\n     1\tfn main() { run(); }\n     2\tfn run() {}"
    );
    assert!(r["dir"].0.contains("\t/src/main.rs"), "{}", r["dir"].0);
    for id in ["up", "absolute", "encoded", "big", "into_file", "delete_root"] {
        assert!(r[id].1, "{id} should fail: {}", r[id].0);
        assert!(!r[id].0.contains("secret\n") && !r[id].0.contains("[fonts]"));
    }
    assert_eq!(
        std::fs::read_to_string(root.join("lib/src/main.rs")).unwrap(),
        "fn main() { run(); }\nfn run() {}\n"
    );
    assert!(!root.join("big.txt").exists());
    assert!(!root.join("src").exists());
    assert_eq!(std::fs::read_to_string(base.join("outside/secret.txt")).unwrap(), "secret");
    let _ = std::fs::remove_dir_all(base);
}

#[tokio::test]
async fn filesystem_editor_does_not_follow_links_out_of_the_root() {
    let base = temp_dir("fs-links");
    let root = base.join("root");
    std::fs::create_dir_all(&root).unwrap();
    std::fs::create_dir_all(base.join("outside")).unwrap();
    std::fs::write(base.join("outside/secret.txt"), "secret").unwrap();
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(base.join("outside"), root.join("link"));
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_dir(base.join("outside"), root.join("link"));
    if linked.is_err() {
        // Creating links needs extra rights on Windows.
        let _ = std::fs::remove_dir_all(base);
        return;
    }
    let model = script(vec![
        call("read", EDIT, json!({"command": "view", "path": "/link/secret.txt"})),
        call(
            "write",
            EDIT,
            json!({"command": "create", "path": "/link/new.txt", "file_text": "x"}),
        ),
        call("dir", EDIT, json!({"command": "view", "path": "/link"})),
    ]);
    let editor = FilesystemClaudeTextEditor::new(&root).unwrap();
    let agent = create_agent(model).middleware(editor).limits(limits()).build().unwrap();
    let r = results(&agent.run("edit").await.unwrap());
    for id in ["read", "write", "dir"] {
        assert!(r[id].1, "{id} should fail: {}", r[id].0);
        assert!(r[id].0.contains("outside the allowed directory"), "{}", r[id].0);
    }
    assert!(!base.join("outside/new.txt").exists());
    let _ = std::fs::remove_dir_all(base);
}

#[tokio::test]
async fn filesystem_memory_outlasts_the_conversation() {
    let root = temp_dir("fs-memory");
    let mem = MEMORY_TOOL_NAME;
    let first = script(vec![
        call("empty", mem, json!({"command": "view", "path": "/memories"})),
        call(
            "create",
            mem,
            json!({"command": "create", "path": "/memories/facts.md", "file_text": "sky is blue\n"}),
        ),
        call(
            "escape",
            mem,
            json!({"command": "create", "path": "/memories/../x.md", "file_text": "x"}),
        ),
    ]);
    let agent = create_agent(first)
        .middleware(FilesystemClaudeMemory::new(&root).unwrap())
        .limits(limits())
        .build()
        .unwrap();
    let r = results(&agent.run("remember").await.unwrap());
    assert!(!r["empty"].1 && r["empty"].0.ends_with("0B\t/memories"), "{}", r["empty"].0);
    assert!(!r["create"].1);
    assert!(r["escape"].1);
    assert_eq!(std::fs::read_to_string(root.join("memories/facts.md")).unwrap(), "sky is blue\n");
    assert!(!root.join("x.md").exists());

    let second = script(vec![call("view", mem, json!({"command": "view", "path": "/memories"}))]);
    let agent = create_agent(second)
        .middleware(FilesystemClaudeMemory::new(&root).unwrap())
        .build()
        .unwrap();
    let r = results(&agent.run("recall").await.unwrap());
    assert!(r["view"].0.contains("12B\t/memories/facts.md"), "{}", r["view"].0);
    let _ = std::fs::remove_dir_all(root);
}

struct AllowAll;

#[async_trait]
impl ToolApprover for AllowAll {
    async fn review(&self, _: &ToolCall) -> Result<Approval> {
        Ok(Approval::Allow)
    }
}

#[tokio::test]
async fn bash_needs_approval_when_asked_and_keeps_its_session() {
    let dir = temp_dir("bash");
    let model = script(vec![call("denied", "bash", json!({"command": "echo made > made.txt"}))]);
    let agent = create_agent(model)
        .middleware(ClaudeBash::new(host_shell().working_dir(&dir).with_approval()))
        .build()
        .unwrap();
    let r = results(&agent.run("go").await.unwrap());
    assert!(r["denied"].1 && r["denied"].0.starts_with("denied"), "{}", r["denied"].0);
    assert!(!dir.join("made.txt").exists());

    let (set, show) = if cfg!(windows) {
        ("set LC_BASH=kept", "echo %LC_BASH%")
    } else {
        ("export LC_BASH=kept", "echo $LC_BASH")
    };
    let model = script(vec![
        call("set", "bash", json!({"command": set})),
        call("show", "bash", json!({"command": show})),
        call("restart", "bash", json!({"restart": true})),
    ]);
    let agent = create_agent(model)
        .middleware(ClaudeBash::new(host_shell().working_dir(&dir)))
        .approver(Arc::new(AllowAll))
        .limits(limits())
        .build()
        .unwrap();
    let r = results(&agent.run("go").await.unwrap());
    assert_eq!(r["show"], ("kept\n".into(), false));
    assert_eq!(r["restart"].0, "Shell session restarted.");
    let _ = std::fs::remove_dir_all(dir);
}

#[cfg(feature = "anthropic")]
#[tokio::test]
async fn chat_anthropic_sends_the_native_tool_types() {
    use langchain::anthropic::{ChatAnthropic, HttpConfig};
    use wiremock::matchers::path;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    let reply = |content: Value, stop: &str| {
        json!({
            "id": "msg", "model": "m", "role": "assistant", "type": "message",
            "content": content, "stop_reason": stop,
            "usage": {"input_tokens": 1, "output_tokens": 1}
        })
    };
    Mock::given(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(reply(
            json!([{"type": "tool_use", "id": "t1", "name": "memory",
                    "input": {"command": "create", "path": "/memories/a.md", "file_text": "hi"}}]),
            "tool_use",
        )))
        .up_to_n_times(1)
        .mount(&server)
        .await;
    Mock::given(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(reply(json!([{"type": "text", "text": "saved"}]), "end_turn")),
        )
        .mount(&server)
        .await;
    let model =
        ChatAnthropic::with_config("m", &"k".into(), HttpConfig::new(server.uri())).unwrap();
    let agent = create_agent(Arc::new(model))
        .middleware(StateClaudeMemory::new())
        .middleware(StateClaudeTextEditor::new())
        .build()
        .unwrap();
    let outcome = agent.run("remember").await.unwrap();
    assert_eq!(outcome.text(), "saved");
    assert_eq!(StateClaudeMemory::files(&outcome.state).unwrap()["/memories/a.md"].text(), "hi");

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    let body: Value = requests[1].body_json().unwrap();
    assert_eq!(
        body["tools"],
        json!([
            {"type": "memory_20250818", "name": "memory"},
            {"type": "text_editor_20250728", "name": "str_replace_based_edit_tool"}
        ])
    );
    // As in Python, the prompt is added as a block of the system message.
    let system = body["system"].as_array().unwrap();
    assert!(system.iter().any(|block| block["text"].as_str().unwrap().contains("MEMORY PROTOCOL")));
    let result = &body["messages"][2]["content"][0];
    assert_eq!(result["type"], "tool_result");
    assert_eq!(result["content"], "File created successfully at: /memories/a.md");
}
