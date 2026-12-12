//! The `FileSearch` and `Shell` middleware, driven by a scripted model.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{FileSearch, Shell};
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

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
}

/// One model turn per call, so that they run in order, then an answer.
fn script(calls: Vec<ContentBlock>) -> Arc<FakeChatModel> {
    let mut replies: Vec<Result<AiMessage>> = calls
        .into_iter()
        .map(|call| {
            Ok(AiMessage {
                content: vec![call],
                stop_reason: Some(StopReason::ToolUse),
                ..Default::default()
            })
        })
        .collect();
    replies.push(Ok(AiMessage {
        content: vec![ContentBlock::text("done")],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    }));
    Arc::new(FakeChatModel::new(replies))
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
    AgentLimits { max_turns: 20, ..AgentLimits::default() }
}

/// A fresh directory with `root/` to search and `outside/` next to it.
fn fixture(name: &str) -> (PathBuf, PathBuf) {
    let base = std::env::temp_dir().join(format!("lc-{name}-{:016x}", fastrand::u64(..)));
    let root = base.join("root");
    std::fs::create_dir_all(root.join("src/deep")).unwrap();
    std::fs::create_dir_all(base.join("outside")).unwrap();
    std::fs::write(root.join("a.rs"), "fn main() {}\n").unwrap();
    std::fs::write(root.join("src/b.rs"), "// needle one\nlet x = 1;\n// needle two\n").unwrap();
    std::fs::write(root.join("src/deep/c.txt"), "a needle here\n").unwrap();
    std::fs::write(root.join("big.txt"), format!("needle\n{}", "x".repeat(4096))).unwrap();
    std::fs::write(root.join("blob.bin"), b"\0\0needle\n").unwrap();
    std::fs::write(base.join("outside/secret.txt"), "needle secret\n").unwrap();
    (base, root)
}

#[tokio::test]
async fn file_search_finds_files_and_stays_inside_the_root() {
    let (base, root) = fixture("search");
    let model = script(vec![
        call("glob", "glob_search", json!({"pattern": "**/*.rs"})),
        call("glob_sub", "glob_search", json!({"pattern": "*.txt", "path": "/src/deep"})),
        call("grep", "grep_search", json!({"pattern": "needle"})),
        call("content", "grep_search", json!({"pattern": "needle \\w+", "output_mode": "content"})),
        call("count", "grep_search", json!({"pattern": "needle", "output_mode": "count"})),
        call("include", "grep_search", json!({"pattern": "needle", "include": "*.{txt,md}"})),
        call("escape", "grep_search", json!({"pattern": "needle", "path": "../outside"})),
        call("escape2", "glob_search", json!({"pattern": "*", "path": "/src/../../outside"})),
        call("bad_regex", "grep_search", json!({"pattern": "(unclosed"})),
        call("missing", "glob_search", json!({"pattern": "*", "path": "/nope"})),
    ]);
    let search = FileSearch::new(&root).unwrap().max_file_size(1024);
    let agent = create_agent(model).middleware(search).limits(limits()).build().unwrap();
    let outcome = agent.run("search").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let results = results(&outcome);
    let text = |id: &str| results[id].0.clone();

    let mut globbed: Vec<String> = text("glob").lines().map(str::to_owned).collect();
    globbed.sort();
    assert_eq!(globbed, ["/a.rs", "/src/b.rs"]);
    assert_eq!(text("glob_sub"), "/src/deep/c.txt");
    // Not the large file, the binary file, or anything outside.
    assert_eq!(text("grep"), "/src/b.rs\n/src/deep/c.txt");
    assert_eq!(
        text("content"),
        "/src/b.rs:1:// needle one\n/src/b.rs:3:// needle two\n/src/deep/c.txt:1:a needle here"
    );
    assert_eq!(text("count"), "/src/b.rs:2\n/src/deep/c.txt:1");
    assert_eq!(text("include"), "/src/deep/c.txt");
    for id in ["escape", "escape2", "bad_regex", "missing"] {
        assert!(results[id].1, "{id} should fail: {}", results[id].0);
        assert!(!results[id].0.contains("secret"));
    }
    assert!(text("escape").contains("leaves the search root"));
    std::fs::remove_dir_all(base).unwrap();
}

#[tokio::test]
async fn file_search_caps_results() {
    let (base, root) = fixture("cap");
    let model = script(vec![call("glob", "glob_search", json!({"pattern": "**/*"}))]);
    let search = FileSearch::new(&root).unwrap().max_results(2);
    let agent = create_agent(model).middleware(search).build().unwrap();
    let outcome = agent.run("search").await.unwrap();
    let results = results(&outcome);
    let lines: Vec<&str> = results["glob"].0.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[2].contains("more results"));
    std::fs::remove_dir_all(base).unwrap();
}

#[tokio::test]
async fn file_search_does_not_follow_links_out_of_the_root() {
    let (base, root) = fixture("links");
    let target = base.join("outside/secret.txt");
    #[cfg(unix)]
    let linked = std::os::unix::fs::symlink(&target, root.join("link.txt"));
    #[cfg(windows)]
    let linked = std::os::windows::fs::symlink_file(&target, root.join("link.txt"));
    if linked.is_err() {
        // Creating links needs extra rights on Windows.
        std::fs::remove_dir_all(base).unwrap();
        return;
    }
    let model = script(vec![
        call("grep", "grep_search", json!({"pattern": "secret"})),
        call("glob", "glob_search", json!({"pattern": "link*"})),
    ]);
    let agent = create_agent(model).middleware(FileSearch::new(&root).unwrap()).build().unwrap();
    let results = results(&agent.run("search").await.unwrap());
    assert_eq!(results["grep"].0, "No matches found.");
    assert_eq!(results["glob"].0, "No files found.");
    std::fs::remove_dir_all(base).unwrap();
}

#[test]
fn file_search_needs_an_existing_directory() {
    assert!(FileSearch::new(std::env::temp_dir().join("lc-does-not-exist-0451")).is_err());
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lc-{name}-{:016x}", fastrand::u64(..)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn shell_commands_need_approval_only_when_asked() {
    let dir = temp_dir("shell-approval");
    let model = script(vec![call("1", "shell", json!({"command": "echo made > made.txt"}))]);
    let shell = host_shell().working_dir(&dir).with_approval();
    let agent = create_agent(model).middleware(shell).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let results = results(&outcome);
    assert!(results["1"].1);
    assert!(results["1"].0.starts_with("denied"), "{}", results["1"].0);
    assert!(!dir.join("made.txt").exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn shell_commands_run_without_approval_by_default_like_python() {
    let dir = temp_dir("shell-free");
    let model = script(vec![call("1", "shell", json!({"command": "echo made > made.txt"}))]);
    let shell = host_shell().working_dir(&dir);
    let agent = create_agent(model).middleware(shell).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let results = results(&outcome);
    assert!(!results["1"].1, "{}", results["1"].0);
    assert!(dir.join("made.txt").exists());
    let _ = std::fs::remove_dir_all(dir);
}

struct AllowAll;

#[async_trait]
impl ToolApprover for AllowAll {
    async fn review(&self, _: &ToolCall) -> Result<Approval> {
        Ok(Approval::Allow)
    }
}

#[tokio::test]
async fn shell_session_persists_restarts_and_times_out() {
    let dir = temp_dir("shell-session");
    let (set, show) = if cfg!(windows) {
        ("set LC_VALUE=kept", "echo %LC_VALUE%")
    } else {
        ("export LC_VALUE=kept", "echo ${LC_VALUE:-gone}")
    };
    let slow = if cfg!(windows) { "ping -n 6 127.0.0.1 > nul" } else { "sleep 5" };
    let model = script(vec![
        call("echo", "shell", json!({"command": "echo hello"})),
        call("set", "shell", json!({"command": set})),
        call("show", "shell", json!({"command": show})),
        call("restart", "shell", json!({"restart": true})),
        call("after", "shell", json!({"command": show})),
        call("fail", "shell", json!({"command": "exit_code_test_no_such_program"})),
        call("slow", "shell", json!({"command": slow})),
        call("recovered", "shell", json!({"command": "echo back"})),
        call("nothing", "shell", json!({})),
    ]);
    // As in Python, the shell gets no `PATH` unless given one.
    let path = std::env::var("PATH").unwrap();
    let shell =
        host_shell().working_dir(&dir).timeout(std::time::Duration::from_secs(2)).env("PATH", path);
    let agent = create_agent(model)
        .middleware(shell)
        .approver(Arc::new(AllowAll))
        .limits(limits())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let results = results(&outcome);
    // Python's formats: output as printed, `Exit code: N`, a timeout message.
    assert_eq!(results["echo"], ("hello\n".into(), false));
    assert_eq!(results["show"].0, "kept\n");
    assert_eq!(results["restart"].0, "Shell session restarted.");
    assert_ne!(results["after"].0, "kept\n");
    assert!(results["fail"].1);
    assert!(results["fail"].0.contains("\n\nExit code: "), "{}", results["fail"].0);
    assert!(results["fail"].0.contains("[stderr]"), "{}", results["fail"].0);
    assert!(results["slow"].1);
    assert_eq!(results["slow"].0, "Error: Command timed out after 2.0 seconds.");
    assert_eq!(results["recovered"], ("back\n".into(), false));
    assert!(results["nothing"].1);
    // Windows may still hold the directory for a moment after the shell ends.
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn shell_without_approval_caps_output_and_filters_commands() {
    let dir = temp_dir("shell-cap");
    let model = script(vec![
        call("long", "shell", json!({"command": "echo 0123456789012345678901234567890123456789"})),
        call("blocked", "shell", json!({"command": "echo hi && whoami"})),
    ]);
    let shell = host_shell()
        .working_dir(&dir)
        .without_approval()
        .max_output_bytes(10)
        .allowed_commands(["echo"]);
    let agent = create_agent(model).middleware(shell).build().unwrap();
    let results = results(&agent.run("go").await.unwrap());
    // As in Python, a line past the byte limit is dropped whole.
    assert_eq!(results["long"].0, "<no output>\n\n... Output truncated at 10 bytes (observed 41).");
    assert!(results["blocked"].1);
    assert!(results["blocked"].0.contains("`whoami` is not an allowed command"));
    let _ = std::fs::remove_dir_all(dir);
}
