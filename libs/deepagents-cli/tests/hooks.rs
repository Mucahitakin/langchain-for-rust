//! Hooks v2: configuration, trust, the runner, the reducer, client events
//! and the agent middleware. Expected values come from Python's
//! `deepagents_code.hooks`.

#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use deepagents_cli::hooks::config::{
    HooksSource, SourcedGroup, compute_snapshot_id, is_legacy_hooks_document, parse_hooks_document,
};
use deepagents_cli::hooks::engine::{HooksSnapshot, NoticeSeverity, safe_component};
use deepagents_cli::hooks::middleware::append_tool_text;
use deepagents_cli::hooks::models::{
    DomainEvent, HookContext, HookEvent, HookInvocation, NotificationKind, SessionEndCause,
    SessionStartCause, ToolCallData,
};
use deepagents_cli::hooks::reducer::reduce_hook_results;
use deepagents_cli::hooks::runner::{HandlerResult, format_g, is_secret_env};
use deepagents_cli::hooks::trust::{
    TrustCheck, WorkspaceTrust, check_project_hooks_trust, default_store_path,
    is_project_hooks_trusted, trust_project_hooks,
};
use deepagents_cli::hooks::wire::validate_wire_output;
use deepagents_cli::hooks::{HookSessionIdentity, HooksManager, HooksMiddleware};
use langchain::agents::{Agent, ToolOutput};
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::{AiMessage, ContentBlock, Message, StopReason, ToolCall};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir()
            .join(format!("dcode-hooks-{name}-{}", uuid::Uuid::now_v7().simple()));
        std::fs::create_dir_all(&path).unwrap();
        Self(dunce::canonicalize(&path).unwrap())
    }

    /// A project (with `.git`) and a profile directory.
    fn project(&self) -> (PathBuf, PathBuf) {
        let project = self.0.join("proj");
        std::fs::create_dir_all(project.join(".git")).unwrap();
        std::fs::create_dir_all(project.join(".deepagents")).unwrap();
        let profile = self.0.join("profile");
        std::fs::create_dir_all(&profile).unwrap();
        (project, profile)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(windows)]
fn echo(text: &str) -> String {
    format!("echo {text}")
}
#[cfg(not(windows))]
fn echo(text: &str) -> String {
    format!("printf '%s\\n' '{text}'")
}
#[cfg(windows)]
fn fail(code: i32, stderr: &str) -> String {
    format!("echo {stderr} 1>&2 & exit /b {code}")
}
#[cfg(not(windows))]
fn fail(code: i32, stderr: &str) -> String {
    format!("echo {stderr} >&2; exit {code}")
}
#[cfg(windows)]
fn capture(path: &Path) -> String {
    format!("findstr \"^\" > \"{}\"", path.display())
}
#[cfg(not(windows))]
fn capture(path: &Path) -> String {
    format!("cat > '{}'", path.display())
}
#[cfg(windows)]
fn slow() -> String {
    "ping -n 6 127.0.0.1 >nul".into()
}
#[cfg(not(windows))]
fn slow() -> String {
    "sleep 5".into()
}

fn handler(command: String) -> Value {
    json!({"type": "command", "command": command})
}

type Notices = Arc<Mutex<Vec<(String, NoticeSeverity)>>>;

fn manager(cwd: &Path, profile: &Path, trust: &WorkspaceTrust) -> (HooksManager, Notices) {
    let identity =
        Arc::new(Mutex::new(HookSessionIdentity { thread_id: "t1".into(), ..Default::default() }));
    let notices: Notices = Arc::default();
    let sink = Arc::clone(&notices);
    // Load diagnostics are presented when the manager is created, before
    // any sink is attached, as in Python (they go to the log).
    let manager = HooksManager::create(cwd, profile, identity, trust);
    manager.presenter().attach(
        Some(Arc::new(move |message: &str, severity| {
            sink.lock().unwrap().push((message.to_owned(), severity))
        })),
        None,
    );
    manager.presenter().set_terminal(Some(Arc::new(|_: &str| {})));
    (manager, notices)
}

#[test]
fn documents_validate_like_pydantic() {
    let path = Path::new("hooks.json");
    let doc = json!({"hooks": {
        "PreToolUse": [{"matcher": "execute", "hooks": [
            {"type": "command", "command": "echo hi", "timeout": 5, "statusMessage": "x", "onError": "deny"}]}],
        "Stop": [{"hooks": [{"type": "command", "command": "b", "async": false}]}],
        "Bogus": [],
        "Notification": "x",
        "SessionStart": [{"matcher": 3, "hooks": [{"type": "command", "command": "c"}]}, {"hooks": []}, 5],
    }});
    let (document, diagnostics) = parse_hooks_document(&doc, path);
    let messages: Vec<String> =
        diagnostics.iter().map(|d| format!("{}|{}", d.code, d.message)).collect();
    // serde_json keeps keys sorted, so the order differs from Python's
    // insertion order; the messages are Python's.
    let mut expected = vec![
        "invalid_config|Invalid hooks config at hooks.json:hooks.Bogus: unknown hook event",
        "invalid_config|Invalid hooks config at hooks.json:hooks.Notification: expected a list of matcher groups",
        "invalid_config|Invalid hooks config at hooks.json:hooks.SessionStart[0]: Input should be a valid string",
        "invalid_config|Invalid hooks config at hooks.json:hooks.SessionStart[2]: expected an object",
    ];
    expected.sort_unstable();
    let mut got = messages.clone();
    got.sort();
    assert_eq!(got, expected);
    let document = document.unwrap();
    let groups: Vec<(HookEvent, Vec<SourcedGroup>)> = document
        .into_iter()
        .map(|(event, groups)| {
            (
                event,
                groups
                    .into_iter()
                    .map(|g| (HooksSource::File { location: "hooks.json".into() }, g))
                    .collect(),
            )
        })
        .collect();
    assert_eq!(
        compute_snapshot_id(&groups),
        "1123ec69bcdf9baaab0932b271ca1ec74137522ed904b24cb11661e4582cd41f"
    );

    let cases = [
        (json!({}), "Field required; Field required"),
        (json!({"type": "x", "command": "a"}), "Input should be 'command'"),
        (json!({"type": "command", "command": 1}), "Input should be a valid string"),
        (
            json!({"type": "command", "command": "a", "timeout": 0}),
            "Input should be greater than 0",
        ),
        (
            json!({"type": "command", "command": "a", "timeout": "abc"}),
            "Input should be a valid number, unable to parse string as a number",
        ),
        (
            json!({"type": "command", "command": "a", "argv": []}),
            "Value error, argv must be a non-empty list of strings when provided.",
        ),
        (
            json!({"type": "command", "command": "a", "argv": [" "]}),
            "Value error, argv[0] must be a non-empty executable path.",
        ),
        (json!({"type": "command", "command": "a", "argv": "x"}), "Input should be a valid list"),
        (
            json!({"type": "command", "command": "a", "async": true}),
            "Value error, async command hooks are not yet supported.",
        ),
        (
            json!({"type": "command", "command": "a", "onError": "x"}),
            "Input should be 'continue' or 'deny'",
        ),
        (json!("str"), "Input should be a valid dictionary or instance of CommandHandlerSpec"),
    ];
    for (raw, message) in cases {
        let doc = json!({"hooks": {"Stop": [{"hooks": [raw]}]}});
        let (_, diagnostics) = parse_hooks_document(&doc, path);
        assert_eq!(
            diagnostics[0].message,
            format!("Invalid hooks config at hooks.json:hooks.Stop[0].hooks[0]: {message}")
        );
    }
    let doc = json!({"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "a", "timeout": "5"}]}]}});
    assert!(parse_hooks_document(&doc, path).1.is_empty());
}

#[test]
fn legacy_documents_are_migrated() {
    let doc = json!({"hooks": [
        {"command": ["notify-send", "done"], "events": ["task.complete", "tool.use", "task.complete"]},
        {"command": "not a list"},
    ]});
    assert!(is_legacy_hooks_document(&doc));
    let (document, diagnostics) = parse_hooks_document(&doc, Path::new("hooks.json"));
    let codes: Vec<&str> = diagnostics.iter().map(|d| d.code.as_str()).collect();
    assert_eq!(codes, ["legacy_deprecated", "legacy_migrated"]);
    assert_eq!(
        diagnostics[0].message,
        "Legacy hooks configuration at hooks.json is deprecated and will stop being supported on September 1, 2026"
    );
    let document = document.unwrap();
    assert_eq!(document.len(), 1);
    let (event, groups) = &document[0];
    assert_eq!(*event, HookEvent::Notification);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].matcher.as_deref(), Some("agent_completed"));
    assert_eq!(groups[0].hooks[0].timeout, Some(6.0));
}

#[test]
fn matchers_compile_like_python() {
    let doc = json!({"hooks": {
        "PreToolUse": [
            {"matcher": "Bash|Write", "hooks": [{"type": "command", "command": "a"}]},
            {"matcher": "^mcp__.*", "hooks": [{"type": "command", "command": "b"}]},
            {"matcher": "(?=x", "hooks": [{"type": "command", "command": "c"}]},
            {"matcher": "*", "hooks": [{"type": "command", "command": "d"}]},
        ],
        "Stop": [{"matcher": "x", "hooks": [{"type": "command", "command": "e"}]}],
    }});
    let (document, _) = parse_hooks_document(&doc, Path::new("hooks.json"));
    let groups: Vec<(HookEvent, Vec<SourcedGroup>)> = document
        .unwrap()
        .into_iter()
        .map(|(e, g)| {
            (e, g.into_iter().map(|g| (HooksSource::File { location: String::new() }, g)).collect())
        })
        .collect();
    let loaded = deepagents_cli::hooks::config::LoadedHooksConfig {
        snapshot_id: compute_snapshot_id(&groups),
        groups,
        diagnostics: Vec::new(),
        sources: Vec::new(),
        project_source_loaded: false,
        project_source_fingerprint: None,
    };
    let snapshot = HooksSnapshot::from_config(&loaded);
    let messages: Vec<&str> = snapshot.diagnostics.iter().map(|d| d.message.as_str()).collect();
    assert_eq!(messages.len(), 2);
    assert!(
        messages[0].starts_with("Rejected hook group PreToolUse:2: Invalid hook matcher '(?=x': ")
    );
    assert_eq!(messages[1], "Rejected hook group Stop:0: Stop does not support matchers");
    let invocation = |name: &str| HookInvocation {
        context: HookContext::new("t", "."),
        event: DomainEvent::PreToolUse {
            call: ToolCallData::new("1", name, serde_json::Map::new()),
        },
    };
    let ids = |name: &str| -> Vec<String> {
        snapshot.match_handlers(&invocation(name)).iter().map(|h| h.id.clone()).collect()
    };
    assert_eq!(ids("execute"), ["PreToolUse:0:0", "PreToolUse:3:0"]);
    assert_eq!(ids("mcp__srv__tool"), ["PreToolUse:1:0", "PreToolUse:3:0"]);
    assert_eq!(ids("read_file"), ["PreToolUse:3:0"]);
}

#[test]
fn small_helpers_match_python() {
    for (value, text) in [
        (600.0, "600"),
        (30.0, "30"),
        (0.5, "0.5"),
        (1e-05, "1e-05"),
        (123_456_789.0, "1.23457e+08"),
        (0.123_456_7, "0.123457"),
        (1.5e20, "1.5e+20"),
    ] {
        assert_eq!(format_g(value), text);
    }
    assert_eq!(
        safe_component("Thread \u{c4}\u{d6}/1"),
        "thread-ao-1--8b52b3d39274b12cb1d4824098c7c35c712a53112b98cf77c0600a8df05e27ae"
    );
    assert_eq!(
        safe_component("\u{65e5}\u{672c}"),
        "id--cf2abf0c5be326cb922a70f8163f91079c4d9aa8655c60ead89ad545c9de2e92"
    );
    assert_eq!(
        safe_component(&format!("{} y", "x".repeat(40))),
        "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx--ba491f3c54a5e94ff04534dae53bcd052f51858b8e1c95353291e6d6af578fa3"
    );
    assert!(is_secret_env("openai_api_key") && is_secret_env("GH_TOKEN") && !is_secret_env("PATH"));
}

#[test]
fn results_reduce_like_python() {
    let call =
        ToolCallData::new("1", "execute", json!({"command": "ls"}).as_object().unwrap().clone());
    let invocation = HookInvocation {
        context: HookContext::new("t", "."),
        event: DomainEvent::PreToolUse { call: call.clone() },
    };
    let output = |value: Value| validate_wire_output(&value).unwrap();
    let results = [
        HandlerResult {
            handler_id: "PreToolUse:0:0".into(),
            output: Some(output(json!({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "allow",
                "updatedInput": {"command": "ls -la"}, "additionalContext": "ctx"}}))),
            ..HandlerResult::default()
        },
        HandlerResult {
            handler_id: "PreToolUse:0:1".into(),
            output: Some(output(json!({"hookSpecificOutput": {
                "hookEventName": "PreToolUse", "permissionDecision": "ask",
                "permissionDecisionReason": "check"}, "extra": 1, "continue": true, "stopReason": "x"}))),
            ..HandlerResult::default()
        },
        HandlerResult {
            handler_id: "PreToolUse:0:2".into(),
            diagnostics: vec![deepagents_cli::hooks::models::HookDiagnostic::warning(
                "timeout", "slow",
            )],
            deny_on_error: true,
            ..HandlerResult::default()
        },
    ];
    let decision = reduce_hook_results(&invocation, &results, Vec::new());
    assert_eq!(decision.updated_command.as_deref(), Some("ls -la"));
    assert_eq!(decision.context, ["ctx"]);
    assert_eq!(decision.permission.behavior, "deny");
    assert_eq!(decision.permission.reason.as_deref(), Some("Hook PreToolUse:0:2 failed: slow"));
    let codes: Vec<(&str, &str)> =
        decision.diagnostics.iter().map(|d| (d.code.as_str(), d.message.as_str())).collect();
    assert_eq!(
        codes,
        [
            ("ignored_stop_reason", "stopReason is ignored while continue is true"),
            ("unsupported_field", "Unsupported hook output field ignored: extra"),
            ("timeout", "slow"),
        ]
    );

    let stop = |count| HookInvocation {
        context: HookContext::new("t", "."),
        event: DomainEvent::Stop {
            continuation_count: count,
            last_assistant_message: String::new(),
        },
    };
    let block = [HandlerResult {
        handler_id: "Stop:0:0".into(),
        output: Some(output(json!({"decision": "block", "reason": "keep going"}))),
        ..HandlerResult::default()
    }];
    let decision = reduce_hook_results(&stop(0), &block, Vec::new());
    assert!(decision.continue_loop);
    assert_eq!(decision.feedback, ["keep going"]);
    let decision = reduce_hook_results(&stop(8), &block, Vec::new());
    assert!(!decision.continue_loop);
    assert_eq!(
        decision.diagnostics[0].message,
        "Ignored Stop continuation after 8 consecutive attempts"
    );
}

#[tokio::test]
async fn client_events_run_user_hooks() {
    let dir = Dir::new("client");
    let (project, profile) = dir.project();
    let payload = dir.0.join("payload.json");
    let hooks = json!({"hooks": {
        "SessionStart": [{"matcher": "startup", "hooks": [handler(echo("ctx from hook"))]}],
        "UserPromptSubmit": [{"hooks": [
            handler(capture(&payload)),
            handler(echo(r#"{"systemMessage":"note","hookSpecificOutput":{"hookEventName":"UserPromptSubmit","additionalContext":"extra"}}"#)),
        ]}],
        "Notification": [{"hooks": [handler(echo(r#"{"continue":false}"#))]}],
        "SessionEnd": [
            {"hooks": [handler(fail(3, "boom"))]},
            {"hooks": [{"type": "command", "command": slow(), "timeout": 0.5}]},
        ],
    }});
    std::fs::write(profile.join("hooks.json"), hooks.to_string()).unwrap();
    let trust = WorkspaceTrust::none(default_store_path(&profile.join(".state")));
    let (manager, notices) = manager(&project, &profile, &trust);

    assert!(manager.on_session_start(SessionStartCause::Resume, None).await.ok);
    assert!(manager.take_pending_context(None).is_empty());
    assert!(manager.on_session_start(SessionStartCause::Startup, Some("m")).await.ok);
    assert_eq!(manager.take_pending_context(None), ["ctx from hook"]);

    let outcome = manager.on_user_prompt("hi").await;
    assert!(outcome.ok);
    assert_eq!(outcome.context, ["extra"]);
    let sent: Value = serde_json::from_str(&std::fs::read_to_string(&payload).unwrap()).unwrap();
    assert_eq!(sent["session_id"], "t1");
    assert_eq!(sent["hook_event_name"], "UserPromptSubmit");
    assert_eq!(sent["prompt"], "hi");
    assert_eq!(sent["cwd"], project.display().to_string());
    let transcript = PathBuf::from(sent["transcript_path"].as_str().unwrap());
    assert_eq!(
        transcript,
        profile.join("transcripts").join(format!("{}.jsonl", safe_component("t1")))
    );
    assert!(transcript.is_file());

    let stop = manager.notify(NotificationKind::AgentCompleted, "Agent completed", None).await;
    assert_eq!(stop.unwrap_err().0, "Notification stopped by hook");

    manager.on_session_end(SessionEndCause::Other, None).await;
    let seen: Vec<String> = notices.lock().unwrap().iter().map(|(m, _)| m.clone()).collect();
    assert_eq!(
        seen,
        [
            "note",
            "Hook warning: Hook exited with status 3",
            "Hook warning: Hook exceeded its 0.5 second timeout",
        ]
    );
}

#[tokio::test]
async fn prompt_blocks_on_exit_two() {
    let dir = Dir::new("block");
    let (project, profile) = dir.project();
    let hooks = json!({"hooks": {"UserPromptSubmit": [{"hooks": [handler(fail(2, "nope"))]}]}});
    std::fs::write(profile.join("hooks.json"), hooks.to_string()).unwrap();
    let trust = WorkspaceTrust::none(default_store_path(&profile.join(".state")));
    let (manager, _) = manager(&project, &profile, &trust);
    let outcome = manager.on_user_prompt("hi").await;
    assert!(!outcome.ok);
    assert_eq!(outcome.stop_reason.as_deref(), Some("nope"));
}

#[tokio::test]
async fn project_hooks_need_trust() {
    let dir = Dir::new("trust");
    let (project, profile) = dir.project();
    let store = default_store_path(&profile.join(".state"));
    let hooks_file = project.join(".deepagents").join("hooks.json");
    let hooks = json!({"hooks": {"UserPromptSubmit": [{"hooks": [handler(fail(2, "project"))]}]}});
    std::fs::write(&hooks_file, hooks.to_string()).unwrap();

    let untrusted = WorkspaceTrust::none(store.clone());
    assert!(manager(&project, &profile, &untrusted).0.on_user_prompt("x").await.ok);

    let session = WorkspaceTrust::for_session(&project, true, store.clone());
    assert!(!manager(&project, &profile, &session).0.on_user_prompt("x").await.ok);
    // The grant is bound to the file as it was.
    std::fs::write(&hooks_file, format!("{hooks} ")).unwrap();
    assert!(!session.allows(&project, None));
    assert!(manager(&project, &profile, &session).0.on_user_prompt("x").await.ok);

    assert!(trust_project_hooks(&project, &store));
    assert!(is_project_hooks_trusted(&project, &store));
    let text = std::fs::read_to_string(&store).unwrap();
    let data: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(data["version"], 1);
    let key = dunce::canonicalize(&project).unwrap().display().to_string();
    assert!(data["projects"][&key]["trusted_at"].as_str().unwrap().ends_with("+00:00"));
    assert!(text.starts_with("{\"projects\": {") && text.ends_with("}, \"version\": 1}\n"));
    assert!(untrusted.allows(&project, None));
    assert!(!WorkspaceTrust::explicit_only(&project, false, store.clone()).allows(&project, None));
    assert!(WorkspaceTrust::explicit_only(&project, true, store).allows(&project, None));
}

#[test]
fn trust_prompt_matches_python() {
    let dir = Dir::new("prompt");
    let (project, profile) = dir.project();
    let hooks_file = project.join(".deepagents").join("hooks.json");
    let ask = |answer: &str| {
        let mut err = Vec::new();
        let mut input = answer.as_bytes();
        let check =
            check_project_hooks_trust(&project, &profile, false, &mut err, &mut input, "|", 400);
        (check, String::from_utf8(err).unwrap())
    };
    let (check, text) = ask("y\n");
    assert!(text.is_empty());
    assert!(matches!(check, TrustCheck::Trust(t) if t.session_grants.is_empty()));

    std::fs::write(&hooks_file, "{}").unwrap();
    let root = project.display();
    let header = format!(
        "\nProject hooks can run arbitrary shell commands on your machine.\nHooks file: {}\nOnly trust projects \
         you control. Allow once runs this file as it is now; always allow trusts \"{root}\" for future sessions \
         and future edits.\nAllow once [y] | Always allow hooks in this project [r] | Deny [N]\nChoose [y/r/N]: ",
        hooks_file.display()
    );
    let (check, text) = ask("y\n");
    assert_eq!(text, format!("{header}Allowing project hooks for this session.\n"));
    assert!(matches!(check, TrustCheck::Trust(t) if t.session_grants.len() == 1));
    let (check, text) = ask("");
    assert_eq!(text, format!("{header}Project hooks skipped.\n"));
    assert!(matches!(check, TrustCheck::Trust(t) if t.session_grants.is_empty()));
    let (_, text) = ask("always\n");
    assert_eq!(
        text,
        format!("{header}Hooks for \"{root}\" will run without asking from now on.\n")
    );
    let (check, text) = ask("");
    assert!(text.is_empty());
    assert!(matches!(check, TrustCheck::Trust(t) if t.session_grants.len() == 1));
}

#[derive(Deserialize, JsonSchema)]
struct Execute {
    command: String,
}

fn reply(content: Vec<ContentBlock>, stop: StopReason) -> langchain::Result<AiMessage> {
    Ok(AiMessage { content, stop_reason: Some(stop), ..Default::default() })
}

#[tokio::test]
async fn middleware_runs_tool_hooks() {
    let dir = Dir::new("middleware");
    let (project, profile) = dir.project();
    let hooks = json!({"hooks": {
        "PreToolUse": [{"matcher": "Bash", "hooks": [handler(fail(2, "nope"))]}],
        "PostToolUse": [{"matcher": "Write", "hooks": [handler(echo(
            r#"{"hookSpecificOutput":{"hookEventName":"PostToolUse","additionalContext":"checked"}}"#))]}],
    }});
    std::fs::write(profile.join("hooks.json"), hooks.to_string()).unwrap();
    let trust = WorkspaceTrust::none(default_store_path(&profile.join(".state")));
    let (manager, _) = manager(&project, &profile, &trust);
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let execute = FnTool::new("execute", "Runs.", move |x: Execute| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(x.command) }
    })
    .unwrap();
    let write =
        FnTool::new("write_file", "Writes.", |_: Execute| async { Ok("written".to_owned()) })
            .unwrap();
    let call = |id: &str, name: &str| {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: id.into(),
            name: name.into(),
            args: json!({"command": "rm -rf /"}),
        })
    };
    let model = Arc::new(FakeChatModel::new(vec![
        reply(vec![call("1", "execute"), call("2", "write_file")], StopReason::ToolUse),
        reply(vec![ContentBlock::text("done")], StopReason::EndTurn),
    ]));
    let agent = Agent::builder(model)
        .tool(execute)
        .tool(write)
        .middleware(HooksMiddleware::new(manager.runtime().unwrap(), manager.identity()))
        .build()
        .unwrap();
    // The hooks session identity in the run context (Python's
    // `apply_graph_context`) enables the server-owned events.
    let outcome = agent.invoke(vec![Message::human("go")], &hooked(&manager)).await.unwrap();
    let results: Vec<(String, String, bool)> = outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), t.content.clone(), t.is_error)),
            _ => None,
        })
        .collect();
    assert_eq!(
        results,
        [
            ("1".to_owned(), "Bash blocked by hook: nope".to_owned(), true),
            ("2".to_owned(), "written\n\nchecked".to_owned(), false),
        ]
    );
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert_eq!(append_tool_text(ToolOutput::default(), "x").content, "x");
}

/// A project whose `Bash` `PreToolUse` hook prints `output`, an `execute`
/// tool that records the commands it runs, and a model that calls it once.
struct PreToolSetup {
    _dir: Dir,
    manager: HooksManager,
    /// One line per run of the hook handlers.
    count: PathBuf,
    ran: Arc<Mutex<Vec<String>>>,
    model: Arc<FakeChatModel>,
}

fn pre_tool_setup(name: &str, output: &str) -> (PreToolSetup, FnTool) {
    let dir = Dir::new(name);
    let (project, profile) = dir.project();
    let count = dir.0.join("count.txt");
    let hooks = json!({"hooks": {
        "PreToolUse": [{"matcher": "Bash", "hooks": [
            handler(echo(output)),
            handler(append_line(&count)),
        ]}],
    }});
    std::fs::write(profile.join("hooks.json"), hooks.to_string()).unwrap();
    let trust = WorkspaceTrust::none(default_store_path(&profile.join(".state")));
    let (manager, _) = manager(&project, &profile, &trust);
    let ran: Arc<Mutex<Vec<String>>> = Arc::default();
    let sink = Arc::clone(&ran);
    let execute = FnTool::new("execute", "Runs.", move |x: Execute| {
        sink.lock().unwrap().push(x.command.clone());
        async move { Ok(x.command) }
    })
    .unwrap();
    let call = ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: "c1".into(),
        name: "execute".into(),
        args: json!({"command": "ls"}),
    });
    let model = Arc::new(FakeChatModel::new(vec![
        reply(vec![call], StopReason::ToolUse),
        reply(vec![ContentBlock::text("done")], StopReason::EndTurn),
    ]));
    (PreToolSetup { _dir: dir, manager, count, ran, model }, execute)
}

#[cfg(windows)]
fn append_line(path: &Path) -> String {
    format!("echo x>>\"{}\"", path.display())
}
#[cfg(not(windows))]
fn append_line(path: &Path) -> String {
    format!("echo x >> '{}'", path.display())
}

/// How many times the hook handlers ran.
fn hook_runs(setup: &PreToolSetup) -> usize {
    std::fs::read_to_string(&setup.count).map_or(0, |text| text.lines().count())
}

/// A run configuration whose context carries the hooks session identity,
/// Python's `apply_graph_context`.
fn hooked(manager: &HooksManager) -> langgraph::RunConfig {
    let mut context = deepagents_cli::approvals::mode::CliContext::default();
    manager.apply_graph_context(&mut context);
    langgraph::RunConfig::default().with_context(context)
}

fn hooks_middleware(setup: &PreToolSetup) -> HooksMiddleware {
    HooksMiddleware::new(setup.manager.runtime().unwrap(), setup.manager.identity())
}

async fn manual_store(
    mode: deepagents_cli::approvals::mode::ApprovalMode,
    manager: &HooksManager,
) -> (Arc<dyn langgraph::Store>, langgraph::RunConfig) {
    use deepagents_cli::approvals::mode::{CliContext, write_approval_mode};
    let store: Arc<dyn langgraph::Store> = Arc::new(langgraph::InMemoryStore::new());
    write_approval_mode(store.as_ref(), "t1", mode).await.unwrap();
    let mut context = CliContext::for_thread("t1", mode);
    manager.apply_graph_context(&mut context);
    let config = langgraph::RunConfig::thread("t1").unwrap().with_context(context);
    (store, config)
}

fn gated_execute() -> deepagents_cli::approvals::hitl::AsyncApprovalHitl {
    use langchain::agents::DecisionKind;
    use langchain::agents::middleware::InterruptOnConfig;
    deepagents_cli::approvals::hitl::AsyncApprovalHitl::new(vec![(
        "execute".into(),
        InterruptOnConfig::new([DecisionKind::Approve, DecisionKind::Reject])
            .with_when(|request| deepagents_cli::approvals::hitl::should_interrupt(request, false)),
    )])
    .unwrap()
}

fn tool_texts(outcome: &langchain::agents::AgentOutcome) -> Vec<String> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some(t.content.clone()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn pre_tool_ask_prompts_even_in_yolo() {
    use deepagents_cli::approvals::mode::ApprovalMode;
    let (setup, execute) = pre_tool_setup(
        "ask",
        r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"ask","permissionDecisionReason":"check"}}"#,
    );
    let (store, config) = manual_store(ApprovalMode::Yolo, &setup.manager).await;
    let agent = Agent::builder(setup.model.clone())
        .tool(execute)
        .middleware(gated_execute())
        .approve_by_interrupt()
        .middleware(hooks_middleware(&setup))
        .store(store)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
    let approvals = outcome.approvals();
    assert_eq!(approvals.len(), 1);
    let request = &approvals[0].1;
    assert_eq!(request.action_requests[0].description.as_deref(), Some("check"));
    let outcome = agent
        .decide(
            [(approvals[0].0.clone(), vec![langchain::agents::Decision::Reject { message: None }])],
            &config,
        )
        .await
        .unwrap();
    assert_eq!(tool_texts(&outcome), ["Bash blocked by hook: Bash blocked by hook: check"]);
    assert!(setup.ran.lock().unwrap().is_empty());
    // The resumed step replays the hook's saved answer, as Python's
    // `interrupt()` returns the resume value, instead of running it again.
    assert_eq!(hook_runs(&setup), 1);
}

#[tokio::test]
async fn pre_tool_allow_skips_the_manual_prompt() {
    use deepagents_cli::approvals::mode::ApprovalMode;
    let (setup, execute) = pre_tool_setup(
        "allow",
        r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow"}}"#,
    );
    let (store, config) = manual_store(ApprovalMode::Manual, &setup.manager).await;
    let agent = Agent::builder(setup.model.clone())
        .tool(execute)
        .middleware(gated_execute())
        .approve_by_interrupt()
        .middleware(hooks_middleware(&setup))
        .store(store)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &config).await.unwrap();
    assert!(outcome.approvals().is_empty());
    assert_eq!(*setup.ran.lock().unwrap(), ["ls"]);
}

#[tokio::test]
async fn pre_tool_allow_passes_the_headless_mcp_guard() {
    let (setup, execute) = pre_tool_setup(
        "guard",
        r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"allow"}}"#,
    );
    let guard =
        deepagents_cli::approvals::hitl::HeadlessMcpGuard::new(["execute".to_owned()].into());
    let agent = Agent::builder(setup.model.clone())
        .tool(execute)
        .middleware(guard)
        .middleware(hooks_middleware(&setup))
        .build()
        .unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &hooked(&setup.manager)).await.unwrap();
    assert_eq!(tool_texts(&outcome), ["ls"]);
    assert_eq!(*setup.ran.lock().unwrap(), ["ls"]);
}

#[tokio::test]
async fn pre_tool_updated_command_rewrites_the_reply() {
    let (setup, execute) = pre_tool_setup(
        "rewrite",
        r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","updatedInput":{"command":"pwd"}}}"#,
    );
    let agent = Agent::builder(setup.model.clone())
        .tool(execute)
        .middleware(hooks_middleware(&setup))
        .build()
        .unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &hooked(&setup.manager)).await.unwrap();
    assert_eq!(*setup.ran.lock().unwrap(), ["pwd"]);
    let replies: Vec<&AiMessage> = outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Ai(ai) => Some(ai),
            _ => None,
        })
        .collect();
    assert_eq!(replies.len(), 2);
    let call = replies[0].tool_calls().next().unwrap();
    assert_eq!(call.args, json!({"command": "pwd"}));
}

#[tokio::test]
async fn without_the_session_identity_no_server_hook_runs() {
    // Python's `_session_gate`: a run context without `hooks_snapshot_id`
    // emits no server-owned event.
    let (setup, execute) = pre_tool_setup(
        "ungated",
        r#"{"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny"}}"#,
    );
    let agent = Agent::builder(setup.model.clone())
        .tool(execute)
        .middleware(hooks_middleware(&setup))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(tool_texts(&outcome), ["ls"]);
    assert_eq!(hook_runs(&setup), 0);
}
