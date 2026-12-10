//! Subagents, context management, skills, and commands.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::Arc;

use common::*;
use deepagents::backends::{FilesystemBackend, LocalShellBackend};
use deepagents::middleware::{AsyncStatus, AsyncTaskInfo, MEMORY_SYSTEM_PROMPT};
use deepagents::*;
use langchain::Message;
use langchain::agents::{Decision, Finish};
use langchain::tools::FnTool;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

fn task(to: &str, text: &str) -> (&'static str, serde_json::Value) {
    ("task", json!({"subagent_type": to, "description": text}))
}

#[tokio::test]
async fn subagents_work_apart_but_share_files() {
    let writer = fake(vec![
        calls(&[
            ("read_file", json!({"file_path": "/in"})),
            ("write_file", json!({"file_path": "/out", "content": "result"})),
            ("delete", json!({"file_path": "/in"})),
        ]),
        says("written"),
    ]);
    let model = fake(vec![
        calls(&[("write_file", json!({"file_path": "/in", "content": "x"}))]),
        calls(&[task("writer", "do it"), task("nobody", "?")]),
        says("done"),
    ]);
    let agent = create_deep_agent(model.clone())
        .system("MAIN")
        .subagent(SubAgent::new("writer", "Writes.", "SUB").with_model(writer.clone()))
        .subagent(SubAgent::new("analyst", "Analyzes.", ""))
        .build()
        .unwrap();
    let outcome = agent.run("secret plan").await.unwrap();
    // As in Python, the subagent's files are merged into the main agent's, so
    // what it deleted stays.
    assert_eq!(outcome.state.data["files"], json!({"/in": "x", "/out": "result"}));
    let results = results(outcome.messages());
    assert_eq!(results[1], "written");
    // As in Python: `general-purpose` first, then in the order they were added.
    assert_eq!(
        results[2],
        "We cannot invoke subagent nobody because it does not exist, the only allowed types are \
         `general-purpose`, `writer`, `analyst`"
    );

    let request = &writer.requests()[0];
    assert!(request.messages[0].text().starts_with("SUB"));
    assert!(
        !request.messages.iter().any(|m| m.text().contains("secret") || m.text().contains("MAIN"))
    );
    assert!(!request.tools.iter().any(|tool| tool.name == "task"));
}

#[tokio::test]
async fn approvals_inside_parallel_subagents_pause_the_whole_run() {
    let edit = |path: &str| calls(&[("write_file", json!({"file_path": path, "content": "x"}))]);
    let sub = |name: &str, path: &str| {
        let model = fake(vec![edit(path), says(name)]);
        (SubAgent::new(name, "", "").with_model(model.clone()), model)
    };
    let ((a, model_a), (b, _)) = (sub("a", "/a"), sub("b", "/b"));
    let agent = create_deep_agent(fake(vec![calls(&[task("a", "1"), task("b", "2")]), says("ok")]))
        .subagent(a)
        .subagent(b)
        .approve_tools(["write_file"])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let open = outcome.approvals();
    assert_eq!((outcome.finish, open.len()), (Finish::Interrupted, 2));
    assert_eq!(open[0].1.action_requests[0].args["file_path"], "/a");

    let outcome = agent.decide([(open[0].0.clone(), vec![Decision::Approve])], &thread).await;
    let outcome = outcome.unwrap();
    assert_eq!(outcome.interrupts.len(), 1);
    let reject = vec![Decision::Reject { message: Some("no".into()) }];
    let outcome = agent.decide([(open[1].0.clone(), reject)], &thread).await.unwrap();
    assert_eq!(
        (outcome.finish, results(outcome.messages())),
        (Finish::Completed, vec!["a".into(), "b".into()])
    );
    assert_eq!(outcome.state.data["files"], json!({"/a": "x"}));
    assert_eq!(model_a.requests().len(), 2);
}

#[derive(Deserialize, JsonSchema)]
struct Nothing {}

#[tokio::test]
async fn long_results_and_old_messages_move_to_files() {
    let long =
        || FnTool::new("long", "", |_: Nothing| async { Ok("line\n".repeat(50_000)) }).unwrap();
    let model = fake(vec![
        calls(&[("long", json!({}))]),
        calls(&[("ls", json!({"path": "/large_tool_results"}))]),
        says("ok"),
    ]);
    let outcome = create_deep_agent(model).tool(long()).build().unwrap().run("go").await.unwrap();
    let found = results(outcome.messages());
    assert!(found[0].len() < 300 && found[0].contains(found[1].trim()));
    let files = outcome.state.data["files"].as_object().unwrap();
    assert_eq!(files[found[1].trim()].as_str().unwrap().len(), 250_000);

    // Seven messages with six kept: the first is summarized before the fourth
    // call of the main agent, by a call of its own.
    let script = || {
        let mut replies: Vec<_> = (0..3).map(|_| calls(&[("ls", json!({}))])).collect();
        replies.extend([says("SHORT"), says("ok")]);
        replies
    };
    let model = fake(script());
    let agent = create_deep_agent(model.clone())
        .summarize_at(Some(1))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome =
        agent.invoke(vec![Message::human("remember the number 7")], &thread).await.unwrap();
    let files = outcome.state.data["files"].as_object().unwrap();
    let (path, history) = files.iter().next().unwrap();
    assert!(path.starts_with("/conversation_history/session_"), "{path}");
    let history = history.as_str().unwrap();
    assert!(history.starts_with("## Summarized at "), "{history}");
    assert!(history.contains("<message type=\"human\">remember the number 7</message>"));
    let requests = model.requests();
    let asked = requests[3].messages[0].text();
    assert!(
        asked.contains("Messages to summarize:\n<message type=\"human\">remember the number 7")
    );
    // The model gets the summary instead of the old message ...
    let sent = &requests[4].messages;
    let summary = sent.iter().find(|m| m.text().contains("SHORT")).unwrap().text();
    assert!(
        summary.starts_with("You are in the middle of a conversation that has been summarized.")
    );
    assert!(summary.contains(&format!("saved to {path} should you need")));
    assert!(!sent.iter().any(|m| m.text() == "remember the number 7"));
    // ... but the saved conversation is unchanged, as in Python.
    assert_eq!(outcome.messages()[0].text(), "remember the number 7");
    assert_eq!(outcome.messages().len(), 8);
    // The event is private, as in Python: only the saved state has it.
    assert!(!outcome.state.data.contains_key("_summarization_event"));
    let saved = agent.graph().get_state(&thread).await.unwrap().unwrap().state;
    let event = &saved.data["_summarization_event"];
    assert_eq!(
        (event["cutoff_index"].as_u64(), event["created_at_index"].as_u64()),
        (Some(1), Some(7))
    );

    // With a large window nothing is summarized.
    let model = fake(vec![calls(&[("ls", json!({}))]), calls(&[("ls", json!({}))]), says("ok")]);
    let agent = create_deep_agent(model.clone()).max_input_tokens(Some(1_000_000)).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert!(!outcome.state.data.contains_key("_summarization_event"));
}

#[tokio::test]
async fn memory_and_skills_are_in_the_prompt() {
    let dir = TempDir::new();
    std::fs::create_dir_all(dir.0.join("skills/pdf")).unwrap();
    let skill = "---\nname: pdf\ndescription: Fills forms.\n---\nSECRET SAUCE";
    std::fs::write(dir.0.join("skills/pdf/SKILL.md"), skill).unwrap();
    std::fs::write(dir.0.join("AGENTS.md"), "Use tabs.").unwrap();
    let model = fake(vec![says("ok")]);
    let agent = create_deep_agent(model.clone())
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .memory(["/AGENTS.md", "/missing.md"])
        .skills(["/skills"])
        .planning()
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let request = &model.requests()[0];
    let prompt = request.messages[0].text();
    assert!(prompt.contains("Use tabs."));
    assert!(prompt.contains("pdf: Fills forms. (/skills/pdf/SKILL.md)"));
    assert!(!prompt.contains("SECRET SAUCE"));
    assert!(request.tools.iter().any(|tool| tool.name == "write_todos"));
    assert!(!request.tools.iter().any(|tool| tool.name == "execute"));
}

#[tokio::test]
async fn memory_is_read_once_per_thread_like_python() {
    let dir = TempDir::new();
    std::fs::write(dir.0.join("AGENTS.md"), "Use tabs.<!-- hidden -->\n`<!-- kept -->`\n").unwrap();
    std::fs::create_dir_all(dir.0.join("folder")).unwrap();
    let backend = || Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let model = fake(vec![says("one"), says("two")]);
    let agent = create_deep_agent(model.clone())
        .backend(backend())
        .memory(["/AGENTS.md", "/missing.md"])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    // Private, as in Python: only the saved state has it.
    assert!(!outcome.state.data.contains_key("memory_contents"));
    let saved = agent.graph().get_state(&thread).await.unwrap().unwrap().state;
    assert_eq!(
        saved.data["memory_contents"],
        json!({"/AGENTS.md": "Use tabs.<!-- hidden -->\n`<!-- kept -->`\n"})
    );
    let prompt = model.requests()[0].messages[0].text();
    let expected =
        MEMORY_SYSTEM_PROMPT.replace("{agent_memory}", "/AGENTS.md\n\nUse tabs.\n`<!-- kept -->`");
    assert!(prompt.ends_with(&expected), "{prompt}");
    assert!(prompt.contains("Never store API keys, access tokens, passwords"));

    // A change to the file is not seen later in the same conversation.
    std::fs::write(dir.0.join("AGENTS.md"), "Use spaces.").unwrap();
    let _ = agent.invoke(vec![Message::human("again")], &thread).await.unwrap();
    let prompt = model.requests()[1].messages[0].text();
    assert!(prompt.contains("Use tabs.") && !prompt.contains("Use spaces."));

    // Nothing loaded, and errors other than a missing file fail the run.
    let model = fake(vec![says("ok")]);
    let agent = create_deep_agent(model.clone()).backend(backend()).memory(["/missing.md"]);
    let _ = agent.build().unwrap().run("go").await.unwrap();
    assert!(
        model.requests()[0].messages[0]
            .text()
            .contains("<agent_memory>\n(No memory loaded)\n\n</agent_memory>")
    );
    let agent = create_deep_agent(fake(vec![says("ok")])).backend(backend()).memory(["/folder"]);
    let error = agent.build().unwrap().run("go").await.unwrap_err();
    assert!(error.to_string().contains("Failed to download /folder"), "{error}");
}

#[tokio::test]
async fn commands_run_unless_approval_is_asked_and_see_no_secrets() {
    let dir = TempDir::new();
    let print = if cfg!(windows) { "cd && set" } else { "pwd && env" };
    let run = |command: &str| calls(&[("execute", json!({ "command": command }))]);
    let script = || vec![run(print), run("exit 3"), says("ok")];
    let failed = "<no output>\n\nExit code: 3\n[Command failed with exit code 3]";

    // As in Python, `execute` runs freely by default.
    let shell = Arc::new(LocalShellBackend::new(&dir.0).unwrap());
    let agent = create_deep_agent(fake(script())).backend(shell.clone()).build().unwrap();
    let ran = results_of(&agent.run("go").await.unwrap());
    assert!(ran[0].contains(dir.0.file_name().unwrap().to_str().unwrap()), "{}", ran[0]);
    assert!(ran[0].ends_with("\n[Command succeeded with exit code 0]"), "{}", ran[0]);
    // Cargo sets this for the test itself.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
    assert!(!ran[0].contains("CARGO_MANIFEST_DIR"));
    assert_eq!(ran[1], failed);

    // Approval is opt-in: by the backend, where calls without an approver are
    // denied, or like `interrupt_on`, which pauses the run.
    let asking = Arc::new(LocalShellBackend::new(&dir.0).unwrap().with_command_approval());
    let agent = create_deep_agent(fake(script())).backend(asking).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert!(results_of(&outcome).iter().all(|r| r.starts_with("! denied")));

    let agent = create_deep_agent(fake(script()))
        .backend(shell)
        .approve_tools(["execute"])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let mut outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    while let [(id, _)] = &outcome.approvals()[..] {
        outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    }
    let results = results(outcome.messages());
    assert!(!results[0].contains("CARGO_MANIFEST_DIR"));
    assert_eq!(results[1], failed);
}

fn results_of(outcome: &langchain::agents::AgentOutcome) -> Vec<String> {
    results(outcome.messages())
}

#[test]
fn commands_and_the_programs_they_start_are_stopped_after_a_while() {
    let shell = deepagents::execute::UnsandboxedShell::new(std::env::temp_dir())
        .with_timeout(std::time::Duration::from_millis(300))
        .env("PATH", std::env::var("PATH").unwrap());
    let wait = if cfg!(windows) { "ping -n 20 127.0.0.1" } else { "sleep 20" };
    let start = std::time::Instant::now();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let response = runtime.block_on(shell.run(wait, None)).unwrap();
    assert_eq!(response.exit_code, None);
    assert!(response.output.contains("stopped"));
    // On Windows this waits for everything that still holds the output pipe.
    drop(runtime);
    assert!(start.elapsed().as_secs() < 5);
}

#[test]
fn mistakes_are_found() {
    let agent = || create_deep_agent(fake(vec![]));
    assert!(agent().approve_tools(["wriet_file"]).build().is_err());
    assert!(agent().memory(["../x"]).build().is_err());
    let twice = agent().subagent(SubAgent::new("a", "", "")).subagent(SubAgent::new("a", "", ""));
    assert!(twice.build().is_err());
}

#[tokio::test]
async fn async_subagents_run_in_the_background() {
    let saver = || Arc::new(InMemorySaver::new());
    let worker = create_deep_agent(fake(vec![says("found it")]))
        .without_general_purpose()
        .checkpointer(saver())
        .build()
        .unwrap();
    let plain = create_deep_agent(fake(vec![])).without_general_purpose().build().unwrap();
    let no_saver = [("w".to_owned(), "Works.".to_owned(), plain)];
    assert!(AsyncSubAgents::new(no_saver).is_err());

    let tasks = AsyncSubAgents::new([("worker".to_owned(), "Looks things up.".to_owned(), worker)])
        .unwrap();
    let start = ("start_async_task", json!({"subagent_type": "worker", "description": "look"}));
    let model = fake(vec![
        calls(&[start]),
        says("started"),
        calls(&[("check_async_task", json!({"task_id": "nope"})), ("list_async_tasks", json!({}))]),
        says("checked"),
    ]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .middleware(tasks.clone())
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.text(), "started");
    let started: AsyncTaskInfo = serde_json::from_str(&results(outcome.messages())[0]).unwrap();
    assert_eq!(started.status, AsyncStatus::Running);

    let mut done = None;
    for _ in 0..200 {
        let list = tasks.tasks(None);
        if list[0].status != AsyncStatus::Running {
            done = Some(list[0].clone());
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let done = done.unwrap();
    assert_eq!((done.status, done.result.as_deref()), (AsyncStatus::Success, Some("found it")));
    assert_eq!(done.task_id, started.task_id);
    // Another conversation does not see the task.
    assert!(tasks.tasks(Some("other thread")).is_empty());

    let outcome = agent.run("check").await.unwrap();
    let results = results(outcome.messages());
    assert!(results.iter().any(|r| r == "! unknown task id"), "{results:?}");
    assert!(results.iter().any(|r| r.contains(&started.task_id) && r.contains("success")));
}

#[tokio::test]
async fn forked_subagents_start_with_the_conversation() {
    let worker = fake(vec![says("done there")]);
    let model = fake(vec![
        calls(&[("ls", json!({"path": "/"}))]),
        calls(&[task("forked", "go on")]),
        says("ok"),
    ]);
    let agent = create_deep_agent(model.clone())
        .without_general_purpose()
        .planning()
        .subagent(
            SubAgent::new("forked", "Continues.", "SUB").with_model(worker.clone()).with_fork(),
        )
        .build()
        .unwrap();
    let outcome = agent.run("the secret plan").await.unwrap();
    assert_eq!(results(outcome.messages())[1], "done there");
    let request = &worker.requests()[0];
    let sent = &request.messages;
    let texts: Vec<String> = sent.iter().map(Message::text).collect();
    assert!(texts.iter().any(|t| t == "the secret plan"), "{texts:?}");
    // As in Python: the main agent's system prompt, and the fork's own prompt
    // with the task, after a preamble.
    assert!(!texts[0].contains("SUB"), "{}", texts[0]);
    let last = texts.last().unwrap();
    assert!(last.starts_with("[The messages above are a prior conversation"), "{last}");
    assert!(last.ends_with("Your actual task is below.]\n\nSUB\n\ngo on"), "{last}");
    // It has the `task` tool, which refuses to delegate further.
    let task_tool = request.tools.iter().find(|tool| tool.name == "task").unwrap();
    assert!(task_tool.description.contains("- forked: Continues. (inherits your full"));
    // The main agent's tools, the to-do list included, and its `task` tool.
    let names = |request: &langchain::ChatRequest| {
        request.tools.iter().map(|tool| tool.name.clone()).collect::<Vec<_>>()
    };
    assert_eq!(names(request), names(&model.requests()[0]));
    assert!(names(request).contains(&"write_todos".to_owned()));
    assert_eq!(task_tool, model.requests()[0].tools.iter().find(|t| t.name == "task").unwrap());
    // The reply with the open `task` call is left out.
    assert!(
        !sent
            .iter()
            .any(|m| matches!(m, Message::Ai(ai) if ai.tool_calls().any(|c| c.name == "task")))
    );
}

#[tokio::test]
async fn approvals_can_be_limited_and_overridden_per_subagent() {
    use langchain::agents::DecisionKind;
    let write = || ("write_file", json!({"file_path": "/a", "content": "x"}));
    // The subagent writes without asking; the main agent must ask.
    let worker = fake(vec![calls(&[write()]), says("written")]);
    let model = fake(vec![calls(&[task("quiet", "write")]), calls(&[write()]), says("ok")]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .subagent(SubAgent::new("quiet", "Writes.", "").with_model(worker).with_approvals([]))
        .approve_tool_with("write_file", &[DecisionKind::Approve, DecisionKind::Reject])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    assert_eq!(results(outcome.messages())[0], "written");
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(
        request.review_configs[0].allowed_decisions,
        [DecisionKind::Approve, DecisionKind::Reject]
    );

    let reject = Decision::Reject { message: None };
    let outcome = agent.decide([(id.clone(), vec![reject])], &thread).await.unwrap();
    let last = results(outcome.messages()).pop().unwrap();
    assert!(last.contains("Do not retry this tool call unless the user explicitly requests it"));
}

#[tokio::test]
async fn agents_built_elsewhere_can_be_subagents() {
    let prebuilt =
        langchain::agents::Agent::builder(fake(vec![says("from outside")])).build().unwrap();
    let model = fake(vec![calls(&[task("outside", "help")]), says("ok")]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .prebuilt_subagent("outside", "Built elsewhere.", prebuilt)
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(results(outcome.messages())[0], "from outside");
}

/// Marks what a subagent got and changes the state.
struct Spy {
    seen: Arc<std::sync::Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl langchain::agents::middleware::Middleware for Spy {
    fn name(&self) -> String {
        "Spy".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_agent()
    }

    async fn before_agent(
        &self,
        state: &langchain::agents::AgentState,
        _: &langgraph::Context,
    ) -> langchain::Result<langchain::agents::middleware::Hook> {
        self.seen.lock().unwrap().extend(state.data.keys().cloned());
        langchain::agents::middleware::Hook::default().set("notes", "from the worker")
    }
}

/// Sets a field of the main agent's state.
struct Notes;

#[async_trait::async_trait]
impl langchain::agents::middleware::Middleware for Notes {
    fn name(&self) -> String {
        "Notes".into()
    }

    fn hooks(&self) -> langchain::agents::middleware::Hooks {
        langchain::agents::middleware::Hooks::NONE.with_before_agent()
    }

    async fn before_agent(
        &self,
        _: &langchain::agents::AgentState,
        _: &langgraph::Context,
    ) -> langchain::Result<langchain::agents::middleware::Hook> {
        langchain::agents::middleware::Hook::default().set("notes", "from the main agent")
    }
}

#[tokio::test]
async fn subagents_get_the_state_without_private_fields_like_python() {
    let dir = TempDir::new();
    std::fs::write(dir.0.join("AGENTS.md"), "Use tabs.").unwrap();
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let worker = fake(vec![says("done")]);
    let model = fake(vec![calls(&[task("worker", "go")]), says("ok")]);
    let agent = create_deep_agent(model)
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .memory(["/AGENTS.md"])
        .middleware(Notes)
        .without_general_purpose()
        .subagent(
            SubAgent::new("worker", "Works.", "SUB")
                .with_model(worker)
                .with_middleware(Arc::new(Spy { seen: Arc::clone(&seen) })),
        )
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    let seen = seen.lock().unwrap().clone();
    // The main agent's own field is passed; its private memory is not.
    assert!(seen.contains(&"notes".to_owned()), "{seen:?}");
    assert!(!seen.contains(&"memory_contents".to_owned()), "{seen:?}");
    // What the subagent changed comes back.
    assert_eq!(outcome.state.data["notes"], json!("from the worker"));
}

fn too_long() -> langchain::Result<langchain::AiMessage> {
    Err(langchain::Error::Provider {
        provider: "fake".into(),
        status: Some(400),
        message: "prompt is too long: 300000 tokens > 200000 maximum".into(),
        retryable: false,
        retry_after: None,
    })
}

#[tokio::test]
async fn a_request_refused_as_too_long_is_summarized_and_sent_again_like_python() {
    let ls = || calls(&[("ls", json!({}))]);
    let model = fake(vec![ls(), ls(), ls(), too_long(), says("SHORT"), says("ok")]);
    let agent = create_deep_agent(model.clone())
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    // Python sends the smaller request only if it is smaller.
    let long = "go on ".repeat(2000);
    let outcome = agent.invoke(vec![Message::human(long)], &thread).await.unwrap();
    assert_eq!(outcome.text(), "ok");
    let sent = &model.requests()[5].messages;
    assert!(sent.iter().any(|m| m.text().contains("<summary>\nSHORT\n</summary>")));
    // The tool result the request ended with went to a file, in the request
    // and in the saved conversation, as Python's `_clip_overflow_tail` does.
    let last = sent.last().unwrap().text();
    assert!(last.starts_with("Tool result too large, the result of this tool call c0"), "{last}");
    let saved = agent.graph().get_state(&thread).await.unwrap().unwrap().state;
    assert_eq!(saved.data["_summarization_event"]["cutoff_index"], json!(1));
    assert!(saved.data["files"].get("/large_tool_results/c0").is_some(), "{:?}", saved.data);
    let replaced = saved.messages.iter().filter(|m| m.text().starts_with("Tool result too large"));
    assert_eq!(replaced.count(), 1);

    // With nothing to summarize, the run fails as Python's does.
    let model = fake(vec![too_long()]);
    let error = create_deep_agent(model).build().unwrap().run("go").await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "Model input still does not fit after recovery; reduce input, tools, or configured output tokens."
    );
    assert!(matches!(error, langchain::Error::ContextOverflow { .. }), "{error:?}");
    assert!(error.is_context_overflow() && !error.is_retryable());
}

#[tokio::test]
async fn memory_marks_a_cache_breakpoint_for_anthropic_like_python() {
    let dir = TempDir::new();
    std::fs::write(dir.0.join("AGENTS.md"), "Use tabs.").unwrap();
    let inner = fake(vec![says("ok")]);
    let model = Arc::new(Wrapped::new(inner.clone()).named("anthropic", "claude-test"));
    let agent = create_deep_agent(model)
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .memory(["/AGENTS.md"])
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    let request = &inner.requests()[0];
    let Message::System { content_blocks, .. } = &request.messages[0] else {
        panic!("no system message: {:?}", request.messages[0]);
    };
    let Some(langchain::ContentBlock::Text { text, extras, .. }) = content_blocks.last() else {
        panic!("{content_blocks:?}");
    };
    assert!(text.contains("Use tabs."));
    assert_eq!(extras["cache_control"], json!({"type": "ephemeral"}));
}

#[tokio::test]
async fn the_task_tool_reads_like_python() {
    let model = fake(vec![
        calls(&[(
            "task",
            json!({"subagent_type": "writer", "description": "x", "prompt": "the real task"}),
        )]),
        says("ok"),
    ]);
    let agent = create_deep_agent(model.clone())
        .subagent(SubAgent::new("writer", "Writes.", ""))
        .subagent(SubAgent::new("analyst", "Analyzes.", ""))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    // Python's `_reject_unknown_keys`.
    let refused = &results(outcome.messages())[0];
    assert!(refused.starts_with("! "), "{refused}");
    assert!(
        refused.contains(
            "Unexpected argument 'prompt'; put all instructions for the subagent in `description`."
        ),
        "{refused}"
    );
    let request = &model.requests()[0];
    let task = request.tools.iter().find(|tool| tool.name == "task").unwrap();
    let general = "General-purpose agent for researching complex questions, searching for files \
        and content, and executing multi-step tasks. When you are searching for a keyword or file \
        and are not confident that you will find the right match in the first few tries use this \
        agent to perform the search for you. This agent has access to all tools as the main agent.";
    let expected = format!(
        "Launch an ephemeral subagent to handle a complex, multi-step task.\n\nAvailable agent \
         types and the tools they have access to:\n- general-purpose: {general}\n- writer: \
         Writes.\n- analyst: Analyzes.\n\nSpecify subagent_type to select the agent. Usage notes:\n"
    );
    assert!(task.description.starts_with(&expected), "{}", task.description);
    assert!(task.description.ends_with(
        "- When only general-purpose is available, use it for any complex, context-heavy task; it \
         has the same capabilities as the main agent."
    ));
    let properties = &task.parameters["properties"];
    assert_eq!(
        properties["description"]["description"],
        json!(
            "A detailed description of the task for the subagent to perform autonomously. \
             Include all necessary context and specify the expected output format."
        )
    );
    assert_eq!(
        properties["subagent_type"]["description"],
        json!(
            "The type of subagent to use. Must be one of the available agent types listed in the \
             tool description."
        )
    );
    assert_eq!(task.parameters["required"], json!(["description", "subagent_type"]));
}

#[tokio::test]
async fn task_results_read_like_python() {
    // The last reply with text, past an empty one after the final tool call.
    let found = langchain::AiMessage {
        content: vec![
            langchain::ContentBlock::text("found it  \n"),
            langchain::ContentBlock::ToolCall(langchain::ToolCall {
                id: "s1".into(),
                name: "ls".into(),
                args: json!({}),
            }),
        ],
        ..Default::default()
    };
    let worker = fake(vec![Ok(found), says("")]);
    // A refusal is reported, not raised.
    let mut refused = langchain::AiMessage::default();
    refused.response_metadata.insert("stop_reason".into(), json!("refusal"));
    refused
        .response_metadata
        .insert("stop_details".into(), json!({"category": "cyber", "explanation": "Not allowed."}));
    let refuser = fake(vec![Ok(refused)]);
    let model = fake(vec![calls(&[task("finder", "find"), task("refuser", "do it")]), says("ok")]);
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .subagent(SubAgent::new("finder", "Finds.", "").with_model(worker))
        .subagent(SubAgent::new("refuser", "Refuses.", "").with_model(refuser))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let found = results(outcome.messages());
    assert_eq!(found[0], "found it");
    assert_eq!(
        found[1],
        "The subagent stopped because a model refused the request. Category: cyber. Explanation: \
         \"Not allowed.\" Retrying the same request is unlikely to succeed; rephrase it or \
         continue without it."
    );
}

#[tokio::test]
async fn skills_are_read_once_per_thread_like_python() {
    let dir = TempDir::new();
    let write_skill = |name: &str| {
        std::fs::create_dir_all(dir.0.join(format!("skills/{name}"))).unwrap();
        let text = format!("---\nname: {name}\ndescription: Does {name}.\n---\n");
        std::fs::write(dir.0.join(format!("skills/{name}/SKILL.md")), text).unwrap();
    };
    write_skill("pdf");
    let model = fake(vec![says("one"), says("two")]);
    let agent = create_deep_agent(model.clone())
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .skills(["/skills"])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _ = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    write_skill("csv");
    let _ = agent.invoke(vec![Message::human("again")], &thread).await.unwrap();
    let prompt = model.requests()[1].messages[0].text();
    assert!(prompt.contains("pdf: Does pdf.") && !prompt.contains("csv"), "{prompt}");
    // A new conversation reads them again.
    let model = fake(vec![says("three")]);
    let agent = create_deep_agent(model.clone())
        .backend(Arc::new(FilesystemBackend::new(&dir.0).unwrap()))
        .skills(["/skills"])
        .build()
        .unwrap();
    let _ = agent.run("go").await.unwrap();
    assert!(model.requests()[0].messages[0].text().contains("csv: Does csv."));
}

#[tokio::test]
async fn summaries_keep_media_in_files_below_the_artifacts_root_like_python() {
    use deepagents::backends::CompositeBackend;
    let dir = TempDir::new();
    let files = Arc::new(FilesystemBackend::new(&dir.0).unwrap());
    let backend = CompositeBackend::new(files).with_artifacts_root("/artifacts").unwrap();
    let mut replies: Vec<_> = (0..3).map(|_| calls(&[("ls", json!({}))])).collect();
    replies.extend([says("SHORT"), says("ok")]);
    let model = fake(replies);
    let agent = create_deep_agent(model.clone())
        .backend(Arc::new(backend))
        .summarize_at(Some(1))
        .build()
        .unwrap();
    let image = Message::Human {
        content: vec![
            langchain::ContentBlock::text("remember this"),
            langchain::ContentBlock::from_base64("image/png", "aGk="),
        ],
        name: None,
        id: None,
        additional_kwargs: serde_json::Map::new(),
        response_metadata: serde_json::Map::new(),
    };
    let outcome = agent.invoke(vec![image], &RunConfig::default()).await.unwrap();
    assert_eq!(outcome.text(), "ok");
    // `sha256(b"hi")[:16]`, below the artifacts root.
    let media = "/artifacts/conversation_history/media/8f434346648f6b96.png";
    assert_eq!(std::fs::read(dir.0.join(&media[1..])).unwrap(), b"hi");
    let reference = format!("<image url=\"{media}\" />");
    let history = std::fs::read_dir(dir.0.join("artifacts/conversation_history"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "md"))
        .unwrap();
    let text = std::fs::read_to_string(&history).unwrap();
    assert!(text.contains(&reference), "{text}");
    let requests = model.requests();
    assert!(requests[3].messages[0].text().contains(&reference));
    // The summary is marked as Python's `add_notification_metadata` marks it.
    let summary = requests[4].messages.iter().find(|m| m.text().contains("SHORT")).unwrap();
    let Message::Human { additional_kwargs, .. } = summary else { panic!("{summary:?}") };
    assert_eq!(additional_kwargs["lc_source"], json!("summarization"));
    assert!(summary.text().contains("saved to /artifacts/conversation_history/session_"));
}
