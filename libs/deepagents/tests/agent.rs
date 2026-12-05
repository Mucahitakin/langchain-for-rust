//! Subagents, context management, skills, and commands.

#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::Arc;

use common::*;
use deepagents::backends::{FilesystemBackend, LocalShellBackend};
use deepagents::middleware::{AsyncStatus, AsyncTaskInfo};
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
        .build()
        .unwrap();
    let outcome = agent.run("secret plan").await.unwrap();
    assert_eq!(outcome.state.data["files"], json!({"/out": "result"}));
    let results = results(outcome.messages());
    assert_eq!(results[1], "written");
    assert!(results[2].contains("general-purpose, writer"));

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
    assert_eq!(open[0].1.approve[0].args["file_path"], "/a");

    let outcome = agent.decide([(open[0].0.clone(), vec![Decision::Approve])], &thread).await;
    let outcome = outcome.unwrap();
    assert_eq!(outcome.interrupts.len(), 1);
    let reject = vec![Decision::Reject { message: "no".into() }];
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

    let mut replies: Vec<_> = (0..4).map(|_| calls(&[("ls", json!({}))])).collect();
    replies.extend([says("SHORT"), says("ok")]);
    let model = fake(replies);
    let agent = create_deep_agent(model.clone()).summarize_at(Some(1)).build().unwrap();
    let outcome = agent.run("remember the number 7").await.unwrap();
    let files = outcome.state.data["files"].as_object().unwrap();
    let (path, history) = files.iter().next().unwrap();
    assert!(history.as_str().unwrap().contains("remember the number 7"));
    let first = outcome.messages()[0].text();
    assert!(first.contains("SHORT") && first.contains(path.as_str()));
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
async fn commands_need_approval_and_see_no_secrets() {
    let dir = TempDir::new();
    let print = if cfg!(windows) { "cd && set" } else { "pwd && env" };
    let run = |command: &str| calls(&[("execute", json!({ "command": command }))]);
    let script = || vec![run(print), run("exit 3"), says("ok")];
    let shell = Arc::new(LocalShellBackend::new(&dir.0).unwrap());
    let agent = create_deep_agent(fake(script())).backend(shell.clone()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert!(results(outcome.messages()).iter().all(|r| r.starts_with("! denied")));

    let agent = create_deep_agent(fake(script()))
        .backend(shell)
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
    assert!(results[0].contains(dir.0.file_name().unwrap().to_str().unwrap()), "{}", results[0]);
    // Cargo sets this for the test itself.
    assert!(std::env::var_os("CARGO_MANIFEST_DIR").is_some());
    assert!(!results[0].contains("CARGO_MANIFEST_DIR"));
    assert_eq!(results[1], "! \n[exit code: 3]");
}

#[test]
fn commands_and_the_programs_they_start_are_stopped_after_a_while() {
    let shell = deepagents::execute::UnsandboxedShell::new(std::env::temp_dir())
        .with_timeout(std::time::Duration::from_millis(300));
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
    let agent = create_deep_agent(model)
        .without_general_purpose()
        .subagent(
            SubAgent::new("forked", "Continues.", "SUB").with_model(worker.clone()).with_fork(),
        )
        .build()
        .unwrap();
    let outcome = agent.run("the secret plan").await.unwrap();
    assert_eq!(results(outcome.messages())[1], "done there");
    let sent = &worker.requests()[0].messages;
    let texts: Vec<String> = sent.iter().map(Message::text).collect();
    assert!(texts.iter().any(|t| t == "the secret plan"), "{texts:?}");
    assert_eq!(texts.last().unwrap(), "go on");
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
    assert_eq!(request.approve[0].allowed_decisions, [DecisionKind::Approve, DecisionKind::Reject]);

    let reject = Decision::Reject { message: String::new() };
    let outcome = agent.decide([(id.clone(), vec![reject])], &thread).await.unwrap();
    let last = results(outcome.messages()).pop().unwrap();
    assert!(last.contains("Do not retry it unless the user asks"), "{last}");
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
