//! Scripts that start subagents.

#![cfg(feature = "dynamic-subagents")]
#![allow(clippy::unwrap_used, clippy::panic)]

mod common;

use std::sync::Arc;

use common::*;
use deepagents::middleware::DynamicSubAgents;
use deepagents::*;
use langchain::agents::{Decision, Finish};
use langchain::testing::FakeChatModel;
use langgraph::{InMemorySaver, RunConfig};
use serde_json::json;

fn eval(code: &str) -> langchain::Result<langchain::AiMessage> {
    calls(&[("eval", json!({ "code": code }))])
}

/// Runs one script with a subagent `w` that answers with `replies`.
async fn script(
    code: &str,
    replies: Vec<langchain::Result<langchain::AiMessage>>,
) -> (String, Arc<FakeChatModel>) {
    let worker = fake(replies);
    let agent = create_deep_agent(fake(vec![eval(code), says("done")]))
        .without_general_purpose()
        .subagent(SubAgent::new("w", "Works.", "").with_model(worker.clone()))
        .dynamic_subagents()
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    (results(outcome.messages()).remove(0), worker)
}

#[tokio::test]
async fn subagents_run_in_parallel_and_return_answers() {
    let code = r#"
        const parts = ["a", "b", "c"];
        const answers = await Promise.all(parts.map((p) => task("w", `do ${p}`)));
        return { count: answers.length, joined: answers.join("|") };
    "#;
    let (result, worker) = script(code, vec![says("x"), says("x"), says("x")]).await;
    assert_eq!(result, r#"{"count":3,"joined":"x|x|x"}"#);
    let mut asked: Vec<String> =
        worker.requests().iter().map(|r| r.messages.last().unwrap().text()).collect();
    asked.sort();
    assert_eq!(asked, ["do a", "do b", "do c"]);
}

#[tokio::test]
async fn failures_can_be_caught_and_the_sandbox_is_closed() {
    let code = r#"
        let caught = "";
        try { await task("nobody", "x"); } catch (e) { caught = e.message; }
        try { task = null; } catch (e) {}
        return [caught.includes("unknown subagent"), typeof Date, typeof Math.random,
                typeof task, typeof require, typeof fetch].join(",");
    "#;
    let (result, _) = script(code, vec![]).await;
    assert_eq!(result, "true,undefined,undefined,function,undefined,undefined");
}

#[tokio::test]
async fn limits_stop_scripts() {
    let (result, _) = script("while (true) {}", vec![]).await;
    assert!(result.starts_with("! the script failed") && result.contains("loop"), "{result}");

    let (result, _) = script("function f() { return f(); } f();", vec![]).await;
    assert!(result.starts_with("! the script failed"), "{result}");

    let (result, _) = script("await new Promise(() => {});", vec![]).await;
    assert!(result.contains("never finishes"), "{result}");

    let (result, _) = script("syntax error here", vec![]).await;
    assert!(result.starts_with("! the script failed"), "{result}");

    let code = "for (let i = 0; i < 65; i++) task('w', 'x'); return 1;";
    let (result, worker) = script(code, vec![]).await;
    assert!(result.contains("at most 64"), "{result}");
    assert!(worker.requests().is_empty());
}

#[tokio::test]
async fn a_question_pauses_the_script_and_finished_subagents_are_not_run_again() {
    let worker = fake(vec![
        says("A"),
        calls(&[("write_file", json!({"file_path": "/b", "content": "B"}))]),
        says("B"),
    ]);
    let code =
        r#"const a = await task("w", "one"); const b = await task("w", "two"); return a + b;"#;
    let agent = create_deep_agent(fake(vec![eval(code), says("done")]))
        .without_general_purpose()
        .subagent(SubAgent::new("w", "Works.", "").with_model(worker.clone()))
        .dynamic_subagents()
        .approve_tools(["write_file"])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![langchain::Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    let [(id, _)] = &outcome.approvals()[..] else { panic!("expected one request") };

    let outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(results(outcome.messages())[0], "AB");
    assert_eq!(contents(&outcome.state.data["files"]), json!({"/b": "B"}));
    // "one" was answered once; the rerun used the saved answer.
    assert_eq!(worker.requests().len(), 3);
}

#[test]
fn needs_subagents() {
    assert!(DynamicSubAgents::new(Vec::new()).is_err());
}

#[tokio::test]
async fn long_computations_end_at_the_time_limit() {
    let code = r#"
        for (let i = 0; i < 99999; i++) { (() => { for (let j = 0; j < 99999; j++) {} })(); }
        [1, 2, 3].map(() => { for (let j = 0; j < 99999; j++) {} });
        return "finished";
    "#;
    let dynamic = |agent: langchain::agents::Agent| {
        DynamicSubAgents::new([("w".to_owned(), "Works.".to_owned(), agent)])
            .unwrap()
            .with_timeout(std::time::Duration::from_millis(300))
    };
    let worker = create_deep_agent(fake(vec![])).without_general_purpose().build().unwrap();
    let agent = create_deep_agent(fake(vec![eval(code), says("done")]))
        .without_general_purpose()
        .middleware(dynamic(worker))
        .build()
        .unwrap();
    let started = std::time::Instant::now();
    let outcome = agent.run("go").await.unwrap();
    let result = results(outcome.messages()).remove(0);
    assert!(result.contains("ran out of time"), "{result}");
    assert!(started.elapsed() < std::time::Duration::from_secs(5));
}
