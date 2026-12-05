//! Human review of tool calls: the `respond` decision and per-call interrupts.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Ask {
    n: i64,
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall { id: id.into(), name: name.into(), args })
}

fn script() -> Vec<Result<AiMessage>> {
    vec![
        Ok(AiMessage {
            content: vec![
                call("1", "wipe", json!({"n": 1})),
                call("2", "echo", json!({"n": 2})),
                call("3", "wipe", json!({"n": 3})),
                call("4", "wipe", json!({"n": 4})),
            ],
            stop_reason: Some(StopReason::ToolUse),
            ..Default::default()
        }),
        Ok(AiMessage {
            content: vec![ContentBlock::text("ok")],
            stop_reason: Some(StopReason::EndTurn),
            ..Default::default()
        }),
    ]
}

fn setup() -> (Arc<AtomicUsize>, AgentBuilder) {
    let model = Arc::new(FakeChatModel::new(script()));
    let wipes = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wipes);
    let wipe = FnTool::new("wipe", "Deletes.", move |x: Ask| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(format!("wiped {}", x.n)) }
    })
    .unwrap();
    let echo = FnTool::new("echo", "Echoes.", |x: Ask| async move { Ok(x.n.to_string()) });
    let agent = Agent::builder(model)
        .tool(wipe)
        .tool(echo.unwrap())
        .approve_tools(["wipe"])
        .checkpointer(Arc::new(InMemorySaver::new()));
    (wipes, agent)
}

fn results(outcome: &AgentOutcome) -> Vec<(String, String, bool)> {
    let mut results: Vec<_> = outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), t.content.clone(), t.is_error)),
            _ => None,
        })
        .collect();
    results.sort();
    results
}

#[tokio::test]
async fn a_response_replaces_the_tool_result() {
    let (wipes, agent) = setup();
    let agent = agent.approve_by_interrupt().build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.approve.len(), 3);
    assert_eq!(request.approve[1].tool_call_id, "3");
    assert!(request.approve[0].allowed_decisions.contains(&DecisionKind::Respond));

    // A response needs a message.
    let empty = Decision::Respond { message: " ".into() };
    let decisions = vec![Decision::Approve, empty, Decision::Approve];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    assert!(outcome.interrupts[0].problem.as_deref().unwrap().contains("message"));

    let respond = Decision::Respond { message: "it is already clean".into() };
    let decisions = vec![respond, Decision::Approve, Decision::Reject { message: "no".into() }];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
    let results = results(&outcome);
    assert_eq!(results[0], ("1".into(), "it is already clean".into(), false));
    assert_eq!(results[2], ("3".into(), "wiped 3".into(), false));
    assert_eq!(results[3], ("4".into(), "denied: no".into(), true));
}

#[tokio::test]
async fn responses_can_be_disallowed() {
    let (wipes, agent) = setup();
    let agent = agent
        .approve_tool_with("wipe", &[DecisionKind::Approve, DecisionKind::Reject])
        .approve_by_interrupt()
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let id = outcome.approvals()[0].0.clone();
    let respond = Decision::Respond { message: "done".into() };
    let decisions = vec![respond, Decision::Approve, Decision::Approve];
    let outcome = agent.decide([(id, decisions)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Interrupted, 0));
    assert!(outcome.interrupts[0].problem.as_deref().unwrap().contains("Respond"));
}

#[tokio::test]
async fn per_call_mode_asks_about_each_call_on_its_own() {
    let (wipes, agent) = setup();
    let agent = agent.approve_by_interrupt_with(InterruptMode::PerCall).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    let approvals = outcome.approvals();
    assert_eq!(approvals.len(), 3);
    assert!(approvals.iter().all(|(_, request)| request.approve.len() == 1));
    let id_of = |call: &str| {
        approvals
            .iter()
            .find(|(_, request)| request.approve[0].tool_call_id == call)
            .map(|(id, _)| id.clone())
            .unwrap()
    };
    let (first, third, fourth) = (id_of("1"), id_of("3"), id_of("4"));

    // Answering one call runs it; the others stay open.
    let outcome = agent.decide_each([(first, Decision::Approve)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Interrupted, 1));
    assert_eq!(outcome.approvals().len(), 2);

    // A refused answer keeps the question open.
    let edit = Decision::Edit { args: json!({"n": 30}) };
    let wrong = vec![Decision::Approve, Decision::Approve];
    let outcome = agent.decide([(third.clone(), wrong)], &thread).await.unwrap();
    assert_eq!(outcome.approvals().len(), 2);
    assert!(outcome.interrupts.iter().any(|open| open.problem.is_some()));

    // A list of one decision is accepted too.
    let respond = Decision::Respond { message: "skipped".into() };
    let outcome =
        agent.decide([(third, vec![edit]), (fourth, vec![respond])], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "ok"));
    assert_eq!(wipes.load(Ordering::SeqCst), 2);
    let results = results(&outcome);
    assert_eq!(results.len(), 4);
    assert_eq!(results[0], ("1".into(), "wiped 1".into(), false));
    assert!(results[2].1.ends_with("wiped 30"));
    assert_eq!(results[3], ("4".into(), "skipped".into(), false));
}
