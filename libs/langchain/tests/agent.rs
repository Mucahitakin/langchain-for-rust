//! Agent behaviour with a scripted model.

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
struct Add {
    a: i64,
    b: i64,
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall { id: id.into(), name: name.into(), args })
}

fn reply(content: Vec<ContentBlock>, stop: StopReason) -> Result<AiMessage> {
    let usage = Some(Usage { input_tokens: 10, output_tokens: 5, cached_input_tokens: 0 });
    Ok(AiMessage { content, stop_reason: Some(stop), usage, ..Default::default() })
}

fn setup(replies: Vec<Result<AiMessage>>) -> (Arc<FakeChatModel>, Arc<AtomicUsize>, AgentBuilder) {
    let model = Arc::new(FakeChatModel::new(replies));
    let wipes = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wipes);
    let add = FnTool::new("add", "Adds.", |x: Add| async move { Ok((x.a + x.b).to_string()) });
    let wipe = FnTool::new("wipe", "Deletes everything.", move |_: Value| {
        counter.fetch_add(1, Ordering::SeqCst);
        async { Ok("gone".into()) }
    });
    // `Value` has no object schema, so `wipe` needs a real argument type.
    assert!(wipe.is_err());
    let counter = Arc::clone(&wipes);
    let wipe = FnTool::new("wipe", "Deletes everything.", move |_: Add| {
        counter.fetch_add(1, Ordering::SeqCst);
        async { Ok("gone".into()) }
    })
    .unwrap()
    .with_approval();
    let agent = Agent::builder(model.clone()).system("Be exact.").tool(add.unwrap()).tool(wipe);
    (model, wipes, agent)
}

fn results(outcome: &AgentOutcome) -> Vec<(&str, &str, bool)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.as_str(), t.content.as_str(), t.is_error)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn answers_every_call_in_order() {
    let broken = ContentBlock::tool_call_from_raw("3".into(), "add".into(), "{".into());
    let (model, _, agent) = setup(vec![
        reply(
            vec![
                call("1", "add", json!({"a": 2, "b": 3})),
                call("2", "add", json!({"a": "x"})),
                broken,
                call("4", "rm_rf", json!({})),
            ],
            StopReason::ToolUse,
        ),
        reply(vec![ContentBlock::text("5")], StopReason::EndTurn),
    ]);
    let outcome = agent.build().unwrap().run("2+3?").await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "5"));
    assert_eq!(outcome.usage().total(), 30);
    let results = results(&outcome);
    assert_eq!(results[0], ("1", "5", false));
    assert_eq!(results.iter().map(|r| r.0).collect::<Vec<_>>(), ["1", "2", "3", "4"]);
    assert!(results[1..].iter().all(|r| r.2));
    assert_eq!(model.requests()[1].messages.len(), 7);
}

struct Policy;

#[async_trait::async_trait]
impl ToolApprover for Policy {
    async fn review(&self, call: &ToolCall) -> Result<Approval> {
        let allowed = call.args["a"] == 1;
        Ok(if allowed { Approval::Allow } else { Approval::Deny("a must be 1".into()) })
    }
}

#[tokio::test]
async fn sensitive_tools_run_only_when_approved() {
    let script = || {
        vec![
            reply(
                vec![
                    call("1", "wipe", json!({"a": 1, "b": 0})),
                    call("2", "wipe", json!({"a": 2, "b": 0})),
                ],
                StopReason::ToolUse,
            ),
            reply(vec![ContentBlock::text("ok")], StopReason::EndTurn),
        ]
    };
    let (_, wipes, agent) = setup(script());
    let outcome = agent.build().unwrap().run("go").await.unwrap();
    assert!(results(&outcome).iter().all(|r| r.2));
    assert_eq!(wipes.load(Ordering::SeqCst), 0);

    let (_, wipes, agent) = setup(script());
    let outcome = agent.approver(Arc::new(Policy)).build().unwrap().run("go").await.unwrap();
    assert_eq!(results(&outcome), [("1", "gone", false), ("2", "denied: a must be 1", true)]);
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn never_runs_calls_from_unfinished_replies() {
    for (stop, finish) in
        [(StopReason::MaxTokens, Finish::Truncated), (StopReason::Refusal, Finish::Refused)]
    {
        let (_, _, agent) =
            setup(vec![reply(vec![call("1", "add", json!({"a": 1, "b": 1}))], stop)]);
        let outcome = agent.build().unwrap().run("go").await.unwrap();
        assert_eq!(outcome.finish, finish);
        assert!(results(&outcome).is_empty());
    }
}

#[tokio::test]
async fn stops_at_the_limits() {
    let endless = || {
        (0..20)
            .map(|_| reply(vec![call("1", "add", json!({"a": 1, "b": 1}))], StopReason::ToolUse))
            .collect()
    };
    let (model, _, agent) = setup(endless());
    let limits = AgentLimits { max_turns: 3, ..Default::default() };
    let outcome = agent.limits(limits).build().unwrap().run("go").await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::TurnLimit, 3));

    let (model, _, agent) = setup(endless());
    let limits = AgentLimits { max_total_tokens: Some(30), ..Default::default() };
    let outcome = agent.limits(limits).build().unwrap().run("go").await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::TokenLimit, 2));
}

#[tokio::test]
async fn saved_conversations_continue_with_a_fresh_system_prompt() {
    let text = |t: &str| reply(vec![ContentBlock::text(t)], StopReason::EndTurn);
    let (model, _, agent) = setup(vec![text("one"), text("two")]);
    let agent = agent.checkpointer(Arc::new(InMemorySaver::new())).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _ = agent.invoke(vec![Message::human("first")], &thread).await.unwrap();
    let outcome = agent.invoke(vec![Message::human("second")], &thread).await.unwrap();
    assert_eq!(outcome.usage().total(), 15);
    assert_eq!(outcome.state.thread.usage.total(), 30);
    let sent: Vec<_> = model.requests()[1].messages.iter().map(Message::text).collect();
    assert_eq!(sent, ["Be exact.", "first", "one", "second"]);
}

fn wiping() -> Vec<Result<AiMessage>> {
    vec![
        reply(
            vec![
                call("1", "wipe", json!({"a": 1, "b": 0})),
                call("2", "add", json!({"a": 1, "b": 1})),
                call("3", "wipe", json!({"a": 3, "b": 0})),
                call("4", "wipe", json!({"a": 4, "b": 0})),
            ],
            StopReason::ToolUse,
        ),
        reply(vec![ContentBlock::text("ok")], StopReason::EndTurn),
    ]
}

#[tokio::test]
async fn people_can_approve_edit_and_reject() {
    let (model, wipes, agent) = setup(wiping());
    let agent =
        agent.approve_by_interrupt().checkpointer(Arc::new(InMemorySaver::new())).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.approve.len(), 3);

    // One decision for three calls must not approve anything.
    let outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Interrupted, 0));
    assert!(outcome.interrupts[0].problem.is_some());

    let decisions = vec![
        Decision::Approve,
        Decision::Edit { args: json!({"a": 9, "b": 9}) },
        Decision::Reject { message: "no".into() },
    ];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::Completed, 2));
    let results = results(&outcome);
    assert_eq!(results[..2], [("1", "gone", false), ("2", "2", false)]);
    assert!(results[2].1.contains(r#"{"a":9,"b":9}"#) && results[2].1.ends_with("gone"));
    assert_eq!(results[3], ("4", "denied: no", true));
    assert_eq!(wipes.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn writing_something_else_cancels_open_calls() {
    let (model, wipes, agent) = setup(wiping());
    let agent =
        agent.approve_by_interrupt().checkpointer(Arc::new(InMemorySaver::new())).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _ = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let outcome = agent.invoke(vec![Message::human("stop")], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Completed, 0));
    let sent = &model.requests()[1].messages;
    assert!(sent[3..7].iter().all(|m| matches!(m, Message::Tool(t) if t.is_error)));
    assert_eq!(sent[7].text(), "stop");
}

#[tokio::test]
async fn approval_by_interrupt_without_a_checkpointer_runs_nothing() {
    let (_, wipes, agent) = setup(wiping());
    assert!(agent.approve_by_interrupt().build().unwrap().run("go").await.is_err());
    assert_eq!(wipes.load(Ordering::SeqCst), 0);
}

#[test]
fn duplicate_tools_are_rejected() {
    let (_, _, agent) = setup(vec![]);
    let again = FnTool::new("add", "", |_: Add| async { Ok(String::new()) }).unwrap();
    assert!(agent.tool(again).build().is_err());
}

#[tokio::test]
async fn reviewers_are_limited_to_the_allowed_decisions() {
    let (_, wipes, agent) = setup(wiping());
    let only = [DecisionKind::Approve, DecisionKind::Reject];
    let agent = agent
        .approve_tool_with("wipe", &only)
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("go")], &thread).await.unwrap();
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.approve[0].allowed_decisions, only);

    let edit = Decision::Edit { args: json!({"a": 9, "b": 9}) };
    let decisions = vec![Decision::Approve, edit, Decision::Approve];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Interrupted, 0));
    assert!(outcome.interrupts[0].problem.as_deref().unwrap().contains("Edit"));

    let reject = Decision::Reject { message: "no".into() };
    let decisions = vec![Decision::Approve, reject.clone(), reject];
    let outcome = agent.decide([(id.clone(), decisions)], &thread).await.unwrap();
    assert_eq!((outcome.finish, wipes.load(Ordering::SeqCst)), (Finish::Completed, 1));
}

#[tokio::test]
async fn tools_report_progress_to_the_stream() {
    use futures::StreamExt;
    use langgraph::{EventKind, StreamItem, StreamMode};

    let model = Arc::new(FakeChatModel::new([
        reply(vec![call("7", "slow", json!({"a": 1, "b": 2}))], StopReason::ToolUse),
        reply(vec![ContentBlock::text("done")], StopReason::EndTurn),
    ]));
    let slow =
        FnAgentTool::new("slow", "Works slowly.", |_: Add, runtime: ToolRuntime| async move {
            runtime.progress(json!({"percent": 50}))?;
            Ok("finished".to_owned())
        })
        .unwrap();
    let agent = Agent::builder(model).agent_tool(Arc::new(slow)).build().unwrap();
    let input = Agent::input(vec![Message::human("go")]);
    let mut stream = agent.stream(input, &RunConfig::default(), &[StreamMode::Tools]);
    let mut progress = Vec::new();
    while let Some(item) = stream.next().await {
        if let StreamItem::Event(event) = item.unwrap()
            && let EventKind::ToolProgress { tool_call_id, data } = event.kind
        {
            progress.push((tool_call_id, data));
        }
    }
    assert_eq!(progress, [("7".to_owned(), json!({"percent": 50}))]);
}
