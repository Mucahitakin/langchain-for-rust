//! Teams of agents with scripted models.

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

fn call(id: &str, name: &str, args: Value) -> Result<AiMessage> {
    let call = ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    });
    reply(vec![call], StopReason::ToolUse)
}

fn text(text: &str) -> Result<AiMessage> {
    reply(vec![ContentBlock::text(text)], StopReason::EndTurn)
}

fn reply(content: Vec<ContentBlock>, stop: StopReason) -> Result<AiMessage> {
    let usage = Some(Usage { input_tokens: 10, output_tokens: 5, ..Usage::default() });
    Ok(AiMessage { content, stop_reason: Some(stop), usage, ..Default::default() })
}

fn model(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn tool_results(messages: &[Message]) -> Vec<(&str, &str, bool)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.name.as_str(), t.content.as_str(), t.is_error)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn an_agent_is_a_tool_on_a_fresh_conversation() {
    let inner = model(vec![text("42")]);
    let math = Agent::builder(inner.clone()).build().unwrap();
    let tool = agent_as_tool("math", "Does arithmetic.", math).unwrap();
    let outer = model(vec![call("1", "math", json!({"task": "6*7?"})), text("It is 42.")]);
    let agent = Agent::builder(outer.clone()).agent_tool(tool).build().unwrap();
    let outcome = agent.run("What is 6*7?").await.unwrap();

    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "It is 42."));
    assert_eq!(tool_results(outcome.messages()), [("math", "42", false)]);
    // Only the task, not the caller's conversation.
    let sent = &inner.requests()[0].messages;
    assert_eq!((sent.len(), sent[0].text().as_str()), (1, "6*7?"));
    // Tokens of all three calls; model calls only of the caller.
    assert_eq!(outcome.usage().total(), 45);
    assert_eq!(outcome.state.run.model_calls, 2);
}

fn worker(replies: Vec<Result<AiMessage>>) -> (Arc<FakeChatModel>, AgentBuilder) {
    #[derive(Deserialize, JsonSchema)]
    struct City {
        city: String,
    }
    let weather = FnTool::new("weather", "Weather of a city.", |x: City| async move {
        Ok(format!("sunny in {}", x.city))
    });
    let model = model(replies);
    (model.clone(), Agent::builder(model).tool(weather.unwrap()))
}

#[tokio::test]
async fn a_supervisor_delegates_and_gets_control_back() {
    let (worker_model, builder) =
        worker(vec![call("w1", "weather", json!({"city": "Oslo"})), text("Sunny in Oslo.")]);
    let lead = model(vec![call("s1", "transfer_to_weather", json!({})), text("It is sunny.")]);
    let team = Supervisor::new(
        lead.clone(),
        [("weather", "Knows the weather.", builder.build().unwrap())],
    )
    .build()
    .unwrap();
    let outcome = team.run("Weather in Oslo?").await.unwrap();

    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "It is sunny."));
    assert_eq!(active_agent(&outcome.state), Some("supervisor"));
    // The worker continues the conversation after the handoff.
    let sent = &worker_model.requests()[0].messages;
    assert_eq!(tool_results(sent), [("transfer_to_weather", "transferred to weather", false)]);
    // The lead sees all the worker did, then that it has control again.
    let sent = &lead.requests()[1].messages;
    let results = tool_results(sent);
    assert_eq!(results[1], ("weather", "sunny in Oslo", false));
    assert_eq!(results[2].0, "transfer_back_to_supervisor");
    assert_eq!(sent[sent.len() - 3].text(), "Sunny in Oslo.");
    assert_eq!(outcome.state.run.model_calls, 4);
    assert_eq!(outcome.usage().total(), 60);
}

#[tokio::test]
async fn a_supervisor_can_get_only_the_last_message() {
    let (_, builder) =
        worker(vec![call("w1", "weather", json!({"city": "Oslo"})), text("Sunny in Oslo.")]);
    let lead = model(vec![call("s1", "transfer_to_weather", json!({})), text("It is sunny.")]);
    let team = Supervisor::new(lead.clone(), [("weather", "Weather.", builder.build().unwrap())])
        .output_mode(OutputMode::LastMessage)
        .build()
        .unwrap();
    let outcome = team.run("Weather in Oslo?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let sent = &lead.requests()[1].messages;
    let names: Vec<&str> = tool_results(sent).iter().map(|r| r.0).collect();
    assert_eq!(names, ["transfer_to_weather", "transfer_back_to_supervisor"]);
    // After the system prompt, the question, and the handoff.
    assert_eq!(sent[4].text(), "Sunny in Oslo.");
}

#[tokio::test]
async fn names_are_checked() {
    let agent = || Agent::builder(model(vec![])).build().unwrap();
    let lead = model(vec![]);
    let same = Supervisor::new(lead.clone(), [("a", "", agent()), ("a", "", agent())]);
    assert!(same.build().is_err());
    assert!(Supervisor::new(lead, [("supervisor", "", agent())]).build().is_err());
    assert!(Swarm::new([("a", agent())]).default_agent("b").build().is_err());
    assert!(Swarm::new(Vec::<(String, Agent)>::new()).build().is_err());
}

fn member(replies: Vec<Result<AiMessage>>, to: &str) -> (Arc<FakeChatModel>, Agent) {
    let model = model(replies);
    let handoff = create_handoff_tool(to, format!("Hands the user to {to}.")).unwrap();
    (model.clone(), Agent::builder(model).agent_tool(handoff).build().unwrap())
}

#[tokio::test]
async fn a_swarm_continues_with_the_last_active_agent() {
    let (alice_model, alice) = member(vec![call("a1", "transfer_to_bob", json!({}))], "bob");
    let (bob_model, bob) = member(vec![text("Bob here."), text("Bob again.")], "alice");
    let team = Swarm::new([("alice", alice), ("bob", bob)])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();

    let outcome = team.invoke(vec![Message::human("hi")], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "Bob here."));
    assert_eq!(active_agent(&outcome.state), Some("bob"));
    assert_eq!(
        tool_results(outcome.messages()),
        [("transfer_to_bob", "transferred to bob", false)]
    );
    assert_eq!(outcome.state.run.tool_calls["transfer_to_bob"], 1);
    assert_eq!(outcome.usage().total(), 30);

    let outcome = team.invoke(vec![Message::human("still there?")], &thread).await.unwrap();
    assert_eq!(outcome.text(), "Bob again.");
    assert_eq!((alice_model.requests().len(), bob_model.requests().len()), (1, 2));
    assert_eq!(bob_model.requests()[1].messages.len(), 5);
}

#[tokio::test]
async fn a_handoff_to_an_unknown_agent_is_an_error_for_the_model() {
    let (_, alice) =
        member(vec![call("a1", "transfer_to_carol", json!({})), text("Sorry, no Carol.")], "carol");
    let (_, bob) = member(vec![], "alice");
    let team = Swarm::new([("alice", alice), ("bob", bob)]).build().unwrap();
    let outcome = team.run("hi").await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "Sorry, no Carol."));
    let [(name, content, true)] = tool_results(outcome.messages())[..] else {
        panic!("expected one failed call")
    };
    assert_eq!(name, "transfer_to_carol");
    assert!(content.contains("no agent `carol`") && content.contains("alice, bob"));

    // Alone, an agent cannot hand over.
    let (_, alone) = member(vec![call("1", "transfer_to_bob", json!({})), text("ok")], "bob");
    let outcome = alone.run("hi").await.unwrap();
    assert!(tool_results(outcome.messages())[0].2);
}

#[tokio::test]
async fn other_calls_of_a_handoff_reply_are_answered() {
    let calls = vec![
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "a1".into(),
            name: "transfer_to_bob".into(),
            args: json!({}),
        }),
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "a2".into(),
            name: "nothing".into(),
            args: json!({}),
        }),
    ];
    let (_, alice) = member(vec![reply(calls, StopReason::ToolUse)], "bob");
    let (bob_model, bob) = member(vec![text("Bob here.")], "alice");
    let team = Swarm::new([("alice", alice), ("bob", bob)]).build().unwrap();
    let outcome = team.run("hi").await.unwrap();
    assert_eq!(outcome.text(), "Bob here.");
    let sent = &bob_model.requests()[0].messages;
    let results = tool_results(sent);
    assert_eq!(results.len(), 2);
    assert!(!results[0].2 && results[1].2);
}

#[tokio::test]
async fn an_interrupt_in_a_worker_resumes_in_the_worker() {
    #[derive(Deserialize, JsonSchema)]
    struct Target {
        what: String,
    }
    let wipes = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&wipes);
    let wipe = FnTool::new("wipe", "Deletes.", move |x: Target| {
        counter.fetch_add(1, Ordering::SeqCst);
        async move { Ok(format!("{} gone", x.what)) }
    })
    .unwrap()
    .with_approval();
    let worker_model = model(vec![call("w1", "wipe", json!({"what": "logs"})), text("Wiped.")]);
    let cleaner = Agent::builder(worker_model.clone()).tool(wipe).approve_by_interrupt().build();
    let lead = model(vec![call("s1", "transfer_to_cleaner", json!({})), text("All clean.")]);
    let team = Supervisor::new(lead.clone(), [("cleaner", "Deletes things.", cleaner.unwrap())])
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();

    let outcome = team.invoke(vec![Message::human("clean up")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    let [(id, request)] = &outcome.approvals()[..] else { panic!("expected one request") };
    assert_eq!(request.action_requests[0].name, "wipe");
    assert_eq!(wipes.load(Ordering::SeqCst), 0);

    let outcome = team.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "All clean."));
    assert_eq!(wipes.load(Ordering::SeqCst), 1);
    // Nothing that had finished ran again.
    assert_eq!((lead.requests().len(), worker_model.requests().len()), (2, 2));
    assert!(tool_results(outcome.messages()).contains(&("wipe", "logs gone", false)));
}

#[tokio::test]
async fn questions_of_an_agent_tool_pause_the_caller() {
    let (inner, builder) =
        worker(vec![call("w1", "weather", json!({"city": "Rome"})), text("Hot.")]);
    let weather = builder.approve_tools(["weather"]).approve_by_interrupt().build().unwrap();
    let tool = agent_as_tool("forecast", "Forecasts.", weather).unwrap();
    let outer = model(vec![call("1", "forecast", json!({"task": "Rome?"})), text("Hot in Rome.")]);
    let agent = Agent::builder(outer.clone())
        .agent_tool(tool)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("Rome?")], &thread).await.unwrap();
    let [(id, _)] = &outcome.approvals()[..] else { panic!("expected one request") };
    let outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "Hot in Rome."));
    assert_eq!(tool_results(outcome.messages()), [("forecast", "Hot.", false)]);
    assert_eq!((outer.requests().len(), inner.requests().len()), (2, 2));
}
