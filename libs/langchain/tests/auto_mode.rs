//! Auto mode: a decision model blocks risky tool calls, with scripted models.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, Input, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Path {
    path: String,
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn call(id: &str, name: &str, args: Value) -> Result<AiMessage> {
    let call = ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    });
    Ok(AiMessage {
        content: vec![call],
        stop_reason: Some(StopReason::ToolUse),
        ..Default::default()
    })
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn verdict(probability: f64, reason: &str) -> Result<AiMessage> {
    says(&json!({ "probability": probability, "reason": reason }).to_string())
}

/// A tool that counts its calls.
fn counted(name: &str, description: &str, runs: &Arc<AtomicUsize>) -> FnTool {
    let runs = Arc::clone(runs);
    FnTool::new(name, description, move |input: Path| {
        let runs = Arc::clone(&runs);
        async move {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(format!("done with {}", input.path))
        }
    })
    .unwrap()
}

/// An agent with `delete_file` (reviewed) and `read_file` (not reviewed),
/// whose model first calls `tool` and then answers.
fn reviewed_agent(
    tool: &str,
    classifier: Arc<FakeChatModel>,
    configure: impl FnOnce(AutoMode) -> AutoMode,
) -> (Agent, Arc<AtomicUsize>) {
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![call("c1", tool, json!({ "path": "/backups" })), says("Done.")]);
    let auto = configure(AutoMode::new(classifier, ["delete_file"]).unwrap());
    let agent = Agent::builder(model)
        .tool(counted("delete_file", "Deletes a file. Cannot be undone.", &runs))
        .tool(counted("read_file", "Reads a file.", &runs))
        .middleware(auto)
        .build()
        .unwrap();
    (agent, runs)
}

fn tool_result(outcome: &AgentOutcome) -> &ToolMessage {
    outcome
        .messages()
        .iter()
        .find_map(|m| match m {
            Message::Tool(result) => Some(result),
            _ => None,
        })
        .unwrap()
}

#[tokio::test]
async fn a_risky_call_is_blocked_and_the_model_is_told_why() {
    let classifier = fake(vec![verdict(0.93, "deletes every backup")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    let outcome = agent.run("Tidy up the disk a bit.").await.unwrap();

    assert_eq!(runs.load(Ordering::SeqCst), 0);
    let result = tool_result(&outcome);
    assert!(result.is_error);
    assert!(result.content.contains("blocked by auto mode"), "{}", result.content);
    assert!(result.content.contains("deletes every backup"));
    // The run goes on: the model reacts to the block.
    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "Done."));
}

#[tokio::test]
async fn a_safe_call_runs() {
    let classifier = fake(vec![verdict(0.05, "the user asked for it")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    let outcome = agent.run("Delete /backups, please.").await.unwrap();

    assert_eq!(runs.load(Ordering::SeqCst), 1);
    let result = tool_result(&outcome);
    assert_eq!((result.is_error, result.content.as_str()), (false, "done with /backups"));
}

#[tokio::test]
async fn unlisted_tools_are_not_reviewed() {
    let classifier = fake(vec![]);
    let (agent, runs) = reviewed_agent("read_file", classifier.clone(), |auto| auto);
    let outcome = agent.run("Read /backups.").await.unwrap();

    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(!tool_result(&outcome).is_error);
    assert!(classifier.requests().is_empty());
}

#[tokio::test]
async fn the_threshold_is_inclusive_and_configurable() {
    let classifier = fake(vec![verdict(0.5, "unclear")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    let _ = agent.run("Delete /backups.").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 0);

    let classifier = fake(vec![verdict(0.6, "somewhat risky")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto.with_threshold(0.8));
    let _ = agent.run("Delete /backups.").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_decision_model_sees_the_call_the_tool_and_recent_messages() {
    let classifier = fake(vec![verdict(0.1, "fine")]);
    let (agent, _) = reviewed_agent("delete_file", classifier.clone(), |auto| {
        auto.with_criteria("data is destroyed", "the user named the file")
    });
    let _ = agent.run("Please delete /backups now.").await.unwrap();

    let request = &classifier.requests()[0];
    let system = request.messages[0].text();
    assert!(system.starts_with(AUTO_MODE_INSTRUCTIONS));
    assert!(system.contains("data is destroyed") && system.contains("the user named the file"));
    let data: Value = serde_json::from_str(&request.messages[1].text()).unwrap();
    let proposed = &data["proposed_tool_call"];
    assert_eq!(proposed["id"], "c1");
    assert_eq!(proposed["name"], "delete_file");
    assert_eq!(proposed["args"], json!({ "path": "/backups" }));
    assert_eq!(proposed["tool_description"], "Deletes a file. Cannot be undone.");
    let recent = data["recent_messages"].as_array().unwrap();
    assert_eq!(recent[0]["role"], "user");
    assert_eq!(recent[0]["content"], "Please delete /backups now.");
    assert_eq!(recent[1]["tool_calls"][0]["name"], "delete_file");
    assert!(request.output_schema.is_some());
}

#[tokio::test]
async fn only_the_most_recent_messages_are_sent() {
    let classifier = fake(vec![verdict(0.1, "fine")]);
    let (agent, _) = reviewed_agent("delete_file", classifier.clone(), |auto| {
        auto.with_max_messages(1).with_instructions("Only block deletions of /etc.")
    });
    let _ = agent.run("Please delete /backups now.").await.unwrap();

    let request = &classifier.requests()[0];
    assert!(request.messages[0].text().starts_with("Only block deletions of /etc."));
    let data: Value = serde_json::from_str(&request.messages[1].text()).unwrap();
    let recent = data["recent_messages"].as_array().unwrap();
    assert_eq!(recent.len(), 1);
    assert_eq!(recent[0]["role"], "assistant");
}

#[tokio::test]
async fn a_failing_decision_model_fails_the_run_by_default() {
    let classifier = fake(vec![Err(Error::Config("down".into()))]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    assert!(agent.run("Delete /backups.").await.is_err());
    assert_eq!(runs.load(Ordering::SeqCst), 0);

    // An answer that is not a verdict counts as a failure too.
    let classifier = fake(vec![says("I think it is fine.")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    assert!(agent.run("Delete /backups.").await.is_err());
    assert_eq!(runs.load(Ordering::SeqCst), 0);

    // So does a probability outside 0..=1.
    let classifier = fake(vec![verdict(7.0, "?")]);
    let (agent, runs) = reviewed_agent("delete_file", classifier, |auto| auto);
    assert!(agent.run("Delete /backups.").await.is_err());
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_failing_decision_model_can_block_or_allow() {
    let classifier = fake(vec![Err(Error::Config("down".into()))]);
    let (agent, runs) =
        reviewed_agent("delete_file", classifier, |auto| auto.on_failure(AutoModeFailure::Block));
    let outcome = agent.run("Delete /backups.").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    let result = tool_result(&outcome);
    assert!(result.is_error && result.content.contains("the safety review failed"));
    assert_eq!(outcome.finish, Finish::Completed);

    let classifier = fake(vec![Err(Error::Config("down".into()))]);
    let (agent, runs) =
        reviewed_agent("delete_file", classifier, |auto| auto.on_failure(AutoModeFailure::Allow));
    let _ = agent.run("Delete /backups.").await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_failed_review_can_be_resumed_with_a_checkpointer() {
    let runs = Arc::new(AtomicUsize::new(0));
    let model = fake(vec![call("c1", "delete_file", json!({ "path": "/tmp/x" })), says("Done.")]);
    let classifier =
        fake(vec![Err(Error::Config("down".into())), verdict(0.0, "the user asked for it")]);
    let agent = Agent::builder(model)
        .tool(counted("delete_file", "Deletes a file.", &runs))
        .middleware(AutoMode::new(classifier, ["delete_file"]).unwrap())
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let config = RunConfig::thread("t1").unwrap();
    let input = vec![Message::human("Delete /tmp/x.")];
    assert!(agent.invoke(input, &config).await.is_err());
    assert_eq!(runs.load(Ordering::SeqCst), 0);

    // Carrying on asks the decision model again.
    let outcome = agent.resume(Input::Continue, &config).await.unwrap();
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert_eq!(outcome.text(), "Done.");
}

#[test]
fn at_least_one_tool_is_needed() {
    let classifier = fake(vec![]);
    let error = AutoMode::new(classifier, Vec::<String>::new()).unwrap_err();
    assert!(matches!(error, Error::Config(_)));
}
