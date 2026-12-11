//! The channels an agent's checkpoints store, compared with those of
//! Python's `create_agent`. Every key of the agent state is its own
//! channel, as in Python, so `channel_values` and `channel_versions` hold
//! the same keys; the expected layouts below follow from the Python source
//! (`langchain/agents/factory.py`, `langgraph/graph/state.py`).
//!
//! The run's bookkeeping the Rust agent keeps besides ([`PROGRESS_KEY`]) is a
//! hidden channel, which no checkpoint shows.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;
use std::sync::Arc;

use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::utils::OutputSchema;
use langchain::*;
use langgraph::checkpoint::checkpoint::Checkpoint;
use langgraph::{CheckpointConfig, CheckpointSaver, InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

fn calls_echo() -> Result<AiMessage> {
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "echo".into(),
        args: json!({"text": "x"}),
    };
    Ok(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() })
}

/// The keys of a map.
fn keys<'a>(keys: impl Iterator<Item = &'a String>) -> BTreeSet<&'a str> {
    keys.map(String::as_str).collect()
}

/// Runs `agent` on one message and returns its checkpoints, newest first.
async fn checkpoints(builder: AgentBuilder) -> Vec<langgraph::checkpoint::CheckpointTuple> {
    let saver = Arc::new(InMemorySaver::new());
    let agent = builder.checkpointer(saver.clone()).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _outcome = agent.invoke(vec![Message::human("hi")], &thread).await.unwrap();
    let options = langgraph::checkpoint::ListOptions::default();
    saver.list(Some(&CheckpointConfig::new("t")), &options).await.unwrap()
}

/// Runs `agent` on one message and returns its latest checkpoint.
async fn run(builder: AgentBuilder) -> Checkpoint {
    checkpoints(builder).await.remove(0).checkpoint
}

#[tokio::test]
async fn a_tool_loop_stores_python_s_channels() {
    let model = Arc::new(FakeChatModel::new(vec![calls_echo(), Ok(AiMessage::new("done"))]));
    let saved = run(Agent::builder(model).tool(echo())).await;
    // Only `messages` holds a value at the end: `__start__` and the
    // `branch:to:*` triggers are ephemeral, the tool call went through a
    // `Send` (`__pregel_tasks`), and nothing wrote `jump_to` or
    // `structured_response`.
    assert_eq!(keys(saved.channel_values.keys()), BTreeSet::from(["messages"]));
    assert_eq!(
        keys(saved.channel_versions.keys()),
        BTreeSet::from(["__pregel_tasks", "__start__", "branch:to:model", "messages"])
    );
    let messages = saved.channel_values["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    // As Python's `add_messages`, every stored message has an id.
    assert!(messages.iter().all(|m| m.get("id").is_some_and(Value::is_string)));
}

#[tokio::test]
async fn the_tools_are_sent_python_s_tool_call_and_no_checkpoint_shows_the_run_s_bookkeeping() {
    let model = Arc::new(FakeChatModel::new(vec![calls_echo(), Ok(AiMessage::new("done"))]));
    let all = checkpoints(Agent::builder(model).tool(echo())).await;
    // Python's `Send("tools", [tool_call])`: the call alone, no state.
    let sends: Vec<&Value> = all
        .iter()
        .flat_map(|tuple| &tuple.pending_writes)
        .filter(|(_, channel, _)| channel == "__pregel_tasks")
        .map(|(_, _, value)| value)
        .collect();
    assert_eq!(sends.len(), 1, "{sends:?}");
    let arg = &sends[0]["arg"];
    assert_eq!(
        *arg,
        json!([{"name": "echo", "args": {"text": "x"}, "id": "1", "type": "tool_call"}])
    );
    for tuple in &all {
        let saved = &tuple.checkpoint;
        assert!(!saved.channel_values.contains_key(PROGRESS_KEY));
        assert!(!saved.channel_versions.contains_key(PROGRESS_KEY));
        assert!(tuple.pending_writes.iter().all(|(_, channel, _)| channel != PROGRESS_KEY));
    }
}

#[tokio::test]
async fn middleware_keys_are_channels_and_run_counts_are_not_saved() {
    let model = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new("done"))]));
    let limit = ModelCallLimit { per_thread: Some(5), ..ModelCallLimit::default() };
    let saved = run(Agent::builder(model).middleware(limit)).await;
    // Python's `ModelCallLimitState`: `thread_model_call_count` is a
    // channel of its own; `run_model_call_count` is an `UntrackedValue`,
    // whose value is never saved, though it gets a version when written.
    assert_eq!(
        keys(saved.channel_values.keys()),
        BTreeSet::from(["messages", THREAD_MODEL_CALL_COUNT_KEY])
    );
    assert!(!saved.channel_values.contains_key(RUN_MODEL_CALL_COUNT_KEY));
    assert_eq!(saved.channel_values[THREAD_MODEL_CALL_COUNT_KEY], json!(1));
    assert!(saved.channel_versions.contains_key(RUN_MODEL_CALL_COUNT_KEY));
    assert!(saved.channel_versions.contains_key(THREAD_MODEL_CALL_COUNT_KEY));
}

#[derive(Debug, Deserialize, JsonSchema)]
#[allow(dead_code)]
struct City {
    name: String,
}

#[tokio::test]
async fn a_structured_response_is_a_channel() {
    let model = Arc::new(FakeChatModel::new(vec![Ok(AiMessage::new(r#"{"name":"Ankara"}"#))]));
    let builder = Agent::builder(model)
        .response_format(ProviderStrategy::new(OutputSchema::of::<City>("City").unwrap()));
    let saved = run(builder).await;
    assert_eq!(
        keys(saved.channel_values.keys()),
        BTreeSet::from(["messages", "structured_response"])
    );
    // Python stores the answer itself.
    assert_eq!(saved.channel_values["structured_response"], json!({"name": "Ankara"}));
}
