//! Which channels of a state a checkpoint versions and stores, as Python's
//! `apply_writes` and `create_checkpoint` decide it: a channel gets a
//! version whenever a write updates it, an `UntrackedValue` too, but only
//! the values of versioned channels are stored, an untracked value never,
//! and the writes to untracked channels are not saved either (`put_writes`).
//! The value a reducer's channel starts with (Python's `typ()`) is not
//! stored until something is written to it.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langgraph::channels::UntrackedValue;
use langgraph::*;
use langgraph_checkpoint::{CheckpointConfig, CheckpointSaver, InMemorySaver, ListOptions};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Tally {
    total: i64,
    seen: Option<i64>,
    note: String,
}

impl State for Tally {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(
            StateSchema::new()
                .reducer("total", |a: i64, b: i64| a + b)
                .channel("seen", UntrackedValue::new()),
        )
    }
}

#[tokio::test]
async fn untracked_channels_are_versioned_but_never_stored() {
    let saver = Arc::new(InMemorySaver::new());
    let graph = StateGraph::<Tally>::new()
        .add_node("a", |_, _| async { Ok(json!({ "seen": 1, "note": "x" })) })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            checkpointer: Some(Arc::clone(&saver) as Arc<dyn CheckpointSaver>),
            ..CompileOptions::default()
        })
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let output = graph.invoke(json!({}), &thread).await.unwrap();
    // The run itself sees the untracked value.
    assert_eq!(output.state.seen, Some(1));

    let saved = saver.get(&CheckpointConfig::new("t")).await.unwrap().unwrap();
    assert!(saved.channel_versions.contains_key("note"));
    assert!(saved.channel_versions.contains_key("seen"));
    assert!(!saved.channel_values.contains_key("seen"));
    assert_eq!(saved.channel_values["note"], json!("x"));
    // `total` starts at 0 and was never written: neither versioned nor stored.
    assert!(!saved.channel_versions.contains_key("total"));
    assert!(!saved.channel_values.contains_key("total"));

    // No saved task write goes to the untracked channel.
    let all = saver.list(Some(&CheckpointConfig::new("t")), &ListOptions::default()).await.unwrap();
    let writes: Vec<&str> = all
        .iter()
        .flat_map(|tuple| tuple.pending_writes.iter().map(|(_, channel, _)| channel.as_str()))
        .collect();
    assert!(writes.contains(&"note"), "{writes:?}");
    assert!(!writes.contains(&"seen"), "{writes:?}");
}
