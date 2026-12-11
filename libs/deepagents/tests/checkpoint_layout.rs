//! The channels a deep agent's checkpoints store, compared with Python's
//! `create_deep_agent`: `messages` (`DeepAgentState`) and `files`
//! (`FilesystemState`) are `DeltaChannel`s, whose checkpoints hold no value
//! between snapshots (every 50 updates) and are rebuilt from the writes.

#![allow(clippy::unwrap_used)]

mod common;

use std::collections::BTreeSet;
use std::sync::Arc;

use common::*;
use deepagents::*;
use langchain::Message;
use langchain::agents::PROGRESS_KEY;
use langgraph::{CheckpointConfig, CheckpointSaver, InMemorySaver, RunConfig};
use serde_json::json;

#[tokio::test]
async fn messages_and_files_are_delta_channels() {
    let write = calls(&[("write_file", json!({"file_path": "/a", "content": "x"}))]);
    let model = fake(vec![write, says("one"), says("two")]);
    let saver = Arc::new(InMemorySaver::new());
    let agent = create_deep_agent(model.clone()).checkpointer(saver.clone()).build().unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = agent.invoke(vec![Message::human("first")], &thread).await.unwrap();
    assert_eq!(first.finish, langchain::agents::Finish::Completed);

    let saved = saver.get(&CheckpointConfig::new("t")).await.unwrap().unwrap();
    let values: BTreeSet<&str> = saved
        .channel_values
        .keys()
        .map(String::as_str)
        .filter(|key| *key != PROGRESS_KEY)
        .collect();
    // Python's `DeltaChannel.checkpoint` stores nothing before a snapshot.
    assert!(!values.contains("messages"), "{values:?}");
    assert!(!values.contains("files"), "{values:?}");
    assert!(saved.channel_versions.contains_key("messages"));
    assert!(saved.channel_versions.contains_key("files"));

    // Both are rebuilt from the saved writes when the thread goes on.
    let outcome = agent.invoke(vec![Message::human("second")], &thread).await.unwrap();
    assert_eq!(contents(&outcome.state.data["files"]), json!({"/a": "x"}));
    let texts: Vec<String> = outcome.messages().iter().map(Message::text).collect();
    assert_eq!(texts.first().map(String::as_str), Some("first"));
    assert_eq!(texts.last().map(String::as_str), Some("two"));
    assert_eq!(texts.len(), 6);
}
