//! Tool results made of content blocks and the tags and metadata of tools in
//! run events, through the prebuilt tool node.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use futures::StreamExt;
use langchain_core::tools::{FnTool, ToolRuntime};
use langchain_core::{AiMessage, ContentBlock, EventType, Message, Tool, ToolCall};
use langgraph::prebuilt::{MessagesState, ToolNode};
use langgraph::{Input, RunConfig, START, StateGraph};
use serde_json::{Map, Value, json};

fn image() -> ContentBlock {
    ContentBlock::image_base64("image/png", "AAAA")
}

fn screenshot() -> FnTool {
    FnTool::with_runtime(
        "screenshot",
        "Takes a screenshot.",
        |_: Map<String, Value>, _: ToolRuntime| async {
            Ok(vec![ContentBlock::text("the screen:"), image()])
        },
    )
    .unwrap()
    .with_tags(["ui"])
    .with_metadata(Map::from_iter([("team".to_owned(), json!("qa"))]))
}

fn call() -> Message {
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "screenshot".into(),
        args: json!({}),
    };
    Message::Ai(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..AiMessage::default() })
}

#[tokio::test]
async fn content_blocks_reach_the_conversation_and_tags_the_events() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("tools", ToolNode::new([Arc::new(screenshot()) as Arc<dyn Tool>]).unwrap().node())
        .add_edge(START, "tools")
        .compile()
        .unwrap();
    let config = RunConfig::default().with_tags(["outer"]);
    let output = graph.invoke(vec![call()], &config).await.unwrap();
    let Message::Tool(result) = &output.state.messages[1] else { panic!("no tool result") };
    assert_eq!(result.content_blocks, [ContentBlock::text("the screen:"), image()]);
    assert_eq!(result.text(), "the screen:");

    let events: Vec<_> = graph
        .stream_events(Input::New(vec![call()]), config)
        .map(|event| event.unwrap())
        .collect()
        .await;
    let start = events
        .iter()
        .find(|e| e.event == EventType::OnToolStart && e.name == "screenshot")
        .unwrap();
    assert_eq!(start.tags, ["outer", "ui"]);
    assert_eq!(start.metadata["team"], "qa");
    assert_eq!(start.metadata["tool_call_id"], "1");
    let end = events.iter().find(|e| e.event == EventType::OnToolEnd).unwrap();
    assert_eq!(end.tags, ["outer", "ui"]);
    assert_eq!(end.data.output.as_ref().unwrap()["content"][1]["type"], "image");
    // The tags of the tool are its own, not those of the node around it.
    let node = events.iter().find(|e| e.event == EventType::OnChainStart && e.name == "tools");
    assert_eq!(node.unwrap().tags, ["outer"]);
}
