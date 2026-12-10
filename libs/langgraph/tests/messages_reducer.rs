//! `add_messages` in graphs: nodes that remove and replace messages, and ids
//! that survive checkpoints.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::{AiMessage, Message, RemoveMessage};
use langgraph::checkpoint::{JsonPlusSerializer, JsonSerializer, Serializer};
use langgraph::prebuilt::MessagesState;
use langgraph::*;

fn saved() -> CompileOptions {
    CompileOptions { checkpointer: Some(Arc::new(InMemorySaver::new())), ..Default::default() }
}

fn texts(messages: &[Message]) -> Vec<String> {
    messages.iter().map(Message::text).collect()
}

#[tokio::test]
async fn a_node_removes_and_replaces_messages_by_id() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("reply", |_: Arc<MessagesState>, _| async {
            Ok(vec![Message::Ai(AiMessage { id: Some("r".into()), ..AiMessage::new("draft") })])
        })
        .add_node("edit", |state: Arc<MessagesState>, _| async move {
            // Drop the user's message and rewrite the reply in place.
            let first = state.messages[0].id().unwrap().to_owned();
            Ok(vec![
                Message::Remove(RemoveMessage::new(first)),
                Message::Ai(AiMessage { id: Some("r".into()), ..AiMessage::new("final") }),
            ])
        })
        .add_edge(START, "reply")
        .add_edge("reply", "edit")
        .compile()
        .unwrap();
    let output = graph.invoke(vec![Message::human("hi")], &RunConfig::default()).await.unwrap();
    assert_eq!(texts(&output.state.messages), ["final"]);
    assert_eq!(output.state.messages[0].id(), Some("r"));
}

#[tokio::test]
async fn removing_a_missing_message_is_an_error() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("bad", |_: Arc<MessagesState>, _| async { Ok(vec![Message::remove("x")]) })
        .add_edge(START, "bad")
        .compile()
        .unwrap();
    let error = graph.invoke(vec![Message::human("hi")], &RunConfig::default()).await.unwrap_err();
    assert!(error.to_string().contains("doesn't exist ('x')"), "{error}");
}

#[tokio::test]
async fn remove_all_from_a_node_clears_the_state() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("reset", |_: Arc<MessagesState>, _| async {
            Ok(vec![remove_all_messages(), Message::system("new start")])
        })
        .add_edge(START, "reset")
        .compile()
        .unwrap();
    let input = vec![Message::human("a"), Message::human("b")];
    let output = graph.invoke(input, &RunConfig::default()).await.unwrap();
    assert_eq!(texts(&output.state.messages), ["new start"]);
}

#[tokio::test]
async fn ids_survive_checkpoints() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("reply", |_: Arc<MessagesState>, _| async { Ok(vec![Message::ai("ok")]) })
        .add_edge(START, "reply")
        .compile_with(saved())
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = graph.invoke(vec![Message::human("a")], &thread).await.unwrap();
    let ids: Vec<String> =
        first.state.messages.iter().map(|m| m.id().unwrap().to_owned()).collect();
    assert_eq!(ids.len(), 2);

    // Replacing a saved message by its id works on the next run.
    let edit = Message::human("a, edited").with_id(ids[0].clone());
    let second = graph.invoke(vec![edit], &thread).await.unwrap();
    assert_eq!(texts(&second.state.messages), ["a, edited", "ok", "ok"]);
    let saved = graph.get_state(&thread).await.unwrap().unwrap();
    assert_eq!(saved.state.messages[0].id(), Some(ids[0].as_str()));
    assert_eq!(saved.state.messages[1].id(), Some(ids[1].as_str()));
}

#[test]
fn ids_and_metadata_round_trip_through_the_serializer() {
    let mut reply = AiMessage::new("x");
    reply.id = Some("run-1".into());
    reply.response_metadata.insert("model_name".into(), "m".into());
    let messages = vec![
        Message::system("s").with_id("1"),
        Message::human("h").with_id("2"),
        Message::Ai(reply),
        Message::Tool(langchain_core::ToolMessage::new("c", "t", "ok")).with_id("4"),
    ];
    let value = serde_json::to_value(&messages).unwrap();
    for serializer in [&JsonPlusSerializer as &dyn Serializer, &JsonSerializer] {
        let (encoding, bytes) = serializer.dumps_typed(&value).unwrap();
        let back = serializer.loads_typed(&encoding, &bytes).unwrap();
        let back: Vec<Message> = serde_json::from_value(back).unwrap();
        assert_eq!(back, messages);
    }
}
