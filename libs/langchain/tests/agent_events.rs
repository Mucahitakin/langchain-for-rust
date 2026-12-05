//! Agent event streams.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use futures::StreamExt;
use langchain::agents::{Agent, create_agent};
use langchain::testing::FakeChatModel;
use langchain::{AiMessage, Message};
use langchain_core::callbacks::EventFilter;
use langgraph::RunConfig;

#[tokio::test]
async fn agent_reports_model_events() {
    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("Hi!"))]));
    let agent = create_agent(model).build().unwrap();
    let events: Vec<_> = agent
        .stream_events(Agent::input(vec![Message::human("Hello")]), &RunConfig::default())
        .collect()
        .await;
    let names: Vec<String> =
        events.iter().map(|event| event.as_ref().unwrap().event.as_str().to_owned()).collect();
    assert!(names.contains(&"on_chat_model_start".to_owned()), "{names:?}");
    assert!(names.contains(&"on_chat_model_end".to_owned()), "{names:?}");
    assert_eq!(names.first().map(String::as_str), Some("on_chain_start"));
    assert_eq!(names.last().map(String::as_str), Some("on_chain_end"));

    let model = Arc::new(FakeChatModel::new([Ok(AiMessage::new("Hi!"))]));
    let agent = create_agent(model).build().unwrap();
    let filtered: Vec<_> = agent
        .stream_events_with(
            Agent::input(vec![Message::human("Hello")]),
            &RunConfig::default(),
            EventFilter::new().include_types(["chat_model"]),
        )
        .collect()
        .await;
    assert!(!filtered.is_empty());
    assert!(
        filtered.iter().all(|e| e.as_ref().unwrap().event.as_str().starts_with("on_chat_model"))
    );
}
