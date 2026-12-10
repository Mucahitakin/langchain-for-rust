//! Middleware that removes and replaces messages by id, as with Python's
//! `RemoveMessage` and `add_messages`.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::*;
use langgraph::{Context, RunConfig, remove_all_messages};

/// Keeps only the latest message before each model call, Python's
/// `RemoveMessage(id=m.id) for m in messages[:-1]`.
struct KeepLast;

#[async_trait::async_trait]
impl Middleware for KeepLast {
    async fn before_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let n = state.messages.len();
        let removals: Vec<Message> = state.messages[..n.saturating_sub(1)]
            .iter()
            .map(|m| Message::remove(m.id().unwrap()))
            .collect();
        Ok(AgentUpdate::messages(removals).into())
    }
}

/// Rewrites the model's reply in place, by its id.
struct Rewrite;

#[async_trait::async_trait]
impl Middleware for Rewrite {
    async fn after_model(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let Some(Message::Ai(reply)) = state.messages.last() else { return Ok(Hook::default()) };
        let id = reply.id.clone().unwrap();
        let new = Message::Ai(AiMessage { id: Some(id), ..AiMessage::new("rewritten") });
        Ok(AgentUpdate::messages(vec![new]).into())
    }
}

/// Removes a message that does not exist.
struct RemoveMissing;

#[async_trait::async_trait]
impl Middleware for RemoveMissing {
    async fn before_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        Ok(AgentUpdate::messages(vec![Message::remove("nope")]).into())
    }
}

/// Clears the conversation and starts over with one message.
struct Clear;

#[async_trait::async_trait]
impl Middleware for Clear {
    async fn before_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        let messages = vec![remove_all_messages(), Message::human("fresh")];
        Ok(AgentUpdate::messages(messages).into())
    }
}

fn fake(texts: &[&str]) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(texts.iter().map(|t| Ok(AiMessage::new(*t)))))
}

#[tokio::test]
async fn middleware_removes_messages_by_id() {
    let model = fake(&["one", "two"]);
    let agent = Agent::builder(model.clone())
        .middleware(KeepLast)
        .checkpointer(Arc::new(langgraph::InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = agent.invoke(vec![Message::human("a")], &thread).await.unwrap();
    // Every message got an id when it was added.
    assert!(first.messages().iter().all(|m| m.id().is_some()));
    let outcome = agent.invoke(vec![Message::human("b")], &thread).await.unwrap();
    let requests = model.requests();
    let seen: Vec<String> = requests[1].messages.iter().map(Message::text).collect();
    assert_eq!(seen, ["b"]);
    let texts: Vec<String> = outcome.messages().iter().map(Message::text).collect();
    assert_eq!(texts, ["b", "two"]);
    assert!(outcome.messages().iter().all(|m| !matches!(m, Message::Remove(_))));
}

#[tokio::test]
async fn middleware_replaces_a_message_by_id() {
    let agent = Agent::builder(fake(&["original"])).middleware(Rewrite).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    let texts: Vec<String> = outcome.messages().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "rewritten"]);
}

#[tokio::test]
async fn removing_an_unknown_id_fails_the_run() {
    let agent = Agent::builder(fake(&["x"])).middleware(RemoveMissing).build().unwrap();
    let error = agent.run("hi").await.unwrap_err();
    assert!(error.to_string().contains("doesn't exist ('nope')"), "{error}");
}

#[tokio::test]
async fn remove_all_messages_clears_the_conversation() {
    let model = fake(&["x"]);
    let agent = Agent::builder(model.clone()).middleware(Clear).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    let seen: Vec<String> = model.requests()[0].messages.iter().map(Message::text).collect();
    assert_eq!(seen, ["fresh"]);
    let texts: Vec<String> = outcome.messages().iter().map(Message::text).collect();
    assert_eq!(texts, ["fresh", "x"]);
}
