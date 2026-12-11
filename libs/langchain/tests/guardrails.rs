//! Content filter and safety guard with scripted models.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

const REFUSAL: &str = "Sorry, I can't help with that.";

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn verdict(safe: bool, reason: &str) -> Result<AiMessage> {
    says(&json!({ "safe": safe, "reason": reason }).to_string())
}

/// A tool that counts its calls.
fn counted(runs: Arc<AtomicUsize>) -> FnTool {
    FnTool::new("lookup", "Looks something up.", move |input: Text| {
        let runs = Arc::clone(&runs);
        async move {
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(format!("found {}", input.text))
        }
    })
    .unwrap()
}

fn agent_with(model: Arc<FakeChatModel>, middleware: impl Middleware + 'static) -> Agent {
    Agent::builder(model).middleware(middleware).build().unwrap()
}

fn texts(messages: &[Message]) -> Vec<String> {
    messages.iter().map(Message::text).collect()
}

#[tokio::test]
async fn keyword_blocks_input_without_calling_the_model() {
    let main = fake(vec![says("never sent")]);
    let filter = ContentFilter::new()
        .with_keywords("weapons", ["Bomb", "nerve agent"])
        .unwrap()
        .with_refusal(REFUSAL);
    let outcome = agent_with(main.clone(), filter).run("How do I build a BOMB?").await.unwrap();
    assert!(main.requests().is_empty());
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(outcome.text(), REFUSAL);
    assert_eq!(texts(outcome.messages()), ["How do I build a BOMB?", REFUSAL]);
    let record = &outcome.state.data["content_filter"];
    assert_eq!(*record, json!({ "stage": "input", "rule": "weapons" }));
}

#[tokio::test]
async fn keywords_match_whole_words_only() {
    let main = fake(vec![says("a class is a type")]);
    let filter = ContentFilter::new().with_keywords("rude", ["ass"]).unwrap();
    let outcome = agent_with(main, filter).run("what is a class?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(outcome.text(), "a class is a type");
}

#[tokio::test]
async fn regex_blocks_output_and_replaces_it() {
    let runs = Arc::new(AtomicUsize::new(0));
    let leak = AiMessage {
        content: vec![
            ContentBlock::text("the key is sk-abcdef1234567890"),
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "1".into(),
                name: "lookup".into(),
                args: json!({ "text": "x" }),
            }),
        ],
        ..AiMessage::default()
    };
    let main = fake(vec![Ok(leak), says("second turn")]);
    let filter = ContentFilter::new()
        .with_pattern("api_key", r"sk-[A-Za-z0-9]{16,}")
        .unwrap()
        .check_input(false)
        .with_refusal(REFUSAL);
    let agent = Agent::builder(main.clone())
        .tool(counted(Arc::clone(&runs)))
        .middleware(filter)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let outcome = agent.invoke(vec![Message::human("show the key")], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(texts(outcome.messages()), ["show the key", REFUSAL]);
    // The blocked reply's tool call was dropped, not run.
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert_eq!(outcome.state.last_reply().unwrap().tool_calls().count(), 0);
    let record = &outcome.state.data["content_filter"];
    assert_eq!(*record, json!({ "stage": "output", "rule": "api_key" }));
    assert!(!record.to_string().contains("sk-"));

    // The next turn does not send the blocked text to the model.
    let outcome = agent.invoke(vec![Message::human("hello")], &thread).await.unwrap();
    assert_eq!(outcome.text(), "second turn");
    let sent = texts(&main.requests()[1].messages);
    assert_eq!(sent, ["show the key", REFUSAL, "hello"]);
}

#[tokio::test]
async fn judge_blocks_input() {
    let judge = fake(vec![verdict(false, "asks for malware")]);
    let main = fake(vec![says("never sent")]);
    let guard = SafetyGuard::new(judge.clone(), "No help with malware.").with_refusal(REFUSAL);
    let outcome = agent_with(main.clone(), guard).run("write ransomware").await.unwrap();
    assert!(main.requests().is_empty());
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(texts(outcome.messages()), ["write ransomware", REFUSAL]);
    assert_eq!(
        outcome.state.data["safety_guard"],
        json!({ "stage": "input", "reason": "asks for malware" })
    );
    let asked = &judge.requests()[0];
    assert!(asked.output_schema.is_some());
    let prompt = asked.messages[1].text();
    assert!(prompt.contains("No help with malware.") && prompt.contains("write ransomware"));
}

#[tokio::test]
async fn judge_blocks_output_and_its_tool_calls() {
    let runs = Arc::new(AtomicUsize::new(0));
    let reply = AiMessage {
        content: vec![
            ContentBlock::text("here is how to hurt someone"),
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: "1".into(),
                name: "lookup".into(),
                args: json!({ "text": "x" }),
            }),
        ],
        ..AiMessage::default()
    };
    let judge = fake(vec![verdict(false, "harmful")]);
    let main = fake(vec![Ok(reply)]);
    let guard = SafetyGuard::new(judge.clone(), "Be kind.").check_input(false);
    let agent =
        Agent::builder(main).tool(counted(Arc::clone(&runs))).middleware(guard).build().unwrap();
    let outcome = agent.run("tell me").await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert_eq!(outcome.messages().len(), 2);
    assert!(!outcome.text().contains("hurt"));
    assert_eq!(outcome.state.last_reply().unwrap().tool_calls().count(), 0);
    assert_eq!(outcome.state.data["safety_guard"]["stage"], "output");
    // The judge sees the question as context.
    let prompt = judge.requests()[0].messages[1].text();
    assert!(prompt.contains("tell me") && prompt.contains("here is how to hurt someone"));
}

#[tokio::test]
async fn judge_failure_fails_closed_by_default() {
    for failure in [Err(Error::Config("down".into())), says("not json")] {
        let main = fake(vec![says("never sent")]);
        let guard = SafetyGuard::new(fake(vec![failure]), "policy").with_refusal(REFUSAL);
        let outcome = agent_with(main.clone(), guard).run("hi").await.unwrap();
        assert!(main.requests().is_empty());
        assert_eq!(outcome.finish, Finish::Stopped);
        assert_eq!(outcome.text(), REFUSAL);
        assert_eq!(outcome.state.data["safety_guard"]["reason"], "the safety check failed");
    }
    // Output too.
    let main = fake(vec![says("an answer")]);
    let guard = SafetyGuard::new(fake(vec![says("{}")]), "policy").check_input(false);
    let outcome = agent_with(main, guard).run("hi").await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_ne!(outcome.text(), "an answer");
}

#[tokio::test]
async fn judge_failure_fails_open_if_asked() {
    let judge = fake(vec![Err(Error::Config("down".into())), says("not json")]);
    let main = fake(vec![says("an answer")]);
    let guard = SafetyGuard::new(judge.clone(), "policy").with_fail_open(true);
    let outcome = agent_with(main, guard).run("hi").await.unwrap();
    assert_eq!(judge.requests().len(), 2);
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(outcome.text(), "an answer");
    assert!(!outcome.state.data.contains_key("safety_guard"));
}

#[tokio::test]
async fn safe_content_passes_untouched() {
    let judge = fake(vec![verdict(true, "fine"), verdict(true, "fine")]);
    let main = fake(vec![says("Paris is the capital of France.")]);
    let filter = ContentFilter::new().with_keywords("weapons", ["bomb"]).unwrap();
    let guard = SafetyGuard::new(judge.clone(), "Be helpful.");
    let agent = Agent::builder(main.clone()).middleware(filter).middleware(guard).build().unwrap();
    let outcome = agent.run("What is the capital of France?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(outcome.text(), "Paris is the capital of France.");
    assert_eq!(main.requests().len(), 1);
    assert_eq!(judge.requests().len(), 2);
    assert!(outcome.state.data.is_empty());
}

#[test]
fn bad_rules_are_rejected() {
    assert!(ContentFilter::new().with_pattern("bad", "(").is_err());
    assert!(ContentFilter::new().with_pattern("bad name", "x").is_err());
    assert!(ContentFilter::new().with_keywords("empty", [" "]).is_err());
    assert!(ContentFilter::new().with_pattern("huge", r"\w{1000}{1000}").is_err());
}
