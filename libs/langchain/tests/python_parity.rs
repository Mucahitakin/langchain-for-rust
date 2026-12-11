//! Agent behavior that matches Python LangChain: reply names, tool artifacts
//! and `PIIMiddleware`.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn calls(tool: &str, text: &str) -> Result<AiMessage> {
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: tool.into(),
        args: json!({ "text": text }),
    };
    Ok(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

fn tool_results(messages: &[Message]) -> Vec<&ToolMessage> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool(result) => Some(result),
            _ => None,
        })
        .collect()
}

/// Records the name of each reply as middleware sees it.
struct SeesName(Arc<std::sync::Mutex<Vec<Option<String>>>>);

#[async_trait::async_trait]
impl Middleware for SeesName {
    async fn wrap_model_call(&self, r: ModelRequest, next: NextModel<'_>) -> Result<AiMessage> {
        let reply = next.run(r).await?;
        self.0.lock().unwrap().push(reply.name.clone());
        Ok(reply)
    }
}

#[tokio::test]
async fn a_named_agent_names_every_reply_before_middleware_sees_it() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let model = fake(vec![calls("echo", "x"), says("done")]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .name("researcher")
        .middleware(SeesName(Arc::clone(&seen)))
        .build()
        .unwrap();
    let outcome = agent.run("go").await.unwrap();
    let names: Vec<_> = outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Ai(reply) => Some(reply.name.as_deref()),
            _ => None,
        })
        .collect();
    assert_eq!(names, [Some("researcher"), Some("researcher")]);
    assert_eq!(*seen.lock().unwrap(), [Some("researcher".into()), Some("researcher".into())]);
    // The name goes back to the model with the history.
    let history = &model.requests()[1].messages;
    assert!(history.iter().any(|m| m.name() == Some("researcher")));

    let unnamed = Agent::builder(fake(vec![says("hi")])).build().unwrap();
    let outcome = unnamed.run("go").await.unwrap();
    assert_eq!(outcome.messages().last().unwrap().name(), None);
}

#[tokio::test]
async fn tools_can_return_content_and_artifact() {
    let plain = FnTool::content_and_artifact("plain", "Counts.", |x: Text| async move {
        Ok((format!("{} letters", x.text.len()), json!({"letters": x.text.len()})))
    })
    .unwrap();
    let agent_tool =
        FnAgentTool::new("agent_tool", "Counts.", |x: Text, _: ToolRuntime| async move {
            Ok((x.text.clone(), json!({"raw": x.text})))
        })
        .unwrap();
    let model = fake(vec![calls("plain", "abc"), calls("agent_tool", "q"), says("done")]);
    let agent =
        Agent::builder(model.clone()).tool(plain).agent_tool(Arc::new(agent_tool)).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    let results = tool_results(outcome.messages());
    assert_eq!(results[0].content, "3 letters");
    assert_eq!(results[0].artifact, Some(json!({"letters": 3})));
    assert_eq!(results[1].artifact, Some(json!({"raw": "q"})));
    // The model sees the content only.
    let sent = serde_json::to_value(&model.requests()[2].messages).unwrap();
    assert_eq!(sent[2]["content"], "3 letters");

    // Called directly, a plain tool returns its content alone.
    let plain = FnTool::content_and_artifact("plain", "Counts.", |x: Text| async move {
        Ok((x.text, Value::Null))
    })
    .unwrap();
    assert_eq!(Tool::call(&plain, json!({"text": "z"})).await.unwrap(), "z");
}

#[tokio::test]
async fn pii_checks_the_last_user_message_and_the_latest_tool_results() {
    let model = fake(vec![calls("echo", "reach c@d.org"), says("done")]);
    let pii = Pii::new(PiiKind::Email, RedactionStrategy::Redact).unwrap();
    let agent = Agent::builder(model.clone()).tool(echo()).middleware(pii).build().unwrap();
    let outcome = agent.run("I am a@b.com").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "I am [REDACTED_EMAIL]");
    // Tool results are not checked by default, as in Python.
    assert_eq!(tool_results(&model.requests()[1].messages)[0].content, "reach c@d.org");

    let model = fake(vec![calls("echo", "reach c@d.org"), says("mail x@y.io")]);
    let pii = Pii::new("email", RedactionStrategy::Mask)
        .unwrap()
        .apply_to_input(false)
        .apply_to_tool_results(true)
        .apply_to_output(true);
    let agent = Agent::builder(model.clone()).tool(echo()).middleware(pii).build().unwrap();
    let outcome = agent.run("I am a@b.com").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "I am a@b.com");
    assert_eq!(tool_results(&model.requests()[1].messages)[0].content, "reach c@****.org");
    assert_eq!(outcome.text(), "mail x@****.io");
}

#[tokio::test]
async fn pii_block_fails_the_run_with_pythons_message() {
    let pii = Pii::new("email", RedactionStrategy::Block).unwrap();
    let model = fake(vec![says("never")]);
    let agent = Agent::builder(model.clone()).middleware(pii).build().unwrap();
    let error = agent.run("x a@b.com y c@d.com").await.unwrap_err();
    assert!(
        error.to_string().contains("Detected 2 instance(s) of email in text content"),
        "{error}"
    );
    assert!(model.requests().is_empty());
}
