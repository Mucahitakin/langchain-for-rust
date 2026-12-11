//! The router pattern with scripted models.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;
use std::time::Duration;

use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::Barrier;

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn says(text: &str) -> Result<AiMessage> {
    let usage = Some(Usage { input_tokens: 10, output_tokens: 5, ..Usage::default() });
    Ok(AiMessage { usage, ..AiMessage::new(text) })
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

fn classified(routes: &[(&str, &str)]) -> Result<AiMessage> {
    let list: Vec<Value> =
        routes.iter().map(|(agent, query)| json!({ "agent": agent, "query": query })).collect();
    says(&json!({ "classifications": list }).to_string())
}

/// An agent that answers with scripted replies.
fn specialist(replies: Vec<Result<AiMessage>>) -> (Arc<FakeChatModel>, Agent) {
    let model = fake(replies);
    (model.clone(), Agent::builder(model).build().unwrap())
}

fn texts(messages: &[Message]) -> Vec<String> {
    messages.iter().map(Message::text).collect()
}

#[tokio::test]
async fn several_agents_answer_and_the_answers_are_combined() {
    let router_model = fake(vec![
        classified(&[("github", "Which PRs touch auth?"), ("notion", "Where is the auth doc?")]),
        says("PR #12 touches auth; the doc is in Engineering."),
    ]);
    let (github_model, github) = specialist(vec![says("PR #12.")]);
    let (notion_model, notion) = specialist(vec![says("In Engineering.")]);
    let (slack_model, slack) = specialist(vec![]);
    let router = Router::new(router_model.clone())
        .agent("github", "Code, issues, and pull requests.", github)
        .agent("notion", "Internal documentation.", notion)
        .agent("slack", "Team discussions.", slack)
        .build()
        .unwrap();
    let outcome = router.run("How do we do auth, and which PRs changed it?").await.unwrap();

    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(outcome.text(), "PR #12 touches auth; the doc is in Engineering.");
    assert_eq!(
        texts(outcome.messages()),
        [
            "How do we do auth, and which PRs changed it?",
            "PR #12 touches auth; the doc is in Engineering."
        ]
    );
    // Each agent saw only its own question; the third was not run.
    assert_eq!(texts(&github_model.requests()[0].messages), ["Which PRs touch auth?"]);
    assert_eq!(texts(&notion_model.requests()[0].messages), ["Where is the auth doc?"]);
    assert!(slack_model.requests().is_empty());

    let results = router_results(&outcome.state);
    let answers: Vec<(&str, &str, Finish)> =
        results.iter().map(|r| (r.agent.as_str(), r.answer.as_str(), r.finish)).collect();
    assert_eq!(
        answers,
        [
            ("github", "PR #12.", Finish::Completed),
            ("notion", "In Engineering.", Finish::Completed)
        ]
    );
    assert_eq!(router_classifications(&outcome.state).len(), 2);

    // The classifier gets the agents and a schema limited to their names.
    let requests = router_model.requests();
    let classify = &requests[0];
    assert!(classify.messages[1].text().contains("- notion: Internal documentation."));
    let schema = &classify.output_schema.as_ref().unwrap().schema;
    let names = &schema["properties"]["classifications"]["items"]["properties"]["agent"]["enum"];
    assert_eq!(names, &json!(["github", "notion", "slack"]));
    // The synthesizer gets the question and both answers.
    let synthesis: Value = serde_json::from_str(&requests[1].messages[1].text()).unwrap();
    assert_eq!(synthesis["answers"][1]["answer"], "In Engineering.");
    // Tokens of all four model calls.
    assert_eq!(outcome.usage().total(), 60);
}

#[tokio::test]
async fn chosen_agents_run_in_parallel() {
    #[derive(Deserialize, JsonSchema)]
    struct Empty {}
    // Each tool waits for the other: run one after the other, they would hang.
    let barrier = Arc::new(Barrier::new(2));
    let agent = |name: &'static str| {
        let barrier = Arc::clone(&barrier);
        let wait = FnTool::new("wait", "Waits.", move |_: Empty| {
            let barrier = Arc::clone(&barrier);
            async move {
                barrier.wait().await;
                Ok("ok".to_owned())
            }
        })
        .unwrap();
        let model = fake(vec![call("w", "wait", json!({})), says(name)]);
        Agent::builder(model).tool(wait).build().unwrap()
    };
    let router = Router::with_classifier(|query| {
        Ok(vec![Classification::new("a", query), Classification::new("b", query)])
    })
    .agent("a", "A.", agent("from a"))
    .agent("b", "B.", agent("from b"))
    .build()
    .unwrap();
    let run = router.run("go");
    let outcome = tokio::time::timeout(Duration::from_secs(10), run).await.unwrap().unwrap();
    // Without a synthesizer, the answers are listed.
    assert_eq!(outcome.text(), "a: from a\n\nb: from b");
}

#[tokio::test]
async fn one_answer_is_the_reply_without_synthesis() {
    let router_model = fake(vec![classified(&[("math", "What is 6*7?")])]);
    let (_, math) = specialist(vec![says("42")]);
    let (_, poems) = specialist(vec![]);
    let router = Router::new(router_model.clone())
        .single()
        .agent("math", "Arithmetic.", math)
        .agent("poems", "Writes poems.", poems)
        .build()
        .unwrap();
    let outcome = router.run("What is 6*7?").await.unwrap();

    assert_eq!((outcome.finish, outcome.text().as_str()), (Finish::Completed, "42"));
    assert_eq!(router_model.requests().len(), 1);
    assert!(router_model.requests()[0].messages[0].text().contains("exactly one agent"));
}

#[tokio::test]
async fn no_matching_agent_gives_the_fixed_answer() {
    let router_model = fake(vec![classified(&[])]);
    let (_, math) = specialist(vec![]);
    let router = Router::new(router_model)
        .agent("math", "Arithmetic.", math)
        .no_match_answer("I can only do arithmetic.")
        .build()
        .unwrap();
    let outcome = router.run("Write a poem.").await.unwrap();
    assert_eq!(
        (outcome.finish, outcome.text().as_str()),
        (Finish::Completed, "I can only do arithmetic.")
    );
    assert!(router_results(&outcome.state).is_empty());
}

#[tokio::test]
async fn bad_classifications_fail_the_run() {
    let (_, math) = specialist(vec![]);
    let router = Router::new(fake(vec![classified(&[("poems", "a poem")])]))
        .agent("math", "Arithmetic.", math.clone())
        .build()
        .unwrap();
    assert!(router.run("Write a poem.").await.is_err());

    let router = Router::with_classifier(|query| {
        Ok(vec![Classification::new("math", query), Classification::new("math", query)])
    })
    .single()
    .agent("math", "Arithmetic.", math.clone())
    .build()
    .unwrap();
    assert!(router.run("1+1?").await.is_err());

    let router = Router::new(fake(vec![says("math, I think")]))
        .agent("math", "Arithmetic.", math)
        .build()
        .unwrap();
    assert!(router.run("1+1?").await.is_err());
}

#[test]
fn names_are_checked() {
    let (_, agent) = specialist(vec![]);
    let classify = |_: &str| Ok(Vec::new());
    let duplicate = Router::with_classifier(classify)
        .agents([("a", "A.", agent.clone()), ("a", "Also A.", agent.clone())])
        .build();
    assert!(matches!(duplicate, Err(Error::Config(_))));
    let reserved = Router::with_classifier(classify).agent("classify", "?", agent).build();
    assert!(matches!(reserved, Err(Error::Config(_))));
    assert!(matches!(Router::with_classifier(classify).build(), Err(Error::Config(_))));
}

#[tokio::test]
async fn a_router_is_a_tool_of_a_conversational_agent() {
    let (_, docs) = specialist(vec![says("Use OAuth.")]);
    let router = Router::with_classifier(|query| Ok(vec![Classification::new("docs", query)]))
        .agent("docs", "Documentation.", docs)
        .build()
        .unwrap();
    let tool = agent_as_tool("search_docs", "Searches the knowledge base.", router).unwrap();
    let model = fake(vec![
        call("1", "search_docs", json!({ "task": "How do we do auth?" })),
        says("We use OAuth."),
    ]);
    let agent = Agent::builder(model).agent_tool(tool).build().unwrap();
    let outcome = agent.run("How do we do auth?").await.unwrap();

    assert_eq!(outcome.text(), "We use OAuth.");
    let result = outcome.messages().iter().find_map(|m| match m {
        Message::Tool(result) => Some(result.content.clone()),
        _ => None,
    });
    assert_eq!(result.as_deref(), Some("Use OAuth."));
}

#[tokio::test]
async fn each_message_of_a_saved_conversation_is_routed_on_its_own() {
    let (math_model, math) = specialist(vec![says("2"), says("4")]);
    let router = Router::with_classifier(|query| Ok(vec![Classification::new("math", query)]))
        .agent("math", "Arithmetic.", math)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let config = RunConfig::thread("t1").unwrap();
    let first = router.invoke(vec![Message::human("1+1?")], &config).await.unwrap();
    assert_eq!(first.text(), "2");
    let second = router.invoke(vec![Message::human("2+2?")], &config).await.unwrap();
    assert_eq!(second.text(), "4");

    assert_eq!(texts(second.messages()), ["1+1?", "2", "2+2?", "4"]);
    let results = router_results(&second.state);
    assert_eq!((results.len(), results[0].query.as_str()), (1, "2+2?"));
    // The agent started afresh: it saw only the new question.
    assert_eq!(texts(&math_model.requests()[1].messages), ["2+2?"]);
}

#[tokio::test]
async fn with_history_the_router_remembers_earlier_turns() {
    let router_model = fake(vec![
        classified(&[("github", "Which PRs touch auth?")]),
        classified(&[("github", "Who reviewed PR #12?")]),
    ]);
    let (github_model, github) = specialist(vec![says("PR #12."), says("Ada did.")]);
    let (_, notion) = specialist(vec![]);
    let router = Router::new(router_model.clone())
        .agent("github", "Code, issues, and pull requests.", github)
        .agent("notion", "Internal documentation.", notion)
        .with_history()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = router.invoke(vec![Message::human("Which PRs touch auth?")], &thread).await;
    assert_eq!(first.unwrap().text(), "PR #12.");
    let second = router.invoke(vec![Message::human("Who reviewed it?")], &thread).await.unwrap();

    assert_eq!(second.text(), "Ada did.");
    assert_eq!(
        texts(second.messages()),
        ["Which PRs touch auth?", "PR #12.", "Who reviewed it?", "Ada did."]
    );
    // The first turn has no history; the second gets the earlier turn.
    assert_eq!(texts(&github_model.requests()[0].messages), ["Which PRs touch auth?"]);
    assert_eq!(
        texts(&github_model.requests()[1].messages),
        ["Which PRs touch auth?", "PR #12.", "Who reviewed PR #12?"]
    );
    let prompt = router_model.requests()[1].messages.last().unwrap().text();
    assert!(prompt.contains("Earlier conversation"));
    assert!(prompt.contains("PR #12."));
    assert!(!router_model.requests()[0].messages.last().unwrap().text().contains("Earlier"));
}

#[tokio::test]
async fn history_can_be_chosen_per_agent_and_classified_by_a_function() {
    let (github_model, github) = specialist(vec![says("one"), says("two")]);
    let router = Router::with_conversation_classifier(|messages| {
        // Follow-ups go where the conversation already is.
        let query = messages.last().map(Message::text).unwrap_or_default();
        let query = if messages.len() > 1 { format!("{query} (follow-up)") } else { query };
        Ok(vec![Classification::new("github", query)])
    })
    .agent("github", "Code.", github)
    .select_history(|earlier, classification| {
        assert_eq!(classification.agent, "github");
        // Only the earlier user inputs.
        earlier.iter().filter(|m| matches!(m, Message::Human { .. })).cloned().collect()
    })
    .checkpointer(Arc::new(InMemorySaver::new()))
    .build()
    .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let _ = router.invoke(vec![Message::human("a")], &thread).await.unwrap();
    let second = router.invoke(vec![Message::human("b")], &thread).await.unwrap();
    assert_eq!(second.text(), "two");
    assert_eq!(texts(&github_model.requests()[1].messages), ["a", "b (follow-up)"]);
}
