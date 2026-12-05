//! Structured final answers through the provider or through a tool call.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain::agents::*;
use langchain::core::language_models::ToolChoice;
use langchain::core::utils::OutputSchema;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
struct City {
    name: String,
    population: u64,
}

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
struct Weather {
    celsius: f64,
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall { id: id.into(), name: name.into(), args })
}

fn calls(content: Vec<ContentBlock>) -> Result<AiMessage> {
    Ok(AiMessage { content, stop_reason: Some(StopReason::ToolUse), ..Default::default() })
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::text(text)],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    })
}

fn city() -> ResponseSchema {
    ResponseSchema::of::<City>("city").unwrap()
}

fn ankara() -> Value {
    json!({"name": "Ankara", "population": 5_700_000})
}

fn tool_results(outcome: &AgentOutcome) -> Vec<(String, String, bool)> {
    outcome
        .messages()
        .iter()
        .filter_map(|m| match m {
            Message::Tool(t) => Some((t.tool_call_id.clone(), t.content.clone(), t.is_error)),
            _ => None,
        })
        .collect()
}

/// A scripted model whose provider enforces schemas.
struct Native(Arc<FakeChatModel>);

#[async_trait::async_trait]
impl ChatModel for Native {
    fn provider(&self) -> &str {
        "native"
    }

    fn model_name(&self) -> &str {
        "native"
    }

    fn supports_native_structured_output(&self) -> bool {
        true
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.0.generate(request).await
    }
}

#[tokio::test]
async fn a_valid_tool_call_is_the_answer_and_ends_the_run() {
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let agent =
        Agent::builder(model.clone()).response_format(ToolStrategy::new(city())).build().unwrap();
    let outcome = agent.run("capital?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(
        outcome.parse::<City>().unwrap(),
        City { name: "Ankara".into(), population: 5_700_000 }
    );
    assert_eq!(outcome.structured_response_name(), Some("city"));
    let results = tool_results(&outcome);
    assert_eq!(results.len(), 1);
    assert!(results[0].1.starts_with("Returning structured response: "));
    assert!(!results[0].2);

    let sent = &model.requests()[0];
    assert!(sent.output_schema.is_none());
    assert!(sent.tools.iter().any(|t| t.name == "city"));
    assert_eq!(sent.tool_choice, Some(ToolChoice::Required));
}

#[tokio::test]
async fn invalid_answers_are_sent_back_for_another_try() {
    let model = Arc::new(FakeChatModel::new([
        calls(vec![call("1", "city", json!({"name": 3, "population": 1}))]),
        calls(vec![call("2", "city", json!({"name": "Ankara"}))]),
        calls(vec![call("3", "city", json!({"name": "Ankara", "population": -1}))]),
        calls(vec![call("4", "city", ankara())]),
    ]));
    let agent =
        Agent::builder(model.clone()).response_format(ToolStrategy::new(city())).build().unwrap();
    let outcome = agent.run("capital?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    assert_eq!(model.requests().len(), 4);
    let results = tool_results(&outcome);
    let prefix = "Error: Failed to parse structured output for tool 'city': ";
    assert!(results[..3].iter().all(|r| r.1.starts_with(prefix) && r.2), "{results:?}");
    assert!(results[0].1.contains("arguments.name"));
    assert!(results[1].1.contains("population"));
    assert!(results[3].1.starts_with("Returning structured response"));
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
}

#[tokio::test]
async fn several_answers_in_one_reply_are_refused() {
    let model = Arc::new(FakeChatModel::new([
        calls(vec![call("1", "city", ankara()), call("2", "city", ankara())]),
        calls(vec![call("3", "city", ankara())]),
    ]));
    let agent = Agent::builder(model).response_format(ToolStrategy::new(city())).build().unwrap();
    let outcome = agent.run("capital?").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let results = tool_results(&outcome);
    for result in &results[..2] {
        assert!(result.1.starts_with("Error: Model incorrectly returned multiple structured"));
        assert!(result.1.contains("(city, city)") && result.2);
    }
}

#[tokio::test]
async fn a_union_lets_the_model_pick_the_format() {
    let model =
        Arc::new(FakeChatModel::new([calls(vec![call("1", "weather", json!({"celsius": 21.5}))])]));
    let strategy = ToolStrategy::new(city())
        .or(ResponseSchema::of::<Weather>("weather").unwrap().with_description("The weather."));
    let agent = Agent::builder(model.clone()).response_format(strategy).build().unwrap();
    let outcome = agent.run("weather?").await.unwrap();
    assert_eq!(outcome.structured_response_name(), Some("weather"));
    assert_eq!(outcome.parse::<Weather>().unwrap(), Weather { celsius: 21.5 });
    let tools = &model.requests()[0].tools;
    let weather = tools.iter().find(|t| t.name == "weather").unwrap();
    assert_eq!(weather.description, "The weather.");
    assert!(tools.iter().any(|t| t.name == "city"));
}

#[tokio::test]
async fn errors_can_fail_the_run_or_be_reworded() {
    let wrong = || calls(vec![call("1", "city", json!({}))]);

    let model = Arc::new(FakeChatModel::new([wrong(), wrong()]));
    let strategy = ToolStrategy::new(city()).fail_on_error();
    let agent = Agent::builder(model.clone()).response_format(strategy).build().unwrap();
    assert!(agent.run("x").await.is_err());
    assert_eq!(model.requests().len(), 1);

    let model = Arc::new(FakeChatModel::new([wrong(), wrong(), wrong()]));
    let strategy = ToolStrategy::new(city()).with_max_retries(1);
    let agent = Agent::builder(model.clone()).response_format(strategy).build().unwrap();
    assert!(agent.run("x").await.is_err());
    assert_eq!(model.requests().len(), 2);

    let model = Arc::new(FakeChatModel::new([wrong(), calls(vec![call("2", "city", ankara())])]));
    let strategy = ToolStrategy::new(city()).with_error_message("try again");
    let agent = Agent::builder(model).response_format(strategy).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(tool_results(&outcome)[0].1, "try again");

    let model = Arc::new(FakeChatModel::new([wrong(), calls(vec![call("2", "city", ankara())])]));
    let strategy = ToolStrategy::new(city()).with_tool_message("thanks").with_error_handler(
        |error| match error {
            StructuredOutputError::Invalid { name, .. } => Ok(format!("{name} is wrong")),
            other => Ok(other.to_string()),
        },
    );
    let agent = Agent::builder(model).response_format(strategy).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    let results = tool_results(&outcome);
    assert_eq!((results[0].1.as_str(), results[1].1.as_str()), ("city is wrong", "thanks"));

    let model = Arc::new(FakeChatModel::new([wrong()]));
    let strategy = ToolStrategy::new(city())
        .with_error_handler(|_| Err(Error::InvalidInput("give up".into())));
    let agent = Agent::builder(model).response_format(strategy).build().unwrap();
    assert!(agent.run("x").await.is_err());
}

#[tokio::test]
async fn other_calls_next_to_the_answer_are_not_run() {
    #[derive(Deserialize, JsonSchema)]
    struct Nothing {}
    let model = Arc::new(FakeChatModel::new([calls(vec![
        call("1", "probe", json!({})),
        call("2", "city", ankara()),
    ])]));
    let probe = FnTool::new("probe", "Probes.", |_: Nothing| async { panic!("must not run") });
    let agent = Agent::builder(model)
        .tool(probe.unwrap())
        .response_format(ToolStrategy::new(city()))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let results = tool_results(&outcome);
    assert_eq!(results.len(), 2);
    assert!(results.iter().any(|r| r.0 == "1" && r.1.starts_with("not run") && r.2));
}

#[tokio::test]
async fn the_default_strategy_follows_the_model() {
    let schema = || OutputSchema::of::<City>("city").unwrap();

    // Without native support, the schema becomes a tool.
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let agent = Agent::builder(model.clone()).response_format(schema()).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
    assert!(model.requests()[0].output_schema.is_none());

    // With it, the provider is asked for the schema.
    let fake = Arc::new(FakeChatModel::new([says(&ankara().to_string())]));
    let agent =
        Agent::builder(Arc::new(Native(fake.clone()))).response_format(schema()).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.structured_response(), Some(&ankara()));
    assert_eq!(outcome.parse::<City>().unwrap().population, 5_700_000);
    let sent = &fake.requests()[0];
    assert_eq!(sent.output_schema.as_ref().unwrap().name, "city");
    assert!(sent.tools.is_empty() && sent.tool_choice.is_none());

    // A union always needs tools.
    let fake = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let union = ResponseFormat::Auto(ToolStrategy::union([
        city(),
        ResponseSchema::of::<Weather>("weather").unwrap(),
    ]));
    let agent =
        Agent::builder(Arc::new(Native(fake.clone()))).response_format(union).build().unwrap();
    assert_eq!(agent.run("x").await.unwrap().structured_response_name(), Some("city"));
    assert!(fake.requests()[0].output_schema.is_none());
}

#[tokio::test]
async fn output_schema_still_asks_the_provider() {
    let model = Arc::new(FakeChatModel::new([says(&ankara().to_string())]));
    let agent = Agent::builder(model.clone())
        .output_schema(OutputSchema::of::<City>("city").unwrap())
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
    assert!(model.requests()[0].output_schema.is_some());
}

#[test]
fn format_names_must_not_clash_with_tools() {
    #[derive(Deserialize, JsonSchema)]
    struct Nothing {}
    let model = Arc::new(FakeChatModel::new([]));
    let tool = FnTool::new("city", "", |_: Nothing| async { Ok(String::new()) }).unwrap();
    let clash = Agent::builder(model.clone()).tool(tool).response_format(ToolStrategy::new(city()));
    assert!(clash.build().is_err());
    let twice = ToolStrategy::union([city(), city()]);
    assert!(Agent::builder(model).response_format(twice).build().is_err());
}

#[test]
fn plain_schemas_are_checked_too() {
    let schema = ResponseSchema::from(OutputSchema::of::<City>("city").unwrap());
    assert!(schema.validate(&ankara()).is_ok());
    let error = schema.validate(&json!({"name": "A", "population": 1, "x": 1})).unwrap_err();
    assert!(error.contains("unexpected field `x`"), "{error}");
    let error = schema.validate(&json!({"name": "A", "population": 1.5})).unwrap_err();
    assert!(error.contains("arguments.population"), "{error}");
}

#[tokio::test]
async fn a_new_run_forgets_the_old_answer() {
    let model = Arc::new(FakeChatModel::new([
        calls(vec![call("1", "city", ankara())]),
        says("no tools needed"),
    ]));
    let agent = Agent::builder(model)
        .response_format(ToolStrategy::new(city()))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = agent.invoke(vec![Message::human("a")], &thread).await.unwrap();
    assert!(first.structured_response().is_some());
    let second = agent.invoke(vec![Message::human("b")], &thread).await.unwrap();
    assert_eq!(second.finish, Finish::Completed);
    assert!(second.structured_response().is_none());
}
