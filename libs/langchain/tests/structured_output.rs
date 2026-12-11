//! Structured final answers through the provider or through a tool call.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain::agents::middleware::{
    ModelRequest, ModelResponse, StructuredResponse, wrap_model_call,
};
use langchain::agents::*;
use langchain::core::language_models::{StructuredOutputStyle, ToolChoice};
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
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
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

/// A scripted model whose profile says it supports native structured output.
struct Native(Arc<FakeChatModel>);

#[async_trait::async_trait]
impl ChatModel for Native {
    fn provider(&self) -> &str {
        "native"
    }

    fn model_name(&self) -> &str {
        "native"
    }

    fn profile(&self) -> Option<ModelProfile> {
        Some(ModelProfile { structured_output: Some(true), ..ModelProfile::default() })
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
    assert_eq!(sent.tool_choice, Some(ToolChoice::Any));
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
    // As in Python, whose retry `ToolMessage` keeps the status "success".
    assert!(results[..3].iter().all(|r| r.1.starts_with(prefix) && !r.2), "{results:?}");
    assert!(results[0].1.contains("arguments.name"));
    assert!(results[1].1.contains("population"));
    assert_eq!(
        results[3].1,
        "Returning structured response: {'name': 'Ankara', 'population': 5700000}"
    );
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
        assert!(result.1.contains("(city, city) when only one is expected") && !result.2);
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
async fn other_calls_next_to_the_answer_still_run() {
    // Python's `model_to_tools` edge sends the other calls to the tools, and
    // `tools_to_model` then ends the run, a structured-output tool having a
    // result.
    #[derive(Deserialize, JsonSchema)]
    struct Nothing {}
    let model = Arc::new(FakeChatModel::new([calls(vec![
        call("1", "probe", json!({})),
        call("2", "city", ankara()),
    ])]));
    let probe = FnTool::new("probe", "Probes.", |_: Nothing| async { Ok("probed".to_owned()) });
    let agent = Agent::builder(model.clone())
        .tool(probe.unwrap())
        .response_format(ToolStrategy::new(city()))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(model.requests().len(), 1);
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
    let results = tool_results(&outcome);
    assert_eq!(results.len(), 2);
    assert!(results.iter().any(|r| r.0 == "1" && r.1 == "probed" && !r.2));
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

    // A union is Python's `ProviderStrategy(A | B)`, which its
    // `_SchemaSpec` refuses.
    let fake = Arc::new(FakeChatModel::new([says(r#"{"celsius": 21.5}"#)]));
    let union = ResponseFormat::Auto(ToolStrategy::union([
        city(),
        ResponseSchema::of::<Weather>("weather").unwrap(),
    ]));
    let agent =
        Agent::builder(Arc::new(Native(fake.clone()))).response_format(union).build().unwrap();
    let error = agent.run("x").await.unwrap_err().to_string();
    assert!(error.contains("Unsupported schema type: <class 'types.UnionType'>."), "{error}");
    assert!(fake.requests().is_empty());

    // A raw schema with `oneOf` goes to the provider whole, and is one
    // tool per member with a tool strategy, as in Python.
    let one_of = OutputSchema {
        name: "pick".into(),
        schema: json!({"oneOf": [
            {"title": "a", "type": "object", "properties": {"x": {"type": "integer"}}},
            {"title": "b", "type": "object", "properties": {"y": {"type": "string"}}},
        ]}),
    };
    let strategy = ToolStrategy::new(one_of.clone());
    let names: Vec<&str> = strategy.schemas().iter().map(|s| s.schema.name.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
    let fake = Arc::new(FakeChatModel::new([says(r#"{"x": 1}"#)]));
    let agent = Agent::builder(Arc::new(Native(fake.clone())))
        .response_format(ResponseFormat::Auto(strategy))
        .build()
        .unwrap();
    let _ = agent.run("x").await.unwrap();
    assert_eq!(fake.requests()[0].output_schema.as_ref().unwrap().name, "pick");
}

#[tokio::test]
async fn openai_compatible_models_get_strict_tools_with_the_provider_strategy() {
    // Python's `_is_openai_compatible_model`: `bind_tools(..., strict=True)`.
    for (style, strict) in
        [(StructuredOutputStyle::OPENAI, Some(true)), (StructuredOutputStyle::LANGCHAIN_CORE, None)]
    {
        let model = Arc::new(
            FakeChatModel::new([says(&ankara().to_string())]).with_structured_output_style(style),
        );
        let agent = Agent::builder(model.clone())
            .output_schema(OutputSchema::of::<City>("city").unwrap())
            .build()
            .unwrap();
        let _ = agent.run("x").await.unwrap();
        assert_eq!(model.requests()[0].strict, strict);
    }
}

#[tokio::test]
async fn raw_json_schemas_are_not_validated() {
    // Python's `_parse_with_schema` returns the data of a `json_schema` kind
    // as it is, with a tool strategy and with the provider.
    let raw = OutputSchema {
        name: "city".into(),
        schema: json!({
            "type": "object",
            "description": "A city.",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }),
    };
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", json!({"name": 3}))])]));
    let agent = Agent::builder(model.clone())
        .response_format(ToolStrategy::new(raw.clone()))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.structured_response(), Some(&json!({"name": 3})));
    // `_SchemaSpec.description`: the schema's own description.
    let tool = model.requests()[0].tools.iter().find(|t| t.name == "city").cloned().unwrap();
    assert_eq!(tool.description, "A city.");

    let model = Arc::new(FakeChatModel::new([says(r#"{"other": true}"#)]));
    let agent = Agent::builder(model).output_schema(raw).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.structured_response(), Some(&json!({"other": true})));

    // A typed schema without a description has an empty one.
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let agent =
        Agent::builder(model.clone()).response_format(ToolStrategy::new(city())).build().unwrap();
    let _ = agent.run("x").await.unwrap();
    let tool = model.requests()[0].tools.iter().find(|t| t.name == "city").cloned().unwrap();
    assert_eq!(tool.description, "");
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
    assert_eq!(model.requests()[0].output_schema_strict, None);
}

#[tokio::test]
async fn a_strict_provider_strategy_asks_for_strict_output() {
    // Python's `to_model_kwargs` sends `"strict": true` only when strict.
    for (strict, sent) in [(true, Some(true)), (false, None)] {
        let model = Arc::new(FakeChatModel::new([says(&ankara().to_string())]));
        let strategy =
            ProviderStrategy::new(OutputSchema::of::<City>("city").unwrap()).with_strict(strict);
        let agent = Agent::builder(model.clone()).response_format(strategy).build().unwrap();
        let outcome = agent.run("x").await.unwrap();
        assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
        assert_eq!(model.requests()[0].output_schema_strict, sent);
    }
}

#[tokio::test]
async fn middleware_can_change_the_response_format() {
    // Python's `request.override(response_format=...)`: a middleware may
    // switch to the provider, drop the format, or narrow a union.
    let weather = || ResponseSchema::of::<Weather>("weather").unwrap();
    let to_provider = wrap_model_call(|request: ModelRequest, next| {
        Box::pin(async move {
            let strategy = ProviderStrategy::new(OutputSchema::of::<City>("city").unwrap());
            next.call(request.with_response_format(Some(strategy.into()))).await
        })
    });
    let model = Arc::new(FakeChatModel::new([says(&ankara().to_string())]));
    let agent = Agent::builder(model.clone())
        .response_format(ToolStrategy::new(city()))
        .middleware(to_provider)
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
    let sent = &model.requests()[0];
    assert!(sent.output_schema.is_some() && sent.tools.is_empty());

    let narrow = wrap_model_call(|request: ModelRequest, next| {
        Box::pin(async move {
            let format = ResponseFormat::Tool(ToolStrategy::new(city()));
            next.call(request.with_response_format(Some(format))).await
        })
    });
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let agent = Agent::builder(model.clone())
        .response_format(ToolStrategy::new(city()).or(weather()))
        .middleware(narrow)
        .build()
        .unwrap();
    assert_eq!(agent.run("x").await.unwrap().finish, Finish::Completed);
    let names: Vec<_> = model.requests()[0].tools.iter().map(|t| t.name.clone()).collect();
    assert_eq!(names, ["city"]);

    // A tool strategy may not add schemas the agent was not made with.
    let widen = wrap_model_call(|request: ModelRequest, next| {
        Box::pin(async move {
            let format = ResponseFormat::Tool(ToolStrategy::new(
                ResponseSchema::of::<Weather>("weather").unwrap(),
            ));
            next.call(request.with_response_format(Some(format))).await
        })
    });
    let model = Arc::new(FakeChatModel::new([says("x")]));
    let agent = Agent::builder(model)
        .response_format(ToolStrategy::new(city()))
        .middleware(widen)
        .build()
        .unwrap();
    let error = agent.run("x").await.unwrap_err();
    assert!(error.to_string().contains(
        "ToolStrategy specifies tool 'weather' which wasn't declared in the original response \
         format when creating the agent."
    ));
}

#[tokio::test]
async fn a_middleware_can_return_a_structured_response() {
    // Python's `ModelResponse(result=..., structured_response=...)` from
    // `wrap_model_call` sets the answer and ends the run.
    let answer = wrap_model_call(|_request: ModelRequest, _next| {
        Box::pin(async move {
            Ok(ModelResponse::new(
                vec![Message::Ai(AiMessage::new("cached"))],
                Some(StructuredResponse { name: "city".into(), value: ankara() }),
            ))
        })
    });
    let model = Arc::new(FakeChatModel::new([]));
    let agent = Agent::builder(model)
        .response_format(ToolStrategy::new(city()))
        .middleware(answer)
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
    assert_eq!(outcome.text(), "cached");

    // A middleware that passes the reply on keeps the answer below it.
    let passing = wrap_model_call(|request: ModelRequest, next| {
        Box::pin(async move { next.run(request).await })
    });
    let model = Arc::new(FakeChatModel::new([calls(vec![call("1", "city", ankara())])]));
    let agent = Agent::builder(model)
        .response_format(ToolStrategy::new(city()))
        .middleware(passing)
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.parse::<City>().unwrap().name, "Ankara");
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
fn only_typed_schemas_are_checked() {
    // A raw JSON Schema is Python's `json_schema` kind: not validated.
    let schema = ResponseSchema::from(OutputSchema::of::<City>("city").unwrap());
    assert!(schema.validate(&json!({"name": "A", "population": 1.5})).is_ok());
    let schema = city();
    assert!(schema.validate(&ankara()).is_ok());
    let error = schema.validate(&json!({"name": "A", "population": 1.5})).unwrap_err();
    assert!(error.contains("arguments.population"), "{error}");
}

#[tokio::test]
async fn a_new_run_forgets_the_old_answer() {
    let model = Arc::new(FakeChatModel::new([
        calls(vec![call("1", "city", ankara())]),
        says("no tools needed"),
        calls(vec![call("2", "city", json!({"name": "Izmir", "population": 1}))]),
    ]));
    let agent = Agent::builder(model)
        .response_format(ToolStrategy::new(city()))
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let first = agent.invoke(vec![Message::human("a")], &thread).await.unwrap();
    assert!(first.structured_response().is_some());
    // Python clears the answer at every model call, so the old one does not
    // end the new run: without an answer the model is asked again.
    let second = agent.invoke(vec![Message::human("b")], &thread).await.unwrap();
    assert_eq!(second.finish, Finish::Completed);
    assert_eq!(second.parse::<City>().unwrap().name, "Izmir");
}

/// A scripted model with this name and, optionally, a profile.
struct Named {
    name: &'static str,
    profile: Option<ModelProfile>,
}

#[async_trait::async_trait]
impl ChatModel for Named {
    fn provider(&self) -> &str {
        "named"
    }

    fn model_name(&self) -> &str {
        self.name
    }

    fn profile(&self) -> Option<ModelProfile> {
        self.profile.clone()
    }

    async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
        says("")
    }
}

fn named(name: &'static str, structured_output: Option<bool>) -> Named {
    let profile = structured_output
        .map(|value| ModelProfile { structured_output: Some(value), ..ModelProfile::default() });
    Named { name, profile }
}

#[test]
fn provider_strategy_follows_python_supports_provider_strategy() {
    // The profile decides first.
    assert!(supports_provider_strategy(&named("anything", Some(true)), false));
    assert!(!supports_provider_strategy(&named("anything", Some(false)), false));
    assert!(!supports_provider_strategy(&named("anything", None), false));
    // Gemini before the 3 series cannot combine it with tools.
    assert!(supports_provider_strategy(&named("gemini-2.5-flash", Some(true)), false));
    assert!(!supports_provider_strategy(&named("gemini-2.5-flash", Some(true)), true));
    assert!(supports_provider_strategy(&named("models/Gemini-3-pro", Some(true)), true));
    // Otherwise known names match whole segments, case-insensitively.
    for name in [
        "gpt-4o",
        "openai:gpt-4o-mini",
        "GPT-4.1",
        "gpt-5.2-2025-12-11",
        "gpt-5.4-nano",
        "claude-opus-4-6",
        "anthropic/claude-sonnet-4-5-20250929",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0",
        "grok-4.1-fast",
    ] {
        assert!(supports_provider_strategy(&named(name, None), true), "{name}");
    }
    for name in ["gpt-4o1", "my-gpt-4o", "gpt-5.2-mini", "claude-opus-4-1", "gpt-4", "", "fake"] {
        assert!(!supports_provider_strategy(&named(name, None), false), "{name}");
    }
    // A profile saying false still falls back to the names, as in Python.
    assert!(supports_provider_strategy(&named("gpt-4o", Some(false)), false));
    // Every pattern compiles.
    for pattern in FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT {
        assert!(regex_compiles(pattern), "{pattern}");
    }
}

fn regex_compiles(pattern: &str) -> bool {
    // A pattern that does not compile matches nothing; check through a name
    // each one is meant to match.
    let samples = [
        "gpt-4.1",
        "gpt-4o",
        "gpt-5",
        "gpt-5.1",
        "gpt-5.2",
        "gpt-5.2-chat",
        "gpt-5.3",
        "gpt-5.4",
        "gpt-5.4-mini",
        "gpt-5.5",
        "gpt-6-sol",
        "claude-fable-5",
        "claude-haiku-4-5",
        "claude-opus-4-5",
        "claude-sonnet-4-6",
        "grok-4",
        "grok-build",
    ];
    let index = FALLBACK_MODELS_WITH_STRUCTURED_OUTPUT.iter().position(|p| *p == pattern);
    index.is_some_and(|i| supports_provider_strategy(&named(samples[i], None), false))
}
