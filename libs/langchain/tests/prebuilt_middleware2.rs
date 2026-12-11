//! Refusals, tool errors, dynamic prompts, routing, provider features, PII
//! redaction and moderation, with scripted models and a mock HTTP server.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::RunConfig;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

/// A scripted model that reports another provider name.
struct Named {
    provider: &'static str,
    inner: Arc<FakeChatModel>,
}

#[async_trait]
impl ChatModel for Named {
    fn provider(&self) -> &str {
        self.provider
    }

    fn model_name(&self) -> &str {
        "named"
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.inner.generate(request).await
    }
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn named(provider: &'static str, inner: &Arc<FakeChatModel>) -> Arc<Named> {
    Arc::new(Named { provider, inner: Arc::clone(inner) })
}

fn echo_tool(name: &str) -> FnTool {
    FnTool::new(name, format!("The {name} tool."), |args: Text| async move {
        Ok(format!("echo {}", args.text))
    })
    .unwrap()
}

fn failing_tool() -> FnTool {
    FnTool::new("broken", "Always fails.", |_: Text| async move {
        Err::<String, _>(Error::Tool("database password is hunter2".into()))
    })
    .unwrap()
}

fn call(name: &str, args: serde_json::Value) -> Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: "c1".into(),
            name: name.into(),
            args,
        })],
        ..Default::default()
    })
}

fn tool_texts(messages: &[Message]) -> Vec<String> {
    messages.iter().filter(|m| matches!(m, Message::Tool(_))).map(Message::text).collect()
}

fn options<'a>(request: &'a ChatRequest, provider: &str) -> &'a serde_json::Value {
    &request.provider_options[provider]
}

// ---------------------------------------------------------------- refusal

#[tokio::test]
async fn refusal_becomes_an_error_and_fallback_can_catch_it() {
    let refusing = || {
        // Anthropic's refusal stop reason, with its `stop_details`.
        let mut reply = AiMessage {
            stop_reason: Some(StopReason::Refusal),
            ..AiMessage::new("I can't help with that")
        };
        reply.response_metadata.insert("stop_reason".into(), json!("refusal"));
        reply.response_metadata.insert(
            "stop_details".into(),
            json!({"category": "cyber", "explanation": "not allowed"}),
        );
        Ok(reply)
    };
    let model = fake(vec![refusing()]);
    let agent = Agent::builder(model).middleware(ModelRefusal::new()).build().unwrap();
    let error = agent.run("hi").await.unwrap_err();
    assert!(ModelRefusal::is_refusal(&error), "{error}");
    assert_eq!(
        error.to_string(),
        "Model refused to produce the requested output (category='cyber'): not allowed"
    );

    let primary = fake(vec![refusing()]);
    let backup = fake(vec![says("fine")]);
    let agent = Agent::builder(primary)
        .middleware(ModelFallback::new([backup as Arc<dyn ChatModel>]))
        .middleware(ModelRefusal::new())
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(outcome.text(), "fine");
    assert_eq!(outcome.finish, Finish::Completed);
}

#[tokio::test]
async fn a_refused_provider_answer_is_a_refusal_error() {
    // Python catches the `StructuredOutputValidationError` and raises the
    // refusal of its `ai_message` instead.
    let mut reply = AiMessage::new("");
    reply.additional_kwargs.insert("refusal".into(), json!("I can't help with that."));
    let model = fake(vec![Ok(reply)]);
    let format = ResponseFormat::from(ProviderStrategy::new(langchain_core::utils::OutputSchema {
        name: "answer".into(),
        schema: json!({"type": "object", "properties": {"a": {"type": "string"}}}),
    }));
    let agent = Agent::builder(model.clone())
        .response_format(format.clone())
        .middleware(ModelRefusal::new())
        .build()
        .unwrap();
    let error = agent.run("hi").await.unwrap_err();
    assert_eq!(
        error.to_string(),
        "Model refused to produce the requested output: I can't help with that."
    );

    let mut reply = AiMessage::new("");
    reply.additional_kwargs.insert("refusal".into(), json!("no"));
    let agent = Agent::builder(fake(vec![Ok(reply)])).response_format(format).build().unwrap();
    let error = agent.run("hi").await.unwrap_err();
    assert!(!ModelRefusal::is_refusal(&error));
    assert!(
        error.to_string().contains(
            "Failed to parse structured output for tool 'response_format': Native structured \
             output expected valid JSON for response_format"
        ),
        "{error}"
    );
}

// ---------------------------------------------------------------- tool error

#[tokio::test]
async fn tool_errors_are_mapped_by_the_handler() {
    let model = fake(vec![call("broken", json!({"text": "x"})), says("done")]);
    let handler = ToolError::new(|error, request| match error {
        Error::Tool(_) => Some(format!("{} failed", request.call.name).into()),
        _ => None,
    });
    let agent = Agent::builder(model).tool(failing_tool()).middleware(handler).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!(tool_texts(outcome.messages()), ["broken failed"]);
    assert!(matches!(&outcome.messages()[2], Message::Tool(result) if result.is_error));

    // Without content from the handler the error ends the run, as without
    // the middleware.
    let model = fake(vec![call("broken", json!({"text": "x"}))]);
    let keep = ToolError::new(|_, _| None);
    let agent = Agent::builder(model).tool(failing_tool()).middleware(keep).build().unwrap();
    assert!(matches!(agent.run("go").await, Err(Error::Tool(_))));
    let model = fake(vec![call("broken", json!({"text": "x"}))]);
    let agent = Agent::builder(model).tool(failing_tool()).build().unwrap();
    assert!(matches!(agent.run("go").await, Err(Error::Tool(_))));

    // Only the tools named are handled.
    let model = fake(vec![call("broken", json!({"text": "x"}))]);
    let other = ToolError::message("hidden").tools(["other"]);
    let agent = Agent::builder(model).tool(failing_tool()).middleware(other).build().unwrap();
    assert!(matches!(agent.run("go").await, Err(Error::Tool(_))));

    // Successful calls are not touched.
    let model = fake(vec![call("echo", json!({"text": "x"})), says("done")]);
    let agent = Agent::builder(model)
        .tool(echo_tool("echo"))
        .middleware(ToolError::message("hidden"))
        .build()
        .unwrap();
    assert_eq!(tool_texts(agent.run("go").await.unwrap().messages()), ["echo x"]);
}

// ---------------------------------------------------------------- dynamic prompt

struct Region(&'static str);

#[tokio::test]
async fn system_prompt_is_computed_per_call() {
    let model = fake(vec![call("echo", json!({"text": "x"})), says("done")]);
    let prompt = DynamicSystemPrompt::new(|state, context| {
        let region = context.context::<Region>().map_or("n/a", |r| r.0);
        Ok(format!("{} messages, region {region}", state.messages.len()))
    });
    let agent = Agent::builder(model.clone())
        .system("static")
        .tool(echo_tool("echo"))
        .middleware(prompt)
        .build()
        .unwrap();
    let config = RunConfig::default().with_context(Region("eu"));
    let _ = agent.invoke(vec![Message::human("hi")], &config).await.unwrap();
    let requests = model.requests();
    assert_eq!(requests[0].messages[0].text(), "1 messages, region eu");
    assert_eq!(requests[1].messages[0].text(), "3 messages, region eu");

    let model = fake(vec![says("done")]);
    let agent = Agent::builder(model.clone())
        .system("static")
        .middleware(DynamicSystemPrompt::new(|_, _| Ok("dynamic".into())).appending())
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert_eq!(model.requests()[0].messages[0].text(), "static\n\ndynamic");
}

// ---------------------------------------------------------------- router

#[tokio::test]
async fn a_function_routes_each_call() {
    let default = fake(vec![]);
    let big = fake(vec![says("big answer")]);
    let router = ModelRouter::new(|request| {
        let hard = request.chat.messages.iter().any(|m| m.text().contains("hard"));
        hard.then(|| "big".to_owned())
    })
    .route("big", big.clone(), serde_json::Value::Null);
    let agent = Agent::builder(default.clone()).middleware(router).build().unwrap();
    assert_eq!(agent.run("a hard one").await.unwrap().text(), "big answer");
    assert!(default.requests().is_empty());

    let router = ModelRouter::new(|_| Some("missing".into())).route("big", big, json!(null));
    let agent = Agent::builder(default).middleware(router).build().unwrap();
    assert!(matches!(agent.run("x").await, Err(Error::Config(_))));
}

#[tokio::test]
async fn a_judge_picks_the_route_once_per_run() {
    let judge = fake(vec![says(r#"{"route": "fast"}"#)]);
    let fast = fake(vec![call("echo", json!({"text": "x"})), says("fast answer")]);
    let powerful = fake(vec![]);
    let router = ModelRouter::with_judge(judge.clone(), "Prefer the cheapest model.")
        .route("fast", fast.clone(), json!("simple questions"))
        .route("powerful", powerful.clone(), json!("hard reasoning"));
    let agent =
        Agent::builder(fake(vec![])).tool(echo_tool("echo")).middleware(router).build().unwrap();
    let outcome = agent.run("what is 2+2").await.unwrap();
    assert_eq!(outcome.text(), "fast answer");
    assert_eq!(fast.requests().len(), 2);
    assert_eq!(judge.requests().len(), 1);
    assert_eq!(outcome.state.data[MODEL_ROUTE_KEY], json!({"route": "fast"}));
    let asked = &judge.requests()[0];
    assert!(asked.messages[1].text().contains("what is 2+2"));
    let schema = &asked.output_schema.as_ref().unwrap().schema;
    assert_eq!(schema["properties"]["route"]["enum"], json!(["fast", "powerful"]));

    let judge = fake(vec![says(r#"{"route": "nope"}"#)]);
    let router = ModelRouter::with_judge(judge, "").route("fast", fast, json!("x"));
    let agent = Agent::builder(fake(vec![])).middleware(router).build().unwrap();
    assert!(agent.run("q").await.is_err());
}

// ---------------------------------------------------------------- tool search

#[tokio::test]
async fn tool_search_marks_deferred_tools_per_provider() {
    let inner = fake(vec![says("ok")]);
    let agent = Agent::builder(named("anthropic", &inner))
        .tool(echo_tool("alpha"))
        .tool(echo_tool("beta"))
        .middleware(ProviderToolSearch::new(["beta"]))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    let request = &inner.requests()[0];
    assert_eq!(request.tools.len(), 2);
    assert_eq!(
        options(request, "anthropic"),
        &json!({
            "defer_loading": ["beta"],
            "server_tools": [
                {"type": "tool_search_tool_bm25_20251119", "name": "tool_search_tool_bm25"}
            ]
        })
    );

    let inner = fake(vec![says("ok")]);
    let agent = Agent::builder(named("openai", &inner))
        .tool(echo_tool("alpha"))
        .middleware(ProviderToolSearch::new(["alpha"]))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert_eq!(
        options(&inner.requests()[0], "openai"),
        &json!({"defer_loading": ["alpha"], "server_tools": [{"type": "tool_search"}]})
    );

    for (provider, names) in [("fake", vec!["alpha"]), ("anthropic", vec!["unknown"])] {
        let inner = fake(vec![says("ok")]);
        let agent = Agent::builder(named(provider, &inner))
            .tool(echo_tool("alpha"))
            .middleware(ProviderToolSearch::new(names))
            .build()
            .unwrap();
        assert!(matches!(agent.run("hi").await, Err(Error::Config(_))));
        assert!(inner.requests().is_empty());
    }
}

// ---------------------------------------------------------------- caching

#[tokio::test]
async fn prompt_caching_sets_cache_control_for_anthropic_only() {
    let inner = fake(vec![says("ok")]);
    let agent = Agent::builder(named("anthropic", &inner))
        .system("s")
        .middleware(AnthropicPromptCaching::new().with_ttl(CacheTtl::OneHour))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert_eq!(
        options(&inner.requests()[0], "anthropic"),
        &json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}})
    );

    let inner = fake(vec![says("ok")]);
    let agent = Agent::builder(named("anthropic", &inner))
        .middleware(AnthropicPromptCaching::new().with_min_messages(3))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert!(inner.requests()[0].provider_options.is_empty());

    let model = fake(vec![says("ok")]);
    let agent = Agent::builder(model.clone())
        .middleware(AnthropicPromptCaching::new().with_unsupported_model(UnsupportedModel::Ignore))
        .build()
        .unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert!(model.requests()[0].provider_options.is_empty());

    let agent = Agent::builder(fake(vec![says("ok")]))
        .middleware(AnthropicPromptCaching::new().with_unsupported_model(UnsupportedModel::Raise))
        .build()
        .unwrap();
    assert!(matches!(agent.run("hi").await, Err(Error::Config(_))));
}

// ---------------------------------------------------------------- pause turn

fn paused(text: &str, input_tokens: u64) -> Result<AiMessage> {
    Ok(AiMessage {
        stop_reason: Some(StopReason::Other("pause_turn".into())),
        usage: Some(Usage { input_tokens, output_tokens: 1, ..Usage::default() }),
        ..AiMessage::new(text)
    })
}

#[tokio::test]
async fn paused_turns_are_continued_and_joined() {
    let last = Ok(AiMessage {
        id: Some("last".into()),
        stop_reason: Some(StopReason::EndTurn),
        usage: Some(Usage { input_tokens: 5, output_tokens: 1, ..Usage::default() }),
        ..AiMessage::new(" world")
    });
    let inner = fake(vec![paused("hello", 10), last]);
    let agent = Agent::builder(named("anthropic", &inner))
        .middleware(AnthropicPauseTurn::new())
        .build()
        .unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(outcome.text(), "hello world");
    let reply = outcome.state.last_reply().unwrap();
    assert_eq!(reply.id.as_deref(), Some("last"));
    assert_eq!(reply.usage.as_ref().unwrap().input_tokens, 15);
    let requests = inner.requests();
    assert_eq!(requests.len(), 2);
    // The paused reply goes back unchanged, with no new user message.
    assert_eq!(requests[1].messages.last().unwrap().text(), "hello");
    assert_eq!(requests[1].messages.len(), requests[0].messages.len() + 1);

    let inner = fake(vec![paused("a", 1), paused("b", 1), paused("c", 1)]);
    let agent = Agent::builder(named("anthropic", &inner))
        .middleware(AnthropicPauseTurn::new().with_max_continuations(2))
        .build()
        .unwrap();
    let error = agent.run("hi").await.unwrap_err();
    assert!(AnthropicPauseTurn::is_limit_error(&error), "{error}");

    // Other providers pass through.
    let model = fake(vec![paused("a", 1)]);
    let agent = Agent::builder(model).middleware(AnthropicPauseTurn::new()).build().unwrap();
    assert_eq!(agent.run("hi").await.unwrap().text(), "a");
}

// ---------------------------------------------------------------- redaction

#[tokio::test]
async fn redaction_hides_values_from_the_model_and_restores_them() {
    let model = fake(vec![
        call("echo", json!({"text": "[REDACTED_EMPLOYEE_ID_1]"})),
        says("Done for [REDACTED_EMPLOYEE_ID_1]."),
    ]);
    let redaction = PiiRedaction::new()
        .rule("employee_id", r"EMP-\d{3}")
        .unwrap()
        .rule_with("ssn", r"\d{3}-\d{2}-\d{4}", PiiStrategy::Redact)
        .unwrap();
    let agent = Agent::builder(model.clone())
        .tool(echo_tool("echo"))
        .middleware(redaction)
        .build()
        .unwrap();
    let outcome = agent.run("Look up EMP-042, ssn 123-45-6789").await.unwrap();
    // The tool got the real value, and the saved answer has it too.
    assert_eq!(tool_texts(outcome.messages()), ["echo EMP-042"]);
    assert_eq!(outcome.text(), "Done for EMP-042.");
    // The model never saw it.
    for request in model.requests() {
        for message in &request.messages {
            assert!(!message.text().contains("EMP-042"), "{message:?}");
            assert!(!message.text().contains("123-45-6789"), "{message:?}");
        }
    }
    let first = model.requests()[0].messages[0].text();
    assert_eq!(first, "Look up [REDACTED_EMPLOYEE_ID_1], ssn [REDACTED_SSN]");
}

// ---------------------------------------------------------------- moderation

#[cfg(feature = "openai")]
mod moderation {
    use langchain::openai::{HttpConfig, ModerationClient};
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;

    fn verdict(flagged: bool) -> serde_json::Value {
        json!({
            "flagged": flagged,
            "categories": {"harassment": flagged, "self_harm": false},
            "category_scores": {"harassment": if flagged { 0.9 } else { 0.01 }, "self_harm": 0.0}
        })
    }

    async fn server(rules: &[(&str, bool)]) -> (MockServer, ModerationClient) {
        let server = MockServer::start().await;
        for (text, flagged) in rules {
            Mock::given(method("POST"))
                .and(path("/moderations"))
                .and(body_partial_json(json!({"input": [text]})))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_json(json!({"id": "m", "results": [verdict(*flagged)]})),
                )
                .mount(&server)
                .await;
        }
        let key = SecretString::new("sk-test");
        let client = ModerationClient::with_config(&key, HttpConfig::new(server.uri())).unwrap();
        (server, client)
    }

    #[tokio::test]
    async fn flagged_input_ends_the_run_before_the_model() {
        let (_server, client) = server(&[("bad words", true)]).await;
        let model = fake(vec![]);
        let agent = Agent::builder(model.clone())
            .middleware(OpenAiModeration::new(client))
            .build()
            .unwrap();
        let outcome = agent.run("bad words").await.unwrap();
        assert_eq!(outcome.finish, Finish::Stopped);
        assert_eq!(
            outcome.text(),
            "I'm sorry, but I can't comply with that request. It was flagged for harassment."
        );
        assert!(model.requests().is_empty());
    }

    #[tokio::test]
    async fn flagged_output_can_fail_or_be_replaced() {
        let (_server, client) = server(&[("hi", false), ("nasty reply", true)]).await;
        let agent = Agent::builder(fake(vec![says("nasty reply")]))
            .middleware(OpenAiModeration::new(client.clone()).with_exit(ModerationExit::Error))
            .build()
            .unwrap();
        let error = agent.run("hi").await.unwrap_err();
        assert!(OpenAiModeration::is_moderation_error(&error), "{error}");

        let moderation = OpenAiModeration::new(client)
            .with_exit(ModerationExit::Replace)
            .with_violation_message("[removed: {categories}]");
        let agent =
            Agent::builder(fake(vec![says("nasty reply")])).middleware(moderation).build().unwrap();
        let outcome = agent.run("hi").await.unwrap();
        assert_eq!(outcome.text(), "[removed: harassment]");
        assert_eq!(outcome.finish, Finish::Completed);
    }
}
