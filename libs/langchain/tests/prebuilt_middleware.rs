//! Tool selection, tool emulation and PII hashing with scripted models.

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

fn tool(name: &str) -> FnTool {
    let real = format!("{name} ran");
    let description = format!("The {name} tool.");
    FnTool::new(name, description, move |_: Text| {
        let real = real.clone();
        async move { Ok(real) }
    })
    .unwrap()
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn calls(names: &[&str], text: &str) -> Result<AiMessage> {
    let call = |(i, name): (usize, &&str)| {
        ContentBlock::ToolCall(ToolCall {
            extras: Default::default(),
            id: i.to_string(),
            name: (*name).into(),
            args: json!({ "text": text }),
        })
    };
    Ok(AiMessage { content: names.iter().enumerate().map(call).collect(), ..Default::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn tool_names(request: &ChatRequest) -> Vec<&str> {
    request.tools.iter().map(|t| t.name.as_str()).collect()
}

fn tool_texts(messages: &[Message]) -> Vec<String> {
    messages.iter().filter(|m| matches!(m, Message::Tool(_))).map(Message::text).collect()
}

fn agent_with(model: Arc<FakeChatModel>, middleware: impl Middleware + 'static) -> Agent {
    let mut builder = Agent::builder(model);
    for name in ["alpha", "beta", "gamma", "delta"] {
        builder = builder.tool(tool(name));
    }
    builder.middleware(middleware).build().unwrap()
}

#[tokio::test]
async fn selector_narrows_tools_and_keeps_those_always_included() {
    let selector_model = fake(vec![says(r#"{"tools": ["gamma", "gamma", "beta"]}"#)]);
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new()
        .with_model(selector_model.clone())
        .with_max_tools(1)
        .with_always_include(["delta"]);
    let outcome = agent_with(main.clone(), selector).run("find gamma").await.unwrap();
    assert_eq!(outcome.text(), "done");
    // Duplicates are dropped, the limit applies, delta is always kept, last.
    assert_eq!(tool_names(&main.requests()[0]), ["gamma", "delta"]);
    let asked = &selector_model.requests()[0];
    let schema = &asked.output_schema.as_ref().unwrap().schema;
    let allowed: Vec<&Value> = schema["properties"]["tools"]["items"]["anyOf"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| &item["const"])
        .collect();
    assert_eq!(allowed, [&json!("alpha"), &json!("beta"), &json!("gamma")]);
    // Python sends the system prompt and the user's own message.
    assert_eq!(asked.messages.len(), 2);
    assert!(asked.messages[0].text().starts_with(DEFAULT_TOOL_SELECTION_PROMPT));
    assert!(asked.messages[0].text().contains("only the first 1 will be used"));
    assert_eq!(asked.messages[1].text(), "find gamma");
}

#[tokio::test]
async fn selector_may_drop_a_forced_tool_as_python_does() {
    // Python's selector does not look at `tool_choice`: a forced tool is
    // a candidate like the others.
    let forcing = wrap_model_call(|mut request, next| {
        Box::pin(async move {
            request.chat.tool_choice =
                Some(langchain::core::language_models::ToolChoice::Tool("alpha".into()));
            next.run(request).await
        })
    });
    let selector_model = fake(vec![says(r#"{"tools": ["beta"]}"#)]);
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new().with_model(selector_model);
    let mut builder = Agent::builder(main.clone());
    for name in ["alpha", "beta"] {
        builder = builder.tool(tool(name));
    }
    let agent = builder.middleware(forcing).middleware(selector).build().unwrap();
    let _ = agent.run("hi").await.unwrap();
    assert_eq!(tool_names(&main.requests()[0]), ["beta"]);
}

#[tokio::test]
async fn selector_honours_an_empty_selection() {
    let selector_model = fake(vec![says(r#"{"tools": []}"#)]);
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new().with_model(selector_model).with_always_include(["alpha"]);
    let _ = agent_with(main.clone(), selector).run("hi").await.unwrap();
    assert_eq!(tool_names(&main.requests()[0]), ["alpha"]);
}

#[tokio::test]
async fn selector_fails_like_python() {
    // Errors of the call, unknown names and missing tools to always include.
    let failures = [Err(Error::Config("down".into())), says(r#"{"tools":["x"]}"#)];
    for failure in failures {
        let main = fake(vec![says("done")]);
        let selector = LlmToolSelector::new().with_model(fake(vec![failure]));
        assert!(agent_with(main.clone(), selector).run("hi").await.is_err());
        assert!(main.requests().is_empty());
    }
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new()
        .with_model(fake(vec![says(r#"{"tools":[]}"#)]))
        .with_always_include(["nope"]);
    assert!(agent_with(main, selector).run("hi").await.is_err());

    // A malformed answer is asked again once, then fails by default.
    let selector_model = fake(vec![says("no json"), says(r#"{"tool": 1}"#)]);
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new().with_model(selector_model.clone());
    let error = agent_with(main.clone(), selector).run("hi").await.unwrap_err();
    assert!(error.to_string().contains("malformed response after 1 retries"), "{error}");
    assert_eq!(selector_model.requests().len(), 2);
    assert!(main.requests().is_empty());

    // A retry may fix it.
    let selector_model = fake(vec![says("no json"), says(r#"{"tools":["beta"]}"#)]);
    let main = fake(vec![says("done")]);
    let selector = LlmToolSelector::new().with_model(selector_model);
    let _ = agent_with(main.clone(), selector).run("hi").await.unwrap();
    assert_eq!(tool_names(&main.requests()[0]), ["beta"]);
}

#[tokio::test]
async fn selector_falls_back_as_told() {
    // The order the tools were given, as in Python.
    let all = ["alpha", "beta", "gamma", "delta"];
    let cases: [(OnParsingFailure, Vec<&str>); 4] = [
        (OnParsingFailure::All, all.to_vec()),
        (OnParsingFailure::None, vec![]),
        (OnParsingFailure::Tools(vec!["gamma".into(), "alpha".into()]), vec!["alpha", "gamma"]),
        (OnParsingFailure::Custom(Arc::new(|_| vec!["delta".into()])), vec!["delta"]),
    ];
    for (on_failure, expected) in cases {
        let main = fake(vec![says("done")]);
        let selector = LlmToolSelector::new()
            .with_model(fake(vec![says("no json")]))
            .with_max_retries(0)
            .with_max_tools(1)
            .with_on_parsing_failure(on_failure);
        let outcome = agent_with(main.clone(), selector).run("hi").await.unwrap();
        assert_eq!(outcome.text(), "done");
        // A fallback is not capped by `max_tools`.
        assert_eq!(tool_names(&main.requests()[0]), expected);
    }
}

#[tokio::test]
async fn emulator_replaces_only_the_chosen_tools() {
    let emulator_model = fake(vec![says("  sunny, 21 C \n")]);
    let main = fake(vec![calls(&["alpha", "beta", "missing"], "Ankara"), says("done")]);
    let emulator = ToolEmulator::new(emulator_model.clone()).with_tools(["alpha", "missing"]);
    let outcome = agent_with(main, emulator).run("weather?").await.unwrap();
    let results = tool_texts(outcome.messages());
    assert_eq!(results[..2], ["sunny, 21 C", "beta ran"]);
    // Unknown tools are not invented.
    assert_ne!(results[2], "sunny, 21 C");
    let asked = emulator_model.requests();
    assert_eq!(asked.len(), 1);
    let prompt = asked[0].messages[1].text();
    assert!(
        prompt.contains("alpha") && prompt.contains("The alpha tool.") && prompt.contains("Ankara")
    );
}

#[tokio::test]
async fn emulator_without_a_list_emulates_every_tool() {
    let main = fake(vec![calls(&["alpha", "beta"], "x"), says("done")]);
    let emulator = ToolEmulator::new(fake(vec![says("one"), says("two")]));
    let outcome = agent_with(main, emulator).run("go").await.unwrap();
    let mut results = tool_texts(outcome.messages());
    results.sort();
    assert_eq!(results, ["one", "two"]);
}

fn token_of(text: &str) -> &str {
    let start = text.find("<email_hash:").unwrap();
    let end = start + text[start..].find('>').unwrap();
    &text[start..=end]
}

#[tokio::test]
async fn hash_tokens_are_the_sha256_of_the_value_as_in_python() {
    let run = |main: Arc<FakeChatModel>| async move {
        let pii = Pii::new(PiiKind::Email, PiiStrategy::Hash).unwrap();
        agent_with(main, pii).run("mail a@b.com or a@b.com, not c@d.com").await.unwrap()
    };
    let main = fake(vec![calls(&["alpha"], "x"), says("done")]);
    let first = run(main).await;
    let text = first.messages()[0].text();
    assert!(!text.contains("a@b.com"));
    // hashlib.sha256(b"a@b.com").hexdigest()[:8], and the same for c@d.com.
    let token = token_of(&text);
    assert_eq!(token, "<email_hash:fb98d44a>");
    assert_eq!(text.matches(token).count(), 2);
    assert!(text.contains("<email_hash:d10560d1>"));

    // The same in every agent and every run.
    let second = run(fake(vec![says("done")])).await;
    assert_eq!(token_of(&second.messages()[0].text()), token);
}

#[tokio::test]
async fn custom_detectors_redact_tool_results_and_replies() {
    let phone = r"\b\d{3}-\d{4}\b";
    let main = fake(vec![calls(&["alpha"], "555-9876"), says("call 555-1234")]);
    let pii = Pii::custom("phone", phone, PiiStrategy::Redact)
        .unwrap()
        .apply_to_output(true)
        .apply_to_tool_results(true);
    let mut builder = Agent::builder(main.clone());
    let leaky =
        FnTool::new("alpha", "", |args: Text| async move { Ok(format!("dial {}", args.text)) });
    builder = builder.tool(leaky.unwrap());
    let agent = builder.middleware(pii).build().unwrap();
    let outcome = agent.run("my number is 555-0000").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "my number is [REDACTED_PHONE]");
    assert_eq!(tool_texts(&main.requests()[1].messages), ["dial [REDACTED_PHONE]"]);
    assert_eq!(outcome.text(), "call [REDACTED_PHONE]");

    // Each place can be switched off.
    let main = fake(vec![calls(&["alpha"], "x"), says("done")]);
    let pii = Pii::custom("secret", "ran", PiiStrategy::Mask)
        .unwrap()
        .apply_to_tool_results(false)
        .apply_to_input(false);
    let outcome = agent_with(main.clone(), pii).run("beta ran").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "beta ran");
    assert_eq!(tool_texts(outcome.messages()), ["alpha ran"]);

    // Any type name works, as in Python; unknown built-in types do not.
    assert!(Pii::custom("bad name", "x", PiiStrategy::Redact).is_ok());
    assert!(Pii::new("phone", PiiStrategy::Redact).is_err());
    assert!(Pii::custom("big", r"(?:\w{100}){100}", PiiStrategy::Redact).is_err());
}
