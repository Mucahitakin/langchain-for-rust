//! Middleware with scripted models.

#![allow(clippy::unwrap_used)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::utils::{OutputSchema, RetryPolicy};
use langchain::*;
use langgraph::{Context, EventKind, RunConfig, StreamItem, StreamMode};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

fn says(text: &str) -> Result<AiMessage> {
    Ok(AiMessage::new(text))
}

fn echoes(texts: &[&str]) -> Result<AiMessage> {
    let call = |(i, text): (usize, &&str)| {
        ContentBlock::ToolCall(ToolCall {
            id: i.to_string(),
            name: "echo".into(),
            args: json!({ "text": text }),
        })
    };
    Ok(AiMessage { content: texts.iter().enumerate().map(call).collect(), ..Default::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

fn tool_texts(messages: &[Message]) -> Vec<String> {
    messages.iter().filter(|m| matches!(m, Message::Tool(_))).map(Message::text).collect()
}

type Trace = Arc<Mutex<Vec<String>>>;

struct Tracer(&'static str, Trace);

impl Tracer {
    fn note(&self, what: &str) -> Result<Hook> {
        self.1.lock().unwrap().push(format!("{}{what}", self.0));
        Ok(Hook::default())
    }
}

#[async_trait::async_trait]
impl Middleware for Tracer {
    fn name(&self) -> String {
        format!("Tracer{}", self.0)
    }

    async fn before_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" begin")
    }
    async fn before_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" before")
    }
    async fn after_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" after")
    }
    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note(" end")
    }
    async fn wrap_model_call(&self, r: ModelRequest, next: NextModel<'_>) -> Result<AiMessage> {
        self.note(">")?;
        let reply = next.run(r).await;
        self.note("<")?;
        reply
    }
}

#[tokio::test]
async fn hooks_run_in_the_documented_order() {
    let trace = Trace::default();
    let agent = Agent::builder(fake(vec![says("hi")]))
        .middleware(Tracer("1", Arc::clone(&trace)))
        .middleware(Tracer("2", Arc::clone(&trace)))
        .build()
        .unwrap();
    let _ = agent.run("x").await.unwrap();
    let expected = [
        "1 begin", "2 begin", "1 before", "2 before", "1>", "2>", "2<", "1<", "2 after", "1 after",
        "2 end", "1 end",
    ];
    assert_eq!(*trace.lock().unwrap(), expected);
}

/// Sends the agent back until it has run often enough.
struct Again;

#[async_trait::async_trait]
impl Middleware for Again {
    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        Ok(Hook { jump: Some(Jump::Model), ..Hook::default() })
    }
}

#[tokio::test]
async fn jumping_back_forever_ends_at_the_step_limit() {
    // As in Python: the jump is allowed after the turn limit, the limit ends
    // the run again each time, and the recursion limit of 9 999 steps ends
    // the loop with an error.
    let model = fake((0..20).map(|_| says("hi")).collect());
    let limits = AgentLimits { max_turns: 4, ..Default::default() };
    let agent = Agent::builder(model.clone()).middleware(Again).limits(limits).build().unwrap();
    let error = agent.run("x").await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    assert!(error.to_string().contains("Recursion limit of 9999 reached"), "{error}");
    assert_eq!(model.requests().len(), 4);

    // A step limit of the run's config replaces the agent's.
    let model = fake((0..20).map(|_| says("hi")).collect());
    let agent = Agent::builder(model.clone()).middleware(Again).limits(limits).build().unwrap();
    let config = RunConfig::default().with_step_limit(30);
    let error = agent.invoke(vec![Message::human("x")], &config).await.unwrap_err();
    assert!(error.to_string().contains("Recursion limit of 30 reached"), "{error}");
    assert_eq!(model.requests().len(), 4);
}

#[tokio::test]
async fn summarizes_without_separating_calls_from_results() {
    let long = "word ".repeat(200);
    let model = fake(vec![echoes(&[&long]), echoes(&["a", "b"]), says("SHORT"), says("done")]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(Summarization::new(model.clone(), 400).with_keep_messages(1))
        .build()
        .unwrap();
    let outcome = agent.run("start").await.unwrap();
    assert_eq!(outcome.text(), "done");
    let requests = model.requests();
    assert!(requests[2].messages[1].text().contains("user: start"));
    let last = &requests[3].messages;
    assert_eq!(last.len(), 4);
    assert!(last[0].text().contains("SHORT"));
    assert!(matches!(&last[1], Message::Ai(reply) if reply.tool_calls().count() == 2));
}

#[tokio::test]
async fn clears_old_results_only_for_the_model() {
    let model = fake(vec![echoes(&["first"]), echoes(&["second"]), says("done")]);
    let agent = Agent::builder(model.clone())
        .tool(echo())
        .middleware(ContextEditing { trigger_tokens: 0, keep: 1 })
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(tool_texts(&model.requests()[2].messages), ["[cleared]", "second"]);
    assert_eq!(tool_texts(outcome.messages()), ["first", "second"]);
}

#[tokio::test]
async fn limits_calls_of_a_tool() {
    let model = fake(vec![echoes(&["a", "b", "c"]), echoes(&["d"]), says("done")]);
    let limit = ToolCallLimit { per_run: Some(2), ..Default::default() };
    let agent = Agent::builder(model).tool(echo()).middleware(limit).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    let denied = "the limit for this tool was reached";
    // A denied call is answered in the hook's step, before the others run,
    // like a rejection of Python's `HumanInTheLoopMiddleware`.
    assert_eq!(tool_texts(outcome.messages()), [denied, "a", "b", denied]);
}

#[tokio::test(start_paused = true)]
async fn falls_back_and_retries() {
    let overloaded = || Error::Transport { message: "busy".into(), retryable: true };
    let broken = fake(vec![Err(overloaded()), Err(Error::Config("key".into()))]);
    let agent = Agent::builder(broken.clone())
        .middleware(ModelFallback::new([fake(vec![says("backup")]) as Arc<dyn ChatModel>]))
        .middleware(ModelRetry::default())
        .build()
        .unwrap();
    assert_eq!(agent.run("x").await.unwrap().text(), "backup");
    assert_eq!(broken.requests().len(), 2);

    for (named, expected) in [("flaky", 3), ("other", 1)] {
        let runs = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&runs);
        let flaky = FnTool::new("flaky", "", move |_: Text| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Err(Error::Timeout(Duration::ZERO)) }
        });
        let call = ToolCall { id: "1".into(), name: "flaky".into(), args: json!({"text": ""}) };
        let call = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
        let agent = Agent::builder(fake(vec![Ok(call), says("ok")]))
            .tool(flaky.unwrap())
            .middleware(ToolRetry::new([named], RetryPolicy::default()))
            .build()
            .unwrap();
        let outcome = agent.run("x").await.unwrap();
        assert_eq!(tool_texts(outcome.messages()), ["the tool failed"]);
        assert_eq!(runs.load(Ordering::SeqCst), expected);
    }
}

#[tokio::test]
async fn personal_data_does_not_reach_the_model() {
    let model = fake(vec![echoes(&["reach c@d.org"]), says("done")]);
    let pii = Pii::new(PiiKind::Email, PiiStrategy::Redact).unwrap().apply_to_tool_results(true);
    let agent = Agent::builder(model.clone()).tool(echo()).middleware(pii).build().unwrap();
    let outcome = agent.run("I am a@b.com").await.unwrap();
    assert_eq!(outcome.messages()[0].text(), "I am [REDACTED_EMAIL]");
    assert_eq!(tool_texts(&model.requests()[1].messages), ["reach [REDACTED_EMAIL]"]);
}

#[tokio::test]
async fn keeps_a_todo_list() {
    let args = json!({"todos": [{"content": "plan", "status": "in_progress"}]});
    let call = ToolCall { id: "1".into(), name: "write_todos".into(), args };
    let call = AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() };
    let model = fake(vec![Ok(call), says("ok")]);
    let agent = Agent::builder(model.clone()).middleware(TodoList).build().unwrap();
    let outcome = agent.run("x").await.unwrap();
    let todos = TodoList::read(&outcome.state);
    assert_eq!((todos[0].content.as_str(), todos[0].status), ("plan", TodoStatus::InProgress));
    assert!(model.requests()[0].messages[0].text().contains("write_todos"));
}

#[tokio::test]
async fn tools_can_change_different_fields_at_the_same_time() {
    let put = |args: Text, runtime: ToolRuntime| async move {
        let value = if args.text == "x" { Value::Null } else { json!(runtime.call_id) };
        let update = AgentUpdate::default().with_data("map", json!({ args.text: value }));
        Ok(ToolOutput::from(String::new()).with_update(update))
    };
    let tool = FnAgentTool::new("echo", "", put).unwrap();
    let agent = Agent::builder(fake(vec![echoes(&["a", "b", "x"]), says("ok")]))
        .agent_tool(Arc::new(tool))
        .build()
        .unwrap();
    let outcome = agent.run("x").await.unwrap();
    assert_eq!(outcome.state.data["map"], json!({"a": "0", "b": "1"}));
}

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
struct City {
    name: String,
}

#[tokio::test]
async fn streams_and_parses_structured_answers() {
    let agent = Agent::builder(fake(vec![says(r#"{"name":"Ankara"}"#)]))
        .output_schema(OutputSchema::of::<City>("city").unwrap())
        .build()
        .unwrap();
    let input = Agent::input(vec![Message::human("capital?")]);
    let mut stream = agent.stream(input, &RunConfig::default(), &[StreamMode::Messages]);
    let (mut text, mut answer) = (String::new(), None);
    while let Some(item) = stream.next().await {
        match item.unwrap() {
            StreamItem::Event(event) => {
                if let EventKind::Message(chunk) = event.kind {
                    text.push_str(&chunk.text());
                }
            }
            StreamItem::Output(output) => answer = Some(AgentOutcome::from(output)),
        }
    }
    assert_eq!(text, r#"{"name":"Ankara"}"#);
    assert_eq!(answer.unwrap().parse::<City>().unwrap(), City { name: "Ankara".into() });
}

#[tokio::test]
async fn model_call_limit_ends_or_fails_the_run() {
    let replies = || vec![echoes(&["a"]), echoes(&["b"]), says("done")];
    let limit = ModelCallLimit { per_run: Some(2), ..ModelCallLimit::default() };
    let model = Arc::new(FakeChatModel::new(replies()));
    let agent =
        Agent::builder(model.clone()).tool(echo()).middleware(limit.clone()).build().unwrap();
    let outcome = agent.run("go").await.unwrap();
    assert_eq!((outcome.finish, model.requests().len()), (Finish::Stopped, 2));

    let failing = ModelCallLimit { error: true, ..limit };
    let model = Arc::new(FakeChatModel::new(replies()));
    let agent = Agent::builder(model).tool(echo()).middleware(failing).build().unwrap();
    assert!(matches!(agent.run("go").await, Err(Error::LimitExceeded(_))));
}

#[tokio::test]
async fn one_stream_reports_nodes_tools_and_tokens() {
    let agent =
        Agent::builder(fake(vec![echoes(&["hi"]), says("done")])).tool(echo()).build().unwrap();
    let input = Agent::input(vec![Message::human("go")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &StreamMode::ALL).collect().await;
    let mut seen = Vec::new();
    for item in items {
        if let StreamItem::Event(event) = item.unwrap() {
            match event.kind {
                EventKind::ToolStarted(call) => {
                    seen.push(format!("start {} {}", call.name, call.args))
                }
                EventKind::ToolEnded(result) => {
                    seen.push(format!("end {} {}", result.name, result.content))
                }
                EventKind::Message(chunk) if !chunk.text().is_empty() => {
                    seen.push(format!("token {}", chunk.text()))
                }
                _ => {}
            }
        }
    }
    assert_eq!(seen, [r#"start echo {"text":"hi"}"#, "end echo hi", "token done"]);
}
