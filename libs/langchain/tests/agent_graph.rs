//! The graph of an agent, laid out as Python's `create_agent` lays it out:
//! node names, step counts, and interrupts.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use futures::StreamExt;
use langchain::agents::middleware::*;
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::tools::FnTool;
use langchain::*;
use langgraph::{Context, EventKind, InMemorySaver, Input, RunConfig, StreamItem, StreamMode};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize, JsonSchema)]
struct Text {
    text: String,
}

fn echo() -> FnTool {
    FnTool::new("echo", "Repeats.", |x: Text| async move { Ok(x.text) }).unwrap()
}

fn calls_echo() -> Result<AiMessage> {
    let call = ToolCall {
        extras: Default::default(),
        id: "1".into(),
        name: "echo".into(),
        args: json!({ "text": "x" }),
    };
    Ok(AiMessage { content: vec![ContentBlock::ToolCall(call)], ..Default::default() })
}

fn fake(replies: Vec<Result<AiMessage>>) -> Arc<FakeChatModel> {
    Arc::new(FakeChatModel::new(replies))
}

/// Middleware with the given hooks, noting each call.
struct Probe {
    name: &'static str,
    hooks: Hooks,
    seen: Arc<Mutex<Vec<String>>>,
    end_before_model: bool,
}

impl Probe {
    fn new(name: &'static str, hooks: Hooks, seen: &Arc<Mutex<Vec<String>>>) -> Self {
        Self { name, hooks, seen: Arc::clone(seen), end_before_model: false }
    }

    fn note(&self, hook: &str) -> Result<Hook> {
        self.seen.lock().unwrap().push(format!("{}.{hook}", self.name));
        Ok(Hook::default())
    }
}

#[async_trait::async_trait]
impl Middleware for Probe {
    fn name(&self) -> String {
        self.name.into()
    }

    fn can_jump_to(&self, _: HookKind) -> Vec<Jump> {
        if self.end_before_model { vec![Jump::End] } else { Vec::new() }
    }

    fn hooks(&self) -> Hooks {
        self.hooks
    }

    async fn before_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note("before_agent")
    }

    async fn before_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        let hook = self.note("before_model")?;
        if self.end_before_model {
            return Ok(Hook { jump: Some(Jump::End), ..hook });
        }
        Ok(hook)
    }

    async fn after_model(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note("after_model")
    }

    async fn after_agent(&self, _: &AgentState, _: &Context) -> Result<Hook> {
        self.note("after_agent")
    }
}

fn agent(replies: Vec<Result<AiMessage>>, seen: &Arc<Mutex<Vec<String>>>) -> AgentBuilder {
    let a = Hooks::NONE.with_before_model().with_after_model();
    let b = Hooks::NONE.with_before_agent().with_before_model().with_after_agent();
    Agent::builder(fake(replies))
        .tool(echo())
        .middleware(Probe::new("A", a, seen))
        .middleware(Probe::new("B", b, seen))
}

/// The nodes Python's `create_agent` runs for this agent, in order.
const PYTHON_NODES: [&str; 11] = [
    "B.before_agent",
    "A.before_model",
    "B.before_model",
    "model",
    "A.after_model",
    "tools",
    "A.before_model",
    "B.before_model",
    "model",
    "A.after_model",
    "B.after_agent",
];

#[tokio::test]
async fn every_hook_is_a_node_named_as_in_python() {
    let seen = Arc::default();
    let agent = agent(vec![calls_echo(), Ok(AiMessage::new("done"))], &seen).build().unwrap();
    let input = Agent::input(vec![Message::human("hi")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Updates]).collect().await;
    let nodes: Vec<String> = items
        .iter()
        .filter_map(|item| match item.as_ref().unwrap() {
            StreamItem::Event(event) if matches!(event.kind, EventKind::Update(_)) => {
                Some(event.node.clone())
            }
            _ => None,
        })
        .collect();
    assert_eq!(nodes, PYTHON_NODES);
    // Hooks a middleware does not have are never called.
    let hooks: Vec<String> =
        PYTHON_NODES.iter().filter(|node| node.contains('.')).map(|node| (*node).into()).collect();
    assert_eq!(*seen.lock().unwrap(), hooks);
}

#[tokio::test]
async fn steps_are_counted_like_python() {
    // The input's own step (Python's `__start__`) and eleven nodes: a limit
    // of twelve steps is enough, eleven is not.
    let seen = Arc::default();
    let run = |limit: usize| {
        let agent = agent(vec![calls_echo(), Ok(AiMessage::new("done"))], &seen).build().unwrap();
        async move {
            let config = RunConfig::default().with_recursion_limit(limit);
            agent.invoke(vec![Message::human("hi")], &config).await
        }
    };
    assert_eq!(run(12).await.unwrap().finish, Finish::Completed);
    let error = run(11).await.unwrap_err();
    assert!(matches!(error, Error::LimitExceeded(_)), "{error}");
    assert!(error.to_string().contains("Recursion limit of 11 reached without hitting a stop"));
}

#[tokio::test]
async fn interrupts_name_python_s_nodes() {
    let seen = Arc::default();
    let built = agent(vec![Ok(AiMessage::new("done"))], &seen)
        .checkpointer(Arc::new(InMemorySaver::new()))
        .interrupt_before(["B.before_model"])
        .build()
        .unwrap();
    let config = RunConfig::thread("t").unwrap();
    let outcome = built.invoke(vec![Message::human("hi")], &config).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    assert_eq!(*seen.lock().unwrap(), ["B.before_agent", "A.before_model"]);
    let outcome = built.resume(Input::Continue, &config).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);

    // The old names of Rust's combined steps are gone.
    let error = agent(vec![], &seen).interrupt_before(["before_model"]).build().err().unwrap();
    assert!(error.to_string().contains("A.before_model, B.before_model"), "{error}");
}

#[test]
fn middleware_names_are_unique() {
    let seen = Arc::default();
    let error = Agent::builder(fake(vec![]))
        .middleware(Probe::new("A", Hooks::ALL, &seen))
        .middleware(Probe::new("A", Hooks::NONE, &seen))
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("Please remove duplicate middleware instances"));
}

/// Middleware that says nothing about its hooks.
struct Quiet;

#[async_trait::async_trait]
impl Middleware for Quiet {}

#[tokio::test]
async fn undeclared_hooks_all_get_a_node_named_after_the_type() {
    let agent = Agent::builder(fake(vec![Ok(AiMessage::new("hi"))])).middleware(Quiet).build();
    let agent = agent.unwrap();
    let input = Agent::input(vec![Message::human("hi")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Updates]).collect().await;
    let nodes: Vec<String> = items
        .iter()
        .filter_map(|item| match item.as_ref().unwrap() {
            StreamItem::Event(event) => Some(event.node.clone()),
            StreamItem::Output(_) => None,
        })
        .collect();
    let expected = [
        "Quiet.before_agent",
        "Quiet.before_model",
        "model",
        "Quiet.after_model",
        "Quiet.after_agent",
    ];
    assert_eq!(nodes, expected);
}

#[tokio::test]
async fn without_middleware_or_tools_only_the_model_runs() {
    let agent = Agent::builder(fake(vec![Ok(AiMessage::new("hi"))])).build().unwrap();
    let input = Agent::input(vec![Message::human("hi")]);
    let items: Vec<_> =
        agent.stream(input, &RunConfig::default(), &[StreamMode::Updates]).collect().await;
    assert_eq!(items.len(), 2);
    let error = Agent::builder(fake(vec![])).interrupt_before(["tools"]).build().err().unwrap();
    assert!(error.to_string().contains("it has model"), "{error}");
}

#[test]
fn built_in_middleware_has_python_s_names() {
    let model: Arc<dyn ChatModel> = fake(vec![]);
    let pii = Pii::new(PiiKind::Email, PiiStrategy::Redact).unwrap();
    let limit = ToolCallLimit { tool: Some("echo".into()), per_run: Some(1), ..Default::default() };
    assert_eq!(Summarization::new(Arc::clone(&model), 100).name(), "SummarizationMiddleware");
    assert_eq!(pii.name(), "PIIMiddleware[email]");
    assert_eq!(limit.name(), "ToolCallLimitMiddleware[echo]");
    assert_eq!(pii.hooks(), Hooks::NONE.with_before_model().with_after_model());
    let agent = Agent::builder(model).tool(echo()).middleware(pii).approve_by_interrupt();
    let error = agent.interrupt_after(["nowhere"]).build().err().unwrap();
    let text = error.to_string();
    assert!(text.contains("PIIMiddleware[email].before_model"), "{text}");
    assert!(text.contains("HumanInTheLoopMiddleware.after_model"), "{text}");
}

#[tokio::test]
async fn a_jump_to_the_end_goes_to_the_after_agent_hooks() {
    let seen = Arc::default();
    let mut a = Probe::new("A", Hooks::NONE.with_before_model(), &seen);
    a.end_before_model = true;
    let b = Probe::new("B", Hooks::NONE.with_after_agent(), &seen);
    let agent = Agent::builder(fake(vec![])).middleware(a).middleware(b).build().unwrap();
    let outcome = agent.run("hi").await.unwrap();
    assert_eq!(outcome.finish, Finish::Stopped);
    assert_eq!(*seen.lock().unwrap(), ["A.before_model", "B.after_agent"]);
}
