//! Typed extra state: `create_agent(model).state_schema::<S>()`.

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain::agents::middleware::{Hook, Middleware, TodoList};
use langchain::agents::*;
use langchain::testing::FakeChatModel;
use langchain::*;
use langgraph::{Context, InMemorySaver, RunConfig};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
struct Session {
    user: String,
    visits: u32,
    tags: BTreeMap<String, String>,
    note: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
struct Audit {
    visits: u32,
}

fn call(id: &str, name: &str, args: Value) -> ContentBlock {
    ContentBlock::ToolCall(ToolCall {
        extras: Default::default(),
        id: id.into(),
        name: name.into(),
        args,
    })
}

fn tool_turn(calls: Vec<ContentBlock>) -> Result<AiMessage> {
    Ok(AiMessage { content: calls, stop_reason: Some(StopReason::ToolUse), ..Default::default() })
}

fn answer(text: &str) -> Result<AiMessage> {
    Ok(AiMessage {
        content: vec![ContentBlock::text(text)],
        stop_reason: Some(StopReason::EndTurn),
        ..Default::default()
    })
}

/// Counts runs in the typed state, LangChain's middleware with a state schema.
struct CountVisits;

#[async_trait]
impl Middleware for CountVisits {
    fn state_schema(&self) -> Result<Option<StateSchema>> {
        StateSchema::of::<Audit>().map(Some)
    }

    async fn before_agent(&self, state: &AgentState, _: &Context) -> Result<Hook> {
        let audit: Audit = state.extra()?;
        Hook::default().set_state(&Audit { visits: audit.visits + 1 })
    }
}

#[derive(Deserialize, JsonSchema)]
struct TagArgs {
    key: String,
    value: String,
}

/// Reads the typed state and answers with a typed update.
fn tag_tool() -> Arc<dyn AgentTool> {
    let tool = FnAgentTool::new(
        "tag",
        "Tags the session.",
        |args: TagArgs, run: ToolRuntime| async move {
            let mut session: Session = run.extra()?;
            session.tags = BTreeMap::from([(args.key, args.value)]);
            let text = format!("{} has {} visits", session.user, session.visits);
            let update = AgentUpdate::default().set("tags", &session.tags)?;
            Ok(ToolOutput::from(text).with_update(update))
        },
    );
    Arc::new(tool.unwrap())
}

#[tokio::test]
async fn middleware_and_tools_share_typed_state() {
    let model = Arc::new(FakeChatModel::new([
        tool_turn(vec![call("1", "tag", json!({"key": "plan", "value": "pro"}))]),
        answer("done"),
    ]));
    let agent = create_agent(model)
        .state_schema::<Session>()
        .middleware(CountVisits)
        .agent_tool(tag_tool())
        .build()
        .unwrap();
    let fields: Vec<&str> = agent.state_schema().fields().collect();
    assert_eq!(fields, ["note", "tags", "user", "visits"]);

    let start = Session {
        user: "ada".into(),
        tags: BTreeMap::from([("old".into(), "x".into())]),
        ..Session::default()
    };
    let outcome = agent
        .invoke_with_state(vec![Message::human("hi")], &start, &RunConfig::default())
        .await
        .unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    // The tool saw the visit counted by the middleware before it.
    let tool_result = outcome.messages().iter().find_map(|m| match m {
        Message::Tool(t) => Some(t.content.clone()),
        _ => None,
    });
    assert_eq!(tool_result.as_deref(), Some("ada has 1 visits"));
    let session: Session = outcome.extra().unwrap();
    assert_eq!(session.user, "ada");
    assert_eq!(session.visits, 1);
    // `set` replaces: the old tag is gone.
    assert_eq!(session.tags, BTreeMap::from([("plan".into(), "pro".into())]));
    assert_eq!(outcome.extra::<Audit>().unwrap(), Audit { visits: 1 });
    assert_eq!(outcome.state.data["user"], json!("ada"));
}

#[test]
fn typed_state_round_trips_and_fills_defaults() {
    let session = Session {
        user: "bo".into(),
        visits: 3,
        tags: BTreeMap::from([("a".into(), "b".into())]),
        note: Some("hi".into()),
    };
    let mut state = AgentState::default();
    langgraph::State::apply(&mut state, AgentUpdate::default().set_state(&session).unwrap())
        .unwrap();
    assert_eq!(state.extra::<Session>().unwrap(), session);

    // Missing and null fields read as the default.
    let mut state = AgentState::default();
    state.data.insert("user".into(), json!("cy"));
    state.data.insert("note".into(), Value::Null);
    state.data.insert("unrelated".into(), json!([1, 2]));
    let read: Session = state.extra().unwrap();
    assert_eq!(read, Session { user: "cy".into(), ..Session::default() });

    // `None` removes the entry.
    let update = AgentUpdate::default().set("user", None::<String>).unwrap();
    langgraph::State::apply(&mut state, update).unwrap();
    assert!(!state.data.contains_key("user"));
}

#[test]
fn a_mismatched_field_is_named() {
    let mut state = AgentState::default();
    state.data.insert("user".into(), json!("ok"));
    state.data.insert("visits".into(), json!("many"));
    let error = state.extra::<Session>().unwrap_err().to_string();
    assert!(error.contains("`visits`"), "{error}");
}

#[test]
fn updates_merge_with_replace_semantics() {
    // As in Python, a key without a reducer takes the last value written.
    let mut first = AgentUpdate::default().set("tags", json!({"a": "1"})).unwrap();
    first.merge(AgentUpdate::default().with_data("tags", json!({"b": "2"})));
    let mut state = AgentState::default();
    state.data.insert("tags".into(), json!({"old": "x"}));
    langgraph::State::apply(&mut state, first).unwrap();
    assert_eq!(state.data["tags"], json!({"b": "2"}));
}

#[test]
fn clashing_or_reserved_fields_fail_the_build() {
    #[derive(Default, Serialize, Deserialize, JsonSchema)]
    struct Todos {
        todos: Vec<String>,
    }
    #[derive(Default, Serialize, Deserialize, JsonSchema)]
    struct Reserved {
        structured_response: String,
    }
    #[derive(Default, Serialize, Deserialize, JsonSchema)]
    struct Visits {
        /// Same type, other docs: no clash.
        visits: u32,
    }
    let model = || Arc::new(FakeChatModel::new([answer("x")]));
    let error = create_agent(model())
        .state_schema::<Todos>()
        .middleware(TodoList)
        .build()
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("`todos`") && error.contains("different schemas"), "{error}");

    let error = create_agent(model()).state_schema::<Reserved>().build().err().unwrap().to_string();
    assert!(error.contains("reserved"), "{error}");

    let error = create_agent(model()).state_schema::<u32>().build().err().unwrap().to_string();
    assert!(error.contains("named fields"), "{error}");

    let agent = create_agent(model()).state_schema::<Visits>().middleware(CountVisits).build();
    assert!(agent.is_ok());
    // Two middleware of one name are refused, as in Python.
    let error = create_agent(model())
        .middleware(CountVisits)
        .middleware(CountVisits)
        .build()
        .err()
        .unwrap();
    assert!(error.to_string().contains("duplicate middleware"), "{error}");
}

#[tokio::test]
async fn checkpoints_keep_typed_state_across_interrupts_and_runs() {
    let model = Arc::new(FakeChatModel::new([
        tool_turn(vec![call("1", "tag", json!({"key": "k", "value": "v"}))]),
        answer("first"),
        answer("second"),
    ]));
    let agent = create_agent(model)
        .state_schema::<Session>()
        .middleware(CountVisits)
        .agent_tool(tag_tool())
        .approve_tools(["tag"])
        .approve_by_interrupt()
        .checkpointer(Arc::new(InMemorySaver::new()))
        .build()
        .unwrap();
    let thread = RunConfig::thread("t").unwrap();
    let start = Session { user: "di".into(), ..Session::default() };
    let outcome =
        agent.invoke_with_state(vec![Message::human("go")], &start, &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Interrupted);
    assert_eq!(outcome.extra::<Session>().unwrap().visits, 1);

    let [(id, _)] = &outcome.approvals()[..] else { panic!("expected one request") };
    let outcome = agent.decide([(id.clone(), vec![Decision::Approve])], &thread).await.unwrap();
    assert_eq!(outcome.finish, Finish::Completed);
    let session: Session = outcome.extra().unwrap();
    assert_eq!((session.user.as_str(), session.visits), ("di", 1));
    assert_eq!(session.tags, BTreeMap::from([("k".into(), "v".into())]));

    // A later run of the conversation starts from the saved state.
    let outcome = agent.invoke(vec![Message::human("again")], &thread).await.unwrap();
    assert_eq!(outcome.text(), "second");
    let session: Session = outcome.extra().unwrap();
    assert_eq!((session.user.as_str(), session.visits), ("di", 2));
    assert_eq!(session.tags.len(), 1);
}

#[test]
fn create_agent_from_reports_unknown_models() {
    let error = create_agent_from("not-a-provider:model").err().unwrap();
    assert!(matches!(error, Error::InvalidInput(_) | Error::Config(_)), "{error}");
}
