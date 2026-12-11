//! Compiled graphs as nodes, ported from the subgraph tests of
//! `tests/test_pregel.py` and `tests/test_pregel_async.py`: shared keys,
//! persistence per call, per thread or none, interrupts and pauses inside
//! subgraphs, `Command.PARENT`, and `get_state(subgraphs=True)`.
#![allow(clippy::unwrap_used, clippy::panic)]

use std::sync::Arc;

use langchain_core::Error;
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

fn append(mut a: Vec<String>, b: Vec<String>) -> Vec<String> {
    a.extend(b);
    a
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Parent {
    foo: String,
    log: Vec<String>,
}

impl State for Parent {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(StateSchema::new().reducer("log", append))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Child {
    foo: String,
    bar: String,
    visits: Vec<String>,
}

impl State for Child {
    type Update = Value;

    fn schema() -> Option<StateSchema> {
        Some(StateSchema::new().reducer("visits", append))
    }
}

fn saver() -> Arc<dyn CheckpointSaver> {
    Arc::new(InMemorySaver::new())
}

fn thread() -> RunConfig {
    RunConfig::thread("1").unwrap()
}

fn parent_with(child: Graph<Child>, saver: Option<Arc<dyn CheckpointSaver>>) -> Graph<Parent> {
    StateGraph::<Parent>::new()
        .add_subgraph("sub", child)
        .add_node("after", |s: Arc<Parent>, _| async move {
            Ok(json!({ "log": [format!("after {}", s.foo)] }))
        })
        .add_edge(START, "sub")
        .add_edge("sub", "after")
        .compile_with(CompileOptions { checkpointer: saver, ..Default::default() })
        .unwrap()
}

#[tokio::test]
async fn subgraphs_share_the_keys_they_have_in_common() {
    let child = StateGraph::<Child>::new()
        .add_node("c", |s: Arc<Child>, _| async move {
            Ok(json!({ "foo": format!("{}!", s.foo), "bar": "private" }))
        })
        .add_edge(START, "c")
        .compile()
        .unwrap();
    let graph = parent_with(child, None);
    let out = graph.invoke(json!({ "foo": "hi" }), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state, Parent { foo: "hi!".into(), log: vec!["after hi!".into()] });
}

/// A child that counts how often it ran on the thread, in a key the parent
/// does not have.
fn counter(persistence: Persistence) -> Graph<Child> {
    StateGraph::<Child>::new()
        .add_node("visit", |_, _| async { Ok(json!({ "visits": ["v"] })) })
        .add_node("count", |s: Arc<Child>, _| async move {
            Ok(json!({ "foo": s.visits.len().to_string() }))
        })
        .add_edge(START, "visit")
        .add_edge("visit", "count")
        .compile_with(CompileOptions { persistence, ..Default::default() })
        .unwrap()
}

#[tokio::test]
async fn subgraph_persistence_is_per_call_per_thread_or_none() {
    // `checkpointer=None`, `True` and `False` of Python's `compile`.
    for (persistence, second) in
        [(Persistence::Inherit, "1"), (Persistence::PerThread, "2"), (Persistence::Disabled, "1")]
    {
        let saver = saver();
        let graph = parent_with(counter(persistence), Some(Arc::clone(&saver)));
        let first = graph.invoke(json!({ "foo": "" }), &thread()).await.unwrap();
        assert_eq!(first.state.foo, "1", "{persistence:?}");
        let again = graph.invoke(json!({ "foo": "" }), &thread()).await.unwrap();
        assert_eq!(again.state.foo, second, "{persistence:?}");
        let namespaces: std::collections::BTreeSet<String> = saver
            .list(
                Some(&CheckpointConfig { thread_id: "1".into(), ..Default::default() }),
                &ListOptions::default(),
            )
            .await
            .unwrap()
            .into_iter()
            .map(|saved| saved.config.ns().to_owned())
            .collect();
        let subgraph_namespaces = namespaces.iter().filter(|ns| !ns.is_empty()).count();
        let expected = match persistence {
            Persistence::Inherit => 2,
            Persistence::PerThread => 1,
            Persistence::Disabled => 0,
        };
        assert_eq!(subgraph_namespaces, expected, "{persistence:?}: {namespaces:?}");
        // Python's namespaces: `sub:<task id>` per call, `sub` per thread.
        for ns in namespaces.iter().filter(|ns| !ns.is_empty()) {
            match persistence {
                Persistence::PerThread => assert_eq!(ns, "sub"),
                _ => {
                    let (node, task) = ns.split_once(':').unwrap();
                    assert_eq!(node, "sub");
                    assert_eq!(task.len(), 36, "{ns}");
                }
            }
        }
    }
}

fn asking_child() -> Graph<Child> {
    StateGraph::<Child>::new()
        .add_node("ask", |s: Arc<Child>, ctx: Context| async move {
            let answer: String = ctx.interrupt(format!("{}?", s.foo))?;
            Ok(json!({ "foo": answer }))
        })
        .add_edge(START, "ask")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn interrupts_in_subgraphs_are_answered_from_the_parent() {
    let graph = parent_with(asking_child(), Some(saver()));
    let first = graph.invoke(json!({ "foo": "name" }), &thread()).await.unwrap();
    let Status::Interrupted(open) = &first.status else { panic!("{:?}", first.status) };
    assert_eq!(open[0].value, json!("name?"));

    // Without subgraphs, the task shows where the subgraph's checkpoints are.
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.next, ["sub"]);
    let task = &state.tasks[0];
    let Some(TaskState::Config { thread_id, checkpoint_ns }) = &task.state else { panic!() };
    assert_eq!((thread_id.as_str(), checkpoint_ns.clone()), ("1", format!("sub:{}", task.id)));
    // With subgraphs, its snapshot, with the open question.
    let state = graph.get_state_with(&thread(), true).await.unwrap().unwrap();
    let Some(TaskState::Snapshot(child)) = &state.tasks[0].state else { panic!() };
    assert_eq!(child.next, ["ask"]);
    assert_eq!(child.state["foo"], json!("name"));
    assert_eq!(child.interrupts.len(), 1);
    assert_eq!(child.interrupts[0].value, json!("name?"));

    let done = graph.run(Input::Command(Command::resume(json!("Ada"))), &thread()).await.unwrap();
    assert_eq!(done.status, Status::Done);
    assert_eq!(done.state.log, ["after Ada"]);
}

#[tokio::test]
async fn subgraphs_pause_at_their_own_breakpoints() {
    // Python honours `interrupt_before` of a subgraph's `compile`.
    let child = StateGraph::<Child>::new()
        .add_node("c", |_, _| async { Ok(json!({ "foo": "child" })) })
        .add_edge(START, "c")
        .compile_with(CompileOptions { interrupt_before: vec!["c".into()], ..Default::default() })
        .unwrap();
    let graph = parent_with(child, Some(saver()));
    let paused = graph.invoke(json!({ "foo": "x" }), &thread()).await.unwrap();
    assert_eq!(paused.status, Status::Paused);
    let done = graph.run(Input::Continue, &thread()).await.unwrap();
    assert_eq!(done.status, Status::Done);
    assert_eq!(done.state.log, ["after child"]);
}

#[tokio::test]
async fn subgraphs_send_commands_to_their_parent() {
    let child = StateGraph::<Child>::new()
        .add_node("c", |_, _| async {
            Ok(Command::goto("other").with_update(json!({ "foo": "from child" })).to_parent())
        })
        .add_edge(START, "c")
        .compile()
        .unwrap();
    let graph = StateGraph::<Parent>::new()
        .add_subgraph("sub", child)
        .add_node("other", |s: Arc<Parent>, _| async move {
            Ok(json!({ "log": [format!("other {}", s.foo)] }))
        })
        .add_edge(START, "sub")
        .compile()
        .unwrap();
    let out = graph.invoke(json!({ "foo": "" }), &RunConfig::default()).await.unwrap();
    assert_eq!(out.state.log, ["other from child"]);

    // A graph run on its own has no parent: Python's `InvalidUpdateError`.
    let alone = StateGraph::<Child>::new()
        .add_node("c", |_, _| async { Ok(Command::<Value>::goto("x").to_parent()) })
        .add_edge(START, "c")
        .compile()
        .unwrap();
    let error = alone.invoke(json!({}), &RunConfig::default()).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidUpdate(m) if m == "There is no parent graph"));
}

#[tokio::test]
async fn checkpoints_stream_where_subgraph_tasks_keep_their_state() {
    use futures::StreamExt;
    let graph = parent_with(asking_child(), Some(saver()));
    let mut stream =
        graph.stream(Input::New(json!({ "foo": "q" })), thread(), &[StreamMode::Checkpoints]);
    let mut states = Vec::new();
    while let Some(item) = stream.next().await {
        if let StreamItem::Event(Event { kind: EventKind::Checkpoint(payload), .. }) = item.unwrap()
        {
            for task in payload.tasks {
                if task["name"] == "sub" {
                    states.push(task["state"].clone());
                }
            }
        }
    }
    let state = states.last().unwrap();
    assert_eq!(state["configurable"]["thread_id"], json!("1"));
    assert!(state["configurable"]["checkpoint_ns"].as_str().unwrap().starts_with("sub:"));
}

#[tokio::test]
async fn output_keys_must_be_channels() {
    use futures::StreamExt;
    let graph = parent_with(counter(Persistence::Inherit), None);
    let options = StreamOptions {
        output_keys: Some(OutputKeys::One("nope".into())),
        ..StreamOptions::default()
    };
    let mut stream =
        graph.stream_with_options(Input::New(json!({ "foo": "" })), RunConfig::default(), options);
    let error = stream.next().await.unwrap().unwrap_err();
    assert_eq!(error.to_string(), "Key nope not in channels");
    let options = StreamOptions {
        output_keys: Some(OutputKeys::Many(vec!["foo".into(), "log".into()])),
        ..StreamOptions::default()
    };
    let stream =
        graph.stream_with_options(Input::New(json!({ "foo": "" })), RunConfig::default(), options);
    assert!(stream.all(|item| async move { item.is_ok() }).await);
}

#[tokio::test]
async fn keys_only_a_node_reads_are_private_channels() {
    // Python adds the keys of a node's input schema as channels.
    #[derive(Deserialize)]
    struct Secret {
        secret: String,
    }
    let graph = StateGraph::<Parent>::new()
        .add_node("a", |_, _| async { Ok(json!({ "foo": "a", "secret": "hidden" })) })
        .add_node_with_input(
            "b",
            |input: Secret, _| async move { Ok(json!({ "log": [input.secret] })) },
        )
        .add_edge(START, "a")
        .add_edge("a", "b")
        .compile_with(CompileOptions { checkpointer: Some(saver()), ..Default::default() })
        .unwrap();
    let out = graph.invoke(json!({ "foo": "" }), &thread()).await.unwrap();
    assert_eq!(out.state, Parent { foo: "a".into(), log: vec!["hidden".into()] });
    // Kept with the checkpoint, not shown as state.
    let state = graph.get_state(&thread()).await.unwrap().unwrap();
    assert_eq!(state.state, out.state);
}
