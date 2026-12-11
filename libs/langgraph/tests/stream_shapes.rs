//! The shapes of streamed items, pinned to Python's `stream` (v1 and v2),
//! `checkpoints`, `tasks`, `updates`, and `messages` payloads
//! (`tests/test_pregel.py`, `tests/test_pregel_async.py`).

#![allow(clippy::unwrap_used, clippy::panic)]

use std::collections::BTreeMap;
use std::sync::Arc;

use futures::StreamExt;
use langchain_core::testing::FakeChatModel;
use langchain_core::{AiMessage, ChatRequest, Message, Result};
use langgraph::prebuilt::MessagesState;
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
struct Doc {
    #[serde(default)]
    a: String,
    #[serde(default)]
    b: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct DocUpdate {
    #[serde(skip_serializing_if = "Option::is_none")]
    a: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    b: Option<String>,
}

impl State for Doc {
    type Update = DocUpdate;

    fn apply(&mut self, update: DocUpdate) -> Result<()> {
        if let Some(a) = update.a {
            self.a = a;
        }
        if let Some(b) = update.b {
            self.b = b;
        }
        Ok(())
    }
}

fn set_a(text: &str) -> DocUpdate {
    DocUpdate { a: Some(text.into()), b: None }
}

/// `one` writes `a`, `two` writes `b`.
fn doc_graph(options: CompileOptions) -> Graph<Doc> {
    StateGraph::<Doc>::new()
        .add_node("one", |_, _| async { Ok(set_a("1")) })
        .add_node("two", |_, _| async { Ok(DocUpdate { a: None, b: Some("2".into()) }) })
        .add_edge(START, "one")
        .add_edge("one", "two")
        .compile_with(options)
        .unwrap()
}

async fn chunks(graph: &Graph<Doc>, config: RunConfig, options: StreamOptions) -> Vec<Value> {
    graph
        .stream_with_options(Input::New(set_a("in")), config, options)
        .map(|chunk| chunk.unwrap().to_json())
        .collect()
        .await
}

#[tokio::test]
async fn one_mode_yields_the_data_alone() {
    // Python: `graph.stream(input)` yields values by default.
    let got = chunks(
        &doc_graph(CompileOptions::default()),
        RunConfig::default(),
        StreamOptions::default(),
    )
    .await;
    assert_eq!(
        got,
        [json!({"a": "in", "b": ""}), json!({"a": "1", "b": ""}), json!({"a": "1", "b": "2"})]
    );
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Updates)),
        ..StreamOptions::default()
    };
    let got = chunks(&doc_graph(CompileOptions::default()), RunConfig::default(), options).await;
    assert_eq!(got, [json!({"one": {"a": "1"}}), json!({"two": {"b": "2"}})]);
}

#[tokio::test]
async fn a_list_of_modes_yields_mode_and_data() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::List(vec![StreamMode::Updates])),
        ..StreamOptions::default()
    };
    let got = chunks(&doc_graph(CompileOptions::default()), RunConfig::default(), options).await;
    assert_eq!(
        got,
        [json!(["updates", {"one": {"a": "1"}}]), json!(["updates", {"two": {"b": "2"}}])]
    );
}

#[tokio::test]
async fn output_keys_pick_what_values_and_updates_show() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::List(vec![StreamMode::Values, StreamMode::Updates])),
        output_keys: Some(OutputKeys::One("b".into())),
        ..StreamOptions::default()
    };
    let got = chunks(&doc_graph(CompileOptions::default()), RunConfig::default(), options).await;
    // Python `map_output_updates`: `{node: None}` when the node wrote none.
    assert_eq!(
        got,
        [
            json!(["values", ""]),
            json!(["updates", {"one": null}]),
            json!(["values", ""]),
            json!(["updates", {"two": "2"}]),
            json!(["values", "2"]),
        ]
    );
}

#[tokio::test]
async fn version_2_yields_stream_parts() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::List(vec![StreamMode::Values, StreamMode::Updates])),
        version: StreamVersion::V2,
        ..StreamOptions::default()
    };
    let got = chunks(&doc_graph(CompileOptions::default()), RunConfig::default(), options).await;
    assert_eq!(
        got[0],
        json!({"type": "values", "ns": [], "data": {"a": "in", "b": ""}, "interrupts": []})
    );
    assert_eq!(got[1], json!({"type": "updates", "ns": [], "data": {"one": {"a": "1"}}}));
}

fn nested() -> Graph<Doc> {
    let inner = doc_graph(CompileOptions::default());
    StateGraph::<Doc>::new()
        .add_node("outer", move |_, context: Context| {
            let inner = inner.clone();
            async move {
                let done = context.invoke(&inner, "inner", set_a("x")).await?;
                Ok(DocUpdate { a: None, b: Some(done.b) })
            }
        })
        .add_edge(START, "outer")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn subgraphs_come_with_their_namespace_only_when_asked() {
    let updates = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Updates)),
        ..StreamOptions::default()
    };
    let got = chunks(&nested(), RunConfig::default(), updates.clone()).await;
    assert_eq!(got, [json!({"outer": {"b": "2"}})]);
    let with = StreamOptions { subgraphs: true, ..updates };
    let got = chunks(&nested(), RunConfig::default(), with).await;
    assert_eq!(got.len(), 3);
    // Python: `(("outer:<task id>",), {"one": {"a": "1"}})`.
    let ns = got[0][0].as_array().unwrap();
    assert_eq!(ns.len(), 1);
    assert!(ns[0].as_str().unwrap().starts_with("outer:"), "{ns:?}");
    assert_eq!(got[0][1], json!({"one": {"a": "1"}}));
    assert_eq!(got[2], json!([[], {"outer": {"b": "2"}}]));
}

fn saver() -> CompileOptions {
    CompileOptions { checkpointer: Some(Arc::new(InMemorySaver::new())), ..Default::default() }
}

#[tokio::test]
async fn checkpoints_mode_streams_python_s_checkpoint_payload() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Checkpoints)),
        ..StreamOptions::default()
    };
    let config = RunConfig::thread("t").unwrap();
    let got = chunks(&doc_graph(saver()), config, options).await;
    // The input, then one per step, as in Python.
    assert_eq!(got.len(), 4);
    let keys: Vec<&String> = got[1].as_object().unwrap().keys().collect();
    assert_eq!(keys, ["config", "parent_config", "values", "metadata", "next", "tasks"]);
    assert_eq!(got[0]["metadata"]["source"], "input");
    assert_eq!(got[0]["metadata"]["step"], -1);
    assert_eq!(got[0]["next"], json!(["__start__"]));
    assert_eq!(got[0]["parent_config"], Value::Null);
    assert_eq!(got[1]["metadata"]["source"], "loop");
    assert_eq!(got[1]["values"], json!({"a": "in", "b": ""}));
    assert_eq!(got[1]["next"], json!(["one"]));
    let configurable = &got[1]["config"]["configurable"];
    assert_eq!(configurable["thread_id"], "t");
    assert_eq!(configurable["checkpoint_ns"], "");
    assert_eq!(
        got[1]["parent_config"]["configurable"]["checkpoint_id"],
        got[0]["config"]["configurable"]["checkpoint_id"]
    );
    let task = &got[1]["tasks"][0];
    assert_eq!(task["name"], "one");
    assert_eq!(task["interrupts"], json!([]));
    assert_eq!(task["state"], Value::Null);
    assert_eq!(got[3]["next"], json!([]));
    assert_eq!(got[3]["tasks"], json!([]));
}

#[tokio::test]
async fn without_a_checkpointer_there_are_no_checkpoints() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Checkpoints)),
        ..StreamOptions::default()
    };
    assert!(
        chunks(&doc_graph(CompileOptions::default()), RunConfig::default(), options)
            .await
            .is_empty()
    );
}

#[tokio::test]
async fn tasks_mode_streams_starts_and_results() {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Tasks)),
        ..StreamOptions::default()
    };
    let config = RunConfig::default().with_tags(["mine", "seq:step:1"]).with_metadata("user", "u1");
    let got = chunks(&doc_graph(CompileOptions::default()), config, options).await;
    assert_eq!(got.len(), 4);
    let start = &got[0];
    let keys: Vec<&String> = start.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["id", "name", "input", "triggers", "metadata"]);
    assert_eq!(start["name"], "one");
    assert_eq!(start["input"], json!({"a": "in", "b": ""}));
    assert_eq!(start["triggers"], json!(["branch:to:one"]));
    // Python: the run's metadata, and its tags without `seq:step:`.
    assert_eq!(start["metadata"], json!({"user": "u1", "tags": ["mine"]}));
    let result = &got[1];
    assert_eq!(
        result,
        &json!({"id": start["id"], "name": "one", "error": null, "result": {"a": "1"}, "interrupts": []})
    );
}

#[tokio::test]
async fn interrupts_are_updates_and_values_and_breakpoints_too() {
    let graph = StateGraph::<Doc>::new()
        .add_node("ask", |_, context: Context| async move {
            let answer: String = context.interrupt("name?")?;
            Ok(set_a(&answer))
        })
        .add_edge(START, "ask")
        .compile_with(saver())
        .unwrap();
    let options = StreamOptions {
        stream_mode: Some(StreamModes::List(vec![StreamMode::Updates, StreamMode::Values])),
        ..StreamOptions::default()
    };
    let got = chunks(&graph, RunConfig::thread("q").unwrap(), options).await;
    let interrupt = &got[1][1]["__interrupt__"][0];
    assert_eq!(got[1][0], "updates");
    assert_eq!(interrupt["value"], "name?");
    assert_eq!(interrupt["response_schema"], Value::Null);
    assert!(interrupt["id"].is_string());
    // Python: the values at the step's start, with the questions.
    assert_eq!(got[2][0], "values");
    assert_eq!(got[2][1]["a"], "in");
    assert_eq!(got[2][1]["__interrupt__"][0]["value"], "name?");

    let paused = doc_graph(CompileOptions { interrupt_before: vec!["two".into()], ..saver() });
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Updates)),
        ..StreamOptions::default()
    };
    let got = chunks(&paused, RunConfig::thread("p").unwrap(), options).await;
    assert_eq!(got, [json!({"one": {"a": "1"}}), json!({"__interrupt__": []})]);
}

/// A messages graph whose node calls a model.
fn model_graph(model: Arc<FakeChatModel>, tags: &'static [&'static str]) -> Graph<MessagesState> {
    StateGraph::<MessagesState>::new()
        .add_node("agent", move |state: Arc<MessagesState>, context: Context| {
            let model = Arc::clone(&model);
            async move {
                let request = ChatRequest::new(state.messages.clone());
                let reply = context.generate_tagged(model.as_ref(), &request, tags).await?;
                Ok(vec![Message::Ai(reply)])
            }
        })
        .add_edge(START, "agent")
        .compile()
        .unwrap()
}

async fn messages(graph: &Graph<MessagesState>, config: RunConfig) -> Vec<Value> {
    let options = StreamOptions {
        stream_mode: Some(StreamModes::Single(StreamMode::Messages)),
        ..StreamOptions::default()
    };
    graph
        .stream_with_options(Input::New(vec![Message::human("hi")]), config, options)
        .map(|chunk| chunk.unwrap().to_json())
        .collect()
        .await
}

#[tokio::test]
async fn model_messages_carry_python_s_metadata() {
    let model = FakeChatModel::new([Ok(AiMessage::new("hey"))]).with_chunk_chars(2);
    let graph = model_graph(Arc::new(model), &[]);
    let config = RunConfig::default().with_tags(["t1"]).with_metadata("k", "v");
    let got = messages(&graph, config).await;
    // Two chunks; the reply and the node's output have their id, so they
    // are not sent again.
    assert_eq!(got.len(), 2, "{got:#?}");
    let metadata = got[0][1].as_object().unwrap();
    let expected: BTreeMap<&str, Value> = [
        ("k", json!("v")),
        ("langgraph_step", json!(1)),
        ("langgraph_node", json!("agent")),
        ("langgraph_triggers", json!(["branch:to:agent"])),
        ("ls_integration", json!("langchain_chat_model")),
        ("ls_model_type", json!("chat")),
        ("tags", json!(["t1"])),
    ]
    .into_iter()
    .collect();
    for (key, value) in expected {
        assert_eq!(metadata.get(key), Some(&value), "{key}: {metadata:?}");
    }
    assert_eq!(metadata["langgraph_path"], json!(["__pregel_pull", "agent"]));
    assert!(metadata["langgraph_checkpoint_ns"].as_str().unwrap().starts_with("agent:"));
    assert_eq!(metadata["checkpoint_ns"], metadata["langgraph_checkpoint_ns"]);
    assert!(metadata.contains_key("ls_provider"));
}

#[tokio::test]
async fn nostream_models_are_left_out() {
    let model = FakeChatModel::new([Ok(AiMessage::new("hey"))]).with_chunk_chars(2);
    let graph = model_graph(Arc::new(model), &["nostream"]);
    let got = messages(&graph, RunConfig::default()).await;
    // Python: the model streams nothing; the node's output is still sent,
    // as a whole message from `on_chain_end`.
    assert_eq!(got.len(), 1, "{got:#?}");
    assert_eq!(got[0][0]["content"][0]["text"], "hey");
    assert_eq!(got[0][1]["ls_integration"], "langgraph");
    assert_eq!(got[0][1]["langgraph_node"], "agent");
}

#[tokio::test]
async fn messages_a_node_returns_are_streamed_once() {
    let graph = StateGraph::<MessagesState>::new()
        .add_node("say", |_, _| async {
            let mut said = AiMessage::new("said");
            said.id = Some("m-1".into());
            Ok(vec![Message::Ai(said.clone()), Message::Ai(said)])
        })
        .add_edge(START, "say")
        .compile()
        .unwrap();
    let got = messages(&graph, RunConfig::default()).await;
    assert_eq!(got.len(), 1, "{got:#?}");
    assert_eq!(got[0][0]["id"], "m-1");
    assert_eq!(got[0][1]["langgraph_node"], "say");
}

fn pushing_graph() -> Graph<MessagesState> {
    StateGraph::<MessagesState>::new()
        .add_node("agent", |_state: Arc<MessagesState>, context: Context| async move {
            let pushed =
                context.push_message(Message::ai("pushed").with_id("p1"), Some("messages"))?;
            assert_eq!(pushed.id(), Some("p1"));
            context.push_message(Message::ai("stream only").with_id("p2"), None)?;
            let error = context.push_message(Message::ai("no id"), None).unwrap_err();
            assert_eq!(error.to_string(), "Message ID is required");
            Ok(vec![Message::ai("returned").with_id("r1")])
        })
        .add_edge(START, "agent")
        .compile()
        .unwrap()
}

#[tokio::test]
async fn push_message_streams_and_writes_before_the_update() {
    let graph = pushing_graph();
    let got = messages(&graph, RunConfig::default()).await;
    let texts: Vec<&Value> = got.iter().map(|item| &item[0]["content"]).collect();
    assert_eq!(got.len(), 3, "{got:#?}");
    assert_eq!(got[0][1]["langgraph_node"], json!("agent"));
    assert!(texts.iter().all(|text| !text.to_string().contains("no id")));

    let output = graph.invoke(vec![Message::human("hi")], &RunConfig::default()).await.unwrap();
    let ids: Vec<Option<&str>> = output.state.messages.iter().map(Message::id).collect();
    assert_eq!(ids[1..], [Some("p1"), Some("r1")]);
}
