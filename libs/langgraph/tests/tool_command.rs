//! Tools that read the graph's state and update it through `ToolNode`, like a
//! `Command` returned by a tool in LangGraph.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::tools::{FnTool, ToolCommand, ToolRuntime};
use langchain_core::{AiMessage, ContentBlock, Message, Result, Tool, ToolCall};
use langgraph::prebuilt::{HasMessages, MessagesState, ToolNode, ToolRuntimeExt};
use langgraph::{Context, END, InMemoryStore, RunConfig, START, State, StateGraph, Store};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Chat {
    messages: Vec<Message>,
    #[serde(default)]
    count: u32,
    #[serde(default)]
    visited: Vec<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct ChatUpdate {
    #[serde(default)]
    messages: Vec<Message>,
    #[serde(default)]
    count: Option<u32>,
    #[serde(default)]
    visited: Vec<String>,
}

impl State for Chat {
    type Update = ChatUpdate;

    fn apply(&mut self, update: ChatUpdate) -> Result<()> {
        self.messages.extend(update.messages);
        if let Some(count) = update.count {
            self.count = count;
        }
        self.visited.extend(update.visited);
        Ok(())
    }
}

impl HasMessages for Chat {
    fn messages(&self) -> &[Message] {
        &self.messages
    }

    fn append_messages(messages: Vec<Message>) -> ChatUpdate {
        ChatUpdate { messages, ..ChatUpdate::default() }
    }
}

type NoArgs = Map<String, Value>;

fn reply(calls: &[(&str, &str)]) -> Message {
    let content = calls
        .iter()
        .map(|(id, name)| {
            ContentBlock::ToolCall(ToolCall {
                extras: Default::default(),
                id: (*id).into(),
                name: (*name).into(),
                args: json!({}),
            })
        })
        .collect();
    Message::Ai(AiMessage { content, ..AiMessage::default() })
}

fn counter() -> Arc<dyn Tool> {
    Arc::new(
        FnTool::with_runtime("count", "Counts.", |_: NoArgs, runtime: ToolRuntime| async move {
            let count: u32 = runtime.state_field("count")?.unwrap_or(0);
            let user = runtime.context::<String>().cloned().unwrap_or_default();
            let store = runtime.store().map(Arc::clone);
            if let Some(store) = store {
                store.put(&["counts".to_owned()], "last", json!({"count": count})).await?;
            }
            ToolCommand::new(format!("{user} counted {count}"))
                .with_update("count", count + 1)?
                .with_messages(vec![Message::human("extra")])
                .map(|command| command.goto("after"))
        })
        .unwrap(),
    )
}

fn graph(tools: Vec<Arc<dyn Tool>>, store: Option<Arc<dyn Store>>) -> langgraph::Graph<Chat> {
    let options = langgraph::CompileOptions { store, ..Default::default() };
    StateGraph::<Chat>::new()
        .add_node("tools", ToolNode::new(tools).unwrap().node())
        .add_node("after", |_: Arc<Chat>, _: Context| async {
            Ok(ChatUpdate { visited: vec!["after".into()], ..ChatUpdate::default() })
        })
        .add_edge(START, "tools")
        .add_edge("after", END)
        .compile_with(options)
        .unwrap()
}

#[tokio::test]
async fn a_tool_updates_the_state_and_picks_the_next_node() {
    let store: Arc<dyn Store> = Arc::new(InMemoryStore::new());
    let graph = graph(vec![counter()], Some(Arc::clone(&store)));
    let input = ChatUpdate {
        messages: vec![reply(&[("c1", "count")])],
        count: Some(2),
        ..ChatUpdate::default()
    };
    let config = RunConfig::default().with_context("ada".to_owned());
    let output = graph.invoke(input, &config).await.unwrap();

    assert_eq!(output.state.count, 3);
    assert_eq!(output.state.visited, ["after"]);
    let texts: Vec<String> = output.state.messages.iter().map(Message::text).collect();
    assert_eq!(texts, ["", "ada counted 2", "extra"]);
    let saved = store.get(&["counts".to_owned()], "last").await.unwrap().unwrap();
    assert_eq!(saved.value, json!({"count": 2}));
}

#[tokio::test]
async fn two_tools_cannot_set_the_same_field() {
    let graph = graph(vec![counter()], None);
    let input = ChatUpdate {
        messages: vec![reply(&[("c1", "count"), ("c2", "count")])],
        ..ChatUpdate::default()
    };
    assert!(graph.invoke(input, &RunConfig::default()).await.is_err());
}

#[tokio::test]
async fn plain_states_take_added_messages() {
    let tool: Arc<dyn Tool> = Arc::new(
        FnTool::with_runtime("note", "Notes.", |_: NoArgs, _: ToolRuntime| async {
            ToolCommand::new("noted").with_messages(vec![Message::human("more")])
        })
        .unwrap(),
    );
    let graph = StateGraph::<MessagesState>::new()
        .add_node("tools", ToolNode::new([tool]).unwrap().node())
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
        .unwrap();
    let output = graph.invoke(vec![reply(&[("c1", "note")])], &RunConfig::default()).await.unwrap();
    let texts: Vec<String> = output.state.messages.iter().map(Message::text).collect();
    assert_eq!(texts, ["", "noted", "more"]);
}

#[tokio::test]
async fn tool_node_keeps_the_artifact_of_a_tool() {
    let tool: Arc<dyn Tool> = Arc::new(
        FnTool::content_and_artifact("rows", "Rows.", |_: NoArgs| async {
            Ok(("2 rows".to_owned(), json!([[1], [2]])))
        })
        .unwrap(),
    );
    let graph = StateGraph::<MessagesState>::new()
        .add_node("tools", ToolNode::new([tool]).unwrap().node())
        .add_edge(START, "tools")
        .add_edge("tools", END)
        .compile()
        .unwrap();
    let output = graph.invoke(vec![reply(&[("c1", "rows")])], &RunConfig::default()).await.unwrap();
    let Message::Tool(result) = &output.state.messages[1] else { panic!("expected a result") };
    assert_eq!(result.content, "2 rows");
    assert_eq!(result.artifact, Some(json!([[1], [2]])));
}
