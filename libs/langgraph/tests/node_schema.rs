//! A node called on its own (Python's `graph.nodes[name].invoke`) and the
//! JSON schemas of a graph (Python's `get_input_jsonschema` and friends).
#![allow(clippy::unwrap_used)]

use std::collections::HashMap;

use langchain_core::Result;
use langgraph::func::Entrypoint;
use langgraph::*;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

// Python's `class OverallState(TypedDict)` of
// `test_conditional_entrypoint_to_multiple_state_graph`; a doc comment
// would be its `description`, as a docstring is in Python.
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
struct OverallState {
    locations: Vec<String>,
    results: Vec<String>,
}

impl State for OverallState {
    type Update = Value;

    fn apply(&mut self, update: Value) -> Result<()> {
        if let Some(results) = update.get("results").and_then(Value::as_array) {
            self.results.extend(results.iter().filter_map(Value::as_str).map(str::to_owned));
        }
        Ok(())
    }
}

fn weather() -> StateGraph<OverallState> {
    StateGraph::<OverallState>::new()
        .add_node("get_weather", |state: std::sync::Arc<OverallState>, ctx: Context| async move {
            let config = ctx.config();
            Ok(json!({
                "results": [format!("{} {}", state.locations.join(","), config.metadata["tag"])]
            }))
        })
        .add_edge(START, "get_weather")
        .add_edge("get_weather", END)
}

/// The compact text of a schema, as Python's `json.dumps` writes it but
/// without spaces.
fn text(schema: &Value) -> String {
    serde_json::to_string(schema).unwrap()
}

#[test]
fn input_and_output_schemas_of_a_state() {
    let graph = weather().compile().unwrap();
    // Python's snapshot, `json.dumps(app.get_input_jsonschema())`.
    let expected = r#"{"properties": {"locations": {"items": {"type": "string"}, "title": "Locations", "type": "array"}, "results": {"items": {"type": "string"}, "title": "Results", "type": "array"}}, "required": ["locations", "results"], "title": "OverallState", "type": "object"}"#;
    let expected = expected.replace(", ", ",").replace(": ", ":");
    assert_eq!(text(&graph.get_input_jsonschema()), expected);
    assert_eq!(text(&graph.get_output_jsonschema()), expected);
    assert_eq!(graph.get_context_jsonschema(), None);
    assert_eq!(graph.get_name(Some("Input")), "LangGraphInput");
}

mod run {
    // Python's `class Context(TypedDict)` of `test_imp_task`.
    #[derive(Debug, serde::Deserialize, schemars::JsonSchema)]
    #[allow(dead_code)]
    pub struct Context {
        pub model: String,
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
#[allow(dead_code)]
struct Inputs {
    locations: Vec<String>,
}

#[test]
fn given_schemas_are_described_like_pydantic() {
    let graph =
        weather().input_schema_json::<Inputs>().context_schema::<run::Context>().compile().unwrap();
    assert_eq!(
        text(&graph.get_input_jsonschema()),
        r#"{"properties":{"locations":{"items":{"type":"string"},"title":"Locations","type":"array"}},"required":["locations"],"title":"Inputs","type":"object"}"#
    );
    // Python's `test_imp_task`: `{"properties": {"model": {"title": "Model",
    // "type": "string"}}, "required": ["model"], "title": "Context", "type": "object"}`.
    assert_eq!(
        graph.get_context_jsonschema().unwrap(),
        json!({
            "properties": {"model": {"title": "Model", "type": "string"}},
            "required": ["model"],
            "title": "Context",
            "type": "object",
        })
    );
}

#[test]
fn field_types_are_written_like_pydantic() {
    #[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
    struct Wide {
        agent_outcome: Option<i64>,
        ratio: f64,
        counts: HashMap<String, u8>,
        #[serde(default)]
        tags: Vec<String>,
        anything: Value,
    }
    impl State for Wide {
        type Update = Value;
        fn apply(&mut self, _: Value) -> Result<()> {
            Ok(())
        }
    }
    let graph = StateGraph::<Wide>::new()
        .add_node("a", |_, _| async { Ok(json!({})) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let schema = graph.get_input_jsonschema();
    let properties = &schema["properties"];
    assert_eq!(
        text(&properties["agent_outcome"]),
        r#"{"anyOf":[{"type":"integer"},{"type":"null"}],"title":"Agent Outcome"}"#
    );
    assert_eq!(text(&properties["ratio"]), r#"{"title":"Ratio","type":"number"}"#);
    assert_eq!(text(&properties["anything"]), r#"{"title":"Anything"}"#);
    assert_eq!(text(&properties["tags"]["default"]), "[]");
    assert_eq!(schema["title"], "Wide");
    let keys: Vec<&String> = properties.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["agent_outcome", "ratio", "counts", "tags", "anything"]);
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
struct Items(Vec<String>);

impl State for Items {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

#[test]
fn a_state_that_is_not_an_object_is_a_root_field() {
    let graph = StateGraph::<Items>::new()
        .add_node("a", |_, _| async { Ok(String::new()) })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    // pydantic's `create_model("LangGraphInput", root=(list[str], None))`.
    assert_eq!(
        text(&graph.get_input_jsonschema()),
        r#"{"properties":{"root":{"default":null,"items":{"type":"string"},"title":"Root","type":"array"}},"title":"LangGraphInput","type":"object"}"#
    );
    assert_eq!(graph.get_output_jsonschema()["title"], "LangGraphOutput");
}

#[tokio::test]
async fn a_node_runs_on_its_own() {
    let mut metadata = Map::new();
    metadata.insert("tag".into(), "node".into());
    let graph = StateGraph::<OverallState>::new()
        .add_node_with(
            "get_weather",
            NodeOptions::new().metadata(metadata),
            |state: std::sync::Arc<OverallState>, ctx: Context| async move {
                let config = ctx.config();
                Ok(json!({
                    "results": [format!("{} {}", state.locations.join(","), config.metadata["tag"])]
                }))
            },
        )
        .add_edge(START, "get_weather")
        .compile()
        .unwrap();
    assert_eq!(graph.node_names(), ["__start__", "get_weather"]);
    let node = graph.node("get_weather").unwrap();
    assert_eq!(node.metadata().unwrap()["tag"], "node");
    let state = OverallState { locations: vec!["sf".into()], results: Vec::new() };
    // The node's metadata, under that of the config; the return value as
    // it is, applied to nothing.
    let command = node.invoke(state.clone(), &RunConfig::default()).await.unwrap();
    assert_eq!(command.update, Some(json!({"results": ["sf \"node\""]})));
    let config = RunConfig::default().with_metadata("tag", "config");
    let command = node.invoke(state, &config).await.unwrap();
    assert_eq!(command.update, Some(json!({"results": ["sf \"config\""]})));
    assert!(graph.node("__start__").is_err());
    assert!(graph.node("missing").is_err());
}

#[test]
fn an_entrypoint_is_drawn_and_described_like_python() {
    let graph = Entrypoint::builder("graph")
        .build(|input: Vec<i64>, _| async move {
            Ok(input.iter().map(i64::to_string).collect::<Vec<_>>())
        })
        .unwrap();
    // Python's `test_imp_task`.
    assert_eq!(
        graph.get_input_jsonschema(),
        json!({"type": "array", "items": {"type": "integer"}, "title": "LangGraphInput"})
    );
    assert_eq!(
        graph.get_output_jsonschema(),
        json!({"type": "array", "items": {"type": "string"}, "title": "LangGraphOutput"})
    );
    let drawn = graph.get_graph(false);
    assert_eq!(
        drawn
            .draw_mermaid_with(&langgraph::drawing::MermaidOptions {
                with_styles: false,
                ..Default::default()
            })
            .unwrap(),
        "graph TD;\n\t__start__ --> graph;\n\tgraph -.-> __end__;\n"
    );
}

#[test]
fn a_struct_root_is_referenced_like_pydantic() {
    let graph = Entrypoint::builder("graph")
        .build(|input: OverallState, _| async move { Ok(input.locations.len()) })
        .unwrap();
    assert_eq!(
        text(&graph.get_input_jsonschema()),
        r##"{"$defs":{"OverallState":{"properties":{"locations":{"items":{"type":"string"},"title":"Locations","type":"array"},"results":{"items":{"type":"string"},"title":"Results","type":"array"}},"required":["locations","results"],"title":"OverallState","type":"object"}},"$ref":"#/$defs/OverallState","title":"LangGraphInput"}"##
    );
}

#[tokio::test]
async fn node_metadata_reaches_its_tasks_in_a_run() {
    let seen = std::sync::Arc::new(std::sync::Mutex::new(Map::new()));
    let log = std::sync::Arc::clone(&seen);
    let mut metadata = Map::new();
    metadata.insert("tag".into(), "node".into());
    metadata.insert("langgraph_node".into(), "renamed".into());
    let graph = StateGraph::<OverallState>::new()
        .add_node_with("a", NodeOptions::new().metadata(metadata), move |_, ctx: Context| {
            *log.lock().unwrap() = ctx.config().metadata;
            async { Ok(json!({})) }
        })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    // Python's `metadata.update(proc.metadata)`: over the run's metadata and
    // the `langgraph_*` keys.
    let config = RunConfig::default().with_metadata("tag", "run").with_metadata("other", 1);
    let _ = graph.invoke(json!({}), &config).await.unwrap();
    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen["tag"], "node");
    assert_eq!(seen["other"], 1);
    assert_eq!(seen["langgraph_node"], "renamed");
    assert_eq!(seen["langgraph_step"], 1);
}

#[tokio::test]
async fn a_node_on_its_own_sees_only_its_config() {
    let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
    let log = std::sync::Arc::clone(&seen);
    let mut metadata = Map::new();
    metadata.insert("tag".into(), "node".into());
    let graph = StateGraph::<OverallState>::new()
        .add_node_with("a", NodeOptions::new().metadata(metadata), move |_, ctx: Context| {
            *log.lock().unwrap() = Some(ctx.config());
            async { Ok(json!({})) }
        })
        .add_edge(START, "a")
        .compile()
        .unwrap();
    let config = RunConfig::default().with_metadata("other", 1).with_tags(["t"]);
    let _ = graph.node("a").unwrap().invoke(OverallState::default(), &config).await.unwrap();
    let config = seen.lock().unwrap().clone().unwrap();
    // Python's `merge_configs({"metadata": node.metadata, "tags": node.tags}, config)`.
    assert_eq!(Value::Object(config.metadata), json!({"tag": "node", "other": 1}));
    assert_eq!(config.tags, ["t"]);
    assert!(config.configurable.is_empty());
}
