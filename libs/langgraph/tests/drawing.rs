//! Golden tests of `get_graph` and its drawings against the snapshots of
//! LangGraph's `tests/test_pregel.py` (`__snapshots__/test_pregel.ambr`).
#![allow(clippy::unwrap_used)]

use langchain_core::Result;
use langgraph::drawing::MermaidOptions;
use langgraph::*;
use serde::{Deserialize, Serialize};
use serde_json::{Map, json};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Log(Vec<String>);

impl State for Log {
    type Update = String;

    fn apply(&mut self, update: String) -> Result<()> {
        self.0.push(update);
        Ok(())
    }
}

type Builder = StateGraph<Log>;

/// A node that does nothing, Python's `lambda x: x`.
fn noop(graph: Builder, name: &str) -> Builder {
    graph.add_node(name, |_, _| async { Ok(String::new()) })
}

fn nodes(names: &[&str]) -> Builder {
    names.iter().fold(Builder::new(), |graph, name| noop(graph, name))
}

fn route(to: &'static str) -> impl Fn(&Log, &Context) -> &'static str + Send + Sync + 'static {
    move |_, _| to
}

/// Python's `draw_mermaid(with_styles=False)`.
fn simple(graph: &Graph<Log>) -> String {
    let options = MermaidOptions { with_styles: false, ..MermaidOptions::default() };
    graph.get_graph(false).draw_mermaid_with(&options).unwrap()
}

fn runnable(id: &str) -> serde_json::Value {
    json!({
        "id": id,
        "type": "runnable",
        "data": {"id": ["langgraph", "_internal", "_runnable", "RunnableCallable"], "name": id},
    })
}

#[test]
fn conditional_entrypoint_graph_state() {
    let graph = nodes(&["left", "right"])
        .set_conditional_entry_point(
            route("left"),
            PathMap::map([("go-left", "left"), ("go-right", "right")]),
        )
        .add_conditional_edges_with("left", route(END), PathMap::map([(END, END)]))
        .add_edge("right", END)
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), CONDITIONAL_ENTRYPOINT);
}

#[test]
fn conditional_entrypoint_to_multiple_state_graph() {
    let graph = nodes(&["get_weather"])
        .add_edge("get_weather", END)
        .set_conditional_entry_point(route("get_weather"), PathMap::list(["get_weather"]))
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), ENTRYPOINT_TO_MULTIPLE);
}

#[test]
fn conditional_state_graph_with_list_edge_inputs() {
    let graph = nodes(&["A", "B"])
        .add_edge(START, "A")
        .add_edge(START, "B")
        .add_join(["A", "B"], END)
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), LIST_EDGE_INPUTS);
}

#[test]
fn get_graph_loop() {
    let graph = nodes(&["human", "agent"])
        .add_edge(START, "human")
        .add_edge("human", "agent")
        .add_edge("agent", "human")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), GRAPH_LOOP);
}

#[test]
fn get_graph_self_loop() {
    let graph = Builder::new()
        .add_node_with(
            "worker_node",
            NodeOptions::new().destinations(["worker_node", END]),
            |_, _| async { Ok(String::new()) },
        )
        .add_edge(START, "worker_node")
        .compile()
        .unwrap();
    assert_eq!(
        graph.get_graph(false).to_json(false),
        json!({
            "nodes": [runnable("__start__"), runnable("worker_node"), {"id": "__end__"}],
            "edges": [
                {"source": "__start__", "target": "worker_node"},
                {"source": "worker_node", "target": "__end__", "conditional": true},
                {"source": "worker_node", "target": "worker_node", "conditional": true},
            ],
        })
    );
    assert_eq!(simple(&graph), SELF_LOOP);
}

#[test]
fn get_graph_root_channel() {
    let child = nodes(&["child_node"]).add_edge(START, "child_node").compile().unwrap();
    let graph =
        Builder::new().add_subgraph("child", child).add_edge(START, "child").compile().unwrap();
    let json = graph.get_graph(false).to_json(false);
    assert_eq!(
        json["nodes"][1],
        json!({
            "id": "child",
            "type": "runnable",
            "data": {"id": ["langgraph", "graph", "state", "CompiledStateGraph"], "name": "child"},
        })
    );
    assert_eq!(simple(&graph), ROOT_CHANNEL);
}

#[test]
fn get_graph_nonterminal_last_step_source() {
    let graph = nodes(&["chatbot", "tools", "human"])
        .add_edge(START, "human")
        .add_edge("tools", "chatbot")
        .add_conditional_edges_with(
            "chatbot",
            route("tools"),
            PathMap::map([("tools", "tools"), ("human", "human")]),
        )
        .add_conditional_edges_with(
            "human",
            route("chatbot"),
            PathMap::map([("chatbot", "chatbot"), (END, END)]),
        )
        .compile()
        .unwrap();
    assert_eq!(
        graph.get_graph(false).to_json(false),
        json!({
            "nodes": [
                runnable("__start__"),
                runnable("chatbot"),
                runnable("tools"),
                runnable("human"),
                {"id": "__end__"},
            ],
            "edges": [
                {"source": "__start__", "target": "human"},
                {"source": "chatbot", "target": "human", "conditional": true},
                {"source": "chatbot", "target": "tools", "conditional": true},
                {"source": "human", "target": "__end__", "conditional": true},
                {"source": "human", "target": "chatbot", "conditional": true},
                {"source": "tools", "target": "chatbot"},
            ],
        })
    );
}

fn fan_out(defer: bool) -> Builder {
    let qa = if defer { NodeOptions::new().defer() } else { NodeOptions::new() };
    nodes(&["rewrite_query", "analyzer_one", "retriever_one", "retriever_two"])
        .add_node_with("qa", qa, |_, _| async { Ok(String::new()) })
        .set_entry_point("rewrite_query")
}

#[test]
fn in_one_fan_out_state_graph_defer_node() {
    let base = || {
        fan_out(true)
            .add_edge("rewrite_query", "retriever_one")
            .add_edge("retriever_one", "analyzer_one")
            .add_edge("rewrite_query", "retriever_two")
    };
    let waiting = base().add_join(["retriever_one", "retriever_two"], "qa");
    let direct = base().add_edge("retriever_one", "qa").add_edge("retriever_two", "qa");
    for graph in [waiting, direct] {
        let graph = graph.set_finish_point("qa").compile().unwrap();
        assert_eq!(simple(&graph), DEFER_NODE);
        let json = graph.get_graph(false).to_json(false);
        assert_eq!(json["nodes"][5]["metadata"], json!({"defer": true}));
    }
}

#[test]
fn in_one_fan_out_state_graph_waiting_edge() {
    let graph = fan_out(false)
        .add_edge("rewrite_query", "analyzer_one")
        .add_edge("analyzer_one", "retriever_one")
        .add_edge("rewrite_query", "retriever_two")
        .add_join(["retriever_one", "retriever_two"], "qa")
        .set_finish_point("qa")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), WAITING_EDGE);
}

#[test]
fn in_one_fan_out_state_graph_waiting_edge_via_branch() {
    // Python's route is annotated `-> Literal["retriever_two"]`.
    let graph = fan_out(false)
        .add_edge("rewrite_query", "analyzer_one")
        .add_edge("analyzer_one", "retriever_one")
        .add_conditional_edges_with(
            "rewrite_query",
            route("retriever_two"),
            PathMap::list(["retriever_two"]),
        )
        .add_join(["retriever_one", "retriever_two"], "qa")
        .set_finish_point("qa")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), WAITING_EDGE_VIA_BRANCH);
}

#[test]
fn migration_graph() {
    let graph = nodes(&["B", "C", "D"])
        .add_edge(START, "B")
        .add_conditional_edges_with("B", route("X"), PathMap::map([("X", "C"), ("Y", "D")]))
        .add_edge("D", "B")
        .add_edge("C", END)
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), MIGRATION);
}

#[test]
fn repeat_condition() {
    let graph = nodes(&["Researcher", "Chart Generator", "Call Tool"])
        .add_conditional_edges_with(
            "Researcher",
            route("redo"),
            PathMap::map([
                ("redo", "Researcher"),
                ("continue", "Chart Generator"),
                ("call_tool", "Call Tool"),
                ("end", END),
            ]),
        )
        .add_conditional_edges_with(
            "Chart Generator",
            route("end"),
            PathMap::map([("continue", "Researcher"), ("call_tool", "Call Tool"), ("end", END)]),
        )
        .add_conditional_edges_with(
            "Call Tool",
            route("Researcher"),
            PathMap::map([("Researcher", "Researcher"), ("Chart Generator", "Chart Generator")]),
        )
        .set_entry_point("Researcher")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), REPEAT_CONDITION);
}

#[test]
fn simple_multi_edge() {
    let graph = nodes(&["up", "side", "other", "down"])
        .set_entry_point("up")
        .add_edge("up", "side")
        .add_edge("up", "other")
        .add_join(["up", "side"], "down")
        .set_finish_point("down")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), SIMPLE_MULTI_EDGE);
}

#[test]
fn nested_graph() {
    let inner = nodes(&["up"]).set_entry_point("up").set_finish_point("up").compile().unwrap();
    let graph = noop(Builder::new().add_subgraph("inner", inner), "side")
        .set_entry_point("inner")
        .add_edge("inner", "side")
        .set_finish_point("side")
        .compile()
        .unwrap();
    assert_eq!(simple(&graph), NESTED);
    assert_eq!(graph.get_graph(true).draw_mermaid().unwrap(), NESTED_XRAY);
}

#[test]
fn nested_graph_xray() {
    let tool_two = nodes(&["tool_two_slow", "tool_two_fast"])
        .set_conditional_entry_point(
            route("tool_two_fast"),
            PathMap::list(["tool_two_slow", "tool_two_fast"]),
        )
        .compile()
        .unwrap();
    let graph =
        noop(noop(Builder::new(), "tool_one").add_subgraph("tool_two", tool_two), "tool_three")
            .set_conditional_entry_point(
                route("tool_one"),
                PathMap::list(["tool_one", "tool_two", "tool_three"]),
            )
            .compile()
            .unwrap();
    let drawn = graph.get_graph(true);
    let conditional = |source: &str, target: &str| json!({"source": source, "target": target, "conditional": true});
    let plain = |source: &str, target: &str| json!({"source": source, "target": target});
    assert_eq!(
        drawn.to_json(false),
        json!({
            "nodes": [
                runnable("__start__"),
                runnable("tool_one"),
                runnable("tool_three"),
                {"id": "__end__"},
                runnable("tool_two:__start__"),
                runnable("tool_two:tool_two_slow"),
                runnable("tool_two:tool_two_fast"),
                {"id": "tool_two:__end__"},
            ],
            "edges": [
                conditional("__start__", "tool_one"),
                conditional("__start__", "tool_three"),
                conditional("__start__", "tool_two:__start__"),
                plain("tool_one", "__end__"),
                plain("tool_three", "__end__"),
                plain("tool_two:__end__", "__end__"),
                conditional("tool_two:__start__", "tool_two:tool_two_fast"),
                conditional("tool_two:__start__", "tool_two:tool_two_slow"),
                plain("tool_two:tool_two_fast", "tool_two:__end__"),
                plain("tool_two:tool_two_slow", "tool_two:__end__"),
            ],
        })
    );
    assert_eq!(drawn.draw_mermaid().unwrap(), NESTED_GRAPH_XRAY);
}

/// The child of Python's `test_xray_issue` and `test_xray_bool`, with its
/// parent's node names.
fn child_and_parent(one: &str, two: &str, child: Graph<Log>) -> Graph<Log> {
    noop(Builder::new(), one)
        .add_subgraph(two, child)
        .add_edge(START, one)
        .add_edge(two, one)
        .add_conditional_edges_with(one, route(END), PathMap::map([("0", two), ("1", END)]))
        .compile()
        .unwrap()
}

fn child() -> Graph<Log> {
    nodes(&["c_one", "c_two"])
        .add_edge(START, "c_one")
        .add_edge("c_two", "c_one")
        .add_conditional_edges_with("c_one", route(END), PathMap::map([("0", "c_two"), ("1", END)]))
        .compile()
        .unwrap()
}

#[test]
fn xray_issue() {
    let graph = child_and_parent("p_one", "p_two", child());
    assert_eq!(graph.get_graph(true).draw_mermaid().unwrap(), XRAY_ISSUE);
}

#[test]
fn xray_bool() {
    let parent = child_and_parent("p_one", "p_two", child());
    let graph = child_and_parent("gp_one", "gp_two", parent);
    assert_eq!(graph.get_graph(true).draw_mermaid().unwrap(), XRAY_BOOL);
    // Depth 1 opens the parent only; Python's `0` is false, and a negative
    // depth opens all.
    let one = graph.get_graph(1).draw_mermaid().unwrap();
    assert!(one.contains("gp_two\\3ap_two(p_two)"), "{one}");
    assert!(!one.contains("c_one"), "{one}");
    assert_eq!(
        graph.get_graph(0).draw_mermaid().unwrap(),
        graph.get_graph(false).draw_mermaid().unwrap()
    );
    assert!(!graph.get_graph(0).draw_mermaid().unwrap().contains(r"gp_two\3a"));
    assert_eq!(graph.get_graph(-1).draw_mermaid().unwrap(), XRAY_BOOL);
}

#[test]
fn multiple_sinks_subgraphs() {
    let subgraph = nodes(&["one", "two", "three"])
        .add_edge(START, "one")
        .add_conditional_edges("one", |_: &Log| "two", ["two", "three"])
        .compile()
        .unwrap();
    let graph = nodes(&["uno", "dos"])
        .add_subgraph("subgraph", subgraph)
        .add_edge(START, "uno")
        .add_conditional_edges("uno", |_: &Log| "dos", ["dos", "subgraph"])
        .compile()
        .unwrap();
    assert_eq!(graph.get_graph(true).draw_mermaid().unwrap(), MULTIPLE_SINKS);
}

#[test]
fn metadata_interrupts_and_handlers() {
    let mut metadata = Map::new();
    metadata.insert("note".into(), "hi".into());
    let graph = Builder::new()
        .add_node_with("a", NodeOptions::new().metadata(metadata), |_, _| async {
            Ok(String::new())
        })
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            interrupt_before: vec!["a".into()],
            interrupt_after: vec!["a".into()],
            ..CompileOptions::default()
        })
        .unwrap();
    let json = graph.get_graph(false).to_json(false);
    assert_eq!(json["nodes"][1]["metadata"], json!({"note": "hi", "__interrupt": "before,after"}));
    // Python's `"*"` is a string, so only a node named `*` matches it.
    let all = nodes(&["a"])
        .add_edge(START, "a")
        .compile_with(CompileOptions {
            interrupt_before: vec!["*".into()],
            ..CompileOptions::default()
        })
        .unwrap();
    assert!(all.get_graph(false).to_json(false)["nodes"][1].get("metadata").is_none());
}

#[test]
fn ascii_of_a_compiled_graph() {
    let graph = nodes(&["a", "b"])
        .add_edge(START, "a")
        .add_edge("a", "b")
        .add_edge("b", END)
        .compile()
        .unwrap();
    let ascii = graph.get_graph(false).draw_ascii().unwrap().replace("\r\n", "\n");
    assert!(ascii.contains("| __start__ |"), "{ascii}");
    assert!(ascii.contains("| __end__ |"), "{ascii}");
}

const CONDITIONAL_ENTRYPOINT: &str = r###"graph TD;
	__start__ -. &nbsp;go-left&nbsp; .-> left;
	__start__ -. &nbsp;go-right&nbsp; .-> right;
	left -.-> __end__;
	right --> __end__;
"###;

const ENTRYPOINT_TO_MULTIPLE: &str = r###"graph TD;
	__start__ -.-> get_weather;
	get_weather --> __end__;
"###;

const LIST_EDGE_INPUTS: &str = r###"graph TD;
	__start__ --> A;
	__start__ --> B;
	A --> __end__;
	B --> __end__;
"###;

const GRAPH_LOOP: &str = r###"graph TD;
	__start__ --> human;
	agent --> human;
	human --> agent;
	agent -.-> __end__;
"###;

const ROOT_CHANNEL: &str = r###"graph TD;
	__start__ --> child;
	child --> __end__;
"###;

const SELF_LOOP: &str = r###"graph TD;
	__start__ --> worker_node;
	worker_node -.-> __end__;
	worker_node -.-> worker_node;
"###;

const DEFER_NODE: &str = r###"graph TD;
	__start__ --> rewrite_query;
	analyzer_one -.-> qa;
	retriever_one --> analyzer_one;
	retriever_one --> qa;
	retriever_two --> qa;
	rewrite_query --> retriever_one;
	rewrite_query --> retriever_two;
	qa --> __end__;
"###;

const WAITING_EDGE: &str = r###"graph TD;
	__start__ --> rewrite_query;
	analyzer_one --> retriever_one;
	retriever_one --> qa;
	retriever_two --> qa;
	rewrite_query --> analyzer_one;
	rewrite_query --> retriever_two;
	qa --> __end__;
"###;

const WAITING_EDGE_VIA_BRANCH: &str = r###"graph TD;
	__start__ --> rewrite_query;
	analyzer_one --> retriever_one;
	retriever_one --> qa;
	retriever_two --> qa;
	rewrite_query --> analyzer_one;
	rewrite_query -.-> retriever_two;
	qa --> __end__;
"###;

const MIGRATION: &str = r###"graph TD;
	B -. &nbsp;X&nbsp; .-> C;
	B -. &nbsp;Y&nbsp; .-> D;
	D --> B;
	__start__ --> B;
	C --> __end__;
"###;

const MULTIPLE_SINKS: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	uno(uno)
	dos(dos)
	__end__([<p>__end__</p>]):::last
	__start__ --> uno;
	uno -.-> dos;
	uno -.-> subgraph\3aone;
	dos --> __end__;
	subgraph\3a__end__ --> __end__;
	subgraph subgraph
	subgraph\3aone(one)
	subgraph\3atwo(two)
	subgraph\3athree(three)
	subgraph\3a__end__(<p>__end__</p>)
	subgraph\3aone -.-> subgraph\3athree;
	subgraph\3aone -.-> subgraph\3atwo;
	subgraph\3athree --> subgraph\3a__end__;
	subgraph\3atwo --> subgraph\3a__end__;
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const NESTED: &str = r###"graph TD;
	__start__ --> inner;
	inner --> side;
	side --> __end__;
"###;

const NESTED_XRAY: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	side(side)
	__end__([<p>__end__</p>]):::last
	__start__ --> inner\3aup;
	inner\3aup --> side;
	side --> __end__;
	subgraph inner
	inner\3aup(up)
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const NESTED_GRAPH_XRAY: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	tool_one(tool_one)
	tool_three(tool_three)
	__end__([<p>__end__</p>]):::last
	__start__ -.-> tool_one;
	__start__ -.-> tool_three;
	__start__ -.-> tool_two\3a__start__;
	tool_one --> __end__;
	tool_three --> __end__;
	tool_two\3a__end__ --> __end__;
	subgraph tool_two
	tool_two\3a__start__(<p>__start__</p>)
	tool_two\3atool_two_slow(tool_two_slow)
	tool_two\3atool_two_fast(tool_two_fast)
	tool_two\3a__end__(<p>__end__</p>)
	tool_two\3a__start__ -.-> tool_two\3atool_two_fast;
	tool_two\3a__start__ -.-> tool_two\3atool_two_slow;
	tool_two\3atool_two_fast --> tool_two\3a__end__;
	tool_two\3atool_two_slow --> tool_two\3a__end__;
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const REPEAT_CONDITION: &str = r###"graph TD;
	Call\20Tool -.-> Chart\20Generator;
	Call\20Tool -.-> Researcher;
	Chart\20Generator -. &nbsp;call_tool&nbsp; .-> Call\20Tool;
	Chart\20Generator -. &nbsp;continue&nbsp; .-> Researcher;
	Chart\20Generator -. &nbsp;end&nbsp; .-> __end__;
	Researcher -. &nbsp;call_tool&nbsp; .-> Call\20Tool;
	Researcher -. &nbsp;continue&nbsp; .-> Chart\20Generator;
	Researcher -. &nbsp;end&nbsp; .-> __end__;
	__start__ --> Researcher;
	Researcher -. &nbsp;redo&nbsp; .-> Researcher;
"###;

const SIMPLE_MULTI_EDGE: &str = r###"graph TD;
	__start__ --> up;
	side --> down;
	up --> down;
	up --> other;
	up --> side;
	down --> __end__;
	other --> __end__;
"###;

const XRAY_BOOL: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	gp_one(gp_one)
	__end__([<p>__end__</p>]):::last
	__start__ --> gp_one;
	gp_one -. &nbsp;1&nbsp; .-> __end__;
	gp_one -. &nbsp;0&nbsp; .-> gp_two\3a__start__;
	gp_two\3a__end__ --> gp_one;
	subgraph gp_two
	gp_two\3a__start__(<p>__start__</p>)
	gp_two\3ap_one(p_one)
	gp_two\3a__end__(<p>__end__</p>)
	gp_two\3a__start__ --> gp_two\3ap_one;
	gp_two\3ap_one -. &nbsp;1&nbsp; .-> gp_two\3a__end__;
	gp_two\3ap_one -. &nbsp;0&nbsp; .-> gp_two\3ap_two\3a__start__;
	gp_two\3ap_two\3a__end__ --> gp_two\3ap_one;
	subgraph p_two
	gp_two\3ap_two\3a__start__(<p>__start__</p>)
	gp_two\3ap_two\3ac_one(c_one)
	gp_two\3ap_two\3ac_two(c_two)
	gp_two\3ap_two\3a__end__(<p>__end__</p>)
	gp_two\3ap_two\3a__start__ --> gp_two\3ap_two\3ac_one;
	gp_two\3ap_two\3ac_one -. &nbsp;1&nbsp; .-> gp_two\3ap_two\3a__end__;
	gp_two\3ap_two\3ac_one -. &nbsp;0&nbsp; .-> gp_two\3ap_two\3ac_two;
	gp_two\3ap_two\3ac_two --> gp_two\3ap_two\3ac_one;
	end
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const XRAY_ISSUE: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	p_one(p_one)
	__end__([<p>__end__</p>]):::last
	__start__ --> p_one;
	p_one -. &nbsp;1&nbsp; .-> __end__;
	p_one -. &nbsp;0&nbsp; .-> p_two\3a__start__;
	p_two\3a__end__ --> p_one;
	subgraph p_two
	p_two\3a__start__(<p>__start__</p>)
	p_two\3ac_one(c_one)
	p_two\3ac_two(c_two)
	p_two\3a__end__(<p>__end__</p>)
	p_two\3a__start__ --> p_two\3ac_one;
	p_two\3ac_one -. &nbsp;1&nbsp; .-> p_two\3a__end__;
	p_two\3ac_one -. &nbsp;0&nbsp; .-> p_two\3ac_two;
	p_two\3ac_two --> p_two\3ac_one;
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;
