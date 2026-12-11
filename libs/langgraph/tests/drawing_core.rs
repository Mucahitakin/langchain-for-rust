//! Golden tests of the drawable graph against the snapshots of LangChain's
//! `tests/unit_tests/runnables/test_graph.py` (`__snapshots__/test_graph.ambr`).
#![allow(clippy::unwrap_used)]

use langgraph::drawing::{DrawableGraph, Edge, MermaidOptions, Node, NodeData, to_safe_id};
use serde_json::{Map, Value, json};

/// Python's `os.linesep`, which `draw_ascii` joins lines with.
fn ascii(expected: &str) -> String {
    if cfg!(windows) { expected.replace('\n', "\r\n") } else { expected.to_owned() }
}

fn schema(name: &str) -> Option<NodeData> {
    Some(NodeData::Schema { name: name.into(), schema: None })
}

fn runnable(id: &[&str]) -> Option<NodeData> {
    let name = (*id.last().unwrap()).to_owned();
    Some(NodeData::Runnable { id: id.iter().map(|s| (*s).to_owned()).collect(), name })
}

/// Nodes with readable ids, as Python's tests build `Graph(nodes, edges)`.
fn named(nodes: &[(&str, &str, Option<Value>)], edges: &[(&str, &str)]) -> DrawableGraph {
    DrawableGraph {
        nodes: nodes
            .iter()
            .map(|(id, name, metadata)| Node {
                id: (*id).into(),
                name: (*name).into(),
                data: schema("BaseModel"),
                metadata: metadata.as_ref().map(|m| m.as_object().unwrap().clone()),
            })
            .collect(),
        edges: edges
            .iter()
            .map(|(source, target)| Edge {
                source: (*source).into(),
                target: (*target).into(),
                data: None,
                conditional: false,
            })
            .collect(),
    }
}

/// Builds a graph of nodes with UUID ids, as runnables draw themselves,
/// and edges between node positions.
fn uuid_graph(nodes: &[Option<NodeData>], edges: &[(usize, usize)]) -> DrawableGraph {
    let mut graph = DrawableGraph::new();
    let ids: Vec<String> =
        nodes.iter().map(|data| graph.add_node(data.clone(), None, None).unwrap().id).collect();
    for (source, target) in edges {
        graph.add_edge(&ids[*source], &ids[*target], None, false).unwrap();
    }
    graph
}

fn simple() -> MermaidOptions {
    MermaidOptions { with_styles: false, ..MermaidOptions::default() }
}

#[test]
fn graph_single_runnable() {
    let graph = uuid_graph(
        &[
            schema("StrOutputParserInput"),
            runnable(&["langchain", "schema", "output_parser", "StrOutputParser"]),
            schema("StrOutputParserOutput"),
        ],
        &[(0, 1), (1, 2)],
    );
    assert_eq!(graph.draw_ascii().unwrap(), ascii(SINGLE_ASCII));
    assert_eq!(graph.draw_mermaid().unwrap(), SINGLE_MERMAID);
}

#[test]
fn trim() {
    let mut graph = DrawableGraph::new();
    let parser = runnable(&["langchain", "schema", "output_parser", "StrOutputParser"]);
    graph.add_node(schema("Schema"), Some("__start__"), None).unwrap();
    graph.add_node(parser.clone(), Some("ask_question"), None).unwrap();
    graph.add_node(parser, Some("answer_question"), None).unwrap();
    graph.add_node(schema("Schema"), Some("__end__"), None).unwrap();
    graph.add_edge("__start__", "ask_question", None, false).unwrap();
    graph.add_edge("ask_question", "answer_question", None, false).unwrap();
    graph.add_edge("answer_question", "ask_question", None, true).unwrap();
    graph.add_edge("answer_question", "__end__", None, true).unwrap();
    let parser_json = json!({"id": ["langchain", "schema", "output_parser", "StrOutputParser"]});
    let node = |id: &str| {
        let mut data = parser_json.clone();
        data["name"] = id.into();
        json!({"id": id, "type": "runnable", "data": data})
    };
    assert_eq!(
        graph.to_json(false),
        json!({
            "nodes": [
                {"id": "__start__", "type": "schema", "data": "__start__"},
                node("ask_question"),
                node("answer_question"),
                {"id": "__end__", "type": "schema", "data": "__end__"},
            ],
            "edges": [
                {"source": "__start__", "target": "ask_question"},
                {"source": "ask_question", "target": "answer_question"},
                {"source": "answer_question", "target": "ask_question", "conditional": true},
                {"source": "answer_question", "target": "__end__", "conditional": true},
            ],
        })
    );
    assert_eq!(graph.first_node().unwrap().id, "__start__");
    assert_eq!(graph.last_node().unwrap().id, "__end__");
    // Neither end can be trimmed.
    graph.trim_first_node();
    assert_eq!(graph.first_node().unwrap().id, "__start__");
    graph.trim_last_node();
    assert_eq!(graph.last_node().unwrap().id, "__end__");
}

#[test]
fn trim_multi_edge() {
    let mut graph = DrawableGraph::new();
    graph.add_node(schema("Scheme"), Some("__start__"), None).unwrap();
    graph.add_node(schema("Scheme"), Some("a"), None).unwrap();
    graph.add_node(schema("Scheme"), Some("__end__"), None).unwrap();
    graph.add_edge("__start__", "a", None, false).unwrap();
    graph.add_edge("a", "__end__", None, false).unwrap();
    graph.add_edge("__start__", "__end__", None, false).unwrap();
    graph.trim_first_node();
    assert_eq!(graph.first_node().unwrap().id, "__start__");
    graph.trim_last_node();
    assert_eq!(graph.last_node().unwrap().id, "__end__");
}

#[test]
fn graph_sequence() {
    let mut graph = uuid_graph(
        &[
            schema("PromptInput"),
            runnable(&["langchain", "prompts", "prompt", "PromptTemplate"]),
            runnable(&["langchain_core", "language_models", "fake", "FakeListLLM"]),
            runnable(&["langchain", "output_parsers", "list", "CommaSeparatedListOutputParser"]),
            schema("CommaSeparatedListOutputParserOutput"),
        ],
        &[(0, 1), (1, 2), (3, 4), (2, 3)],
    );
    let mut metadata = Map::new();
    metadata.insert("key".into(), 2.into());
    graph.nodes[2].metadata = Some(metadata);
    let json = graph.to_json(false);
    assert_eq!(json["nodes"][0], json!({"id": 0, "type": "schema", "data": "PromptInput"}));
    assert_eq!(
        json["nodes"][1],
        json!({"id": 1, "type": "runnable", "data": {
            "id": ["langchain", "prompts", "prompt", "PromptTemplate"],
            "name": "PromptTemplate",
        }})
    );
    assert_eq!(json["nodes"][2]["metadata"], json!({"key": 2}));
    assert_eq!(json["edges"][2], json!({"source": 3, "target": 4}));
    assert_eq!(graph.draw_ascii().unwrap(), ascii(SEQUENCE_ASCII));
    assert_eq!(graph.draw_mermaid().unwrap(), SEQUENCE_MERMAID);
}

#[test]
fn graph_sequence_map() {
    let graph = uuid_graph(
        &[
            schema("PromptInput"),
            runnable(&["langchain", "prompts", "prompt", "PromptTemplate"]),
            runnable(&["langchain_core", "language_models", "fake", "FakeListLLM"]),
            schema("Parallel<as_list,as_str>Input"),
            schema("Parallel<as_list,as_str>Output"),
            runnable(&["langchain", "output_parsers", "list", "CommaSeparatedListOutputParser"]),
            schema("conditional_str_parser_input"),
            schema("conditional_str_parser_output"),
            runnable(&["langchain", "schema", "output_parser", "StrOutputParser"]),
            runnable(&["langchain_core", "output_parsers", "xml", "XMLOutputParser"]),
        ],
        &[(0, 1), (1, 2), (3, 5), (5, 4), (6, 8), (8, 7), (6, 9), (9, 7), (3, 6), (7, 4), (2, 3)],
    );
    let json = graph.to_json(false);
    assert_eq!(json["edges"][10], json!({"source": 2, "target": 3}));
    assert_eq!(
        json["nodes"][9],
        json!({"id": 9, "type": "runnable", "data": {
            "id": ["langchain_core", "output_parsers", "xml", "XMLOutputParser"],
            "name": "XMLOutputParser",
        }})
    );
    assert_eq!(graph.draw_ascii().unwrap(), ascii(SEQUENCE_MAP_ASCII));
    assert_eq!(graph.draw_mermaid().unwrap(), SEQUENCE_MAP_MERMAID);
    assert_eq!(graph.draw_mermaid_with(&simple()).unwrap(), SEQUENCE_MAP_MERMAID_SIMPLE);
}

#[test]
fn parallel_subgraph_mermaid() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            ("outer_1", "outer_1", None),
            ("inner_1:inner_1", "inner_1", None),
            ("inner_1:inner_2", "inner_2", Some(json!({"__interrupt": "before"}))),
            ("inner_2:inner_1", "inner_1", None),
            ("inner_2:inner_2", "inner_2", None),
            ("outer_2", "outer_2", None),
            ("__end__", "__end__", None),
        ],
        &[
            ("inner_1:inner_1", "inner_1:inner_2"),
            ("inner_2:inner_1", "inner_2:inner_2"),
            ("__start__", "outer_1"),
            ("inner_1:inner_2", "outer_2"),
            ("inner_2:inner_2", "outer_2"),
            ("outer_1", "inner_1:inner_1"),
            ("outer_1", "inner_2:inner_1"),
            ("outer_2", "__end__"),
        ],
    );
    assert_eq!(graph.draw_mermaid().unwrap(), PARALLEL_SUBGRAPH);
}

#[test]
fn double_nested_subgraph_mermaid() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            ("parent_1", "parent_1", None),
            ("child:child_1:grandchild_1", "grandchild_1", None),
            ("child:child_1:grandchild_2", "grandchild_2", Some(json!({"__interrupt": "before"}))),
            ("child:child_2", "child_2", None),
            ("parent_2", "parent_2", None),
            ("__end__", "__end__", None),
        ],
        &[
            ("child:child_1:grandchild_1", "child:child_1:grandchild_2"),
            ("child:child_1:grandchild_2", "child:child_2"),
            ("__start__", "parent_1"),
            ("child:child_2", "parent_2"),
            ("parent_1", "child:child_1:grandchild_1"),
            ("parent_2", "__end__"),
        ],
    );
    assert_eq!(graph.draw_mermaid().unwrap(), DOUBLE_NESTED);
}

#[test]
fn triple_nested_subgraph_mermaid() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            ("parent_1", "parent_1", None),
            ("child:child_1:grandchild_1", "grandchild_1", None),
            ("child:child_1:grandchild_1:greatgrandchild", "greatgrandchild", None),
            ("child:child_1:grandchild_2", "grandchild_2", Some(json!({"__interrupt": "before"}))),
            ("child:child_2", "child_2", None),
            ("parent_2", "parent_2", None),
            ("__end__", "__end__", None),
        ],
        &[
            ("child:child_1:grandchild_1", "child:child_1:grandchild_1:greatgrandchild"),
            ("child:child_1:grandchild_1:greatgrandchild", "child:child_1:grandchild_2"),
            ("child:child_1:grandchild_2", "child:child_2"),
            ("__start__", "parent_1"),
            ("child:child_2", "parent_2"),
            ("parent_1", "child:child_1:grandchild_1"),
            ("parent_2", "__end__"),
        ],
    );
    assert_eq!(graph.draw_mermaid().unwrap(), TRIPLE_NESTED);
}

#[test]
fn single_node_subgraph_mermaid() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            ("sub:meow", "meow", None),
            ("__end__", "__end__", None),
        ],
        &[("__start__", "sub:meow"), ("sub:meow", "__end__")],
    );
    assert_eq!(graph.draw_mermaid().unwrap(), SINGLE_NODE_SUBGRAPH);
}

#[test]
fn graph_mermaid_to_safe_id() {
    assert_eq!(to_safe_id("foo"), "foo");
    assert_eq!(to_safe_id("foo-bar"), "foo-bar");
    assert_eq!(to_safe_id("foo_1"), "foo_1");
    assert_eq!(to_safe_id("#foo*&!"), "\\23foo\\2a\\26\\21");
}

#[test]
fn graph_mermaid_duplicate_nodes() {
    let template = runnable(&["langchain", "prompts", "prompt", "PromptTemplate"]);
    let llm = runnable(&["langchain_core", "language_models", "fake", "FakeListLLM"]);
    let graph = uuid_graph(
        &[
            schema("PromptInput"),
            template.clone(),
            schema("Parallel<llm1,llm2>Input"),
            schema("Parallel<llm1,llm2>Output"),
            llm.clone(),
            llm,
            template,
            schema("PromptTemplateOutput"),
        ],
        &[(0, 1), (2, 4), (4, 3), (2, 5), (5, 3), (1, 2), (6, 7), (3, 6)],
    );
    assert_eq!(graph.draw_mermaid_with(&simple()).unwrap(), DUPLICATE_NODES);
}

#[test]
fn graph_mermaid_frontmatter_config() {
    let graph = named(
        &[("__start__", "__start__", None), ("my_node", "my_node", None)],
        &[("__start__", "my_node")],
    );
    let options = MermaidOptions {
        frontmatter_config: Some(json!({
            "config": {
                "theme": "neutral",
                "look": "handDrawn",
                "themeVariables": {"primaryColor": "#e2e2e2"},
            }
        })),
        ..MermaidOptions::default()
    };
    assert_eq!(graph.draw_mermaid_with(&options).unwrap(), FRONTMATTER);
}

#[test]
fn graph_mermaid_special_chars() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            ("开始", "开始", None),
            ("结束", "结束", None),
            ("__end__", "__end__", None),
        ],
        &[("__start__", "开始"), ("开始", "结束"), ("结束", "__end__")],
    );
    assert_eq!(graph.draw_mermaid().unwrap(), SPECIAL_CHARS);
}

#[test]
fn graph_mermaid_metadata_labels() {
    let graph = named(
        &[
            ("__start__", "__start__", None),
            (
                "tools",
                "tools",
                // Python's set `{"b", "c", "a"}` is sorted; a list keeps its order.
                Some(json!({"__tools": ["search", "lookup"], "__subagents": {"a": "b"}})),
            ),
            ("agent", "agent", Some(json!({"note": "say \"hi\" [x] (y) {z} <b> #1 str | None"}))),
            (
                "sub",
                "sub",
                Some(json!({"__subagents": {"a": {"description": "b"}}, "nested": [[1]]})),
            ),
            ("__end__", "__end__", None),
        ],
        &[("__start__", "agent"), ("agent", "tools"), ("tools", "sub"), ("sub", "__end__")],
    );
    let mermaid = graph.draw_mermaid().unwrap();
    assert!(
        mermaid.contains("\ttools(tools<hr/><small><em>__tools = search, lookup</em></small>)\n")
    );
    assert!(mermaid.contains(
        "\tagent(agent<hr/><small><em>note = say #quot;hi#quot; #91;x#93; #40;y#41; #123;z#125; \
         #60;b#62; #35;1 str #124; None</em></small>)\n"
    ));
    assert!(mermaid.contains("\tsub(sub)\n"));
    assert!(!mermaid.contains("__subagents"));
}

#[test]
fn metadata_scalars_like_python_str() {
    let graph =
        named(&[("a", "a", Some(json!({"f": 1.0, "g": 1e20, "b": true, "n": null, "i": 3})))], &[]);
    let mermaid = graph.draw_mermaid().unwrap();
    assert!(
        mermaid.contains(
            "a([a<hr/><small><em>f = 1.0\ng = 1e+20\nb = True\ni = 3</em></small>]):::last"
        ),
        "{mermaid}"
    );
}

#[test]
fn long_labels_wrap_and_self_loops_fail_in_ascii() {
    let mut graph = named(&[("a", "a", None), ("b", "b", None)], &[]);
    graph
        .add_edge("a", "b", Some("one two three four five six seven eight nine ten".into()), true)
        .unwrap();
    graph.add_edge("b", "b", None, false).unwrap();
    let mermaid = graph.draw_mermaid_with(&simple()).unwrap();
    assert_eq!(
        mermaid,
        "graph TD;\n\ta -. &nbsp;one two three four five six seven eight nine&nbsp<br>&nbspten&nbsp; .-> b;\n\tb --> b;\n"
    );
    // Python's grandalf finds no box edge for a line from a node to itself.
    let error = graph.draw_ascii().unwrap_err().to_string();
    assert!(error.contains("no intersection found"), "{error}");
}

#[test]
fn reid_numbers_shared_names() {
    let graph = uuid_graph(&[schema("A"), schema("A"), schema("B")], &[(0, 1), (1, 2)]);
    let reid = graph.reid();
    let ids: Vec<&str> = reid.nodes.iter().map(|n| n.id.as_str()).collect();
    assert_eq!(ids, ["A_1", "A_2", "B"]);
    assert_eq!(reid.edges[0].source, "A_1");
}

/// Python's `test_graph_draw_mermaid_png_base_url` and the URL tests: the
/// Mermaid.INK request, against a local server.
#[tokio::test]
async fn draw_mermaid_png_uses_the_api() {
    use langgraph::drawing::{MermaidPngOptions, mermaid_ink_url};
    use wiremock::matchers::{method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let graph = named(&[("start", "start", None), ("end", "end", None)], &[("start", "end")]);
    let syntax = graph.draw_mermaid().unwrap();
    let url = mermaid_ink_url(&syntax, Some("white"), None);
    assert!(url.starts_with("https://mermaid.ink/img/"));
    assert!(url.ends_with("?type=png&bgColor=%21white"), "{url}");
    assert!(mermaid_ink_url(&syntax, Some("#ffffff"), None).ends_with("bgColor=%23ffffff"));
    assert!(mermaid_ink_url(&syntax, None, None).ends_with("bgColor=None"));
    // Python's `base64.b64encode(syntax.encode("utf8"))`.
    assert_eq!(
        mermaid_ink_url(
            "graph TD;
    A --> B;",
            Some("white"),
            Some("https://custom.mermaid.com")
        ),
        "https://custom.mermaid.com/img/Z3JhcGggVEQ7CiAgICBBIC0tPiBCOw==?type=png&bgColor=%21white"
    );

    let server = MockServer::start().await;
    let encoded = url.trim_start_matches("https://mermaid.ink/img/").split('?').next().unwrap();
    Mock::given(method("GET"))
        .and(path(format!("/img/{encoded}")))
        .and(query_param("type", "png"))
        .and(query_param("bgColor", "!white"))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(b"fake image data".to_vec()))
        .expect(1)
        .mount(&server)
        .await;
    let options =
        MermaidPngOptions { base_url: Some(server.uri()), ..MermaidPngOptions::default() };
    assert_eq!(graph.draw_mermaid_png(&options).await.unwrap(), b"fake image data");
}

#[tokio::test]
async fn draw_mermaid_png_retries_server_errors_only() {
    use langgraph::drawing::{MermaidDrawMethod, MermaidPngOptions};
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let graph = named(&[("a", "a", None)], &[]);
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(503))
        .expect(3)
        .mount(&server)
        .await;
    let options = MermaidPngOptions {
        base_url: Some(server.uri()),
        max_retries: 2,
        retry_delay: 0.0,
        ..MermaidPngOptions::default()
    };
    let error = graph.draw_mermaid_png(&options).await.unwrap_err().to_string();
    assert!(
        error.contains(&format!(
            "Failed to reach {} API while trying to render your graph. Status code: 503.",
            server.uri()
        )),
        "{error}"
    );
    server.verify().await;

    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .respond_with(ResponseTemplate::new(400))
        .expect(1)
        .mount(&server)
        .await;
    let options = MermaidPngOptions { base_url: Some(server.uri()), ..options };
    let error = graph.draw_mermaid_png(&options).await.unwrap_err().to_string();
    assert!(error.contains("Status code: 400."), "{error}");

    let pyppeteer = MermaidPngOptions {
        draw_method: MermaidDrawMethod::Pyppeteer,
        ..MermaidPngOptions::default()
    };
    let error = graph.draw_mermaid_png(&pyppeteer).await.unwrap_err().to_string();
    assert!(error.contains("Install Pyppeteer"), "{error}");
}

const SINGLE_ASCII: &str = r###"+----------------------+   
| StrOutputParserInput |   
+----------------------+   
            *              
            *              
            *              
   +-----------------+     
   | StrOutputParser |     
   +-----------------+     
            *              
            *              
            *              
+-----------------------+  
| StrOutputParserOutput |  
+-----------------------+  "###;

const SINGLE_MERMAID: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	StrOutputParserInput([StrOutputParserInput]):::first
	StrOutputParser(StrOutputParser)
	StrOutputParserOutput([StrOutputParserOutput]):::last
	StrOutputParserInput --> StrOutputParser;
	StrOutputParser --> StrOutputParserOutput;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const SEQUENCE_ASCII: &str = r###"            +-------------+              
            | PromptInput |              
            +-------------+              
                    *                    
                    *                    
                    *                    
           +----------------+            
           | PromptTemplate |            
           +----------------+            
                    *                    
                    *                    
                    *                    
            +-------------+              
            | FakeListLLM |              
            +-------------+              
                    *                    
                    *                    
                    *                    
   +--------------------------------+    
   | CommaSeparatedListOutputParser |    
   +--------------------------------+    
                    *                    
                    *                    
                    *                    
+--------------------------------------+ 
| CommaSeparatedListOutputParserOutput | 
+--------------------------------------+ "###;

const SEQUENCE_MERMAID: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	PromptInput([PromptInput]):::first
	PromptTemplate(PromptTemplate)
	FakeListLLM(FakeListLLM<hr/><small><em>key = 2</em></small>)
	CommaSeparatedListOutputParser(CommaSeparatedListOutputParser)
	CommaSeparatedListOutputParserOutput([CommaSeparatedListOutputParserOutput]):::last
	PromptInput --> PromptTemplate;
	PromptTemplate --> FakeListLLM;
	CommaSeparatedListOutputParser --> CommaSeparatedListOutputParserOutput;
	FakeListLLM --> CommaSeparatedListOutputParser;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const SEQUENCE_MAP_ASCII: &str = r###"                                           +-------------+                                                 
                                           | PromptInput |                                                 
                                           +-------------+                                                 
                                                   *                                                       
                                                   *                                                       
                                                   *                                                       
                                          +----------------+                                               
                                          | PromptTemplate |                                               
                                          +----------------+                                               
                                                   *                                                       
                                                   *                                                       
                                                   *                                                       
                                           +-------------+                                                 
                                           | FakeListLLM |                                                 
                                           +-------------+                                                 
                                                   *                                                       
                                                   *                                                       
                                                   *                                                       
                                  +-------------------------------+                                        
                                  | Parallel<as_list,as_str>Input |                                        
                                  +-------------------------------+                                        
                                     *****                         ******                                  
                                  ***                                    ******                            
                               ***                                             ******                      
          +------------------------------+                                           ****                  
          | conditional_str_parser_input |                                              *                  
          +------------------------------+                                              *                  
                 ***              ***                                                   *                  
              ***                    ***                                                *                  
            **                          **                                              *                  
+-----------------+               +-----------------+                                   *                  
| StrOutputParser |               | XMLOutputParser |                                   *                  
+-----------------+               +-----------------+                                   *                  
                 ***              ***                                                   *                  
                    ***        ***                                                      *                  
                       **    **                                                         *                  
          +-------------------------------+                            +--------------------------------+  
          | conditional_str_parser_output |                            | CommaSeparatedListOutputParser |  
          +-------------------------------+                            +--------------------------------+  
                                     *****                         ******                                  
                                          ***                ******                                        
                                             ***         ****                                              
                                  +--------------------------------+                                       
                                  | Parallel<as_list,as_str>Output |                                       
                                  +--------------------------------+                                       "###;

const SEQUENCE_MAP_MERMAID: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	PromptInput([PromptInput]):::first
	PromptTemplate(PromptTemplate)
	FakeListLLM(FakeListLLM)
	Parallel\3cas_list\2cas_str\3eInput(Parallel<as_list,as_str>Input)
	Parallel\3cas_list\2cas_str\3eOutput([Parallel<as_list,as_str>Output]):::last
	CommaSeparatedListOutputParser(CommaSeparatedListOutputParser)
	conditional_str_parser_input(conditional_str_parser_input)
	conditional_str_parser_output(conditional_str_parser_output)
	StrOutputParser(StrOutputParser)
	XMLOutputParser(XMLOutputParser)
	PromptInput --> PromptTemplate;
	PromptTemplate --> FakeListLLM;
	Parallel\3cas_list\2cas_str\3eInput --> CommaSeparatedListOutputParser;
	CommaSeparatedListOutputParser --> Parallel\3cas_list\2cas_str\3eOutput;
	conditional_str_parser_input --> StrOutputParser;
	StrOutputParser --> conditional_str_parser_output;
	conditional_str_parser_input --> XMLOutputParser;
	XMLOutputParser --> conditional_str_parser_output;
	Parallel\3cas_list\2cas_str\3eInput --> conditional_str_parser_input;
	conditional_str_parser_output --> Parallel\3cas_list\2cas_str\3eOutput;
	FakeListLLM --> Parallel\3cas_list\2cas_str\3eInput;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const SEQUENCE_MAP_MERMAID_SIMPLE: &str = r###"graph TD;
	PromptInput --> PromptTemplate;
	PromptTemplate --> FakeListLLM;
	Parallel\3cas_list\2cas_str\3eInput --> CommaSeparatedListOutputParser;
	CommaSeparatedListOutputParser --> Parallel\3cas_list\2cas_str\3eOutput;
	conditional_str_parser_input --> StrOutputParser;
	StrOutputParser --> conditional_str_parser_output;
	conditional_str_parser_input --> XMLOutputParser;
	XMLOutputParser --> conditional_str_parser_output;
	Parallel\3cas_list\2cas_str\3eInput --> conditional_str_parser_input;
	conditional_str_parser_output --> Parallel\3cas_list\2cas_str\3eOutput;
	FakeListLLM --> Parallel\3cas_list\2cas_str\3eInput;
"###;

const PARALLEL_SUBGRAPH: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	outer_1(outer_1)
	outer_2(outer_2)
	__end__([<p>__end__</p>]):::last
	__start__ --> outer_1;
	inner_1\3ainner_2 --> outer_2;
	inner_2\3ainner_2 --> outer_2;
	outer_1 --> inner_1\3ainner_1;
	outer_1 --> inner_2\3ainner_1;
	outer_2 --> __end__;
	subgraph inner_1
	inner_1\3ainner_1(inner_1)
	inner_1\3ainner_2(inner_2<hr/><small><em>__interrupt = before</em></small>)
	inner_1\3ainner_1 --> inner_1\3ainner_2;
	end
	subgraph inner_2
	inner_2\3ainner_1(inner_1)
	inner_2\3ainner_2(inner_2)
	inner_2\3ainner_1 --> inner_2\3ainner_2;
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const DOUBLE_NESTED: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parent_1(parent_1)
	parent_2(parent_2)
	__end__([<p>__end__</p>]):::last
	__start__ --> parent_1;
	child\3achild_2 --> parent_2;
	parent_1 --> child\3achild_1\3agrandchild_1;
	parent_2 --> __end__;
	subgraph child
	child\3achild_2(child_2)
	child\3achild_1\3agrandchild_2 --> child\3achild_2;
	subgraph child_1
	child\3achild_1\3agrandchild_1(grandchild_1)
	child\3achild_1\3agrandchild_2(grandchild_2<hr/><small><em>__interrupt = before</em></small>)
	child\3achild_1\3agrandchild_1 --> child\3achild_1\3agrandchild_2;
	end
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const TRIPLE_NESTED: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	parent_1(parent_1)
	parent_2(parent_2)
	__end__([<p>__end__</p>]):::last
	__start__ --> parent_1;
	child\3achild_2 --> parent_2;
	parent_1 --> child\3achild_1\3agrandchild_1;
	parent_2 --> __end__;
	subgraph child
	child\3achild_2(child_2)
	child\3achild_1\3agrandchild_2 --> child\3achild_2;
	subgraph child_1
	child\3achild_1\3agrandchild_1(grandchild_1)
	child\3achild_1\3agrandchild_2(grandchild_2<hr/><small><em>__interrupt = before</em></small>)
	child\3achild_1\3agrandchild_1\3agreatgrandchild --> child\3achild_1\3agrandchild_2;
	subgraph grandchild_1
	child\3achild_1\3agrandchild_1\3agreatgrandchild(greatgrandchild)
	child\3achild_1\3agrandchild_1 --> child\3achild_1\3agrandchild_1\3agreatgrandchild;
	end
	end
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const SINGLE_NODE_SUBGRAPH: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	__end__([<p>__end__</p>]):::last
	__start__ --> sub\3ameow;
	sub\3ameow --> __end__;
	subgraph sub
	sub\3ameow(meow)
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const FRONTMATTER: &str = r###"---
config:
  flowchart:
    curve: linear
  look: handDrawn
  theme: neutral
  themeVariables:
    primaryColor: '#e2e2e2'
---
graph TD;
	__start__([<p>__start__</p>]):::first
	my_node([my_node]):::last
	__start__ --> my_node;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const SPECIAL_CHARS: &str = r###"---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	\5f00\59cb(开始)
	\7ed3\675f(结束)
	__end__([<p>__end__</p>]):::last
	__start__ --> \5f00\59cb;
	\5f00\59cb --> \7ed3\675f;
	\7ed3\675f --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
"###;

const DUPLICATE_NODES: &str = r###"graph TD;
	PromptInput --> PromptTemplate_1;
	Parallel\3cllm1\2cllm2\3eInput --> FakeListLLM_1;
	FakeListLLM_1 --> Parallel\3cllm1\2cllm2\3eOutput;
	Parallel\3cllm1\2cllm2\3eInput --> FakeListLLM_2;
	FakeListLLM_2 --> Parallel\3cllm1\2cllm2\3eOutput;
	PromptTemplate_1 --> Parallel\3cllm1\2cllm2\3eInput;
	PromptTemplate_2 --> PromptTemplateOutput;
	Parallel\3cllm1\2cllm2\3eOutput --> PromptTemplate_2;
"###;
