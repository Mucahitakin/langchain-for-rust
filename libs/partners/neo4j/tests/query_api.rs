//! The Neo4j integration against a mocked Query API: request shapes,
//! authentication, typed results, errors, and the Cypher of every component.
#![allow(clippy::unwrap_used)]

use std::collections::HashMap;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::testing::{FakeChatModel, HashEmbeddings};
use langchain_core::{
    AiMessage, ContentBlock, Document, Error, Message, Result, SecretString, VectorStore,
};
use langchain_neo4j::{
    AccessMode, GraphCypherQAChain, GraphDocument, GraphStore, HttpConfig, Neo4jAuth,
    Neo4jChatMessageHistory, Neo4jClient, Neo4jGraph, Neo4jVector, Neo4jVectorConfig, Node,
    QueryResult, Relationship, SearchOptions, SearchType, error_code,
};
use serde_json::{Map, Value, json};
use wiremock::matchers::{body_partial_json, body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const QUERY_PATH: &str = "/db/neo4j/query/v2";

/// A value in the typed JSON format.
fn typed(value: &Value) -> Value {
    match value {
        Value::Null => json!({"$type": "Null", "_value": null}),
        Value::Bool(b) => json!({"$type": "Boolean", "_value": b}),
        Value::Number(n) if n.is_f64() => json!({"$type": "Float", "_value": n.to_string()}),
        Value::Number(n) => json!({"$type": "Integer", "_value": n.to_string()}),
        Value::String(s) => json!({"$type": "String", "_value": s}),
        Value::Array(items) => {
            json!({"$type": "List", "_value": items.iter().map(typed).collect::<Vec<_>>()})
        }
        Value::Object(map) => {
            json!({"$type": "Map", "_value": map.iter().map(|(k, v)| (k.clone(), typed(v))).collect::<Map<_, _>>()})
        }
    }
}

/// A Query API reply with these columns and rows of plain values.
fn reply(fields: &[&str], rows: &[Vec<Value>]) -> ResponseTemplate {
    let values: Vec<Vec<Value>> = rows.iter().map(|row| row.iter().map(typed).collect()).collect();
    ResponseTemplate::new(202)
        .set_body_json(json!({"data": {"fields": fields, "values": values}, "bookmarks": []}))
}

fn empty() -> ResponseTemplate {
    reply(&[], &[])
}

fn client(server: &MockServer) -> Neo4jClient {
    let auth = Neo4jAuth::basic("neo4j", &SecretString::new("s3cret"));
    Neo4jClient::with_config(HttpConfig::new(server.uri()), auth, "neo4j").unwrap()
}

fn statements(requests: &[Request]) -> Vec<Value> {
    requests.iter().map(|r| serde_json::from_slice::<Value>(&r.body).unwrap()).collect()
}

async fn mock(server: &MockServer, contains: &str, response: ResponseTemplate) {
    Mock::given(method("POST"))
        .and(path(QUERY_PATH))
        .and(body_string_contains(contains))
        .respond_with(response)
        .mount(server)
        .await;
}

#[tokio::test]
async fn sends_statements_with_auth_and_decodes_typed_values() {
    let server = MockServer::start().await;
    let node = json!({"$type": "Node", "_value": {"_element_id": "4:a:0", "_labels": ["Person"],
        "_properties": {"name": {"$type": "String", "_value": "Ada"}, "born": {"$type": "Integer", "_value": "1815"}}}});
    Mock::given(method("POST"))
        .and(path(QUERY_PATH))
        .and(header("authorization", "Basic bmVvNGo6czNjcmV0"))
        .and(header("accept", "application/vnd.neo4j.query"))
        .and(body_partial_json(
            json!({"statement": "MATCH (p) RETURN p, 1.5 AS f", "parameters": {"x": 1}}),
        ))
        .respond_with(ResponseTemplate::new(202).set_body_json(json!({
            "data": {"fields": ["p", "f"], "values": [[node, {"$type": "Float", "_value": "1.5"}]]},
            "bookmarks": []
        })))
        .expect(1)
        .mount(&server)
        .await;
    let mut params = Map::new();
    params.insert("x".into(), json!(1));
    let result = client(&server)
        .run("MATCH (p) RETURN p, 1.5 AS f", &params, AccessMode::Write)
        .await
        .unwrap();
    assert_eq!(result.fields, ["p", "f"]);
    assert_eq!(
        Value::Object(result.rows[0].clone()),
        json!({"p": {"name": "Ada", "born": 1815}, "f": 1.5})
    );
}

#[tokio::test]
async fn read_mode_bearer_tokens_and_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(QUERY_PATH))
        .and(header("authorization", "Bearer tok"))
        .and(body_partial_json(json!({"accessMode": "Read"})))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"errors": [{
            "code": "Neo.ClientError.Statement.AccessMode",
            "message": "Writing in read access mode not allowed. tok"
        }]})))
        .mount(&server)
        .await;
    let client = Neo4jClient::with_config(
        HttpConfig::new(server.uri()),
        Neo4jAuth::Bearer(SecretString::new("tok")),
        "neo4j",
    )
    .unwrap();
    let error = client.run("CREATE (n)", &Map::new(), AccessMode::Read).await.unwrap_err();
    assert_eq!(error_code(&error), Some("Neo.ClientError.Statement.AccessMode"));
    assert!(!error.to_string().contains("tok\""), "{error}");
    assert!(!format!("{client:?}").contains("tok"));

    // Errors inside a 202 reply.
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(202).set_body_json(json!({"errors": [{
            "code": "Neo.ClientError.Statement.SyntaxError", "message": "bad"}]})))
        .mount(&server)
        .await;
    let error = client_for(&server).query("RETURN", &Map::new()).await.unwrap_err();
    assert_eq!(error_code(&error), Some("Neo.ClientError.Statement.SyntaxError"));

    // Authentication failures.
    let server = MockServer::start().await;
    Mock::given(method("POST")).respond_with(ResponseTemplate::new(401)).mount(&server).await;
    let error = client_for(&server).query("RETURN 1", &Map::new()).await.unwrap_err();
    assert!(matches!(error, Error::Provider { status: Some(401), .. }), "{error:?}");
}

fn client_for(server: &MockServer) -> Neo4jClient {
    client(server)
}

#[tokio::test]
async fn refreshes_the_schema() {
    let server = MockServer::start().await;
    mock(
        &server,
        "elementType = 'node' AND NOT label IN",
        reply(
            &["output"],
            &[vec![json!({
        "label": "Person", "properties": [{"property": "name", "type": "STRING"}]})]],
        ),
    )
    .await;
    mock(
        &server,
        "elementType = 'relationship'",
        reply(
            &["output"],
            &[vec![json!({
        "type": "KNOWS", "properties": [{"property": "since", "type": "INTEGER"}]})]],
        ),
    )
    .await;
    mock(
        &server,
        "UNWIND other AS other_node",
        reply(
            &["output"],
            &[vec![json!({
        "start": "Person", "type": "KNOWS", "end": "Person"})]],
        ),
    )
    .await;
    mock(&server, "SHOW CONSTRAINTS", empty()).await;
    mock(&server, "apoc.schema.nodes", empty()).await;
    let graph = Neo4jGraph::connect(client(&server)).await.unwrap();
    assert_eq!(
        graph.get_schema(),
        "Node properties:\nPerson {name: STRING}\nRelationship properties:\nKNOWS {since: INTEGER}\n\
         The relationships:\n(:Person)-[:KNOWS]->(:Person)"
    );
    assert_eq!(graph.get_structured_schema()["relationships"][0]["type"], "KNOWS");
    let sent = statements(&server.received_requests().await.unwrap());
    assert_eq!(sent[0]["parameters"]["SAMPLE"], 1000);
    assert_eq!(
        sent[0]["parameters"]["EXCLUDED_LABELS"],
        json!(["_Bloom_Perspective_", "_Bloom_Scene_", "__Entity__", "__KGBuilder__"])
    );
}

#[tokio::test]
async fn reports_a_missing_apoc_plugin() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({"errors": [{
            "code": "Neo.ClientError.Procedure.ProcedureNotFound", "message": "no apoc"}]})))
        .mount(&server)
        .await;
    let error = Neo4jGraph::connect(client(&server)).await.unwrap_err();
    assert!(error.to_string().contains("Could not use APOC procedures"), "{error}");
}

#[tokio::test]
async fn sanitizes_and_imports_graph_documents() {
    let server = MockServer::start().await;
    let long: Vec<Value> = (0..200).map(|i| json!(i)).collect();
    mock(&server, "RETURN n", reply(&["n"], &[vec![json!({"name": "x", "embedding": long})]]))
        .await;
    mock(&server, "apoc.merge", empty()).await;
    let graph = Neo4jGraph::new(client(&server)).with_sanitize(true);
    let rows = graph.query("MATCH (n) RETURN n", &Map::new()).await.unwrap();
    assert_eq!(Value::Object(rows[0].clone()), json!({"n": {"name": "x"}}));

    let ada = Node::new("ada", "Person").with_property("born", 1815);
    let bob = Node::new("bob", "Person");
    let document = GraphDocument::new(
        vec![ada.clone(), bob.clone()],
        vec![Relationship::new(ada, bob, "works with")],
        Some(Document::new("Ada works with Bob.")),
    );
    graph.add_graph_documents(&[document], true, false).await.unwrap();
    let sent = statements(&server.received_requests().await.unwrap());
    assert!(
        sent[1]["statement"]
            .as_str()
            .unwrap()
            .starts_with("MERGE (d:Document {id:$document.metadata.id})")
    );
    assert_eq!(
        sent[1]["parameters"]["data"][0],
        json!({"id": "ada", "type": "Person", "properties": {"born": 1815}})
    );
    let id = sent[1]["parameters"]["document"]["metadata"]["id"].as_str().unwrap();
    assert!(id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()), "{id}");
    assert_eq!(sent[2]["parameters"]["data"][0]["type"], "WORKS_WITH");
    assert_eq!(sent[2]["parameters"]["data"][0]["source_label"], "Person");

    let missing = GraphDocument::new(Vec::new(), Vec::new(), None);
    assert!(graph.add_graph_documents(&[missing], true, false).await.is_err());
}

/// Answers the version query and every other statement with no rows.
async fn vector_server(version: &str, edition: &str) -> MockServer {
    let server = MockServer::start().await;
    mock(
        &server,
        "dbms.components",
        reply(
            &["name", "versions", "edition"],
            &[vec![json!("Neo4j Kernel"), json!([version]), json!(edition)]],
        ),
    )
    .await;
    server
}

#[tokio::test]
async fn creates_indexes_and_imports_texts() {
    let server = vector_server("5.26.0", "community").await;
    mock(&server, "SHOW INDEXES", empty()).await;
    Mock::given(method("POST")).respond_with(empty()).mount(&server).await;
    let config =
        Neo4jVectorConfig { search_type: SearchType::Hybrid, ..Neo4jVectorConfig::default() };
    let store = Neo4jVector::from_texts(
        client(&server),
        Arc::new(HashEmbeddings::new(4)),
        vec!["foo".into()],
        None,
        None,
        config,
        true,
    )
    .await
    .unwrap();
    assert_eq!(store.embedding_dimension(), 4);
    let sent = statements(&server.received_requests().await.unwrap());
    let texts: Vec<&str> = sent.iter().map(|s| s["statement"].as_str().unwrap()).collect();
    assert_eq!(texts[0], "CALL dbms.components()");
    assert_eq!(sent[0]["accessMode"], "Read");
    assert!(texts[1].starts_with("SHOW INDEXES") && texts[1].contains("type = 'VECTOR'"));
    assert!(
        texts[2].starts_with(
            "CREATE VECTOR INDEX $name IF NOT EXISTS FOR (n:`Chunk`) ON n.`embedding`"
        )
    );
    assert_eq!(
        sent[2]["parameters"],
        json!({"name": "vector", "dimensions": 4, "similarity_fn": "cosine"})
    );
    assert!(texts[3].contains("type = 'FULLTEXT'"));
    assert_eq!(sent[3]["parameters"]["text_properties"], json!(["text"]));
    assert_eq!(
        texts[4],
        "CREATE FULLTEXT INDEX $name IF NOT EXISTS FOR (n:`Chunk`) ON EACH [n.`text`]"
    );
    assert_eq!(texts[5], "CREATE CONSTRAINT IF NOT EXISTS FOR (n:`Chunk`) REQUIRE n.id IS UNIQUE;");
    assert!(
        texts[6].starts_with("UNWIND $data AS row CALL (row) { MERGE (c:`Chunk` {id: row.id})")
    );
    assert!(texts[6].contains("db.create.setNodeVectorProperty(c, 'embedding', row.embedding)"));
    let row = &sent[6]["parameters"]["data"][0];
    assert_eq!(row["id"], "acbd18db4cc2f85cedef654fccc4a4d8");
    assert_eq!(row["text"], "foo");
    assert_eq!(row["embedding"].as_array().unwrap().len(), 4);
}

#[tokio::test]
async fn checks_existing_indexes() {
    let server = vector_server("5.26.0", "community").await;
    mock(
        &server,
        "SHOW INDEXES",
        reply(
            &["name", "type", "entityType", "labelsOrTypes", "properties", "options"],
            &[vec![
                json!("vector"),
                json!("VECTOR"),
                json!("NODE"),
                json!(["Chunk"]),
                json!(["embedding"]),
                json!({"indexConfig": {"vector.dimensions": 8}}),
            ]],
        ),
    )
    .await;
    let config = Neo4jVectorConfig { embedding_dimension: Some(4), ..Neo4jVectorConfig::default() };
    let error = Neo4jVector::from_existing_index(
        client(&server),
        Arc::new(HashEmbeddings::new(4)),
        config,
        None,
    )
    .await
    .unwrap_err();
    assert!(error.to_string().contains("dimensions do not match"), "{error}");

    let config = Neo4jVectorConfig { index_name: "missing".into(), ..Neo4jVectorConfig::default() };
    let old = vector_server("5.10.0", "community").await;
    let error =
        Neo4jVector::new(client(&old), Arc::new(HashEmbeddings::new(4)), config).await.unwrap_err();
    assert!(error.to_string().contains("5.11 or greater"), "{error}");
}

#[tokio::test]
async fn searches_with_filters_hybrid_and_mmr() {
    let server = vector_server("5.26.0", "enterprise").await;
    mock(
        &server,
        "SHOW INDEXES",
        reply(
            &["name", "type", "entityType", "labelsOrTypes", "properties", "options"],
            &[vec![
                json!("vector"),
                json!("VECTOR"),
                json!("NODE"),
                json!(["Chunk"]),
                json!(["embedding"]),
                json!({"indexConfig": {"vector.dimensions": 4}}),
            ]],
        ),
    )
    .await;
    mock(&server, "AS metadata", reply(&["text", "score", "metadata"], &[
        vec![json!("doc one"), json!(0.9), json!({"id": "a", "genre": "drama", "_embedding_": [1.0, 0.0, 0.0, 0.0], "gone": null})],
        vec![json!("doc two"), json!(0.8), json!({"id": "b", "genre": "comedy", "_embedding_": [0.0, 1.0, 0.0, 0.0]})],
    ])).await;
    let embeddings = Arc::new(HashEmbeddings::new(4));
    let store = Neo4jVector::from_existing_index(
        client(&server),
        embeddings,
        Neo4jVectorConfig::default(),
        None,
    )
    .await
    .unwrap();

    let options =
        SearchOptions::with_filter(json!({"genre": {"$in": ["drama"]}, "year": {"$gte": 2000}}));
    let hits = store.similarity_search_with_score("doc: one!", 2, &options).await.unwrap();
    assert_eq!(hits[0].document.page_content, "doc one");
    assert_eq!(hits[0].document.id.as_deref(), Some("a"));
    assert!((hits[0].score - 0.9).abs() < 1e-6);
    assert!(!hits[0].document.metadata.contains_key("gone"));
    let sent = statements(&server.received_requests().await.unwrap());
    let search = sent.last().unwrap();
    let statement = search["statement"].as_str().unwrap();
    assert!(
        statement.starts_with(
            "CYPHER runtime = parallel parallelRuntimeSupport=all MATCH (node:`Chunk`)"
        ),
        "{statement}"
    );
    assert!(statement.contains("AND ((node.genre IN $param_0) AND (node.year >= $param_1)) WITH node, vector.similarity.cosine(node.`embedding`, $query_vector) AS score"));
    assert!(statement.ends_with(
        "RETURN node.`text` AS text, score, node {.*, `text`: Null, `embedding`: Null } AS metadata"
    ));
    assert_eq!(search["parameters"]["param_0"], json!(["drama"]));
    assert_eq!(search["parameters"]["embedding_dimension"], 4);
    assert_eq!(search["parameters"]["query_text"], "doc  one");
    assert_eq!(search["parameters"]["top_k"], 2);

    let picked = store.max_marginal_relevance_search(" doc", 1, 2, 0.5, None).await.unwrap();
    assert_eq!(picked.len(), 1);
    assert!(!picked[0].document.metadata.contains_key("_embedding_"));
    let sent = statements(&server.received_requests().await.unwrap());
    let statement = sent.last().unwrap()["statement"].as_str().unwrap().to_owned();
    assert!(statement.starts_with("CALL db.index.vector.queryNodes($vector_index_name, $top_k * $effective_search_ratio, $query_vector)"));
    assert!(statement.contains("_embedding_: node.`embedding`"));

    let hybrid = Neo4jVector::new(
        client(&server),
        Arc::new(HashEmbeddings::new(4)),
        Neo4jVectorConfig { search_type: SearchType::Hybrid, ..Neo4jVectorConfig::default() },
    )
    .await
    .unwrap();
    hybrid.similarity_search("query", 2, None).await.unwrap();
    let sent = statements(&server.received_requests().await.unwrap());
    let last = sent.last().unwrap();
    assert!(
        last["statement"]
            .as_str()
            .unwrap()
            .starts_with("CALL () { CALL db.index.vector.queryNodes")
    );
    assert!(last["statement"].as_str().unwrap().contains("UNION CALL db.index.fulltext.queryNodes($fulltext_index_name, $query_text, {limit: $top_k})"));
    assert_eq!(last["parameters"]["fulltext_index_name"], "keyword");
    let error = hybrid
        .similarity_search_with_score("q", 2, &SearchOptions::with_filter(json!({"a": 1})))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("Filters are not supported with hybrid search"));

    Mock::given(method("POST")).respond_with(empty()).mount(&server).await;
    store.delete(&["a".into()]).await.unwrap();
    let sent = statements(&server.received_requests().await.unwrap());
    assert_eq!(
        sent.last().unwrap()["statement"],
        "MATCH (n:`Chunk`) WHERE n.id IN $ids DETACH DELETE n"
    );
}

#[tokio::test]
async fn rejects_missing_text() {
    let server = vector_server("5.26.0", "community").await;
    mock(
        &server,
        "AS metadata",
        reply(&["text", "score", "metadata"], &[vec![Value::Null, json!(0.5), json!({})]]),
    )
    .await;
    let config = Neo4jVectorConfig { embedding_dimension: Some(4), ..Neo4jVectorConfig::default() };
    let store =
        Neo4jVector::new(client(&server), Arc::new(HashEmbeddings::new(4)), config).await.unwrap();
    let error = store.similarity_search("x", 1, None).await.unwrap_err();
    assert!(error.to_string().contains("Make sure that none of the `text` properties"), "{error}");
}

#[tokio::test]
async fn stores_chat_messages() {
    let server = MockServer::start().await;
    mock(&server, "MERGE (s:`Session` {id:$session_id})", empty()).await;
    mock(&server, "CREATE (s)-[:LAST_MESSAGE]->(new:Message)", empty()).await;
    mock(
        &server,
        "UNWIND reverse(nodes(p))",
        reply(
            &["result"],
            &[
                vec![json!({"data": {"content": "hi"}, "role": "human"})],
                vec![json!({"data": {"content": "hello"}, "role": "ai"})],
            ],
        ),
    )
    .await;
    mock(&server, "DETACH DELETE node", empty()).await;
    let history = Neo4jChatMessageHistory::new(client(&server), "s1").await.unwrap();
    history.add_messages(vec![Message::human("hi"), Message::ai("hello")]).await.unwrap();
    let messages = history.get_messages().await.unwrap();
    assert_eq!(messages, vec![Message::human("hi"), Message::ai("hello")]);
    history.clear().await.unwrap();
    let sent = statements(&server.received_requests().await.unwrap());
    assert_eq!(
        sent[1]["parameters"],
        json!({"session_id": "s1", "role": "human", "content": "hi"})
    );
    assert!(sent[3]["statement"].as_str().unwrap().contains("[:NEXT*0..6]"));
    assert!(
        sent[4]["statement"]
            .as_str()
            .unwrap()
            .starts_with("MATCH (s:`Session`)-[:LAST_MESSAGE]->(last_message:Message)")
    );
    assert!(Neo4jChatMessageHistory::new(client(&server), "").await.is_err());
}

/// A graph whose queries return fixed rows and are recorded.
struct FakeGraph {
    rows: Vec<Map<String, Value>>,
    runs: std::sync::Mutex<Vec<(String, AccessMode)>>,
}

#[async_trait]
impl GraphStore for FakeGraph {
    fn get_schema(&self) -> String {
        String::new()
    }

    fn get_structured_schema(&self) -> Value {
        json!({
            "node_props": {"Person": [{"property": "name", "type": "STRING"}],
                           "Movie": [{"property": "title", "type": "STRING"}]},
            "rel_props": {},
            "relationships": [{"start": "Person", "type": "ACTED_IN", "end": "Movie"}]
        })
    }

    async fn run(
        &self,
        query: &str,
        _: &Map<String, Value>,
        mode: AccessMode,
    ) -> Result<QueryResult> {
        self.runs.lock().unwrap().push((query.to_owned(), mode));
        Ok(QueryResult { fields: vec!["p.name".into()], rows: self.rows.clone() })
    }

    async fn refresh_schema(&self) -> Result<()> {
        Ok(())
    }

    async fn add_graph_documents(&self, _: &[GraphDocument], _: bool, _: bool) -> Result<()> {
        Ok(())
    }
}

fn fake_graph(count: usize) -> Arc<FakeGraph> {
    let rows = (0..count)
        .map(|i| json!({"p.name": format!("Actor {i}")}).as_object().cloned().unwrap())
        .collect();
    Arc::new(FakeGraph { rows, runs: std::sync::Mutex::default() })
}

#[tokio::test]
async fn cypher_qa_chain_follows_python() {
    let graph = fake_graph(12);
    let model = Arc::new(FakeChatModel::new([
        Ok(AiMessage::new("```cypher\nMATCH (m:Movie)-[:ACTED_IN]->(p:Person) RETURN p.name\n```")),
        Ok(AiMessage::new("Actor 0 and others.")),
    ]));
    let chain = GraphCypherQAChain::builder(graph.clone())
        .llm(model.clone())
        .validate_cypher(true)
        .return_intermediate_steps(true)
        .allow_dangerous_requests(true)
        .build()
        .unwrap();
    let output = chain.invoke("Who acted in Top Gun?").await.unwrap();
    assert_eq!(output.result, json!("Actor 0 and others."));
    let steps = output.intermediate_steps.unwrap();
    let corrected = "MATCH (m:Movie)<-[:ACTED_IN]-(p:Person) RETURN p.name\n";
    assert_eq!(steps[0], json!({"query": corrected}));
    assert_eq!(steps[1]["context"].as_array().unwrap().len(), 10);
    assert_eq!(graph.runs.lock().unwrap()[0], (corrected.to_owned(), AccessMode::Read));

    let requests = model.requests();
    let cypher_prompt = requests[0].messages[0].text();
    assert!(
        cypher_prompt.starts_with("Task:Generate Cypher statement to query a graph database.\n")
    );
    // Label order follows the JSON map order, which depends on serde_json's features.
    for part in [
        "Schema:\nNode properties:\n",
        "Movie {title: STRING}\n",
        "Person {name: STRING}\n",
        "Relationship properties:\n\nThe relationships:\n(:Person)-[:ACTED_IN]->(:Movie)\n",
    ] {
        assert!(cypher_prompt.contains(part), "{part}");
    }
    assert!(cypher_prompt.contains("Examples (optional):\nNone\n"));
    assert!(cypher_prompt.ends_with("The question is:\nWho acted in Top Gun?"));
    let qa_prompt = requests[1].messages[0].text();
    assert!(qa_prompt.contains("Information:\n[{'p.name': 'Actor 0'}, {'p.name': 'Actor 1'}"));
    assert!(qa_prompt.ends_with("Question: Who acted in Top Gun?\nHelpful Answer:"));
}

#[tokio::test]
async fn cypher_qa_chain_options() {
    let model = || {
        Arc::new(FakeChatModel::new([
            Ok(AiMessage::new("MATCH (n) RETURN n")),
            Ok(AiMessage::new("ok")),
        ]))
    };
    // Opt-in is required, as in Python.
    let error = GraphCypherQAChain::builder(fake_graph(1)).llm(model()).build().unwrap_err();
    assert!(error.to_string().contains("allow_dangerous_requests"));
    assert!(
        GraphCypherQAChain::builder(fake_graph(1)).allow_dangerous_requests(true).build().is_err()
    );
    assert!(
        GraphCypherQAChain::builder(fake_graph(1))
            .qa_llm(model())
            .allow_dangerous_requests(true)
            .build()
            .is_err()
    );
    assert!(
        GraphCypherQAChain::builder(fake_graph(1))
            .llm(model())
            .include_types(vec!["A".into()])
            .exclude_types(vec!["B".into()])
            .allow_dangerous_requests(true)
            .build()
            .is_err()
    );

    // Direct results, writes allowed.
    let graph = fake_graph(3);
    let chain = GraphCypherQAChain::builder(graph.clone())
        .llm(model())
        .return_direct(true)
        .top_k(2)
        .read_only(false)
        .allow_dangerous_requests(true)
        .build()
        .unwrap();
    let output = chain.invoke("q").await.unwrap();
    assert_eq!(output.result, json!([{"p.name": "Actor 0"}, {"p.name": "Actor 1"}]));
    assert_eq!(output.intermediate_steps, None);
    assert_eq!(graph.runs.lock().unwrap()[0].1, AccessMode::Write);

    // The answer as a tool result.
    let qa = model();
    let chain = GraphCypherQAChain::builder(fake_graph(1))
        .cypher_llm(Arc::new(FakeChatModel::new([Ok(AiMessage::new("MATCH (n) RETURN n"))])))
        .qa_llm(qa.clone())
        .use_function_response(true)
        .allow_dangerous_requests(true)
        .build()
        .unwrap();
    let mut inputs = HashMap::new();
    inputs.insert("query".to_owned(), "q?".to_owned());
    inputs.insert("examples".to_owned(), "none here".to_owned());
    chain.call(&inputs).await.unwrap();
    let messages = &qa.requests()[0].messages;
    assert_eq!(messages.len(), 4);
    assert!(
        matches!(&messages[2], Message::Ai(ai) if matches!(&ai.content[0], ContentBlock::ToolCall(call) if call.name == "GetInformation" && call.args == json!({"question": "q?"})))
    );
    assert_eq!(messages[3].text(), "[{'p.name': 'Actor 0'}]");

    // An invalid direction empties the query, which is not run.
    let graph = fake_graph(1);
    let chain = GraphCypherQAChain::builder(graph.clone())
        .llm(Arc::new(FakeChatModel::new([
            Ok(AiMessage::new("MATCH (p:Person)-[:DIRECTED]->(m:Movie) RETURN p")),
            Ok(AiMessage::new("I don't know")),
        ])))
        .validate_cypher(true)
        .allow_dangerous_requests(true)
        .build()
        .unwrap();
    assert_eq!(chain.invoke("q").await.unwrap().result, json!("I don't know"));
    assert!(graph.runs.lock().unwrap().is_empty());
}
