//! Against a real Neo4j 5 with APOC (see `docker-compose.yml`); skipped
//! unless `LANGCHAIN_TEST_NEO4J_URL` is set (password in
//! `LANGCHAIN_TEST_NEO4J_PASSWORD`, user in `LANGCHAIN_TEST_NEO4J_USERNAME`,
//! default `neo4j`). The tests delete what they create, but use a
//! throwaway database.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::testing::{FakeChatModel, HashEmbeddings};
use langchain_core::{AiMessage, Document, Message, SecretString, VectorStore};
use langchain_neo4j::{
    AccessMode, GraphCypherQAChain, GraphDocument, Neo4jAuth, Neo4jChatMessageHistory, Neo4jClient,
    Neo4jGraph, Neo4jVector, Neo4jVectorConfig, Node, Relationship, SearchOptions, SearchType,
    error_code,
};
use serde_json::{Map, Value, json};

fn client() -> Option<Neo4jClient> {
    let url = std::env::var("LANGCHAIN_TEST_NEO4J_URL").ok()?;
    let user = std::env::var("LANGCHAIN_TEST_NEO4J_USERNAME").unwrap_or_else(|_| "neo4j".into());
    let password = std::env::var("LANGCHAIN_TEST_NEO4J_PASSWORD").unwrap_or_default();
    Some(
        Neo4jClient::new(&url, Neo4jAuth::basic(user, &SecretString::new(password)), "neo4j")
            .unwrap(),
    )
}

fn params(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

#[tokio::test]
async fn graph_vector_history_and_chain() {
    let Some(client) = client() else {
        eprintln!("LANGCHAIN_TEST_NEO4J_URL is not set; skipping");
        return;
    };
    client.query("MATCH (n) DETACH DELETE n", &Map::new()).await.unwrap();
    for index in ["vector", "keyword", "itest_vector"] {
        client.query(&format!("DROP INDEX {index} IF EXISTS"), &Map::new()).await.unwrap();
    }

    // Graph and schema.
    client
        .query(
            "CREATE (:Person {name: 'Tom Hanks', born: 1956})-[:ACTED_IN {role: 'Forrest'}]->\
             (:Movie {title: 'Forrest Gump', released: 1994})",
            &Map::new(),
        )
        .await
        .unwrap();
    let graph = Arc::new(Neo4jGraph::connect(client.clone()).await.unwrap());
    let schema = graph.get_schema();
    assert!(schema.contains("Person {"), "{schema}");
    assert!(schema.contains("(:Person)-[:ACTED_IN]->(:Movie)"), "{schema}");
    let rows = graph
        .query(
            "MATCH (p:Person)-[r]->(m) RETURN p, r, m.title AS title, date('2024-01-02') AS d",
            &Map::new(),
        )
        .await
        .unwrap();
    assert_eq!(rows[0]["p"], json!({"name": "Tom Hanks", "born": 1956}));
    assert_eq!(rows[0]["r"], json!([{}, "ACTED_IN", {}]));
    assert_eq!(rows[0]["d"], "2024-01-02");
    let enhanced = Neo4jGraph::new(client.clone()).with_enhanced_schema(true);
    enhanced.refresh_schema().await.unwrap();
    assert!(enhanced.get_schema().contains("- **Person**"), "{}", enhanced.get_schema());

    let document = GraphDocument::new(
        vec![Node::new("Ada", "Scientist"), Node::new("Babbage", "Scientist")],
        vec![Relationship::new(
            Node::new("Ada", "Scientist"),
            Node::new("Babbage", "Scientist"),
            "worked with",
        )],
        Some(Document::new("Ada worked with Babbage.")),
    );
    graph.add_graph_documents(&[document], true, false).await.unwrap();
    let rows = graph
        .query("MATCH (:Document)-[:MENTIONS]->(a:Scientist)-[:WORKED_WITH]->(b) RETURN a.id AS a, b.id AS b", &Map::new())
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["b"], "Babbage");

    // Chain: generated Cypher runs read-only.
    let model = Arc::new(FakeChatModel::new([
        Ok(AiMessage::new(
            "```\nMATCH (m:Movie)-[:ACTED_IN]->(p:Person) RETURN p.name AS name\n```",
        )),
        Ok(AiMessage::new("Tom Hanks")),
        Ok(AiMessage::new("CREATE (:Hacked)")),
    ]));
    graph.refresh_schema().await.unwrap();
    let chain = GraphCypherQAChain::builder(graph.clone())
        .llm(model.clone())
        .validate_cypher(true)
        .return_intermediate_steps(true)
        .allow_dangerous_requests(true)
        .build()
        .unwrap();
    let output = chain.invoke("Who acted in Forrest Gump?").await.unwrap();
    assert_eq!(output.result, json!("Tom Hanks"));
    assert_eq!(output.intermediate_steps.unwrap()[1], json!({"context": [{"name": "Tom Hanks"}]}));
    let error = chain.invoke("Write something").await.unwrap_err();
    assert_eq!(error_code(&error), Some("Neo.ClientError.Statement.AccessMode"));
    let read = client
        .run("MATCH (n:Hacked) RETURN count(n) AS c", &Map::new(), AccessMode::Read)
        .await
        .unwrap();
    assert_eq!(read.rows[0]["c"], 0);

    // Vector store.
    let embeddings = Arc::new(HashEmbeddings::new(16));
    let config =
        Neo4jVectorConfig { search_type: SearchType::Hybrid, ..Neo4jVectorConfig::default() };
    let texts = vec![
        "the cat sat on the mat".to_owned(),
        "dogs chase cats".to_owned(),
        "stock markets fell".to_owned(),
    ];
    let metadatas = vec![
        params(json!({"topic": "pets", "year": 2020})),
        params(json!({"topic": "pets", "year": 2023})),
        params(json!({"topic": "finance", "year": 2023})),
    ];
    let store = Neo4jVector::from_texts(
        client.clone(),
        embeddings.clone(),
        texts,
        Some(metadatas),
        None,
        config,
        true,
    )
    .await
    .unwrap();
    let hits = store.similarity_search("cat mat", 2, None).await.unwrap();
    assert_eq!(hits[0].document.page_content, "the cat sat on the mat");
    assert_eq!(hits[0].document.metadata["topic"], "pets");
    assert!(!hits[0].document.metadata.contains_key("embedding"));

    let plain = Neo4jVector::from_existing_index(
        client.clone(),
        embeddings.clone(),
        Neo4jVectorConfig::default(),
        None,
    )
    .await
    .unwrap();
    assert_eq!(plain.embedding_dimension(), 16);
    let filtered = plain
        .similarity_search_with_score(
            "cats",
            3,
            &SearchOptions::with_filter(json!({"topic": "pets", "year": {"$gte": 2021}})),
        )
        .await
        .unwrap();
    assert_eq!(filtered.len(), 1);
    assert_eq!(filtered[0].document.page_content, "dogs chase cats");
    let filtered = plain
        .similarity_search_with_score("x", 3, &SearchOptions::with_filter(json!({"$or": [{"topic": {"$ilike": "FIN"}}, {"year": {"$between": [2019, 2020]}}]})))
        .await
        .unwrap();
    assert_eq!(filtered.len(), 2);
    let mmr = plain.max_marginal_relevance_search("cat", 2, 3, 0.5, None).await.unwrap();
    assert_eq!(mmr.len(), 2);

    let ids = plain.add_documents(vec![Document::new("brand new").with_id("new-1")]).await.unwrap();
    assert_eq!(ids, ["new-1"]);
    plain.delete(&ids).await.unwrap();
    let left = client.query("MATCH (c:Chunk) RETURN count(c) AS c", &Map::new()).await.unwrap();
    assert_eq!(left[0]["c"], 3);

    // Existing nodes become searchable.
    let config = Neo4jVectorConfig {
        index_name: "itest_vector".into(),
        node_label: "Movie".into(),
        embedding_node_property: "vec".into(),
        ..Neo4jVectorConfig::default()
    };
    let movies = Neo4jVector::from_existing_graph(
        client.clone(),
        embeddings.clone(),
        config,
        vec!["title".into()],
    )
    .await
    .unwrap();
    let hits = movies.similarity_search("Forrest", 1, None).await.unwrap();
    assert_eq!(hits[0].document.page_content, "\ntitle: Forrest Gump");

    // Chat history.
    let history = Neo4jChatMessageHistory::new(client.clone(), "session-1").await.unwrap();
    history
        .add_messages(vec![Message::human("hi"), Message::ai("hello"), Message::system("s")])
        .await
        .unwrap();
    assert_eq!(
        history.get_messages().await.unwrap(),
        vec![Message::human("hi"), Message::ai("hello"), Message::system("s")]
    );
    let small = Neo4jChatMessageHistory::with_options(client.clone(), "session-1", "Session", 1)
        .await
        .unwrap();
    assert_eq!(small.get_messages().await.unwrap().len(), 3);
    history.add_messages(vec![Message::human("more")]).await.unwrap();
    assert_eq!(
        small.get_messages().await.unwrap(),
        vec![Message::ai("hello"), Message::system("s"), Message::human("more")]
    );
    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    history.clear_session(true).await.unwrap();
    let sessions =
        client.query("MATCH (s:Session) RETURN count(s) AS c", &Map::new()).await.unwrap();
    assert_eq!(sessions[0]["c"], 0);

    client.query("MATCH (n) DETACH DELETE n", &Map::new()).await.unwrap();
}
