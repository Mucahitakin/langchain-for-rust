//! The graph wrapper, as Python's `Neo4jGraph`.

use std::sync::{PoisonError, RwLock};

use async_trait::async_trait;
use langchain_core::{Error, Result};
use md5::{Digest, Md5};
use serde_json::{Map, Value, json};

use crate::client::{AccessMode, Neo4jClient, QueryResult, error_code};
use crate::graph_document::GraphDocument;
use crate::schema::{
    BASE_ENTITY_LABEL, DEFAULT_SAMPLE, format_schema, get_structured_schema, sanitize_rows,
};

/// A graph database that a chain can read the schema of and query, as
/// Python's `GraphStore`.
#[async_trait]
pub trait GraphStore: Send + Sync {
    /// The schema as text, for prompts.
    fn get_schema(&self) -> String;

    /// The structured schema (see
    /// [`get_structured_schema`](crate::schema::get_structured_schema)).
    fn get_structured_schema(&self) -> Value;

    /// Whether the schema carries property statistics.
    fn is_enhanced_schema(&self) -> bool {
        false
    }

    /// Runs `query` with `params` in `mode`, returning its columns and rows.
    async fn run(
        &self,
        query: &str,
        params: &Map<String, Value>,
        mode: AccessMode,
    ) -> Result<QueryResult>;

    /// Runs `query` and returns its rows.
    async fn query(
        &self,
        query: &str,
        params: &Map<String, Value>,
    ) -> Result<Vec<Map<String, Value>>> {
        Ok(self.run(query, params, AccessMode::Write).await?.rows)
    }

    /// Reads the schema again.
    async fn refresh_schema(&self) -> Result<()>;

    /// Stores nodes and relationships (see
    /// [`Neo4jGraph::add_graph_documents`]).
    async fn add_graph_documents(
        &self,
        graph_documents: &[GraphDocument],
        include_source: bool,
        base_entity_label: bool,
    ) -> Result<()>;
}

#[derive(Debug, Default)]
struct SchemaState {
    schema: String,
    structured: Value,
}

/// A Neo4j database: Cypher queries, its schema for prompts, and imports of
/// graph documents. Needs the APOC plugin for the schema.
///
/// # Security
///
/// Use credentials scoped to what the application needs: code using this
/// graph (such as [`GraphCypherQAChain`](crate::GraphCypherQAChain)) may
/// run queries that read sensitive data or change it.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_neo4j::{Neo4jClient, Neo4jGraph};
///
/// let graph = Neo4jGraph::connect(Neo4jClient::from_env()?).await?;
/// println!("{}", graph.get_schema());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Neo4jGraph {
    client: Neo4jClient,
    sanitize: bool,
    enhanced_schema: bool,
    sample: i64,
    state: RwLock<SchemaState>,
}

impl Neo4jGraph {
    /// A graph on `client` with an empty schema; nothing is sent yet. Call
    /// [`refresh_schema`](Self::refresh_schema), or use
    /// [`connect`](Self::connect), which does what Python's constructor
    /// does with `refresh_schema=True`.
    pub fn new(client: Neo4jClient) -> Self {
        Self {
            client,
            sanitize: false,
            enhanced_schema: false,
            sample: DEFAULT_SAMPLE,
            state: RwLock::new(SchemaState::default()),
        }
    }

    /// Connects to `client` and reads the schema.
    pub async fn connect(client: Neo4jClient) -> Result<Self> {
        let graph = Self::new(client);
        graph.refresh_schema().await?;
        Ok(graph)
    }

    /// Removes lists with 128 items or more (such as embeddings) from query
    /// results (Python's `sanitize`).
    #[must_use]
    pub fn with_sanitize(mut self, sanitize: bool) -> Self {
        self.sanitize = sanitize;
        self
    }

    /// Scans the database for example values, ranges and distinct values of
    /// every property and puts them in the schema (Python's
    /// `enhanced_schema`).
    #[must_use]
    pub fn with_enhanced_schema(mut self, enhanced: bool) -> Self {
        self.enhanced_schema = enhanced;
        self
    }

    /// Nodes sampled by `apoc.meta.data` (1000 by default; -1 for all).
    #[must_use]
    pub fn with_sample(mut self, sample: i64) -> Self {
        self.sample = sample;
        self
    }

    /// The connection.
    pub fn client(&self) -> &Neo4jClient {
        &self.client
    }

    /// Runs `query` and returns its rows, sanitized when asked.
    pub async fn query(
        &self,
        query: &str,
        params: &Map<String, Value>,
    ) -> Result<Vec<Map<String, Value>>> {
        Ok(self.run(query, params, AccessMode::Write).await?.rows)
    }

    /// Runs `query` and returns its columns and rows, sanitized when asked.
    pub async fn run(
        &self,
        query: &str,
        params: &Map<String, Value>,
        mode: AccessMode,
    ) -> Result<QueryResult> {
        let mut result = self.client.run(query, params, mode).await?;
        if self.sanitize {
            result.rows = sanitize_rows(result.rows);
        }
        Ok(result)
    }

    /// The schema as text.
    pub fn get_schema(&self) -> String {
        self.state.read().unwrap_or_else(PoisonError::into_inner).schema.clone()
    }

    /// The structured schema.
    pub fn get_structured_schema(&self) -> Value {
        self.state.read().unwrap_or_else(PoisonError::into_inner).structured.clone()
    }

    /// Reads the schema from the database. A missing APOC plugin gives
    /// Python's error.
    pub async fn refresh_schema(&self) -> Result<()> {
        let structured =
            get_structured_schema(&self.client, self.enhanced_schema, self.sanitize, self.sample)
                .await
                .map_err(|error| {
                    if error_code(&error) == Some("Neo.ClientError.Procedure.ProcedureNotFound") {
                        Error::Config(
                            "Could not use APOC procedures. Please ensure the APOC plugin is \
                             installed in Neo4j and that 'apoc.meta.data()' is allowed in Neo4j \
                             configuration "
                                .into(),
                        )
                    } else {
                        error
                    }
                })?;
        let schema = format_schema(&structured, self.enhanced_schema);
        let mut state = self.state.write().unwrap_or_else(PoisonError::into_inner);
        *state = SchemaState { schema, structured };
        Ok(())
    }

    /// Stores the nodes and relationships of graph documents, as Python's
    /// `add_graph_documents`: nodes are merged on `id` (with APOC, or with
    /// the `__Entity__` label and dynamic labels when `base_entity_label` is
    /// set, which needs Neo4j 5.26), relationships are merged between them,
    /// and with `include_source` the source document is merged as a
    /// `Document` node (on its `id` metadata, else the MD5 of its text)
    /// that `MENTIONS` the nodes.
    pub async fn add_graph_documents(
        &self,
        graph_documents: &[GraphDocument],
        include_source: bool,
        base_entity_label: bool,
    ) -> Result<()> {
        if base_entity_label {
            let exists = self
                .get_structured_schema()
                .pointer("/metadata/constraint")
                .and_then(Value::as_array)
                .is_some_and(|constraints| {
                    constraints.iter().any(|c| {
                        c.get("labelsOrTypes") == Some(&json!([BASE_ENTITY_LABEL]))
                            && c.get("properties") == Some(&json!(["id"]))
                    })
                });
            if !exists {
                self.query(
                    &format!(
                        "CREATE CONSTRAINT IF NOT EXISTS FOR (b:{BASE_ENTITY_LABEL}) \
                         REQUIRE b.id IS UNIQUE;"
                    ),
                    &Map::new(),
                )
                .await?;
                self.refresh_schema().await?;
            }
        }
        if include_source && graph_documents.iter().any(|d| d.source.is_none()) {
            return Err(Error::InvalidInput(
                "include_source is set to True, but at least one document has no `source`.".into(),
            ));
        }
        let node_query = node_import_query(base_entity_label, include_source);
        let rel_query = rel_import_query(base_entity_label);
        for document in graph_documents {
            let nodes: Vec<Value> = document
                .nodes
                .iter()
                .map(|node| {
                    json!({
                        "id": node.id,
                        "type": node.node_type.replace('`', ""),
                        "properties": node.properties,
                    })
                })
                .collect();
            let mut params = Map::new();
            params.insert("data".into(), Value::Array(nodes));
            if let (true, Some(source)) = (include_source, &document.source) {
                let mut metadata = source.metadata.clone();
                if !metadata.get("id").is_some_and(truthy) {
                    metadata.insert("id".into(), Value::String(md5_hex(&source.page_content)));
                }
                params.insert(
                    "document".into(),
                    json!({
                        "id": source.id,
                        "metadata": metadata,
                        "page_content": source.page_content,
                        "type": "Document",
                    }),
                );
            }
            self.query(&node_query, &params).await?;
            let rels: Vec<Value> = document
                .relationships
                .iter()
                .map(|rel| {
                    json!({
                        "source": rel.source.id,
                        "source_label": rel.source.node_type.replace('`', ""),
                        "target": rel.target.id,
                        "target_label": rel.target.node_type.replace('`', ""),
                        "type": rel.rel_type.replace(' ', "_").to_uppercase().replace('`', ""),
                        "properties": rel.properties,
                    })
                })
                .collect();
            let mut params = Map::new();
            params.insert("data".into(), Value::Array(rels));
            self.query(&rel_query, &params).await?;
        }
        Ok(())
    }
}

#[async_trait]
impl GraphStore for Neo4jGraph {
    fn get_schema(&self) -> String {
        Neo4jGraph::get_schema(self)
    }

    fn get_structured_schema(&self) -> Value {
        Neo4jGraph::get_structured_schema(self)
    }

    fn is_enhanced_schema(&self) -> bool {
        self.enhanced_schema
    }

    async fn run(
        &self,
        query: &str,
        params: &Map<String, Value>,
        mode: AccessMode,
    ) -> Result<QueryResult> {
        Neo4jGraph::run(self, query, params, mode).await
    }

    async fn refresh_schema(&self) -> Result<()> {
        Neo4jGraph::refresh_schema(self).await
    }

    async fn add_graph_documents(
        &self,
        graph_documents: &[GraphDocument],
        include_source: bool,
        base_entity_label: bool,
    ) -> Result<()> {
        Neo4jGraph::add_graph_documents(self, graph_documents, include_source, base_entity_label)
            .await
    }
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::String(s) => !s.is_empty(),
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Bool(true) => true,
    }
}

/// The MD5 of `text` in hex, Python's `md5(text.encode()).hexdigest()`.
pub(crate) fn md5_hex(text: &str) -> String {
    Md5::digest(text.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

const INCLUDE_DOCS_QUERY: &str = "MERGE (d:Document {id:$document.metadata.id}) \
SET d.text = $document.page_content \
SET d += $document.metadata \
WITH d ";

fn node_import_query(base_entity_label: bool, include_source: bool) -> String {
    let docs = if include_source { INCLUDE_DOCS_QUERY } else { "" };
    if base_entity_label {
        let mentions = if include_source { "MERGE (d)-[:MENTIONS]->(source) " } else { "" };
        format!(
            "{docs}UNWIND $data AS row \
             MERGE (source:`{BASE_ENTITY_LABEL}` {{id: row.id}}) \
             SET source += row.properties \
             {mentions}WITH source, row \
             SET source:$(row.type) \
             WITH source AS node \
             RETURN distinct 'done' AS result"
        )
    } else {
        let mentions = if include_source { "MERGE (d)-[:MENTIONS]->(node) " } else { "" };
        format!(
            "{docs}UNWIND $data AS row \
             CALL apoc.merge.node([row.type], {{id: row.id}}, \
             row.properties, {{}}) YIELD node \
             {mentions}RETURN distinct 'done' AS result"
        )
    }
}

fn rel_import_query(base_entity_label: bool) -> String {
    if base_entity_label {
        format!(
            "UNWIND $data AS row \
             MERGE (source:`{BASE_ENTITY_LABEL}` {{id: row.source}}) \
             MERGE (target:`{BASE_ENTITY_LABEL}` {{id: row.target}}) \
             WITH source, target, row \
             CALL apoc.merge.relationship(source, row.type, \
             {{}}, row.properties, target) YIELD rel \
             RETURN distinct 'done'"
        )
    } else {
        "UNWIND $data AS row \
         CALL apoc.merge.node([row.source_label], {id: row.source},\
         {}, {}) YIELD node as source \
         CALL apoc.merge.node([row.target_label], {id: row.target},\
         {}, {}) YIELD node as target \
         CALL apoc.merge.relationship(source, row.type, \
         {}, row.properties, target) YIELD rel \
         RETURN distinct 'done'"
            .to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hashes_like_python() {
        assert_eq!(md5_hex("foo"), "acbd18db4cc2f85cedef654fccc4a4d8");
    }

    #[test]
    fn builds_import_queries() {
        assert!(node_import_query(false, true).starts_with("MERGE (d:Document"));
        assert!(node_import_query(true, false).contains("SET source:$(row.type)"));
        assert!(rel_import_query(false).contains("apoc.merge.relationship"));
    }
}
