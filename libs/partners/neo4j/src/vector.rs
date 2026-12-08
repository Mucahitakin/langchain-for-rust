//! The vector store, as Python's `Neo4jVector`.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use serde_json::{Map, Value, json};

use crate::client::{AccessMode, Neo4jClient, error_code};
use crate::filters::get_metadata_filter;
use crate::graph::md5_hex;
use crate::schema::{py_str, quote};
use crate::value::py_repr;

/// How documents are found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SearchType {
    /// The vector index only.
    #[default]
    Vector,
    /// The vector index and a full-text (keyword) index; each side's scores
    /// are divided by its best score and the higher one counts.
    Hybrid,
}

/// What the vector index is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexType {
    /// Nodes.
    #[default]
    Node,
    /// Relationships (read only: documents cannot be added).
    Relationship,
}

impl IndexType {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "NODE" => Some(Self::Node),
            "RELATIONSHIP" => Some(Self::Relationship),
            _ => None,
        }
    }
}

/// The similarity function of a new vector index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceStrategy {
    /// Cosine similarity.
    #[default]
    Cosine,
    /// Euclidean distance (Neo4j reports a similarity derived from it).
    EuclideanDistance,
}

impl DistanceStrategy {
    fn similarity_function(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::EuclideanDistance => "euclidean",
        }
    }
}

/// Settings of a [`Neo4jVector`], with Python's defaults.
#[derive(Debug, Clone)]
pub struct Neo4jVectorConfig {
    /// Vector or hybrid search.
    pub search_type: SearchType,
    /// The full-text index of hybrid search (`keyword`).
    pub keyword_index_name: Option<String>,
    /// The vector index (`vector`).
    pub index_name: String,
    /// The label of document nodes (`Chunk`).
    pub node_label: String,
    /// The property holding embeddings (`embedding`).
    pub embedding_node_property: String,
    /// The property holding the text (`text`).
    pub text_node_property: String,
    /// The similarity function of new indexes.
    pub distance_strategy: DistanceStrategy,
    /// Deletes every node with the label, and the index, when the store is
    /// created.
    pub pre_delete_collection: bool,
    /// A Cypher tail that replaces the default `RETURN`: it gets `node` (or
    /// `relationship`) and `score`, and must return `text`, `score` and
    /// `metadata`.
    pub retrieval_query: String,
    /// What the index is on.
    pub index_type: IndexType,
    /// The embedding size; asked from the embeddings (by embedding `foo`)
    /// when unset.
    pub embedding_dimension: Option<usize>,
}

impl Default for Neo4jVectorConfig {
    fn default() -> Self {
        Self {
            search_type: SearchType::Vector,
            keyword_index_name: Some("keyword".into()),
            index_name: "vector".into(),
            node_label: "Chunk".into(),
            embedding_node_property: "embedding".into(),
            text_node_property: "text".into(),
            distance_strategy: DistanceStrategy::Cosine,
            pre_delete_collection: false,
            retrieval_query: String::new(),
            index_type: IndexType::Node,
            embedding_dimension: None,
        }
    }
}

/// Options of one search.
#[derive(Debug, Clone)]
pub struct SearchOptions {
    /// A metadata filter (see [`filters`](crate::filters)); needs Neo4j 5.18
    /// and turns the search into an exact one over the label.
    pub filter: Option<Value>,
    /// Extra query parameters, for a custom retrieval query.
    pub params: Map<String, Value>,
    /// The index returns `k` times this many candidates before the best `k`
    /// are kept (1).
    pub effective_search_ratio: usize,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self { filter: None, params: Map::new(), effective_search_ratio: 1 }
    }
}

impl SearchOptions {
    /// Options with a metadata filter.
    pub fn with_filter(filter: Value) -> Self {
        Self { filter: Some(filter), ..Self::default() }
    }
}

/// A vector store on a Neo4j vector index (Neo4j 5.11 or later), with
/// optional hybrid search through a full-text index, metadata filters and
/// custom retrieval queries.
///
/// Documents are nodes with the label `Chunk` (by default) holding `id`,
/// `text`, `embedding` and the metadata as properties. Ids are the
/// documents' ids, else the MD5 of their text, so adding the same text
/// twice updates one node.
///
/// Scores are those of the index: cosine similarity (or Neo4j's euclidean
/// similarity) in `[0, 1]`; with hybrid search, the normalized best of the
/// two indexes.
///
/// The closure filter of [`VectorStore::similarity_search`] runs here, on
/// `k * 4` candidates; use [`SearchOptions::filter`] to filter in Neo4j.
#[derive(Clone)]
pub struct Neo4jVector {
    client: Neo4jClient,
    embeddings: Arc<dyn Embeddings>,
    search_type: SearchType,
    keyword_index_name: Option<String>,
    index_name: String,
    node_label: String,
    embedding_node_property: String,
    text_node_property: String,
    distance_strategy: DistanceStrategy,
    retrieval_query: String,
    index_type: IndexType,
    embedding_dimension: usize,
    version_5_23: bool,
    metadata_filter: bool,
    enterprise: bool,
}

impl fmt::Debug for Neo4jVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Neo4jVector")
            .field("index_name", &self.index_name)
            .field("node_label", &self.node_label)
            .field("search_type", &self.search_type)
            .field("index_type", &self.index_type)
            .field("embedding_dimension", &self.embedding_dimension)
            .finish_non_exhaustive()
    }
}

const DATA_INGESTION_NOT_SUPPORTED: &str =
    "Data ingestion is not supported with relationship vector index.";

const NODE_VECTOR_INDEX_QUERY: &str = "CALL db.index.vector.queryNodes\
($vector_index_name, $top_k * $effective_search_ratio, $query_vector) \
YIELD node, score \
WITH node, score LIMIT $top_k";

const REL_VECTOR_INDEX_QUERY: &str = "CALL db.index.vector.queryRelationships\
($vector_index_name, $top_k * $effective_search_ratio, $query_vector) \
YIELD relationship, score \
WITH relationship, score LIMIT $top_k";

const FULL_TEXT_SEARCH_QUERY: &str = "CALL db.index.fulltext.queryNodes($fulltext_index_name, \
$query_text, {limit: $top_k}) YIELD node, score";

/// Python's `remove_lucene_chars`: Lucene operators become spaces.
pub fn remove_lucene_chars(text: &str) -> String {
    const SPECIAL: &[char] = &[
        '+', '-', '&', '|', '!', '(', ')', '{', '}', '[', ']', '^', '"', '~', '*', '?', ':', '\\',
        '/',
    ];
    text.chars()
        .map(|c| if SPECIAL.contains(&c) { ' ' } else { c })
        .collect::<String>()
        .trim()
        .to_owned()
}

/// Python's `dict_to_yaml_str`, for retrieval queries that return a map as
/// `text`.
pub fn dict_to_yaml_str(map: &Map<String, Value>, indent: usize) -> String {
    let mut out = String::new();
    let padding = "  ".repeat(indent);
    for (key, value) in map {
        match value {
            Value::Object(inner) => {
                out.push_str(&format!("{padding}{key}:\n{}", dict_to_yaml_str(inner, indent + 1)));
            }
            Value::Array(items) => {
                out.push_str(&format!("{padding}{key}:\n"));
                for item in items {
                    out.push_str(&format!("{padding}- {}\n", py_str(item)));
                }
            }
            other => out.push_str(&format!("{padding}{key}: {}\n", py_str(other))),
        }
    }
    out
}

/// The retrieval query of Python's `_text_node_props_retrieval_query`.
fn text_node_props_retrieval_query(props: &[String], embedding_property: &str) -> String {
    let list = py_repr(&Value::Array(props.iter().cloned().map(Value::String).collect()));
    let nulls: Vec<String> = props.iter().map(|p| format!("{}: Null", quote(p))).collect();
    format!(
        "RETURN reduce(str='', k IN {list} | str + '\\n' + k + ': ' + coalesce(node[k], '')) AS \
         text, node {{.*, {}: Null, {}}} AS metadata, score",
        quote(embedding_property),
        nulls.join(", ")
    )
}

fn string_literal(text: &str) -> String {
    format!("'{}'", text.replace('\\', "\\\\").replace('\'', "\\'"))
}

fn params(value: Value) -> Map<String, Value> {
    match value {
        Value::Object(map) => map,
        _ => Map::new(),
    }
}

fn check_not_empty(config: &Neo4jVectorConfig) -> Result<()> {
    for (name, value) in [
        ("index_name", &config.index_name),
        ("node_label", &config.node_label),
        ("embedding_node_property", &config.embedding_node_property),
        ("text_node_property", &config.text_node_property),
    ] {
        if value.is_empty() {
            return Err(Error::InvalidInput(format!(
                "Parameter `{name}` must not be None or empty string"
            )));
        }
    }
    Ok(())
}

/// Version, Aura and edition from `dbms.components()`.
async fn get_version(client: &Neo4jClient) -> Result<(Vec<u64>, bool, bool)> {
    let rows = client.run("CALL dbms.components()", &Map::new(), AccessMode::Read).await?.rows;
    let row =
        rows.first().ok_or_else(|| Error::Parse("dbms.components() returned nothing".into()))?;
    let version = row.get("versions").and_then(|v| v.get(0)).and_then(Value::as_str).unwrap_or("0");
    let edition = row.get("edition").and_then(Value::as_str).unwrap_or_default();
    let main = version.split('-').next().unwrap_or_default();
    let mut parts: Vec<u64> = main.split('.').map(|p| p.parse().unwrap_or(0)).collect();
    while parts.len() < 3 {
        parts.push(0);
    }
    Ok((parts, version.contains("aura"), edition == "enterprise"))
}

impl Neo4jVector {
    /// Connects a store as Python's constructor does: checks the server
    /// version, learns the embedding size and, with
    /// `pre_delete_collection`, deletes the nodes and the index. It neither
    /// creates nor checks the index; [`from_texts`](Self::from_texts) and
    /// the `from_existing_*` constructors do.
    pub async fn new(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        config: Neo4jVectorConfig,
    ) -> Result<Self> {
        let (version, aura, enterprise) = get_version(&client).await?;
        if version.as_slice() < [5, 11, 0].as_slice() {
            return Err(Error::Config(
                "Vector index is only supported in Neo4j version 5.11 or greater".into(),
            ));
        }
        let filter_version: &[u64] = if aura { &[5, 18, 0] } else { &[5, 18, 1] };
        check_not_empty(&config)?;
        let embedding_dimension = match config.embedding_dimension {
            Some(dimension) => dimension,
            None => embeddings.embed_query("foo").await?.len(),
        };
        let store = Self {
            client,
            embeddings,
            search_type: config.search_type,
            keyword_index_name: config.keyword_index_name,
            index_name: config.index_name,
            node_label: config.node_label,
            embedding_node_property: config.embedding_node_property,
            text_node_property: config.text_node_property,
            distance_strategy: config.distance_strategy,
            retrieval_query: config.retrieval_query,
            index_type: config.index_type,
            embedding_dimension,
            version_5_23: version.as_slice() >= [5, 23, 0].as_slice(),
            metadata_filter: version.as_slice() >= filter_version,
            enterprise,
        };
        if config.pre_delete_collection {
            store.query(&store.delete_query(), Map::new()).await?;
            let drop = format!("DROP INDEX {}", quote(&store.index_name));
            match store.query(&drop, Map::new()).await {
                Ok(_) => {}
                // The index did not exist yet.
                Err(error)
                    if error_code(&error).is_some_and(|c| c.starts_with("Neo.DatabaseError")) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(store)
    }

    /// Embeds `texts`, creates the indexes when missing (or checks them),
    /// a uniqueness constraint on `id` when `create_id_index` is set, and
    /// stores the texts: Python's `from_texts`. Ids default to the MD5 of
    /// each text.
    pub async fn from_texts(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
        config: Neo4jVectorConfig,
        create_id_index: bool,
    ) -> Result<Self> {
        let vectors = embeddings.embed_documents(&texts).await?;
        Self::from_embeddings(
            client,
            embeddings,
            texts.into_iter().zip(vectors).collect(),
            metadatas,
            ids,
            config,
            create_id_index,
        )
        .await
    }

    /// Like [`from_texts`](Self::from_texts) for documents, with a
    /// uniqueness constraint on `id`. Ids are the documents' ids, else the
    /// MD5 of their text.
    pub async fn from_documents(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        documents: Vec<Document>,
        config: Neo4jVectorConfig,
    ) -> Result<Self> {
        let ids = documents
            .iter()
            .map(|d| d.id.clone().unwrap_or_else(|| md5_hex(&d.page_content)))
            .collect();
        let metadatas = documents.iter().map(|d| d.metadata.clone()).collect();
        let texts = documents.into_iter().map(|d| d.page_content).collect();
        Self::from_texts(client, embeddings, texts, Some(metadatas), Some(ids), config, true).await
    }

    /// Like [`from_texts`](Self::from_texts) with embeddings computed
    /// elsewhere: Python's `from_embeddings`.
    pub async fn from_embeddings(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        text_embeddings: Vec<(String, Vec<f32>)>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
        config: Neo4jVectorConfig,
        create_id_index: bool,
    ) -> Result<Self> {
        let search_type = config.search_type;
        let mut store = Self::new(client, embeddings, config).await?;
        let (dimension, index_type) = match store.retrieve_existing_index().await? {
            Some((dimension, index_type)) => (dimension, Some(index_type)),
            None => (None, None),
        };
        match index_type {
            Some(IndexType::Relationship) => {
                return Err(Error::InvalidInput(DATA_INGESTION_NOT_SUPPORTED.into()));
            }
            None => store.create_new_index().await?,
            Some(IndexType::Node) => store.check_dimension(dimension, true)?,
        }
        if search_type == SearchType::Hybrid {
            match store.retrieve_existing_fts_index(&[]).await? {
                None => store.create_new_keyword_index(&[]).await?,
                Some(label) if label != store.node_label => {
                    return Err(Error::InvalidInput(
                        "Vector and keyword index don't index the same node label".into(),
                    ));
                }
                Some(_) => {}
            }
        }
        if create_id_index {
            let query = format!(
                "CREATE CONSTRAINT IF NOT EXISTS FOR (n:{}) REQUIRE n.id IS UNIQUE;",
                quote(&store.node_label)
            );
            store.query(&query, Map::new()).await?;
        }
        let (texts, vectors): (Vec<String>, Vec<Vec<f32>>) = text_embeddings.into_iter().unzip();
        store.add_embeddings(texts, vectors, metadatas, ids).await?;
        Ok(store)
    }

    /// Opens an existing node vector index named `config.index_name`
    /// without adding anything: Python's `from_existing_index`. For hybrid
    /// search the full-text index `config.keyword_index_name` must exist
    /// too. With `text_node_properties` (and no retrieval query), the text
    /// of a hit joins these properties.
    pub async fn from_existing_index(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        config: Neo4jVectorConfig,
        text_node_properties: Option<Vec<String>>,
    ) -> Result<Self> {
        if config.search_type == SearchType::Hybrid && config.keyword_index_name.is_none() {
            return Err(Error::InvalidInput(
                "keyword_index name has to be specified when using hybrid search option".into(),
            ));
        }
        let requested = config.embedding_dimension;
        let retrieval_query = config.retrieval_query.clone();
        let mut store = Self::new(client, embeddings, config).await?;
        let (existing, index_type) = match store.retrieve_existing_index().await? {
            Some((dimension, index_type)) => (dimension, Some(index_type)),
            None => (None, None),
        };
        let dimension = check_requested(requested, existing)?;
        match index_type {
            Some(IndexType::Relationship) => {
                return Err(Error::InvalidInput(
                    "Relationship vector index is not supported with `from_existing_index` \
                     method. Please use the `from_existing_relationship_index` method."
                        .into(),
                ));
            }
            None => return Err(missing_index()),
            Some(IndexType::Node) => {}
        }
        store.check_dimension(dimension, false)?;
        if store.search_type == SearchType::Hybrid {
            match store.retrieve_existing_fts_index(&[]).await? {
                None => {
                    return Err(Error::InvalidInput(
                        "The specified keyword index name does not exist. Make sure to check if \
                         you spelled it correctly"
                            .into(),
                    ));
                }
                Some(label) if label != store.node_label => {
                    return Err(Error::InvalidInput(
                        "Vector and keyword index don't index the same node label".into(),
                    ));
                }
                Some(_) => {}
            }
        }
        if !retrieval_query.is_empty() {
            store.retrieval_query = retrieval_query;
        } else if let Some(props) = text_node_properties.filter(|p| !p.is_empty()) {
            store.retrieval_query =
                text_node_props_retrieval_query(&props, &store.embedding_node_property);
        }
        Ok(store)
    }

    /// Opens an existing relationship vector index (search only):
    /// Python's `from_existing_relationship_index`.
    pub async fn from_existing_relationship_index(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        config: Neo4jVectorConfig,
    ) -> Result<Self> {
        if config.search_type == SearchType::Hybrid {
            return Err(Error::InvalidInput(
                "Hybrid search is not supported in combination with relationship vector index"
                    .into(),
            ));
        }
        let requested = config.embedding_dimension;
        let mut store = Self::new(client, embeddings, config).await?;
        let (existing, index_type) = match store.retrieve_existing_index().await? {
            Some((dimension, index_type)) => (dimension, Some(index_type)),
            None => (None, None),
        };
        let dimension = check_requested(requested, existing)?;
        match index_type {
            None => return Err(missing_index()),
            Some(IndexType::Node) => {
                return Err(Error::InvalidInput(
                    "Node vector index is not supported with `from_existing_relationship_index` \
                     method. Please use the `from_existing_index` method."
                        .into(),
                ));
            }
            Some(IndexType::Relationship) => {}
        }
        store.check_dimension(dimension, false)?;
        Ok(store)
    }

    /// Indexes nodes already in the graph: creates the indexes when
    /// missing, then embeds, 1000 at a time, every `node_label` node without
    /// an embedding, from its `text_node_properties` joined as
    /// `\nkey:value` lines. Python's `from_existing_graph`.
    pub async fn from_existing_graph(
        client: Neo4jClient,
        embeddings: Arc<dyn Embeddings>,
        mut config: Neo4jVectorConfig,
        text_node_properties: Vec<String>,
    ) -> Result<Self> {
        if text_node_properties.is_empty() {
            return Err(Error::InvalidInput(
                "Parameter `text_node_properties` must not be an empty list".into(),
            ));
        }
        if config.retrieval_query.is_empty() {
            config.retrieval_query = text_node_props_retrieval_query(
                &text_node_properties,
                &config.embedding_node_property,
            );
        }
        let node_label = config.node_label.clone();
        let embedding_property = config.embedding_node_property.clone();
        let embedder = Arc::clone(&embeddings);
        let mut store = Self::new(client, embeddings, config).await?;
        let (dimension, index_type) = match store.retrieve_existing_index().await? {
            Some((dimension, index_type)) => (dimension, Some(index_type)),
            None => (None, None),
        };
        match index_type {
            Some(IndexType::Relationship) => {
                return Err(Error::InvalidInput(
                    "`from_existing_graph` method does not support  existing relationship vector \
                     index. Please use `from_existing_relationship_index` method"
                        .into(),
                ));
            }
            None => store.create_new_index().await?,
            Some(IndexType::Node) => store.check_dimension(dimension, true)?,
        }
        if store.search_type == SearchType::Hybrid {
            match store.retrieve_existing_fts_index(&text_node_properties).await? {
                None => store.create_new_keyword_index(&text_node_properties).await?,
                Some(label) if label != store.node_label => {
                    return Err(Error::InvalidInput(
                        "Vector and keyword index don't index the same node label".into(),
                    ));
                }
                Some(_) => {}
            }
        }
        let fetch_query = format!(
            "MATCH (n:{}) WHERE n.{} IS null AND any(k in $props WHERE n[k] IS NOT null) RETURN \
             elementId(n) AS id, reduce(str='',k IN $props | str + '\\n' + k + ':' + \
             coalesce(n[k], '')) AS text LIMIT 1000",
            quote(&node_label),
            quote(&embedding_property)
        );
        let store_query = format!(
            "UNWIND $data AS row MATCH (n:{}) WHERE elementId(n) = row.id CALL \
             db.create.setNodeVectorProperty(n, {}, row.embedding) RETURN count(*)",
            quote(&node_label),
            string_literal(&embedding_property)
        );
        loop {
            let data =
                store.query(&fetch_query, params(json!({"props": text_node_properties}))).await?;
            if data.is_empty() {
                break;
            }
            let texts: Vec<String> =
                data.iter().map(|row| row.get("text").map(py_str).unwrap_or_default()).collect();
            let vectors = embedder.embed_documents(&texts).await?;
            let rows: Vec<Value> = data
                .iter()
                .zip(vectors)
                .map(|(row, vector)| json!({"id": row.get("id"), "embedding": vector}))
                .collect();
            store.query(&store_query, params(json!({"data": rows}))).await?;
            if data.len() < 1000 {
                break;
            }
        }
        Ok(store)
    }

    fn check_dimension(&self, dimension: Option<usize>, exists_message: bool) -> Result<()> {
        match dimension {
            Some(dimension) if dimension != self.embedding_dimension => {
                let prefix = if exists_message {
                    format!("Index with name {} already exists. ", self.index_name)
                } else {
                    String::new()
                };
                Err(Error::InvalidInput(format!(
                    "{prefix}The provided embedding function and vector index dimensions do not \
                     match.\nEmbedding function dimension: {}\nVector index dimension: {dimension}",
                    self.embedding_dimension
                )))
            }
            _ => Ok(()),
        }
    }

    /// The connection.
    pub fn client(&self) -> &Neo4jClient {
        &self.client
    }

    /// The embeddings.
    pub fn embeddings(&self) -> &Arc<dyn Embeddings> {
        &self.embeddings
    }

    /// The vector index name (as found in the database once opened).
    pub fn index_name(&self) -> &str {
        &self.index_name
    }

    /// The full-text index name.
    pub fn keyword_index_name(&self) -> Option<&str> {
        self.keyword_index_name.as_deref()
    }

    /// The label of document nodes.
    pub fn node_label(&self) -> &str {
        &self.node_label
    }

    /// The embedding size.
    pub fn embedding_dimension(&self) -> usize {
        self.embedding_dimension
    }

    /// The retrieval query in use (empty for the default).
    pub fn retrieval_query(&self) -> &str {
        &self.retrieval_query
    }

    /// Replaces the retrieval query (see
    /// [`Neo4jVectorConfig::retrieval_query`]).
    pub fn set_retrieval_query(&mut self, query: impl Into<String>) {
        self.retrieval_query = query.into();
    }

    /// Runs `query` with `params` and returns its rows.
    pub async fn query(
        &self,
        query: &str,
        params: Map<String, Value>,
    ) -> Result<Vec<Map<String, Value>>> {
        self.client.query(query, &params).await
    }

    fn call_prefix(&self, variable: &str) -> String {
        if self.version_5_23 {
            format!("CALL ({variable}) {{ ")
        } else {
            format!("CALL {{ WITH {variable} ")
        }
    }

    fn delete_query(&self) -> String {
        format!(
            "MATCH (n:{}) {}DETACH DELETE n }} IN TRANSACTIONS OF 10000 ROWS;",
            quote(&self.node_label),
            self.call_prefix("n")
        )
    }

    /// Looks for the vector index by name, else by label and property;
    /// when found, adopts its name, label, property and type and returns
    /// its dimension and type. Python's `retrieve_existing_index`.
    pub async fn retrieve_existing_index(&mut self) -> Result<Option<(Option<usize>, IndexType)>> {
        let rows = self
            .client
            .query(
                "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options \
                 WHERE type = 'VECTOR' AND (name = $index_name OR (labelsOrTypes[0] = \
                 $label_or_type AND properties[0] = $embedding_property)) RETURN name, type, \
                 entityType, labelsOrTypes, properties, options",
                &params(json!({
                    "index_name": self.index_name,
                    "label_or_type": self.node_label,
                    "embedding_property": self.embedding_node_property,
                })),
            )
            .await?;
        let Some(info) = sort_by_name(rows, &self.index_name) else { return Ok(None) };
        let (Some(name), Some(label), Some(property)) = (
            info.get("name").and_then(Value::as_str),
            info.get("labelsOrTypes").and_then(|l| l.get(0)).and_then(Value::as_str),
            info.get("properties").and_then(|p| p.get(0)).and_then(Value::as_str),
        ) else {
            return Ok(None);
        };
        let index_type = info
            .get("entityType")
            .and_then(Value::as_str)
            .and_then(IndexType::parse)
            .unwrap_or(IndexType::Node);
        self.index_name = name.to_owned();
        self.node_label = label.to_owned();
        self.embedding_node_property = property.to_owned();
        self.index_type = index_type;
        let dimension = info
            .get("options")
            .and_then(|o| o.pointer("/indexConfig/vector.dimensions"))
            .and_then(Value::as_u64)
            .and_then(|d| usize::try_from(d).ok());
        Ok(Some((dimension, index_type)))
    }

    /// Looks for the full-text index by name, else by label and
    /// properties (the text property when `text_node_properties` is
    /// empty); when found, adopts its name and first property and returns
    /// its label. Python's `retrieve_existing_fts_index`.
    pub async fn retrieve_existing_fts_index(
        &mut self,
        text_node_properties: &[String],
    ) -> Result<Option<String>> {
        let Some(keyword_index) = self.keyword_index_name.clone() else {
            return Err(Error::InvalidInput("keyword_index_name is not set.".into()));
        };
        let props: Vec<String> = if text_node_properties.is_empty() {
            vec![self.text_node_property.clone()]
        } else {
            text_node_properties.to_vec()
        };
        let rows = self
            .client
            .query(
                "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, options \
                 WHERE type = 'FULLTEXT' AND (name = $index_name OR (labelsOrTypes = \
                 [$label_or_type] AND properties = $text_properties)) RETURN name, type, \
                 entityType, labelsOrTypes, properties, options",
                &params(json!({
                    "index_name": keyword_index,
                    "label_or_type": self.node_label,
                    "text_properties": props,
                })),
            )
            .await?;
        let Some(info) = sort_by_name(rows, &keyword_index) else { return Ok(None) };
        let (Some(name), Some(property), Some(label)) = (
            info.get("name").and_then(Value::as_str),
            info.get("properties").and_then(|p| p.get(0)).and_then(Value::as_str),
            info.get("labelsOrTypes").and_then(|l| l.get(0)).and_then(Value::as_str),
        ) else {
            return Ok(None);
        };
        self.keyword_index_name = Some(name.to_owned());
        self.text_node_property = property.to_owned();
        Ok(Some(label.to_owned()))
    }

    /// Creates the vector index if it does not exist.
    pub async fn create_new_index(&self) -> Result<()> {
        let query = format!(
            "CREATE VECTOR INDEX $name IF NOT EXISTS FOR (n:{}) ON n.{} OPTIONS {{ indexConfig: \
             {{ `vector.dimensions`: toInteger($dimensions), `vector.similarity_function`: \
             $similarity_fn }} }}",
            quote(&self.node_label),
            quote(&self.embedding_node_property)
        );
        let parameters = params(json!({
            "name": self.index_name,
            "dimensions": self.embedding_dimension,
            "similarity_fn": self.distance_strategy.similarity_function(),
        }));
        self.client
            .query(&query, &parameters)
            .await
            .map_err(|e| index_error("vector index creation failed: ", e))?;
        Ok(())
    }

    /// Creates the full-text index on `text_node_properties` (the text
    /// property when empty) if it does not exist.
    pub async fn create_new_keyword_index(&self, text_node_properties: &[String]) -> Result<()> {
        let Some(name) = &self.keyword_index_name else {
            return Err(Error::InvalidInput("keyword_index_name is not set.".into()));
        };
        let props: Vec<String> = if text_node_properties.is_empty() {
            vec![format!("n.{}", quote(&self.text_node_property))]
        } else {
            text_node_properties.iter().map(|p| format!("n.{}", quote(p))).collect()
        };
        let query = format!(
            "CREATE FULLTEXT INDEX $name IF NOT EXISTS FOR (n:{}) ON EACH [{}]",
            quote(&self.node_label),
            props.join(", ")
        );
        self.client
            .query(&query, &params(json!({"name": name})))
            .await
            .map_err(|e| index_error("fulltext index creation failed ", e))?;
        Ok(())
    }

    /// Stores texts with embeddings computed elsewhere; nodes are merged on
    /// `id` (default: the MD5 of the text). Python's `add_embeddings`.
    pub async fn add_embeddings(
        &self,
        texts: Vec<String>,
        embeddings: Vec<Vec<f32>>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
    ) -> Result<Vec<String>> {
        if self.index_type == IndexType::Relationship {
            return Err(Error::InvalidInput(DATA_INGESTION_NOT_SUPPORTED.into()));
        }
        if embeddings.len() != texts.len() {
            return Err(Error::InvalidInput(format!(
                "got {} embeddings for {} texts",
                embeddings.len(),
                texts.len()
            )));
        }
        let ids = ids.unwrap_or_else(|| texts.iter().map(|t| md5_hex(t)).collect());
        let metadatas =
            metadatas.filter(|m| !m.is_empty()).unwrap_or_else(|| vec![Map::new(); texts.len()]);
        let data: Vec<Value> = texts
            .iter()
            .zip(&metadatas)
            .zip(&embeddings)
            .zip(&ids)
            .map(|(((text, metadata), embedding), id)| {
                json!({"text": text, "metadata": metadata, "embedding": embedding, "id": id})
            })
            .collect();
        if data.is_empty() {
            return Ok(ids);
        }
        self.query(&self.import_query(), params(json!({"data": data}))).await?;
        Ok(ids)
    }

    fn import_query(&self) -> String {
        format!(
            "UNWIND $data AS row {}MERGE (c:{} {{id: row.id}}) WITH c, row CALL \
             db.create.setNodeVectorProperty(c, {}, row.embedding) SET c.{} = row.text SET c += \
             row.metadata }} IN TRANSACTIONS OF 1000 ROWS ",
            self.call_prefix("row"),
            quote(&self.node_label),
            string_literal(&self.embedding_node_property),
            quote(&self.text_node_property)
        )
    }

    /// Embeds `texts` and stores them (see
    /// [`add_embeddings`](Self::add_embeddings)).
    pub async fn add_texts(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
    ) -> Result<Vec<String>> {
        if self.index_type == IndexType::Relationship {
            return Err(Error::InvalidInput(DATA_INGESTION_NOT_SUPPORTED.into()));
        }
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_embeddings(texts, vectors, metadatas, ids).await
    }

    /// The `k` documents closest to `query`, with scores; hybrid search
    /// also matches `query` against the full-text index.
    pub async fn similarity_search_with_score(
        &self,
        query: &str,
        k: usize,
        options: &SearchOptions,
    ) -> Result<Vec<ScoredDocument>> {
        let vector = self.embeddings.embed_query(query).await?;
        self.search(&vector, k, options, Some(query), false).await.map(strip_vectors)
    }

    /// The `k` documents closest to `embedding`, with scores. Python's
    /// `similarity_search_with_score_by_vector` (hybrid search then has no
    /// keyword text).
    pub async fn similarity_search_with_score_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        options: &SearchOptions,
    ) -> Result<Vec<ScoredDocument>> {
        self.search(embedding, k, options, None, false).await.map(strip_vectors)
    }

    /// `k` documents chosen by maximal marginal relevance among the
    /// `fetch_k` closest to `query`, with an optional server-side filter;
    /// scores are the cosine similarity to the query.
    pub async fn max_marginal_relevance_search_with_options(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        options: &SearchOptions,
    ) -> Result<Vec<ScoredDocument>> {
        if !(0.0..=1.0).contains(&lambda) {
            return Err(Error::InvalidInput("lambda must be between 0 and 1".into()));
        }
        let vector = self.embeddings.embed_query(query).await?;
        let hits = self.search(&vector, fetch_k.max(k), options, Some(query), true).await?;
        let candidates = VectorCandidates {
            query_vector: vector,
            hits: hits
                .into_iter()
                .map(|(hit, vector)| ScoredVector {
                    document: hit.document,
                    score: hit.score,
                    vector: vector.unwrap_or_default(),
                })
                .collect(),
        };
        Ok(mmr(candidates, k, lambda))
    }

    /// The search query and its filter parameters, as `get_search_query`.
    fn search_query(
        &self,
        filter: Option<&Value>,
        return_embeddings: bool,
    ) -> Result<(String, Map<String, Value>)> {
        let prefix =
            if self.index_type == IndexType::Relationship { "relationship" } else { "node" };
        let text = quote(&self.text_node_property);
        let embedding = quote(&self.embedding_node_property);
        let default_retrieval = format!(
            "RETURN {prefix}.{text} AS text, score, {prefix} {{.*, {text}: Null, {embedding}: Null {}}} AS metadata",
            if return_embeddings {
                format!(", _embedding_: {prefix}.{embedding} ")
            } else {
                String::new()
            }
        );
        let retrieval = if self.retrieval_query.is_empty() {
            default_retrieval
        } else {
            self.retrieval_query.clone()
        };
        let (query, filter_params) = match self.index_type {
            IndexType::Node => match self.search_type {
                SearchType::Hybrid => {
                    if filter.is_some() {
                        return Err(Error::InvalidInput(
                            "Filters are not supported with hybrid search".into(),
                        ));
                    }
                    let call = if self.version_5_23 { "CALL () { " } else { "CALL { " };
                    (
                        format!(
                            "{call}{NODE_VECTOR_INDEX_QUERY} WITH collect({{node:node, \
                             score:score}}) AS nodes, max(score) AS vector_index_max_score \
                             UNWIND nodes AS n RETURN n.node AS node, (n.score / \
                             vector_index_max_score) AS score UNION {FULL_TEXT_SEARCH_QUERY} WITH \
                             collect({{node:node, score:score}}) AS nodes, max(score) AS \
                             ft_index_max_score UNWIND nodes AS n RETURN n.node AS node, (n.score \
                             / ft_index_max_score) AS score }} WITH node, max(score) AS score \
                             ORDER BY score DESC, elementId(node) LIMIT $top_k"
                        ),
                        Map::new(),
                    )
                }
                SearchType::Vector => match filter {
                    Some(filter) => {
                        let (clause, mut filter_params) = get_metadata_filter(filter, "node")?;
                        let parallel = if self.enterprise {
                            "CYPHER runtime = parallel parallelRuntimeSupport=all "
                        } else {
                            ""
                        };
                        filter_params
                            .insert("embedding_dimension".into(), json!(self.embedding_dimension));
                        let label = quote(&self.node_label);
                        (
                            format!(
                                "{parallel}MATCH (node:{label}) WHERE node.{embedding} IS NOT \
                                 NULL AND size(node.{embedding}) = \
                                 toInteger($embedding_dimension) AND ({clause}) WITH node, \
                                 vector.similarity.cosine(node.{embedding}, $query_vector) AS \
                                 score ORDER BY score DESC, elementId(node) LIMIT $top_k"
                            ),
                            filter_params,
                        )
                    }
                    None => (NODE_VECTOR_INDEX_QUERY.to_owned(), Map::new()),
                },
            },
            IndexType::Relationship => {
                if filter.is_some() {
                    return Err(Error::InvalidInput(
                        "Filters are not supported for relationship indexes".into(),
                    ));
                }
                if self.search_type == SearchType::Hybrid {
                    return Err(Error::InvalidInput(
                        "Hybrid search is not supported for relationship indexes".into(),
                    ));
                }
                (REL_VECTOR_INDEX_QUERY.to_owned(), Map::new())
            }
        };
        Ok((format!("{query} {retrieval}"), filter_params))
    }

    pub(crate) async fn search(
        &self,
        embedding: &[f32],
        k: usize,
        options: &SearchOptions,
        query: Option<&str>,
        return_embeddings: bool,
    ) -> Result<Vec<(ScoredDocument, Option<Vec<f32>>)>> {
        let filter =
            options.filter.as_ref().filter(|f| f.as_object().is_none_or(|m| !m.is_empty()));
        if filter.is_some() && !self.metadata_filter {
            return Err(Error::Config(
                "Metadata filtering is only supported in Neo4j version 5.18 or greater".into(),
            ));
        }
        if k == 0 {
            return Ok(Vec::new());
        }
        let (read_query, filter_params) = self.search_query(filter, return_embeddings)?;
        let mut parameters = params(json!({
            "vector_index_name": self.index_name,
            "top_k": k,
            "query_vector": embedding,
            "fulltext_index_name": self.keyword_index_name,
            "query_text": query.map(remove_lucene_chars).unwrap_or_default(),
            "effective_search_ratio": options.effective_search_ratio.max(1),
        }));
        parameters.extend(options.params.clone());
        parameters.extend(filter_params);
        let rows = self.query(&read_query, parameters).await?;
        if rows.iter().any(|row| row.get("text").is_none_or(Value::is_null)) {
            return Err(Error::InvalidInput(if self.retrieval_query.is_empty() {
                format!(
                    "Make sure that none of the `{}` properties on nodes with label `{}` are \
                     missing or empty",
                    self.text_node_property, self.node_label
                )
            } else {
                "Inspect the `retrieval_query` and ensure it doesn't return None for the `text` \
                 column"
                    .into()
            }));
        }
        let mut hits = Vec::with_capacity(rows.len());
        for row in rows {
            let text = match row.get("text") {
                Some(Value::Object(map)) => dict_to_yaml_str(map, 0),
                Some(Value::String(text)) => text.clone(),
                Some(other) => py_str(other),
                None => String::new(),
            };
            let mut metadata: Map<String, Value> = row
                .get("metadata")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            let vector = if return_embeddings {
                let raw = metadata.remove("_embedding_").ok_or_else(|| {
                    Error::InvalidInput(if self.retrieval_query.is_empty() {
                        format!(
                            "Make sure that none of the `{}` properties on nodes with label `{}` \
                             are missing or empty",
                            self.embedding_node_property, self.node_label
                        )
                    } else {
                        "Inspect the `retrieval_query` and ensure it doesn't return None for the \
                         `_embedding_` metadata column"
                            .into()
                    })
                })?;
                Some(
                    raw.as_array()
                        .into_iter()
                        .flatten()
                        .map(|v| v.as_f64().unwrap_or_default() as f32)
                        .collect(),
                )
            } else {
                None
            };
            let mut document = Document::new(text);
            if let Some(Value::String(id)) = metadata.get("id") {
                document.id = Some(id.clone());
            }
            document.metadata = metadata;
            let score = row.get("score").and_then(Value::as_f64).unwrap_or_default() as f32;
            hits.push((ScoredDocument { document, score }, vector));
        }
        Ok(hits)
    }
}

fn strip_vectors(hits: Vec<(ScoredDocument, Option<Vec<f32>>)>) -> Vec<ScoredDocument> {
    hits.into_iter().map(|(hit, _)| hit).collect()
}

fn mmr(candidates: VectorCandidates, k: usize, lambda: f32) -> Vec<ScoredDocument> {
    use langchain_core::vectorstores::{cosine_similarity, maximal_marginal_relevance};
    let VectorCandidates { query_vector, hits } = candidates;
    let vectors: Vec<&[f32]> = hits.iter().map(|hit| hit.vector.as_slice()).collect();
    let picked = maximal_marginal_relevance(&query_vector, &vectors, k, lambda);
    let mut slots: Vec<Option<ScoredVector>> = hits.into_iter().map(Some).collect();
    picked
        .into_iter()
        .filter_map(|index| slots.get_mut(index).and_then(Option::take))
        .map(|hit| ScoredDocument {
            score: cosine_similarity(&query_vector, &hit.vector),
            document: hit.document,
        })
        .collect()
}

fn missing_index() -> Error {
    Error::InvalidInput(
        "The specified vector index name does not exist. Make sure to check if you spelled it \
         correctly"
            .into(),
    )
}

/// The dimension to check: the requested one must match the index.
fn check_requested(requested: Option<usize>, existing: Option<usize>) -> Result<Option<usize>> {
    match requested {
        Some(requested) if existing != Some(requested) => Err(Error::InvalidInput(format!(
            "The provided embedding function and vector index dimensions do not match.\n\
             Embedding function dimension: {requested}\nVector index dimension: {}",
            existing.map_or_else(|| "None".to_owned(), |d| d.to_string())
        ))),
        Some(requested) => Ok(Some(requested)),
        None => Ok(existing),
    }
}

fn index_error(prefix: &str, error: Error) -> Error {
    match (&error, error_code(&error)) {
        (Error::Provider { message, .. }, Some(code)) if code.starts_with("Neo.ClientError") => {
            Error::InvalidInput(format!("Neo4j {prefix}{message}"))
        }
        _ => error,
    }
}

/// The row named `name` first, as `_sort_by_index_name`.
fn sort_by_name(mut rows: Vec<Map<String, Value>>, name: &str) -> Option<Map<String, Value>> {
    rows.sort_by_key(|row| row.get("name").and_then(Value::as_str) != Some(name));
    rows.into_iter().next()
}

#[async_trait]
impl VectorStore for Neo4jVector {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        let ids = documents
            .iter()
            .map(|d| d.id.clone().unwrap_or_else(|| md5_hex(&d.page_content)))
            .collect();
        let metadatas = documents.iter().map(|d| d.metadata.clone()).collect();
        let texts = documents.into_iter().map(|d| d.page_content).collect();
        self.add_texts(texts, Some(metadatas), Some(ids)).await
    }

    /// Deletes the nodes with these ids (and their relationships).
    async fn delete(&self, ids: &[String]) -> Result<()> {
        if self.index_type == IndexType::Relationship {
            return Err(Error::InvalidInput(DATA_INGESTION_NOT_SUPPORTED.into()));
        }
        if ids.is_empty() {
            return Ok(());
        }
        let query =
            format!("MATCH (n:{}) WHERE n.id IN $ids DETACH DELETE n", quote(&self.node_label));
        self.query(&query, params(json!({"ids": ids}))).await?;
        Ok(())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let fetch = if filter.is_some() { k.saturating_mul(4) } else { k };
        let mut hits =
            self.similarity_search_with_score(query, fetch, &SearchOptions::default()).await?;
        if let Some(keep) = filter {
            hits.retain(|hit| keep(&hit.document));
        }
        hits.truncate(k);
        Ok(hits)
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let vector = self.embeddings.embed_query(query).await?;
        let fetch = if filter.is_some() { k.saturating_mul(4) } else { k };
        let mut hits: Vec<ScoredVector> = self
            .search(&vector, fetch, &SearchOptions::default(), Some(query), true)
            .await?
            .into_iter()
            .map(|(hit, v)| ScoredVector {
                document: hit.document,
                score: hit.score,
                vector: v.unwrap_or_default(),
            })
            .filter(|hit| filter.is_none_or(|keep| keep(&hit.document)))
            .collect();
        hits.truncate(k);
        Ok(VectorCandidates { query_vector: vector, hits })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_match_python() {
        assert_eq!(remove_lucene_chars("a+b (c) \"d\"?"), "a b  c   d");
        let map = json!({"a": 1, "b": {"c": "x"}, "d": ["e", 2]});
        assert_eq!(
            dict_to_yaml_str(map.as_object().unwrap_or(&Map::new()), 0),
            "a: 1\nb:\n  c: x\nd:\n- e\n- 2\n"
        );
        assert_eq!(
            text_node_props_retrieval_query(&["title".into(), "body".into()], "embedding"),
            "RETURN reduce(str='', k IN ['title', 'body'] | str + '\\n' + k + ': ' + \
             coalesce(node[k], '')) AS text, node {.*, `embedding`: Null, `title`: Null, \
             `body`: Null} AS metadata, score"
        );
        assert!(check_requested(Some(3), Some(4)).is_err());
        assert_eq!(check_requested(None, Some(4)).ok(), Some(Some(4)));
    }
}
