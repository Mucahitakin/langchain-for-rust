//! Azure Cosmos DB for NoSQL vector search, langchain-azure-cosmosdb's
//! `AzureCosmosDBNoSqlVectorSearch`: vector, full text and hybrid (RRF)
//! search with the queries Python builds, over the Cosmos DB REST API.
//!
//! [`CosmosClient`] stands in for `azure.cosmos.CosmosClient` in gateway
//! mode: requests are signed with the account key (or carry Entra ID
//! tokens), session tokens are kept when the account's default consistency
//! is `Session`, and cross-partition queries run the SDK's pipeline: the
//! query plan from the gateway, the partition key ranges, one query per
//! range, then the non-streaming `ORDER BY` merge (vector search), the
//! hybrid search aggregator (global full text statistics and reciprocal
//! rank fusion) or the streaming merge, with `OFFSET`, `TOP` and `LIMIT`.
//!
//! Scores are what Cosmos DB returns as `VectorScore`: a similarity for
//! cosine and dot product (higher is closer), a distance for Euclidean.
//!
//! Differences from Python: queries with aggregates or `DISTINCT` across
//! partitions are refused (the store never builds them); a partition split
//! during a query (HTTP 410, sub-status 1002) is repaired as the SDK does
//! (replacement producers over the refreshed ranges); session tokens go
//! with queries, query plans and transactional batches (the range of a
//! partition key found by its V2 effective partition key; V1 hash
//! containers send none, and merged parent tokens keep the newer one
//! instead of merging region by region); a panicking request-charge callback is logged like a raising one.

mod client;
mod pipeline;
mod session_token;

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, maximal_marginal_relevance};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use serde_json::{Map, Value, json};

pub use client::{
    CosmosClient, CosmosCredential, CosmosDBRequestCharge, CosmosDBRequestChargeCallback,
};
use client::{RequestChargeAccumulator, quote};

/// `_COSMOS_SQL_RESERVED_KEYWORDS`.
const RESERVED: &[&str] = &[
    "AND", "ANY", "ARRAY", "AS", "ASC", "BETWEEN", "BY", "CASE", "CAST", "COALESCE", "CROSS",
    "DESC", "DISTINCT", "ELSE", "END", "EXISTS", "FALSE", "FROM", "GROUP", "HAVING", "IN", "INTO",
    "IS", "JOIN", "LEFT", "LIKE", "LIMIT", "NOT", "NULL", "OFFSET", "ON", "OR", "ORDER", "RIGHT",
    "SELECT", "SET", "THEN", "TOP", "TRUE", "UNDEF", "UNION", "UPDATE", "VALUE", "VALUES", "WHEN",
    "WHERE", "WITH",
];

/// `_validate_sql_identifier`.
pub fn validate_sql_identifier(name: &str, field_label: &str) -> Result<()> {
    let mut chars = name.chars();
    let valid = chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "'{name}' is not a valid CosmosDB NoSQL identifier for '{field_label}'. Identifiers \
             must start with a letter or underscore and contain only letters, digits, and \
             underscores."
        )));
    }
    if RESERVED.contains(&name.to_uppercase().as_str()) {
        return Err(Error::InvalidInput(format!(
            "'{name}' is a reserved CosmosDB NoSQL keyword and cannot be used as '{field_label}'."
        )));
    }
    Ok(())
}

/// `search_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CosmosSearchType {
    /// `vector` (the default).
    #[default]
    Vector,
    /// `vector_score_threshold`.
    VectorScoreThreshold,
    /// `full_text_search`.
    FullTextSearch,
    /// `full_text_ranking`.
    FullTextRanking,
    /// `hybrid`.
    Hybrid,
    /// `hybrid_score_threshold`.
    HybridScoreThreshold,
}

impl CosmosSearchType {
    /// Parses Python's name, with its error for others.
    pub fn parse(name: &str) -> Result<Self> {
        Ok(match name {
            "vector" => Self::Vector,
            "vector_score_threshold" => Self::VectorScoreThreshold,
            "full_text_search" => Self::FullTextSearch,
            "full_text_ranking" => Self::FullTextRanking,
            "hybrid" => Self::Hybrid,
            "hybrid_score_threshold" => Self::HybridScoreThreshold,
            other => {
                return Err(Error::InvalidInput(format!(
                    "Invalid search_type '{other}'. Valid options are: {{'vector', \
                     'vector_score_threshold', 'full_text_search', 'full_text_ranking', 'hybrid', \
                     'hybrid_score_threshold'}}"
                )));
            }
        })
    }

    fn is_vector(self) -> bool {
        matches!(self, Self::Vector | Self::VectorScoreThreshold)
    }

    fn is_hybrid(self) -> bool {
        matches!(self, Self::Hybrid | Self::HybridScoreThreshold)
    }

    fn has_score(self) -> bool {
        self.is_vector() || self.is_hybrid()
    }
}

/// One `full_text_rank_filter` entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FullTextRankFilter {
    /// `search_field`.
    pub search_field: String,
    /// `search_text`, split on whitespace into terms.
    pub search_text: String,
}

/// The keyword arguments of `similarity_search_with_score`.
#[derive(Debug, Clone, PartialEq)]
pub struct CosmosSearchOptions {
    /// `k` (4).
    pub k: usize,
    /// `with_embedding`.
    pub with_embedding: bool,
    /// `search_type` (`vector`); `None` uses the store's.
    pub search_type: Option<CosmosSearchType>,
    /// `offset_limit`, such as `OFFSET 0 LIMIT 10` (replaces `TOP`).
    pub offset_limit: Option<String>,
    /// `projection_mapping`: field to alias, in order.
    pub projection_mapping: Option<Vec<(String, String)>>,
    /// `full_text_rank_filter`.
    pub full_text_rank_filter: Option<Vec<FullTextRankFilter>>,
    /// `where`: a trusted SQL condition.
    pub where_clause: Option<String>,
    /// `weights` of the RRF components.
    pub weights: Option<Vec<f64>>,
    /// `threshold` (0.5); 0 or `None` also means 0.5.
    pub threshold: Option<f64>,
}

impl Default for CosmosSearchOptions {
    fn default() -> Self {
        Self {
            k: 4,
            with_embedding: false,
            search_type: Some(CosmosSearchType::Vector),
            offset_limit: None,
            projection_mapping: None,
            full_text_rank_filter: None,
            where_clause: None,
            weights: None,
            threshold: Some(0.5),
        }
    }
}

/// The arguments of `AzureCosmosDBNoSqlVectorSearch(...)`.
#[derive(Clone)]
pub struct CosmosNoSqlConfig {
    /// `vector_embedding_policy`.
    pub vector_embedding_policy: Value,
    /// `indexing_policy`.
    pub indexing_policy: Value,
    /// `cosmos_container_properties`: `partition_key` (a path such as
    /// `"/id"` or a `{"paths": [...]}` definition), `default_ttl`,
    /// `offer_throughput`, `unique_key_policy`,
    /// `conflict_resolution_policy`, `analytical_storage_ttl`,
    /// `computed_properties`.
    pub cosmos_container_properties: Map<String, Value>,
    /// `cosmos_database_properties`: `offer_throughput`.
    pub cosmos_database_properties: Map<String, Value>,
    /// `full_text_policy`.
    pub full_text_policy: Option<Value>,
    /// `vector_search_fields["text_field"]`.
    pub text_field: String,
    /// `vector_search_fields["embedding_field"]`.
    pub embedding_field: String,
    /// `database_name` (`vectorSearchDB`).
    pub database_name: String,
    /// `container_name` (`vectorSearchContainer`).
    pub container_name: String,
    /// `search_type` (`vector`).
    pub search_type: CosmosSearchType,
    /// `metadata_key` (`metadata`).
    pub metadata_key: String,
    /// `create_container` (true): checks the policies.
    pub create_container: bool,
    /// `full_text_search_enabled` (false).
    pub full_text_search_enabled: bool,
    /// `table_alias` (`c`).
    pub table_alias: String,
    /// `request_charge_callback`.
    pub request_charge_callback: Option<CosmosDBRequestChargeCallback>,
}

impl std::fmt::Debug for CosmosNoSqlConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CosmosNoSqlConfig")
            .field("database_name", &self.database_name)
            .field("container_name", &self.container_name)
            .finish_non_exhaustive()
    }
}

impl CosmosNoSqlConfig {
    /// The policies, the partition key and the text and embedding fields;
    /// the rest as Python's defaults.
    pub fn new(
        vector_embedding_policy: Value,
        indexing_policy: Value,
        partition_key: Value,
        text_field: impl Into<String>,
        embedding_field: impl Into<String>,
    ) -> Self {
        let mut container = Map::new();
        container.insert("partition_key".into(), partition_key);
        Self {
            vector_embedding_policy,
            indexing_policy,
            cosmos_container_properties: container,
            cosmos_database_properties: Map::new(),
            full_text_policy: None,
            text_field: text_field.into(),
            embedding_field: embedding_field.into(),
            database_name: "vectorSearchDB".into(),
            container_name: "vectorSearchContainer".into(),
            search_type: CosmosSearchType::Vector,
            metadata_key: "metadata".into(),
            create_container: true,
            full_text_search_enabled: false,
            table_alias: "c".into(),
            request_charge_callback: None,
        }
    }
}

fn is_empty(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::Array(a)) => a.is_empty(),
        Some(Value::Object(o)) => o.is_empty(),
        Some(Value::String(s)) => s.is_empty(),
        Some(_) => false,
    }
}

/// `PartitionKey(path)` as the service expects it.
fn partition_key_definition(pk: &Value) -> Value {
    match pk {
        Value::String(path) => json!({"paths": [path], "kind": "Hash", "version": 2}),
        Value::Object(map) if !map.contains_key("paths") && map.contains_key("path") => {
            let mut map = map.clone();
            if let Some(path) = map.remove("path") {
                let paths = if path.is_array() { path } else { json!([path]) };
                map.insert("paths".into(), paths);
            }
            Value::Object(map)
        }
        other => other.clone(),
    }
}

/// `extract_partition_key_paths`.
pub fn extract_partition_key_paths(pk: &Value) -> Result<Vec<String>> {
    let path = match pk {
        Value::Object(map) => {
            match map.get("paths").filter(|p| !is_empty(Some(p))).or_else(|| map.get("path")) {
                Some(path) if !path.is_null() => path.clone(),
                _ => {
                    return Err(Error::InvalidInput(
                        "Partition key dict must contain a 'paths' or 'path' key.".into(),
                    ));
                }
            }
        }
        Value::String(_) => pk.clone(),
        _ => {
            return Err(Error::InvalidInput(
                "partition_key must be an azure.cosmos.PartitionKey instance, a dict, or a path \
                 string."
                    .into(),
            ));
        }
    };
    let paths: Vec<String> = match path {
        Value::String(p) => vec![p],
        Value::Array(items) => {
            items.iter().map(|p| p.as_str().unwrap_or_default().to_owned()).collect()
        }
        _ => return Err(Error::InvalidInput("Unsupported partition key path type.".into())),
    };
    if paths.len() != 1 {
        return Err(Error::InvalidInput(format!(
            "Hierarchical partition keys (multiple paths) are not supported by the transactional \
             batch insertion path; got paths=[{}].",
            paths.iter().map(|p| format!("'{p}'")).collect::<Vec<_>>().join(", ")
        )));
    }
    Ok(paths)
}

/// `extract_partition_key_value`.
pub fn extract_partition_key_value(
    item: &Map<String, Value>,
    pk_paths: &[String],
) -> Result<Value> {
    let first = pk_paths.first().map(String::as_str).unwrap_or_default();
    let parts: Vec<&str> = first.split('/').filter(|p| !p.is_empty()).collect();
    let keys =
        || format!("[{}]", item.keys().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(", "));
    let mut value = Value::Object(item.clone());
    for part in &parts {
        value = match value {
            Value::Object(mut map) => match map.remove(*part) {
                Some(v) => v,
                None => {
                    return Err(Error::InvalidInput(format!(
                        "Partition key path '/{}' not found in document. Missing key '{part}'. \
                         Document keys: {}",
                        parts.join("/"),
                        keys()
                    )));
                }
            },
            _ => {
                return Err(Error::InvalidInput(format!(
                    "Partition key path '/{}' encountered a non-object value at '{part}'. \
                     Document keys: {}",
                    parts.join("/"),
                    keys()
                )));
            }
        };
    }
    Ok(value)
}

/// `AzureCosmosDBNoSqlVectorSearch`.
pub struct AzureCosmosDBNoSqlVectorSearch {
    client: CosmosClient,
    embedding: Arc<dyn Embeddings>,
    config: CosmosNoSqlConfig,
    container_link: String,
    container_properties: Value,
}

impl std::fmt::Debug for AzureCosmosDBNoSqlVectorSearch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AzureCosmosDBNoSqlVectorSearch")
            .field("container", &self.container_link)
            .finish_non_exhaustive()
    }
}

impl AzureCosmosDBNoSqlVectorSearch {
    /// The constructor: checks the policies (with `create_container`) and
    /// the identifiers, then creates the database and the container where
    /// missing.
    pub async fn new(
        client: CosmosClient,
        embedding: Arc<dyn Embeddings>,
        config: CosmosNoSqlConfig,
    ) -> Result<Self> {
        let invalid = |m: &str| Err(Error::InvalidInput(m.into()));
        if config.create_container {
            if is_empty(config.indexing_policy.get("vectorIndexes")) {
                return invalid("vectorIndexes cannot be null or empty in the indexing_policy.");
            }
            if is_empty(config.vector_embedding_policy.get("vectorEmbeddings")) {
                return invalid(
                    "vectorEmbeddings cannot be null or empty in the vector_embedding_policy.",
                );
            }
            if is_empty(config.cosmos_container_properties.get("partition_key")) {
                return invalid("partition_key cannot be null or empty for a container.");
            }
            if config.full_text_search_enabled {
                if is_empty(config.indexing_policy.get("fullTextIndexes")) {
                    return invalid(
                        "fullTextIndexes cannot be null or empty in the indexing_policy if full \
                         text search is enabled.",
                    );
                }
                if is_empty(config.full_text_policy.as_ref().and_then(|p| p.get("fullTextPaths"))) {
                    return invalid(
                        "fullTextPaths cannot be null or empty in the full_text_policy if full \
                         text search is enabled.",
                    );
                }
            }
        }
        validate_sql_identifier(&config.metadata_key, "metadata_key")?;
        validate_sql_identifier(&config.table_alias, "table_alias")?;
        validate_sql_identifier(&config.text_field, "vector_search_fields['text_field']")?;
        validate_sql_identifier(
            &config.embedding_field,
            "vector_search_fields['embedding_field']",
        )?;

        client
            .create_database_if_not_exists(
                &config.database_name,
                &config.cosmos_database_properties,
            )
            .await?;
        let props = &config.cosmos_container_properties;
        let mut body = Map::new();
        body.insert("id".into(), json!(config.container_name));
        body.insert(
            "partitionKey".into(),
            partition_key_definition(props.get("partition_key").unwrap_or(&Value::Null)),
        );
        body.insert("indexingPolicy".into(), config.indexing_policy.clone());
        for (key, field) in [
            ("default_ttl", "defaultTtl"),
            ("unique_key_policy", "uniqueKeyPolicy"),
            ("conflict_resolution_policy", "conflictResolutionPolicy"),
            ("analytical_storage_ttl", "analyticalStorageTtl"),
            ("computed_properties", "computedProperties"),
        ] {
            if let Some(value) = props.get(key).filter(|v| !v.is_null()) {
                body.insert(field.into(), value.clone());
            }
        }
        if !config.vector_embedding_policy.is_null() {
            body.insert("vectorEmbeddingPolicy".into(), config.vector_embedding_policy.clone());
        }
        if let Some(policy) = config.full_text_policy.as_ref().filter(|p| !p.is_null()) {
            body.insert("fullTextPolicy".into(), policy.clone());
        }
        let container_properties = client
            .create_container_if_not_exists(
                &config.database_name,
                &config.container_name,
                Value::Object(body),
                props.get("offer_throughput"),
            )
            .await?;
        let container_link = format!(
            "/dbs/{}/colls/{}",
            quote(&config.database_name, ""),
            quote(&config.container_name, "")
        );
        Ok(Self { client, embedding, config, container_link, container_properties })
    }

    /// `from_texts`.
    pub async fn from_texts(
        texts: Vec<String>,
        embedding: Arc<dyn Embeddings>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
        client: CosmosClient,
        config: CosmosNoSqlConfig,
    ) -> Result<Self> {
        let store = Self::new(client, embedding, config).await?;
        store.add_texts(texts, metadatas, ids).await?;
        Ok(store)
    }

    /// `from_connection_string_and_key`: the first argument is the account
    /// URL, as `CosmosClient(url, key)` reads it.
    #[allow(clippy::too_many_arguments)]
    pub async fn from_connection_string_and_key(
        url: &str,
        key: langchain_core::SecretString,
        texts: Vec<String>,
        embedding: Arc<dyn Embeddings>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
        config: CosmosNoSqlConfig,
    ) -> Result<Self> {
        let client = CosmosClient::new(url, CosmosCredential::Key(key)).await?;
        Self::from_texts(texts, embedding, metadatas, ids, client, config).await
    }

    /// The container's properties as the service returned them.
    pub fn container_properties(&self) -> &Value {
        &self.container_properties
    }

    /// `embeddings`.
    pub fn embeddings(&self) -> &Arc<dyn Embeddings> {
        &self.embedding
    }

    /// `add_texts`: new `uuid4` ids where none are given.
    pub async fn add_texts(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
        ids: Option<Vec<String>>,
    ) -> Result<Vec<String>> {
        let metadatas = metadatas.unwrap_or_else(|| texts.iter().map(|_| Map::new()).collect());
        let ids = ids.unwrap_or_else(|| texts.iter().map(|_| super::common::fresh_id()).collect());
        self.insert_texts(texts, metadatas, ids).await
    }

    /// `_insert_texts`: transactional batches of 100 per partition key
    /// value.
    async fn insert_texts(
        &self,
        texts: Vec<String>,
        metadatas: Vec<Map<String, Value>>,
        ids: Vec<String>,
    ) -> Result<Vec<String>> {
        if texts.is_empty() {
            return Err(Error::InvalidInput("Texts can not be null or empty".into()));
        }
        let embeddings = self.embedding.embed_documents(&texts).await?;
        let items: Vec<Map<String, Value>> = ids
            .iter()
            .zip(&texts)
            .zip(&metadatas)
            .zip(&embeddings)
            .map(|(((id, text), metadata), embedding)| {
                let mut item = Map::new();
                item.insert("id".into(), json!(id));
                item.insert(self.config.text_field.clone(), json!(text));
                item.insert(
                    self.config.embedding_field.clone(),
                    Value::Array(embedding.iter().map(|x| decimal(*x)).collect()),
                );
                item.insert(self.config.metadata_key.clone(), Value::Object(metadata.clone()));
                item
            })
            .collect();
        let pk = self
            .config
            .cosmos_container_properties
            .get("partition_key")
            .cloned()
            .unwrap_or(Value::Null);
        let pk_paths = extract_partition_key_paths(&pk)?;
        let mut groups: Vec<(Value, Vec<Value>)> = Vec::new();
        for item in items {
            let value = extract_partition_key_value(&item, &pk_paths)?;
            match groups.iter_mut().find(|(v, _)| *v == value) {
                Some((_, group)) => group.push(Value::Object(item)),
                None => groups.push((value, vec![Value::Object(item)])),
            }
        }
        for (value, group) in &groups {
            for batch in group.chunks(100) {
                self.client
                    .create_batch(
                        &self.container_link,
                        batch,
                        value,
                        self.container_properties.get("partitionKey"),
                    )
                    .await?;
            }
        }
        Ok(ids)
    }

    /// `delete`: one request per id; the partition key values default to
    /// the ids.
    pub async fn delete_ids(
        &self,
        ids: &[String],
        partition_key_values: Option<&[Value]>,
    ) -> Result<bool> {
        if let Some(values) = partition_key_values
            && values.len() != ids.len()
        {
            return Err(Error::InvalidInput(format!(
                "Length of ids ({}) must match length of partition_key_values ({}).",
                ids.len(),
                values.len()
            )));
        }
        for (i, id) in ids.iter().enumerate() {
            let pk = partition_key_values.map_or_else(|| json!(id), |v| v[i].clone());
            self.client.delete_item(&self.container_link, id, &pk).await?;
        }
        Ok(true)
    }

    /// `delete_document_by_id`.
    pub async fn delete_document_by_id(
        &self,
        document_id: &str,
        partition_key_value: Option<Value>,
    ) -> Result<()> {
        let pk = partition_key_value.unwrap_or_else(|| json!(document_id));
        self.client.delete_item(&self.container_link, document_id, &pk).await
    }

    /// `similarity_search_with_score`.
    pub async fn similarity_search_with_options(
        &self,
        query: &str,
        options: &CosmosSearchOptions,
    ) -> Result<Vec<(Document, f64)>> {
        let search_type = options.search_type.unwrap_or(self.config.search_type);
        let threshold = options.threshold.filter(|t| *t != 0.0).unwrap_or(0.5);
        let embeddings = if search_type.has_score() {
            Some(self.embedding.embed_query(query).await?)
        } else {
            None
        };
        let threshold = match search_type {
            CosmosSearchType::VectorScoreThreshold | CosmosSearchType::HybridScoreThreshold => {
                Some(threshold)
            }
            _ => None,
        };
        let with_embedding = search_type.has_score() && options.with_embedding;
        let rank_filter = match search_type {
            CosmosSearchType::Vector
            | CosmosSearchType::VectorScoreThreshold
            | CosmosSearchType::FullTextSearch => None,
            _ => options.full_text_rank_filter.as_deref(),
        };
        let weights = if search_type.is_hybrid() { options.weights.as_deref() } else { None };
        let (sql, parameters) = self.construct_query(
            options.k,
            search_type,
            embeddings.as_deref(),
            rank_filter,
            options.offset_limit.as_deref(),
            options.projection_mapping.as_deref(),
            with_embedding,
            options.where_clause.as_deref(),
            weights,
        )?;
        self.execute_query(
            &sql,
            search_type,
            parameters,
            with_embedding,
            options.projection_mapping.as_deref(),
            threshold,
        )
        .await
    }

    /// `vector_search_with_score` with a query vector (the rank filter and
    /// weights of `options` are ignored, as in Python).
    pub async fn vector_search_with_score(
        &self,
        embedding: &[f32],
        options: &CosmosSearchOptions,
    ) -> Result<Vec<(Document, f64)>> {
        let search_type = options.search_type.unwrap_or(CosmosSearchType::Vector);
        let (sql, parameters) = self.construct_query(
            options.k,
            search_type,
            Some(embedding),
            // Python does not pass these on.
            None,
            options.offset_limit.as_deref(),
            options.projection_mapping.as_deref(),
            options.with_embedding,
            options.where_clause.as_deref(),
            None,
        )?;
        self.execute_query(
            &sql,
            search_type,
            parameters,
            options.with_embedding,
            options.projection_mapping.as_deref(),
            None,
        )
        .await
    }

    /// `max_marginal_relevance_search_by_vector` (`fetch_k` 20, `k` 4):
    /// the picks keep their embedding in the metadata.
    pub async fn max_marginal_relevance_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        options: &CosmosSearchOptions,
    ) -> Result<Vec<Document>> {
        let fetch = CosmosSearchOptions {
            k: fetch_k,
            with_embedding: true,
            search_type: Some(options.search_type.unwrap_or(CosmosSearchType::Vector)),
            ..options.clone()
        };
        let docs = self.vector_search_with_score(embedding, &fetch).await?;
        let mut vectors: Vec<Vec<f32>> = Vec::with_capacity(docs.len());
        for (doc, _) in &docs {
            let Some(values) =
                doc.metadata.get(&self.config.embedding_field).and_then(Value::as_array)
            else {
                return Err(Error::Parse(format!(
                    "missing '{}' in the results",
                    self.config.embedding_field
                )));
            };
            #[allow(clippy::cast_possible_truncation)]
            vectors.push(values.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect());
        }
        Ok(maximal_marginal_relevance(embedding, &vectors, k, lambda_mult)
            .into_iter()
            .map(|i| docs[i].0.clone())
            .collect())
    }

    /// `_construct_query`: the SQL and its parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn construct_query(
        &self,
        k: usize,
        search_type: CosmosSearchType,
        embeddings: Option<&[f32]>,
        full_text_rank_filter: Option<&[FullTextRankFilter]>,
        offset_limit: Option<&str>,
        projection_mapping: Option<&[(String, String)]>,
        with_embedding: bool,
        where_clause: Option<&str>,
        weights: Option<&[f64]>,
    ) -> Result<(String, Vec<Value>)> {
        let projection_mapping = projection_mapping.filter(|p| !p.is_empty());
        let full_text_rank_filter = full_text_rank_filter.filter(|f| !f.is_empty());
        let offset_limit = offset_limit.filter(|o| !o.is_empty());
        let weights = weights.filter(|w| !w.is_empty());
        for (key, alias) in projection_mapping.into_iter().flatten() {
            validate_sql_identifier(key, "projection_mapping key")?;
            validate_sql_identifier(alias, "projection_mapping alias")?;
        }
        for item in full_text_rank_filter.into_iter().flatten() {
            validate_sql_identifier(&item.search_field, "full_text_rank_filter search_field")?;
        }
        let table = &self.config.table_alias;
        let mut query =
            format!("SELECT {}", if offset_limit.is_none() { "TOP @limit " } else { "" });
        query += &self.generate_projection_fields(
            projection_mapping,
            search_type,
            full_text_rank_filter,
            with_embedding,
        );
        query += &format!(" FROM {table}");
        if let Some(condition) = where_clause.filter(|w| !w.is_empty()) {
            query += &format!(" WHERE {condition}");
        }
        let score = |item: &FullTextRankFilter| {
            let terms: Vec<String> = item
                .search_text
                .split_whitespace()
                .enumerate()
                .map(|(i, _)| format!("@{}_term_{i}", item.search_field))
                .collect();
            format!("FullTextScore({table}[@{}], {})", item.search_field, terms.join(", "))
        };
        match search_type {
            CosmosSearchType::FullTextRanking => {
                let Some(filter) = full_text_rank_filter else {
                    return Err(Error::InvalidInput(
                        "full_text_rank_filter required for full_text_ranking.".into(),
                    ));
                };
                if filter.len() == 1 {
                    query += &format!(" ORDER BY RANK {}", score(&filter[0]));
                } else {
                    let components: Vec<String> = filter.iter().map(score).collect();
                    query += &format!(" ORDER BY RANK RRF({})", components.join(", "));
                }
            }
            CosmosSearchType::Vector | CosmosSearchType::VectorScoreThreshold => {
                query += &format!(" ORDER BY VectorDistance({table}[@embeddingKey], @embeddings)");
            }
            CosmosSearchType::Hybrid | CosmosSearchType::HybridScoreThreshold => {
                let Some(filter) = full_text_rank_filter else {
                    return Err(Error::InvalidInput(
                        "full_text_rank_filter required for hybrid search.".into(),
                    ));
                };
                let components: Vec<String> = filter.iter().map(score).collect();
                let num_components = components.len() + 1;
                if let Some(weights) = weights
                    && weights.len() != num_components
                {
                    return Err(Error::InvalidInput(format!(
                        "weights must have {num_components} elements (one per RRF component: {} \
                         FullTextScore + 1 VectorDistance), got {}.",
                        components.len(),
                        weights.len()
                    )));
                }
                query += &format!(
                    " ORDER BY RANK RRF({}, VectorDistance({table}[@embeddingKey], @embeddings)",
                    components.join(", ")
                );
                query += if weights.is_some() { ", @weights)" } else { ")" };
            }
            CosmosSearchType::FullTextSearch => {}
        }
        if let Some(offset_limit) = offset_limit {
            query += &format!(" {offset_limit}");
        }
        let parameters = self.build_parameters(
            k,
            search_type,
            embeddings,
            projection_mapping,
            full_text_rank_filter,
            weights,
        );
        Ok((query, parameters))
    }

    /// `_generate_projection_fields`.
    fn generate_projection_fields(
        &self,
        projection_mapping: Option<&[(String, String)]>,
        search_type: CosmosSearchType,
        full_text_rank_filter: Option<&[FullTextRankFilter]>,
        with_embedding: bool,
    ) -> String {
        let table = &self.config.table_alias;
        let mut projection = if let Some(mapping) = projection_mapping {
            mapping
                .iter()
                .map(|(k, a)| format!("{table}.{k} as {a}"))
                .collect::<Vec<_>>()
                .join(", ")
        } else if let Some(filter) = full_text_rank_filter {
            format!(
                "{table}.id, {}",
                filter
                    .iter()
                    .map(|i| format!("{table}[@{}] as {}", i.search_field, i.search_field))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else {
            format!(
                "{table}.id, {table}[@textKey] as {}, {table}[@metadataKey] as {}",
                self.config.text_field, self.config.metadata_key
            )
        };
        if search_type.has_score() {
            if with_embedding {
                projection +=
                    &format!(", {table}[@embeddingKey] as {}", self.config.embedding_field);
            }
            projection +=
                &format!(", VectorDistance({table}[@embeddingKey], @embeddings) as VectorScore");
        }
        projection
    }

    /// `_build_parameters`.
    fn build_parameters(
        &self,
        k: usize,
        search_type: CosmosSearchType,
        embeddings: Option<&[f32]>,
        projection_mapping: Option<&[(String, String)]>,
        full_text_rank_filter: Option<&[FullTextRankFilter]>,
        weights: Option<&[f64]>,
    ) -> Vec<Value> {
        let mut parameters = vec![json!({"name": "@limit", "value": k})];
        match projection_mapping {
            Some(mapping) => {
                for (key, _) in mapping {
                    parameters.push(json!({"name": format!("@{key}"), "value": key}));
                }
            }
            None => {
                parameters.push(json!({"name": "@textKey", "value": self.config.text_field}));
                parameters.push(json!({"name": "@metadataKey", "value": self.config.metadata_key}));
            }
        }
        if search_type.has_score() {
            parameters.push(json!({"name": "@embeddingKey", "value": self.config.embedding_field}));
            let vector = embeddings
                .map_or(Value::Null, |e| Value::Array(e.iter().map(|x| decimal(*x)).collect()));
            parameters.push(json!({"name": "@embeddings", "value": vector}));
            if let Some(weights) = weights {
                parameters.push(json!({"name": "@weights", "value": weights}));
            }
        }
        for item in full_text_rank_filter.into_iter().flatten() {
            parameters.push(
                json!({"name": format!("@{}", item.search_field), "value": item.search_field}),
            );
            for (i, term) in item.search_text.split_whitespace().enumerate() {
                parameters.push(
                    json!({"name": format!("@{}_term_{i}", item.search_field), "value": term}),
                );
            }
        }
        parameters
    }

    /// `_execute_query`.
    async fn execute_query(
        &self,
        query: &str,
        search_type: CosmosSearchType,
        parameters: Vec<Value>,
        with_embedding: bool,
        projection_mapping: Option<&[(String, String)]>,
        threshold: Option<f64>,
    ) -> Result<Vec<(Document, f64)>> {
        let mut charge = RequestChargeAccumulator::default();
        let items =
            self.client.query_items(&self.container_link, query, parameters, &mut charge).await?;
        let threshold = threshold.unwrap_or(0.0);
        let has_score = search_type.has_score();
        let projection_mapping = projection_mapping.filter(|p| !p.is_empty());
        let mut docs = Vec::with_capacity(items.len());
        for item in items {
            let Value::Object(mut item) = item else { continue };
            let mut metadata = match item.remove(&self.config.metadata_key) {
                None => Map::new(),
                Some(Value::Object(map)) => map,
                Some(_) => {
                    return Err(Error::Parse(format!(
                        "'{}' is not an object",
                        self.config.metadata_key
                    )));
                }
            };
            let score = if has_score {
                item.get("VectorScore").and_then(Value::as_f64).unwrap_or(0.0)
            } else {
                0.0
            };
            if with_embedding && has_score {
                let embedding =
                    item.get(&self.config.embedding_field).cloned().ok_or_else(|| {
                        Error::Parse(format!(
                            "missing '{}' in the results",
                            self.config.embedding_field
                        ))
                    })?;
                metadata.insert(self.config.embedding_field.clone(), embedding);
            }
            if matches!(
                search_type,
                CosmosSearchType::VectorScoreThreshold | CosmosSearchType::HybridScoreThreshold
            ) {
                let distance = self
                    .config
                    .vector_embedding_policy
                    .pointer("/vectorEmbeddings/0/distanceFunction")
                    .and_then(Value::as_str)
                    .unwrap_or("cosine")
                    .to_lowercase();
                if distance == "euclidean" {
                    if score >= threshold {
                        continue;
                    }
                } else if score <= threshold {
                    continue;
                }
            }
            let text_key = projection_mapping
                .and_then(|m| {
                    m.iter().find(|(k, _)| *k == self.config.text_field).map(|(_, a)| a.clone())
                })
                .unwrap_or_else(|| self.config.text_field.clone());
            let text = item
                .get(&text_key)
                .ok_or_else(|| Error::Parse(format!("missing '{text_key}' in the results")))?;
            let text = match text {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            match projection_mapping {
                Some(mapping) => {
                    for (key, alias) in mapping {
                        if *key == self.config.text_field {
                            continue;
                        }
                        let value = item.get(alias).cloned().ok_or_else(|| {
                            Error::Parse(format!("missing '{alias}' in the results"))
                        })?;
                        metadata.insert(alias.clone(), value);
                    }
                }
                None => {
                    metadata.insert("id".into(), item.get("id").cloned().unwrap_or(Value::Null));
                }
            }
            docs.push((Document { id: None, page_content: text, metadata }, score));
        }
        charge.emit(self.config.request_charge_callback.as_ref(), "query");
        Ok(docs)
    }
}

/// An `f32` as the decimal number it prints as.
fn decimal(x: f32) -> Value {
    x.to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

#[async_trait]
impl VectorStore for AzureCosmosDBNoSqlVectorSearch {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let has_ids = documents.iter().any(|d| d.id.is_some());
        let ids = has_ids.then(|| {
            documents.iter().map(|d| d.id.clone().unwrap_or_else(super::common::fresh_id)).collect()
        });
        let (texts, metadatas): (Vec<String>, Vec<Map<String, Value>>) =
            documents.into_iter().map(|d| (d.page_content, d.metadata)).unzip();
        self.add_texts(texts, Some(metadatas), ids).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.delete_ids(ids, None).await.map(|_| ())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let options = CosmosSearchOptions { k, ..CosmosSearchOptions::default() };
        let hits = self.similarity_search_with_options(query, &options).await?;
        Ok(scored(hits, filter))
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let options = CosmosSearchOptions { k, ..CosmosSearchOptions::default() };
        let hits = self.vector_search_with_score(embedding, &options).await?;
        Ok(scored(hits, filter))
    }

    /// `filter` is the `where` condition (trusted SQL over the alias `c`).
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        let where_clause = match filter {
            Value::String(sql) => Some(sql.clone()),
            Value::Null => None,
            _ => return Err(Error::InvalidInput("Cosmos DB filters are SQL conditions".into())),
        };
        let options = CosmosSearchOptions { k, where_clause, ..CosmosSearchOptions::default() };
        Ok(scored(self.similarity_search_with_options(query, &options).await?, None))
    }

    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.embedding.embed_query(query).await?;
        let docs = self
            .max_marginal_relevance_search_by_vector(
                &embedding,
                k,
                fetch_k,
                lambda,
                &CosmosSearchOptions::default(),
            )
            .await?;
        Ok(docs
            .into_iter()
            .filter(|d| filter.is_none_or(|keep| keep(d)))
            .map(|document| ScoredDocument { document, score: 0.0 })
            .collect())
    }
}

fn scored(hits: Vec<(Document, f64)>, filter: Option<&Filter>) -> Vec<ScoredDocument> {
    #[allow(clippy::cast_possible_truncation)]
    hits.into_iter()
        .filter(|(d, _)| filter.is_none_or(|keep| keep(d)))
        .map(|(document, score)| ScoredDocument { document, score: score as f32 })
        .collect()
}

/// `AzureCosmosDBNoSqlVectorStoreRetriever`: `similarity_search` of the
/// store with `k` and the search type, and the other options from
/// `search_kwargs`.
#[derive(Debug, Clone)]
pub struct AzureCosmosDBNoSqlVectorStoreRetriever {
    vectorstore: Arc<AzureCosmosDBNoSqlVectorSearch>,
    search_type: CosmosSearchType,
    k: usize,
    search_kwargs: CosmosSearchOptions,
}

impl AzureCosmosDBNoSqlVectorStoreRetriever {
    /// The retriever (`k` 5 and `vector` in Python); `search_type` must be
    /// one of the six search types. Of `search_kwargs`, `k` and
    /// `search_type` are ignored, and a missing `threshold` is 0.0 (which
    /// the search turns into 0.5).
    pub fn new(
        vectorstore: Arc<AzureCosmosDBNoSqlVectorSearch>,
        search_type: &str,
        k: usize,
        search_kwargs: CosmosSearchOptions,
    ) -> Result<Self> {
        let search_type = CosmosSearchType::parse(search_type).map_err(|_| {
            Error::InvalidInput(format!(
                "search_type of {search_type} not allowed. Expected search_type to be one of \
                 ['vector', 'vector_score_threshold', 'full_text_search', 'full_text_ranking', \
                 'hybrid', 'hybrid_score_threshold']"
            ))
        })?;
        Ok(Self { vectorstore, search_type, k, search_kwargs })
    }

    /// The store.
    pub fn vectorstore(&self) -> &Arc<AzureCosmosDBNoSqlVectorSearch> {
        &self.vectorstore
    }
}

#[async_trait]
impl langchain_core::retrievers::Retriever for AzureCosmosDBNoSqlVectorStoreRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let options = CosmosSearchOptions {
            k: self.k,
            search_type: Some(self.search_type),
            threshold: Some(self.search_kwargs.threshold.unwrap_or(0.0)),
            ..self.search_kwargs.clone()
        };
        Ok(self
            .vectorstore
            .similarity_search_with_options(query, &options)
            .await?
            .into_iter()
            .map(|(document, _)| document)
            .collect())
    }
}

impl AzureCosmosDBNoSqlVectorSearch {
    /// `as_retriever(search_type="vector", k=5, ..., score_threshold=0.5)`:
    /// `options` gives the search keyword arguments; its `threshold`
    /// defaults to 0.5 here.
    pub fn as_retriever(
        self: Arc<Self>,
        search_type: &str,
        k: usize,
        mut options: CosmosSearchOptions,
    ) -> Result<AzureCosmosDBNoSqlVectorStoreRetriever> {
        options.threshold = Some(options.threshold.unwrap_or(0.5));
        AzureCosmosDBNoSqlVectorStoreRetriever::new(self, search_type, k, options)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn identifiers_and_partition_keys() {
        assert!(validate_sql_identifier("text", "x").is_ok());
        assert!(
            validate_sql_identifier("select", "x").unwrap_err().to_string().contains("reserved")
        );
        assert!(validate_sql_identifier("1a", "x").is_err());
        assert_eq!(extract_partition_key_paths(&json!("/id")).unwrap(), vec!["/id"]);
        assert!(extract_partition_key_paths(&json!({"paths": ["/a", "/b"]})).is_err());
        let item = json!({"id": "1", "m": {"k": "v"}}).as_object().unwrap().clone();
        assert_eq!(extract_partition_key_value(&item, &["/m/k".into()]).unwrap(), json!("v"));
        assert!(
            extract_partition_key_value(&item, &["/x".into()])
                .unwrap_err()
                .to_string()
                .contains("Missing key 'x'")
        );
        assert_eq!(
            partition_key_definition(&json!("/id")),
            json!({"paths": ["/id"], "kind": "Hash", "version": 2})
        );
    }
}
