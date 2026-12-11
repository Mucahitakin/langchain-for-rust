//! langchain-google-community's `VertexFSVectorStore`: a BigQuery table
//! served by a Vertex AI Feature Store online store, over the Vertex AI
//! REST API (`v1`, as `google.cloud.aiplatform_v1` the store uses).
//!
//! Creating the store finds the online store named `online_store_name`
//! (the dataset name by default) or creates an optimized one, then finds or
//! creates the feature view (`view_name`, the table name by default) over
//! `bq://<table>` keyed by the document id, with a vector index on the
//! embedding (tree-AH, dot product distance by default) and the
//! `cron_schedule` sync. Searches go to the online store's public endpoint
//! (`searchNearestEntities` with the full entity); the filter dict is
//! matched on the client, as in Python. Writes go to the BigQuery table
//! ([`BigQueryVectorStore`]); [`VertexFSVectorStore::sync_data`] syncs the
//! feature view and waits until it serves.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use langchain_core::embeddings::Embeddings;
use langchain_core::vectorstores::{Filter, ScoredDocument, maximal_marginal_relevance};
use langchain_core::{Document, Error, Result, VectorStore};
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use serde_json::{Map, Value, json};

use super::bigquery::{BigQueryConfig, BigQueryVectorStore, GoogleCredentials};

/// `DistanceMeasureType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMeasureType {
    /// `SQUARED_L2_DISTANCE`.
    SquaredL2Distance,
    /// `COSINE_DISTANCE`.
    CosineDistance,
    /// `DOT_PRODUCT_DISTANCE`, the default.
    #[default]
    DotProductDistance,
}

impl DistanceMeasureType {
    fn as_str(self) -> &'static str {
        match self {
            Self::SquaredL2Distance => "SQUARED_L2_DISTANCE",
            Self::CosineDistance => "COSINE_DISTANCE",
            Self::DotProductDistance => "DOT_PRODUCT_DISTANCE",
        }
    }
}

/// `algorithm_config`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlgorithmConfig {
    /// `TreeAhConfig(leaf_node_embedding_count)`, the default.
    TreeAh {
        /// `leaf_node_embedding_count`.
        leaf_node_embedding_count: Option<i64>,
    },
    /// `BruteForceConfig()`.
    BruteForce,
}

impl Default for AlgorithmConfig {
    fn default() -> Self {
        Self::TreeAh { leaf_node_embedding_count: None }
    }
}

/// The fields of `VertexFSVectorStore` beyond the BigQuery ones.
#[derive(Debug, Clone, Default)]
pub struct VertexFSConfig {
    /// `online_store_name` (the dataset name).
    pub online_store_name: Option<String>,
    /// `view_name` (the table name).
    pub view_name: Option<String>,
    /// `cron_schedule` of the feature view sync.
    pub cron_schedule: Option<String>,
    /// `algorithm_config` (tree-AH).
    pub algorithm_config: Option<AlgorithmConfig>,
    /// `filter_columns` of the index.
    pub filter_columns: Option<Vec<String>>,
    /// `crowding_column` of the index.
    pub crowding_column: Option<String>,
    /// `distance_measure_type` (dot product).
    pub distance_measure_type: Option<DistanceMeasureType>,
    /// `enable_private_service_connect`.
    pub enable_private_service_connect: bool,
    /// `project_allowlist` of the private service connect.
    pub project_allowlist: Vec<String>,
}

/// The query options of `_search_embedding`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NeighborQueryOptions {
    /// `string_filters`, as the API takes them.
    pub string_filters: Option<Vec<Value>>,
    /// `numeric_filters`, as the API takes them.
    pub numeric_filters: Option<Vec<Value>>,
    /// `per_crowding_attribute_neighbor_count`.
    pub per_crowding_attribute_neighbor_count: Option<i64>,
    /// `approximate_neighbor_candidates`.
    pub approximate_neighbor_candidates: Option<i64>,
    /// `leaf_nodes_search_fraction`.
    pub leaf_nodes_search_fraction: Option<f64>,
}

/// One hit: the document (its id the entity id), the distance and the
/// embedding.
pub type VertexFSHit = (Document, f64, Vec<f32>);

/// `VertexFSVectorStore`.
pub struct VertexFSVectorStore {
    bq: Arc<BigQueryVectorStore>,
    config: VertexFSConfig,
    online_store_name: String,
    view_name: String,
    admin: HttpClient,
    search: HttpClient,
    poll_interval: Duration,
}

impl std::fmt::Debug for VertexFSVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VertexFSVectorStore")
            .field("online_store_name", &self.online_store_name)
            .field("view_name", &self.view_name)
            .finish_non_exhaustive()
    }
}

/// `cast_proto_type`: `int*` values become integers, `double*` floats and
/// `bool*` booleans (Python's `bool()`: any non-empty string is true).
fn cast_proto_type(column: &str, value: &Value) -> Value {
    if column.starts_with("int") {
        match value {
            Value::String(s) => s.parse::<i64>().map(Value::from).unwrap_or_else(|_| value.clone()),
            other => other.clone(),
        }
    } else if column.starts_with("double") {
        match value {
            Value::String(s) => s.parse::<f64>().map(Value::from).unwrap_or_else(|_| value.clone()),
            other => other.as_f64().map(Value::from).unwrap_or_else(|| other.clone()),
        }
    } else if column.starts_with("bool") {
        Value::Bool(match value {
            Value::Bool(b) => *b,
            Value::String(s) => !s.is_empty(),
            Value::Null => false,
            Value::Number(n) => n.as_f64() != Some(0.0),
            _ => true,
        })
    } else {
        value.clone()
    }
}

/// `doc_match_filter`: every filter value equals the field's; fields the
/// document lacks match.
fn doc_match_filter(document: &Map<String, Value>, filter: Option<&Map<String, Value>>) -> bool {
    filter.is_none_or(|f| f.iter().all(|(k, v)| document.get(k).unwrap_or(v) == v))
}

impl VertexFSVectorStore {
    /// `VertexFSVectorStore(...)` over the store's table, with application
    /// default credentials.
    pub async fn new(bq: Arc<BigQueryVectorStore>, config: VertexFSConfig) -> Result<Self> {
        let token: Arc<dyn TokenSource> = Arc::new(GoogleCredentials::application_default()?);
        let location = bq.config().location.clone();
        let admin = HttpConfig::new(format!("https://{location}-aiplatform.googleapis.com"));
        Self::with_http(bq, config, admin, None, token, Duration::from_secs(30)).await
    }

    /// The store with another Admin endpoint, search endpoint (the online
    /// store's public endpoint by default), credentials and polling
    /// interval (30 seconds in Python).
    pub async fn with_http(
        bq: Arc<BigQueryVectorStore>,
        config: VertexFSConfig,
        admin: HttpConfig,
        search: Option<HttpConfig>,
        token: Arc<dyn TokenSource>,
        poll_interval: Duration,
    ) -> Result<Self> {
        let base = bq.config();
        let online_store_name =
            config.online_store_name.clone().unwrap_or_else(|| base.dataset_name.clone());
        let view_name = config.view_name.clone().unwrap_or_else(|| base.table_name.clone());
        let admin = HttpClient::new("vertex-fs", admin)?.with_token_source(
            "authorization",
            "Bearer ",
            token.clone(),
        );
        let mut store = Self {
            bq,
            config,
            online_store_name,
            view_name,
            search: admin.clone(),
            admin,
            poll_interval,
        };
        let online_store = store.create_online_store().await?;
        let search = match search {
            Some(search) => search,
            None => {
                let domain = online_store
                    .pointer("/dedicatedServingEndpoint/publicEndpointDomainName")
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                HttpConfig::new(format!("https://{domain}"))
            }
        };
        store.search = HttpClient::new("vertex-fs", search)?.with_token_source(
            "authorization",
            "Bearer ",
            token,
        );
        store.get_feature_view().await?;
        tracing::info!(
            "VertexFSVectorStore initialized with Feature Store Vector Search. Optional batch \
             serving available via .to_bq_vector_store() method."
        );
        Ok(store)
    }

    /// `to_bq_vector_store(**kwargs)`: a new `BigQueryVectorStore` of the
    /// base fields (`BaseBigQueryVectorStore.model_fields`: the table, its
    /// columns, `temp_dataset_name`, `embedding_dimension`, `extra_fields`)
    /// and the embedding, with `overrides` applied as the keyword
    /// arguments; the store's own fields (`distance_type`,
    /// `allow_raw_sql_filters`) start from their defaults. Its validators
    /// run again (datasets, table and vector index are created where
    /// missing).
    pub async fn to_bq_vector_store(
        &self,
        embeddings: Option<Arc<dyn Embeddings>>,
        overrides: impl FnOnce(&mut BigQueryConfig),
    ) -> Result<BigQueryVectorStore> {
        let base = self.bq.config();
        let mut config = BigQueryConfig::new(
            base.project_id.clone(),
            base.dataset_name.clone(),
            base.table_name.clone(),
            base.location.clone(),
        );
        config.content_field.clone_from(&base.content_field);
        config.embedding_field.clone_from(&base.embedding_field);
        config.doc_id_field.clone_from(&base.doc_id_field);
        config.temp_dataset_name.clone_from(&base.temp_dataset_name);
        config.embedding_dimension = base.embedding_dimension;
        config.extra_fields = self.bq.extra_fields();
        overrides(&mut config);
        let embeddings = embeddings.unwrap_or_else(|| Arc::clone(self.bq.embeddings()));
        self.bq.with_config(embeddings, config).await
    }

    fn parent(&self) -> String {
        let c = self.bq.config();
        format!("projects/{}/locations/{}", c.project_id, c.location)
    }

    fn online_store_path(&self) -> String {
        format!("{}/featureOnlineStores/{}", self.parent(), self.online_store_name)
    }

    fn feature_view_path(&self) -> String {
        format!("{}/featureViews/{}", self.online_store_path(), self.view_name)
    }

    /// Waits for a long-running operation as api_core's `DEFAULT_POLLING`
    /// does (1 s, times 1.5, at most 20 s, 900 s in all; the shorter test
    /// interval scales it down) and returns its response.
    async fn wait_operation(&self, mut operation: Value) -> Result<Value> {
        let initial = self.poll_interval.min(Duration::from_secs(1));
        let maximum = initial * 20;
        let mut delay = initial;
        let start = Instant::now();
        while !operation.get("done").and_then(Value::as_bool).unwrap_or(false) {
            if start.elapsed() > initial * 900 {
                return Err(Error::Timeout(initial * 900));
            }
            tokio::time::sleep(delay).await;
            delay = delay.mul_f64(1.5).min(maximum);
            let name = operation.get("name").and_then(Value::as_str).unwrap_or_default();
            operation = self.admin.get_json(&format!("/v1/{name}")).await?;
        }
        if let Some(error) = operation.get("error") {
            return Err(Error::Provider {
                provider: "vertex-fs".into(),
                status: None,
                message: error.to_string(),
                retryable: false,
                retry_after: None,
            });
        }
        Ok(operation.get("response").cloned().unwrap_or(Value::Null))
    }

    /// `_create_online_store`: the online store of that name, else a new
    /// optimized one.
    async fn create_online_store(&self) -> Result<Value> {
        let list: Value =
            self.admin.get_json(&format!("/v1/{}/featureOnlineStores", self.parent())).await?;
        let wanted = self.online_store_path();
        if let Some(store) = list
            .get("featureOnlineStores")
            .and_then(Value::as_array)
            .and_then(|s| s.iter().find(|s| s.get("name").and_then(Value::as_str) == Some(&wanted)))
        {
            return Ok(store.clone());
        }
        let mut body = json!({"optimized": {}});
        if self.config.enable_private_service_connect {
            body["dedicatedServingEndpoint"] = json!({"privateServiceConnectConfig": {
                "enablePrivateServiceConnect": true,
                "projectAllowlist": self.config.project_allowlist,
            }});
        }
        let operation: Value = self
            .admin
            .post_json(
                &format!(
                    "/v1/{}/featureOnlineStores?featureOnlineStoreId={}",
                    self.parent(),
                    self.online_store_name
                ),
                &body,
            )
            .await?;
        self.wait_operation(operation).await?;
        if self.config.enable_private_service_connect {
            tracing::info!(
                "Optimized Store created with Private Service Connect Enabled. Please follow \
                 instructions in https://cloud.google.com/vertex-ai/docs/featurestore/latest/\
                 serve-feature-values#optimized_serving_private to setup PSC. Note that Feature \
                 View creation will fail until PSC is fully setup."
            );
        }
        self.admin.get_json(&format!("/v1/{wanted}")).await
    }

    /// `_get_feature_view`: the feature view, or `None`.
    async fn get_feature_view(&self) -> Result<Option<Value>> {
        match self.admin.get_json::<Value>(&format!("/v1/{}", self.feature_view_path())).await {
            Ok(view) => Ok(Some(view)),
            Err(Error::Provider { status: Some(404), .. }) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// `_create_feature_view`.
    async fn create_feature_view(&self) -> Result<Value> {
        if let Some(view) = self.get_feature_view().await? {
            return Ok(view);
        }
        let base = self.bq.config();
        let Some(dimensions) = base.embedding_dimension else {
            return Err(Error::InvalidInput(
                "embedding_dimension must be set for index creation".into(),
            ));
        };
        let mut index = json!({
            "embeddingColumn": base.embedding_field,
            "embeddingDimension": dimensions,
            "distanceMeasureType": self.config.distance_measure_type.unwrap_or_default().as_str(),
        });
        if let Some(columns) = &self.config.filter_columns {
            index["filterColumns"] = json!(columns);
        }
        if let Some(column) = &self.config.crowding_column {
            index["crowdingColumn"] = json!(column);
        }
        match self.config.algorithm_config.unwrap_or_default() {
            AlgorithmConfig::TreeAh { leaf_node_embedding_count } => {
                let mut tree = json!({});
                if let Some(count) = leaf_node_embedding_count {
                    tree["leafNodeEmbeddingCount"] = json!(count.to_string());
                }
                index["treeAhConfig"] = tree;
            }
            AlgorithmConfig::BruteForce => index["bruteForceConfig"] = json!({}),
        }
        let mut body = json!({
            "bigQuerySource": {
                "uri": format!("bq://{}", self.bq.full_table_id()),
                "entityIdColumns": [base.doc_id_field],
            },
            "indexConfig": index,
        });
        if let Some(cron) = &self.config.cron_schedule {
            body["syncConfig"] = json!({"cron": cron});
        }
        let operation: Value = self
            .admin
            .post_json(
                &format!(
                    "/v1/{}/featureViews?featureViewId={}",
                    self.online_store_path(),
                    self.view_name
                ),
                &body,
            )
            .await?;
        self.wait_operation(operation).await?;
        self.admin.get_json(&format!("/v1/{}", self.feature_view_path())).await
    }

    /// `sync_data`: syncs the feature view from BigQuery, waits for the
    /// sync, then until a query succeeds.
    pub async fn sync_data(&self) -> Result<()> {
        let view = self.create_feature_view().await?;
        let bq_uri = format!("bq://{}", self.bq.full_table_id());
        let source =
            view.pointer("/bigQuerySource/uri").and_then(Value::as_str).unwrap_or_default();
        if source != bq_uri {
            return Err(Error::InvalidInput(format!(
                "The BQ table passed in input is{bq_uri} while the BQ table linked to the feature \
                 view is {source}.Make sure you are using the same table for the feature view."
            )));
        }
        let reply: Value = self
            .admin
            .post_json(&format!("/v1/{}:sync", self.feature_view_path()), &json!({}))
            .await?;
        let sync_name =
            reply.get("featureViewSync").and_then(Value::as_str).unwrap_or_default().to_owned();
        loop {
            let sync: Value = self.admin.get_json(&format!("/v1/{sync_name}")).await?;
            let end = sync
                .pointer("/runTime/endTime")
                .and_then(Value::as_str)
                .is_some_and(|t| !t.is_empty() && !t.starts_with("1970-01-01T00:00:00"));
            if end {
                let code = sync.pointer("/finalStatus/code").and_then(Value::as_i64).unwrap_or(0);
                let status = if code == 0 { "Succeed" } else { "Failed" };
                tracing::info!("Sync {status} for {sync_name}.");
                break;
            }
            tracing::info!("Sync ongoing, waiting for 30 seconds.");
            tokio::time::sleep(self.poll_interval).await;
        }
        self.wait_until_dummy_query_success(Duration::from_secs(6000)).await
    }

    /// `_wait_until_dummy_query_success`.
    async fn wait_until_dummy_query_success(&self, timeout: Duration) -> Result<()> {
        let start = Instant::now();
        let dimensions = self.bq.config().embedding_dimension.unwrap_or(0);
        loop {
            if start.elapsed() > timeout {
                tracing::error!("Timeout of {} seconds exceeded", timeout.as_secs());
                return Err(Error::Timeout(timeout));
            }
            match self
                .search_embedding(
                    None,
                    Some(&vec![1.0; dimensions]),
                    1,
                    &NeighborQueryOptions::default(),
                )
                .await
            {
                Ok(_) => return Ok(()),
                Err(Error::Provider { status: Some(501 | 503), .. }) => {
                    tracing::info!("DNS certificates are being propagated, please wait");
                    tokio::time::sleep(self.poll_interval).await;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// `_search_embedding`: `searchNearestEntities` by an entity id or an
    /// embedding, with the full entities.
    async fn search_embedding(
        &self,
        entity_id: Option<&str>,
        embedding: Option<&[f32]>,
        k: usize,
        options: &NeighborQueryOptions,
    ) -> Result<Value> {
        let mut query = json!({"neighborCount": k});
        if let Some(id) = entity_id {
            query["entityId"] = json!(id);
        }
        if let Some(embedding) = embedding {
            query["embedding"] = json!({"value": embedding});
        }
        if let Some(filters) = &options.string_filters {
            query["stringFilters"] = json!(filters);
        }
        if let Some(filters) = &options.numeric_filters {
            query["numericFilters"] = json!(filters);
        }
        if let Some(count) = options.per_crowding_attribute_neighbor_count {
            query["perCrowdingAttributeNeighborCount"] = json!(count);
        }
        let mut parameters = Map::new();
        if let Some(n) = options.approximate_neighbor_candidates {
            parameters.insert("approximateNeighborCandidates".into(), json!(n));
        }
        if let Some(f) = options.leaf_nodes_search_fraction {
            parameters.insert("leafNodesSearchFraction".into(), json!(f));
        }
        query["parameters"] = Value::Object(parameters);
        self.search
            .post_json(
                &format!("/v1/{}:searchNearestEntities", self.feature_view_path()),
                &json!({"query": query, "returnFullEntity": true}),
            )
            .await
    }

    /// `_parse_proto_output`.
    fn parse_output(&self, reply: &Value, filter: Option<&Map<String, Value>>) -> Vec<VertexFSHit> {
        let base = self.bq.config();
        let mut out = Vec::new();
        let neighbors = reply
            .pointer("/nearestNeighbors/neighbors")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for neighbor in neighbors {
            let mut metadata = Map::new();
            let mut embedding = Vec::new();
            let mut content = String::new();
            let features = neighbor
                .pointer("/entityKeyValues/keyValues/features")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            for feature in features {
                let name =
                    feature.get("name").and_then(Value::as_str).unwrap_or_default().to_owned();
                let value = feature.get("value").and_then(Value::as_object);
                if name == base.embedding_field {
                    embedding = value
                        .and_then(|v| v.get("doubleArrayValue"))
                        .and_then(|v| v.get("values"))
                        .and_then(Value::as_array)
                        .map(|a| {
                            #[allow(clippy::cast_possible_truncation)]
                            a.iter().filter_map(Value::as_f64).map(|x| x as f32).collect()
                        })
                        .unwrap_or_default();
                } else if name == base.content_field {
                    content = value
                        .and_then(|v| v.values().next())
                        .map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_owned))
                        .unwrap_or_default();
                } else {
                    let cast = value
                        .and_then(|v| v.iter().next())
                        .map_or(Value::Null, |(key, v)| cast_proto_type(key, v));
                    metadata.insert(name, cast);
                }
            }
            if !doc_match_filter(&metadata, filter) {
                continue;
            }
            let id =
                neighbor.get("entityId").and_then(Value::as_str).unwrap_or_default().to_owned();
            let distance = neighbor.get("distance").and_then(Value::as_f64).unwrap_or(0.0);
            let mut document = Document::new(content);
            document.id = Some(id);
            document.metadata = metadata;
            out.push((document, distance, embedding));
        }
        out
    }

    /// `_similarity_search_by_vectors_with_scores_and_embeddings`.
    pub async fn similarity_search_by_vectors(
        &self,
        embeddings: &[Vec<f32>],
        filter: Option<&Map<String, Value>>,
        k: usize,
    ) -> Result<Vec<Vec<VertexFSHit>>> {
        let mut out = Vec::new();
        for embedding in embeddings {
            let reply = self
                .search_embedding(None, Some(embedding), k, &NeighborQueryOptions::default())
                .await?;
            out.push(self.parse_output(&reply, filter));
        }
        Ok(out)
    }

    /// `similarity_search_by_vector_with_score`.
    pub async fn similarity_search_by_vector_with_score(
        &self,
        embedding: &[f32],
        filter: Option<&Map<String, Value>>,
        k: usize,
    ) -> Result<Vec<(Document, f64)>> {
        let hits = self.similarity_search_by_vectors(&[embedding.to_vec()], filter, k).await?;
        Ok(hits
            .into_iter()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(|(d, s, _)| (d, s))
            .collect())
    }

    /// `similarity_search_with_score`.
    pub async fn similarity_search_with_score(
        &self,
        query: &str,
        filter: Option<&Map<String, Value>>,
        k: usize,
    ) -> Result<Vec<(Document, f64)>> {
        let embedding = self.bq.embeddings().embed_query(query).await?;
        self.similarity_search_by_vector_with_score(&embedding, filter, k).await
    }

    /// `max_marginal_relevance_search_by_vector`.
    pub async fn max_marginal_relevance_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        filter: Option<&Map<String, Value>>,
    ) -> Result<Vec<Document>> {
        let hits = self
            .similarity_search_by_vectors(&[embedding.to_vec()], filter, fetch_k)
            .await?
            .into_iter()
            .next()
            .unwrap_or_default();
        let vectors: Vec<&[f32]> = hits.iter().map(|h| h.2.as_slice()).collect();
        Ok(maximal_marginal_relevance(embedding, &vectors, k, lambda_mult)
            .into_iter()
            .map(|i| hits[i].0.clone())
            .collect())
    }

    /// `search_neighbors_by_ids`: the neighbors of stored entities; an id
    /// the view does not have gives an empty list.
    pub async fn search_neighbors_by_ids(
        &self,
        ids: Option<&[String]>,
        filter: Option<&Map<String, Value>>,
        k: usize,
        options: &NeighborQueryOptions,
    ) -> Result<Vec<Vec<VertexFSHit>>> {
        let Some(ids) = ids else {
            return Err(Error::InvalidInput(
                "Feature Store executor doesn't support search by filter only".into(),
            ));
        };
        let mut out = Vec::new();
        for id in ids {
            match self.search_embedding(Some(id), None, k, options).await {
                Ok(reply) => out.push(self.parse_output(&reply, filter)),
                Err(Error::Provider { status: Some(404), .. }) => out.push(Vec::new()),
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// `get_documents`: `FeatureView.read(key=[id])` for each id (no
    /// document id is set, as in Python).
    pub async fn get_documents(
        &self,
        ids: Option<&[String]>,
        filter: Option<&Map<String, Value>>,
    ) -> Result<Vec<Document>> {
        let Some(ids) = ids else {
            return Err(Error::InvalidInput(
                "Feature Store executor doesn't support search by filter only".into(),
            ));
        };
        let base = self.bq.config();
        let mut out = Vec::new();
        for id in ids {
            let reply: Value = self
                .search
                .post_json(
                    &format!("/v1/{}:fetchFeatureValues", self.feature_view_path()),
                    &json!({"dataKey": {"key": id}}),
                )
                .await?;
            let mut metadata = Map::new();
            let mut content = Value::Null;
            for feature in
                reply.pointer("/keyValues/features").and_then(Value::as_array).into_iter().flatten()
            {
                let name = feature.get("name").and_then(Value::as_str).unwrap_or_default();
                let value = feature
                    .get("value")
                    .and_then(Value::as_object)
                    .and_then(|v| v.values().next().cloned())
                    .unwrap_or(Value::Null);
                if name == base.content_field {
                    content = value;
                } else if name != base.embedding_field {
                    metadata.insert(name.to_owned(), value);
                }
            }
            if !doc_match_filter(&metadata, filter) {
                continue;
            }
            let text = match content {
                Value::String(s) => s,
                Value::Null => "None".into(),
                other => other.to_string(),
            };
            let mut document = Document::new(text);
            document.metadata = metadata;
            out.push(document);
        }
        Ok(out)
    }

    /// `add_texts`: embedded and written to the BigQuery table (searchable
    /// after [`sync_data`](Self::sync_data)).
    pub async fn add_texts(
        &self,
        texts: Vec<String>,
        metadatas: Option<Vec<Map<String, Value>>>,
    ) -> Result<Vec<String>> {
        let embeddings = self.bq.embeddings().embed_documents(&texts).await?;
        self.bq.add_texts_with_embeddings(texts, embeddings, metadatas).await
    }
}

impl BigQueryVectorStore {
    /// `to_vertex_fs_vector_store(**kwargs)`: the same table served by a
    /// Vertex AI Feature Store online store.
    pub async fn to_vertex_fs_vector_store(
        self: &Arc<Self>,
        config: VertexFSConfig,
    ) -> Result<VertexFSVectorStore> {
        VertexFSVectorStore::new(Arc::clone(self), config).await
    }
}

#[async_trait]
impl VectorStore for VertexFSVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let texts = documents.iter().map(|d| d.page_content.clone()).collect();
        let metadatas = documents.into_iter().map(|d| d.metadata).collect();
        self.add_texts(texts, Some(metadatas)).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.bq.delete_ids(ids).await.map(|_| ())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.bq.embeddings().embed_query(query).await?;
        self.similarity_search_by_vector(&embedding, k, filter).await
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.similarity_search_by_vector_with_score(embedding, None, k).await?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(hits
            .into_iter()
            .filter(|(d, _)| filter.is_none_or(|keep| keep(d)))
            .map(|(document, score)| ScoredDocument { document, score: score as f32 })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casts_and_filters_like_python() {
        assert_eq!(cast_proto_type("int64Value", &json!("5")), json!(5));
        assert_eq!(cast_proto_type("doubleValue", &json!(1.5)), json!(1.5));
        assert_eq!(cast_proto_type("boolValue", &json!("False")), json!(true));
        assert_eq!(cast_proto_type("stringValue", &json!("x")), json!("x"));
        let doc = json!({"a": 1}).as_object().cloned().unwrap_or_default();
        let filter = json!({"a": 1, "missing": 2}).as_object().cloned();
        assert!(doc_match_filter(&doc, filter.as_ref()));
        let filter = json!({"a": 2}).as_object().cloned();
        assert!(!doc_match_filter(&doc, filter.as_ref()));
    }
}
