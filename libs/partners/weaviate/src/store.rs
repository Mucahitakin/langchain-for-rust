//! The vector store.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Embeddings, Error, Result, SecretString, VectorStore};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use crate::graphql::{check_name, string, vector as vector_literal};
use crate::{API_KEY_VARIABLE, DEFAULT_TEXT_KEY, URL_VARIABLE, WeaviateFilter};

const PROVIDER: &str = "weaviate";
/// Objects sent per batch request.
const BATCH: usize = 100;
/// How many more hits to fetch when a closure filter will discard some.
const OVERFETCH: usize = 4;
/// Weaviate's default `QUERY_MAXIMUM_RESULTS`.
const MAX_RESULTS: usize = 10_000;
/// Property names Weaviate reserves.
const RESERVED: [&str; 4] = ["id", "_id", "_additional", "vector"];

/// The distance of the collection's vector index, fixed when it is created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeaviateDistance {
    /// Cosine distance (the default); scores are `1 - distance`, the cosine
    /// similarity.
    #[default]
    Cosine,
    /// Negative dot product; scores are `-distance`, the dot product.
    Dot,
    /// Squared Euclidean distance; scores are `1 / (1 + distance)`.
    L2Squared,
    /// Manhattan distance; scores are `1 / (1 + distance)`.
    Manhattan,
    /// Hamming distance; scores are `1 / (1 + distance)`.
    Hamming,
}

impl WeaviateDistance {
    fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Dot => "dot",
            Self::L2Squared => "l2-squared",
            Self::Manhattan => "manhattan",
            Self::Hamming => "hamming",
        }
    }

    fn score(self, distance: f32) -> f32 {
        match self {
            Self::Cosine => 1.0 - distance,
            Self::Dot => -distance,
            Self::L2Squared | Self::Manhattan | Self::Hamming => 1.0 / (1.0 + distance.max(0.0)),
        }
    }
}

/// A [`VectorStore`] backed by one Weaviate collection (class), with vectors
/// computed here (`vectorizer: none`).
///
/// The collection is looked up on first use and created if missing, with
/// the configured [`WeaviateDistance`] and, when a tenant is set,
/// multi-tenancy with automatic tenant creation. Writes use the batch API:
/// an object whose id exists is replaced. Ids must be UUIDs, as Weaviate
/// requires; documents without one get a random UUID, and ids are returned
/// in lowercase, as Weaviate stores them.
///
/// The text is kept in the `text` property (see
/// [`with_text_key`](Self::with_text_key)) and each metadata entry in a
/// property of its own, as in `@langchain/weaviate`. Metadata keys must be
/// GraphQL names; values must be strings, numbers, booleans or non-empty
/// lists of one of those. `null` values are left out; nested objects are
/// refused.
///
/// Searches return the metadata properties found in the collection's schema
/// and those this store has written, or exactly those given to
/// [`with_attributes`](Self::with_attributes).
///
/// # Filtering
///
/// [`with_filter`](Self::with_filter) sends a [`WeaviateFilter`] as the
/// `where` argument of every query; Weaviate applies it before ranking. The
/// closure passed to [`VectorStore::similarity_search`] runs here: the store
/// fetches `k * 4` results, applies it and keeps the best `k`.
///
/// # Scores
///
/// Higher is closer; see [`WeaviateDistance`].
#[derive(Clone)]
pub struct WeaviateVectorStore {
    http: HttpClient,
    api_key: Option<SecretString>,
    embeddings: Arc<dyn Embeddings>,
    class: String,
    text_key: String,
    tenant: Option<String>,
    distance: WeaviateDistance,
    filter: Option<String>,
    attributes: Option<Vec<String>>,
    /// Metadata properties known to exist; `None` until the schema is read.
    properties: Arc<Mutex<Option<BTreeSet<String>>>>,
    /// `Some(alpha)`: searches are hybrid, as langchain-weaviate's.
    hybrid: Option<f32>,
}

/// The alpha the Weaviate Python client sends with a hybrid query unless
/// told otherwise.
pub const DEFAULT_HYBRID_ALPHA: f32 = 0.7;

/// The search clause of one query.
enum Search<'a> {
    /// `nearVector`.
    Near(&'a [f32]),
    /// `hybrid`, with the query text when there is one.
    Hybrid { query: Option<&'a str>, vector: &'a [f32], alpha: f32 },
}

#[derive(Deserialize)]
struct Schema {
    #[serde(default)]
    properties: Vec<Property>,
}

#[derive(Deserialize)]
struct Property {
    name: String,
    #[serde(rename = "dataType", default)]
    data_type: Vec<String>,
}

#[derive(Deserialize)]
struct BatchResult {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    result: Option<BatchStatus>,
}

#[derive(Deserialize)]
struct BatchStatus {
    #[serde(default)]
    errors: Option<BatchErrors>,
}

#[derive(Deserialize)]
struct BatchErrors {
    #[serde(default)]
    error: Vec<Message>,
}

#[derive(Deserialize)]
struct Message {
    #[serde(default)]
    message: String,
}

#[derive(Deserialize)]
struct GraphqlResponse {
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    errors: Option<Vec<Message>>,
}

impl WeaviateVectorStore {
    /// Connects without credentials to `url`, such as
    /// `http://localhost:8080`.
    pub fn new(url: &str, class: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), None, class, embeddings)
    }

    /// Connects to Weaviate Cloud (or any server with API key
    /// authentication); the key is sent as a bearer token.
    pub fn cloud(
        url: &str,
        api_key: &SecretString,
        class: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), Some(api_key), class, embeddings)
    }

    /// Connects with [`URL_VARIABLE`] and, when set, [`API_KEY_VARIABLE`].
    pub fn from_env(class: &str, embeddings: Arc<dyn Embeddings>) -> Result<Self> {
        let url = std::env::var(URL_VARIABLE)
            .map_err(|_| Error::Config(format!("{URL_VARIABLE} is not set")))?;
        let key = std::env::var(API_KEY_VARIABLE)
            .ok()
            .filter(|k| !k.trim().is_empty())
            .map(SecretString::new);
        Self::with_config(HttpConfig::new(url), key.as_ref(), class, embeddings)
    }

    /// Connects with custom timeouts, limits or retries and an optional API
    /// key. Plain HTTP is accepted only for loopback addresses unless
    /// `allow_insecure_http` is set.
    ///
    /// Class names must start with an uppercase letter, as Weaviate
    /// requires.
    pub fn with_config(
        config: HttpConfig,
        api_key: Option<&SecretString>,
        class: &str,
        embeddings: Arc<dyn Embeddings>,
    ) -> Result<Self> {
        check_name("class names", class)?;
        if !class.starts_with(|c: char| c.is_ascii_uppercase()) {
            return Err(Error::InvalidInput(format!(
                "class names must start with an uppercase letter, got {class:?}"
            )));
        }
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(key) = api_key {
            http = http.with_secret("authorization", "Bearer ", key)?;
        }
        Ok(Self {
            http,
            api_key: api_key.cloned(),
            embeddings,
            class: class.into(),
            text_key: DEFAULT_TEXT_KEY.into(),
            tenant: None,
            distance: WeaviateDistance::default(),
            filter: None,
            attributes: None,
            properties: Arc::default(),
            hybrid: Some(DEFAULT_HYBRID_ALPHA),
        })
    }

    /// Weighs vector against keyword (BM25) scores in hybrid searches:
    /// `alpha` 1 is pure vector search, 0 pure keyword search. langchain-
    /// weaviate passes it through to `query.hybrid`.
    pub fn with_alpha(mut self, alpha: f32) -> Result<Self> {
        if !(0.0..=1.0).contains(&alpha) {
            return Err(Error::InvalidInput("alpha must be between 0 and 1".into()));
        }
        self.hybrid = Some(alpha);
        Ok(self)
    }

    /// Searches with `nearVector` instead of langchain-weaviate's hybrid
    /// queries; scores then come from the distance (see [`WeaviateDistance`]).
    #[must_use]
    pub fn with_near_vector_search(mut self) -> Self {
        self.hybrid = None;
        self
    }

    /// Keeps the text in this property instead of `text`.
    pub fn with_text_key(mut self, key: &str) -> Result<Self> {
        check_property(key)?;
        self.text_key = key.into();
        Ok(self)
    }

    /// Reads and writes the objects of this tenant, in a collection with
    /// multi-tenancy. Tenant names are 1 to 64 ASCII letters, digits, `-` or
    /// `_`.
    pub fn with_tenant(mut self, tenant: &str) -> Result<Self> {
        let valid = (1..=64).contains(&tenant.len())
            && tenant.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_');
        if !valid {
            return Err(Error::InvalidInput(
                "tenant names must be 1 to 64 ASCII letters, digits, `-` or `_`".into(),
            ));
        }
        self.tenant = Some(tenant.into());
        Ok(self)
    }

    /// Sets the distance used when the store creates the collection, and to
    /// turn distances into scores. It must match an existing collection's.
    #[must_use]
    pub fn with_distance(mut self, distance: WeaviateDistance) -> Self {
        self.distance = distance;
        self
    }

    /// Sends this filter with every query. Fails if it cannot be written as
    /// GraphQL (see [`WeaviateFilter::to_graphql`]).
    pub fn with_filter(mut self, filter: WeaviateFilter) -> Result<Self> {
        self.filter = filter.to_graphql()?;
        Ok(self)
    }

    /// Returns exactly these metadata properties with every hit, instead of
    /// those found in the schema.
    pub fn with_attributes<S: AsRef<str>>(
        mut self,
        attributes: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        let attributes: Vec<String> =
            attributes.into_iter().map(|a| a.as_ref().to_owned()).collect();
        for attribute in &attributes {
            check_property(attribute)?;
        }
        self.attributes = Some(attributes);
        Ok(self)
    }

    fn redact(&self, message: &str) -> String {
        let mut message: String = message.chars().take(2000).collect();
        if let Some(key) = &self.api_key {
            let key = key.expose().trim();
            if !key.is_empty() {
                message = message.replace(key, "[REDACTED]");
            }
        }
        message
    }

    fn provider_error(&self, message: &str) -> Error {
        Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            message: self.redact(message),
            retryable: false,
            retry_after: None,
        }
    }

    /// The class definition the store creates.
    pub fn class_definition(&self) -> Value {
        let mut class = json!({
            "class": self.class,
            "vectorizer": "none",
            "vectorIndexConfig": {"distance": self.distance.name()},
            "properties": [{"name": self.text_key, "dataType": ["text"]}],
        });
        if self.tenant.is_some() {
            class["multiTenancyConfig"] = json!({"enabled": true, "autoTenantCreation": true});
        }
        class
    }

    /// Reads the collection's schema, creating the collection if missing.
    pub async fn ensure_collection(&self) -> Result<()> {
        if self.properties.lock().unwrap_or_else(PoisonError::into_inner).is_some() {
            return Ok(());
        }
        let schema = match self.read_schema().await? {
            Some(schema) => schema,
            None => {
                let created: Result<IgnoredAny> =
                    self.http.post_json("/v1/schema", &self.class_definition()).await;
                match created {
                    Ok(_) => Schema { properties: Vec::new() },
                    // Created meanwhile by someone else.
                    Err(Error::Provider { status: Some(422), .. }) => {
                        self.read_schema().await?.unwrap_or(Schema { properties: Vec::new() })
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        let names = schema
            .properties
            .into_iter()
            .filter(|p| p.name != self.text_key && is_scalar(&p.data_type))
            .map(|p| p.name)
            .collect();
        let mut known = self.properties.lock().unwrap_or_else(PoisonError::into_inner);
        let merged: &mut BTreeSet<String> = known.get_or_insert_with(BTreeSet::new);
        merged.extend::<BTreeSet<String>>(names);
        Ok(())
    }

    async fn read_schema(&self) -> Result<Option<Schema>> {
        match self.http.get_json::<Schema>(&format!("/v1/schema/{}", self.class)).await {
            Ok(schema) => Ok(Some(schema)),
            Err(Error::Provider { status: Some(404), .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Deletes the collection and everything in it.
    pub async fn delete_collection(&self) -> Result<()> {
        *self.properties.lock().unwrap_or_else(PoisonError::into_inner) = None;
        match self.http.delete_json::<IgnoredAny>(&format!("/v1/schema/{}", self.class)).await {
            Ok(_) | Err(Error::Provider { status: Some(404), .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Stores documents with vectors computed elsewhere, returning their ids.
    pub async fn add_vectors(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = self.check_documents(&documents)?;
        check_vectors(&vectors, documents.len())?;
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        self.ensure_collection().await?;
        let mut objects = Vec::with_capacity(documents.len());
        let mut written = BTreeSet::new();
        for ((id, document), vector) in ids.iter().zip(&documents).zip(&vectors) {
            let mut properties = Map::new();
            for (key, value) in &document.metadata {
                if !value.is_null() {
                    properties.insert(key.clone(), value.clone());
                    written.insert(key.clone());
                }
            }
            properties.insert(self.text_key.clone(), Value::String(document.page_content.clone()));
            let mut object = json!({
                "class": self.class,
                "id": id,
                "properties": properties,
                "vector": vector,
            });
            if let Some(tenant) = &self.tenant {
                object["tenant"] = json!(tenant);
            }
            objects.push(object);
        }
        for chunk in objects.chunks(BATCH) {
            let results: Vec<BatchResult> =
                self.http.post_json("/v1/batch/objects", &json!({ "objects": chunk })).await?;
            for result in results {
                let errors = result.result.and_then(|r| r.errors).map(|e| e.error);
                if let Some(first) = errors.as_ref().and_then(|e| e.first()) {
                    let id = result.id.unwrap_or_default();
                    return Err(self.provider_error(&format!(
                        "writing object {id:?} failed: {}",
                        first.message
                    )));
                }
            }
        }
        if let Some(known) = self.properties.lock().unwrap_or_else(PoisonError::into_inner).as_mut()
        {
            known.extend(written);
        }
        Ok(ids)
    }

    /// Checks ids and metadata before anything is embedded or sent, and
    /// returns the ids to write.
    fn check_documents(&self, documents: &[Document]) -> Result<Vec<String>> {
        let mut ids = Vec::with_capacity(documents.len());
        for document in documents {
            let id = match &document.id {
                Some(id) if is_uuid(id) => id.to_ascii_lowercase(),
                Some(id) => {
                    let shown: String = id.chars().take(64).collect();
                    return Err(Error::InvalidInput(format!(
                        "Weaviate object ids must be UUIDs, got {shown:?}"
                    )));
                }
                None => fresh_id(),
            };
            for (key, value) in &document.metadata {
                check_property(key)?;
                if *key == self.text_key {
                    return Err(Error::InvalidInput(format!(
                        "metadata key {key:?} is the text property"
                    )));
                }
                if !storable(value) {
                    return Err(Error::InvalidInput(format!(
                        "metadata key {key:?} cannot be stored in Weaviate: values must be \
                         strings, numbers, booleans or non-empty lists of one of those"
                    )));
                }
            }
            ids.push(id);
        }
        Ok(ids)
    }

    /// Searches with a vector computed elsewhere.
    pub async fn search_by_vector(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.query(vector, k, filter, false).await?;
        Ok(hits
            .into_iter()
            .map(|hit| ScoredDocument { document: hit.document, score: hit.score })
            .collect())
    }

    /// Searches with a vector computed elsewhere and also returns the stored
    /// vectors.
    pub async fn search_by_vector_with_vectors(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredVector>> {
        self.query(vector, k, filter, true).await
    }

    fn attributes(&self) -> Vec<String> {
        match &self.attributes {
            Some(attributes) => attributes.clone(),
            None => self
                .properties
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .iter()
                .flatten()
                .cloned()
                .collect(),
        }
    }

    /// The GraphQL query of a search for `limit` hits.
    pub fn graphql_query(&self, vector: &[f32], limit: usize, with_vectors: bool) -> String {
        self.build_query(&Search::Near(vector), limit, with_vectors, None)
    }

    fn build_query(
        &self,
        search: &Search<'_>,
        limit: usize,
        with_vectors: bool,
        native: Option<&str>,
    ) -> String {
        let mut arguments = match search {
            Search::Near(vector) => format!("nearVector:{{vector:{}}}", vector_literal(vector)),
            Search::Hybrid { query, vector, alpha } => {
                let query = query.map(|q| format!("query:{},", string(q))).unwrap_or_default();
                format!("hybrid:{{{query}vector:{},alpha:{alpha}}}", vector_literal(vector))
            }
        };
        arguments.push_str(&format!(",limit:{limit}"));
        if let Some(filter) = native.or(self.filter.as_deref()) {
            arguments.push_str(&format!(",where:{filter}"));
        }
        if let Some(tenant) = &self.tenant {
            arguments.push_str(&format!(",tenant:{}", string(tenant)));
        }
        let mut fields = vec![self.text_key.clone()];
        fields.extend(self.attributes().into_iter().filter(|a| *a != self.text_key));
        let score = match search {
            Search::Near(_) => "distance",
            Search::Hybrid { .. } => "score",
        };
        let additional =
            if with_vectors { format!("id {score} vector") } else { format!("id {score}") };
        format!(
            "{{Get{{{}({arguments}){{{} _additional{{{additional}}}}}}}}}",
            self.class,
            fields.join(" ")
        )
    }

    async fn query(
        &self,
        vector: &[f32],
        k: usize,
        filter: Option<&Filter>,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        self.run(&Search::Near(vector), k, filter, None, with_vectors).await
    }

    /// The search langchain-weaviate runs for a text or a vector: hybrid
    /// unless [`with_near_vector_search`](Self::with_near_vector_search).
    fn search<'a>(&self, query: Option<&'a str>, vector: &'a [f32]) -> Search<'a> {
        match self.hybrid {
            Some(alpha) => Search::Hybrid { query, vector, alpha },
            None => Search::Near(vector),
        }
    }

    async fn run(
        &self,
        search: &Search<'_>,
        k: usize,
        filter: Option<&Filter>,
        native: Option<&str>,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        match search {
            Search::Near(vector) | Search::Hybrid { vector, .. } => check_vector(vector)?,
        }
        self.ensure_collection().await?;
        let limit = if filter.is_some() { k.saturating_mul(OVERFETCH) } else { k };
        let query = self.build_query(search, limit.min(MAX_RESULTS), with_vectors, native);
        let hybrid = matches!(search, Search::Hybrid { .. });
        let response: GraphqlResponse =
            self.http.post_json("/v1/graphql", &json!({ "query": query })).await?;
        if let Some(first) = response.errors.as_ref().and_then(|e| e.first()) {
            return Err(self.provider_error(&first.message));
        }
        let objects = response
            .data
            .and_then(|mut data| data.get_mut("Get")?.get_mut(&self.class).map(Value::take))
            .unwrap_or(Value::Null);
        let objects = match objects {
            Value::Array(objects) => objects,
            Value::Null => Vec::new(),
            _ => return Err(Error::Parse("unexpected Weaviate response".into())),
        };
        let mut hits = Vec::with_capacity(k);
        for object in objects {
            let hit = self.convert(object, with_vectors, hybrid)?;
            if filter.is_some_and(|keep| !keep(&hit.document)) {
                continue;
            }
            hits.push(hit);
            if hits.len() == k {
                break;
            }
        }
        Ok(hits)
    }

    fn convert(&self, object: Value, with_vectors: bool, hybrid: bool) -> Result<ScoredVector> {
        let Value::Object(mut fields) = object else {
            return Err(Error::Parse("unexpected Weaviate object".into()));
        };
        let additional = fields.remove("_additional").unwrap_or(Value::Null);
        let id = additional.get("id").and_then(Value::as_str).map(str::to_owned);
        let key = if hybrid { "score" } else { "distance" };
        // GraphQL returns the hybrid score as a string.
        let raw = additional
            .get(key)
            .and_then(|v| v.as_f64().or_else(|| v.as_str()?.parse().ok()))
            .ok_or_else(|| Error::Parse(format!("Weaviate returned a hit without a {key}")))?;
        let vector = if with_vectors {
            additional
                .get("vector")
                .and_then(Value::as_array)
                .and_then(|v| v.iter().map(|x| x.as_f64().map(|x| x as f32)).collect())
                .ok_or_else(|| Error::Parse("Weaviate returned a hit without its vector".into()))?
        } else {
            Vec::new()
        };
        let page_content = match fields.remove(&self.text_key) {
            Some(Value::String(text)) => text,
            _ => String::new(),
        };
        fields.retain(|_, value| !value.is_null());
        Ok(ScoredVector {
            document: Document { id, page_content, metadata: fields },
            score: if hybrid { raw as f32 } else { self.distance.score(raw as f32) },
            vector,
        })
    }
}

#[async_trait]
impl VectorStore for WeaviateVectorStore {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        if documents.is_empty() {
            return Ok(Vec::new());
        }
        self.check_documents(&documents)?;
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let vectors = self.embeddings.embed_documents(&texts).await?;
        self.add_vectors(documents, vectors).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        let tenant = match &self.tenant {
            Some(tenant) => format!("?tenant={tenant}"),
            None => String::new(),
        };
        for id in ids.iter().filter(|id| is_uuid(id)) {
            let path = format!("/v1/objects/{}/{}{tenant}", self.class, id.to_ascii_lowercase());
            match self.http.delete_json::<IgnoredAny>(&path).await {
                Ok(_) | Err(Error::Provider { status: Some(404), .. }) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let vector = self.embeddings.embed_query(query).await?;
        let hits = self.run(&self.search(Some(query), &vector), k, filter, None, false).await?;
        Ok(scored(hits))
    }

    /// As langchain-weaviate's: a hybrid query with no text, the vector only.
    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        Ok(scored(self.run(&self.search(None, embedding), k, filter, None, false).await?))
    }

    /// `filter` is a Weaviate `where` filter in its JSON form, such as
    /// `{"path": ["lang"], "operator": "Equal", "valueText": "en"}`, used
    /// instead of the store's own.
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        let native = graphql_input(filter)?;
        let vector = self.embeddings.embed_query(query).await?;
        let search = self.search(Some(query), &vector);
        Ok(scored(self.run(&search, k, None, Some(&native), false).await?))
    }

    /// Hybrid scores pass through langchain-weaviate's
    /// `_default_score_normalizer`, a sigmoid; `nearVector` scores are
    /// kept.
    fn relevance_score(&self, score: f32) -> f32 {
        if self.hybrid.is_none() {
            return score;
        }
        let clipped = f64::from(score).clamp(-709.0, 709.0);
        (1.0 - 1.0 / (1.0 + clipped.exp())) as f32
    }

    /// The candidates of langchain-weaviate's maximal marginal relevance:
    /// a text-less hybrid query for the query vector, with vectors.
    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let query_vector = self.embeddings.embed_query(query).await?;
        let hits = self.run(&self.search(None, &query_vector), k, filter, None, true).await?;
        Ok(VectorCandidates { query_vector, hits })
    }
}

fn scored(hits: Vec<ScoredVector>) -> Vec<ScoredDocument> {
    hits.into_iter().map(|h| ScoredDocument { document: h.document, score: h.score }).collect()
}

/// Writes a JSON `where` filter as a GraphQL input object: keys must be
/// GraphQL names, `operator` values are enum names, strings are escaped
/// and numbers finite, so nothing in the filter can change the query.
fn graphql_input(value: &Value) -> Result<String> {
    fn write(value: &Value, enum_value: bool, out: &mut String) -> Result<()> {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&crate::graphql::number(
                n.as_f64().ok_or_else(|| Error::InvalidInput("bad number in filter".into()))?,
            )?),
            Value::String(text) if enum_value => {
                check_name("filter operators", text)?;
                out.push_str(text);
            }
            Value::String(text) => out.push_str(&string(text)),
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, enum_value, out)?;
                }
                out.push(']');
            }
            Value::Object(fields) => {
                out.push('{');
                for (i, (key, item)) in fields.iter().enumerate() {
                    check_name("filter keys", key)?;
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(key);
                    out.push(':');
                    write(item, key == "operator", out)?;
                }
                out.push('}');
            }
        }
        Ok(())
    }
    let mut out = String::new();
    write(value, false, &mut out)?;
    Ok(out)
}

fn check_property(name: &str) -> Result<()> {
    check_name("property names", name)?;
    if RESERVED.contains(&name) {
        return Err(Error::InvalidInput(format!("{name:?} is reserved by Weaviate")));
    }
    Ok(())
}

/// Data types whose values GraphQL returns without a sub-selection.
fn is_scalar(data_type: &[String]) -> bool {
    matches!(
        data_type.first().map(|t| t.trim_end_matches("[]")),
        Some("text" | "string" | "int" | "number" | "boolean" | "date" | "uuid")
    ) && data_type.len() == 1
}

fn storable(value: &Value) -> bool {
    let scalar = |value: &Value| match value {
        Value::String(_) | Value::Bool(_) => true,
        Value::Number(n) => n.as_f64().is_some_and(f64::is_finite),
        _ => false,
    };
    match value {
        Value::Null => true,
        Value::Array(items) => !items.is_empty() && items.iter().all(scalar),
        other => scalar(other),
    }
}

fn check_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    Ok(())
}

fn check_vectors(vectors: &[Vec<f32>], documents: usize) -> Result<()> {
    if vectors.len() != documents {
        return Err(Error::InvalidInput(format!(
            "got {} vectors for {documents} documents",
            vectors.len()
        )));
    }
    let Some(dimension) = vectors.first().map(Vec::len) else { return Ok(()) };
    for vector in vectors {
        check_vector(vector)?;
        if vector.len() != dimension {
            return Err(Error::InvalidInput(format!(
                "vectors have different dimensions: {dimension} and {}",
                vector.len()
            )));
        }
    }
    Ok(())
}

/// Whether `id` is a UUID in its hyphenated form.
fn is_uuid(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_hexdigit(),
        })
}

/// A random version 4 UUID.
fn fresh_id() -> String {
    let bits = fastrand::u128(..) & !(0xF << 76) & !(0x3 << 62) | (0x4 << 76) | (0x2 << 62);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn scores_are_higher_for_closer() {
        assert_eq!(WeaviateDistance::Cosine.score(0.25), 0.75);
        assert_eq!(WeaviateDistance::Dot.score(-3.0), 3.0);
        assert!(WeaviateDistance::L2Squared.score(0.1) > WeaviateDistance::L2Squared.score(2.0));
    }

    #[test]
    fn checks_ids_types_and_values() {
        assert!(is_uuid("550e8400-e29b-41d4-a716-446655440000"));
        assert!(is_uuid(&fresh_id()));
        assert!(!is_uuid("550e8400e29b41d4a716446655440000"));
        assert!(!is_uuid("x"));
        assert!(is_scalar(&["text[]".into()]));
        assert!(!is_scalar(&["object".into()]));
        assert!(!is_scalar(&["Other".into()]));
        assert!(storable(&json!(["a", 1])) && storable(&Value::Null));
        assert!(!storable(&json!({"a": 1})) && !storable(&json!([])));
        assert!(check_property("id").is_err() && check_property("lang").is_ok());
    }
}
