//! BigQuery vector search, langchain-google-community's
//! `BigQueryVectorStore`, over the BigQuery REST API v2: `jobs.query` /
//! `getQueryResults` for SQL (with named parameters) and load jobs for
//! writes, authenticated with [`GoogleCredentials`] (or any
//! [`TokenSource`]).
//!
//! Documents live in one table: `doc_id`, `content`, the `embedding`
//! (`FLOAT64 REPEATED`) and one column per metadata key. Searches run
//! `VECTOR_SEARCH` and return the distance as the score (Euclidean by
//! default: lower is closer).
//!
//! Differences from Python: rows are loaded as newline-delimited JSON
//! instead of a pandas DataFrame (Parquet), with the column types pandas
//! would give them; `TIMESTAMP`, `DATE`, `NUMERIC` and other non-numeric
//! values come back as the strings the REST API returns instead of Python
//! objects. `to_vertex_fs_vector_store` gives a
//! [`VertexFSVectorStore`](super::vertex_fs::VertexFSVectorStore).

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::vectorstores::{Filter, ScoredDocument, maximal_marginal_relevance};
use langchain_core::{Document, Embeddings, Error, Result, VectorStore};
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use serde_json::{Map, Value, json};

pub use langchain_google_vertexai::GoogleCredentials;

const PROVIDER: &str = "bigquery";
const ENDPOINT: &str = "https://bigquery.googleapis.com";
/// `MIN_INDEX_ROWS`: a vector index is created from this many rows.
pub const MIN_INDEX_ROWS: u64 = 5000;
const BOUNDARY: &str = "langchain_bigquery_load_8f1d2c7e5b9a4e36";

/// `distance_type`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BigQueryDistance {
    /// `COSINE`.
    Cosine,
    /// `EUCLIDEAN` (the default).
    #[default]
    Euclidean,
    /// `DOT_PRODUCT`.
    DotProduct,
}

impl BigQueryDistance {
    /// The SQL name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cosine => "COSINE",
            Self::Euclidean => "EUCLIDEAN",
            Self::DotProduct => "DOT_PRODUCT",
        }
    }
}

/// A filter: a dict of column values (bound as typed parameters) or, with
/// `allow_raw_sql_filters`, trusted SQL.
#[derive(Debug, Clone, PartialEq)]
pub enum BigQueryFilter {
    /// `{"column": value, ...}`, all equal.
    Dict(Map<String, Value>),
    /// A raw SQL condition.
    Sql(String),
}

/// `VECTOR_SEARCH` options.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VectorSearchOptions {
    /// `fraction_lists_to_search`, strictly between 0 and 1.
    pub fraction_lists_to_search: Option<f64>,
    /// `use_brute_force`.
    pub use_brute_force: Option<bool>,
}

/// The fields of `BigQueryVectorStore(...)`.
#[derive(Debug, Clone)]
pub struct BigQueryConfig {
    /// `project_id`.
    pub project_id: String,
    /// `dataset_name`.
    pub dataset_name: String,
    /// `table_name`.
    pub table_name: String,
    /// `location`.
    pub location: String,
    /// `content_field` (`content`).
    pub content_field: String,
    /// `embedding_field` (`embedding`).
    pub embedding_field: String,
    /// `doc_id_field` (`doc_id`).
    pub doc_id_field: String,
    /// `temp_dataset_name` (`<dataset_name>_temp`).
    pub temp_dataset_name: Option<String>,
    /// `embedding_dimension`; `None` embeds `"test"` to learn it.
    pub embedding_dimension: Option<usize>,
    /// `extra_fields`: metadata columns and their types; `None` reads them
    /// from the table.
    pub extra_fields: Option<Map<String, Value>>,
    /// `distance_type` (Euclidean).
    pub distance_type: BigQueryDistance,
    /// `allow_raw_sql_filters` (false).
    pub allow_raw_sql_filters: bool,
}

impl BigQueryConfig {
    /// A table in a dataset of a project, in `location`.
    pub fn new(
        project_id: impl Into<String>,
        dataset_name: impl Into<String>,
        table_name: impl Into<String>,
        location: impl Into<String>,
    ) -> Self {
        Self {
            project_id: project_id.into(),
            dataset_name: dataset_name.into(),
            table_name: table_name.into(),
            location: location.into(),
            content_field: "content".into(),
            embedding_field: "embedding".into(),
            doc_id_field: "doc_id".into(),
            temp_dataset_name: None,
            embedding_dimension: None,
            extra_fields: None,
            distance_type: BigQueryDistance::default(),
            allow_raw_sql_filters: false,
        }
    }
}

/// A column of a table schema.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Field {
    name: String,
    field_type: String,
    mode: String,
    fields: Vec<Field>,
}

impl Field {
    fn from_json(value: &Value) -> Self {
        let text = |key: &str, default: &str| {
            value.get(key).and_then(Value::as_str).unwrap_or(default).to_owned()
        };
        Self {
            name: text("name", ""),
            field_type: text("type", "STRING"),
            mode: text("mode", "NULLABLE"),
            fields: value
                .get("fields")
                .and_then(Value::as_array)
                .map(|f| f.iter().map(Self::from_json).collect())
                .unwrap_or_default(),
        }
    }

    fn to_json(&self) -> Value {
        json!({"name": self.name, "type": self.field_type, "mode": self.mode})
    }
}

fn schema_fields(table: &Value) -> Vec<Field> {
    table
        .pointer("/schema/fields")
        .and_then(Value::as_array)
        .map(|f| f.iter().map(Field::from_json).collect())
        .unwrap_or_default()
}

/// A row value of the REST API in the type of its column.
fn decode(value: &Value, field: &Field) -> Value {
    if field.mode == "REPEATED" {
        let scalar = Field { mode: "NULLABLE".into(), ..field.clone() };
        return Value::Array(
            value
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .map(|i| decode(i.get("v").unwrap_or(&Value::Null), &scalar))
                        .collect()
                })
                .unwrap_or_default(),
        );
    }
    match (value, field.field_type.as_str()) {
        (Value::Null, _) => Value::Null,
        (Value::String(s), "INTEGER" | "INT64") => {
            s.parse::<i64>().map_or_else(|_| Value::String(s.clone()), Value::from)
        }
        (Value::String(s), "FLOAT" | "FLOAT64") => s
            .parse::<f64>()
            .ok()
            .and_then(|f| serde_json::Number::from_f64(f).map(Value::Number))
            .unwrap_or_else(|| Value::String(s.clone())),
        (Value::String(s), "BOOLEAN" | "BOOL") => Value::Bool(s == "true"),
        // google-cloud-bigquery's row types where JSON can carry them:
        // `datetime` values as their `isoformat()`, `JSON` parsed; `DATE`,
        // `NUMERIC` (`Decimal`), `BYTES` (base64) and `GEOGRAPHY` stay text.
        (Value::String(s), "TIMESTAMP") => {
            timestamp_isoformat(s).map_or_else(|| value.clone(), Value::String)
        }
        (Value::String(s), "DATETIME") => {
            let (date, time) = s.split_once(['T', ' ']).unwrap_or((s, "00:00:00"));
            Value::String(format!("{date}T{}", time_isoformat(time)))
        }
        (Value::String(s), "TIME") => Value::String(time_isoformat(s)),
        (Value::String(s), "JSON") => serde_json::from_str(s).unwrap_or_else(|_| value.clone()),
        (Value::Object(obj), "RECORD" | "STRUCT") => {
            let cells = obj.get("f").and_then(Value::as_array).cloned().unwrap_or_default();
            Value::Object(
                field
                    .fields
                    .iter()
                    .zip(cells)
                    .map(|(f, c)| (f.name.clone(), decode(c.get("v").unwrap_or(&Value::Null), f)))
                    .collect(),
            )
        }
        (other, _) => other.clone(),
    }
}

/// `time.isoformat()` of `HH:MM:SS[.f]`: the fraction as six digits, none
/// when zero.
fn time_isoformat(time: &str) -> String {
    match time.split_once('.') {
        Some((hms, frac)) => {
            let mut micros: String = frac.chars().take(6).collect();
            while micros.len() < 6 {
                micros.push('0');
            }
            if micros.chars().all(|c| c == '0') {
                hms.to_owned()
            } else {
                format!("{hms}.{micros}")
            }
        }
        None => time.to_owned(),
    }
}

/// `_timestamp_from_json`: microseconds since the epoch (the
/// `useInt64Timestamp` format, or float seconds) as the UTC `datetime`'s
/// `isoformat()`.
fn timestamp_isoformat(value: &str) -> Option<String> {
    let micros: i64 = match value.parse::<i64>() {
        Ok(m) => m,
        Err(_) => (value.parse::<f64>().ok()? * 1e6).round() as i64,
    };
    let secs = micros.div_euclid(1_000_000);
    let frac = micros.rem_euclid(1_000_000);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let time = format!("{:02}:{:02}:{:02}", rem / 3600, (rem / 60) % 60, rem % 60);
    let time = if frac == 0 { time } else { format!("{time}.{frac:06}") };
    Some(format!("{y:04}-{m:02}-{d:02}T{time}+00:00"))
}

/// Python's `str` of a scalar.
fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Null => "None".into(),
        Value::Number(n) if n.is_f64() => {
            let f = n.as_f64().unwrap_or_default();
            if f.fract() == 0.0 && f.abs() < 1e16 { format!("{f:.1}") } else { format!("{f}") }
        }
        other => other.to_string(),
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

fn scalar_param(name: &str, kind: &str, value: Value) -> Value {
    json!({"name": name, "parameterType": {"type": kind}, "parameterValue": {"value": value}})
}

fn array_param(name: &str, kind: &str, values: Vec<Value>) -> Value {
    json!({
        "name": name,
        "parameterType": {"type": "ARRAY", "arrayType": {"type": kind}},
        "parameterValue": {"arrayValues": values.into_iter().map(|v| json!({"value": v})).collect::<Vec<_>>()},
    })
}

/// The column type pandas and pyarrow give a DataFrame column of these
/// values (`None` for missing cells).
fn infer_type(values: &[Option<&Value>]) -> Result<(String, String)> {
    let present: Vec<&Value> = values.iter().flatten().copied().filter(|v| !v.is_null()).collect();
    let missing = present.len() < values.len();
    let all = |f: fn(&Value) -> bool| !present.is_empty() && present.iter().all(|v| f(v));
    let kind = if present.is_empty() || all(Value::is_string) {
        ("STRING", "NULLABLE")
    } else if all(Value::is_boolean) {
        ("BOOLEAN", "NULLABLE")
    } else if all(|v| v.is_i64() || v.is_u64()) && !missing {
        ("INTEGER", "NULLABLE")
    } else if all(Value::is_number) {
        ("FLOAT", "NULLABLE")
    } else if all(|v| v.as_array().is_some_and(|a| a.iter().all(Value::is_number))) {
        let ints = present
            .iter()
            .all(|v| v.as_array().is_some_and(|a| a.iter().all(|x| x.is_i64() || x.is_u64())));
        (if ints { "INTEGER" } else { "FLOAT" }, "REPEATED")
    } else if all(|v| v.as_array().is_some_and(|a| a.iter().all(Value::is_string))) {
        ("STRING", "REPEATED")
    } else {
        return Err(Error::InvalidInput(
            "metadata values must be strings, numbers, booleans or lists of them".into(),
        ));
    };
    Ok((kind.0.into(), kind.1.into()))
}

/// `validate_column_in_bq_schema`.
fn validate_column(columns: &[Field], name: &str, types: &[&str], modes: &[&str]) -> Result<()> {
    let Some(column) = columns.iter().find(|c| c.name == name) else {
        return Err(Error::InvalidInput(format!("Column {name} is missing from the schema.")));
    };
    let list = |items: &[&str]| {
        format!("[{}]", items.iter().map(|i| format!("'{i}'")).collect::<Vec<_>>().join(", "))
    };
    if !types.contains(&column.field_type.as_str()) {
        return Err(Error::InvalidInput(format!(
            "Column {name} must be one of the following types: {}",
            list(types)
        )));
    }
    if !modes.contains(&column.mode.as_str()) {
        return Err(Error::InvalidInput(format!(
            "Column {name} must be one of the following modes: {}",
            list(modes)
        )));
    }
    Ok(())
}

/// One hit: the document, its distance and its stored embedding.
pub type BigQueryHit = (Document, f64, Vec<f32>);

/// `BigQueryVectorStore`.
pub struct BigQueryVectorStore {
    http: HttpClient,
    embeddings: Arc<dyn Embeddings>,
    config: BigQueryConfig,
    table_schema: std::sync::Mutex<Option<Vec<(String, String)>>>,
    extra_fields: std::sync::Mutex<Option<Map<String, Value>>>,
}

impl std::fmt::Debug for BigQueryVectorStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BigQueryVectorStore").field("config", &self.config).finish_non_exhaustive()
    }
}

impl BigQueryVectorStore {
    /// Creates the store with Application Default Credentials, as
    /// `bigquery.Client()` does.
    pub async fn new(embeddings: Arc<dyn Embeddings>, config: BigQueryConfig) -> Result<Self> {
        let token: Arc<dyn TokenSource> = Arc::new(GoogleCredentials::application_default()?);
        Self::with_http(embeddings, config, HttpConfig::new(ENDPOINT), token).await
    }

    /// Creates the store on another endpoint or with other credentials.
    /// Like Python's validators, this learns the embedding dimension,
    /// creates the dataset, the temporary dataset and the (schema-less)
    /// table where missing, and starts creating a vector index when the
    /// table has at least [`MIN_INDEX_ROWS`] rows and none exists.
    pub async fn with_http(
        embeddings: Arc<dyn Embeddings>,
        config: BigQueryConfig,
        http: HttpConfig,
        token: Arc<dyn TokenSource>,
    ) -> Result<Self> {
        let http =
            HttpClient::new(PROVIDER, http)?.with_token_source("authorization", "Bearer ", token);
        Self::from_client(embeddings, config, http).await
    }

    /// `BigQueryVectorStore(**params)` on this store's endpoint and
    /// credentials: the validators run again for `config`.
    pub async fn with_config(
        &self,
        embeddings: Arc<dyn Embeddings>,
        config: BigQueryConfig,
    ) -> Result<Self> {
        Self::from_client(embeddings, config, self.http.clone()).await
    }

    async fn from_client(
        embeddings: Arc<dyn Embeddings>,
        mut config: BigQueryConfig,
        http: HttpClient,
    ) -> Result<Self> {
        if config.embedding_dimension.is_none() {
            config.embedding_dimension = Some(embeddings.embed_query("test").await?.len());
        }
        if config.temp_dataset_name.is_none() {
            config.temp_dataset_name = Some(format!("{}_temp", config.dataset_name));
        }
        let extra_fields = config.extra_fields.clone();
        let store = Self {
            http,
            embeddings,
            config,
            table_schema: std::sync::Mutex::new(None),
            extra_fields: std::sync::Mutex::new(extra_fields),
        };
        for dataset in [store.config.dataset_name.clone(), store.temp_dataset()] {
            if !store.dataset_exists(&dataset).await? {
                store.create_dataset(&dataset).await?;
            }
        }
        let body = json!({"tableReference": {
            "projectId": store.config.project_id,
            "datasetId": store.config.dataset_name,
            "tableId": store.config.table_name,
        }});
        store.ignore_conflict(
            store
                .http
                .post_json::<Value>(&store.tables_path(&store.config.dataset_name), &body)
                .await,
        )?;
        store.initialize_bq_vector_index().await?;
        Ok(store)
    }

    /// The embedding model.
    pub fn embeddings(&self) -> &Arc<dyn Embeddings> {
        &self.embeddings
    }

    /// The configuration, with the dimension and temporary dataset filled.
    pub fn config(&self) -> &BigQueryConfig {
        &self.config
    }

    /// `full_table_id`: `project.dataset.table`.
    pub fn full_table_id(&self) -> String {
        format!(
            "{}.{}.{}",
            self.config.project_id, self.config.dataset_name, self.config.table_name
        )
    }

    fn temp_dataset(&self) -> String {
        self.config.temp_dataset_name.clone().unwrap_or_default()
    }

    fn project_path(&self) -> String {
        format!("/bigquery/v2/projects/{}", encode(&self.config.project_id))
    }

    fn tables_path(&self, dataset: &str) -> String {
        format!("{}/datasets/{}/tables", self.project_path(), encode(dataset))
    }

    fn ignore_conflict(&self, result: Result<Value>) -> Result<()> {
        match result {
            Ok(_) | Err(Error::Provider { status: Some(409), .. }) => Ok(()),
            Err(e) => Err(e),
        }
    }

    async fn dataset_exists(&self, dataset: &str) -> Result<bool> {
        let path = format!("{}/datasets/{}", self.project_path(), encode(dataset));
        match self.http.get_json::<Value>(&path).await {
            Ok(_) => Ok(true),
            Err(Error::Provider { status: Some(404), .. }) => Ok(false),
            Err(e) => Err(e),
        }
    }

    async fn create_dataset(&self, dataset: &str) -> Result<()> {
        let body = json!({
            "datasetReference": {"projectId": self.config.project_id, "datasetId": dataset},
            "location": self.config.location,
        });
        let path = format!("{}/datasets", self.project_path());
        self.ignore_conflict(self.http.post_json::<Value>(&path, &body).await)
    }

    async fn get_table(&self, dataset: &str, table: &str) -> Result<Value> {
        let path = format!("{}/{}", self.tables_path(dataset), encode(table));
        self.http.get_json(&path).await
    }

    /// `initialize_bq_vector_index`.
    async fn initialize_bq_vector_index(&self) -> Result<()> {
        let table = self.get_table(&self.config.dataset_name, &self.config.table_name).await?;
        let schema = schema_fields(&table);
        if !schema.is_empty() {
            self.set_schema(&schema);
        }
        if num_rows(&table) < MIN_INDEX_ROWS {
            return Ok(());
        }
        let check = format!(
            "SELECT 1 FROM `{}.{}.INFORMATION_SCHEMA.VECTOR_INDEXES` WHERE table_name = '{}'",
            self.config.project_id, self.config.dataset_name, self.config.table_name
        );
        let (_, rows) = self.query(&check, Vec::new()).await?;
        if rows.is_empty() {
            let http = self.http.clone();
            let sql = format!(
                "\n            CREATE VECTOR INDEX IF NOT EXISTS\n            `{}_langchain_index`\n            \
                 ON `{}`\n            ({})\n            OPTIONS(distance_type=\"{}\", index_type=\"IVF\")\n            ",
                self.config.table_name,
                self.full_table_id(),
                self.config.embedding_field,
                self.config.distance_type.as_str()
            );
            let body = self.query_body(&sql, Vec::new());
            let path = format!("{}/queries", self.project_path());
            // `_create_bq_index` on a daemon thread; failures are only logged.
            tokio::spawn(async move {
                if let Err(e) = http.post_json::<Value>(&path, &body).await {
                    tracing::debug!("Vector index creation failed ({e}).");
                }
            });
        }
        Ok(())
    }

    fn set_schema(&self, schema: &[Field]) {
        let pairs = schema.iter().map(|f| (f.name.clone(), f.field_type.clone())).collect();
        if let Ok(mut guard) = self.table_schema.lock() {
            *guard = Some(pairs);
        }
    }

    fn schema(&self) -> Option<Vec<(String, String)>> {
        self.table_schema.lock().ok().and_then(|g| g.clone())
    }

    /// `extra_fields`, as read from the table or given.
    pub fn extra_fields(&self) -> Option<Map<String, Value>> {
        self.extra_fields.lock().ok().and_then(|g| g.clone())
    }

    /// `_validate_bq_table`.
    async fn validate_bq_table(&self) -> Result<()> {
        let table = match self.get_table(&self.config.dataset_name, &self.config.table_name).await {
            Ok(table) => table,
            Err(Error::Provider { status: Some(404), .. }) => return Ok(()),
            Err(e) => return Err(e),
        };
        let columns = schema_fields(&table);
        if columns.is_empty() {
            return Ok(());
        }
        self.set_schema(&columns);
        let c = &self.config;
        validate_column(&columns, &c.doc_id_field, &["STRING"], &["NULLABLE", "REQUIRED"])?;
        validate_column(&columns, &c.content_field, &["STRING"], &["NULLABLE", "REQUIRED"])?;
        validate_column(&columns, &c.embedding_field, &["FLOAT", "FLOAT64"], &["REPEATED"])?;
        match self.extra_fields() {
            None => {
                let mut extra = Map::new();
                for column in &columns {
                    if [&c.doc_id_field, &c.content_field, &c.embedding_field]
                        .contains(&&column.name)
                    {
                        continue;
                    }
                    if column.mode == "REPEATED" {
                        return Err(Error::InvalidInput(format!(
                            "Column '{}' is REPEATED. REPEATED fields are not supported in this \
                             context.",
                            column.name
                        )));
                    }
                    extra.insert(column.name.clone(), Value::String(column.field_type.clone()));
                }
                if let Ok(mut guard) = self.extra_fields.lock() {
                    *guard = Some(extra);
                }
            }
            Some(extra) => {
                for (field, kind) in &extra {
                    let kind = kind.as_str().unwrap_or_default();
                    validate_column(&columns, field, &[kind], &["NULLABLE", "REQUIRED"])?;
                }
            }
        }
        Ok(())
    }

    fn query_body(&self, sql: &str, params: Vec<Value>) -> Value {
        let mut body = json!({
            "query": sql,
            "useLegacySql": false,
            "useQueryCache": true,
            "location": self.config.location,
            "formatOptions": {"useInt64Timestamp": true},
        });
        if !params.is_empty() {
            body["parameterMode"] = json!("NAMED");
            body["queryParameters"] = Value::Array(params);
        }
        body
    }

    /// Runs SQL with `jobs.query`, then `getQueryResults` until the job is
    /// done and every page is read. Returns the schema and the rows.
    async fn query(
        &self,
        sql: &str,
        params: Vec<Value>,
    ) -> Result<(Vec<Field>, Vec<Map<String, Value>>)> {
        let path = format!("{}/queries", self.project_path());
        let mut reply: Value = self.http.post_json(&path, &self.query_body(sql, params)).await?;
        let job_id =
            reply.pointer("/jobReference/jobId").and_then(Value::as_str).map(str::to_owned);
        let location = reply
            .pointer("/jobReference/location")
            .and_then(Value::as_str)
            .map_or_else(|| self.config.location.clone(), str::to_owned);
        let mut rows = Vec::new();
        let mut schema = Vec::new();
        loop {
            if reply.get("jobComplete").and_then(Value::as_bool) == Some(true) {
                if schema.is_empty() {
                    schema = schema_fields(&reply);
                }
                for row in reply.get("rows").and_then(Value::as_array).into_iter().flatten() {
                    let cells = row.get("f").and_then(Value::as_array).cloned().unwrap_or_default();
                    rows.push(
                        schema
                            .iter()
                            .zip(cells)
                            .map(|(f, c)| {
                                (f.name.clone(), decode(c.get("v").unwrap_or(&Value::Null), f))
                            })
                            .collect(),
                    );
                }
                match reply.get("pageToken").and_then(Value::as_str) {
                    None => break,
                    Some(token) => {
                        let Some(job) = &job_id else { break };
                        let page = format!(
                            "{}/queries/{}?location={}&formatOptions.useInt64Timestamp=true&pageToken={}",
                            self.project_path(),
                            encode(job),
                            encode(&location),
                            encode(token)
                        );
                        reply = self.http.get_json(&page).await?;
                    }
                }
            } else {
                let Some(job) = &job_id else {
                    return Err(Error::Parse("BigQuery returned no job reference".into()));
                };
                let wait = format!(
                    "{}/queries/{}?location={}&formatOptions.useInt64Timestamp=true&timeoutMs=10000",
                    self.project_path(),
                    encode(job),
                    encode(&location)
                );
                reply = self.http.get_json(&wait).await?;
            }
        }
        Ok((schema, rows))
    }

    /// `_create_filters`: the condition and its parameters.
    async fn create_filters(
        &self,
        filter: Option<&BigQueryFilter>,
    ) -> Result<(String, Vec<Value>)> {
        let map = match filter {
            Some(BigQueryFilter::Sql(sql)) => {
                if !self.config.allow_raw_sql_filters {
                    return Err(Error::InvalidInput(
                        "Raw SQL filters require allow_raw_sql_filters=True; use a dictionary \
                         for untrusted input."
                            .into(),
                    ));
                }
                return Ok((sql.clone(), Vec::new()));
            }
            Some(BigQueryFilter::Dict(map)) if !map.is_empty() => map,
            _ => return Ok(("TRUE".into(), Vec::new())),
        };
        if self.schema().is_none_or(|s| s.is_empty()) {
            self.validate_bq_table().await?;
        }
        let schema = self.schema().unwrap_or_default();
        let mut expressions = Vec::new();
        let mut parameters = Vec::new();
        for (index, (column, value)) in map.iter().enumerate() {
            let valid_name = {
                let mut chars = column.chars();
                chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                    && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
            };
            let Some((_, field_type)) =
                schema.iter().find(|(n, _)| n == column).filter(|_| valid_name)
            else {
                return Err(Error::InvalidInput(format!("Unknown filter column: {column}")));
            };
            let invalid =
                || Error::InvalidInput(format!("Invalid value for filter column: {column}"));
            if value.is_null() {
                return Err(invalid());
            }
            let (kind, wire) = match field_type.as_str() {
                "INTEGER" | "INT64" => {
                    let n = value
                        .as_i64()
                        .filter(|_| value.is_i64() || value.is_u64())
                        .ok_or_else(invalid)?;
                    ("INT64".to_owned(), Value::String(n.to_string()))
                }
                "FLOAT" | "FLOAT64" => {
                    let f = value.as_f64().ok_or_else(invalid)?;
                    ("FLOAT64".to_owned(), json!(f))
                }
                "STRING" => ("STRING".to_owned(), Value::String(py_str(value))),
                "BOOLEAN" | "BOOL" => {
                    let b = value.as_bool().ok_or_else(invalid)?;
                    ("BOOL".to_owned(), Value::String(b.to_string()))
                }
                "DATE" | "TIMESTAMP" | "DATETIME" | "TIME" => {
                    let s = value.as_str().ok_or_else(invalid)?;
                    (field_type.clone(), Value::String(s.to_owned()))
                }
                "NUMERIC" | "BIGNUMERIC" => {
                    if !(value.is_string() || value.is_number()) {
                        return Err(invalid());
                    }
                    (field_type.clone(), Value::String(py_str(value)))
                }
                other => {
                    return Err(Error::InvalidInput(format!(
                        "Unsupported filter column type: {other}"
                    )));
                }
            };
            let name = format!("filter_{index}");
            expressions.push(format!("`{column}` = @{name}"));
            parameters.push(scalar_param(&name, &kind, wire));
        }
        Ok((expressions.join(" AND "), parameters))
    }

    /// `_vector_search_options`.
    fn vector_search_options(options: Option<&VectorSearchOptions>) -> Result<String> {
        let Some(options) = options else { return Ok("{}".into()) };
        let mut validated = Map::new();
        if let Some(fraction) = options.fraction_lists_to_search {
            if !(fraction > 0.0 && fraction < 1.0) {
                return Err(Error::InvalidInput(
                    "fraction_lists_to_search must be between 0 and 1".into(),
                ));
            }
            validated.insert("fraction_lists_to_search".into(), json!(fraction));
        }
        if let Some(brute) = options.use_brute_force {
            validated.insert("use_brute_force".into(), json!(brute));
        }
        Ok(langchain_core::messages::python_json_dumps(&Value::Object(validated)))
    }

    /// `_create_search_query`.
    async fn create_search_query(
        &self,
        num_embeddings: usize,
        filter: Option<&BigQueryFilter>,
        k: usize,
        table_to_query: Option<&str>,
        fields_to_exclude: Option<&[String]>,
        options: Option<&VectorSearchOptions>,
    ) -> Result<String> {
        if k == 0 {
            return Err(Error::InvalidInput("k must be a positive integer".into()));
        }
        let options_json = Self::vector_search_options(options)?;
        let (where_filter_expr, _) = self.create_filters(filter).await?;
        let e = &self.config.embedding_field;
        let embeddings_query = match table_to_query {
            Some(table) => format!(
                "\n            with embeddings as (\n            SELECT {e}, row_num\n            from `{table}`\n            )"
            ),
            None => {
                let mut q = String::from("with embeddings as (\n");
                for i in 0..num_embeddings {
                    if i > 0 {
                        q.push_str("\nUNION ALL\n");
                    }
                    q.push_str(&format!("SELECT {i} as row_num, @emb_{i} AS {e}"));
                }
                q.push_str("\n)\n");
                q
            }
        };
        let select_clause = match fields_to_exclude {
            Some(fields) => format!(
                "SELECT\n            base.* EXCEPT({}),\n            query.row_num,\n            distance AS score\n            ",
                fields.join(",")
            ),
            None => "SELECT\n            base.*,\n            query.row_num,\n            distance AS score\n            ".into(),
        };
        let full_query = format!(
            "{embeddings_query}\n        {select_clause}\n        FROM VECTOR_SEARCH(\n            \
             (SELECT * FROM `{}` WHERE {where_filter_expr}),\n            \"{e}\",\n            \
             (SELECT row_num, {e} FROM embeddings),\n            distance_type => \"{}\",\n            \
             top_k => {k},\n            options => '{options_json}'\n        )\n        ",
            self.full_table_id(),
            self.config.distance_type.as_str()
        );
        Ok(format!(
            "\n        SELECT *\n        FROM (\n            {full_query}\n        ) AS result\n        ORDER BY row_num, score\n        "
        ))
    }

    /// `_create_langchain_documents`: `k` consecutive rows per query, as
    /// Python slices them.
    fn create_langchain_documents(
        &self,
        rows: Vec<Map<String, Value>>,
        k: usize,
        num_queries: usize,
    ) -> Vec<Vec<BigQueryHit>> {
        if rows.is_empty() {
            return vec![Vec::new()];
        }
        let skip =
            [&self.config.embedding_field, &self.config.content_field, &"row_num".to_owned()];
        let documents: Vec<BigQueryHit> = rows
            .into_iter()
            .map(|row| {
                let content = row
                    .get(&self.config.content_field)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let embedding: Vec<f32> = row
                    .get(&self.config.embedding_field)
                    .and_then(Value::as_array)
                    .map(|a| {
                        #[allow(clippy::cast_possible_truncation)]
                        a.iter().filter_map(Value::as_f64).map(|f| f as f32).collect()
                    })
                    .unwrap_or_default();
                let metadata: Map<String, Value> =
                    row.into_iter().filter(|(k, _)| !skip.contains(&k)).collect();
                let score = metadata.get("score").and_then(Value::as_f64).unwrap_or_default();
                (Document { id: None, page_content: content, metadata }, score, embedding)
            })
            .collect();
        (0..num_queries).map(|i| documents.iter().skip(i * k).take(k).cloned().collect()).collect()
    }

    /// `similarity_search_by_vectors`, with scores and embeddings: the
    /// `k` nearest rows for each query vector, 100 vectors per query job.
    pub async fn similarity_search_by_vectors(
        &self,
        embeddings: &[Vec<f32>],
        filter: Option<&BigQueryFilter>,
        k: usize,
        options: Option<&VectorSearchOptions>,
    ) -> Result<Vec<Vec<BigQueryHit>>> {
        let mut rows = Vec::new();
        for batch in embeddings.chunks(100) {
            let sql = self.create_search_query(batch.len(), filter, k, None, None, options).await?;
            let (_, mut params) = self.create_filters(filter).await?;
            for (i, emb) in batch.iter().enumerate() {
                params.push(array_param(
                    &format!("emb_{i}"),
                    "FLOAT64",
                    emb.iter().map(|x| decimal(*x)).collect(),
                ));
            }
            rows.extend(self.query(&sql, params).await?.1);
        }
        Ok(self.create_langchain_documents(rows, k, embeddings.len()))
    }

    /// `similarity_search_by_vector_with_score`.
    pub async fn similarity_search_by_vector_with_score(
        &self,
        embedding: &[f32],
        filter: Option<&BigQueryFilter>,
        k: usize,
        options: Option<&VectorSearchOptions>,
    ) -> Result<Vec<(Document, f64)>> {
        let results =
            self.similarity_search_by_vectors(&[embedding.to_vec()], filter, k, options).await?;
        Ok(results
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
        filter: Option<&BigQueryFilter>,
        k: usize,
        options: Option<&VectorSearchOptions>,
    ) -> Result<Vec<(Document, f64)>> {
        let embedding = self.embeddings.embed_query(query).await?;
        self.similarity_search_by_vector_with_score(&embedding, filter, k, options).await
    }

    /// `max_marginal_relevance_search_by_vector` (`fetch_k` 25 in Python):
    /// the picks in MMR order.
    pub async fn max_marginal_relevance_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        fetch_k: usize,
        lambda_mult: f32,
        filter: Option<&BigQueryFilter>,
    ) -> Result<Vec<Document>> {
        let tuples = self
            .similarity_search_by_vectors(&[embedding.to_vec()], filter, fetch_k, None)
            .await?
            .into_iter()
            .next()
            .unwrap_or_default();
        let vectors: Vec<&[f32]> = tuples.iter().map(|t| t.2.as_slice()).collect();
        Ok(maximal_marginal_relevance(embedding, &vectors, k, lambda_mult)
            .into_iter()
            .map(|i| tuples[i].0.clone())
            .collect())
    }

    /// `get_documents`: rows by id and/or filter. The metadata holds every
    /// column but the content and embedding, and `__id`.
    pub async fn get_documents(
        &self,
        ids: Option<&[String]>,
        filter: Option<&BigQueryFilter>,
    ) -> Result<Vec<Document>> {
        let (id_expr, mut params) = match ids.filter(|ids| !ids.is_empty()) {
            Some(ids) => (
                format!("{} IN UNNEST(@ids)", self.config.doc_id_field),
                vec![array_param(
                    "ids",
                    "STRING",
                    ids.iter().map(|i| Value::String(i.clone())).collect(),
                )],
            ),
            None => ("TRUE".to_owned(), Vec::new()),
        };
        let (where_filter_expr, filter_params) = self.create_filters(filter).await?;
        params.extend(filter_params);
        let sql = format!(
            "\n                    SELECT * FROM `{}`\n                    WHERE {id_expr} AND {where_filter_expr}\n            ",
            self.full_table_id()
        );
        let (_, rows) = self.query(&sql, params).await?;
        Ok(rows
            .into_iter()
            .map(|row| {
                let content = row
                    .get(&self.config.content_field)
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned();
                let id = row.get(&self.config.doc_id_field).cloned().unwrap_or(Value::Null);
                let mut metadata: Map<String, Value> = row
                    .into_iter()
                    .filter(|(k, _)| {
                        *k != self.config.embedding_field && *k != self.config.content_field
                    })
                    .collect();
                metadata.insert("__id".into(), id);
                Document { id: None, page_content: content, metadata }
            })
            .collect())
    }

    /// `add_texts_with_embeddings`: new `uuid4().hex` ids, one load job.
    pub async fn add_texts_with_embeddings(
        &self,
        texts: Vec<String>,
        embs: Vec<Vec<f32>>,
        metadatas: Option<Vec<Map<String, Value>>>,
    ) -> Result<Vec<String>> {
        let ids: Vec<String> =
            texts.iter().map(|_| super::common::fresh_id().replace('-', "")).collect();
        let metadatas = metadatas.unwrap_or_else(|| texts.iter().map(|_| Map::new()).collect());
        let c = &self.config;
        let records: Vec<Map<String, Value>> = ids
            .iter()
            .zip(&texts)
            .zip(&embs)
            .zip(&metadatas)
            .map(|(((id, text), emb), metadata)| {
                let mut record = Map::new();
                record.insert(c.doc_id_field.clone(), Value::String(id.clone()));
                record.insert(c.content_field.clone(), Value::String(text.clone()));
                record.insert(
                    c.embedding_field.clone(),
                    Value::Array(emb.iter().map(|x| decimal(*x)).collect()),
                );
                for (k, v) in metadata {
                    record.insert(k.clone(), v.clone());
                }
                record
            })
            .collect();
        let table = self.get_table(&c.dataset_name, &c.table_name).await?;
        self.load_rows(&c.dataset_name, &c.table_name, &schema_fields(&table), &records).await?;
        self.validate_bq_table().await?;
        Ok(ids)
    }

    /// The load job body (schema from the table, the rest inferred) and
    /// the newline-delimited JSON of the rows.
    fn load_job(
        &self,
        dataset: &str,
        table: &str,
        table_schema: &[Field],
        records: &[Map<String, Value>],
    ) -> Result<(Value, String)> {
        let mut columns: Vec<String> = Vec::new();
        for record in records {
            for key in record.keys() {
                if !columns.contains(key) {
                    columns.push(key.clone());
                }
            }
        }
        let mut fields = Vec::new();
        for column in &columns {
            if let Some(field) = table_schema.iter().find(|f| &f.name == column) {
                fields.push(field.to_json());
                continue;
            }
            let values: Vec<Option<&Value>> = records.iter().map(|r| r.get(column)).collect();
            let (kind, mode) = infer_type(&values)?;
            fields.push(json!({"name": column, "type": kind, "mode": mode}));
        }
        let config = json!({"configuration": {"load": {
            "destinationTable": {"projectId": self.config.project_id, "datasetId": dataset, "tableId": table},
            "sourceFormat": "NEWLINE_DELIMITED_JSON",
            "writeDisposition": "WRITE_APPEND",
            "schema": {"fields": fields},
        }}, "jobReference": {"projectId": self.config.project_id, "location": self.config.location}});
        let mut data = String::new();
        for record in records {
            let row: Map<String, Value> = record
                .iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            data.push_str(&Value::Object(row).to_string());
            data.push('\n');
        }
        Ok((config, data))
    }

    async fn load_rows(
        &self,
        dataset: &str,
        table: &str,
        table_schema: &[Field],
        records: &[Map<String, Value>],
    ) -> Result<()> {
        let (config, data) = self.load_job(dataset, table, table_schema, records)?;
        if data.contains(BOUNDARY) {
            return Err(Error::InvalidInput("the rows contain the upload boundary".into()));
        }
        let body = format!(
            "--{BOUNDARY}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n{config}\r\n--{BOUNDARY}\r\n\
             Content-Type: application/octet-stream\r\n\r\n{data}\r\n--{BOUNDARY}--\r\n"
        );
        let path = format!(
            "/upload/bigquery/v2/projects/{}/jobs?uploadType=multipart",
            encode(&self.config.project_id)
        );
        let reply = self
            .http
            .send_raw(
                "POST",
                &path,
                Some((
                    "multipart/related; boundary=langchain_bigquery_load_8f1d2c7e5b9a4e36",
                    body.into(),
                )),
            )
            .await?;
        let mut job: Value = serde_json::from_slice(&reply.body)
            .map_err(|e| Error::Parse(format!("unexpected bigquery response: {e}")))?;
        let job_id = job.pointer("/jobReference/jobId").and_then(Value::as_str).map(str::to_owned);
        let location =
            job.pointer("/jobReference/location").and_then(Value::as_str).map(str::to_owned);
        // `job.result()`.
        loop {
            if job.pointer("/status/state").and_then(Value::as_str) == Some("DONE") {
                if let Some(error) = job.pointer("/status/errorResult") {
                    let message =
                        error.get("message").and_then(Value::as_str).unwrap_or("load failed");
                    return Err(Error::Provider {
                        provider: PROVIDER.into(),
                        status: None,
                        message: message.to_owned(),
                        retryable: false,
                        retry_after: None,
                    });
                }
                return Ok(());
            }
            let Some(id) = &job_id else {
                return Err(Error::Parse("BigQuery returned no job reference".into()));
            };
            tokio::time::sleep(Duration::from_secs(1)).await;
            let mut path = format!("{}/jobs/{}", self.project_path(), encode(id));
            if let Some(location) = &location {
                path.push_str(&format!("?location={}", encode(location)));
            }
            job = self.http.get_json(&path).await?;
        }
    }

    /// `delete`: rows with these ids (`True` for none).
    pub async fn delete_ids(&self, ids: &[String]) -> Result<bool> {
        if ids.is_empty() {
            return Ok(true);
        }
        let sql = format!(
            "\n                    DELETE FROM `{}` WHERE {}\n                    IN UNNEST(@ids)\n                    ",
            self.full_table_id(),
            self.config.doc_id_field
        );
        let params = vec![array_param(
            "ids",
            "STRING",
            ids.iter().map(|i| Value::String(i.clone())).collect(),
        )];
        self.query(&sql, params).await?;
        Ok(true)
    }

    /// `batch_search`: the query vectors go to a temporary table (expiring
    /// after `expire_hours_temp_table`), searched in one job; results
    /// carry scores but not embeddings.
    pub async fn batch_search(
        &self,
        embeddings: Option<Vec<Vec<f32>>>,
        queries: Option<&[String]>,
        filter: Option<&BigQueryFilter>,
        k: usize,
        expire_hours_temp_table: u64,
        options: Option<&VectorSearchOptions>,
    ) -> Result<Vec<Vec<(Document, f64)>>> {
        let has_embeddings = embeddings.as_ref().is_some_and(|e| !e.is_empty());
        let has_queries = queries.is_some_and(|q| !q.is_empty());
        if !has_embeddings && !has_queries {
            return Err(Error::InvalidInput(
                "At least one of 'embeddings' or 'queries' must be provided.".into(),
            ));
        }
        if embeddings.is_some() && queries.is_some() {
            return Err(Error::InvalidInput(
                "Only one parameter between 'embeddings' or 'queries' must be provided.".into(),
            ));
        }
        let embeddings = match queries {
            Some(queries) => {
                let mut out = Vec::with_capacity(queries.len());
                for q in queries {
                    out.push(self.embeddings.embed_query(q).await?);
                }
                out
            }
            None => embeddings.unwrap_or_default(),
        };
        let temp = self.temp_dataset();
        let table_name =
            format!("{}_{}", self.config.table_name, super::common::fresh_id().replace('-', ""));
        let expires =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default()
                + Duration::from_secs(expire_hours_temp_table * 3600);
        let schema = vec![
            Field {
                name: self.config.embedding_field.clone(),
                field_type: "FLOAT64".into(),
                mode: "REPEATED".into(),
                fields: Vec::new(),
            },
            Field {
                name: "row_num".into(),
                field_type: "INT64".into(),
                mode: "NULLABLE".into(),
                fields: Vec::new(),
            },
        ];
        let body = json!({
            "tableReference": {"projectId": self.config.project_id, "datasetId": temp, "tableId": table_name},
            "schema": {"fields": schema.iter().map(Field::to_json).collect::<Vec<_>>()},
            "expirationTime": expires.as_millis().to_string(),
        });
        self.http.post_json::<Value>(&self.tables_path(&temp), &body).await?;
        let records: Vec<Map<String, Value>> = embeddings
            .iter()
            .enumerate()
            .map(|(i, emb)| {
                let mut m = Map::new();
                m.insert(
                    self.config.embedding_field.clone(),
                    Value::Array(emb.iter().map(|x| decimal(*x)).collect()),
                );
                m.insert("row_num".into(), Value::from(i));
                m
            })
            .collect();
        self.load_rows(&temp, &table_name, &schema, &records).await?;
        let table_ref = format!("{}.{temp}.{table_name}", self.config.project_id);
        let exclude = [self.config.embedding_field.clone()];
        let sql = self
            .create_search_query(
                embeddings.len(),
                filter,
                k,
                Some(&table_ref),
                Some(&exclude),
                options,
            )
            .await?;
        let (_, params) = self.create_filters(filter).await?;
        let (_, rows) = self.query(&sql, params).await?;
        Ok(self
            .create_langchain_documents(rows, k, embeddings.len())
            .into_iter()
            .map(|hits| hits.into_iter().map(|(d, s, _)| (d, s)).collect())
            .collect())
    }

    /// `job_stats`: the `statistics` of a job.
    pub async fn job_stats(&self, job_id: &str) -> Result<Value> {
        let path = format!(
            "{}/jobs/{}?location={}",
            self.project_path(),
            encode(job_id),
            encode(&self.config.location)
        );
        let job: Value = self.http.get_json(&path).await?;
        Ok(job.get("statistics").cloned().unwrap_or(Value::Null))
    }
}

fn num_rows(table: &Value) -> u64 {
    table.get("numRows").and_then(Value::as_str).and_then(|n| n.parse().ok()).unwrap_or(0)
}

fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[async_trait]
impl VectorStore for BigQueryVectorStore {
    /// `add_texts` of the documents; ids are always new (`uuid4().hex`),
    /// as in Python.
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        let (texts, metadatas): (Vec<String>, Vec<Map<String, Value>>) =
            documents.into_iter().map(|d| (d.page_content, d.metadata)).unzip();
        let embs = self.embeddings.embed_documents(&texts).await?;
        self.add_texts_with_embeddings(texts, embs, Some(metadatas)).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.delete_ids(ids).await.map(|_| ())
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.embeddings.embed_query(query).await?;
        self.similarity_search_by_vector(&embedding, k, filter).await
    }

    async fn similarity_search_by_vector(
        &self,
        embedding: &[f32],
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let hits = self.similarity_search_by_vector_with_score(embedding, None, k, None).await?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(hits
            .into_iter()
            .filter(|(d, _)| filter.is_none_or(|keep| keep(d)))
            .map(|(document, score)| ScoredDocument { document, score: score as f32 })
            .collect())
    }

    /// `filter` is a dict of column values, or a string of trusted SQL
    /// (with `allow_raw_sql_filters`).
    async fn similarity_search_with_native_filter(
        &self,
        query: &str,
        k: usize,
        filter: &Value,
    ) -> Result<Vec<ScoredDocument>> {
        let filter = match filter {
            Value::String(sql) => BigQueryFilter::Sql(sql.clone()),
            Value::Object(map) => BigQueryFilter::Dict(map.clone()),
            Value::Null => BigQueryFilter::Dict(Map::new()),
            _ => {
                return Err(Error::InvalidInput(
                    "BigQuery filters are dicts or SQL strings".into(),
                ));
            }
        };
        let hits = self.similarity_search_with_score(query, Some(&filter), k, None).await?;
        #[allow(clippy::cast_possible_truncation)]
        Ok(hits
            .into_iter()
            .map(|(document, score)| ScoredDocument { document, score: score as f32 })
            .collect())
    }

    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let embedding = self.embeddings.embed_query(query).await?;
        let docs = self
            .max_marginal_relevance_search_by_vector(&embedding, k, fetch_k, lambda, None)
            .await?;
        Ok(docs
            .into_iter()
            .filter(|d| filter.is_none_or(|keep| keep(d)))
            .map(|document| ScoredDocument { document, score: 0.0 })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn decodes_rest_rows() {
        let field = |t: &str, m: &str| Field {
            name: "x".into(),
            field_type: t.into(),
            mode: m.into(),
            fields: Vec::new(),
        };
        assert_eq!(decode(&json!("5"), &field("INTEGER", "NULLABLE")), json!(5));
        assert_eq!(decode(&json!("0.5"), &field("FLOAT", "NULLABLE")), json!(0.5));
        assert_eq!(decode(&json!("true"), &field("BOOLEAN", "NULLABLE")), json!(true));
        assert_eq!(
            decode(&json!("1704067200000000"), &field("TIMESTAMP", "NULLABLE")),
            json!("2024-01-01T00:00:00+00:00")
        );
        assert_eq!(
            decode(&json!("-1500"), &field("TIMESTAMP", "NULLABLE")),
            json!("1969-12-31T23:59:59.998500+00:00")
        );
        assert_eq!(
            decode(&json!("1.7040672E9"), &field("TIMESTAMP", "NULLABLE")),
            json!("2024-01-01T00:00:00+00:00")
        );
        assert_eq!(
            decode(&json!("2024-02-29T10:01:02.5"), &field("DATETIME", "NULLABLE")),
            json!("2024-02-29T10:01:02.500000")
        );
        assert_eq!(decode(&json!("10:01:02.000"), &field("TIME", "NULLABLE")), json!("10:01:02"));
        assert_eq!(decode(&json!("2024-02-29"), &field("DATE", "NULLABLE")), json!("2024-02-29"));
        assert_eq!(decode(&json!("{\"a\": [1]}"), &field("JSON", "NULLABLE")), json!({"a": [1]}));
        assert_eq!(decode(&json!("1.50"), &field("NUMERIC", "NULLABLE")), json!("1.50"));
        assert_eq!(
            decode(&json!([{"v": "1.5"}, {"v": "2"}]), &field("FLOAT", "REPEATED")),
            json!([1.5, 2.0])
        );
    }

    #[test]
    fn infers_pandas_types() {
        let (a, b, c) = (json!("s"), json!(1), json!(1.5));
        assert_eq!(infer_type(&[Some(&a)]).unwrap().0, "STRING");
        assert_eq!(infer_type(&[Some(&b), Some(&b)]).unwrap().0, "INTEGER");
        assert_eq!(infer_type(&[Some(&b), None]).unwrap().0, "FLOAT");
        assert_eq!(infer_type(&[Some(&b), Some(&c)]).unwrap().0, "FLOAT");
        let list = json!([0.1, 0.2]);
        assert_eq!(infer_type(&[Some(&list)]).unwrap(), ("FLOAT".into(), "REPEATED".into()));
    }

    #[test]
    fn options_and_python_strings() {
        assert_eq!(BigQueryVectorStore::vector_search_options(None).unwrap(), "{}");
        let options = VectorSearchOptions {
            fraction_lists_to_search: Some(0.1),
            use_brute_force: Some(true),
        };
        assert_eq!(
            BigQueryVectorStore::vector_search_options(Some(&options)).unwrap(),
            r#"{"fraction_lists_to_search": 0.1, "use_brute_force": true}"#
        );
        let bad =
            VectorSearchOptions { fraction_lists_to_search: Some(1.0), use_brute_force: None };
        assert!(BigQueryVectorStore::vector_search_options(Some(&bad)).is_err());
        assert_eq!(py_str(&json!(true)), "True");
        assert_eq!(py_str(&json!(2.0)), "2.0");
    }
}
