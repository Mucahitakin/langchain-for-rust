//! The parts of `azure-cosmos` the vector store uses, over the Cosmos DB
//! REST API in gateway mode: master-key (HMAC) or Entra ID authorization,
//! session tokens, database and container creation, transactional batches,
//! deletes, and queries with the SDK's cross-partition query pipeline.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{
    HttpClient, HttpConfig, RawResponse, RequestSigner, SignableRequest, TokenSource,
};
use serde_json::{Map, Value, json};

use super::session_token::VectorSessionToken;

const PROVIDER: &str = "azure-cosmosdb";
/// `http_constants.Versions.CurrentVersion`.
const API_VERSION: &str = "2020-07-15";
/// `USER_AGENT` of the vector store.
pub(crate) const USER_AGENT: &str = "langchain-azure-cosmosdb-vectorstore";
/// The features `_GetQueryPlanThroughGateway` announces.
const SUPPORTED_QUERY_FEATURES: &str = "Aggregate,CompositeAggregate,Distinct,MultipleOrderBy,\
OffsetAndLimit,OrderBy,Top,NonStreamingOrderBy,HybridSearch,CountIf,WeightedRankFusion";
/// `RRF_CONSTANT` of the hybrid search aggregator.
const RRF_CONSTANT: f64 = 60.0;

/// How requests are authorized.
#[derive(Clone)]
pub enum CosmosCredential {
    /// The account's primary or secondary key (`type=master`).
    Key(SecretString),
    /// Microsoft Entra ID tokens (`type=aad`), for example from
    /// `DefaultAzureCredential` with the scope `https://<account
    /// host>/.default` (the SDK falls back to
    /// `https://cosmos.azure.com/.default`).
    Token(Arc<dyn TokenSource>),
}

impl std::fmt::Debug for CosmosCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Key(_) => f.write_str("Key(..)"),
            Self::Token(_) => f.write_str("Token(..)"),
        }
    }
}

/// `CosmosDBRequestCharge`: the request units of one logical operation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosmosDBRequestCharge {
    /// `operation`, such as `query`.
    pub operation: &'static str,
    /// The summed `x-ms-request-charge`.
    pub request_charge: f64,
    /// The responses that reported a charge.
    pub request_count: u32,
}

/// `CosmosDBRequestChargeCallback`.
pub type CosmosDBRequestChargeCallback = Arc<dyn Fn(CosmosDBRequestCharge) + Send + Sync>;

/// `RequestChargeAccumulator`.
#[derive(Debug, Default)]
pub(crate) struct RequestChargeAccumulator {
    request_charge: f64,
    request_count: u32,
}

impl RequestChargeAccumulator {
    /// `response_hook`.
    fn record(&mut self, response: &RawResponse) {
        let Some(raw) = response.header("x-ms-request-charge") else { return };
        let Ok(charge) = raw.trim().parse::<f64>() else { return };
        if !charge.is_finite() || charge < 0.0 {
            return;
        }
        self.request_charge += charge;
        self.request_count += 1;
    }

    /// `emit`.
    pub(crate) fn emit(
        &self,
        callback: Option<&CosmosDBRequestChargeCallback>,
        operation: &'static str,
    ) {
        let Some(callback) = callback else { return };
        if self.request_count == 0 {
            return;
        }
        let event = CosmosDBRequestCharge {
            operation,
            request_charge: self.request_charge,
            request_count: self.request_count,
        };
        let callback = callback.clone();
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| callback(event))).is_err() {
            tracing::warn!("Cosmos DB request charge callback failed");
        }
    }
}

/// Signs each request as `_get_authorization_header` does.
struct CosmosSigner {
    credential: CosmosCredential,
}

/// `"Thu, 11 Dec 2026 10:00:00 GMT"`, as `email.utils.formatdate(usegmt=True)`.
pub(crate) fn http_date(time: SystemTime) -> String {
    let secs = time.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let days = i64::try_from(secs / 86_400).unwrap_or(0);
    let rem = secs % 86_400;
    let weekday =
        ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"][usize::try_from(days % 7).unwrap_or(0)];
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let months =
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    format!(
        "{weekday}, {day:02} {} {year:04} {:02}:{:02}:{:02} GMT",
        months[usize::try_from(month - 1).unwrap_or(0)],
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok();
            if let Some(b) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `urllib.parse.quote(text, "-_.!~*'()")`.
pub(crate) fn quote(text: &str, safe: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~".contains(&b) || safe.as_bytes().contains(&b) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// The resource type and the resource link of a request path, as
/// `GetPathFromLink` and `GetResourceIdOrFullNameFromLink` give them.
pub(crate) fn resource_of(path: &str) -> (String, String) {
    let decoded = percent_decode(path);
    let segments: Vec<&str> = decoded.split('/').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return (String::new(), String::new());
    }
    if segments.len().is_multiple_of(2) {
        (segments[segments.len() - 2].to_owned(), segments.join("/"))
    } else {
        (segments[segments.len() - 1].to_owned(), segments[..segments.len() - 1].join("/"))
    }
}

/// `__get_authorization_token_using_master_key`, quoted as `GetHeaders`
/// sends it.
pub(crate) fn master_key_authorization(
    key: &str,
    verb: &str,
    resource_type: &str,
    resource_link: &str,
    date: &str,
) -> Result<String> {
    let key = STANDARD
        .decode(key.trim())
        .map_err(|e| Error::Config(format!("the Cosmos DB key is not base64: {e}")))?;
    let text = format!(
        "{}\n{}\n{resource_link}\n{}\n\n",
        verb.to_lowercase(),
        resource_type.to_lowercase(),
        date.to_lowercase()
    );
    let key = aws_lc_rs::hmac::Key::new(aws_lc_rs::hmac::HMAC_SHA256, &key);
    let signature = STANDARD.encode(aws_lc_rs::hmac::sign(&key, text.as_bytes()).as_ref());
    Ok(quote(&format!("type=master&ver=1.0&sig={signature}"), "-_.!~*'()"))
}

#[async_trait]
impl RequestSigner for CosmosSigner {
    async fn sign(&self, request: &SignableRequest<'_>) -> Result<Vec<(String, String)>> {
        let date = http_date(SystemTime::now());
        let authorization = match &self.credential {
            CosmosCredential::Key(key) => {
                let (resource_type, link) = resource_of(request.url.path());
                master_key_authorization(
                    key.expose(),
                    request.method,
                    &resource_type,
                    &link,
                    &date,
                )?
            }
            CosmosCredential::Token(source) => {
                format!("type=aad&ver=1.0&sig={}", source.token().await?.expose())
            }
        };
        Ok(vec![("x-ms-date".into(), date), ("authorization".into(), authorization)])
    }
}

/// Per container, the session token of each partition key range.
type SessionContainer = HashMap<String, HashMap<String, String>>;

/// `CosmosClient` in gateway mode.
#[derive(Clone)]
pub struct CosmosClient {
    http: HttpClient,
    /// The session container: per container (`dbs/../colls/..`), the
    /// session token of each partition key range. `None` unless the
    /// account's default consistency is `Session`.
    session: Arc<Mutex<Option<SessionContainer>>>,
    /// The routing map cache: the partition key ranges of each container,
    /// read once and refreshed when a range is gone (a split).
    routing: Arc<Mutex<HashMap<String, Vec<Value>>>>,
}

impl std::fmt::Debug for CosmosClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CosmosClient").finish_non_exhaustive()
    }
}

/// A query: text and parameters (`{"name": "@x", "value": ...}`).
pub(crate) type QueryBody = Value;

impl CosmosClient {
    /// `CosmosClient(url, credential, user_agent=...)`: reads the database
    /// account to learn its default consistency, as the SDK does.
    pub async fn new(url: &str, credential: CosmosCredential) -> Result<Self> {
        Self::with_http_config(HttpConfig::new(url.trim_end_matches('/')), credential).await
    }

    /// The client with another HTTP configuration (endpoint, retries).
    pub async fn with_http_config(
        config: HttpConfig,
        credential: CosmosCredential,
    ) -> Result<Self> {
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("x-ms-version", API_VERSION)?
            .with_header("user-agent", USER_AGENT)?
            .with_header("cache-control", "no-cache")?
            .with_error_code_header("x-ms-substatus")
            .with_signer(Arc::new(CosmosSigner { credential }));
        let mut client = Self {
            http,
            session: Arc::new(Mutex::new(None)),
            routing: Arc::new(Mutex::new(HashMap::new())),
        };
        let account: Value = client.http.get_json("/").await?;
        let level = account
            .pointer("/userConsistencyPolicy/defaultConsistencyLevel")
            .and_then(Value::as_str);
        if level == Some("Session") {
            client.http = client.http.with_header("x-ms-consistency-level", "Session")?;
            client.session = Arc::new(Mutex::new(Some(HashMap::new())));
        }
        Ok(client)
    }

    /// `SessionContainer.set_session_token`: only replies naming their
    /// container in `x-ms-alt-content-path` (document operations) update
    /// it.
    fn update_session(&self, response: &RawResponse) -> Result<()> {
        let Some(tokens) = response.header("x-ms-session-token") else { return Ok(()) };
        let Some(container) = response.header("x-ms-alt-content-path") else { return Ok(()) };
        // `parse_session_token`.
        let mut parsed = Vec::new();
        for pair in tokens.split(',').filter(|_| !tokens.is_empty()) {
            let parts: Vec<&str> = pair.split(':').collect();
            let [range, value] = parts.as_slice() else { continue };
            let Some(token) = VectorSessionToken::create(value) else {
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: Some(500),
                    message: format!("Could not parse the received session token: {value}"),
                    retryable: false,
                    retry_after: None,
                });
            };
            parsed.push(((*range).to_owned(), token));
        }
        let Ok(mut guard) = self.session.lock() else { return Ok(()) };
        let Some(containers) = guard.as_mut() else { return Ok(()) };
        let map = containers.entry(container_key(container)).or_default();
        for (range, token) in parsed {
            let merged = match map.get(&range).and_then(|old| VectorSessionToken::create(old)) {
                Some(old) => token.merge(&old)?.session_token,
                None => token.session_token,
            };
            map.insert(range, merged);
        }
        Ok(())
    }

    /// `SessionContainer.get_session_token` for a range, or (with no range)
    /// the compound token of every range of the container.
    fn session_token(&self, container: &str, range: Option<&str>) -> Option<String> {
        let guard = self.session.lock().ok()?;
        let map = guard.as_ref()?.get(&container_key(container))?;
        match range {
            Some(range) => map.get(range).map(|t| format!("{range}:{t}")),
            None if map.is_empty() => None,
            None => {
                let mut tokens: Vec<String> = map.iter().map(|(r, t)| format!("{r}:{t}")).collect();
                tokens.sort();
                Some(tokens.join(","))
            }
        }
    }

    pub(crate) async fn send(
        &self,
        method: &str,
        path: &str,
        body: Option<(&'static str, Vec<u8>)>,
        headers: &[(&'static str, String)],
    ) -> Result<RawResponse> {
        let mut http = self.http.clone();
        for (name, value) in headers {
            http = http.with_header(name, value)?;
        }
        let response = http.send_raw(method, path, body.map(|(ct, b)| (ct, b.into()))).await?;
        self.update_session(&response)?;
        Ok(response)
    }

    async fn json(response: RawResponse) -> Result<Value> {
        if response.body.iter().all(u8::is_ascii_whitespace) {
            return Ok(Value::Null);
        }
        serde_json::from_slice(&response.body)
            .map_err(|e| Error::Parse(format!("unexpected Cosmos DB response: {e}")))
    }

    /// `create_database_if_not_exists`.
    pub(crate) async fn create_database_if_not_exists(
        &self,
        id: &str,
        properties: &Map<String, Value>,
    ) -> Result<()> {
        match self.send("GET", &format!("/dbs/{}", quote(id, "")), None, &[]).await {
            Ok(_) => return Ok(()),
            Err(Error::Provider { status: Some(404), .. }) => {}
            Err(e) => return Err(e),
        }
        let mut headers = Vec::new();
        if let Some(throughput) = properties.get("offer_throughput").filter(|v| !v.is_null()) {
            headers.push(("x-ms-offer-throughput", value_text(throughput)));
        }
        let body = to_vec(&json!({"id": id}))?;
        self.send("POST", "/dbs", Some(("application/json", body)), &headers).await.map(|_| ())
    }

    /// `create_container_if_not_exists`: returns the container's properties.
    pub(crate) async fn create_container_if_not_exists(
        &self,
        database: &str,
        id: &str,
        body: Value,
        offer_throughput: Option<&Value>,
    ) -> Result<Value> {
        let path = format!("/dbs/{}/colls/{}", quote(database, ""), quote(id, ""));
        match self.send("GET", &path, None, &[]).await {
            Ok(response) => return Self::json(response).await,
            Err(Error::Provider { status: Some(404), .. }) => {}
            Err(e) => return Err(e),
        }
        let mut headers = Vec::new();
        if let Some(throughput) = offer_throughput.filter(|v| !v.is_null()) {
            headers.push(("x-ms-offer-throughput", value_text(throughput)));
        }
        let body = to_vec(&body)?;
        let path = format!("/dbs/{}/colls", quote(database, ""));
        Self::json(self.send("POST", &path, Some(("application/json", body)), &headers).await?)
            .await
    }

    /// `execute_item_batch` of `create` operations.
    pub(crate) async fn create_batch(
        &self,
        container: &str,
        items: &[Value],
        partition_key: &Value,
        definition: Option<&Value>,
    ) -> Result<()> {
        let operations: Vec<Value> = items
            .iter()
            .map(|item| json!({"operationType": "Create", "resourceBody": item}))
            .collect();
        let headers = [
            ("x-ms-cosmos-is-batch-request", "True".to_owned()),
            ("x-ms-cosmos-batch-atomic", "True".to_owned()),
            ("x-ms-cosmos-batch-continue-on-error", "False".to_owned()),
            ("x-ms-documentdb-partitionkey", pk_header(partition_key)),
        ];
        let mut headers = headers.to_vec();
        // A batch may read, so it carries the token of the range holding
        // the partition key (and of its parents, after a split).
        if let Some(token) = self.pk_session_token(container, definition, partition_key).await? {
            headers.push(("x-ms-session-token", token));
        }
        let body = to_vec(&operations)?;
        let path = format!("{container}/docs");
        let reply =
            Self::json(self.send("POST", &path, Some(("application/json", body)), &headers).await?)
                .await?;
        for (index, result) in reply.as_array().into_iter().flatten().enumerate() {
            let status = result.get("statusCode").and_then(Value::as_u64).unwrap_or(200);
            if status >= 400 && status != 424 {
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: u16::try_from(status).ok(),
                    message: format!(
                        "There was an error in the transactional batch on index {index}. Error \
                         message: {}",
                        result.get("message").map(value_text).unwrap_or_default()
                    ),
                    retryable: false,
                    retry_after: None,
                });
            }
        }
        Ok(())
    }

    /// `delete_item`.
    pub(crate) async fn delete_item(
        &self,
        container: &str,
        id: &str,
        partition_key: &Value,
    ) -> Result<()> {
        let path = format!("{container}/docs/{}", quote(id, ""));
        let headers = [("x-ms-documentdb-partitionkey", pk_header(partition_key))];
        self.send("DELETE", &path, None, &headers).await.map(|_| ())
    }

    /// One page of a query (`QueryFeed`), against one partition key range
    /// or the whole container.
    async fn query_page(
        &self,
        container: &str,
        query: &QueryBody,
        range: Option<&str>,
        continuation: Option<&str>,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<(Vec<Value>, Option<String>)> {
        let mut headers = vec![
            ("x-ms-documentdb-isquery", "true".to_owned()),
            ("x-ms-documentdb-query-enablecrosspartition", "True".to_owned()),
        ];
        if let Some(range) = range {
            headers.push(("x-ms-documentdb-partitionkeyrangeid", range.to_owned()));
        }
        if let Some(continuation) = continuation {
            headers.push(("x-ms-continuation", continuation.to_owned()));
        }
        if let Some(token) = self.session_token(container, range) {
            headers.push(("x-ms-session-token", token));
        }
        let body = to_vec(query)?;
        let response = self
            .send(
                "POST",
                &format!("{container}/docs"),
                Some(("application/query+json", body)),
                &headers,
            )
            .await?;
        charge.record(&response);
        let next =
            response.header("x-ms-continuation").map(str::to_owned).filter(|c| !c.is_empty());
        let reply = Self::json(response).await?;
        let items = reply.get("Documents").and_then(Value::as_array).cloned().unwrap_or_default();
        Ok((items, next))
    }

    /// `_GetQueryPlanThroughGateway`.
    async fn query_plan(&self, container: &str, query: &QueryBody) -> Result<Value> {
        let mut headers = vec![
            ("x-ms-cosmos-is-query-plan-request", "True".to_owned()),
            ("x-ms-cosmos-supported-query-features", SUPPORTED_QUERY_FEATURES.to_owned()),
            ("x-ms-cosmos-query-version", "1.0".to_owned()),
        ];
        // A query plan is a read: it carries the container's compound token.
        if let Some(token) = self.session_token(container, None) {
            headers.push(("x-ms-session-token", token));
        }
        let body = to_vec(query)?;
        Self::json(
            self.send(
                "POST",
                &format!("{container}/docs"),
                Some(("application/json", body)),
                &headers,
            )
            .await?,
        )
        .await
    }

    /// The session token for a partition key value: its effective
    /// partition key, the range holding it, then the token of the range
    /// or of its parents.
    async fn pk_session_token(
        &self,
        container: &str,
        definition: Option<&Value>,
        partition_key: &Value,
    ) -> Result<Option<String>> {
        let has_tokens = self.session.lock().ok().is_some_and(|guard| {
            guard
                .as_ref()
                .and_then(|m| m.get(&container_key(container)))
                .is_some_and(|t| !t.is_empty())
        });
        let Some(definition) = definition.filter(|_| has_tokens) else { return Ok(None) };
        let Some(epk) = effective_partition_key(definition, partition_key) else {
            return Ok(None);
        };
        let ranges = self.partition_key_ranges(container, false).await?;
        // `_Range` and the routing map compare upper-cased keys.
        let epk = epk.to_uppercase();
        let Some(range) = ranges.iter().find(|r| {
            text(r, "minInclusive").to_uppercase() <= epk
                && epk < text(r, "maxExclusive").to_uppercase()
        }) else {
            return Ok(None);
        };
        let id = text(range, "id").to_owned();
        let mut ids: Vec<String> = range
            .get("parents")
            .and_then(Value::as_array)
            .map(|p| p.iter().filter_map(|v| v.as_str().map(str::to_owned)).collect())
            .unwrap_or_default();
        ids.push(id.clone());
        let Ok(guard) = self.session.lock() else { return Ok(None) };
        let Some(tokens) = guard.as_ref().and_then(|m| m.get(&container_key(container))) else {
            return Ok(None);
        };
        // `_resolve_partition_local_session_token`; a token that does not
        // parse resolves to none.
        let mut token: Option<String> = None;
        for t in ids.iter().filter_map(|i| tokens.get(i)) {
            token = Some(match token {
                None => t.clone(),
                Some(m) => {
                    let (Some(a), Some(b)) =
                        (VectorSessionToken::create(&m), VectorSessionToken::create(t))
                    else {
                        return Ok(None);
                    };
                    a.merge(&b)?.session_token
                }
            });
        }
        Ok(token.map(|t| format!("{id}:{t}")))
    }

    /// `_ReadPartitionKeyRanges`, without the ranges split into children,
    /// from the routing map cache unless `refresh`.
    async fn partition_key_ranges(&self, container: &str, refresh: bool) -> Result<Vec<Value>> {
        if !refresh
            && let Some(ranges) = self.routing.lock().ok().and_then(|m| m.get(container).cloned())
        {
            return Ok(ranges);
        }
        let mut ranges = Vec::new();
        let mut continuation: Option<String> = None;
        loop {
            let mut headers = Vec::new();
            if let Some(c) = &continuation {
                headers.push(("x-ms-continuation", c.clone()));
            }
            let response =
                self.send("GET", &format!("{container}/pkranges"), None, &headers).await?;
            continuation =
                response.header("x-ms-continuation").map(str::to_owned).filter(|c| !c.is_empty());
            let reply = Self::json(response).await?;
            ranges.extend(
                reply
                    .get("PartitionKeyRanges")
                    .and_then(Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
            );
            if continuation.is_none() {
                break;
            }
        }
        let parents: Vec<String> = ranges
            .iter()
            .flat_map(|r| r.get("parents").and_then(Value::as_array).cloned().unwrap_or_default())
            .filter_map(|p| p.as_str().map(str::to_owned))
            .collect();
        ranges.retain(|r| {
            r.get("id").and_then(Value::as_str).is_some_and(|id| !parents.iter().any(|p| p == id))
        });
        ranges.sort_by(|a, b| text(a, "minInclusive").cmp(text(b, "minInclusive")));
        if let Ok(mut cache) = self.routing.lock() {
            cache.insert(container.to_owned(), ranges.clone());
        }
        Ok(ranges)
    }

    /// `get_overlapping_ranges`.
    async fn overlapping_ranges(
        &self,
        container: &str,
        query_ranges: &[Value],
        refresh: bool,
    ) -> Result<Vec<Value>> {
        let ranges = self.partition_key_ranges(container, refresh).await?;
        Ok(ranges
            .into_iter()
            .filter(|r| {
                let (min, max) = (text(r, "minInclusive"), text(r, "maxExclusive"));
                query_ranges.iter().any(|q| {
                    let (qmin, qmax) = (text(q, "min"), text(q, "max"));
                    let max_incl =
                        q.get("isMaxInclusive").and_then(Value::as_bool).unwrap_or(false);
                    let starts_before_end = min < qmax || (min == qmax && max_incl);
                    // The range's end is exclusive.
                    let ends_after_start = qmin < max;
                    starts_before_end && ends_after_start
                })
            })
            .collect())
    }

    /// `query_items(query, parameters, enable_cross_partition_query=True)`,
    /// read to the end.
    pub(crate) async fn query_items(
        &self,
        container: &str,
        query: &str,
        parameters: Vec<Value>,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Vec<Value>> {
        let body = json!({"query": query, "parameters": parameters});
        let mut producer = Producer::new(body.clone(), None);
        let mut items = Vec::new();
        let direct = async {
            while let Some(item) = producer.next(self, container, charge).await? {
                items.push(item);
            }
            Ok::<_, Error>(())
        }
        .await;
        match direct {
            Ok(()) => Ok(items),
            Err(Error::Provider { status: Some(400), message, .. })
                if message.starts_with("1004") =>
            {
                self.query_with_plan(container, body, charge).await
            }
            Err(Error::Provider { status: Some(500), .. })
                if ["RRF", "FullTextContains", "FullTextScore"]
                    .iter()
                    .any(|k| query.contains(k)) =>
            {
                self.query_with_plan(container, body, charge).await
            }
            Err(e) => Err(e),
        }
    }

    /// The overlapping ranges of the query ranges, or every range.
    async fn target_ranges(
        &self,
        container: &str,
        query_ranges: Option<&[Value]>,
        refresh: bool,
    ) -> Result<Vec<Value>> {
        match query_ranges {
            Some(q) => self.overlapping_ranges(container, q, refresh).await,
            None => self.partition_key_ranges(container, refresh).await,
        }
    }

    /// The producers of `queries` over the target ranges that have items,
    /// as the non-streaming `ORDER BY` and the hybrid search aggregators
    /// start them: when a range is gone, the list is replaced by
    /// producers over the refreshed ranges (a second split fails), and
    /// the producers not yet peeked are still added after them, as the
    /// SDK's loop does.
    async fn peek_all(
        &self,
        container: &str,
        queries: &[Value],
        query_ranges: Option<&[Value]>,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Vec<Producer>> {
        let ranges = self.target_ranges(container, query_ranges, false).await?;
        let mut out = Vec::new();
        for query in queries {
            for range in &ranges {
                let mut producer = Producer::for_range(query.clone(), range, None);
                match producer.peek(self, container, charge).await {
                    Ok(Some(_)) => out.push(producer),
                    Ok(None) => {}
                    Err(e) if is_gone(&e) => {
                        let fresh = self.target_ranges(container, query_ranges, true).await?;
                        out = Vec::new();
                        for query in queries {
                            for range in &fresh {
                                let mut producer = Producer::for_range(query.clone(), range, None);
                                if producer.peek(self, container, charge).await?.is_some() {
                                    out.push(producer);
                                }
                            }
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        Ok(out)
    }

    /// `_get_replacement_producers`: producers over the refreshed ranges
    /// that overlap a gone one, resuming at its continuation.
    async fn replacements(&self, container: &str, failed: &Producer) -> Result<Vec<Producer>> {
        let range = json!({
            "min": failed.min_inclusive,
            "max": failed.max_exclusive,
            "isMinInclusive": true,
            "isMaxInclusive": false,
        });
        let ranges = self.overlapping_ranges(container, &[range], true).await?;
        Ok(ranges
            .iter()
            .map(|r| Producer::for_range(failed.query.clone(), r, failed.continuation.clone()))
            .collect())
    }

    /// `_rebuild_priority_queue`: peeks each producer, replacing one whose
    /// range is gone (three times at most) and dropping finished ones.
    async fn rebuild_queue(
        &self,
        container: &str,
        producers: Vec<Producer>,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Vec<Producer>> {
        let mut pending: VecDeque<(Producer, u32)> =
            producers.into_iter().map(|p| (p, 0)).collect();
        let mut out = Vec::new();
        while let Some((mut producer, retries)) = pending.pop_front() {
            match producer.peek(self, container, charge).await {
                Ok(Some(_)) => out.push(producer),
                Ok(None) => {}
                Err(e) if is_gone(&e) && retries < 3 => {
                    let replacements = self.replacements(container, &producer).await?;
                    for replacement in replacements.into_iter().rev() {
                        pending.push_front((replacement, retries + 1));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        Ok(out)
    }

    /// `_create_execution_context_with_query_plan` and the pipeline.
    async fn query_with_plan(
        &self,
        container: &str,
        query: QueryBody,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Vec<Value>> {
        let plan = self.query_plan(container, &query).await?;
        let info = plan.get("queryInfo").cloned().unwrap_or(Value::Null);
        let number = |key: &str| info.get(key).and_then(Value::as_u64);
        let (top, limit, offset) = (number("top"), number("limit"), number("offset"));
        let order_by: Vec<String> = info
            .get("orderBy")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|o| o.as_str().map(str::to_owned)).collect())
            .unwrap_or_default();
        let has_aggregates =
            info.get("aggregates").and_then(Value::as_array).is_some_and(|a| !a.is_empty());
        if has_aggregates && !info.get("hasSelectValue").and_then(Value::as_bool).unwrap_or(false) {
            return Err(Error::Provider {
                provider: PROVIDER.into(),
                status: Some(400),
                message:
                    "Cross partition query only supports 'VALUE <AggregateFunc>' for aggregates"
                        .into(),
                retryable: false,
                retry_after: None,
            });
        }
        let query_ranges =
            plan.get("queryRanges").and_then(Value::as_array).cloned().unwrap_or_default();
        let rewritten = info.get("rewrittenQuery").and_then(Value::as_str).map(|q| {
            let mut body = query.clone();
            body["query"] =
                Value::String(q.replace("{documentdb-formattableorderbyquery-filter}", "true"));
            body
        });
        let partitioned_query = rewritten.unwrap_or_else(|| query.clone());
        let items: Vec<Value> = if info
            .get("hasNonStreamingOrderBy")
            .and_then(Value::as_bool)
            .unwrap_or(false)
        {
            let total = top.unwrap_or(0);
            let total = if total == 0 { limit.unwrap_or(0) + offset.unwrap_or(0) } else { total };
            if total == 0 {
                return Err(Error::InvalidInput(
                    "Executing a vector search query without TOP or LIMIT can consume many RUs very \
                     fast and have long runtimes. Please ensure you are using one of the two \
                     filters with your vector search query."
                        .into(),
                ));
            }
            if total > env_limit("AZURE_COSMOS_MAX_ITEM_BUFFER_VECTOR_SEARCH", 50_000) {
                return Err(Error::InvalidInput(
                    "Executing a vector search query with more items than the max is not allowed. \
                     Please ensure you are using a limit smaller than the max, or change the max."
                        .into(),
                ));
            }
            let producers = self
                .peek_all(
                    container,
                    std::slice::from_ref(&partitioned_query),
                    Some(&query_ranges),
                    charge,
                )
                .await?;
            let descending = order_by.first().is_some_and(|o| o == "Descending");
            let lt = |a: &Value, b: &Value| {
                let first =
                    |v: &Value| v.pointer("/orderByItems/0").cloned().unwrap_or(Value::Null);
                let mut res = compare_order_by_item(&first(a), &first(b));
                if res != std::cmp::Ordering::Equal && descending {
                    res = res.reverse();
                }
                res == std::cmp::Ordering::Less
            };
            let mut heap: Vec<Value> = Vec::new();
            let pq_size = usize::try_from(total).unwrap_or(usize::MAX);
            for mut producer in producers {
                while let Some(item) = producer.next(self, container, charge).await? {
                    heap_push(&mut heap, item, &lt);
                }
                if heap.len() > pq_size {
                    let mut new_heap = Vec::with_capacity(pq_size);
                    for _ in 0..pq_size {
                        if let Some(item) = heap_pop(&mut heap, &lt) {
                            new_heap.push(item);
                        }
                    }
                    heap = new_heap;
                }
            }
            let mut out = Vec::new();
            while let Some(item) = heap_pop(&mut heap, &lt) {
                out.push(item.get("payload").cloned().unwrap_or(Value::Null));
            }
            out
        } else if let Some(hybrid) = plan
            .get("hybridSearchQueryInfo")
            .filter(|h| !h.is_null() && h.as_object().is_some_and(|o| !o.is_empty()))
        {
            let take = hybrid.get("take").and_then(Value::as_u64).unwrap_or(0);
            if take == 0 {
                return Err(Error::InvalidInput(
                    "Executing a hybrid search query without TOP or LIMIT can consume many RUs \
                     very fast and have long runtimes. Please ensure you are using one of the two \
                     filters with your hybrid search query."
                        .into(),
                ));
            }
            if take > env_limit("AZURE_COSMOS_HYBRID_SEARCH_MAX_ITEMS", 1000) {
                return Err(Error::InvalidInput(
                    "Executing a hybrid search query with more items than the max is not allowed. \
                     Please ensure you are using a limit smaller than the max, or change the max."
                        .into(),
                ));
            }
            let parameters = query.get("parameters").cloned();
            self.hybrid_search(container, hybrid.clone(), parameters, &query_ranges, charge).await?
        } else {
            let ranges = self.overlapping_ranges(container, &query_ranges, false).await?;
            let producers: Vec<Producer> = ranges
                .iter()
                .map(|range| Producer::for_range(partitioned_query.clone(), range, None))
                .collect();
            let producers = self.rebuild_queue(container, producers, charge).await?;
            let order = order_by.clone();
            let lt = move |a: &Producer, b: &Producer| {
                producer_cmp(a, b, &order) == std::cmp::Ordering::Less
            };
            let mut heap: Vec<Producer> = Vec::new();
            for producer in producers {
                validate_against(&heap, &producer, &order_by)?;
                heap_push(&mut heap, producer, &lt);
            }
            let mut out = Vec::new();
            while let Some(mut producer) = heap_pop(&mut heap, &lt) {
                let Some(item) = producer.next(self, container, charge).await? else { continue };
                out.push(if order_by.is_empty() {
                    item
                } else {
                    item.get("payload").cloned().unwrap_or(Value::Null)
                });
                match producer.peek(self, container, charge).await {
                    Ok(Some(_)) => {
                        validate_against(&heap, &producer, &order_by)?;
                        heap_push(&mut heap, producer, &lt);
                    }
                    Ok(None) => {}
                    // A split while iterating: the producer is replaced by
                    // its children and the queue rebuilt.
                    Err(e) if is_gone(&e) => {
                        let mut contexts = std::mem::take(&mut heap);
                        contexts.extend(self.replacements(container, &producer).await?);
                        for producer in self.rebuild_queue(container, contexts, charge).await? {
                            validate_against(&heap, &producer, &order_by)?;
                            heap_push(&mut heap, producer, &lt);
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
            out
        };
        super::pipeline::apply(items, &info)
    }

    /// `_HybridSearchContextAggregator._run_hybrid_search`.
    async fn hybrid_search(
        &self,
        container: &str,
        info: Value,
        parameters: Option<Value>,
        query_ranges: &[Value],
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Vec<Value>> {
        let attach = |query: &Value| -> Value {
            match (query, &parameters) {
                (_, None) => query.clone(),
                (Value::Object(map), Some(p)) => {
                    let mut map = map.clone();
                    map.entry("parameters").or_insert_with(|| p.clone());
                    Value::Object(map)
                }
                (q, Some(p)) => json!({"query": q, "parameters": p}),
            }
        };
        let parameters_present =
            parameters.as_ref().is_some_and(|p| p.as_array().is_none_or(|a| !a.is_empty()));
        let component_infos =
            info.get("componentQueryInfos").and_then(Value::as_array).cloned().unwrap_or_default();
        let mut statistics: Option<Value> = None;
        if info.get("requiresGlobalStatistics").and_then(Value::as_bool).unwrap_or(false) {
            let raw = info.get("globalStatisticsQuery").cloned().unwrap_or(Value::Null);
            let query = as_body(&if parameters_present { attach(&raw) } else { raw });
            let mut aggregate = json!({"documentCount": 0, "fullTextStatistics": null});
            for producer in self.peek_all(container, &[query], None, charge).await? {
                if let Some(first) = producer.buffer.front() {
                    aggregate_statistics(&mut aggregate, first);
                }
            }
            statistics = Some(aggregate);
        }
        let component_count = component_infos.len();
        let queries: Vec<Value> = component_infos
            .iter()
            .map(|component| {
                let rewritten = component.get("rewrittenQuery").cloned().unwrap_or(Value::Null);
                let rewritten = if parameters_present { attach(&rewritten) } else { rewritten };
                match &statistics {
                    Some(stats) => {
                        let formatted = format_component_query(&rewritten, stats, component_count);
                        if parameters_present { attach(&formatted) } else { formatted }
                    }
                    None => rewritten,
                }
            })
            .collect();
        let bodies: Vec<Value> = queries.iter().map(as_body).collect();
        let started = self.peek_all(container, &bodies, Some(query_ranges), charge).await?;
        let producers = started.len();
        let mut drained = Vec::new();
        for mut producer in started {
            // `peek()` and the rest of the first page only.
            drained.extend(producer.buffer.drain(..));
        }
        if producers > 1 {
            let mut order: Vec<String> = Vec::new();
            let mut unique: HashMap<String, Value> = HashMap::new();
            for result in drained {
                let rid = text(&result, "_rid").to_owned();
                if !unique.contains_key(&rid) {
                    order.push(rid.clone());
                }
                unique.insert(rid, result);
            }
            drained = order.into_iter().filter_map(|rid| unique.remove(&rid)).collect();
            rank_results(&mut drained, &info)?;
        }
        let skip =
            usize::try_from(info.get("skip").and_then(Value::as_u64).unwrap_or(0)).unwrap_or(0);
        let take =
            usize::try_from(info.get("take").and_then(Value::as_u64).unwrap_or(0)).unwrap_or(0);
        Ok(drained
            .into_iter()
            .skip(skip)
            .take(take)
            .map(|item| item.pointer("/payload/payload").cloned().unwrap_or(Value::Null))
            .collect())
    }
}

/// The session container's key of a container link.
fn container_key(container: &str) -> String {
    percent_decode(container.trim_matches('/'))
}

/// `_partition_range_is_gone`: HTTP 410 with sub-status 1002.
fn is_gone(error: &Error) -> bool {
    matches!(error, Error::Provider { status: Some(410), message, .. } if message.starts_with("1002"))
}

/// MurmurHash3 x64 128 (`_murmurhash3_128`) with seed 0: the low and
/// the high halves.
pub(crate) fn murmurhash3_128(data: &[u8]) -> (u64, u64) {
    const C1: u64 = 0x87c3_7b91_1142_53d5;
    const C2: u64 = 0x4cf5_ad43_2745_937f;
    let fmix = |mut k: u64| {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51_afd7_ed55_8ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
        k ^ (k >> 33)
    };
    let (mut h1, mut h2) = (0u64, 0u64);
    let (blocks, tail) = data.as_chunks::<16>();
    for block in blocks {
        let mut a = [0u8; 8];
        a.copy_from_slice(&block[..8]);
        let mut b = [0u8; 8];
        b.copy_from_slice(&block[8..]);
        let k1 = u64::from_le_bytes(a).wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dc_e729);
        let k2 = u64::from_le_bytes(b).wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x3849_5ab5);
    }
    let mut k1 = 0u64;
    let mut k2 = 0u64;
    for (i, byte) in tail.iter().enumerate() {
        if i < 8 {
            k1 |= u64::from(*byte) << (8 * i);
        } else {
            k2 |= u64::from(*byte) << (8 * (i - 8));
        }
    }
    if tail.len() > 8 {
        h2 ^= k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    let len = data.len() as u64;
    h1 ^= len;
    h2 ^= len;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    (h1, h2)
}

/// `_write_for_hashing_v2` of one component.
fn write_for_hashing_v2(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Bool(true) => out.push(0x03),
        Value::Bool(false) => out.push(0x02),
        Value::Null => out.push(0x01),
        // `{}` is the absent value: Undefined.
        Value::Object(map) if map.is_empty() => out.push(0x00),
        Value::Number(n) => {
            out.push(0x05);
            out.extend_from_slice(&n.as_f64().unwrap_or(0.0).to_le_bytes());
        }
        Value::String(s) => {
            out.push(0x08);
            out.extend_from_slice(s.as_bytes());
            out.push(0xFF);
        }
        _ => {}
    }
}

/// The hash of a component as an effective partition key: the 16 bytes
/// reversed, the two top bits cleared, in upper-case hex.
fn epk_hash(bytes: &[u8]) -> String {
    let (low, high) = murmurhash3_128(bytes);
    let mut hash: Vec<u8> = low.to_le_bytes().into_iter().chain(high.to_le_bytes()).collect();
    hash.reverse();
    hash[0] &= 0x3F;
    hash.iter().map(|b| format!("{b:02X}")).collect()
}

/// `PartitionKey._get_effective_partition_key_string` for V2 `Hash` and
/// `MultiHash` definitions and V1 `Hash` ones; `None` for other kinds.
pub(crate) fn effective_partition_key(definition: &Value, value: &Value) -> Option<String> {
    let components: Vec<Value> = match value {
        Value::Array(items) => items.clone(),
        other => vec![other.clone()],
    };
    if components.is_empty() {
        return Some(String::new());
    }
    let kind = definition.get("kind").and_then(Value::as_str).unwrap_or("Hash");
    let version = definition.get("version").and_then(Value::as_u64).unwrap_or(1);
    match kind {
        "MultiHash" => Some(
            components
                .iter()
                .map(|c| {
                    let mut bytes = Vec::new();
                    write_for_hashing_v2(c, &mut bytes);
                    epk_hash(&bytes)
                })
                .collect(),
        ),
        "Hash" if version == 2 => {
            let mut bytes = Vec::new();
            for c in &components {
                write_for_hashing_v2(c, &mut bytes);
            }
            Some(epk_hash(&bytes))
        }
        "Hash" => Some(effective_partition_key_v1(&components)),
        _ => None,
    }
}

/// MurmurHash3 x86 32 (`murmurhash3_32`) with seed 0.
pub(crate) fn murmurhash3_32(data: &[u8]) -> u32 {
    const C1: u32 = 0xcc9e_2d51;
    const C2: u32 = 0x1b87_3593;
    let mut h1 = 0u32;
    let (blocks, tail) = data.as_chunks::<4>();
    for block in blocks {
        let k1 = u32::from_le_bytes(*block).wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let mut k1 = 0u32;
    for (i, byte) in tail.iter().enumerate() {
        k1 ^= u32::from(*byte) << (8 * i);
    }
    if !tail.is_empty() {
        h1 ^= k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
    }
    #[allow(clippy::cast_possible_truncation)]
    let len = data.len() as u32;
    h1 ^= len;
    h1 ^= h1 >> 16;
    h1 = h1.wrapping_mul(0x85eb_ca6b);
    h1 ^= h1 >> 13;
    h1 = h1.wrapping_mul(0xc2b2_ae35);
    h1 ^ (h1 >> 16)
}

/// A JSON integer (not a bool) as Python's `int`.
fn json_int(value: &Value) -> Option<i128> {
    let Value::Number(n) = value else { return None };
    n.as_i64().map(i128::from).or_else(|| n.as_u64().map(i128::from))
}

/// `_truncate_for_v1_hashing` after `_normalize_undefined_component`:
/// strings to their first 100 characters, `{}` to Undefined.
fn truncate_v1(value: &Value) -> Value {
    match value {
        Value::String(s) => Value::String(s.chars().take(100).collect()),
        other => other.clone(),
    }
}

/// `_UInt64.encode_double_as_uint64`.
fn encode_double_as_uint64(value: f64) -> u64 {
    let bits = value.to_bits();
    const MASK: u64 = 0x8000_0000_0000_0000;
    if bits < MASK { bits ^ MASK } else { bits.wrapping_neg() }
}

/// `_write_for_binary_encoding_v1` of a number.
fn write_number_v1(value: f64, out: &mut Vec<u8>) {
    out.push(0x05);
    let mut payload = encode_double_as_uint64(value);
    out.push((payload >> 56) as u8);
    payload <<= 8;
    let mut byte_to_write = 0u8;
    let mut first_iteration = true;
    while payload != 0 {
        if first_iteration {
            first_iteration = false;
        } else {
            out.push(byte_to_write);
        }
        byte_to_write = ((payload >> 56) as u8) | 0x01;
        payload <<= 7;
    }
    out.push(byte_to_write & 0xFE);
}

/// `_write_for_binary_encoding_v1` of a component; `None` writes nothing.
#[allow(clippy::cast_precision_loss)]
fn write_binary_v1(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Bool(b) => out.push(if *b { 0x03 } else { 0x02 }),
        Value::Number(n) => {
            let number = json_int(value).map_or_else(|| n.as_f64().unwrap_or(0.0), |i| i as f64);
            write_number_v1(number, out);
        }
        Value::String(s) => {
            out.push(0x08);
            let bytes = s.as_bytes();
            let short_string = bytes.len() <= 100;
            let count = if short_string { bytes.len() } else { 101 };
            out.extend(bytes[..count].iter().map(|b| b.wrapping_add(1)));
            if short_string {
                out.push(0x00);
            }
        }
        Value::Object(map) if map.is_empty() => out.push(0x00),
        _ => {}
    }
}

/// `_get_effective_partition_key_for_hash_partitioning` (Hash V1): the
/// MurmurHash3 32 of the components (integers as their `UInt32` float,
/// strings ending in 0x00), then the hash and the components in the V1
/// binary encoding, as lower-case hex.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn effective_partition_key_v1(components: &[Value]) -> String {
    let truncated: Vec<Value> = components.iter().map(truncate_v1).collect();
    let mut bytes = Vec::new();
    for component in &truncated {
        match component {
            Value::Bool(true) => bytes.push(0x03),
            Value::Bool(false) => bytes.push(0x02),
            Value::Null => bytes.push(0x01),
            Value::Object(map) if map.is_empty() => bytes.push(0x00),
            Value::Number(n) => {
                let number = match json_int(component) {
                    // `float(int(_UInt32(component)))`.
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    Some(i) => f64::from(i as u32),
                    None => n.as_f64().unwrap_or(0.0),
                };
                bytes.push(0x05);
                bytes.extend_from_slice(&number.to_le_bytes());
            }
            Value::String(s) => {
                bytes.push(0x08);
                bytes.extend_from_slice(s.as_bytes());
                bytes.push(0x00);
            }
            _ => {}
        }
    }
    let hash = f64::from(murmurhash3_32(&bytes));
    let mut out = Vec::new();
    write_number_v1(hash, &mut out);
    for component in &truncated {
        write_binary_v1(component, &mut out);
    }
    out.iter().map(|b| format!("{b:02x}")).collect()
}

fn to_vec(value: &impl serde::Serialize) -> Result<Vec<u8>> {
    serde_json::to_vec(value).map_err(|e| Error::InvalidInput(format!("cannot encode JSON: {e}")))
}

fn as_body(query: &Value) -> Value {
    match query {
        Value::String(q) => json!({"query": q}),
        other => other.clone(),
    }
}

fn env_limit(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or_default()
}

/// A JSON value as Python's `str` would print a header value.
fn value_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// The `x-ms-documentdb-partitionkey` header: `json.dumps([value])`.
pub(crate) fn pk_header(value: &Value) -> String {
    langchain_core::messages::python_json_dumps(&Value::Array(vec![value.clone()]))
}

/// `_aggregate_global_statistics` for one range's first item.
fn aggregate_statistics(aggregate: &mut Value, item: &Value) {
    let count = aggregate["documentCount"].as_i64().unwrap_or(0)
        + item.get("documentCount").and_then(Value::as_i64).unwrap_or(0);
    aggregate["documentCount"] = json!(count);
    let current = item.get("fullTextStatistics").cloned().unwrap_or(Value::Null);
    if aggregate["fullTextStatistics"].is_null() {
        aggregate["fullTextStatistics"] = current;
        return;
    }
    let Some(all) = aggregate["fullTextStatistics"].as_array_mut() else { return };
    for (all_stats, curr) in all.iter_mut().zip(current.as_array().into_iter().flatten()) {
        let total = all_stats["totalWordCount"].as_i64().unwrap_or(0)
            + curr.get("totalWordCount").and_then(Value::as_i64).unwrap_or(0);
        all_stats["totalWordCount"] = json!(total);
        if let (Some(hits), Some(curr_hits)) =
            (all_stats["hitCounts"].as_array_mut(), curr.get("hitCounts").and_then(Value::as_array))
        {
            for (h, c) in hits.iter_mut().zip(curr_hits) {
                *h = json!(h.as_i64().unwrap_or(0) + c.as_i64().unwrap_or(0));
            }
        }
    }
}

/// `_format_component_query_workaround`.
pub(crate) fn format_component_query(
    query: &Value,
    statistics: &Value,
    component_count: usize,
) -> Value {
    let (text_query, parameters) = match query {
        Value::Object(map) => (
            map.get("query").and_then(Value::as_str).unwrap_or_default().to_owned(),
            map.get("parameters").cloned(),
        ),
        Value::String(s) => (s.clone(), None),
        _ => (String::new(), None),
    };
    let mut query =
        text_query.replace("{documentdb-formattableorderbyquery-filter}", "true").replace(
            "{documentdb-formattablehybridsearchquery-totaldocumentcount}",
            &statistics["documentCount"].to_string(),
        );
    let stats = statistics["fullTextStatistics"].as_array().cloned().unwrap_or_default();
    let mut index = 0;
    for component in 0..component_count {
        let words =
            format!("{{documentdb-formattablehybridsearchquery-totalwordcount-{component}}}");
        let hits =
            format!("{{documentdb-formattablehybridsearchquery-hitcountsarray-{component}}}");
        if !query.contains(&words) {
            continue;
        }
        let Some(stat) = stats.get(index) else { break };
        query = query.replace(&words, &stat["totalWordCount"].to_string());
        let counts: Vec<String> =
            stat["hitCounts"].as_array().into_iter().flatten().map(Value::to_string).collect();
        query = query.replace(&hits, &format!("[{}]", counts.join(",")));
        index += 1;
    }
    match parameters.filter(|p| p.as_array().is_none_or(|a| !a.is_empty()) && !p.is_null()) {
        Some(parameters) => json!({"query": query, "parameters": parameters}),
        None => Value::String(query),
    }
}

/// `_get_document_rid`.
fn document_rid(rid: &str) -> Result<u64> {
    let decoded = STANDARD
        .decode(rid.replace('-', "/"))
        .map_err(|e| Error::Parse(format!("invalid document resource ID: {e}")))?;
    if decoded.len() != 16 {
        return Err(Error::InvalidInput(
            "Hybrid search requires a 16-byte document resource ID.".into(),
        ));
    }
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&decoded[8..16]);
    Ok(u64::from_le_bytes(bytes))
}

fn cmp_f64(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or(std::cmp::Ordering::Equal)
}

/// `_rank_results`: reciprocal rank fusion over the component scores.
pub(crate) fn rank_results(results: &mut [Value], info: &Value) -> Result<()> {
    let components =
        info.get("componentQueryInfos").and_then(Value::as_array).cloned().unwrap_or_default();
    let weights: Vec<f64> = info
        .get("componentWeights")
        .and_then(Value::as_array)
        .filter(|w| !w.is_empty())
        .map(|w| w.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect())
        .unwrap_or_else(|| vec![1.0; components.len()]);
    let mut rids = Vec::with_capacity(results.len());
    for result in results.iter() {
        rids.push(document_rid(text(result, "_rid"))?);
    }
    let mut ranks = vec![vec![0usize; results.len()]; components.len()];
    for (component_index, component) in components.iter().enumerate() {
        let mut tuples: Vec<(f64, usize)> = results
            .iter()
            .enumerate()
            .map(|(index, result)| {
                let scores = result.pointer("/payload/componentScores").and_then(Value::as_array);
                let score = match scores {
                    Some(s) if !s.is_empty() => {
                        s.get(component_index).and_then(Value::as_f64).unwrap_or(0.0)
                    }
                    _ => -999_999.0,
                };
                (score, index)
            })
            .collect();
        let ascending = component
            .get("orderBy")
            .and_then(Value::as_array)
            .and_then(|o| o.first())
            .and_then(Value::as_str)
            .is_some_and(|o| o.eq_ignore_ascii_case("ascending"));
        tuples.sort_by(|a, b| {
            let ord = cmp_f64(a.0, b.0).then(rids[a.1].cmp(&rids[b.1]));
            if ascending { ord } else { ord.reverse() }
        });
        for (rank, (_, index)) in tuples.iter().enumerate() {
            ranks[component_index][*index] = rank + 1;
        }
    }
    let mut scored: Vec<(f64, u64, Value)> = results
        .iter()
        .enumerate()
        .map(|(index, result)| {
            let mut score = 0.0;
            for (component, rank) in ranks.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let rank = rank[index] as f64;
                score += weights.get(component).copied().unwrap_or(1.0) / (RRF_CONSTANT + rank);
            }
            let mut result = result.clone();
            result["Score"] = json!(score);
            (score, rids[index], result)
        })
        .collect();
    scored.sort_by(|a, b| cmp_f64(a.0, b.0).then(a.1.cmp(&b.1)).reverse());
    for (slot, (_, _, result)) in results.iter_mut().zip(scored) {
        *slot = result;
    }
    Ok(())
}

/// `_OrderByHelper.getTypeOrd`.
pub(crate) fn type_ord(item: &Value) -> Result<u8> {
    let Some(value) = item.get("item") else { return Ok(0) };
    Ok(match value {
        Value::Null => 1,
        Value::Bool(_) => 2,
        Value::Number(_) => 4,
        Value::String(_) => 5,
        other => return Err(Error::Parse(format!("unknown type{other}"))),
    })
}

fn type_str(item: &Value) -> &'static str {
    match item.get("item") {
        None => "NoValue",
        Some(Value::Null) => "Null",
        Some(Value::Bool(_)) => "Boolean",
        Some(Value::Number(_)) => "Number",
        Some(Value::String(_)) => "String",
        Some(_) => "Unknown",
    }
}

/// `_OrderByHelper.compare`.
pub(crate) fn compare_order_by_item(a: &Value, b: &Value) -> std::cmp::Ordering {
    let (ta, tb) = (type_ord(a).unwrap_or(0), type_ord(b).unwrap_or(0));
    if ta != tb {
        return ta.cmp(&tb);
    }
    match (a.get("item"), b.get("item")) {
        (Some(Value::Bool(x)), Some(Value::Bool(y))) => x.cmp(y),
        (Some(Value::Number(x)), Some(Value::Number(y))) => {
            cmp_f64(x.as_f64().unwrap_or(0.0), y.as_f64().unwrap_or(0.0))
        }
        (Some(Value::String(x)), Some(Value::String(y))) => x.cmp(y),
        _ => std::cmp::Ordering::Equal,
    }
}

/// `_OrderByDocumentProducerComparator.compare` (or by range).
fn producer_cmp(a: &Producer, b: &Producer, order: &[String]) -> std::cmp::Ordering {
    if !order.is_empty() {
        let items = |p: &Producer| {
            p.buffer
                .front()
                .and_then(|i| i.get("orderByItems"))
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default()
        };
        let (ia, ib) = (items(a), items(b));
        for (i, (x, y)) in ia.iter().zip(&ib).enumerate() {
            let res = compare_order_by_item(x, y);
            if res != std::cmp::Ordering::Equal {
                match order.get(i).map(String::as_str) {
                    Some("Ascending") => return res,
                    Some("Descending") => return res.reverse(),
                    _ => {}
                }
            }
        }
    }
    a.min_inclusive.cmp(&b.min_inclusive)
}

/// `_validate_orderby_items` against the producers already queued.
fn validate_against(heap: &[Producer], producer: &Producer, order: &[String]) -> Result<()> {
    if order.is_empty() {
        return Ok(());
    }
    let items = |p: &Producer| {
        p.buffer
            .front()
            .and_then(|i| i.get("orderByItems"))
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default()
    };
    let mine = items(producer);
    if mine.len() != order.len() {
        return Err(Error::InvalidInput(
            "orderByItems cannot have a different size than sort orders.".into(),
        ));
    }
    for other in heap {
        let theirs = items(other);
        if theirs.len() != mine.len() {
            return Err(Error::InvalidInput("orderByItems cannot have different size".into()));
        }
        for (a, b) in mine.iter().zip(&theirs) {
            if type_str(a) != type_str(b) {
                return Err(Error::InvalidInput(format!(
                    "Expected {}, but got {}.",
                    type_str(b),
                    type_str(a)
                )));
            }
        }
    }
    Ok(())
}

/// `heapq.heappush` with `lt` as `<`.
pub(crate) fn heap_push<T>(heap: &mut Vec<T>, item: T, lt: &impl Fn(&T, &T) -> bool) {
    heap.push(item);
    let last = heap.len() - 1;
    sift_down(heap, 0, last, lt);
}

/// `heapq.heappop` with `lt` as `<`.
pub(crate) fn heap_pop<T>(heap: &mut Vec<T>, lt: &impl Fn(&T, &T) -> bool) -> Option<T> {
    let last = heap.pop()?;
    if heap.is_empty() {
        return Some(last);
    }
    let first = std::mem::replace(&mut heap[0], last);
    sift_up(heap, 0, lt);
    Some(first)
}

/// CPython's `_siftdown`.
fn sift_down<T>(heap: &mut [T], start: usize, mut pos: usize, lt: &impl Fn(&T, &T) -> bool) {
    while pos > start {
        let parent = (pos - 1) >> 1;
        if lt(&heap[pos], &heap[parent]) {
            heap.swap(pos, parent);
            pos = parent;
        } else {
            break;
        }
    }
}

/// CPython's `_siftup`: moves the hole down to a leaf, then sifts the
/// item back up.
fn sift_up<T>(heap: &mut [T], mut pos: usize, lt: &impl Fn(&T, &T) -> bool) {
    let end = heap.len();
    let start = pos;
    let mut child = 2 * pos + 1;
    while child < end {
        let right = child + 1;
        if right < end && !lt(&heap[child], &heap[right]) {
            child = right;
        }
        heap.swap(pos, child);
        pos = child;
        child = 2 * pos + 1;
    }
    sift_down(heap, start, pos, lt);
}

/// `_DocumentProducer` over `_DefaultQueryExecutionContext`.
pub(crate) struct Producer {
    query: QueryBody,
    range: Option<String>,
    min_inclusive: String,
    max_exclusive: String,
    continuation: Option<String>,
    started: bool,
    finished: bool,
    buffer: VecDeque<Value>,
}

impl Producer {
    fn new(query: QueryBody, range: Option<String>) -> Self {
        Self {
            query,
            range,
            min_inclusive: String::new(),
            max_exclusive: String::new(),
            continuation: None,
            started: false,
            finished: false,
            buffer: VecDeque::new(),
        }
    }

    /// A producer for a partition key range, resuming at `continuation`.
    fn for_range(query: QueryBody, range: &Value, continuation: Option<String>) -> Self {
        let mut producer = Self::new(query, Some(text(range, "id").to_owned()));
        producer.min_inclusive = text(range, "minInclusive").to_owned();
        producer.max_exclusive = text(range, "maxExclusive").to_owned();
        producer.started = continuation.is_some();
        producer.continuation = continuation;
        producer
    }

    /// `_ensure`: fetches pages until one has items or the feed ends.
    async fn fill(
        &mut self,
        client: &CosmosClient,
        container: &str,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<()> {
        if self.finished || !self.buffer.is_empty() {
            return Ok(());
        }
        let mut gone = 0;
        while self.continuation.is_some() || !self.started {
            let page = client
                .query_page(
                    container,
                    &self.query,
                    self.range.as_deref(),
                    self.continuation.as_deref(),
                    charge,
                )
                .await;
            let (items, next) = match page {
                Ok(page) => page,
                // `_fetch_items_helper_with_retries`: a query without a
                // fixed range retries a split three times from where it
                // was; a range producer leaves it to its aggregator.
                Err(e) if self.range.is_none() && is_gone(&e) && gone < 3 => {
                    gone += 1;
                    tracing::warn!("Partition split retry: 410 error. Attempt {gone} of 3.");
                    let _ = client.partition_key_ranges(container, true).await;
                    continue;
                }
                Err(e) => return Err(e),
            };
            self.started = true;
            self.continuation = next;
            if !items.is_empty() {
                self.buffer.extend(items);
                break;
            }
        }
        if self.buffer.is_empty() {
            self.finished = true;
        }
        Ok(())
    }

    async fn peek(
        &mut self,
        client: &CosmosClient,
        container: &str,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Option<&Value>> {
        self.fill(client, container, charge).await?;
        Ok(self.buffer.front())
    }

    async fn next(
        &mut self,
        client: &CosmosClient,
        container: &str,
        charge: &mut RequestChargeAccumulator,
    ) -> Result<Option<Value>> {
        self.fill(client, container, charge).await?;
        Ok(self.buffer.pop_front())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn dates_and_signatures() {
        let t = UNIX_EPOCH + std::time::Duration::from_secs(1_765_447_200);
        assert_eq!(http_date(t), "Thu, 11 Dec 2025 10:00:00 GMT");
        assert_eq!(resource_of("/dbs/db/colls/c/docs"), ("docs".into(), "dbs/db/colls/c".into()));
        assert_eq!(
            resource_of("/dbs/db/colls/c/docs/a%20b"),
            ("docs".into(), "dbs/db/colls/c/docs/a b".into())
        );
        assert_eq!(resource_of("/"), (String::new(), String::new()));
        let auth = master_key_authorization(
            "a2V5",
            "GET",
            "dbs",
            "dbs/db",
            "Thu, 11 Dec 2025 10:00:00 GMT",
        )
        .unwrap();
        assert!(auth.starts_with("type%3Dmaster%26ver%3D1.0%26sig%3D"));
    }

    #[test]
    fn murmur_and_effective_partition_keys() {
        // The reference MurmurHash3_x64_128 of "hello", seed 0.
        assert_eq!(murmurhash3_128(b"hello"), (0xcbd8_a7b3_41bd_9b02, 0x5b1e_906a_48ae_1d19));
        let v2 = json!({"paths": ["/id"], "kind": "Hash", "version": 2});
        let epk = effective_partition_key(&v2, &json!("a")).unwrap();
        assert_eq!(epk.len(), 32);
        assert!(epk.as_bytes()[0] <= b'3');
        let multi = json!({"paths": ["/a", "/b"], "kind": "MultiHash", "version": 2});
        assert_eq!(effective_partition_key(&multi, &json!(["a", 1])).unwrap().len(), 64);
        assert_eq!(murmurhash3_32(b"hello"), 0x248b_fa47);
        assert_eq!(murmurhash3_32(b""), 0);
        let v1 = json!({"kind": "Hash", "version": 1});
        let epk = effective_partition_key(&v1, &json!("a")).unwrap();
        assert_eq!(epk, "05c1d78593652c086200");
        assert_eq!(effective_partition_key_v1(&[json!(-1)]), "05c1d7039da9c4054010");
        assert_eq!(
            effective_partition_key_v1(&[json!(1.5), json!(true), Value::Null]),
            "05c1cf3df3f7c805bff803"
        );
        assert_eq!(epk, effective_partition_key(&json!({"kind": "Hash"}), &json!(["a"])).unwrap());
    }

    #[test]
    fn heap_matches_heapq_order() {
        let lt = |a: &i32, b: &i32| a < b;
        let mut heap = Vec::new();
        for x in [5, 1, 4, 2, 3] {
            heap_push(&mut heap, x, &lt);
        }
        let mut out = Vec::new();
        while let Some(x) = heap_pop(&mut heap, &lt) {
            out.push(x);
        }
        assert_eq!(out, vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn ranks_with_rrf() {
        let rid = |n: u8| STANDARD.encode([0, 0, 0, 0, 0, 0, 0, 0, n, 0, 0, 0, 0, 0, 0, 0]);
        let mut results = vec![
            json!({"_rid": rid(1), "payload": {"componentScores": [0.1, 0.9], "payload": {"id": "a"}}}),
            json!({"_rid": rid(2), "payload": {"componentScores": [0.5, 0.2], "payload": {"id": "b"}}}),
        ];
        let info = json!({"componentQueryInfos": [{"orderBy": ["Descending"]}, {"orderBy": ["Descending"]}]});
        rank_results(&mut results, &info).unwrap();
        assert_eq!(results[0]["payload"]["payload"]["id"], "b");
        let q = format_component_query(
            &json!(
                "x {documentdb-formattablehybridsearchquery-totaldocumentcount} {documentdb-formattablehybridsearchquery-totalwordcount-0} {documentdb-formattablehybridsearchquery-hitcountsarray-0}"
            ),
            &json!({"documentCount": 7, "fullTextStatistics": [{"totalWordCount": 30, "hitCounts": [1, 2]}]}),
            1,
        );
        assert_eq!(q, json!("x 7 30 [1,2]"));
    }
}
