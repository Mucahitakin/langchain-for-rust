//! Code shared by the Elasticsearch and OpenSearch stores, whose document,
//! bulk and query APIs are the same.

#![cfg_attr(not(all(feature = "elasticsearch", feature = "opensearch")), allow(dead_code))]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use langchain_core::vectorstores::ScoredVector;
use langchain_core::{Document, Error, Result};
use langchain_http::HttpClient;
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::{Map, Value, json};

use super::common::{check_vectors, fresh_id, shorten};

/// Field that holds the document text, as in `@langchain/community`.
pub(crate) const TEXT_FIELD: &str = "text";
/// Field that holds the embedding.
pub(crate) const VECTOR_FIELD: &str = "embedding";
/// Object field that holds the metadata.
pub(crate) const METADATA_FIELD: &str = "metadata";
/// Documents per bulk request.
const BULK_BATCH: usize = 500;
/// Largest `_id` the servers accept, in bytes.
const MAX_ID_BYTES: usize = 512;

/// A filter in the query DSL of Elasticsearch and OpenSearch, on document
/// metadata. The server applies it while searching, before the `k` nearest
/// are picked. All conditions must hold.
///
/// Keys name metadata fields: the store looks them up under `metadata.`, so
/// `eq("lang", "en")` becomes `{"term": {"metadata.lang": "en"}}`. Indexes
/// the stores create map metadata strings as `keyword`, so terms match whole
/// values; on other indexes use `.keyword` sub-fields in the key, or a raw
/// query with `with_query_filter`.
///
/// ```
/// use langchain_community::vectorstores::ElasticFilter;
///
/// let filter = ElasticFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(filter.to_json()["bool"]["filter"][0]["term"]["metadata.lang"], "en");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ElasticFilter {
    filter: Vec<Value>,
    must_not: Vec<Value>,
}

impl ElasticFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn field(key: &str) -> String {
        format!("{METADATA_FIELD}.{key}")
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.filter.push(json!({"term": {Self::field(key): value.into()}}));
        self
    }

    /// Requires `key` to differ from `value` (or to be missing).
    #[must_use]
    pub fn ne(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.must_not.push(json!({"term": {Self::field(key): value.into()}}));
        self
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(mut self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        let values: Vec<Value> = values.into_iter().map(Into::into).collect();
        self.filter.push(json!({"terms": {Self::field(key): values}}));
        self
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(
        mut self,
        key: &str,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values: Vec<Value> = values.into_iter().map(Into::into).collect();
        self.must_not.push(json!({"terms": {Self::field(key): values}}));
        self
    }

    fn range(mut self, key: &str, operator: &str, value: Value) -> Self {
        self.filter.push(json!({"range": {Self::field(key): {operator: value}}}));
        self
    }

    /// Requires the value at `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: &str, value: impl Into<Value>) -> Self {
        self.range(key, "gt", value.into())
    }

    /// Requires the value at `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: &str, value: impl Into<Value>) -> Self {
        self.range(key, "gte", value.into())
    }

    /// Requires the value at `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: &str, value: impl Into<Value>) -> Self {
        self.range(key, "lt", value.into())
    }

    /// Requires the value at `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: &str, value: impl Into<Value>) -> Self {
        self.range(key, "lte", value.into())
    }

    /// Requires `key` to have a value.
    #[must_use]
    pub fn exists(mut self, key: &str) -> Self {
        self.filter.push(json!({"exists": {"field": Self::field(key)}}));
        self
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.filter.is_empty() && self.must_not.is_empty()
    }

    /// The filter as a `bool` query.
    pub fn to_json(&self) -> Value {
        let mut bool_query = Map::new();
        if !self.filter.is_empty() {
            bool_query.insert("filter".into(), Value::Array(self.filter.clone()));
        }
        if !self.must_not.is_empty() {
            bool_query.insert("must_not".into(), Value::Array(self.must_not.clone()));
        }
        json!({ "bool": bool_query })
    }
}

/// Index names both servers accept: lowercase ASCII letters, digits, `-`,
/// `_` and `.`, not starting with `-`, `_` or `+`, not `.` or `..`, at most
/// 255 bytes.
pub(crate) fn validate_index(name: &str) -> Result<()> {
    let valid = (1..=255).contains(&name.len())
        && name != "."
        && name != ".."
        && !name.starts_with(['-', '_', '+'])
        && name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_.".contains(&b));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "index names must be 1 to 255 lowercase ASCII letters, digits, `-`, `_` or `.`, \
             not starting with `-` or `_`; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) use super::common::base64_encode;
pub(crate) use super::common::basic_credentials;

/// Decodes standard or URL-safe base64, with or without padding.
pub(crate) fn base64_decode(input: &str) -> Option<Vec<u8>> {
    let input = input.trim().trim_end_matches('=');
    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let (mut buffer, mut bits) = (0u32, 0u32);
    for byte in input.bytes() {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buffer = buffer << 6 | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits & 0xFF) as u8);
        }
    }
    // A single leftover character carries fewer than 8 bits.
    (bits < 6).then_some(out)
}

/// Talks to one index: creation, bulk writes, deletes and searches.
#[derive(Clone)]
pub(crate) struct IndexClient {
    pub(crate) http: HttpClient,
    pub(crate) provider: &'static str,
    pub(crate) index: String,
    /// Whether writes wait until they are searchable (`refresh=wait_for`).
    pub(crate) refresh: bool,
    ready: Arc<AtomicBool>,
}

#[derive(Deserialize)]
struct BulkResponse {
    #[serde(default)]
    errors: bool,
    #[serde(default)]
    items: Vec<Map<String, Value>>,
}

#[derive(Deserialize)]
pub(crate) struct SearchResponse {
    hits: Hits,
}

#[derive(Deserialize)]
struct Hits {
    #[serde(default)]
    hits: Vec<Hit>,
}

#[derive(Deserialize)]
struct Hit {
    #[serde(rename = "_id")]
    id: String,
    #[serde(rename = "_score")]
    score: Option<f32>,
    #[serde(rename = "_source", default)]
    source: Map<String, Value>,
    #[serde(default)]
    fields: Map<String, Value>,
}

impl IndexClient {
    pub(crate) fn new(http: HttpClient, provider: &'static str, index: &str) -> Result<Self> {
        validate_index(index)?;
        Ok(Self { http, provider, index: index.into(), refresh: true, ready: Arc::default() })
    }

    fn provider_error(&self, status: Option<u16>, message: String) -> Error {
        Error::Provider {
            provider: self.provider.into(),
            status,
            retryable: status.is_some_and(|s| s == 429 || s >= 500),
            message: message.chars().take(2000).collect(),
            retry_after: None,
        }
    }

    /// Whether the index exists.
    pub(crate) async fn exists(&self) -> Result<bool> {
        match self.http.get_json::<IgnoredAny>(&format!("/{}", self.index)).await {
            Ok(_) => Ok(true),
            Err(Error::Provider { status: Some(404), .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Creates the index with `body` (settings and mappings) unless it
    /// exists.
    pub(crate) async fn create(&self, body: &Value) -> Result<()> {
        if self.ready.load(Ordering::Acquire) {
            return Ok(());
        }
        if !self.exists().await? {
            match self.http.put_json::<IgnoredAny>(&format!("/{}", self.index), body).await {
                Ok(_) => {}
                // Created meanwhile by someone else.
                Err(Error::Provider { status: Some(400), message, .. })
                    if message.contains("resource_already_exists_exception") => {}
                Err(error) => return Err(error),
            }
        }
        self.ready.store(true, Ordering::Release);
        Ok(())
    }

    /// Deletes the index and everything in it; a missing index is fine.
    pub(crate) async fn delete_index(&self) -> Result<()> {
        self.ready.store(false, Ordering::Release);
        match self.http.delete_json::<IgnoredAny>(&format!("/{}", self.index)).await {
            Ok(_) | Err(Error::Provider { status: Some(404), .. }) => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn bulk_path(&self) -> String {
        let refresh = if self.refresh { "?refresh=wait_for" } else { "" };
        format!("/{}/_bulk{refresh}", self.index)
    }

    async fn bulk(&self, body: String, deleting: bool) -> Result<()> {
        let response: BulkResponse =
            self.http.post_bytes(&self.bulk_path(), "application/x-ndjson", body).await?;
        if !response.errors {
            return Ok(());
        }
        for item in &response.items {
            let Some(result) = item.values().next() else { continue };
            let status = result.get("status").and_then(Value::as_u64).map(|s| s as u16);
            let Some(error) = result.get("error") else { continue };
            let kind = error.get("type").and_then(Value::as_str).unwrap_or("error");
            if deleting && kind == "index_not_found_exception" {
                continue;
            }
            let reason = error.get("reason").and_then(Value::as_str).unwrap_or_default();
            let id = result.get("_id").and_then(Value::as_str).unwrap_or_default();
            return Err(self.provider_error(
                status,
                format!("bulk write of document {:?} failed: {kind}: {reason}", shorten(id)),
            ));
        }
        if deleting {
            return Ok(());
        }
        Err(self.provider_error(None, "bulk write reported errors".into()))
    }

    /// Writes documents with their vectors, replacing those whose id exists.
    pub(crate) async fn upsert(
        &self,
        documents: Vec<Document>,
        vectors: Vec<Vec<f32>>,
    ) -> Result<Vec<String>> {
        let ids = document_ids(&documents)?;
        let rows: Vec<_> = ids.iter().zip(&documents).zip(&vectors).collect();
        for chunk in rows.chunks(BULK_BATCH) {
            let mut lines = String::new();
            for ((id, document), vector) in chunk {
                let action = json!({"index": {"_id": id}});
                let source = json!({
                    TEXT_FIELD: document.page_content,
                    METADATA_FIELD: document.metadata,
                    VECTOR_FIELD: vector,
                });
                push_line(&mut lines, &action)?;
                push_line(&mut lines, &source)?;
            }
            self.bulk(lines, false).await?;
        }
        Ok(ids)
    }

    /// Deletes documents by id; unknown ids are ignored.
    pub(crate) async fn delete(&self, ids: &[String]) -> Result<()> {
        for chunk in ids.chunks(BULK_BATCH) {
            let mut lines = String::new();
            for id in chunk {
                if id.is_empty() || id.len() > MAX_ID_BYTES {
                    continue;
                }
                push_line(&mut lines, &json!({"delete": {"_id": id}}))?;
            }
            if lines.is_empty() {
                continue;
            }
            match self.bulk(lines, true).await {
                Ok(()) | Err(Error::Provider { status: Some(404), .. }) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// Runs a search and returns its hits in the order of the server.
    pub(crate) async fn search(
        &self,
        body: &Value,
        with_vectors: bool,
    ) -> Result<Vec<ScoredVector>> {
        let response: SearchResponse =
            self.http.post_json(&format!("/{}/_search", self.index), body).await?;
        response.hits.hits.into_iter().map(|hit| self.convert(hit, with_vectors)).collect()
    }

    fn convert(&self, hit: Hit, with_vectors: bool) -> Result<ScoredVector> {
        let Hit { id, score, mut source, fields } = hit;
        let page_content = match source.remove(TEXT_FIELD) {
            Some(Value::String(text)) => text,
            _ => String::new(),
        };
        let metadata = match source.remove(METADATA_FIELD) {
            Some(Value::Object(metadata)) => metadata,
            _ => Map::new(),
        };
        let vector = if with_vectors {
            source
                .get(VECTOR_FIELD)
                .or_else(|| fields.get(VECTOR_FIELD))
                .and_then(read_vector)
                .ok_or_else(|| {
                    Error::Parse(format!("{} returned a hit without its vector", self.provider))
                })?
        } else {
            Vec::new()
        };
        Ok(ScoredVector {
            document: Document { id: Some(id), page_content, metadata },
            score: score.unwrap_or(0.0),
            vector,
        })
    }
}

/// Reads a vector as `_source` holds it, or as the `fields` option returns
/// it (possibly wrapped in one more array).
fn read_vector(value: &Value) -> Option<Vec<f32>> {
    let items = value.as_array()?;
    if let [inner @ Value::Array(_)] = items.as_slice() {
        return read_vector(inner);
    }
    items.iter().map(|x| x.as_f64().map(|x| x as f32)).collect()
}

fn push_line(lines: &mut String, value: &Value) -> Result<()> {
    let line = serde_json::to_string(value)
        .map_err(|e| Error::InvalidInput(format!("document cannot be encoded: {e}")))?;
    lines.push_str(&line);
    lines.push('\n');
    Ok(())
}

/// The ids of a write: the documents' own, or fresh UUIDs.
pub(crate) fn document_ids(documents: &[Document]) -> Result<Vec<String>> {
    documents
        .iter()
        .map(|d| {
            let id = d.id.clone().unwrap_or_else(fresh_id);
            if id.is_empty() || id.len() > MAX_ID_BYTES {
                return Err(Error::InvalidInput(format!(
                    "document ids must be 1 to {MAX_ID_BYTES} bytes, got {:?}",
                    shorten(&id)
                )));
            }
            Ok(id)
        })
        .collect()
}

/// Checks the ids and vectors of a write before anything is sent. Returns
/// the dimension, or `None` for an empty write.
pub(crate) fn check_write(documents: &[Document], vectors: &[Vec<f32>]) -> Result<Option<usize>> {
    document_ids(documents)?;
    check_vectors(vectors, documents.len())
}

/// `k * OVERFETCH` when a closure filter will discard hits, capped at the
/// servers' 10,000 hit window.
pub(crate) fn fetch_size(k: usize, overfetch: bool) -> usize {
    let n = if overfetch { k.saturating_mul(super::common::OVERFETCH) } else { k };
    n.min(10_000)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn base64_round_trips() {
        for input in [&b""[..], b"f", b"fo", b"foo", b"foob", b"fooba", b"foobar"] {
            let encoded = base64_encode(input);
            assert_eq!(base64_decode(&encoded).unwrap(), input);
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_decode("Zm8").unwrap(), b"fo");
        assert!(base64_decode("Z").is_none());
        assert!(base64_decode("Zm9v!").is_none());
    }

    #[test]
    fn builds_bool_filters() {
        assert!(ElasticFilter::new().is_empty());
        let filter = ElasticFilter::new()
            .eq("lang", "en")
            .ne("draft", true)
            .is_in("tag", ["a", "b"])
            .not_in("tag", ["z"])
            .gt("year", 2000)
            .lte("year", 2025)
            .exists("source");
        assert_eq!(
            filter.to_json(),
            json!({"bool": {
                "filter": [
                    {"term": {"metadata.lang": "en"}},
                    {"terms": {"metadata.tag": ["a", "b"]}},
                    {"range": {"metadata.year": {"gt": 2000}}},
                    {"range": {"metadata.year": {"lte": 2025}}},
                    {"exists": {"field": "metadata.source"}}
                ],
                "must_not": [
                    {"term": {"metadata.draft": true}},
                    {"terms": {"metadata.tag": ["z"]}}
                ]
            }})
        );
    }

    #[test]
    fn validates_index_names_and_ids() {
        assert!(validate_index("docs-2024.v1_x").is_ok());
        for bad in ["", "Docs", "_x", "-x", ".", "..", "a/b", "a b", "a*", "a,b", "a#b"] {
            assert!(validate_index(bad).is_err(), "{bad}");
        }
        let long = "x".repeat(513);
        assert!(check_write(&[Document::new("a").with_id(long)], &[vec![1.0]]).is_err());
        assert!(check_write(&[Document::new("a").with_id("")], &[vec![1.0]]).is_err());
        assert!(check_write(&[Document::new("a")], &[vec![f32::NAN]]).is_err());
        assert_eq!(check_write(&[], &[]).unwrap(), None);
    }

    #[test]
    fn reads_vectors_in_both_shapes() {
        assert_eq!(read_vector(&json!([1.0, 2.0])).unwrap(), [1.0, 2.0]);
        assert_eq!(read_vector(&json!([[1.0, 2.0]])).unwrap(), [1.0, 2.0]);
        assert!(read_vector(&json!(["x"])).is_none());
    }
}
