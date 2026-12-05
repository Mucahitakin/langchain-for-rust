//! Pre-filters of `$vectorSearch`.

use langchain_core::{Error, Result};
use mongodb::bson::{Bson, Document, doc};
use serde_json::Value;

use crate::store::to_bson;

/// A pre-filter on metadata, applied by Atlas inside `$vectorSearch`
/// before ranking. All conditions must hold.
///
/// Keys name metadata fields, which the store keeps at the top level of each
/// document, as `@langchain/mongodb` does; a dot addresses a nested field.
/// Every key must be indexed as a `filter` field of the vector search index
/// (see [`MongoDBAtlasVectorSearch::create_vector_search_index`](crate::MongoDBAtlasVectorSearch::create_vector_search_index)).
///
/// ```
/// use langchain_mongodb::MongoFilter;
/// use langchain_mongodb::bson::doc;
///
/// let filter = MongoFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(
///     filter.to_document()?,
///     doc! {"$and": [{"lang": {"$eq": "en"}}, {"year": {"$gte": 2020_i64}}]}
/// );
/// # Ok::<(), langchain_core::Error>(())
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MongoFilter {
    conditions: Vec<(String, &'static str, Value)>,
}

impl MongoFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    fn with(mut self, key: &str, operator: &'static str, value: Value) -> Self {
        self.conditions.push((key.into(), operator, value));
        self
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$eq", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$ne", value.into())
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "$in", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to equal none of `values`.
    #[must_use]
    pub fn not_in<V: Into<Value>>(self, key: &str, values: impl IntoIterator<Item = V>) -> Self {
        self.with(key, "$nin", Value::Array(values.into_iter().map(Into::into).collect()))
    }

    /// Requires `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$gt", value.into())
    }

    /// Requires `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$gte", value.into())
    }

    /// Requires `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$lt", value.into())
    }

    /// Requires `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: &str, value: impl Into<Value>) -> Self {
        self.with(key, "$lte", value.into())
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// The filter as an MQL document: one condition alone, several under
    /// `$and`. Keys must be non-empty and must not start with `$` or contain
    /// NUL, so a key cannot turn into an operator.
    pub fn to_document(&self) -> Result<Document> {
        let mut conditions = Vec::with_capacity(self.conditions.len());
        for (key, operator, value) in &self.conditions {
            check_key(key)?;
            let mut inner = Document::new();
            inner.insert(*operator, to_bson(value)?);
            let mut condition = Document::new();
            condition.insert(key.clone(), inner);
            conditions.push(Bson::Document(condition));
        }
        Ok(match conditions.len() {
            0 => Document::new(),
            1 => match conditions.remove(0) {
                Bson::Document(document) => document,
                _ => Document::new(),
            },
            _ => doc! { "$and": conditions },
        })
    }
}

/// Field names that cannot be read as operators or break paths.
pub(crate) fn check_key(key: &str) -> Result<()> {
    if key.is_empty()
        || key.starts_with('$')
        || key.contains('\0')
        || key.split('.').any(str::is_empty)
    {
        let shown: String = key.chars().take(64).collect();
        return Err(Error::InvalidInput(format!(
            "field names must be non-empty, must not start with `$`, and must not contain NUL \
             or empty path segments, got {shown:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn builds_mql() {
        assert_eq!(MongoFilter::new().to_document().unwrap(), Document::new());
        assert_eq!(
            MongoFilter::new().eq("lang", "en").to_document().unwrap(),
            doc! {"lang": {"$eq": "en"}}
        );
        let filter = MongoFilter::new()
            .ne("draft", true)
            .is_in("tag", ["a", "b"])
            .not_in("tag", ["z"])
            .gt("year", 2000)
            .lte("score", 0.5)
            .lt("n", 3)
            .gte("meta.level", 1);
        assert_eq!(
            filter.to_document().unwrap(),
            doc! {"$and": [
                {"draft": {"$ne": true}},
                {"tag": {"$in": ["a", "b"]}},
                {"tag": {"$nin": ["z"]}},
                {"year": {"$gt": 2000_i64}},
                {"score": {"$lte": 0.5}},
                {"n": {"$lt": 3_i64}},
                {"meta.level": {"$gte": 1_i64}},
            ]}
        );
    }

    #[test]
    fn refuses_operator_keys() {
        for bad in ["", "$where", "a\0b", "a..b", ".a"] {
            assert!(MongoFilter::new().eq(bad, 1).to_document().is_err(), "{bad:?}");
        }
    }
}
