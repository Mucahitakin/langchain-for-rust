//! Payload filters sent to Qdrant.

use serde_json::{Map, Value, json};

/// A payload filter on document metadata, applied by Qdrant before ranking.
///
/// Keys name metadata fields; the store prefixes them with its metadata
/// payload key (`metadata.` by default) when it sends the filter. A dot in a
/// key addresses a nested field, as in Qdrant. All conditions must hold.
///
/// ```
/// use langchain_qdrant::QdrantFilter;
///
/// let filter = QdrantFilter::new().eq("lang", "en").any("tag", ["a", "b"]).range("year", Some(2020.0), None);
/// assert_eq!(filter.to_json("metadata")["must"][0]["key"], "metadata.lang");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct QdrantFilter {
    must: Vec<Condition>,
    must_not: Vec<Condition>,
}

#[derive(Debug, Clone, PartialEq)]
enum Condition {
    Match { key: String, value: Value },
    Any { key: String, values: Vec<Value> },
    Range { key: String, gte: Option<f64>, lte: Option<f64> },
}

impl QdrantFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires `key` to equal `value` (a string, integer or boolean).
    #[must_use]
    pub fn eq(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.must.push(Condition::Match { key: key.into(), value: value.into() });
        self
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn not_eq(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.must_not.push(Condition::Match { key: key.into(), value: value.into() });
        self
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn any<V: Into<Value>>(
        mut self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = values.into_iter().map(Into::into).collect();
        self.must.push(Condition::Any { key: key.into(), values });
        self
    }

    /// Requires the number at `key` to lie within the bounds, both inclusive.
    #[must_use]
    pub fn range(mut self, key: impl Into<String>, gte: Option<f64>, lte: Option<f64>) -> Self {
        self.must.push(Condition::Range { key: key.into(), gte, lte });
        self
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.must.is_empty() && self.must_not.is_empty()
    }

    /// The filter in Qdrant's JSON form, with keys under `metadata_key`.
    pub fn to_json(&self, metadata_key: &str) -> Value {
        let convert = |conditions: &[Condition]| -> Vec<Value> {
            conditions.iter().map(|c| c.to_json(metadata_key)).collect()
        };
        let mut out = Map::new();
        if !self.must.is_empty() {
            out.insert("must".into(), Value::Array(convert(&self.must)));
        }
        if !self.must_not.is_empty() {
            out.insert("must_not".into(), Value::Array(convert(&self.must_not)));
        }
        Value::Object(out)
    }
}

impl Condition {
    fn to_json(&self, metadata_key: &str) -> Value {
        let path = |key: &str| {
            if metadata_key.is_empty() { key.to_owned() } else { format!("{metadata_key}.{key}") }
        };
        match self {
            Self::Match { key, value } => json!({"key": path(key), "match": {"value": value}}),
            Self::Any { key, values } => json!({"key": path(key), "match": {"any": values}}),
            Self::Range { key, gte, lte } => {
                let mut range = Map::new();
                if let Some(gte) = gte {
                    range.insert("gte".into(), json!(gte));
                }
                if let Some(lte) = lte {
                    range.insert("lte".into(), json!(lte));
                }
                json!({"key": path(key), "range": range})
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_qdrant_json() {
        let filter = QdrantFilter::new()
            .eq("lang", "en")
            .any("tag", ["a", "b"])
            .range("year", Some(2020.0), None)
            .not_eq("draft", true);
        assert_eq!(
            filter.to_json("metadata"),
            json!({
                "must": [
                    {"key": "metadata.lang", "match": {"value": "en"}},
                    {"key": "metadata.tag", "match": {"any": ["a", "b"]}},
                    {"key": "metadata.year", "range": {"gte": 2020.0}}
                ],
                "must_not": [{"key": "metadata.draft", "match": {"value": true}}]
            })
        );
        assert_eq!(QdrantFilter::new().to_json("m"), json!({}));
        assert!(QdrantFilter::new().is_empty());
        assert_eq!(QdrantFilter::new().eq("k", 1).to_json("")["must"][0]["key"], "k");
    }
}
