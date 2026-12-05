//! Metadata filters compiled to parameterized SQL.

use std::fmt::Write as _;

use langchain_core::{Error, Result};
use serde_json::{Value, json};
use tokio_postgres::types::ToSql;

use super::check_json;

/// A query parameter.
pub(crate) type Param = Box<dyn ToSql + Sync + Send>;

/// A filter on the metadata column, run by PostgreSQL before ranking. All
/// conditions must hold. Keys and values always travel as query parameters,
/// never as SQL text.
///
/// ```
/// use langchain_community::vectorstores::PgFilter;
///
/// let filter = PgFilter::new().eq("lang", "en").is_in("tag", ["a", "b"]).gte("year", 2020.0);
/// assert!(!filter.is_empty());
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PgFilter {
    conditions: Vec<Condition>,
}

#[derive(Debug, Clone, PartialEq)]
enum Condition {
    Eq(String, Value),
    Ne(String, Value),
    In(String, Vec<Value>),
    Exists(String),
    Gte(String, f64),
    Lte(String, f64),
}

impl PgFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires `key` to equal `value` (`metadata @> {"key": value}`, which
    /// the GIN index serves).
    #[must_use]
    pub fn eq(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.conditions.push(Condition::Eq(key.into(), value.into()));
        self
    }

    /// Requires `key` to be missing or to differ from `value`.
    #[must_use]
    pub fn ne(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.conditions.push(Condition::Ne(key.into(), value.into()));
        self
    }

    /// Requires `key` to equal one of `values`.
    #[must_use]
    pub fn is_in<V: Into<Value>>(
        mut self,
        key: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = values.into_iter().map(Into::into).collect();
        self.conditions.push(Condition::In(key.into(), values));
        self
    }

    /// Requires `key` to be present.
    #[must_use]
    pub fn exists(mut self, key: impl Into<String>) -> Self {
        self.conditions.push(Condition::Exists(key.into()));
        self
    }

    /// Requires `key` to hold a number of at least `value`.
    #[must_use]
    pub fn gte(mut self, key: impl Into<String>, value: f64) -> Self {
        self.conditions.push(Condition::Gte(key.into(), value));
        self
    }

    /// Requires `key` to hold a number of at most `value`.
    #[must_use]
    pub fn lte(mut self, key: impl Into<String>, value: f64) -> Self {
        self.conditions.push(Condition::Lte(key.into(), value));
        self
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// Appends the conditions to `sql` as `AND ...` clauses on the quoted
    /// column `metadata`, pushing their parameters onto `params`.
    pub(crate) fn compile(
        &self,
        metadata: &str,
        sql: &mut String,
        params: &mut Vec<Param>,
    ) -> Result<()> {
        let next = |params: &mut Vec<Param>, value: Param| {
            params.push(value);
            params.len()
        };
        for condition in &self.conditions {
            let clause = match condition {
                Condition::Eq(key, value) | Condition::Ne(key, value) => {
                    let object = json!({ key: value });
                    check_json(&object)?;
                    let n = next(params, Box::new(object));
                    if matches!(condition, Condition::Eq(..)) {
                        format!("{metadata} @> ${n}::jsonb")
                    } else {
                        format!("NOT ({metadata} @> ${n}::jsonb)")
                    }
                }
                Condition::In(key, values) => {
                    check_key(key)?;
                    values.iter().try_for_each(check_json)?;
                    let k = next(params, Box::new(key.clone()));
                    let v = next(params, Box::new(values.clone()));
                    format!("{metadata} -> ${k}::text = ANY(${v}::jsonb[])")
                }
                Condition::Exists(key) => {
                    check_key(key)?;
                    let k = next(params, Box::new(key.clone()));
                    format!("jsonb_exists({metadata}, ${k}::text)")
                }
                Condition::Gte(key, value) | Condition::Lte(key, value) => {
                    check_key(key)?;
                    if !value.is_finite() {
                        return Err(Error::InvalidInput("filter bounds must be finite".into()));
                    }
                    let operator =
                        if matches!(condition, Condition::Gte(..)) { ">=" } else { "<=" };
                    let k = next(params, Box::new(key.clone()));
                    let v = next(params, Box::new(*value));
                    format!(
                        "(jsonb_typeof({metadata} -> ${k}::text) = 'number' \
                         AND ({metadata} ->> ${k}::text)::float8 {operator} ${v}::float8)"
                    )
                }
            };
            let _ = write!(sql, " AND {clause}");
        }
        Ok(())
    }
}

fn check_key(key: &str) -> Result<()> {
    if key.contains('\0') {
        return Err(Error::InvalidInput("filter keys must not contain NUL".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn compiles_to_parameterized_sql() {
        let filter = PgFilter::new()
            .eq("lang", "en'; DROP TABLE x; --")
            .ne("draft", true)
            .is_in("tag", ["a", "b"])
            .exists("source")
            .gte("year", 2020.0)
            .lte("year", 2025.0);
        let mut sql = String::from("WHERE TRUE");
        let mut params = Vec::new();
        filter.compile("\"metadata\"", &mut sql, &mut params).unwrap();
        assert_eq!(params.len(), 9);
        assert_eq!(
            sql,
            "WHERE TRUE AND \"metadata\" @> $1::jsonb AND NOT (\"metadata\" @> $2::jsonb) \
             AND \"metadata\" -> $3::text = ANY($4::jsonb[]) AND jsonb_exists(\"metadata\", $5::text) \
             AND (jsonb_typeof(\"metadata\" -> $6::text) = 'number' AND (\"metadata\" ->> $6::text)::float8 >= $7::float8) \
             AND (jsonb_typeof(\"metadata\" -> $8::text) = 'number' AND (\"metadata\" ->> $8::text)::float8 <= $9::float8)"
        );
        assert!(!sql.contains("DROP"));
    }

    #[test]
    fn refuses_what_postgres_cannot_take() {
        let mut params = Vec::new();
        let mut sql = String::new();
        for filter in [
            PgFilter::new().eq("k", "nul\0"),
            PgFilter::new().exists("k\0"),
            PgFilter::new().gte("k", f64::NAN),
            PgFilter::new().is_in("k", ["\0"]),
        ] {
            assert!(filter.compile("m", &mut sql, &mut params).is_err());
        }
        PgFilter::new().compile("m", &mut sql, &mut params).unwrap();
        assert!(sql.is_empty() || !sql.ends_with("AND"));
    }
}
