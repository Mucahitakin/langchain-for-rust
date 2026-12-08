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
    Dict(Value),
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

    /// Requires `filter`, a filter in the dictionary form of Python's
    /// `langchain-postgres` `PGVector`: `{"field": value}` or
    /// `{"field": {"$op": value}}` with `$eq`, `$ne`, `$lt`, `$lte`, `$gt`,
    /// `$gte`, `$in`, `$nin`, `$between`, `$like`, `$ilike` or `$exists`, and
    /// `{"$and": [...]}`, `{"$or": [...]}` or `{"$not": ...}` around them. It is
    /// compiled to the same SQL as Python's, with every value a query
    /// parameter; a filter Python refuses fails the search with Python's
    /// message.
    #[must_use]
    pub fn dict(mut self, filter: Value) -> Self {
        self.conditions.push(Condition::Dict(filter));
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
                Condition::Dict(filter) => dict_clause(metadata, filter, params)?,
            };
            let _ = write!(sql, " AND {clause}");
        }
        Ok(())
    }
}

fn push(params: &mut Vec<Param>, value: Param) -> usize {
    params.push(value);
    params.len()
}

fn invalid(message: String) -> Error {
    Error::InvalidInput(message)
}

/// Python's `type(value)` text.
fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "<class 'NoneType'>",
        Value::Bool(_) => "<class 'bool'>",
        Value::Number(n) if n.is_f64() => "<class 'float'>",
        Value::Number(_) => "<class 'int'>",
        Value::String(_) => "<class 'str'>",
        Value::Array(_) => "<class 'list'>",
        Value::Object(_) => "<class 'dict'>",
    }
}

/// Python's `str` of a scalar, as `str(val)` coerces `$in` values.
fn python_text(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        Value::Number(n) => crate::vectorstores::python_repr::python_number(n),
        other => other.to_string(),
    }
}

/// Python's `str.isidentifier`, close enough for metadata keys.
fn is_identifier(field: &str) -> bool {
    let mut chars = field.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

/// langchain-postgres's `_create_filter_clause`.
fn dict_clause(metadata: &str, filter: &Value, params: &mut Vec<Param>) -> Result<String> {
    let Value::Object(map) = filter else {
        return Err(invalid(format!(
            "Invalid type: Expected a dictionary but got type: {}",
            python_type(filter)
        )));
    };
    let combine = |clauses: Vec<String>, joint: &str| match clauses.len() {
        0 => Err(invalid(
            "Invalid filter condition. Expected a dictionary but got an empty dictionary".into(),
        )),
        1 => Ok(clauses.into_iter().next().unwrap_or_default()),
        _ => Ok(format!("({})", clauses.join(joint))),
    };
    let mut entries = map.iter();
    match (entries.next(), map.len()) {
        (None, _) => Err(invalid("Got an empty dictionary for filters.".into())),
        (Some((key, value)), 1) if key.starts_with('$') => {
            let operator = key.to_lowercase();
            let list = |value: &Value| match value {
                Value::Array(items) => Ok(items.clone()),
                other => Err(invalid(format!(
                    "Expected a list, but got {} for value: {other}",
                    python_type(other)
                ))),
            };
            match operator.as_str() {
                "$and" | "$or" => {
                    let clauses = list(value)?
                        .iter()
                        .map(|item| dict_clause(metadata, item, params))
                        .collect::<Result<Vec<_>>>()?;
                    combine(clauses, if operator == "$and" { " AND " } else { " OR " })
                }
                "$not" => match value {
                    Value::Array(items) => {
                        let clauses = items
                            .iter()
                            .map(|item| {
                                Ok(format!("NOT ({})", dict_clause(metadata, item, params)?))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        Ok(if clauses.is_empty() {
                            "TRUE".into()
                        } else {
                            format!("({})", clauses.join(" AND "))
                        })
                    }
                    Value::Object(_) => {
                        Ok(format!("NOT ({})", dict_clause(metadata, value, params)?))
                    }
                    other => Err(invalid(format!(
                        "Invalid filter condition. Expected a dictionary or a list but got: {}",
                        python_type(other)
                    ))),
                },
                _ => Err(invalid(format!(
                    "Invalid filter condition. Expected $and, $or or $not but got: {key}"
                ))),
            }
        }
        (Some((key, value)), 1) => field_clause(metadata, key, value, params),
        _ => {
            if let Some(key) = map.keys().find(|key| key.starts_with('$')) {
                return Err(invalid(format!(
                    "Invalid filter condition. Expected a field but got: {key}"
                )));
            }
            let clauses = map
                .iter()
                .map(|(key, value)| field_clause(metadata, key, value, params))
                .collect::<Result<Vec<_>>>()?;
            combine(clauses, " AND ")
        }
    }
}

/// langchain-postgres's `_handle_field_filter`.
fn field_clause(
    metadata: &str,
    field: &str,
    value: &Value,
    params: &mut Vec<Param>,
) -> Result<String> {
    if field.starts_with('$') {
        return Err(invalid(format!(
            "Invalid filter condition. Expected a field but got an operator: {field}"
        )));
    }
    if !is_identifier(field) {
        return Err(invalid(format!("Invalid field name: {field}. Expected a valid identifier.")));
    }
    let (operator, filter_value) = match value {
        Value::Object(spec) => {
            let mut entries = spec.iter();
            let (Some((operator, filter_value)), None) = (entries.next(), entries.next()) else {
                let keys: Vec<String> = spec.keys().take(3).map(|k| format!("'{k}'")).collect();
                return Err(invalid(format!(
                    "Invalid filter condition. Expected a value which is a dictionary with a \
                     single key that corresponds to an operator but got a dictionary with {} \
                     keys. The first few keys are: [{}]",
                    spec.len(),
                    keys.join(", ")
                )));
            };
            const SUPPORTED: [&str; 15] = [
                "$eq", "$ne", "$lt", "$lte", "$gt", "$gte", "$like", "$ilike", "$and", "$or",
                "$not", "$in", "$nin", "$between", "$exists",
            ];
            if !SUPPORTED.contains(&operator.as_str()) {
                return Err(invalid(format!(
                    "Invalid operator: {operator}. Expected one of {{'{}'}}",
                    SUPPORTED.join("', '")
                )));
            }
            (operator.as_str(), filter_value)
        }
        _ => ("$eq", value),
    };
    let path_match = |params: &mut Vec<Param>, native: &str, value: &Value| -> Result<String> {
        let object = json!({"value": value});
        check_json(&object)?;
        let p = push(params, Box::new(format!("$.{field} {native} $value")));
        let v = push(params, Box::new(object));
        Ok(format!("jsonb_path_match({metadata}, ${p}::text::jsonpath, ${v}::jsonb)"))
    };
    let native = match operator {
        "$eq" => Some("=="),
        "$ne" => Some("!="),
        "$lt" => Some("<"),
        "$lte" => Some("<="),
        "$gt" => Some(">"),
        "$gte" => Some(">="),
        _ => None,
    };
    if let Some(native) = native {
        return path_match(params, native, filter_value);
    }
    match operator {
        "$between" => {
            let (low, high) = match filter_value {
                Value::Array(items) if items.len() == 2 => (&items[0], &items[1]),
                _ => {
                    return Err(invalid(format!(
                        "$between expects two values, got {filter_value}"
                    )));
                }
            };
            let lower = path_match(params, ">=", low)?;
            let upper = path_match(params, "<=", high)?;
            Ok(format!("({lower} AND {upper})"))
        }
        "$in" | "$nin" | "$like" | "$ilike" => {
            let k = push(params, Box::new(field.to_owned()));
            let queried = format!("({metadata} ->> ${k}::text)");
            if operator == "$like" || operator == "$ilike" {
                let Value::String(pattern) = filter_value else {
                    return Err(invalid(format!(
                        "{operator} expects a string pattern, got {filter_value}"
                    )));
                };
                if pattern.contains('\0') {
                    return Err(invalid("filter values must not contain NUL".into()));
                }
                let v = push(params, Box::new(pattern.clone()));
                let keyword = if operator == "$like" { "LIKE" } else { "ILIKE" };
                return Ok(format!("{queried} {keyword} ${v}::text"));
            }
            let values: Vec<Value> = match filter_value {
                Value::Array(items) => items.clone(),
                // Python iterates over the characters of a string.
                Value::String(text) => text.chars().map(|c| Value::String(c.into())).collect(),
                other => {
                    return Err(invalid(format!(
                        "'{}' object is not iterable",
                        python_type(other).trim_start_matches("<class '").trim_end_matches("'>")
                    )));
                }
            };
            let mut placeholders = Vec::with_capacity(values.len());
            for value in &values {
                if !matches!(value, Value::String(_) | Value::Number(_)) {
                    let shown = match value {
                        Value::Bool(true) => "True".to_owned(),
                        Value::Bool(false) => "False".to_owned(),
                        Value::Null => "None".to_owned(),
                        other => other.to_string(),
                    };
                    return Err(Error::InvalidInput(format!(
                        "Unsupported type: {} for value: {shown}",
                        python_type(value)
                    )));
                }
                let text = python_text(value);
                if text.contains('\0') {
                    return Err(invalid("filter values must not contain NUL".into()));
                }
                let n = push(params, Box::new(text));
                placeholders.push(format!("${n}::text"));
            }
            let contained = if placeholders.is_empty() {
                "FALSE".to_owned()
            } else {
                format!("{queried} IN ({})", placeholders.join(", "))
            };
            Ok(if operator == "$in" { contained } else { format!("NOT ({contained})") })
        }
        "$exists" => {
            let Value::Bool(exists) = filter_value else {
                return Err(invalid(format!(
                    "Expected a boolean value for $exists operator, but got: {filter_value}"
                )));
            };
            let k = push(params, Box::new(field.to_owned()));
            let condition = format!("jsonb_exists({metadata}, ${k}::text)");
            Ok(if *exists { condition } else { format!("NOT ({condition})") })
        }
        // `$and`, `$or` and `$not` under a field.
        _ => Err(Error::InvalidInput(String::new())),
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
