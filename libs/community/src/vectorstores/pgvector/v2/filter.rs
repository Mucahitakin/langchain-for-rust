//! langchain-postgres v2's filter dicts as SQL, `_create_filter_clause`
//! and `_handle_field_filter`. Values become positional parameters.

use langchain_core::{Error, Result};
use serde_json::Value;

use super::param::PyParam;

/// SQL text and its parameters, numbered from `$1`.
#[derive(Debug, Default)]
pub(crate) struct Bind {
    pub(crate) params: Vec<PyParam>,
}

impl Bind {
    /// Adds a parameter and returns its placeholder.
    pub(crate) fn push(&mut self, value: Value) -> String {
        self.params.push(PyParam(value));
        format!("${}", self.params.len())
    }
}

/// The columns a filter field may name directly.
pub(crate) struct FilterColumns<'a> {
    pub(crate) id: &'a str,
    pub(crate) content: &'a str,
    pub(crate) embedding: &'a str,
    pub(crate) metadata: &'a [String],
    pub(crate) metadata_json: Option<&'a str>,
}

const COMPARISONS: [(&str, &str); 6] =
    [("$eq", "="), ("$ne", "!="), ("$lt", "<"), ("$lte", "<="), ("$gt", ">"), ("$gte", ">=")];
const SUPPORTED: [&str; 15] = [
    "$eq", "$ne", "$lt", "$lte", "$gt", "$gte", "$like", "$ilike", "$and", "$or", "$not", "$in",
    "$nin", "$between", "$exists",
];

fn invalid(message: String) -> Error {
    Error::InvalidInput(message)
}

/// Python's `str.isidentifier`, for the characters a field name can hold.
fn is_identifier(text: &str) -> bool {
    let mut chars = text.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || c == '_')
}

/// Python's type name of a JSON value, for error messages.
fn py_type(value: &Value) -> &'static str {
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

/// `PYTHON_TO_POSTGRES_TYPE_MAP` of a value's Python type.
fn postgres_type(value: &Value) -> Option<&'static str> {
    match value {
        Value::Bool(_) => Some("BOOLEAN"),
        Value::Number(n) if n.is_f64() => Some("FLOAT"),
        Value::Number(_) => Some("INTEGER"),
        Value::String(_) => Some("TEXT"),
        _ => None,
    }
}

/// `_create_filter_clause`: the clause (empty for an empty dict).
pub(crate) fn create_filter_clause(
    filters: &Value,
    columns: &FilterColumns<'_>,
    bind: &mut Bind,
) -> Result<String> {
    let Value::Object(map) = filters else {
        return Err(invalid(format!(
            "Invalid type: Expected a dictionary but got type: {}",
            py_type(filters)
        )));
    };
    if map.len() == 1 {
        let Some((key, value)) = map.iter().next() else {
            return Ok(String::new());
        };
        if !key.starts_with('$') {
            return handle_field_filter(key, value, columns, bind);
        }
        let lower = key.to_lowercase();
        match lower.as_str() {
            "$and" | "$or" => {
                let Value::Array(items) = value else {
                    return Err(invalid(format!(
                        "Expected a list, but got {} for value: {value}",
                        py_type(value)
                    )));
                };
                let op = key[1..].to_uppercase();
                let clauses = items
                    .iter()
                    .map(|item| create_filter_clause(item, columns, bind))
                    .collect::<Result<Vec<_>>>()?;
                match clauses.len() {
                    0 => Err(invalid(
                        "Invalid filter condition. Expected a dictionary but got an empty \
                         dictionary"
                            .into(),
                    )),
                    1 => Ok(clauses.into_iter().next().unwrap_or_default()),
                    _ => Ok(format!("({})", clauses.join(&format!(" {op} ")))),
                }
            }
            "$not" => match value {
                Value::Array(items) => {
                    let clauses = items
                        .iter()
                        .map(|item| {
                            create_filter_clause(item, columns, bind).map(|c| format!("NOT {c}"))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    Ok(format!("({})", clauses.join(" AND ")))
                }
                Value::Object(_) => {
                    Ok(format!("(NOT {})", create_filter_clause(value, columns, bind)?))
                }
                other => Err(invalid(format!(
                    "Invalid filter condition. Expected a dictionary or a list but got: {}",
                    py_type(other)
                ))),
            },
            _ => Err(invalid(format!(
                "Invalid filter condition. Expected $and, $or or $not but got: {key}"
            ))),
        }
    } else if map.len() > 1 {
        if let Some(key) = map.keys().find(|k| k.starts_with('$')) {
            return Err(invalid(format!(
                "Invalid filter condition. Expected a field but got: {key}"
            )));
        }
        let clauses = map
            .iter()
            .map(|(k, v)| handle_field_filter(k, v, columns, bind))
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("({})", clauses.join(" AND ")))
    } else {
        Ok(String::new())
    }
}

/// `_handle_field_filter`.
fn handle_field_filter(
    field: &str,
    value: &Value,
    columns: &FilterColumns<'_>,
    bind: &mut Bind,
) -> Result<String> {
    if field.starts_with('$') {
        return Err(invalid(format!(
            "Invalid filter condition. Expected a field but got an operator: {field}"
        )));
    }
    if !(is_identifier(field) || field.split('.').all(is_identifier)) {
        return Err(invalid(format!("Invalid field name: {field}. Expected a valid identifier.")));
    }
    let (operator, filter_value) = match value {
        Value::Object(spec) => {
            if spec.len() != 1 {
                let keys: Vec<String> = spec.keys().take(3).map(|k| format!("'{k}'")).collect();
                return Err(invalid(format!(
                    "Invalid filter condition. Expected a value which is a dictionary with a \
                     single key that corresponds to an operator but got a dictionary with {} \
                     keys. The first few keys are: [{}]",
                    spec.len(),
                    keys.join(", ")
                )));
            }
            let Some((operator, filter_value)) = spec.iter().next() else {
                return Err(invalid("empty filter".into()));
            };
            if !SUPPORTED.contains(&operator.as_str()) {
                return Err(invalid(format!(
                    "Invalid operator: {operator}. Expected one of {{{}}}",
                    SUPPORTED.iter().map(|o| format!("'{o}'")).collect::<Vec<_>>().join(", ")
                )));
            }
            (operator.as_str(), filter_value)
        }
        other => ("$eq", other),
    };
    let mut selector = field.to_owned();
    let field_column = field.split('.').next().unwrap_or_default();
    if let Some(json) = columns.metadata_json
        && !columns.metadata.iter().any(|c| c == field_column)
        && ![columns.id, columns.content, columns.embedding].contains(&field_column)
    {
        selector = format!("{json}.{selector}");
    }
    if selector.contains('.') {
        let parts: Vec<&str> = selector.split('.').collect();
        let last = parts.len() - 1;
        selector = parts
            .iter()
            .enumerate()
            .map(|(i, part)| match i {
                0 => (*part).to_owned(),
                i if i == last => format!(">'{part}'"),
                _ => format!("'{part}'"),
            })
            .collect::<Vec<_>>()
            .join("->");
        let typed = match filter_value {
            Value::Array(items) => {
                items.first().ok_or_else(|| invalid("list index out of range".into()))?
            }
            other => other,
        };
        let Some(pg_type) = postgres_type(typed) else {
            return Err(invalid(format!("Unsupported type: {}", py_type(typed))));
        };
        if pg_type != "TEXT" && operator != "$exists" {
            selector = format!("({selector})::{pg_type}");
        }
    }
    if let Some((_, native)) = COMPARISONS.iter().find(|(op, _)| *op == operator) {
        let p = bind.push(filter_value.clone());
        return Ok(format!("{selector} {native} {p}"));
    }
    match operator {
        "$between" => {
            let pair = match filter_value {
                Value::Array(items) if items.len() == 2 => items,
                _ => {
                    return Err(invalid(
                        "$between expects a list of two values (low, high)".into(),
                    ));
                }
            };
            let low = bind.push(pair[0].clone());
            let high = bind.push(pair[1].clone());
            Ok(format!("({selector} BETWEEN {low} AND {high})"))
        }
        "$in" | "$nin" => {
            let values: Vec<Value> = match filter_value {
                Value::Array(items) => items.clone(),
                // Python iterates a string's characters.
                Value::String(s) => s.chars().map(|c| Value::String(c.into())).collect(),
                other => {
                    return Err(invalid(format!(
                        "'{}' object is not iterable",
                        py_type(other).trim_start_matches("<class '").trim_end_matches("'>")
                    )));
                }
            };
            for v in &values {
                if !matches!(v, Value::String(_) | Value::Number(_)) {
                    return Err(Error::InvalidInput(format!(
                        "Unsupported type: {} for value: {v}",
                        py_type(v)
                    )));
                }
            }
            let p = bind.push(filter_value.clone());
            if operator == "$in" {
                Ok(format!("{selector} = ANY({p})"))
            } else {
                Ok(format!("{selector} <> ALL ({p})"))
            }
        }
        "$like" | "$ilike" => {
            let p = bind.push(filter_value.clone());
            let op = if operator == "$like" { "LIKE" } else { "ILIKE" };
            Ok(format!("({selector} {op} {p})"))
        }
        "$exists" => match filter_value {
            Value::Bool(true) => Ok(format!("({selector} IS NOT NULL)")),
            Value::Bool(false) => Ok(format!("({selector} IS NULL)")),
            other => Err(invalid(format!(
                "Expected a boolean value for $exists operator, but got: {other}"
            ))),
        },
        // `$and`, `$or` and `$not` under a field: Python's bare
        // `NotImplementedError()`.
        other => Err(Error::InvalidInput(format!("unsupported field operator {other}"))),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn compile(filter: Value) -> (String, Vec<Value>) {
        let metadata = vec!["source".to_owned(), "year".to_owned()];
        let columns = FilterColumns {
            id: "langchain_id",
            content: "content",
            embedding: "embedding",
            metadata: &metadata,
            metadata_json: Some("langchain_metadata"),
        };
        let mut bind = Bind::default();
        let sql = create_filter_clause(&filter, &columns, &mut bind).unwrap();
        (sql, bind.params.into_iter().map(|p| p.0).collect())
    }

    #[test]
    fn writes_langchain_postgres_clauses() {
        assert_eq!(compile(json!({"source": "a"})).0, "source = $1");
        assert_eq!(
            compile(json!({"$and": [{"year": {"$lt": 2020}}, {"source": {"$in": ["a", "b"]}}]})).0,
            "(year < $1 AND source = ANY($2))"
        );
        assert_eq!(compile(json!({"topic": "x"})).0, "langchain_metadata->>'topic' = $1");
        assert_eq!(
            compile(json!({"page": {"$gte": 3}})).0,
            "(langchain_metadata->>'page')::INTEGER >= $1"
        );
        assert_eq!(
            compile(json!({"a.b": {"$between": [1.5, 2.5]}})).0,
            "((langchain_metadata->'a'->>'b')::FLOAT BETWEEN $1 AND $2)"
        );
        assert_eq!(
            compile(json!({"flag": {"$exists": true}})).0,
            "(langchain_metadata->>'flag' IS NOT NULL)"
        );
        assert_eq!(
            compile(json!({"$not": [{"source": "a"}, {"year": 1}]})).0,
            "(NOT source = $1 AND NOT year = $2)"
        );
        assert_eq!(
            compile(json!({"source": {"$nin": ["a"]}, "year": 2})).0,
            "(source <> ALL ($1) AND year = $2)"
        );
        assert_eq!(compile(json!({})).0, "");
    }

    #[test]
    fn refuses_what_python_refuses() {
        let metadata: Vec<String> = Vec::new();
        let columns = FilterColumns {
            id: "i",
            content: "c",
            embedding: "e",
            metadata: &metadata,
            metadata_json: None,
        };
        for bad in [
            json!({"$foo": 1}),
            json!({"a": {"$regex": "x"}}),
            json!({"a b": 1}),
            json!({"a": {"$in": [true]}}),
            json!({"a": {"$exists": 1}}),
            json!({"a": 1, "$or": []}),
            json!({"$and": []}),
        ] {
            assert!(create_filter_clause(&bad, &columns, &mut Bind::default()).is_err(), "{bad}");
        }
    }
}
