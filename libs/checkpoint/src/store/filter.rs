//! Search filters, as in Python's `InMemoryStore` (`_compare_values`,
//! `_apply_operator`).

use std::cmp::Ordering;

use langchain_core::utils::python::{PYTHON_FLOAT_KEY, non_finite_float};
use langchain_core::{Error, Result};
use serde_json::{Map, Value};

/// Operators a filter may use. Python `SearchOp.filter`.
pub const FILTER_OPERATORS: [&str; 6] = ["$eq", "$ne", "$gt", "$gte", "$lt", "$lte"];

/// Fails, like Python's `ValueError("Unsupported operator")`, if the filter
/// uses an operator other than [`FILTER_OPERATORS`].
pub fn check_filter(filter: &Map<String, Value>) -> Result<()> {
    filter.values().try_for_each(check_condition)
}

fn check_condition(condition: &Value) -> Result<()> {
    match condition {
        Value::Object(map) if is_operators(map) => {
            for (operator, _) in map {
                if !FILTER_OPERATORS.contains(&operator.as_str()) {
                    return Err(Error::InvalidInput(format!("unsupported operator: {operator}")));
                }
            }
            Ok(())
        }
        Value::Object(map) => map.values().try_for_each(check_condition),
        Value::Array(items) => items.iter().try_for_each(check_condition),
        _ => Ok(()),
    }
}

/// Whether an object is a set of operators: any key starts with `$`, unless
/// it stands for a non-finite float.
pub(crate) fn is_operators(map: &Map<String, Value>) -> bool {
    let float = map.len() == 1
        && map
            .get(PYTHON_FLOAT_KEY)
            .is_some_and(|token| matches!(token.as_str(), Some("NaN" | "Infinity" | "-Infinity")));
    !float && map.keys().any(|k| k.starts_with('$'))
}

/// Whether `value` passes `filter`. Each filter key names a top-level field
/// of the value; its condition is
///
/// - an object with `$`-operators (`{"$gt": 4.99, "$ne": 7}`): all must hold;
/// - another object: the field must be an object whose fields match the
///   condition's fields, recursively (extra fields are allowed);
/// - an array: the field must be an array of the same length whose elements
///   match pairwise;
/// - anything else: the field must equal it.
///
/// Numbers compare by value (`1` equals `1.0`); booleans never equal numbers.
/// `$gt`, `$gte`, `$lt` and `$lte` compare as numbers when both sides are
/// numbers, booleans or numeric strings (as Python's `float()`), otherwise
/// two strings compare by code point; anything else does not match. A
/// missing field is `null`. `NaN` and the infinities, given as
/// [`float_value`](langchain_core::utils::python::float_value) objects,
/// compare as Python's floats: `NaN` equals nothing. Unknown operators match
/// nothing; reject them up front with [`check_filter`].
pub fn matches_filter(value: &Value, filter: &Map<String, Value>) -> bool {
    filter.iter().all(|(field, condition)| compare(value.get(field), condition))
}

fn compare(value: Option<&Value>, condition: &Value) -> bool {
    match condition {
        float if non_finite_float(float).is_some() => json_eq(value.unwrap_or(&Value::Null), float),
        Value::Object(map) if is_operators(map) => {
            map.iter().all(|(operator, operand)| apply(value, operator, operand))
        }
        Value::Object(map) => match value {
            Some(Value::Object(fields)) => {
                map.iter().all(|(field, inner)| compare(fields.get(field), inner))
            }
            _ => false,
        },
        Value::Array(expected) => match value {
            Some(Value::Array(items)) => {
                items.len() == expected.len()
                    && items.iter().zip(expected).all(|(item, inner)| compare(Some(item), inner))
            }
            _ => false,
        },
        scalar => json_eq(value.unwrap_or(&Value::Null), scalar),
    }
}

fn apply(value: Option<&Value>, operator: &str, operand: &Value) -> bool {
    let value = value.unwrap_or(&Value::Null);
    match operator {
        "$eq" => json_eq(value, operand),
        "$ne" => !json_eq(value, operand),
        "$gt" => order(value, operand).is_some_and(Ordering::is_gt),
        "$gte" => order(value, operand).is_some_and(Ordering::is_ge),
        "$lt" => order(value, operand).is_some_and(Ordering::is_lt),
        "$lte" => order(value, operand).is_some_and(Ordering::is_le),
        _ => false,
    }
}

/// Deep equality with numbers compared by value.
pub(crate) fn json_eq(a: &Value, b: &Value) -> bool {
    if let (Some(x), Some(y)) = (non_finite_float(a), non_finite_float(b)) {
        return x == y;
    }
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x == y,
            _ => match (x.as_u64(), y.as_u64()) {
                (Some(x), Some(y)) => x == y,
                _ => x.as_f64() == y.as_f64(),
            },
        },
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| json_eq(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| json_eq(v, w)))
        }
        _ => a == b,
    }
}

/// Python's `float()` of a JSON value, if it has one.
fn as_float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
        Value::String(s) => {
            let s = s.trim();
            let plain: String = s.chars().filter(|c| *c != '_').collect();
            // Python allows single underscores between digits only.
            if s.starts_with('_') || s.ends_with('_') || s.contains("__") {
                return None;
            }
            plain.parse().ok()
        }
        other => non_finite_float(other),
    }
}

fn order(value: &Value, operand: &Value) -> Option<Ordering> {
    match (as_float(value), as_float(operand)) {
        (Some(a), Some(b)) => a.partial_cmp(&b),
        _ => match (value, operand) {
            (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
            _ => None,
        },
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::utils::python::float_value;
    use serde_json::json;

    use super::*;

    fn passes(value: Value, filter: Value) -> bool {
        matches_filter(&value, filter.as_object().unwrap())
    }

    #[test]
    fn equality_and_nesting() {
        let doc = json!({"a": 1, "s": "x", "o": {"b": 2, "c": [1, {"d": 3, "e": 4}]}, "n": null});
        assert!(passes(doc.clone(), json!({"a": 1.0, "s": "x"})));
        assert!(!passes(doc.clone(), json!({"a": true})));
        assert!(passes(doc.clone(), json!({"o": {"b": 2}})));
        assert!(passes(doc.clone(), json!({"o": {"c": [1, {"d": 3}]}})));
        assert!(!passes(doc.clone(), json!({"o": {"c": [1]}})));
        assert!(passes(doc.clone(), json!({"n": null, "missing": null})));
        assert!(!passes(doc.clone(), json!({"s": {"x": 1}})));
        // $eq is exact deep equality, not a partial match.
        assert!(!passes(doc.clone(), json!({"o": {"$eq": {"b": 2}}})));
        assert!(!passes(json!("scalar"), json!({"a": 1})));
    }

    #[test]
    fn operators() {
        let doc = json!({"p": 5, "f": 4.99, "s": "m", "num": "10", "t": true});
        assert!(passes(doc.clone(), json!({"p": {"$gt": 4.99, "$lte": 5}})));
        assert!(!passes(doc.clone(), json!({"p": {"$gt": 5}})));
        assert!(passes(doc.clone(), json!({"f": {"$gte": 4.99, "$lt": 5}})));
        assert!(passes(doc.clone(), json!({"p": {"$ne": 4}, "missing": {"$ne": 1}})));
        assert!(passes(doc.clone(), json!({"p": {"$eq": 5.0}})));
        assert!(passes(doc.clone(), json!({"s": {"$gt": "a", "$lt": "n"}})));
        // Numeric strings compare as numbers, as Python's float() does.
        assert!(passes(doc.clone(), json!({"num": {"$gt": 9}})));
        assert!(passes(doc.clone(), json!({"num": {"$gt": "9"}})));
        assert!(passes(doc.clone(), json!({"t": {"$gte": 1}})));
        assert!(!passes(doc.clone(), json!({"missing": {"$gt": 0}})));
        assert!(!passes(doc.clone(), json!({"s": {"$gt": 1}})));
        assert!(!passes(doc, json!({"p": {"$regex": "x"}})));
    }

    #[test]
    fn unknown_operators_are_rejected() {
        let bad = json!({"a": {"$in": [1]}});
        assert!(check_filter(bad.as_object().unwrap()).is_err());
        let nested = json!({"a": {"b": {"$foo": 1}}});
        assert!(check_filter(nested.as_object().unwrap()).is_err());
        let good = json!({"a": {"$gt": 1, "$ne": 3}, "b": {"c": 1}, "d": [1]});
        assert!(check_filter(good.as_object().unwrap()).is_ok());
    }

    #[test]
    fn non_finite_floats_compare_as_in_python() {
        let (nan, inf) = (float_value(f64::NAN), float_value(f64::INFINITY));
        let below = float_value(f64::NEG_INFINITY);
        let doc = json!({"p": 5, "nan": nan, "inf": inf, "n": null});
        let condition = json!({"p": {"$lt": inf, "$gt": below, "$ne": nan}});
        assert!(check_filter(condition.as_object().unwrap()).is_ok());
        assert!(passes(doc.clone(), condition));
        assert!(passes(doc.clone(), json!({"inf": inf})));
        assert!(passes(doc.clone(), json!({"inf": {"$eq": inf, "$gte": inf, "$gt": 5}})));
        for filter in [
            json!({"p": inf}),
            json!({"p": {"$lt": nan}}),
            json!({"n": nan}),
            json!({"n": {"$lt": inf}}),
            json!({"nan": nan}),
            json!({"nan": {"$eq": nan}}),
            json!({"inf": below}),
        ] {
            assert!(check_filter(filter.as_object().unwrap()).is_ok());
            assert!(!passes(doc.clone(), filter.clone()), "{filter}");
        }
        assert!(passes(doc, json!({"nan": {"$ne": nan}})));
        let bad = json!({"a": {"$python_float": "1.5"}});
        assert!(check_filter(bad.as_object().unwrap()).is_err());
    }

    #[test]
    fn python_float_strings() {
        assert_eq!(as_float(&json!(" 1_000.5 ")), Some(1000.5));
        assert_eq!(as_float(&json!("1__0")), None);
        assert_eq!(as_float(&json!("abc")), None);
        assert_eq!(as_float(&json!(null)), None);
    }
}
