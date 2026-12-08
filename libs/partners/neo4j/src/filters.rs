//! Metadata filters for vector search, turned into a Cypher `WHERE` clause
//! as `neo4j_graphrag.filters.get_metadata_filter` does.
//!
//! A filter is a JSON object. `{"genre": "drama"}` tests equality; an
//! object value names one operator: `$eq`, `$ne`, `$lt`, `$lte`, `$gt`,
//! `$gte`, `$in`, `$nin`, `$like` (substring, a trailing `%` is ignored),
//! `$ilike` (the same, ignoring case) or `$between` (`[low, high]`,
//! inclusive). Several keys are joined with `AND`; `$and` and `$or` take a
//! list of filters. Values are always sent as query parameters.

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

const OPERATORS: [&str; 11] =
    ["$eq", "$ne", "$lt", "$lte", "$gt", "$gte", "$in", "$nin", "$like", "$ilike", "$between"];

/// The `WHERE` clause for `filter` on the node `node_alias`, and its
/// parameters (`param_0`, `param_1`, …).
pub fn get_metadata_filter(
    filter: &Value,
    node_alias: &str,
) -> Result<(String, Map<String, Value>)> {
    let mut params = Map::new();
    let clause = construct(filter, &mut params, node_alias)?;
    Ok((clause, params))
}

fn invalid(message: String) -> Error {
    Error::InvalidInput(message)
}

fn add(params: &mut Map<String, Value>, value: Value) -> String {
    let name = format!("param_{}", params.len());
    params.insert(name.clone(), value);
    name
}

/// A property name, backtick-quoted unless it is a plain identifier.
pub(crate) fn safe_field_cypher(field: &str) -> String {
    let mut chars = field.chars();
    let plain = chars.next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_');
    if plain { field.to_owned() } else { format!("`{}`", field.replace('`', "``")) }
}

fn construct(filter: &Value, params: &mut Map<String, Value>, alias: &str) -> Result<String> {
    let Some(map) = filter.as_object() else {
        return Err(invalid(format!("Filter must be a dictionary, got {filter}")));
    };
    if map.len() > 1 {
        let parts: Vec<Value> = map
            .iter()
            .map(|(k, v)| {
                let mut one = Map::new();
                one.insert(k.clone(), v.clone());
                Value::Object(one)
            })
            .collect();
        let mut and = Map::new();
        and.insert("$and".into(), Value::Array(parts));
        return construct(&Value::Object(and), params, alias);
    }
    let Some((key, value)) = map.iter().next() else {
        return Err(invalid("the filter is empty".into()));
    };
    if !key.starts_with('$') {
        return field_filter(key, value, params, alias);
    }
    let Some(list) = value.as_array() else {
        return Err(invalid(format!("Expected a list, but got {value} for value: {value}")));
    };
    let joiner = match key.to_lowercase().as_str() {
        "$and" => " AND ",
        "$or" => " OR ",
        _ => return Err(invalid(format!("Unsupported operator: {key}"))),
    };
    let parts = list
        .iter()
        .map(|item| construct(item, params, alias).map(|clause| format!("({clause})")))
        .collect::<Result<Vec<_>>>()?;
    Ok(parts.join(joiner))
}

fn field_filter(
    field: &str,
    value: &Value,
    params: &mut Map<String, Value>,
    alias: &str,
) -> Result<String> {
    let (operator, operand) = match value {
        Value::Object(spec) => {
            if spec.len() != 1 {
                let keys: Vec<&String> = spec.keys().take(3).collect();
                return Err(invalid(format!(
                    "Invalid filter condition. Expected a value which is a dictionary with a \
                     single key that corresponds to an operator but got a dictionary with {} \
                     keys. The first few keys are: {keys:?}",
                    spec.len()
                )));
            }
            let Some((operator, operand)) = spec.iter().next() else {
                return Err(invalid("the filter condition is empty".into()));
            };
            let operator = operator.to_lowercase();
            if !OPERATORS.contains(&operator.as_str()) {
                return Err(invalid(format!(
                    "Invalid operator: {operator}. Expected one of {OPERATORS:?}"
                )));
            }
            (operator, operand)
        }
        other => ("$eq".to_owned(), other),
    };
    let lhs = format!("{alias}.{}", safe_field_cypher(field));
    if operator == "$between" {
        let bounds = operand.as_array().filter(|b| b.len() == 2).ok_or_else(|| {
            invalid(format!("Expected lower and upper bounds in a list, got {operand}"))
        })?;
        let low = add(params, bounds[0].clone());
        let high = add(params, bounds[1].clone());
        return Ok(format!("${low} <= {lhs} <= ${high}"));
    }
    let (lhs, cypher_operator, operand) = match operator.as_str() {
        "$eq" => (lhs, "=", operand.clone()),
        "$ne" => (lhs, "<>", operand.clone()),
        "$lt" => (lhs, "<", operand.clone()),
        "$gt" => (lhs, ">", operand.clone()),
        "$lte" => (lhs, "<=", operand.clone()),
        "$gte" => (lhs, ">=", operand.clone()),
        "$in" | "$nin" => {
            let items = operand
                .as_array()
                .ok_or_else(|| invalid(format!("Expected a list of values, got {operand}")))?;
            if let Some(bad) = items.iter().find(|v| !(v.is_string() || v.is_number())) {
                return Err(invalid(format!("Unsupported type for value: {bad}")));
            }
            let lhs = if operator == "$nin" { format!("NOT {lhs}") } else { lhs };
            (lhs, "IN", operand.clone())
        }
        _ => {
            // $like and $ilike
            let text = operand
                .as_str()
                .ok_or_else(|| invalid(format!("Expected string value, got {operand}")))?
                .trim_end_matches('%');
            if operator == "$ilike" {
                (format!("toLower({lhs})"), "CONTAINS", Value::String(text.to_lowercase()))
            } else {
                (lhs, "CONTAINS", Value::String(text.to_owned()))
            }
        }
    };
    let name = add(params, operand);
    Ok(format!("{lhs} {cypher_operator} ${name}"))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn clause(filter: Value) -> (String, Value) {
        let (clause, params) = get_metadata_filter(&filter, "node").unwrap_or_default();
        (clause, Value::Object(params))
    }

    #[test]
    fn builds_clauses_like_python() {
        assert_eq!(clause(json!({"a": 1})), ("node.a = $param_0".into(), json!({"param_0": 1})));
        assert_eq!(
            clause(json!({"a": {"$between": [1, 2]}, "b c": {"$nin": ["x"]}})),
            (
                "($param_0 <= node.a <= $param_1) AND (NOT node.`b c` IN $param_2)".into(),
                json!({"param_0": 1, "param_1": 2, "param_2": ["x"]})
            )
        );
        assert_eq!(
            clause(json!({"$or": [{"t": {"$ilike": "AB%"}}, {"t": {"$like": "c"}}]})),
            (
                "(toLower(node.t) CONTAINS $param_0) OR (node.t CONTAINS $param_1)".into(),
                json!({"param_0": "ab", "param_1": "c"})
            )
        );
        for bad in [
            json!({"a": {"$x": 1}}),
            json!({"$and": 1}),
            json!({"a": {"$in": [{}]}}),
            json!({"a": {"$gt": 1, "$lt": 2}}),
            json!([1]),
            json!({"$not": []}),
        ] {
            assert!(get_metadata_filter(&bad, "node").is_err(), "{bad}");
        }
    }
}
