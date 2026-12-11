//! The endpoint components of the azure-cosmos query pipeline
//! (`_PipelineExecutionContext`): aggregates, `DISTINCT` (ordered and
//! unordered), `OFFSET`, `TOP` and `LIMIT`, applied in that order to the
//! items the partition aggregators return.

use std::cmp::Ordering;
use std::collections::HashSet;

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::client::{compare_order_by_item, type_ord};

/// A Python number: `int` (arbitrary precision, kept to `i128`) or
/// `float`.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Num {
    Int(i128),
    Float(f64),
}

impl Num {
    /// A JSON number (or a bool, a `numbers.Number` in Python).
    fn of(value: &Value) -> Option<Self> {
        match value {
            Value::Bool(b) => Some(Self::Int(i128::from(*b))),
            Value::Number(n) => Some(if let Some(i) = n.as_i64() {
                Self::Int(i128::from(i))
            } else if let Some(u) = n.as_u64() {
                Self::Int(i128::from(u))
            } else {
                Self::Float(n.as_f64().unwrap_or(0.0))
            }),
            _ => None,
        }
    }

    #[allow(clippy::cast_precision_loss)]
    fn as_f64(self) -> f64 {
        match self {
            Self::Int(i) => i as f64,
            Self::Float(f) => f,
        }
    }

    /// `a + b` with Python's int/float promotion.
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Self::Int(a.wrapping_add(b)),
            (a, b) => Self::Float(a.as_f64() + b.as_f64()),
        }
    }

    fn to_value(self) -> Value {
        match self {
            Self::Int(i) => i64::try_from(i)
                .map(Value::from)
                .or_else(|_| u64::try_from(i).map(Value::from))
                .unwrap_or_else(|_| Value::from(self.as_f64())),
            Self::Float(f) => Value::from(f),
        }
    }
}

/// Python's type name of a JSON value, for `TypeError` messages.
fn py_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn type_error(message: String) -> Error {
    Error::InvalidInput(format!("TypeError: {message}"))
}

/// The number of a `+=` operand, or Python's `TypeError`.
fn operand(left: &str, other: &Value) -> Result<Num> {
    Num::of(other).ok_or_else(|| {
        type_error(format!("unsupported operand type(s) for +=: '{left}' and '{}'", py_type(other)))
    })
}

/// One of `_AverageAggregator`, `_CountAggregator`, `_MaxAggregator`,
/// `_MinAggregator` and `_SumAggregator`.
#[derive(Debug, Clone)]
enum Aggregator {
    Average { sum: Option<f64>, count: Num },
    Count(Num),
    Max(Option<Value>),
    Min(Option<Value>),
    Sum(Option<Num>),
}

/// `_OrderByHelper.compare` of two items, raising on an unknown type.
fn compare_items(a: &Value, b: &Value) -> Result<Ordering> {
    let mut wa = Map::new();
    wa.insert("item".into(), a.clone());
    let mut wb = Map::new();
    wb.insert("item".into(), b.clone());
    let (wa, wb) = (Value::Object(wa), Value::Object(wb));
    type_ord(&wa)?;
    type_ord(&wb)?;
    Ok(compare_order_by_item(&wa, &wb))
}

impl Aggregator {
    fn new(operator: &str) -> Option<Self> {
        Some(match operator {
            "Average" => Self::Average { sum: None, count: Num::Int(0) },
            "Count" | "CountIf" => Self::Count(Num::Int(0)),
            "Max" => Self::Max(None),
            "Min" => Self::Min(None),
            "Sum" => Self::Sum(None),
            _ => return None,
        })
    }

    fn aggregate(&mut self, other: &Value) -> Result<()> {
        match self {
            Self::Average { sum, count } => {
                let has_sum = match other {
                    Value::Null => false,
                    Value::Object(map) => map.contains_key("sum"),
                    Value::Array(items) => items.iter().any(|i| i.as_str() == Some("sum")),
                    Value::String(s) => s.contains("sum"),
                    _ => {
                        return Err(type_error(format!(
                            "argument of type '{}' is not iterable",
                            py_type(other)
                        )));
                    }
                };
                if !has_sum {
                    return Ok(());
                }
                let Value::Object(map) = other else {
                    return Err(type_error(format!("{} indices must be integers", py_type(other))));
                };
                let part = map.get("sum").unwrap_or(&Value::Null);
                let add = operand("float", part)?;
                let total = sum.unwrap_or(0.0);
                if sum.is_none() {
                    *count = Num::Int(0);
                }
                *sum = Some(total + add.as_f64());
                let part = map
                    .get("count")
                    .ok_or_else(|| Error::InvalidInput("KeyError: 'count'".into()))?;
                *count = count.add(operand("int", part)?);
            }
            Self::Count(count) => *count = count.add(operand("int", other)?),
            Self::Max(value) => {
                // `None` is also the unset value.
                let replace = match value {
                    None | Some(Value::Null) => true,
                    Some(current) => compare_items(other, current)? == Ordering::Greater,
                };
                if replace {
                    *value = Some(other.clone());
                }
            }
            Self::Min(value) => {
                // `None` is also the unset value.
                let replace = match value {
                    None | Some(Value::Null) => true,
                    Some(current) => compare_items(other, current)? == Ordering::Less,
                };
                if replace {
                    *value = Some(other.clone());
                }
            }
            Self::Sum(sum) => {
                if other.is_null() {
                    return Ok(());
                }
                *sum = Some(match sum {
                    None => operand("NoneType", other)?,
                    Some(current) => {
                        let left = match current {
                            Num::Int(_) => "int",
                            Num::Float(_) => "float",
                        };
                        current.add(operand(left, other)?)
                    }
                });
            }
        }
        Ok(())
    }

    fn result(&self) -> Value {
        match self {
            Self::Average { sum: Some(sum), count } if count.as_f64() > 0.0 => {
                Value::from(sum / count.as_f64())
            }
            Self::Average { .. } => Value::Null,
            Self::Count(count) => count.to_value(),
            Self::Max(value) | Self::Min(value) => value.clone().unwrap_or(Value::Null),
            Self::Sum(sum) => sum.map_or(Value::Null, Num::to_value),
        }
    }
}

/// `_QueryExecutionAggregateEndpointComponent`: every item of every
/// result goes to every aggregator; the results are the aggregators'.
fn aggregate(items: Vec<Value>, operators: &[Value]) -> Result<Vec<Value>> {
    let mut aggregators: Vec<Aggregator> =
        operators.iter().filter_map(|o| o.as_str().and_then(Aggregator::new)).collect();
    for res in items {
        let parts = match res {
            Value::Array(parts) => parts,
            // Iterating a dict or a str yields keys or characters,
            // neither of which is aggregated.
            Value::Object(_) | Value::String(_) => continue,
            other => {
                return Err(type_error(format!("'{}' object is not iterable", py_type(&other))));
            }
        };
        for item in &parts {
            for operator in &mut aggregators {
                match item {
                    Value::Object(map) if !map.is_empty() => {
                        if let Some(value) = map.get("item") {
                            operator.aggregate(value)?;
                        }
                    }
                    Value::Number(_) | Value::Bool(_) => operator.aggregate(item)?,
                    _ => {}
                }
            }
        }
    }
    Ok(aggregators.iter().map(Aggregator::result).collect())
}

/// Python `==` between JSON values: numbers by value across int and
/// float, and `True == 1`.
fn py_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(p, q)| py_eq(p, q))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| py_eq(v, w)))
        }
        _ => match (Num::of(a), Num::of(b)) {
            (Some(Num::Int(x)), Some(Num::Int(y))) => x == y,
            (Some(Num::Float(x)), Some(Num::Float(y))) => x == y,
            (Some(Num::Int(i)), Some(Num::Float(f))) | (Some(Num::Float(f)), Some(Num::Int(i))) => {
                f.fract() == 0.0 && f.is_finite() && {
                    #[allow(clippy::cast_possible_truncation)]
                    let truncated = f as i128;
                    truncated == i && (-1.7e38..1.7e38).contains(&f)
                }
            }
            (None, None) => a == b,
            _ => false,
        },
    }
}

/// `make_hash` of `_QueryExecutionDistinctUnorderedEndpointComponent`:
/// numbers become floats, lists tuples and dicts their sorted pairs.
fn make_hash(value: &Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.iter().map(make_hash).collect()),
        Value::Object(map) => {
            let mut pairs: Vec<(&String, &Value)> = map.iter().collect();
            pairs.sort_by(|a, b| a.0.cmp(b.0));
            Value::Array(
                pairs
                    .into_iter()
                    .map(|(k, v)| Value::Array(vec![Value::String(k.clone()), make_hash(v)]))
                    .collect(),
            )
        }
        other => Num::of(other).map_or_else(|| other.clone(), |n| Value::from(n.as_f64())),
    }
}

/// The endpoint components after the partition aggregators, as
/// `_PipelineExecutionContext` stacks them from the query info.
pub(crate) fn apply(items: Vec<Value>, info: &Value) -> Result<Vec<Value>> {
    let mut items = items;
    if let Some(operators) = info.get("aggregates").and_then(Value::as_array)
        && !operators.is_empty()
    {
        items = aggregate(items, operators)?;
    }
    match info.get("distinctType").and_then(Value::as_str).unwrap_or("None") {
        "None" => {}
        "Ordered" => {
            let mut last = Value::Null;
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if !py_eq(&last, &item) {
                    last = item.clone();
                    out.push(item);
                }
            }
            items = out;
        }
        _ => {
            let mut seen = HashSet::new();
            items.retain(|item| seen.insert(make_hash(item).to_string()));
        }
    }
    let count = |key: &str| {
        info.get(key).and_then(Value::as_u64).map(|n| usize::try_from(n).unwrap_or(usize::MAX))
    };
    if let Some(offset) = count("offset") {
        // A `None` result while skipping ends the iteration.
        let mut rest = items.into_iter();
        let mut skipped = 0;
        let mut ended = false;
        while skipped < offset {
            match rest.next() {
                Some(Value::Null) | None => {
                    ended = true;
                    break;
                }
                Some(_) => skipped += 1,
            }
        }
        items = if ended { Vec::new() } else { rest.collect() };
    }
    if let Some(top) = count("top") {
        items.truncate(top);
    }
    if let Some(limit) = count("limit") {
        items.truncate(limit);
    }
    Ok(items)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn aggregates_across_partitions() {
        let info = json!({"aggregates": ["Count"], "hasSelectValue": true});
        let items = vec![json!([{"item": 3}]), json!([{"item": 4}]), json!([{}])];
        assert_eq!(apply(items, &info).unwrap(), vec![json!(7)]);
        let info = json!({"aggregates": ["Sum"]});
        let items = vec![json!([{"item": 1}]), json!([{"item": 2.5}]), json!([{"item": null}])];
        assert_eq!(apply(items, &info).unwrap(), vec![json!(3.5)]);
        let info = json!({"aggregates": ["Sum"]});
        assert_eq!(apply(vec![json!([{}])], &info).unwrap(), vec![Value::Null]);
        let info = json!({"aggregates": ["Average"]});
        let items = vec![
            json!([{"item": {"sum": 6, "count": 2}}]),
            json!([{"item": {"sum": 3, "count": 1}}]),
        ];
        assert_eq!(apply(items, &info).unwrap(), vec![json!(3.0)]);
        let info = json!({"aggregates": ["Min"]});
        let items = vec![json!([{"item": 5}]), json!([{"item": "a"}]), json!([{"item": null}])];
        assert_eq!(apply(items, &info).unwrap(), vec![Value::Null]);
        let info = json!({"aggregates": ["Max"]});
        let items = vec![json!([{"item": 5}]), json!([{"item": "a"}]), json!([{"item": 9}])];
        assert_eq!(apply(items, &info).unwrap(), vec![json!("a")]);
        let info = json!({"aggregates": ["Max"]});
        assert!(apply(vec![json!([{"item": [1]}]), json!([{"item": 2}])], &info).is_err());
        let info = json!({"aggregates": ["Count"]});
        assert_eq!(apply(vec![json!([4, 5])], &info).unwrap(), vec![json!(9)]);
    }

    #[test]
    fn distinct_ordered_and_unordered() {
        let info = json!({"distinctType": "Ordered"});
        let items = vec![json!(null), json!(1), json!(1.0), json!(true), json!(2), json!(1)];
        assert_eq!(apply(items, &info).unwrap(), vec![json!(1), json!(2), json!(1)]);
        let info = json!({"distinctType": "Unordered"});
        let items = vec![
            json!({"a": 1, "b": [1, 2]}),
            json!({"b": [1.0, 2], "a": 1.0}),
            json!(true),
            json!(1),
            json!("1"),
            json!({}),
            json!([]),
        ];
        assert_eq!(
            apply(items, &info).unwrap(),
            vec![json!({"a": 1, "b": [1, 2]}), json!(true), json!("1"), json!({})]
        );
    }

    #[test]
    fn offset_top_and_limit() {
        let info = json!({"offset": 1, "top": 2});
        assert_eq!(
            apply(vec![json!(1), json!(2), json!(3), json!(4)], &info).unwrap(),
            vec![json!(2), json!(3)]
        );
        let info = json!({"offset": 2});
        assert!(apply(vec![json!(1), Value::Null, json!(3)], &info).unwrap().is_empty());
        let info = json!({"limit": 1, "aggregates": ["Count"]});
        assert_eq!(apply(vec![json!([1])], &info).unwrap(), vec![json!(1)]);
    }
}
