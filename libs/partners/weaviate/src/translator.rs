//! Structured query filters as Weaviate `where` filters, as Python's
//! `langchain_community.query_constructors.weaviate` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use serde_json::{Map, Value, json};

use crate::filter::{WeaviateFilter, WeaviateValue};
use crate::store::WeaviateVectorStore;

/// Translates a structured query filter into a Weaviate `where` filter in
/// the dictionary form of Python's `WeaviateTranslator`:
/// `{"path": [attr], "operator": "Equal", "valueText": v}` for comparisons
/// and `{"operator": "And", "operands": [...]}` for operations.
///
/// The value field follows the value's type as in Python: booleans are
/// `valueBoolean`, floats `valueNumber`, integers `valueInt`, dates
/// (`{"date": "YYYY-MM-DD", "type": "date"}`) `valueDate` as
/// `YYYY-MM-DDT00:00:00Z`, and everything else `valueText`.
///
/// Python passes the dictionary as the `where_filter` keyword argument;
/// [`WeaviateVectorStore::with_structured_filter`] turns it into the
/// GraphQL `where` argument of every query, as the Python client does, with
/// [`to_weaviate_filter`](Self::to_weaviate_filter).
#[derive(Debug, Clone, Copy, Default)]
pub struct WeaviateTranslator;

impl WeaviateTranslator {
    /// The comparators Weaviate filters support here, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 6] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gte,
        Comparator::Lte,
        Comparator::Lt,
        Comparator::Gt,
    ];

    /// The operators Weaviate filters support here, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];

    /// Builds the [`WeaviateFilter`] that sends the `where` dictionary
    /// `filter`, as written by this translator, to Weaviate. Fails on a
    /// shape the translator does not write, and on values Weaviate cannot
    /// take for their field (such as a `valueText` that is not a string).
    pub fn to_weaviate_filter(filter: &Value) -> Result<WeaviateFilter> {
        let invalid = || Error::InvalidInput(format!("not a Weaviate where filter: {filter}"));
        let object = filter.as_object().ok_or_else(invalid)?;
        let operator = object.get("operator").and_then(Value::as_str).ok_or_else(invalid)?;
        if let Some(operands) = object.get("operands") {
            let operands = operands
                .as_array()
                .ok_or_else(invalid)?
                .iter()
                .map(Self::to_weaviate_filter)
                .collect::<Result<Vec<_>>>()?;
            return match operator {
                "And" => Ok(operands.into_iter().fold(WeaviateFilter::new(), WeaviateFilter::and)),
                "Or" => Ok(WeaviateFilter::any_of(operands)),
                _ => Err(invalid()),
            };
        }
        let key = match object.get("path").and_then(Value::as_array).map(Vec::as_slice) {
            Some([Value::String(key)]) => key.as_str(),
            _ => return Err(invalid()),
        };
        let value = weaviate_value(object).ok_or_else(invalid)?;
        let filter = WeaviateFilter::new();
        Ok(match operator {
            "Equal" => filter.eq(key, value),
            "NotEqual" => filter.ne(key, value),
            "GreaterThan" => filter.gt(key, value),
            "GreaterThanEqual" => filter.gte(key, value),
            "LessThan" => filter.lt(key, value),
            "LessThanEqual" => filter.lte(key, value),
            _ => return Err(invalid()),
        })
    }

    fn format_operator(operator: Operator) -> &'static str {
        match operator {
            Operator::And => "And",
            Operator::Or => "Or",
            Operator::Not => "Not",
        }
    }

    fn format_comparator(comparator: Comparator) -> &'static str {
        match comparator {
            Comparator::Eq => "Equal",
            Comparator::Ne => "NotEqual",
            Comparator::Gte => "GreaterThanEqual",
            Comparator::Lte => "LessThanEqual",
            Comparator::Lt => "LessThan",
            Comparator::Gt => "GreaterThan",
            Comparator::Contain => "Contain",
            Comparator::Like => "Like",
            Comparator::In => "In",
            Comparator::Nin => "Nin",
        }
    }
}

fn weaviate_value(object: &Map<String, Value>) -> Option<WeaviateValue> {
    if let Some(value) = object.get("valueText") {
        return value.as_str().map(|text| WeaviateValue::Text(text.into()));
    }
    if let Some(value) = object.get("valueInt") {
        return value.as_i64().map(WeaviateValue::Int);
    }
    if let Some(value) = object.get("valueNumber") {
        return value.as_f64().map(WeaviateValue::Number);
    }
    if let Some(value) = object.get("valueBoolean") {
        return value.as_bool().map(WeaviateValue::Boolean);
    }
    object.get("valueDate")?.as_str().map(|date| WeaviateValue::Date(date.into()))
}

/// Python's `datetime.strptime(text, "%Y-%m-%d")` followed by
/// `strftime("%Y-%m-%dT%H:%M:%SZ")`.
fn rfc3339_date(text: &str) -> Result<String> {
    let invalid =
        || Error::InvalidInput(format!("time data {text:?} does not match format '%Y-%m-%d'"));
    let mut parts = text.split('-');
    let (Some(year), Some(month), Some(day), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return Err(invalid());
    };
    let digits = |part: &str, min: usize, max: usize| {
        (min..=max).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_digit())
    };
    if !digits(year, 4, 4) || !digits(month, 1, 2) || !digits(day, 1, 2) {
        return Err(invalid());
    }
    let (year, month, day): (u32, u32, u32) = (
        year.parse().map_err(|_| invalid())?,
        month.parse().map_err(|_| invalid())?,
        day.parse().map_err(|_| invalid())?,
    );
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return Err(invalid()),
    };
    if year == 0 || day == 0 || day > days {
        return Err(invalid());
    }
    Ok(format!("{year:04}-{month:02}-{day:02}T00:00:00Z"))
}

impl Visitor for WeaviateTranslator {
    type Output = Value;

    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Self::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Self::ALLOWED_OPERATORS)
    }

    fn visit_operation(&self, operation: &Operation) -> Result<Value> {
        let args = operation
            .arguments
            .iter()
            .map(|argument| argument.accept(self))
            .collect::<Result<Vec<_>>>()?;
        self.validate_operator(operation.operator)?;
        Ok(json!({"operator": Self::format_operator(operation.operator), "operands": args}))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<Value> {
        let value = &comparison.value;
        let (value_type, value) = match value {
            Value::Bool(_) => ("valueBoolean", value.clone()),
            Value::Number(n) if n.is_f64() => ("valueNumber", value.clone()),
            Value::Number(_) => ("valueInt", value.clone()),
            Value::Object(map) if map.get("type").and_then(Value::as_str) == Some("date") => {
                let date = map.get("date").and_then(Value::as_str).ok_or_else(|| {
                    Error::InvalidInput(format!("date values need a `date` string, got {value}"))
                })?;
                ("valueDate", Value::String(rfc3339_date(date)?))
            }
            _ => ("valueText", value.clone()),
        };
        self.validate_comparator(comparison.comparator)?;
        Ok(json!({
            "path": [comparison.attribute],
            "operator": Self::format_comparator(comparison.comparator),
            value_type: value,
        }))
    }
}

impl SelfQueryVectorStore for WeaviateVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&WeaviateTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&WeaviateTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = WeaviateTranslator::to_weaviate_filter(&filter.accept(&WeaviateTranslator)?)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_filter(filter)?))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";

    fn date() -> Value {
        json!({"type": "date", "date": "2023-09-13"})
    }

    fn compare(comparator: Comparator, value: Value) -> Value {
        WeaviateTranslator.visit_comparison(&Comparison::new(comparator, "foo", value)).unwrap()
    }

    #[test]
    fn visit_comparison() {
        assert_eq!(
            compare(Comparator::Eq, json!("1")),
            json!({"operator": "Equal", "path": ["foo"], "valueText": "1"})
        );
        assert_eq!(
            compare(Comparator::Gte, json!(1)),
            json!({"operator": "GreaterThanEqual", "path": ["foo"], "valueInt": 1})
        );
        assert_eq!(
            compare(Comparator::Gt, json!(1.4)),
            json!({"operator": "GreaterThan", "path": ["foo"], "valueNumber": 1.4})
        );
        assert_eq!(
            compare(Comparator::Ne, json!(false)),
            json!({"operator": "NotEqual", "path": ["foo"], "valueBoolean": false})
        );
        assert_eq!(
            compare(Comparator::Lte, date()),
            json!({"operator": "LessThanEqual", "path": ["foo"], "valueDate": "2023-09-13T00:00:00Z"})
        );
        assert_eq!(
            compare(Comparator::Lt, date()),
            json!({"operator": "LessThan", "path": ["foo"], "valueDate": "2023-09-13T00:00:00Z"})
        );
    }

    #[test]
    fn dates_parse_like_strptime() {
        assert_eq!(rfc3339_date("2024-2-9").unwrap(), "2024-02-09T00:00:00Z");
        assert_eq!(rfc3339_date("2024-02-29").unwrap(), "2024-02-29T00:00:00Z");
        for bad in ["2023-02-29", "2023-13-01", "23-01-01", "2023-01-01T00:00", "x"] {
            let error = rfc3339_date(bad).unwrap_err().to_string();
            assert!(error.contains("does not match format '%Y-%m-%d'"), "{error}");
        }
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", "hello").into(),
                Comparison::new(Comparator::Gte, "bar", date()).into(),
                Comparison::new(Comparator::Lte, "abc", 1.4).into(),
            ],
        );
        assert_eq!(
            WeaviateTranslator.visit_operation(&op).unwrap(),
            json!({
                "operands": [
                    {"operator": "Equal", "path": ["foo"], "valueText": "hello"},
                    {"operator": "GreaterThanEqual", "path": ["bar"], "valueDate": "2023-09-13T00:00:00Z"},
                    {"operator": "LessThanEqual", "path": ["abc"], "valueNumber": 1.4},
                ],
                "operator": "And",
            })
        );
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(WeaviateTranslator.visit_structured_query(&none).unwrap(), (QUERY.into(), None));

        let comp = Comparison::new(Comparator::Eq, "foo", "1");
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            WeaviateTranslator.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(json!({"path": ["foo"], "operator": "Equal", "valueText": "1"})))
        );

        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            WeaviateTranslator.visit_structured_query(&query).unwrap(),
            (
                QUERY.into(),
                Some(json!({
                    "operator": "And",
                    "operands": [
                        {"path": ["foo"], "operator": "Equal", "valueInt": 2},
                        {"path": ["bar"], "operator": "Equal", "valueText": "baz"},
                    ],
                }))
            )
        );
    }

    #[test]
    fn where_dictionaries_become_graphql() {
        let op = Operation::new(
            Operator::Or,
            vec![
                Comparison::new(Comparator::Eq, "foo", 2).into(),
                Operation::new(
                    Operator::And,
                    vec![
                        Comparison::new(Comparator::Lt, "bar", date()).into(),
                        Comparison::new(Comparator::Ne, "baz", true).into(),
                    ],
                )
                .into(),
            ],
        );
        let filter = WeaviateTranslator.visit_operation(&op).unwrap();
        let graphql =
            WeaviateTranslator::to_weaviate_filter(&filter).unwrap().to_graphql().unwrap();
        assert_eq!(
            graphql.unwrap(),
            concat!(
                r#"{operator:Or,operands:[{path:["foo"],operator:Equal,valueInt:2},"#,
                r#"{operator:And,operands:[{path:["bar"],operator:LessThan,valueDate:"2023-09-13T00:00:00Z"},"#,
                r#"{path:["baz"],operator:NotEqual,valueBoolean:true}]}]}"#
            )
        );
        let list = WeaviateTranslator
            .visit_comparison(&Comparison::new(Comparator::Eq, "a", json!([1])))
            .unwrap();
        assert!(WeaviateTranslator::to_weaviate_filter(&list).is_err());
    }
}
