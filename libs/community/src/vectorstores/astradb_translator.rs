//! Structured query filters as Astra DB Data API filters, as Python's
//! `langchain_community.query_constructors.astradb` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use super::astradb::AstraDBVectorStore;

/// Translates a structured query filter into a Data API filter, like
/// Python's `AstraDBTranslator`: `{"attr": {"$op": value}}` for comparisons
/// and `{"$and": [...]}` or `{"$or": [...]}` for operations. A single value
/// given to `in` or `nin` is wrapped in a list.
///
/// Python passes the filter as the `filter` keyword argument;
/// [`AstraDBVectorStore::with_structured_filter`] sends it with every
/// search.
#[derive(Debug, Clone, Copy, Default)]
pub struct AstraDBTranslator;

impl AstraDBTranslator {
    /// The comparators Data API filters support, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 8] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::In,
        Comparator::Nin,
    ];

    /// The operators Data API filters support, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

impl Visitor for AstraDBTranslator {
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
        Ok(json!({ format!("${}", operation.operator): args }))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<Value> {
        let value = match &comparison.value {
            Value::Array(_) => comparison.value.clone(),
            other if matches!(comparison.comparator, Comparator::In | Comparator::Nin) => {
                json!([other])
            }
            other => other.clone(),
        };
        self.validate_comparator(comparison.comparator)?;
        Ok(
            json!({ comparison.attribute.as_str(): { format!("${}", comparison.comparator): value } }),
        )
    }
}

/// Moves the keys of a filter under `metadata.`, recursing into `$` operators,
/// as Python's `AstraDB._filter_to_metadata` does before every search.
fn filter_to_metadata(filter: &Value) -> Value {
    let Value::Object(map) = filter else { return filter.clone() };
    let mut out = serde_json::Map::new();
    for (key, value) in map {
        if key.starts_with('$') {
            let value = match value {
                Value::Array(items) => Value::Array(items.iter().map(filter_to_metadata).collect()),
                other => filter_to_metadata(other),
            };
            out.insert(key.clone(), value);
        } else {
            out.insert(format!("metadata.{key}"), value.clone());
        }
    }
    Value::Object(out)
}

impl SelfQueryVectorStore for AstraDBVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&AstraDBTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&AstraDBTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter_to_metadata(&filter.accept(&AstraDBTranslator)?);
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_filter_json(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: AstraDBTranslator = AstraDBTranslator;

    fn compare(comparator: Comparator, attribute: &str, value: Value) -> Value {
        T.visit_comparison(&Comparison::new(comparator, attribute, value)).unwrap()
    }

    #[test]
    fn visit_comparison() {
        assert_eq!(compare(Comparator::Lt, "qty", json!(20)), json!({"qty": {"$lt": 20}}));
        assert_eq!(compare(Comparator::Eq, "qty", json!(10)), json!({"qty": {"$eq": 10}}));
        assert_eq!(compare(Comparator::Ne, "name", json!("foo")), json!({"name": {"$ne": "foo"}}));
        assert_eq!(
            compare(Comparator::In, "name", json!("foo")),
            json!({"name": {"$in": ["foo"]}})
        );
        assert_eq!(
            compare(Comparator::Nin, "name", json!("foo")),
            json!({"name": {"$nin": ["foo"]}})
        );
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Gte, "qty", 10).into(),
                Comparison::new(Comparator::Lte, "qty", 20).into(),
                Comparison::new(Comparator::Eq, "name", "foo").into(),
            ],
        );
        assert_eq!(
            T.visit_operation(&op).unwrap(),
            json!({"$and": [{"qty": {"$gte": 10}}, {"qty": {"$lte": 20}}, {"name": {"$eq": "foo"}}]})
        );
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(T.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::In, "qty", json!([5, 15, 20]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(json!({"qty": {"$in": [5, 15, 20]}})))
        );
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "name", "foo").into(),
                Operation::new(
                    Operator::Or,
                    vec![
                        Comparison::new(Comparator::Gt, "qty", 6).into(),
                        Comparison::new(Comparator::Nin, "tags", json!(["bar", "foo"])).into(),
                    ],
                )
                .into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap().1.unwrap(),
            json!({"$and": [
                {"name": {"$eq": "foo"}},
                {"$or": [{"qty": {"$gt": 6}}, {"tags": {"$nin": ["bar", "foo"]}}]},
            ]})
        );
    }
}
