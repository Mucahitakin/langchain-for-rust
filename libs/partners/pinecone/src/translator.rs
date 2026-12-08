//! Structured query filters in Pinecone's metadata filter language, as
//! Python's `langchain_community.query_constructors.pinecone` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use crate::store::PineconeVectorStore;

/// Translates a structured query filter into a Pinecone metadata filter,
/// like Python's `PineconeTranslator`: `{"attr": {"$op": value}}` for
/// comparisons and `{"$and": [...]}` or `{"$or": [...]}` for operations. A
/// single value given to `in` or `nin` is wrapped in a list.
///
/// Python passes the filter as the `filter` keyword argument of the search;
/// [`PineconeVectorStore::with_structured_filter`] sends it as the query's
/// `filter`.
#[derive(Debug, Clone, Copy, Default)]
pub struct PineconeTranslator;

impl PineconeTranslator {
    /// The comparators Pinecone filters support, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 8] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::In,
        Comparator::Nin,
    ];

    /// The operators Pinecone filters support, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

impl Visitor for PineconeTranslator {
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

impl SelfQueryVectorStore for PineconeVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&PineconeTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&PineconeTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter.accept(&PineconeTranslator)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_metadata_filter(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";

    fn and_two() -> Operation {
        Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
            ],
        )
    }

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let actual = PineconeTranslator.visit_comparison(&comp).unwrap();
        assert_eq!(actual, json!({"foo": {"$lt": ["1", "2"]}}));
    }

    #[test]
    fn visit_comparison_wraps_single_values_for_in_and_nin() {
        let comp = Comparison::new(Comparator::In, "foo", "a");
        assert_eq!(
            PineconeTranslator.visit_comparison(&comp).unwrap(),
            json!({"foo": {"$in": ["a"]}})
        );
        let comp = Comparison::new(Comparator::Nin, "foo", 1);
        assert_eq!(
            PineconeTranslator.visit_comparison(&comp).unwrap(),
            json!({"foo": {"$nin": [1]}})
        );
    }

    #[test]
    fn visit_operation() {
        let actual = PineconeTranslator.visit_operation(&and_two()).unwrap();
        assert_eq!(actual, json!({"$and": [{"foo": {"$lt": 2}}, {"bar": {"$eq": "baz"}}]}));
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(PineconeTranslator.visit_structured_query(&none).unwrap(), (QUERY.into(), None));

        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        let expected = json!({"foo": {"$lt": ["1", "2"]}});
        assert_eq!(
            PineconeTranslator.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(expected))
        );

        let query = StructuredQuery::new(QUERY, Some(and_two().into()), None);
        let expected = json!({"$and": [{"foo": {"$lt": 2}}, {"bar": {"$eq": "baz"}}]});
        assert_eq!(
            PineconeTranslator.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(expected))
        );
    }

    #[test]
    fn rejects_what_python_rejects() {
        let comp = Comparison::new(Comparator::Like, "foo", "x");
        let error = PineconeTranslator.visit_comparison(&comp).unwrap_err().to_string();
        assert!(error.contains("Received disallowed comparator like."), "{error}");
        let not = Operation::new(Operator::Not, vec![]);
        assert!(PineconeTranslator.visit_operation(&not).is_err());
    }
}
