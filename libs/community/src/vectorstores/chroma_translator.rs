//! Structured query filters as Chroma `where` filters, as Python's
//! `langchain_community.query_constructors.chroma` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use super::chroma::ChromaVectorStore;

/// Translates a structured query filter into a Chroma `where` filter, like
/// Python's `ChromaTranslator`: `{"attr": {"$op": value}}` for comparisons
/// and `{"$and": [...]}` or `{"$or": [...]}` for operations, values passed
/// as they are.
///
/// Python passes the filter as the `filter` keyword argument;
/// [`ChromaVectorStore::with_structured_filter`] sends it as the `where` of
/// every query.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChromaTranslator;

impl ChromaTranslator {
    /// The comparators Chroma filters support, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 6] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
    ];

    /// The operators Chroma filters support, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

impl Visitor for ChromaTranslator {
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
        self.validate_comparator(comparison.comparator)?;
        Ok(json!({
            comparison.attribute.as_str(): { format!("${}", comparison.comparator): comparison.value }
        }))
    }
}

impl SelfQueryVectorStore for ChromaVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&ChromaTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&ChromaTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter.accept(&ChromaTranslator)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_where(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";

    fn and_three() -> Operation {
        Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
                Comparison::new(Comparator::Lt, "abc", json!(["1", "2"])).into(),
            ],
        )
    }

    fn and_three_expected() -> Value {
        json!({"$and": [{"foo": {"$lt": 2}}, {"bar": {"$eq": "baz"}}, {"abc": {"$lt": ["1", "2"]}}]})
    }

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        assert_eq!(
            ChromaTranslator.visit_comparison(&comp).unwrap(),
            json!({"foo": {"$lt": ["1", "2"]}})
        );
    }

    #[test]
    fn visit_operation() {
        assert_eq!(ChromaTranslator.visit_operation(&and_three()).unwrap(), and_three_expected());
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(ChromaTranslator.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            ChromaTranslator.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(json!({"foo": {"$lt": ["1", "2"]}})))
        );
        let query = StructuredQuery::new(QUERY, Some(and_three().into()), None);
        assert_eq!(
            ChromaTranslator.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(and_three_expected()))
        );
    }

    #[test]
    fn rejects_what_python_rejects() {
        let comp = Comparison::new(Comparator::In, "foo", json!(["a"]));
        assert!(ChromaTranslator.visit_comparison(&comp).is_err());
        let not = Operation::new(Operator::Not, vec![]);
        assert!(ChromaTranslator.visit_operation(&not).is_err());
    }
}
