//! Structured query filters in the OpenSearch query DSL, as Python's
//! `langchain_community.query_constructors.opensearch` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use super::opensearch::OpenSearchVectorStore;

/// Translates a structured query filter into an OpenSearch query on the
/// `metadata` object, like Python's `OpenSearchTranslator`:
///
/// - `and`, `or` and `not` become `{"bool": {"must" | "should" |
///   "must_not": [...]}}`;
/// - `gt`, `gte`, `lt` and `lte` become `range` queries, with dates
///   (`{"date": ...}`) as their date string;
/// - `like` becomes `{"fuzzy": {field: {"value": v}}}`;
/// - `eq` becomes a `term` query and `contain` a `wildcard` query, on
///   `metadata.<attr>.keyword` for strings.
///
/// As in Python, a range comparison with a dictionary that is not a date
/// falls through to the last form, as `{"lt": {field: value}}`.
///
/// Python passes the filter as the `filter` keyword argument;
/// [`OpenSearchVectorStore::with_structured_filter`] sends it as the kNN
/// filter.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpenSearchTranslator;

impl OpenSearchTranslator {
    /// The comparators the translator supports, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 7] = [
        Comparator::Eq,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Contain,
        Comparator::Like,
    ];

    /// The operators the translator supports, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 3] = [Operator::And, Operator::Or, Operator::Not];

    fn format_comparator(&self, comparator: Comparator) -> Result<&'static str> {
        self.validate_comparator(comparator)?;
        Ok(match comparator {
            Comparator::Eq => "term",
            Comparator::Contain => "wildcard",
            Comparator::Like => "fuzzy",
            other => other.as_str(),
        })
    }
}

impl Visitor for OpenSearchTranslator {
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
        let clause = match operation.operator {
            Operator::And => "must",
            Operator::Or => "should",
            Operator::Not => "must_not",
        };
        Ok(json!({"bool": { clause: args }}))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<Value> {
        let field = format!("metadata.{}", comparison.attribute);
        let comparator = comparison.comparator;
        let value = &comparison.value;
        if matches!(comparator, Comparator::Lt | Comparator::Lte | Comparator::Gt | Comparator::Gte)
        {
            match value {
                Value::Object(map) => {
                    if let Some(date) = map.get("date") {
                        let op = self.format_comparator(comparator)?;
                        return Ok(json!({"range": { field: { op: date }}}));
                    }
                }
                other => {
                    let op = self.format_comparator(comparator)?;
                    return Ok(json!({"range": { field: { op: other }}}));
                }
            }
        }
        if comparator == Comparator::Like {
            let op = self.format_comparator(comparator)?;
            return Ok(json!({ op: { field: {"value": value}}}));
        }
        let field = if value.is_string() { format!("{field}.keyword") } else { field };
        let value = match value {
            Value::Object(map) => map.get("date").cloned().unwrap_or_else(|| value.clone()),
            other => other.clone(),
        };
        let op = self.format_comparator(comparator)?;
        Ok(json!({ op: { field: value }}))
    }
}

impl SelfQueryVectorStore for OpenSearchVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&OpenSearchTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&OpenSearchTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter.accept(&OpenSearchTranslator)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_query_filter(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: OpenSearchTranslator = OpenSearchTranslator;

    fn filter_of(filter: FilterDirective) -> Value {
        let query = StructuredQuery::new(QUERY, Some(filter), None);
        let (text, filter) = T.visit_structured_query(&query).unwrap();
        assert_eq!(text, QUERY);
        filter.unwrap()
    }

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Eq, "foo", "10");
        assert_eq!(
            T.visit_comparison(&comp).unwrap(),
            json!({"term": {"metadata.foo.keyword": "10"}})
        );
        let contain = Comparison::new(Comparator::Contain, "foo", "ab*");
        assert_eq!(
            T.visit_comparison(&contain).unwrap(),
            json!({"wildcard": {"metadata.foo.keyword": "ab*"}})
        );
        let odd = Comparison::new(Comparator::Lt, "foo", json!({"x": 1}));
        assert_eq!(T.visit_comparison(&odd).unwrap(), json!({"lt": {"metadata.foo": {"x": 1}}}));
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Gte, "bar", 5).into(),
                Comparison::new(Comparator::Lt, "bar", 10).into(),
                Comparison::new(Comparator::Eq, "baz", "abcd").into(),
            ],
        );
        assert_eq!(
            T.visit_operation(&op).unwrap(),
            json!({"bool": {"must": [
                {"range": {"metadata.bar": {"gte": 5}}},
                {"range": {"metadata.bar": {"lt": 10}}},
                {"term": {"metadata.baz.keyword": "abcd"}},
            ]}})
        );
    }

    #[test]
    fn visit_structured_query() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", "20").into(),
                Operation::new(
                    Operator::Or,
                    vec![
                        Comparison::new(Comparator::Lte, "bar", 7).into(),
                        Comparison::new(Comparator::Like, "baz", "abc").into(),
                    ],
                )
                .into(),
            ],
        );
        assert_eq!(
            filter_of(op.into()),
            json!({"bool": {"must": [
                {"term": {"metadata.foo.keyword": "20"}},
                {"bool": {"should": [
                    {"range": {"metadata.bar": {"lte": 7}}},
                    {"fuzzy": {"metadata.baz": {"value": "abc"}}},
                ]}},
            ]}})
        );
    }

    #[test]
    fn visit_structured_query_with_dates() {
        let date = |d: &str| json!({"date": d, "type": "date"});
        let range = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", "20").into(),
                Operation::new(
                    Operator::And,
                    vec![
                        Comparison::new(Comparator::Gte, "timestamp", date("1995-01-01")).into(),
                        Comparison::new(Comparator::Lt, "timestamp", date("1996-01-01")).into(),
                    ],
                )
                .into(),
            ],
        );
        assert_eq!(
            filter_of(range.into()),
            json!({"bool": {"must": [
                {"term": {"metadata.foo.keyword": "20"}},
                {"bool": {"must": [
                    {"range": {"metadata.timestamp": {"gte": "1995-01-01"}}},
                    {"range": {"metadata.timestamp": {"lt": "1996-01-01"}}},
                ]}},
            ]}})
        );
        let day = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", "20").into(),
                Comparison::new(Comparator::Eq, "timestamp", date("1995-01-01")).into(),
            ],
        );
        assert_eq!(
            filter_of(day.into()),
            json!({"bool": {"must": [
                {"term": {"metadata.foo.keyword": "20"}},
                {"term": {"metadata.timestamp": "1995-01-01"}},
            ]}})
        );
    }
}
