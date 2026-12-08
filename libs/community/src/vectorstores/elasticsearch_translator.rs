//! Structured query filters in the Elasticsearch query DSL, as Python's
//! `langchain_community.query_constructors.elasticsearch` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    StructuredQuery, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use super::elasticsearch::ElasticVectorSearch;

/// Translates a structured query filter into an Elasticsearch query on the
/// `metadata` object, like Python's `ElasticsearchTranslator`:
///
/// - `and`, `or` and `not` become `{"bool": {"must" | "should" |
///   "must_not": [...]}}`;
/// - `gt`, `gte`, `lt` and `lte` become `range` queries, with dates
///   (`{"date": ...}`) as their date string;
/// - `contain` becomes `{"match": {field: {"query": v}}}` and `like` the
///   same with `"fuzziness": "AUTO"`;
/// - `eq` becomes a `term` query, on `metadata.<attr>.keyword` for strings.
///
/// [`visit_structured_query`](Visitor::visit_structured_query) returns the
/// filter in a list, `[filter]`, which is what Python passes as the `filter`
/// keyword argument and what
/// [`ElasticVectorSearch::with_structured_filter`] sends as the kNN filter.
#[derive(Debug, Clone, Copy, Default)]
pub struct ElasticsearchTranslator;

impl ElasticsearchTranslator {
    /// The comparators the translator supports, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 7] = [
        Comparator::Eq,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Contain,
        Comparator::Like,
    ];

    /// The operators the translator supports, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 3] = [Operator::And, Operator::Or, Operator::Not];
}

fn date_or(value: &Value) -> Value {
    match value {
        Value::Object(map) => map.get("date").cloned().unwrap_or_else(|| value.clone()),
        other => other.clone(),
    }
}

impl Visitor for ElasticsearchTranslator {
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
        let value = &comparison.value;
        match comparison.comparator {
            Comparator::Gt | Comparator::Gte | Comparator::Lt | Comparator::Lte => {
                let op = comparison.comparator.as_str();
                Ok(json!({"range": { field: { op: date_or(value) }}}))
            }
            Comparator::Contain => Ok(json!({"match": { field: {"query": value}}})),
            Comparator::Like => {
                Ok(json!({"match": { field: {"query": value, "fuzziness": "AUTO"}}}))
            }
            comparator => {
                self.validate_comparator(comparator)?;
                let field = if value.is_string() { format!("{field}.keyword") } else { field };
                Ok(json!({"term": { field: date_or(value) }}))
            }
        }
    }

    fn visit_structured_query(
        &self,
        structured_query: &StructuredQuery,
    ) -> Result<(String, Option<Value>)> {
        let filter = structured_query.filter.as_ref().map(|f| f.accept(self)).transpose()?;
        Ok((structured_query.query.clone(), filter.map(|f| json!([f]))))
    }
}

impl SelfQueryVectorStore for ElasticVectorSearch {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&ElasticsearchTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&ElasticsearchTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = json!([filter.accept(&ElasticsearchTranslator)?]);
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_query_filter(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: ElasticsearchTranslator = ElasticsearchTranslator;

    fn compare(comparator: Comparator, value: Value) -> Value {
        T.visit_comparison(&Comparison::new(comparator, "foo", value)).unwrap()
    }

    fn two(operator: Operator) -> Operation {
        Operation::new(
            operator,
            vec![
                Comparison::new(Comparator::Eq, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
            ],
        )
    }

    fn filter_of(filter: FilterDirective) -> Value {
        let query = StructuredQuery::new(QUERY, Some(filter), None);
        let (text, filter) = T.visit_structured_query(&query).unwrap();
        assert_eq!(text, QUERY);
        filter.unwrap()
    }

    #[test]
    fn visit_comparison() {
        assert_eq!(
            compare(Comparator::Eq, json!("1")),
            json!({"term": {"metadata.foo.keyword": "1"}})
        );
        for (comparator, name) in [
            (Comparator::Gt, "gt"),
            (Comparator::Gte, "gte"),
            (Comparator::Lt, "lt"),
            (Comparator::Lte, "lte"),
        ] {
            assert_eq!(
                compare(comparator, json!(1)),
                json!({"range": {"metadata.foo": {name: 1}}})
            );
        }
        assert_eq!(
            compare(Comparator::Contain, json!("1")),
            json!({"match": {"metadata.foo": {"query": "1"}}})
        );
        assert_eq!(
            compare(Comparator::Like, json!("bar")),
            json!({"match": {"metadata.foo": {"query": "bar", "fuzziness": "AUTO"}}})
        );
    }

    #[test]
    fn visit_operation() {
        let expected = |clause: &str| {
            json!({"bool": {clause: [
                {"term": {"metadata.foo": 2}},
                {"term": {"metadata.bar.keyword": "baz"}},
            ]}})
        };
        assert_eq!(T.visit_operation(&two(Operator::And)).unwrap(), expected("must"));
        assert_eq!(T.visit_operation(&two(Operator::Or)).unwrap(), expected("should"));
        assert_eq!(T.visit_operation(&two(Operator::Not)).unwrap(), expected("must_not"));
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(T.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        assert_eq!(
            filter_of(Comparison::new(Comparator::Eq, "foo", "1").into()),
            json!([{"term": {"metadata.foo.keyword": "1"}}])
        );
        assert_eq!(
            filter_of(two(Operator::And).into()),
            json!([{"bool": {"must": [
                {"term": {"metadata.foo": 2}},
                {"term": {"metadata.bar.keyword": "baz"}},
            ]}}])
        );
    }

    #[test]
    fn visit_structured_query_complex() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "foo", 2).into(),
                Operation::new(
                    Operator::Or,
                    vec![
                        Comparison::new(Comparator::Lt, "bar", 1).into(),
                        Comparison::new(Comparator::Like, "bar", "10").into(),
                    ],
                )
                .into(),
            ],
        );
        assert_eq!(
            filter_of(op.into()),
            json!([{"bool": {"must": [
                {"term": {"metadata.foo": 2}},
                {"bool": {"should": [
                    {"range": {"metadata.bar": {"lt": 1}}},
                    {"match": {"metadata.bar": {"query": "10", "fuzziness": "AUTO"}}},
                ]}},
            ]}}])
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
            json!([{"bool": {"must": [
                {"term": {"metadata.foo.keyword": "20"}},
                {"bool": {"must": [
                    {"range": {"metadata.timestamp": {"gte": "1995-01-01"}}},
                    {"range": {"metadata.timestamp": {"lt": "1996-01-01"}}},
                ]}},
            ]}}])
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
            json!([{"bool": {"must": [
                {"term": {"metadata.foo.keyword": "20"}},
                {"term": {"metadata.timestamp": "1995-01-01"}},
            ]}}])
        );
    }

    #[test]
    fn rejects_what_python_rejects() {
        let ne = Comparison::new(Comparator::Ne, "foo", 1);
        let error = T.visit_comparison(&ne).unwrap_err().to_string();
        assert!(error.contains("Received disallowed comparator ne."), "{error}");
    }
}
