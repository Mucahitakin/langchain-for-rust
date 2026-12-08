//! Structured query filters as Qdrant payload filters, as Python's
//! `langchain_community.query_constructors.qdrant` builds them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore,
    StructuredQuery, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use serde_json::{Value, json};

use crate::store::QdrantVectorStore;

/// Translates a structured query filter into a Qdrant filter in its REST
/// JSON form, like Python's `QdrantTranslator`, which builds
/// `models.Filter` and `models.FieldCondition` objects:
///
/// - `and`, `or` and `not` become `{"must": [...]}`, `{"should": [...]}` and
///   `{"must_not": [...]}`;
/// - `eq` becomes `{"key": "<metadata_key>.<attr>", "match": {"value": v}}`,
///   `like` a `match` on `{"text": v}`, and the others a `range` such as
///   `{"lt": v}`.
///
/// As with the Python models, `eq` takes a string, integer or boolean,
/// `like` a string and the range comparators a number; other values are
/// refused. [`visit_structured_query`](Visitor::visit_structured_query)
/// wraps a lone condition in `{"must": [...]}`, as Python does before
/// passing the filter as the `filter` keyword argument.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QdrantTranslator {
    metadata_key: String,
}

impl QdrantTranslator {
    /// The comparators Qdrant filters support, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 6] = [
        Comparator::Eq,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Like,
    ];

    /// The operators Qdrant filters support, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 3] = [Operator::And, Operator::Or, Operator::Not];

    /// A translator for metadata stored under the payload key
    /// `metadata_key`.
    pub fn new(metadata_key: impl Into<String>) -> Self {
        Self { metadata_key: metadata_key.into() }
    }

    /// The translator Python's self-query retriever picks for `store`: one
    /// for its metadata payload key.
    pub fn for_store(store: &QdrantVectorStore) -> Self {
        Self::new(store.metadata_payload_key())
    }
}

fn refuse(what: &str, comparison: &Comparison) -> Error {
    Error::InvalidInput(format!(
        "Qdrant {what} for `{}` {}, got {}",
        comparison.attribute, comparison.comparator, comparison.value
    ))
}

impl Visitor for QdrantTranslator {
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
        let clause = match operation.operator {
            Operator::And => "must",
            Operator::Or => "should",
            Operator::Not => "must_not",
        };
        Ok(json!({ clause: args }))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<Value> {
        self.validate_comparator(comparison.comparator)?;
        let key = format!("{}.{}", self.metadata_key, comparison.attribute);
        let value = &comparison.value;
        match comparison.comparator {
            Comparator::Eq => {
                let strict = matches!(value, Value::String(_) | Value::Bool(_))
                    || value.as_i64().is_some()
                    || value.as_u64().is_some();
                if !strict {
                    return Err(refuse(
                        "match values must be strings, integers or booleans",
                        comparison,
                    ));
                }
                Ok(json!({"key": key, "match": {"value": value}}))
            }
            Comparator::Like => {
                if !value.is_string() {
                    return Err(refuse("text matches need a string", comparison));
                }
                Ok(json!({"key": key, "match": {"text": value}}))
            }
            comparator => {
                let bound = match value {
                    Value::Number(_) => value.clone(),
                    Value::String(text) => match text.trim().parse::<f64>() {
                        Ok(number) if number.is_finite() => json!(number),
                        _ => return Err(refuse("range bounds must be numbers", comparison)),
                    },
                    _ => return Err(refuse("range bounds must be numbers", comparison)),
                };
                Ok(json!({"key": key, "range": { comparator.as_str(): bound }}))
            }
        }
    }

    fn visit_structured_query(
        &self,
        structured_query: &StructuredQuery,
    ) -> Result<(String, Option<Value>)> {
        let filter = match &structured_query.filter {
            None => None,
            Some(FilterDirective::Comparison(comparison)) => {
                Some(json!({"must": [self.visit_comparison(comparison)?]}))
            }
            Some(FilterDirective::Operation(operation)) => Some(self.visit_operation(operation)?),
        };
        Ok((structured_query.query.clone(), filter))
    }
}

impl SelfQueryVectorStore for QdrantVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&QdrantTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&QdrantTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let query = StructuredQuery::new("", Some(filter.clone()), None);
        let (_, filter) = QdrantTranslator::for_store(&self).visit_structured_query(&query)?;
        let store = Arc::unwrap_or_clone(self);
        Ok(Arc::new(match filter {
            Some(filter) => store.with_raw_filter(filter),
            None => store,
        }))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn translator() -> QdrantTranslator {
        QdrantTranslator::new("metadata")
    }

    #[test]
    fn visit_comparison() {
        let t = translator();
        let eq = Comparison::new(Comparator::Eq, "foo", "1");
        assert_eq!(
            t.visit_comparison(&eq).unwrap(),
            json!({"key": "metadata.foo", "match": {"value": "1"}})
        );
        let like = Comparison::new(Comparator::Like, "foo", "bar");
        assert_eq!(
            t.visit_comparison(&like).unwrap(),
            json!({"key": "metadata.foo", "match": {"text": "bar"}})
        );
        for (comparator, name) in [
            (Comparator::Lt, "lt"),
            (Comparator::Lte, "lte"),
            (Comparator::Gt, "gt"),
            (Comparator::Gte, "gte"),
        ] {
            let range = Comparison::new(comparator, "foo", 1.5);
            assert_eq!(
                t.visit_comparison(&range).unwrap(),
                json!({"key": "metadata.foo", "range": {name: 1.5}})
            );
        }
    }

    #[test]
    fn refuses_what_the_python_models_refuse() {
        let t = translator();
        let ne = Comparison::new(Comparator::Ne, "foo", 1);
        let error = t.visit_comparison(&ne).unwrap_err().to_string();
        assert!(error.contains("Received disallowed comparator ne."), "{error}");
        assert!(t.visit_comparison(&Comparison::new(Comparator::Eq, "foo", 1.5)).is_err());
        assert!(t.visit_comparison(&Comparison::new(Comparator::Like, "foo", 1)).is_err());
        let date = json!({"date": "2023-09-13", "type": "date"});
        assert!(t.visit_comparison(&Comparison::new(Comparator::Lt, "foo", date)).is_err());
        let numeric = Comparison::new(Comparator::Lt, "foo", "5");
        assert_eq!(t.visit_comparison(&numeric).unwrap()["range"]["lt"], 5.0);
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Operation::new(
                    Operator::Not,
                    vec![Comparison::new(Comparator::Eq, "bar", "baz").into()],
                )
                .into(),
                Operation::new(
                    Operator::Or,
                    vec![Comparison::new(Comparator::Gte, "abc", 1).into()],
                )
                .into(),
            ],
        );
        assert_eq!(
            translator().visit_operation(&op).unwrap(),
            json!({"must": [
                {"key": "metadata.foo", "range": {"lt": 2}},
                {"must_not": [{"key": "metadata.bar", "match": {"value": "baz"}}]},
                {"should": [{"key": "metadata.abc", "range": {"gte": 1}}]},
            ]})
        );
    }

    #[test]
    fn visit_structured_query_wraps_a_lone_condition() {
        let t = QdrantTranslator::new("meta");
        let none = StructuredQuery::new("q", None, None);
        assert_eq!(t.visit_structured_query(&none).unwrap(), ("q".into(), None));
        let comp = StructuredQuery::new(
            "q",
            Some(Comparison::new(Comparator::Eq, "a", true).into()),
            None,
        );
        assert_eq!(
            t.visit_structured_query(&comp).unwrap().1,
            Some(json!({"must": [{"key": "meta.a", "match": {"value": true}}]}))
        );
        let op = Operation::new(Operator::Or, vec![Comparison::new(Comparator::Eq, "a", 1).into()]);
        let query = StructuredQuery::new("q", Some(op.into()), None);
        assert_eq!(
            t.visit_structured_query(&query).unwrap().1,
            Some(json!({"should": [{"key": "meta.a", "match": {"value": 1}}]}))
        );
    }
}
