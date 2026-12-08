//! Structured query filters in [`Neo4jVector`]'s metadata filter language,
//! as Python's `Neo4jTranslator` (`langchain_neo4j.query_constructors`)
//! writes them.

use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::vectorstores::{Filter, ScoredDocument, ScoredVector, VectorCandidates};
use langchain_core::{Document, Result, VectorStore};
use serde_json::{Value, json};

use crate::vector::{Neo4jVector, SearchOptions};

/// Translates a structured query filter into a [`Neo4jVector`] metadata
/// filter, like Python's `Neo4jTranslator`: `{"attr": {"$op": value}}` for
/// comparisons and `{"$and": [...]}` or `{"$or": [...]}` for operations.
/// Only the comparators `eq`, `ne`, `gte`, `lte`, `lt` and `gt` are allowed,
/// as in Python.
#[derive(Debug, Clone, Copy, Default)]
pub struct Neo4jTranslator;

impl Neo4jTranslator {
    /// The comparators allowed, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 6] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gte,
        Comparator::Lte,
        Comparator::Lt,
        Comparator::Gt,
    ];

    /// The operators allowed, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

impl Visitor for Neo4jTranslator {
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
            comparison.attribute.as_str(): {
                format!("${}", comparison.comparator): comparison.value.clone()
            }
        }))
    }
}

/// A [`Neo4jVector`] whose searches all apply one metadata filter in
/// Neo4j, as Python passes `filter=` to every search of a self-querying
/// retriever. Built by
/// [`with_structured_filter`](SelfQueryVectorStore::with_structured_filter).
#[derive(Debug, Clone)]
pub struct FilteredNeo4jVector {
    inner: Neo4jVector,
    options: SearchOptions,
}

impl FilteredNeo4jVector {
    /// Applies `filter` (a [`filters`](crate::filters) object) to every
    /// search of `inner`.
    pub fn new(inner: Neo4jVector, filter: Value) -> Self {
        Self { inner, options: SearchOptions::with_filter(filter) }
    }

    /// The filter applied.
    pub fn filter(&self) -> Option<&Value> {
        self.options.filter.as_ref()
    }
}

#[async_trait]
impl VectorStore for FilteredNeo4jVector {
    async fn add_documents(&self, documents: Vec<Document>) -> Result<Vec<String>> {
        self.inner.add_documents(documents).await
    }

    async fn delete(&self, ids: &[String]) -> Result<()> {
        self.inner.delete(ids).await
    }

    async fn similarity_search(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let fetch = if filter.is_some() { k.saturating_mul(4) } else { k };
        let mut hits = self.inner.similarity_search_with_score(query, fetch, &self.options).await?;
        if let Some(keep) = filter {
            hits.retain(|hit| keep(&hit.document));
        }
        hits.truncate(k);
        Ok(hits)
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let vector = self.inner.embeddings().embed_query(query).await?;
        let fetch = if filter.is_some() { k.saturating_mul(4) } else { k };
        let mut hits: Vec<ScoredVector> = self
            .inner
            .search(&vector, fetch, &self.options, Some(query), true)
            .await?
            .into_iter()
            .map(|(hit, v)| ScoredVector {
                document: hit.document,
                score: hit.score,
                vector: v.unwrap_or_default(),
            })
            .filter(|hit| filter.is_none_or(|keep| keep(&hit.document)))
            .collect();
        hits.truncate(k);
        Ok(VectorCandidates { query_vector: vector, hits })
    }
}

impl SelfQueryVectorStore for Neo4jVector {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Neo4jTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Neo4jTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter.accept(&Neo4jTranslator)?;
        Ok(Arc::new(FilteredNeo4jVector::new(Arc::unwrap_or_clone(self), filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;

    use super::*;

    const QUERY: &str = "What is the capital of France?";

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let actual = Neo4jTranslator.visit_comparison(&comp).unwrap();
        assert_eq!(actual, json!({"foo": {"$lt": ["1", "2"]}}));
        let comp = Comparison::new(Comparator::Contain, "foo", "x");
        assert!(Neo4jTranslator.visit_comparison(&comp).is_err());
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
                Comparison::new(Comparator::Lt, "abc", json!(["1", "2"])).into(),
            ],
        );
        let actual = Neo4jTranslator.visit_operation(&op).unwrap();
        assert_eq!(
            actual,
            json!({"$and": [
                {"foo": {"$lt": 2}},
                {"bar": {"$eq": "baz"}},
                {"abc": {"$lt": ["1", "2"]}}
            ]})
        );
        let not =
            Operation::new(Operator::Not, vec![Comparison::new(Comparator::Eq, "a", 1).into()]);
        assert!(Neo4jTranslator.visit_operation(&not).is_err());
    }

    #[test]
    fn visit_structured_query() {
        let query = StructuredQuery::new(QUERY, None, None);
        let (text, filter) = Neo4jTranslator.visit_structured_query(&query).unwrap();
        assert_eq!(text, QUERY);
        assert!(filter.is_none());

        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        let (_, filter) = Neo4jTranslator.visit_structured_query(&query).unwrap();
        assert_eq!(filter, Some(json!({"foo": {"$lt": ["1", "2"]}})));
    }
}
