//! The internal representation of a structured query: a search string plus a
//! filter over document metadata, as a self-querying retriever asks a model to
//! write it.
//!
//! A [`Visitor`] translates the filter into a vector store's own filter
//! language. Stores that can apply such a filter implement
//! [`SelfQueryVectorStore`]; any other store can still be filtered on the
//! client side with [`FilteredVectorStore`], which evaluates the filter with
//! [`matches()`].

use std::cmp::Ordering;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::vectorstores::{Filter, ScoredDocument, VectorCandidates, VectorStore};
use crate::{Document, Error, Result};

/// A logical operator joining filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Operator {
    /// Every argument holds.
    And,
    /// At least one argument holds.
    Or,
    /// The argument does not hold.
    Not,
}

impl Operator {
    /// Every operator, in declaration order.
    pub const ALL: [Self; 3] = [Self::And, Self::Or, Self::Not];

    /// The lowercase name, as written in queries: `and`, `or`, `not`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::And => "and",
            Self::Or => "or",
            Self::Not => "not",
        }
    }

    /// Parses the lowercase name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|op| op.as_str() == name)
    }

    const fn variant(self) -> &'static str {
        match self {
            Self::And => "AND",
            Self::Or => "OR",
            Self::Not => "NOT",
        }
    }
}

impl fmt::Display for Operator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A comparison of an attribute with a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Comparator {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Gte,
    /// Less than.
    Lt,
    /// Less than or equal.
    Lte,
    /// The attribute (a string or list) contains the value.
    Contain,
    /// The attribute matches the value as a text pattern.
    Like,
    /// The attribute is one of the values.
    In,
    /// The attribute is none of the values.
    Nin,
}

impl Comparator {
    /// Every comparator, in declaration order.
    pub const ALL: [Self; 10] = [
        Self::Eq,
        Self::Ne,
        Self::Gt,
        Self::Gte,
        Self::Lt,
        Self::Lte,
        Self::Contain,
        Self::Like,
        Self::In,
        Self::Nin,
    ];

    /// The lowercase name, as written in queries, such as `eq` or `gte`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Gt => "gt",
            Self::Gte => "gte",
            Self::Lt => "lt",
            Self::Lte => "lte",
            Self::Contain => "contain",
            Self::Like => "like",
            Self::In => "in",
            Self::Nin => "nin",
        }
    }

    /// Parses the lowercase name.
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.as_str() == name)
    }

    const fn variant(self) -> &'static str {
        match self {
            Self::Eq => "EQ",
            Self::Ne => "NE",
            Self::Gt => "GT",
            Self::Gte => "GTE",
            Self::Lt => "LT",
            Self::Lte => "LTE",
            Self::Contain => "CONTAIN",
            Self::Like => "LIKE",
            Self::In => "IN",
            Self::Nin => "NIN",
        }
    }
}

impl fmt::Display for Comparator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A comparison of a metadata attribute with a value.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
    /// How to compare.
    pub comparator: Comparator,
    /// The metadata attribute.
    pub attribute: String,
    /// The value to compare with. Dates are written by the query parser as
    /// `{"date": "YYYY-MM-DD", "type": "date"}` and datetimes as
    /// `{"datetime": "YYYY-MM-DDTHH:MM:SS", "type": "datetime"}`.
    pub value: Value,
}

impl Comparison {
    /// Creates a comparison.
    pub fn new(
        comparator: Comparator,
        attribute: impl Into<String>,
        value: impl Into<Value>,
    ) -> Self {
        Self { comparator, attribute: attribute.into(), value: value.into() }
    }
}

/// A logical operation over other filters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Operation {
    /// The operator.
    pub operator: Operator,
    /// The operands.
    pub arguments: Vec<FilterDirective>,
}

impl Operation {
    /// Creates an operation.
    pub fn new(operator: Operator, arguments: Vec<FilterDirective>) -> Self {
        Self { operator, arguments }
    }
}

/// A filter expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum FilterDirective {
    /// A comparison.
    Comparison(Comparison),
    /// A logical operation.
    Operation(Operation),
}

impl FilterDirective {
    /// Translates this filter with `visitor`.
    pub fn accept<V: Visitor + ?Sized>(&self, visitor: &V) -> Result<V::Output> {
        match self {
            Self::Comparison(comparison) => visitor.visit_comparison(comparison),
            Self::Operation(operation) => visitor.visit_operation(operation),
        }
    }
}

impl From<Comparison> for FilterDirective {
    fn from(comparison: Comparison) -> Self {
        Self::Comparison(comparison)
    }
}

impl From<Operation> for FilterDirective {
    fn from(operation: Operation) -> Self {
        Self::Operation(operation)
    }
}

/// A search string with an optional filter and result limit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuredQuery {
    /// What to search for.
    pub query: String,
    /// Which documents to consider.
    pub filter: Option<FilterDirective>,
    /// How many documents to return at most.
    pub limit: Option<usize>,
}

impl StructuredQuery {
    /// Creates a query.
    pub fn new(
        query: impl Into<String>,
        filter: Option<FilterDirective>,
        limit: Option<usize>,
    ) -> Self {
        Self { query: query.into(), filter, limit }
    }
}

fn python_list<T: Copy>(items: &[T], show: impl Fn(T) -> String) -> String {
    let shown: Vec<String> = items.iter().map(|item| show(*item)).collect();
    format!("[{}]", shown.join(", "))
}

/// Translates the filter of a [`StructuredQuery`] into another language.
pub trait Visitor {
    /// The translated filter.
    type Output;

    /// The comparators this visitor accepts, `None` for all.
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        None
    }

    /// The operators this visitor accepts, `None` for all.
    fn allowed_operators(&self) -> Option<&[Operator]> {
        None
    }

    /// Fails if `operator` is not allowed.
    fn validate_operator(&self, operator: Operator) -> Result<()> {
        match self.allowed_operators() {
            Some(allowed) if !allowed.contains(&operator) => Err(Error::InvalidInput(format!(
                "Received disallowed operator {operator}. Allowed comparators are {}",
                python_list(allowed, |o| format!("<Operator.{}: '{}'>", o.variant(), o.as_str()))
            ))),
            _ => Ok(()),
        }
    }

    /// Fails if `comparator` is not allowed.
    fn validate_comparator(&self, comparator: Comparator) -> Result<()> {
        match self.allowed_comparators() {
            Some(allowed) if !allowed.contains(&comparator) => Err(Error::InvalidInput(format!(
                "Received disallowed comparator {comparator}. Allowed comparators are {}",
                python_list(allowed, |c| format!("<Comparator.{}: '{}'>", c.variant(), c.as_str()))
            ))),
            _ => Ok(()),
        }
    }

    /// Translates an operation.
    fn visit_operation(&self, operation: &Operation) -> Result<Self::Output>;

    /// Translates a comparison.
    fn visit_comparison(&self, comparison: &Comparison) -> Result<Self::Output>;

    /// Translates a query into the search string and the translated filter,
    /// if there is one.
    fn visit_structured_query(
        &self,
        structured_query: &StructuredQuery,
    ) -> Result<(String, Option<Self::Output>)> {
        let filter = structured_query.filter.as_ref().map(|f| f.accept(self)).transpose()?;
        Ok((structured_query.query.clone(), filter))
    }
}

/// A vector store that can apply a [`FilterDirective`] in its own filter
/// language, as Python's built-in self-query translators do.
pub trait SelfQueryVectorStore: VectorStore {
    /// The comparators the store's translator accepts, `None` for all.
    fn allowed_comparators(&self) -> Option<&[Comparator]>;

    /// The operators the store's translator accepts, `None` for all.
    fn allowed_operators(&self) -> Option<&[Operator]>;

    /// Returns a copy of this store that applies `filter` to every search,
    /// replacing any filter set before.
    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>>;
}

/// Evaluates filters against document metadata on the client side.
///
/// Numbers compare as numbers, strings as strings, and dates written as
/// `{"date": ...}` or `{"datetime": ...}` as their text. `contain` holds when
/// a string attribute contains the value or a list attribute has it as an
/// element; `like` holds when the string attribute contains the value.
#[derive(Debug, Clone, Copy, Default)]
pub struct MetadataFilterTranslator;

impl Visitor for MetadataFilterTranslator {
    type Output = Arc<Filter>;

    fn visit_operation(&self, operation: &Operation) -> Result<Arc<Filter>> {
        self.validate_operator(operation.operator)?;
        let parts = operation
            .arguments
            .iter()
            .map(|argument| argument.accept(self))
            .collect::<Result<Vec<_>>>()?;
        Ok(match operation.operator {
            Operator::And => Arc::new(move |d: &Document| parts.iter().all(|p| p(d))),
            Operator::Or => Arc::new(move |d: &Document| parts.iter().any(|p| p(d))),
            Operator::Not => Arc::new(move |d: &Document| !parts.iter().all(|p| p(d))),
        })
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<Arc<Filter>> {
        self.validate_comparator(comparison.comparator)?;
        let comparison = comparison.clone();
        Ok(Arc::new(move |document: &Document| {
            compare(document.metadata.get(&comparison.attribute), &comparison)
        }))
    }
}

/// Whether `document` satisfies `filter`, evaluated as
/// [`MetadataFilterTranslator`] does.
pub fn matches(filter: &FilterDirective, document: &Document) -> bool {
    match filter {
        FilterDirective::Comparison(c) => compare(document.metadata.get(&c.attribute), c),
        FilterDirective::Operation(o) => match o.operator {
            Operator::And => o.arguments.iter().all(|a| matches(a, document)),
            Operator::Or => o.arguments.iter().any(|a| matches(a, document)),
            Operator::Not => !o.arguments.iter().all(|a| matches(a, document)),
        },
    }
}

/// Unwraps `{"date": ...}` and `{"datetime": ...}` values to their text.
fn plain(value: &Value) -> &Value {
    match value {
        Value::Object(map) => map.get("date").or_else(|| map.get("datetime")).unwrap_or(value),
        _ => value,
    }
}

fn order(a: &Value, b: &Value) -> Option<Ordering> {
    match (plain(a), plain(b)) {
        (Value::Number(x), Value::Number(y)) => x.as_f64()?.partial_cmp(&y.as_f64()?),
        (Value::String(x), Value::String(y)) => Some(x.cmp(y)),
        (Value::Bool(x), Value::Bool(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

fn equal(a: &Value, b: &Value) -> bool {
    order(a, b) == Some(Ordering::Equal) || plain(a) == plain(b)
}

fn compare(attribute: Option<&Value>, comparison: &Comparison) -> bool {
    let value = &comparison.value;
    let Some(attribute) = attribute else {
        return matches!(comparison.comparator, Comparator::Ne | Comparator::Nin);
    };
    let ordered = |accept: fn(Ordering) -> bool| order(attribute, value).is_some_and(accept);
    let listed = || match plain(value) {
        Value::Array(items) => items.iter().any(|item| equal(attribute, item)),
        other => equal(attribute, other),
    };
    match comparison.comparator {
        Comparator::Eq => equal(attribute, value),
        Comparator::Ne => !equal(attribute, value),
        Comparator::Gt => ordered(Ordering::is_gt),
        Comparator::Gte => ordered(Ordering::is_ge),
        Comparator::Lt => ordered(Ordering::is_lt),
        Comparator::Lte => ordered(Ordering::is_le),
        Comparator::Contain => match (attribute, plain(value)) {
            (Value::String(text), Value::String(part)) => text.contains(part.as_str()),
            (Value::Array(items), wanted) => items.iter().any(|item| equal(item, wanted)),
            _ => false,
        },
        Comparator::Like => match (attribute, plain(value)) {
            (Value::String(text), Value::String(part)) => text.contains(part.as_str()),
            _ => false,
        },
        Comparator::In => listed(),
        Comparator::Nin => !listed(),
    }
}

/// A vector store wrapper that keeps only documents satisfying a
/// [`FilterDirective`], evaluated on the client side.
///
/// Searches pass the filter to the inner store as a closure, so stores that
/// over-fetch for closure filters still return up to `k` results. A closure
/// passed to a search on this wrapper is applied afterwards to those results,
/// so it can leave fewer than `k`.
#[derive(Clone)]
pub struct FilteredVectorStore {
    inner: Arc<dyn VectorStore>,
    filter: Arc<Filter>,
}

impl FilteredVectorStore {
    /// Wraps `inner` so every search also applies `filter`.
    pub fn new(inner: Arc<dyn VectorStore>, filter: &FilterDirective) -> Result<Self> {
        Ok(Self { inner, filter: filter.accept(&MetadataFilterTranslator)? })
    }
}

#[async_trait]
impl VectorStore for FilteredVectorStore {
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
        let mut hits = self.inner.similarity_search(query, k, Some(&*self.filter)).await?;
        hits.retain(|hit| filter.is_none_or(|keep| keep(&hit.document)));
        Ok(hits)
    }

    async fn similarity_search_with_vectors(
        &self,
        query: &str,
        k: usize,
        filter: Option<&Filter>,
    ) -> Result<VectorCandidates> {
        let mut candidates =
            self.inner.similarity_search_with_vectors(query, k, Some(&*self.filter)).await?;
        candidates.hits.retain(|hit| filter.is_none_or(|keep| keep(&hit.document)));
        Ok(candidates)
    }

    async fn max_marginal_relevance_search(
        &self,
        query: &str,
        k: usize,
        fetch_k: usize,
        lambda: f32,
        filter: Option<&Filter>,
    ) -> Result<Vec<ScoredDocument>> {
        let mut hits = self
            .inner
            .max_marginal_relevance_search(query, k, fetch_k, lambda, Some(&*self.filter))
            .await?;
        hits.retain(|hit| filter.is_none_or(|keep| keep(&hit.document)));
        Ok(hits)
    }
}

impl SelfQueryVectorStore for crate::vectorstores::InMemoryVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        None
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        None
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        Ok(Arc::new(FilteredVectorStore::new(self, filter)?))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn doc(year: i64, genre: &str) -> Document {
        Document::new("x").with_metadata("year", year).with_metadata("genre", genre)
    }

    #[test]
    fn evaluates_filters_on_metadata() {
        let filter: FilterDirective = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Gt, "year", 2000).into(),
                Comparison::new(Comparator::In, "genre", json!(["drama", "comedy"])).into(),
            ],
        )
        .into();
        assert!(matches(&filter, &doc(2001, "drama")));
        assert!(!matches(&filter, &doc(1999, "drama")));
        assert!(!matches(&filter, &doc(2001, "horror")));
        let keep = filter.accept(&MetadataFilterTranslator).unwrap();
        assert!(keep(&doc(2010, "comedy")));
        let not: FilterDirective = Operation::new(
            Operator::Not,
            vec![Comparison::new(Comparator::Eq, "year", 2.0e3).into()],
        )
        .into();
        assert!(!matches(&not, &doc(2000, "a")));
        assert!(matches(&not, &doc(2001, "a")));
    }

    struct OnlyEq;

    impl Visitor for OnlyEq {
        type Output = String;
        fn allowed_comparators(&self) -> Option<&[Comparator]> {
            Some(&[Comparator::Eq])
        }
        fn allowed_operators(&self) -> Option<&[Operator]> {
            Some(&[Operator::And])
        }
        fn visit_operation(&self, operation: &Operation) -> Result<String> {
            self.validate_operator(operation.operator)?;
            Ok(operation.operator.to_string())
        }
        fn visit_comparison(&self, comparison: &Comparison) -> Result<String> {
            self.validate_comparator(comparison.comparator)?;
            Ok(comparison.attribute.clone())
        }
    }

    #[test]
    fn rejects_disallowed_functions_like_python() {
        let query =
            StructuredQuery::new("q", Some(Comparison::new(Comparator::Gt, "a", 1).into()), None);
        let error = OnlyEq.visit_structured_query(&query).unwrap_err().to_string();
        assert!(error.ends_with(
            "Received disallowed comparator gt. Allowed comparators are [<Comparator.EQ: 'eq'>]"
        ));
        let or = Operation::new(Operator::Or, vec![]);
        let error = OnlyEq.visit_operation(&or).unwrap_err().to_string();
        assert!(error.ends_with("Allowed comparators are [<Operator.AND: 'and'>]"));
        let (text, filter) =
            OnlyEq.visit_structured_query(&StructuredQuery::new("q", None, None)).unwrap();
        assert_eq!((text.as_str(), filter), ("q", None));
    }
}
