//! Structured query filters in the dictionary form of `langchain-postgres`,
//! as its `PGVectorTranslator` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Result, VectorStore};
use serde_json::{Value, json};

use super::{PgFilter, PgVectorStore};

/// Translates a structured query filter into the dictionary filter of
/// Python's `langchain_postgres.PGVectorTranslator`: `{"attr": {"$op":
/// value}}` for comparisons and `{"$and": [...]}` or `{"$or": [...]}` for
/// operations, values passed as they are.
///
/// Python passes it as the `filter` keyword argument;
/// [`PgVectorStore::with_structured_filter`] applies it through
/// [`PgFilter::dict`], which compiles it to SQL as `PGVector` does. As
/// there, `contain` becomes `$contain`, which the filter refuses.
#[derive(Debug, Clone, Copy, Default)]
pub struct PGVectorTranslator;

impl PGVectorTranslator {
    /// The comparators the translator supports, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 8] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gt,
        Comparator::Lt,
        Comparator::In,
        Comparator::Nin,
        Comparator::Contain,
        Comparator::Like,
    ];

    /// The operators the translator supports, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];
}

impl Visitor for PGVectorTranslator {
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

impl SelfQueryVectorStore for PgVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&PGVectorTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&PGVectorTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = PgFilter::new().dict(filter.accept(&PGVectorTranslator)?);
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_filter(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;
    use langchain_core::testing::HashEmbeddings;

    use super::super::{Param, PgVectorConfig};
    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: PGVectorTranslator = PGVectorTranslator;

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Lt, "foo", 1);
        assert_eq!(T.visit_comparison(&comp).unwrap(), json!({"foo": {"$lt": 1}}));
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(T.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::Lt, "foo", 1);
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(json!({"foo": {"$lt": 1}})))
        );
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
                Comparison::new(Comparator::Gt, "abc", 2.0).into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap().1.unwrap(),
            json!({"$and": [{"foo": {"$lt": 2}}, {"bar": {"$eq": "baz"}}, {"abc": {"$gt": 2.0}}]})
        );
    }

    fn store() -> PgVectorStore {
        let config: tokio_postgres::Config = "host=127.0.0.1 port=1 user=x".parse().unwrap();
        let manager = deadpool_postgres::Manager::from_config(
            config,
            tokio_postgres::NoTls,
            deadpool_postgres::ManagerConfig::default(),
        );
        let pool = deadpool_postgres::Pool::builder(manager).build().unwrap();
        PgVectorStore::new(pool, Arc::new(HashEmbeddings::new(2)), PgVectorConfig::new("docs", 2))
            .unwrap()
    }

    #[test]
    fn the_filter_compiles_into_the_search() {
        let filter: FilterDirective = Operation::new(
            Operator::Or,
            vec![
                Comparison::new(Comparator::Eq, "lang", "en").into(),
                Comparison::new(Comparator::In, "tag", serde_json::json!(["a", 1])).into(),
                Comparison::new(Comparator::Like, "title", "%intro%").into(),
            ],
        )
        .into();
        let filtered = store().with_filter(PgFilter::new().dict(filter.accept(&T).unwrap()));
        let (sql, params): (String, Vec<Param>) =
            filtered.search_sql(&[1.0, 0.0], 4, false).unwrap();
        assert!(
            sql.contains(
                "WHERE TRUE AND (jsonb_path_match(\"metadata\", $3::text::jsonpath, $4::jsonb) \
                 OR (\"metadata\" ->> $5::text) IN ($6::text, $7::text) \
                 OR (\"metadata\" ->> $8::text) LIKE $9::text)"
            ),
            "{sql}"
        );
        assert_eq!(params.len(), 9);
        let contain: FilterDirective = Comparison::new(Comparator::Contain, "tag", "a").into();
        let refused = store().with_filter(PgFilter::new().dict(contain.accept(&T).unwrap()));
        let error = refused.search_sql(&[1.0, 0.0], 4, false).err().unwrap().to_string();
        assert!(error.contains("Invalid operator: $contain."), "{error}");
    }

    #[test]
    fn dictionary_filters_follow_langchain_postgres() {
        let compile = |filter: Value| {
            let mut sql = String::new();
            let mut params = Vec::new();
            PgFilter::new().dict(filter).compile("m", &mut sql, &mut params).map(|()| sql)
        };
        assert_eq!(
            compile(json!({"a": 1, "b": {"$exists": false}})).unwrap(),
            " AND (jsonb_path_match(m, $1::text::jsonpath, $2::jsonb) AND NOT (jsonb_exists(m, $3::text)))"
        );
        assert_eq!(
            compile(json!({"$not": {"y": {"$between": [1, 2]}}})).unwrap(),
            " AND NOT ((jsonb_path_match(m, $1::text::jsonpath, $2::jsonb) AND jsonb_path_match(m, $3::text::jsonpath, $4::jsonb)))"
        );
        assert_eq!(compile(json!({"t": {"$nin": []}})).unwrap(), " AND NOT (FALSE)");
        for (filter, message) in [
            (json!({}), "Got an empty dictionary for filters."),
            (json!({"$xor": []}), "Expected $and, $or or $not but got: $xor"),
            (json!({"$and": []}), "Expected a dictionary but got an empty dictionary"),
            (json!({"a-b": 1}), "Invalid field name: a-b. Expected a valid identifier."),
            (json!({"a": {"$in": [true]}}), "Unsupported type: <class 'bool'> for value: True"),
            (json!({"a": {"$exists": 1}}), "Expected a boolean value for $exists operator"),
            (json!({"a": 1, "$or": []}), "Expected a field but got: $or"),
        ] {
            let error = compile(filter).unwrap_err().to_string();
            assert!(error.contains(message), "{error}");
        }
    }
}
