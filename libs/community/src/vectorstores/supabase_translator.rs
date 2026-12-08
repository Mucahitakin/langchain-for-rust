//! Structured query filters as PostgREST filters, as Python's
//! `langchain_community.query_constructors.supabase` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use serde_json::Value;

use super::python_repr::python_str;
use super::supabase::SupabaseVectorStore;

/// Translates a structured query filter into a PostgREST logical filter on
/// the `metadata` column, like Python's `SupabaseVectorTranslator`:
/// `metadata->>attr.eq.value` for string values (`->` for others, written
/// as Python's `str` writes them), `and(...)`, `or(...)` and `not(...)` for
/// operations, and a comparison with a list as the `and` of one comparison
/// per element.
///
/// Python passes the text as the `postgrest_filter` keyword argument, which
/// the store sends as the `and=(...)` query parameter of the match function
/// call; [`SupabaseVectorStore::with_structured_filter`] does the same with
/// [`SupabaseVectorStore::with_postgrest_filter`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SupabaseVectorTranslator;

impl SupabaseVectorTranslator {
    /// The comparators PostgREST filters support here, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 7] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Like,
    ];

    /// The operators PostgREST filters support here, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];

    /// The column holding the metadata.
    pub const METADATA_COLUMN: &'static str = "metadata";
}

fn map_comparator(comparator: Comparator) -> Result<&'static str> {
    Ok(match comparator {
        Comparator::Eq => "eq",
        Comparator::Ne => "neq",
        Comparator::Gt => "gt",
        Comparator::Gte => "gte",
        Comparator::Lt => "lt",
        Comparator::Lte => "lte",
        Comparator::Like => "like",
        other => {
            let name = other.as_str().to_uppercase();
            return Err(Error::InvalidInput(format!(
                "Comparator 'Comparator.{name}' is not currently supported in Supabase Vector"
            )));
        }
    })
}

impl Visitor for SupabaseVectorTranslator {
    type Output = String;

    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Self::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Self::ALLOWED_OPERATORS)
    }

    fn visit_operation(&self, operation: &Operation) -> Result<String> {
        let args = operation
            .arguments
            .iter()
            .map(|argument| argument.accept(self))
            .collect::<Result<Vec<_>>>()?;
        Ok(format!("{}({})", operation.operator, args.join(",")))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<String> {
        if let Value::Array(values) = &comparison.value {
            let arguments = values
                .iter()
                .map(|value| {
                    Comparison::new(
                        comparison.comparator,
                        comparison.attribute.clone(),
                        value.clone(),
                    )
                    .into()
                })
                .collect();
            return self.visit_operation(&Operation::new(Operator::And, arguments));
        }
        let json_operator = if comparison.value.is_string() { "->>" } else { "->" };
        Ok(format!(
            "{}{json_operator}{}.{}.{}",
            Self::METADATA_COLUMN,
            comparison.attribute,
            map_comparator(comparison.comparator)?,
            python_str(&comparison.value)
        ))
    }
}

impl SelfQueryVectorStore for SupabaseVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&SupabaseVectorTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&SupabaseVectorTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let filter = filter.accept(&SupabaseVectorTranslator)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_postgrest_filter(filter)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;
    use serde_json::json;

    use super::*;

    const QUERY: &str = "What is the capital of France?";
    const T: SupabaseVectorTranslator = SupabaseVectorTranslator;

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

    const AND_THREE: &str = "and(metadata->foo.lt.2,metadata->>bar.eq.baz,and(metadata->>abc.lt.1,metadata->>abc.lt.2))";

    #[test]
    fn visit_comparison() {
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        assert_eq!(
            T.visit_comparison(&comp).unwrap(),
            "and(metadata->>foo.lt.1,metadata->>foo.lt.2)"
        );
        let float = Comparison::new(Comparator::Ne, "foo", 2.0);
        assert_eq!(T.visit_comparison(&float).unwrap(), "metadata->foo.neq.2.0");
        let boolean = Comparison::new(Comparator::Eq, "foo", true);
        assert_eq!(T.visit_comparison(&boolean).unwrap(), "metadata->foo.eq.True");
        let error = T.visit_comparison(&Comparison::new(Comparator::In, "foo", 1)).unwrap_err();
        assert!(
            error.to_string().ends_with(
                "Comparator 'Comparator.IN' is not currently supported in Supabase Vector"
            )
        );
    }

    #[test]
    fn visit_operation() {
        assert_eq!(T.visit_operation(&and_three()).unwrap(), AND_THREE);
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(T.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::Lt, "foo", json!(["1", "2"]));
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some("and(metadata->>foo.lt.1,metadata->>foo.lt.2)".into()))
        );
        let query = StructuredQuery::new(QUERY, Some(and_three().into()), None);
        assert_eq!(
            T.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some(AND_THREE.into()))
        );
    }
}
