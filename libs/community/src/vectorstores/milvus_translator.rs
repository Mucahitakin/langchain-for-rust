//! Structured query filters as Milvus boolean expressions, as Python's
//! `langchain_community.query_constructors.milvus` writes them.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use serde_json::Value;

use super::milvus::{MilvusVectorStore, quote};
use super::python_repr::python_str;

/// Translates a structured query filter into a Milvus boolean expression,
/// like Python's `MilvusTranslator`: `( attr == value )` for comparisons,
/// `(a and b)` or `(a or b)` for operations and `not(a)` for a negation of
/// one argument. String values are written in double quotes as they are,
/// with `%` appended for `like` (a prefix match); other values as Python's
/// `str` writes them, so lists as `['a', 'b']`.
///
/// [`MilvusTranslator::new`] names attributes bare, as Python does for
/// collections whose metadata are scalar or dynamic fields. The store here
/// keeps metadata in one JSON field, so
/// [`MilvusVectorStore::with_structured_filter`] uses
/// [`MilvusTranslator::for_json_field`], which writes `metadata["attr"]`
/// instead; everything else is the same.
///
/// Python passes the expression as the `expr` keyword argument.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MilvusTranslator {
    json_field: Option<String>,
}

impl MilvusTranslator {
    /// The comparators Milvus expressions support here, in Python's order.
    pub const ALLOWED_COMPARATORS: [Comparator; 7] = [
        Comparator::Eq,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::In,
        Comparator::Like,
    ];

    /// The operators Milvus expressions support here, in Python's order.
    pub const ALLOWED_OPERATORS: [Operator; 3] = [Operator::And, Operator::Not, Operator::Or];

    /// A translator that names attributes bare, as Python's does.
    pub fn new() -> Self {
        Self::default()
    }

    /// A translator for metadata kept in the JSON field `field`: attributes
    /// become `field["attr"]`.
    pub fn for_json_field(field: impl Into<String>) -> Self {
        Self { json_field: Some(field.into()) }
    }

    fn attribute(&self, attribute: &str) -> Result<String> {
        match &self.json_field {
            None => Ok(attribute.to_owned()),
            Some(field) => Ok(format!("{field}[{}]", quote(attribute)?)),
        }
    }
}

/// Python's `process_value`.
fn process_value(value: &Value, comparator: Comparator) -> String {
    match value {
        Value::String(text) if comparator == Comparator::Like => format!("\"{text}%\""),
        Value::String(text) => format!("\"{text}\""),
        other => python_str(other),
    }
}

impl Visitor for MilvusTranslator {
    type Output = String;

    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Self::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Self::ALLOWED_OPERATORS)
    }

    fn visit_operation(&self, operation: &Operation) -> Result<String> {
        if operation.operator == Operator::Not {
            let [argument] = operation.arguments.as_slice() else {
                return Err(Error::InvalidInput(format!(
                    "\"{}\" can have only one argument in Milvus",
                    operation.operator
                )));
            };
            self.validate_operator(operation.operator)?;
            return Ok(format!("not({})", argument.accept(self)?));
        }
        let args = operation
            .arguments
            .iter()
            .map(|argument| argument.accept(self))
            .collect::<Result<Vec<_>>>()?;
        self.validate_operator(operation.operator)?;
        Ok(format!("({})", args.join(&format!(" {} ", operation.operator))))
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<String> {
        self.validate_comparator(comparison.comparator)?;
        let comparator = match comparison.comparator {
            Comparator::Eq => "==",
            Comparator::Gt => ">",
            Comparator::Gte => ">=",
            Comparator::Lt => "<",
            Comparator::Lte => "<=",
            Comparator::In => "in",
            _ => "like",
        };
        Ok(format!(
            "( {} {comparator} {} )",
            self.attribute(&comparison.attribute)?,
            process_value(&comparison.value, comparison.comparator)
        ))
    }
}

impl SelfQueryVectorStore for MilvusVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&MilvusTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&MilvusTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let translator = MilvusTranslator::for_json_field(self.fields().metadata.clone());
        let expression = filter.accept(&translator)?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_filter_expression(expression)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;
    use serde_json::json;

    use super::*;

    const QUERY: &str = "What is the capital of France?";

    #[test]
    fn visit_comparison() {
        let cases = [
            (Comparator::Eq, json!(2), "( foo == 2 )"),
            (Comparator::Gt, json!(2), "( foo > 2 )"),
            (Comparator::Gte, json!(2), "( foo >= 2 )"),
            (Comparator::Lt, json!(2), "( foo < 2 )"),
            (Comparator::Lte, json!(2), "( foo <= 2 )"),
            (Comparator::In, json!(["bar", "abc"]), "( foo in ['bar', 'abc'] )"),
            (Comparator::Like, json!("bar"), "( foo like \"bar%\" )"),
        ];
        for (comparator, value, expected) in cases {
            let comp = Comparison::new(comparator, "foo", value);
            assert_eq!(MilvusTranslator::new().visit_comparison(&comp).unwrap(), expected);
        }
    }

    #[test]
    fn visit_operation() {
        let t = MilvusTranslator::new();
        let three = vec![
            Comparison::new(Comparator::Lt, "foo", 2).into(),
            Comparison::new(Comparator::Eq, "bar", "baz").into(),
            Comparison::new(Comparator::Lt, "abc", "4").into(),
        ];
        let op = Operation::new(Operator::And, three.clone());
        assert_eq!(
            t.visit_operation(&op).unwrap(),
            "(( foo < 2 ) and ( bar == \"baz\" ) and ( abc < \"4\" ))"
        );
        let not =
            Operation::new(Operator::Not, vec![Comparison::new(Comparator::Lt, "foo", 2).into()]);
        assert_eq!(t.visit_operation(&not).unwrap(), "not(( foo < 2 ))");
        let error = t.visit_operation(&Operation::new(Operator::Not, three)).unwrap_err();
        assert!(error.to_string().ends_with("\"not\" can have only one argument in Milvus"));
    }

    #[test]
    fn visit_structured_query() {
        let t = MilvusTranslator::new();
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(t.visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::Lt, "foo", 454);
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            t.visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some("( foo < 454 )".into()))
        );
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
                Comparison::new(Comparator::Lt, "abc", 50).into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            t.visit_structured_query(&query).unwrap().1.unwrap(),
            "(( foo < 2 ) and ( bar == \"baz\" ) and ( abc < 50 ))"
        );
    }

    #[test]
    fn addresses_a_json_field() {
        let t = MilvusTranslator::for_json_field("metadata");
        let op = Operation::new(
            Operator::Or,
            vec![
                Comparison::new(Comparator::Eq, "lang", "en").into(),
                Comparison::new(Comparator::Gte, "year", 2.5).into(),
            ],
        );
        assert_eq!(
            t.visit_operation(&op).unwrap(),
            r#"(( metadata["lang"] == "en" ) or ( metadata["year"] >= 2.5 ))"#
        );
        let ne = Comparison::new(Comparator::Ne, "a", 1);
        assert!(t.visit_comparison(&ne).is_err());
    }
}
