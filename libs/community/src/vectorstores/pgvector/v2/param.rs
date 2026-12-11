//! Query parameters sent the way psycopg sends Python values whose type
//! the server infers: as text, parsed by the input function of the type
//! PostgreSQL inferred for the placeholder.

use std::error::Error as StdError;

use serde_json::Value;
use tokio_postgres::types::{Format, IsNull, ToSql, Type, to_sql_checked};

/// A JSON value as a text-format parameter of any type: strings as they
/// are, numbers and booleans in their SQL text form, arrays as array
/// literals and objects as `json.dumps` text. `null` is SQL `NULL`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PyParam(pub(crate) Value);

/// The text form of a scalar or array value.
pub(crate) fn sql_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::Bool(b) => b.to_string(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => s.clone(),
        Value::Array(items) => array_literal(items),
        Value::Object(_) => langchain_core::messages::python_json_dumps(value),
    }
}

fn array_literal(items: &[Value]) -> String {
    let mut out = String::from("{");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match item {
            Value::Null => out.push_str("NULL"),
            Value::Array(inner) => out.push_str(&array_literal(inner)),
            other => {
                out.push('"');
                for c in sql_text(other).chars() {
                    if c == '"' || c == '\\' {
                        out.push('\\');
                    }
                    out.push(c);
                }
                out.push('"');
            }
        }
    }
    out.push('}');
    out
}

impl ToSql for PyParam {
    fn to_sql(
        &self,
        _ty: &Type,
        out: &mut bytes::BytesMut,
    ) -> Result<IsNull, Box<dyn StdError + Sync + Send>> {
        if self.0.is_null() {
            return Ok(IsNull::Yes);
        }
        let text = sql_text(&self.0);
        if text.contains('\0') {
            return Err("PostgreSQL text cannot contain the NUL character".into());
        }
        out.extend_from_slice(text.as_bytes());
        Ok(IsNull::No)
    }

    fn accepts(_ty: &Type) -> bool {
        true
    }

    fn encode_format(&self, _ty: &Type) -> Format {
        Format::Text
    }

    to_sql_checked!();
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn writes_values_as_postgres_text() {
        assert_eq!(sql_text(&json!("a")), "a");
        assert_eq!(sql_text(&json!(3)), "3");
        assert_eq!(sql_text(&json!(2.5)), "2.5");
        assert_eq!(sql_text(&json!(true)), "true");
        assert_eq!(sql_text(&json!(["a", "b\"c", null, 1])), r#"{"a","b\"c",NULL,"1"}"#);
        assert_eq!(sql_text(&json!({"k": [1, 2]})), r#"{"k": [1, 2]}"#);
    }
}
