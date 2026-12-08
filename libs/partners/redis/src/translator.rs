//! Structured query filters as Redis query pre-filters, as Python's
//! `langchain_community.query_constructors.redis` builds them with
//! `RedisFilterExpression`.

use std::sync::Arc;

use langchain_core::structured_query::{
    Comparator, Comparison, FilterDirective, Operation, Operator, SelfQueryVectorStore, Visitor,
};
use langchain_core::{Error, Result, VectorStore};
use serde_json::{Number, Value};

use crate::store::{MetadataField, RedisConfig, RedisVectorStore};

/// Translates a structured query filter into Redis query syntax, the text
/// Python's `RedisTranslator` produces with `str(RedisFilterExpression)`.
///
/// Like Python, it looks each attribute up in the index schema: TEXT fields
/// (here the content field) compare as `RedisText`, TAG fields as `RedisTag`
/// and NUMERIC fields as `RedisNum`, each accepting only Python's operators
/// and value types for that kind, and any other attribute is refused.
/// Operations nest to the right, `and` (and `not`, which Python also treats
/// as `and`) joins with a space and `or` with ` | `, and `*` sides drop out.
/// Tag values are escaped as Python's `TokenEscaper` does; text values are
/// written as given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RedisTranslator {
    text: Vec<String>,
    tag: Vec<String>,
    numeric: Vec<String>,
}

impl RedisTranslator {
    /// The comparators Python lists for Redis, in its order.
    pub const ALLOWED_COMPARATORS: [Comparator; 8] = [
        Comparator::Eq,
        Comparator::Ne,
        Comparator::Lt,
        Comparator::Lte,
        Comparator::Gt,
        Comparator::Gte,
        Comparator::Contain,
        Comparator::Like,
    ];

    /// The operators Python lists for Redis, in its order.
    pub const ALLOWED_OPERATORS: [Operator; 2] = [Operator::And, Operator::Or];

    /// A translator for an index with these TEXT, TAG and NUMERIC fields.
    pub fn new<S: Into<String>>(
        text: impl IntoIterator<Item = S>,
        tag: impl IntoIterator<Item = S>,
        numeric: impl IntoIterator<Item = S>,
    ) -> Self {
        let names = |items: Vec<S>| items.into_iter().map(Into::into).collect();
        Self {
            text: names(text.into_iter().collect()),
            tag: names(tag.into_iter().collect()),
            numeric: names(numeric.into_iter().collect()),
        }
    }

    /// A translator for the index `config` describes: its content field is
    /// TEXT and its metadata fields TAG or NUMERIC.
    pub fn from_config(config: &RedisConfig) -> Self {
        let mut translator = Self { text: vec![config.content_key.clone()], ..Self::default() };
        for field in &config.metadata_fields {
            match field {
                MetadataField::Tag(name) => translator.tag.push(name.clone()),
                MetadataField::Numeric(name) => translator.numeric.push(name.clone()),
            }
        }
        translator
    }

    /// The translator for `store`'s index, as Python's
    /// `RedisTranslator.from_vectorstore`.
    pub fn from_vectorstore(store: &RedisVectorStore) -> Self {
        Self::from_config(store.config())
    }

    fn schema(&self) -> String {
        let list = |names: &[String]| {
            let names: Vec<String> = names.iter().map(|n| format!("{{'name': '{n}'}}")).collect();
            format!("[{}]", names.join(", "))
        };
        format!(
            "{{'text': {}, 'tag': {}, 'numeric': {}}}",
            list(&self.text),
            list(&self.tag),
            list(&self.numeric)
        )
    }
}

/// Characters Python's `TokenEscaper` escapes.
const ESCAPED: &str = ",.<>{}[]\\\"':;!@#$%^&*()-+=~/ ";

fn escape_token(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        if ESCAPED.contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Python's `repr` of a float.
fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
            return format!("{sign}0.{zeros}{digits}");
        }
        let point = usize::try_from(point).unwrap_or(0);
        if digits.len() <= point {
            return format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()));
        }
        return format!("{sign}{}.{}", &digits[..point], &digits[point..]);
    }
    let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{}{rest}e{exponent_sign}{:02}", &digits[..1], exponent.unsigned_abs())
}

fn python_number(number: &Number) -> String {
    match (number.as_i64(), number.as_u64(), number.as_f64()) {
        (Some(n), _, _) => n.to_string(),
        (_, Some(n), _) => n.to_string(),
        (_, _, Some(n)) => python_float(n),
        _ => number.to_string(),
    }
}

/// Python's `repr` of a JSON value.
fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => python_number(number),
        Value::String(text) => {
            let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
            let mut out = String::from(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                        out.push_str(&format!("\\x{:02x}", c as u32));
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(items) => {
            format!("[{}]", items.iter().map(python_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| {
                    format!("{}: {}", python_repr(&Value::String(k.clone())), python_repr(v))
                })
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// Python's `str` of a JSON value.
fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => python_repr(other),
    }
}

/// Python truthiness.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|n| n != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

fn unsupported(symbol: &str, kind: &str, value: &Value) -> Error {
    let other = python_type(value);
    Error::InvalidInput(if symbol == "%" {
        format!("unsupported operand type(s) for %: '{kind}' and '{other}'")
    } else {
        format!("'{symbol}' not supported between instances of '{kind}' and '{other}'")
    })
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

fn wrong_type(symbol: &str, kind: &str, types: &str, value: &Value) -> Error {
    Error::InvalidInput(format!(
        "Right side argument passed to operator {symbol} with left side argument {kind} must \
         be of type {types}, received value {}",
        python_str(value)
    ))
}

const fn symbol(comparator: Comparator) -> &'static str {
    match comparator {
        Comparator::Eq | Comparator::Contain => "==",
        Comparator::Ne => "!=",
        Comparator::Lt => "<",
        Comparator::Gt => ">",
        Comparator::Lte => "<=",
        Comparator::Gte => ">=",
        Comparator::Like => "%",
        Comparator::In => "in",
        Comparator::Nin => "not in",
    }
}

fn tag(field: &str, comparator: Comparator, value: &Value) -> Result<String> {
    let negate = match comparator {
        Comparator::Eq | Comparator::Contain => false,
        Comparator::Ne => true,
        other => return Err(unsupported(symbol(other), "RedisTag", value)),
    };
    let tags: Vec<String> = match value {
        Value::Array(items) => items.iter().filter(|v| truthy(v)).map(python_str).collect(),
        other if !truthy(other) => Vec::new(),
        Value::String(text) => vec![text.clone()],
        other => {
            return Err(wrong_type(
                symbol(comparator),
                "RedisTag",
                "(<class 'list'>, <class 'set'>, <class 'tuple'>, <class 'str'>, <class 'NoneType'>)",
                other,
            ));
        }
    };
    if tags.is_empty() {
        return Ok("*".into());
    }
    let tags: Vec<String> = tags.iter().map(|t| escape_token(t)).collect();
    let tags = tags.join("|");
    Ok(if negate { format!("(-@{field}:{{{tags}}})") } else { format!("@{field}:{{{tags}}}") })
}

fn numeric(field: &str, comparator: Comparator, value: &Value) -> Result<String> {
    let symbol = symbol(comparator);
    if matches!(comparator, Comparator::Like | Comparator::In | Comparator::Nin) {
        return Err(unsupported(symbol, "RedisNum", value));
    }
    let number = match value {
        Value::Null => return Ok("*".into()),
        Value::Number(n) => python_number(n),
        Value::Bool(_) => python_repr(value),
        other => {
            return Err(wrong_type(
                symbol,
                "RedisNum",
                "(<class 'int'>, <class 'float'>, <class 'NoneType'>)",
                other,
            ));
        }
    };
    Ok(match comparator {
        Comparator::Ne => format!("(-@{field}:[{number} {number}])"),
        Comparator::Gt => format!("@{field}:[({number} +inf]"),
        Comparator::Lt => format!("@{field}:[-inf ({number}]"),
        Comparator::Gte => format!("@{field}:[{number} +inf]"),
        Comparator::Lte => format!("@{field}:[-inf {number}]"),
        _ => format!("@{field}:[{number} {number}]"),
    })
}

fn text(field: &str, comparator: Comparator, value: &Value) -> Result<String> {
    let symbol = symbol(comparator);
    if !matches!(
        comparator,
        Comparator::Eq | Comparator::Contain | Comparator::Ne | Comparator::Like
    ) {
        return Err(unsupported(symbol, "RedisText", value));
    }
    let text = match value {
        Value::Null => return Ok("*".into()),
        Value::String(text) if text.is_empty() => return Ok("*".into()),
        Value::String(text) => text,
        other => {
            return Err(wrong_type(
                symbol,
                "RedisText",
                "(<class 'str'>, <class 'NoneType'>)",
                other,
            ));
        }
    };
    Ok(match comparator {
        Comparator::Ne => format!("(-@{field}:\"{text}\")"),
        Comparator::Like => format!("@{field}:({text})"),
        _ => format!("@{field}:(\"{text}\")"),
    })
}

impl Visitor for RedisTranslator {
    type Output = String;

    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&Self::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&Self::ALLOWED_OPERATORS)
    }

    fn visit_comparison(&self, comparison: &Comparison) -> Result<String> {
        let field = comparison.attribute.as_str();
        let (comparator, value) = (comparison.comparator, &comparison.value);
        if matches!(comparator, Comparator::In | Comparator::Nin) {
            // Python has no method for these and fails looking them up.
            let name = if comparator == Comparator::In { "IN" } else { "NIN" };
            return Err(Error::InvalidInput(format!("<Comparator.{name}: '{comparator}'>")));
        }
        if self.text.iter().any(|f| f == field) {
            text(field, comparator, value)
        } else if self.tag.iter().any(|f| f == field) {
            tag(field, comparator, value)
        } else if self.numeric.iter().any(|f| f == field) {
            numeric(field, comparator, value)
        } else {
            Err(Error::InvalidInput(format!(
                "Invalid attribute {field} not in vector store schema. Schema is:\n{}",
                self.schema()
            )))
        }
    }

    fn visit_operation(&self, operation: &Operation) -> Result<String> {
        let (Some(first), Some(second)) = (operation.arguments.first(), operation.arguments.get(1))
        else {
            return Err(Error::InvalidInput("list index out of range".into()));
        };
        let left = first.accept(self)?;
        let right = if operation.arguments.len() > 2 {
            self.visit_operation(&Operation::new(
                operation.operator,
                operation.arguments[1..].to_vec(),
            ))?
        } else {
            second.accept(self)?
        };
        let joint = if operation.operator == Operator::Or { " | " } else { " " };
        Ok(match (left.as_str(), right.as_str()) {
            ("*", _) => right,
            (_, "*") => left,
            _ => format!("({left}{joint}{right})"),
        })
    }
}

impl SelfQueryVectorStore for RedisVectorStore {
    fn allowed_comparators(&self) -> Option<&[Comparator]> {
        Some(&RedisTranslator::ALLOWED_COMPARATORS)
    }

    fn allowed_operators(&self) -> Option<&[Operator]> {
        Some(&RedisTranslator::ALLOWED_OPERATORS)
    }

    fn with_structured_filter(
        self: Arc<Self>,
        filter: &FilterDirective,
    ) -> Result<Arc<dyn VectorStore>> {
        let query = filter.accept(&RedisTranslator::from_vectorstore(&self))?;
        Ok(Arc::new(Arc::unwrap_or_clone(self).with_filter_query(query)))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::structured_query::StructuredQuery;
    use serde_json::json;

    use super::*;
    use crate::store::search_command;

    const QUERY: &str = "What is the capital of France?";

    fn translator() -> RedisTranslator {
        RedisTranslator::new(["bar"], ["tag"], ["foo"])
    }

    fn compare(comparator: Comparator, attribute: &str, value: Value) -> Result<String> {
        translator().visit_comparison(&Comparison::new(comparator, attribute, value))
    }

    #[test]
    fn visit_comparison() {
        // The expectations are Python's str(RedisNum("foo") < 1) and so on.
        assert_eq!(compare(Comparator::Lt, "foo", json!(1)).unwrap(), "@foo:[-inf (1]");
        assert_eq!(compare(Comparator::Like, "bar", json!("baz*")).unwrap(), "@bar:(baz*)");
        assert_eq!(
            compare(Comparator::Contain, "tag", json!(["blue", "green"])).unwrap(),
            "@tag:{blue|green}"
        );
    }

    #[test]
    fn writes_every_python_form() {
        let cases = [
            (Comparator::Eq, "foo", json!(2.0), "@foo:[2.0 2.0]"),
            (Comparator::Ne, "foo", json!(2), "(-@foo:[2 2])"),
            (Comparator::Gt, "foo", json!(1.5), "@foo:[(1.5 +inf]"),
            (Comparator::Gte, "foo", json!(1e20), "@foo:[1e+20 +inf]"),
            (Comparator::Lte, "foo", json!(true), "@foo:[-inf True]"),
            (Comparator::Eq, "foo", json!(null), "*"),
            (Comparator::Eq, "bar", json!("baz"), "@bar:(\"baz\")"),
            (Comparator::Ne, "bar", json!("baz"), "(-@bar:\"baz\")"),
            (Comparator::Eq, "bar", json!(""), "*"),
            (Comparator::Eq, "tag", json!("pt-BR x"), r"@tag:{pt\-BR\ x}"),
            (Comparator::Ne, "tag", json!("a|b"), "(-@tag:{a|b})"),
            (Comparator::Eq, "tag", json!(["", 5, true, null]), "@tag:{5|True}"),
            (Comparator::Eq, "tag", json!(0), "*"),
        ];
        for (comparator, attribute, value, expected) in cases {
            assert_eq!(compare(comparator, attribute, value).unwrap(), expected);
        }
    }

    #[test]
    fn refuses_what_python_refuses() {
        let error = compare(Comparator::Eq, "other", json!(1)).unwrap_err().to_string();
        assert!(
            error.ends_with(
                "Invalid attribute other not in vector store schema. Schema is:\n\
                 {'text': [{'name': 'bar'}], 'tag': [{'name': 'tag'}], 'numeric': [{'name': 'foo'}]}"
            ),
            "{error}"
        );
        let error = compare(Comparator::Lt, "tag", json!("a")).unwrap_err().to_string();
        assert!(error.ends_with("'<' not supported between instances of 'RedisTag' and 'str'"));
        assert!(compare(Comparator::Like, "foo", json!("a")).is_err());
        assert!(compare(Comparator::Gt, "bar", json!("a")).is_err());
        let error = compare(Comparator::Eq, "foo", json!("1")).unwrap_err().to_string();
        assert!(error.contains("must be of type (<class 'int'>, <class 'float'>"), "{error}");
        assert!(compare(Comparator::Eq, "tag", json!(5)).is_err());
        assert!(compare(Comparator::Eq, "bar", json!(5)).is_err());
        let single =
            Operation::new(Operator::And, vec![Comparison::new(Comparator::Eq, "foo", 1).into()]);
        assert!(translator().visit_operation(&single).is_err());
    }

    #[test]
    fn visit_operation() {
        let op = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Lt, "foo", 2).into(),
                Comparison::new(Comparator::Eq, "bar", "baz").into(),
                Comparison::new(Comparator::Eq, "tag", "high").into(),
            ],
        );
        // (RedisNum("foo") < 2) & ((RedisText("bar") == "baz") & (RedisTag("tag") == "high"))
        assert_eq!(
            translator().visit_operation(&op).unwrap(),
            "(@foo:[-inf (2] (@bar:(\"baz\") @tag:{high}))"
        );
        let not = Operation::new(
            Operator::Not,
            vec![
                Comparison::new(Comparator::Eq, "foo", json!(null)).into(),
                Comparison::new(Comparator::Eq, "tag", "x").into(),
            ],
        );
        assert_eq!(translator().visit_operation(&not).unwrap(), "@tag:{x}");
    }

    #[test]
    fn visit_structured_query() {
        let none = StructuredQuery::new(QUERY, None, None);
        assert_eq!(translator().visit_structured_query(&none).unwrap(), (QUERY.into(), None));
        let comp = Comparison::new(Comparator::Gte, "foo", 2);
        let query = StructuredQuery::new(QUERY, Some(comp.into()), None);
        assert_eq!(
            translator().visit_structured_query(&query).unwrap(),
            (QUERY.into(), Some("@foo:[2 +inf]".into()))
        );
        let op = Operation::new(
            Operator::Or,
            vec![
                Comparison::new(Comparator::Eq, "foo", 2).into(),
                Comparison::new(Comparator::Contain, "bar", "baz").into(),
            ],
        );
        let query = StructuredQuery::new(QUERY, Some(op.into()), None);
        assert_eq!(
            translator().visit_structured_query(&query).unwrap().1.unwrap(),
            "(@foo:[2 2] | @bar:(\"baz\"))"
        );
    }

    #[test]
    fn python_floats() {
        for (value, expected) in [
            (1.4, "1.4"),
            (2.0, "2.0"),
            (-0.5, "-0.5"),
            (1e16, "1e+16"),
            (123_456_789_012_345.6, "123456789012345.6"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
        ] {
            assert_eq!(python_float(value), expected);
        }
    }

    #[test]
    fn the_translated_filter_prefixes_the_knn_query() {
        let config = RedisConfig::new("idx", 2)
            .with_metadata_field(MetadataField::Tag("lang".into()))
            .with_metadata_field(MetadataField::Numeric("year".into()));
        let translator = RedisTranslator::from_config(&config);
        let filter: FilterDirective = Operation::new(
            Operator::And,
            vec![
                Comparison::new(Comparator::Eq, "lang", "en").into(),
                Comparison::new(Comparator::Gt, "year", 2020).into(),
            ],
        )
        .into();
        let prefilter = filter.accept(&translator).unwrap();
        let command = search_command(&config, Some(&prefilter), &[1.0, 0.5], 4, false);
        let query = command
            .args_iter()
            .nth(2)
            .map(|a| match a {
                redis::Arg::Simple(bytes) => String::from_utf8_lossy(bytes).into_owned(),
                _ => String::new(),
            })
            .unwrap();
        assert_eq!(
            query,
            "((@lang:{en} @year:[(2020 +inf]))=>[KNN 4 @content_vector $vector AS vector_score]"
        );
        assert!(
            translator.visit_comparison(&Comparison::new(Comparator::Eq, "content", "hi")).is_ok()
        );
    }
}
