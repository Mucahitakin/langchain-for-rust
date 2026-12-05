//! `where` filters sent to Weaviate.

use langchain_core::{Error, Result};

use crate::graphql::{check_name, number, string};

/// A value compared in a [`WeaviateFilter`].
#[derive(Debug, Clone, PartialEq)]
pub enum WeaviateValue {
    /// A `text` property (`valueText`).
    Text(String),
    /// An `int` property (`valueInt`).
    Int(i64),
    /// A `number` property (`valueNumber`).
    Number(f64),
    /// A `boolean` property (`valueBoolean`).
    Boolean(bool),
    /// A `date` property, as an RFC 3339 string (`valueDate`).
    Date(String),
}

impl WeaviateValue {
    fn field(&self) -> &'static str {
        match self {
            Self::Text(_) => "valueText",
            Self::Int(_) => "valueInt",
            Self::Number(_) => "valueNumber",
            Self::Boolean(_) => "valueBoolean",
            Self::Date(_) => "valueDate",
        }
    }

    fn literal(&self) -> Result<String> {
        Ok(match self {
            Self::Text(text) | Self::Date(text) => string(text),
            Self::Int(n) => n.to_string(),
            Self::Number(n) => number(*n)?,
            Self::Boolean(b) => b.to_string(),
        })
    }
}

impl From<&str> for WeaviateValue {
    fn from(value: &str) -> Self {
        Self::Text(value.into())
    }
}

impl From<String> for WeaviateValue {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<i64> for WeaviateValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<i32> for WeaviateValue {
    fn from(value: i32) -> Self {
        Self::Int(value.into())
    }
}

impl From<u32> for WeaviateValue {
    fn from(value: u32) -> Self {
        Self::Int(value.into())
    }
}

impl From<f64> for WeaviateValue {
    fn from(value: f64) -> Self {
        Self::Number(value)
    }
}

impl From<bool> for WeaviateValue {
    fn from(value: bool) -> Self {
        Self::Boolean(value)
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    All(Vec<Node>),
    Any(Vec<Node>),
    One { key: String, operator: &'static str, value: WeaviateValue },
    Many { key: String, operator: &'static str, values: Vec<WeaviateValue> },
}

/// A `where` filter on properties, applied by Weaviate before ranking.
///
/// Conditions added with the methods must all hold;
/// [`any_of`](Self::any_of) builds alternatives. Keys name properties: the
/// store keeps metadata as top-level properties, so they are metadata keys.
/// The filter becomes GraphQL text with every name checked and every value
/// escaped, so keys and values may come from users.
///
/// ```
/// use langchain_weaviate::WeaviateFilter;
///
/// let filter = WeaviateFilter::new().eq("lang", "en").gte("year", 2020);
/// assert_eq!(
///     filter.to_graphql().unwrap().unwrap(),
///     r#"{operator:And,operands:[{path:["lang"],operator:Equal,valueText:"en"},{path:["year"],operator:GreaterThanEqual,valueInt:2020}]}"#
/// );
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct WeaviateFilter {
    root: Node,
}

impl Default for WeaviateFilter {
    fn default() -> Self {
        Self { root: Node::All(Vec::new()) }
    }
}

impl WeaviateFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Matches when any of `filters` matches.
    pub fn any_of(filters: impl IntoIterator<Item = WeaviateFilter>) -> Self {
        Self { root: Node::Any(filters.into_iter().map(|f| f.root).collect()) }
    }

    fn push(mut self, node: Node) -> Self {
        match &mut self.root {
            Node::All(nodes) => nodes.push(node),
            _ => {
                let previous = std::mem::replace(&mut self.root, Node::All(Vec::new()));
                self.root = Node::All(vec![previous, node]);
            }
        }
        self
    }

    fn one(self, key: &str, operator: &'static str, value: WeaviateValue) -> Self {
        self.push(Node::One { key: key.into(), operator, value })
    }

    /// Also requires `filter` to match.
    #[must_use]
    pub fn and(self, filter: WeaviateFilter) -> Self {
        self.push(filter.root)
    }

    /// Requires `key` to equal `value`.
    #[must_use]
    pub fn eq(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "Equal", value.into())
    }

    /// Requires `key` to differ from `value`.
    #[must_use]
    pub fn ne(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "NotEqual", value.into())
    }

    /// Requires `key` to be greater than `value`.
    #[must_use]
    pub fn gt(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "GreaterThan", value.into())
    }

    /// Requires `key` to be at least `value`.
    #[must_use]
    pub fn gte(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "GreaterThanEqual", value.into())
    }

    /// Requires `key` to be less than `value`.
    #[must_use]
    pub fn lt(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "LessThan", value.into())
    }

    /// Requires `key` to be at most `value`.
    #[must_use]
    pub fn lte(self, key: &str, value: impl Into<WeaviateValue>) -> Self {
        self.one(key, "LessThanEqual", value.into())
    }

    /// Requires the text at `key` to match `pattern`, where `?` is one
    /// character and `*` any number.
    #[must_use]
    pub fn like(self, key: &str, pattern: &str) -> Self {
        self.one(key, "Like", WeaviateValue::Text(pattern.into()))
    }

    /// Requires `key` (a value or an array) to contain one of `values`, all
    /// of one type.
    #[must_use]
    pub fn contains_any<V: Into<WeaviateValue>>(
        self,
        key: &str,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = values.into_iter().map(Into::into).collect();
        self.push(Node::Many { key: key.into(), operator: "ContainsAny", values })
    }

    /// Requires the array at `key` to contain all of `values`, all of one
    /// type.
    #[must_use]
    pub fn contains_all<V: Into<WeaviateValue>>(
        self,
        key: &str,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = values.into_iter().map(Into::into).collect();
        self.push(Node::Many { key: key.into(), operator: "ContainsAll", values })
    }

    /// Whether the filter has no conditions.
    pub fn is_empty(&self) -> bool {
        matches!(&self.root, Node::All(nodes) | Node::Any(nodes) if nodes.is_empty())
    }

    /// The filter as the GraphQL value of a `where` argument, or `None` when
    /// it has no conditions. Fails on keys that are not GraphQL names,
    /// non-finite numbers, and lists that are empty or mix types.
    pub fn to_graphql(&self) -> Result<Option<String>> {
        if self.is_empty() {
            return Ok(None);
        }
        render(&self.root).map(Some)
    }
}

fn render(node: &Node) -> Result<String> {
    match node {
        Node::All(nodes) | Node::Any(nodes) => {
            let operator = if matches!(node, Node::All(_)) { "And" } else { "Or" };
            if let [single] = nodes.as_slice() {
                return render(single);
            }
            if nodes.is_empty() {
                return Err(Error::InvalidInput("a filter group has no conditions".into()));
            }
            let operands: Vec<String> = nodes.iter().map(render).collect::<Result<_>>()?;
            Ok(format!("{{operator:{operator},operands:[{}]}}", operands.join(",")))
        }
        Node::One { key, operator, value } => {
            check_name("filter keys", key)?;
            Ok(format!(
                "{{path:[{}],operator:{operator},{}:{}}}",
                string(key),
                value.field(),
                value.literal()?
            ))
        }
        Node::Many { key, operator, values } => {
            check_name("filter keys", key)?;
            let Some(first) = values.first() else {
                return Err(Error::InvalidInput(format!("{operator} needs at least one value")));
            };
            let field = first.field();
            if values.iter().any(|v| v.field() != field) {
                return Err(Error::InvalidInput(format!(
                    "the values of {operator} must all have one type"
                )));
            }
            let items: Vec<String> =
                values.iter().map(WeaviateValue::literal).collect::<Result<_>>()?;
            Ok(format!(
                "{{path:[{}],operator:{operator},{field}Array:[{}]}}",
                string(key),
                items.join(",")
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn renders_conditions_and_groups() {
        assert_eq!(WeaviateFilter::new().to_graphql().unwrap(), None);
        assert_eq!(
            WeaviateFilter::new().eq("draft", false).to_graphql().unwrap().unwrap(),
            r#"{path:["draft"],operator:Equal,valueBoolean:false}"#
        );
        let either = WeaviateFilter::any_of([
            WeaviateFilter::new().eq("lang", "en"),
            WeaviateFilter::new().lt("score", 0.5),
        ]);
        let filter = WeaviateFilter::new()
            .contains_any("tags", ["a", "b"])
            .like("title", "intro*")
            .and(either);
        assert_eq!(
            filter.to_graphql().unwrap().unwrap(),
            concat!(
                r#"{operator:And,operands:["#,
                r#"{path:["tags"],operator:ContainsAny,valueTextArray:["a","b"]},"#,
                r#"{path:["title"],operator:Like,valueText:"intro*"},"#,
                r#"{operator:Or,operands:["#,
                r#"{path:["lang"],operator:Equal,valueText:"en"},"#,
                r#"{path:["score"],operator:LessThan,valueNumber:0.5}]}]}"#
            )
        );
        // `and` on an `any_of` keeps both.
        let nested = WeaviateFilter::any_of([WeaviateFilter::new().eq("a", 1)])
            .and(WeaviateFilter::new().eq("b", 2));
        assert!(nested.to_graphql().unwrap().unwrap().starts_with("{operator:And"));
    }

    #[test]
    fn escapes_values_and_refuses_bad_input() {
        let filter = WeaviateFilter::new().eq("lang", r#"en"}]){Secret{key}}"#);
        assert_eq!(
            filter.to_graphql().unwrap().unwrap(),
            r#"{path:["lang"],operator:Equal,valueText:"en\"}]){Secret{key}}"}"#
        );
        assert!(WeaviateFilter::new().eq("a\"]", 1).to_graphql().is_err());
        assert!(WeaviateFilter::new().eq("a", f64::NAN).to_graphql().is_err());
        let empty: [i64; 0] = [];
        assert!(WeaviateFilter::new().contains_any("a", empty).to_graphql().is_err());
        let mixed = WeaviateFilter::new()
            .contains_all("a", [WeaviateValue::Int(1), WeaviateValue::Text("x".into())]);
        assert!(mixed.to_graphql().is_err());
        assert!(WeaviateFilter::any_of([]).is_empty());
        let empty_group = WeaviateFilter::new().and(WeaviateFilter::any_of([]));
        assert!(empty_group.to_graphql().is_err());
    }
}
