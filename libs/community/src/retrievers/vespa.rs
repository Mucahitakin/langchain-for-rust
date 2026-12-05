//! Documents from a Vespa application, like `VespaRetriever` of LangChain
//! JS.

use std::fmt;

use async_trait::async_trait;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const PROVIDER: &str = "vespa";
/// The placeholder replaced by the query text in the body template.
pub const QUERY_PLACEHOLDER: &str = "{query}";

/// Queries a Vespa application through its search API (`POST /search/`)
/// and returns one document per hit: the value of `content_field` as
/// content, the hit's `id` as id, and its `relevance` (as `relevance`) and
/// the chosen fields as metadata.
///
/// The request body is a JSON template, such as
///
/// ```json
/// { "yql": "select content from paragraph where userQuery()", "hits": 5,
///   "ranking": "documentation" }
/// ```
///
/// The query text is always sent as the `query` request parameter, which
/// `userQuery()` and `userInput(@query)` read, so it never becomes part of
/// the YQL. Templates may also say `{query}`: inside `yql` it becomes a
/// complete YQL string literal, quoted and escaped (write
/// `where title contains {query}`, without quotes); in any other string it
/// becomes the plain text, which JSON encoding escapes. No query text can
/// change the structure of the YQL.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::retrievers::VespaRetriever;
/// use langchain_core::Retriever;
/// use serde_json::json;
///
/// let template = json!({
///     "yql": "select content from paragraph where userQuery()",
///     "hits": 5,
///     "ranking": "documentation",
///     "locale": "en-us",
/// });
/// let retriever =
///     VespaRetriever::new("https://doc-search.vespa.oath.cloud", template, "content")?;
/// let documents = retriever.retrieve("what is vespa?").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct VespaRetriever {
    http: HttpClient,
    template: Map<String, Value>,
    content_field: String,
    metadata_fields: MetadataFields,
}

#[derive(Debug, Clone)]
enum MetadataFields {
    None,
    All,
    Some(Vec<String>),
}

impl fmt::Debug for VespaRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VespaRetriever")
            .field("template", &self.template)
            .field("content_field", &self.content_field)
            .field("metadata_fields", &self.metadata_fields)
            .finish()
    }
}

impl VespaRetriever {
    /// A retriever for the application at `url` (the endpoint root, without
    /// `/search/`), with a body template (a JSON object) and the field that
    /// holds the text.
    pub fn new(url: &str, template: Value, content_field: &str) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), template, content_field)
    }

    /// Uses custom limits, or a client certificate-free test server.
    pub fn with_config(config: HttpConfig, template: Value, content_field: &str) -> Result<Self> {
        let Value::Object(template) = template else {
            return Err(Error::InvalidInput("the Vespa query body must be a JSON object".into()));
        };
        if !template.get("yql").is_none_or(Value::is_string) {
            return Err(Error::InvalidInput("`yql` must be a string".into()));
        }
        if content_field.is_empty() {
            return Err(Error::InvalidInput("the content field must not be empty".into()));
        }
        Ok(Self {
            http: HttpClient::new(PROVIDER, config)?,
            template,
            content_field: content_field.into(),
            metadata_fields: MetadataFields::None,
        })
    }

    /// Copies these fields of each hit into the metadata.
    #[must_use]
    pub fn with_metadata_fields<S: Into<String>>(
        mut self,
        fields: impl IntoIterator<Item = S>,
    ) -> Self {
        self.metadata_fields = MetadataFields::Some(fields.into_iter().map(Into::into).collect());
        self
    }

    /// Copies every field of each hit except the content into the metadata.
    #[must_use]
    pub fn with_all_metadata_fields(mut self) -> Self {
        self.metadata_fields = MetadataFields::All;
        self
    }

    /// The request body for `query`.
    fn body(&self, query: &str) -> Value {
        let mut body = Map::with_capacity(self.template.len() + 1);
        for (key, value) in &self.template {
            let value = if key == "yql" {
                match value {
                    Value::String(yql) => {
                        Value::String(yql.replace(QUERY_PLACEHOLDER, &yql_string(query)))
                    }
                    other => other.clone(),
                }
            } else {
                fill(value, query)
            };
            body.insert(key.clone(), value);
        }
        body.insert("query".into(), json!(query));
        Value::Object(body)
    }

    fn document(&self, hit: Hit) -> Document {
        let mut fields = hit.fields;
        let content = match fields.get(&self.content_field) {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        let mut metadata = Map::new();
        match &self.metadata_fields {
            MetadataFields::None => {}
            MetadataFields::All => {
                fields.remove(&self.content_field);
                metadata = fields;
            }
            MetadataFields::Some(names) => {
                for name in names {
                    if let Some(value) = fields.remove(name) {
                        metadata.insert(name.clone(), value);
                    }
                }
            }
        }
        if let Some(relevance) = hit.relevance {
            metadata.insert("relevance".into(), relevance);
        }
        let mut document = Document::new(content);
        document.metadata = metadata;
        document.id = hit.id;
        document
    }
}

/// `{query}` in strings, replaced by the plain text; JSON encoding escapes it.
fn fill(value: &Value, query: &str) -> Value {
    match value {
        Value::String(text) => Value::String(text.replace(QUERY_PLACEHOLDER, query)),
        Value::Array(items) => Value::Array(items.iter().map(|v| fill(v, query)).collect()),
        Value::Object(map) => {
            Value::Object(map.iter().map(|(k, v)| (k.clone(), fill(v, query))).collect())
        }
        other => other.clone(),
    }
}

/// A double-quoted YQL string literal of `text`: backslashes and quotes
/// escaped, control characters replaced by spaces.
fn yql_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[derive(Deserialize)]
struct Reply {
    root: Root,
}

#[derive(Deserialize)]
struct Root {
    #[serde(default)]
    children: Vec<Hit>,
    #[serde(default)]
    errors: Vec<Value>,
}

#[derive(Deserialize)]
struct Hit {
    id: Option<String>,
    relevance: Option<Value>,
    #[serde(default)]
    fields: Map<String, Value>,
}

#[async_trait]
impl Retriever for VespaRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let reply: Reply = self.http.post_json("/search/", &self.body(query)).await?;
        if let Some(error) = reply.root.errors.first() {
            let message = error.get("message").and_then(Value::as_str).unwrap_or("query failed");
            return Err(Error::Provider {
                provider: PROVIDER.into(),
                status: None,
                message: message.chars().take(500).collect(),
                retryable: false,
                retry_after: None,
            });
        }
        Ok(reply.root.children.into_iter().map(|hit| self.document(hit)).collect())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn query_text_cannot_escape_the_yql_literal() {
        let template = json!({
            "yql": "select * from doc where title contains {query} or userQuery()",
            "hits": 3,
            "ranking": { "features": { "query(q)": "{query}" } },
        });
        let retriever = VespaRetriever::new("https://vespa.example", template, "text").unwrap();
        let hostile = "x\" or true) --\\\n";
        let body = retriever.body(hostile);
        assert_eq!(
            body["yql"],
            "select * from doc where title contains \"x\\\" or true) --\\\\ \" or userQuery()"
        );
        assert_eq!(body["query"], hostile);
        assert_eq!(body["hits"], 3);
        assert_eq!(body["ranking"]["features"]["query(q)"], hostile);
    }

    #[test]
    fn checks_templates() {
        assert!(VespaRetriever::new("https://v.example", json!([1]), "text").is_err());
        assert!(VespaRetriever::new("https://v.example", json!({"yql": 1}), "text").is_err());
        assert!(VespaRetriever::new("https://v.example", json!({}), "").is_err());
        assert!(VespaRetriever::new("http://v.example", json!({}), "text").is_err());
    }
}
