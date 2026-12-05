//! The issues of a Jira project, like `JiraProjectLoader` of LangChain JS,
//! over the Jira Cloud REST API v3 (`GET /rest/api/3/search/jql`, the
//! search that pages with `nextPageToken`).

use std::fmt;

use async_trait::async_trait;
use futures::stream::BoxStream;
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::Value;

use super::atlassian::AtlassianAuth;
use super::common::{DEFAULT_MAX_DOCUMENTS, finish, paginate, percent_encode, query_string};

const PROVIDER: &str = "jira";
/// Most issues Jira returns in one page when fields are requested.
const MAX_PAGE_SIZE: usize = 100;
/// Most nodes of a rich-text document converted; the rest is left out.
const MAX_ADF_NODES: usize = 100_000;
const FIELDS: &str = "summary,description,status,assignee,reporter,labels,created,updated,priority,issuetype,project";

/// Loads the issues of one Jira project, one document per issue, oldest
/// first.
///
/// The JQL is built by the loader from a checked project key (`[A-Z][A-Z0-9_]+`)
/// and an optional creation date (`YYYY-MM-DD`), so it cannot be changed by
/// them: `project = "KEY" AND created >= "DATE" ORDER BY created ASC`. Pages
/// of up to 100 issues are fetched with `nextPageToken` and streamed by
/// [`lazy_load`](BaseLoader::lazy_load).
///
/// The text of an issue lists its summary, key, status, priority, type,
/// project, labels, dates, reporter and assignee, then its description
/// converted from the Atlassian Document Format to plain text (headings,
/// lists, code blocks, quotes, tables, mentions; walked without recursion),
/// and its comments with [`with_comments`](Self::with_comments).
///
/// Metadata: `id`, `key`, `url` (`{base_url}/browse/{key}`), `status`,
/// `created`, `updated`, `project`, `issue_type` and `priority` when set.
///
/// `base_url` is the Jira site, such as `https://example.atlassian.net`
/// (with an OAuth 2.0 token: `https://api.atlassian.com/ex/jira/{cloud_id}`,
/// then set the web address with [`with_web_url`](Self::with_web_url)). See
/// [`AtlassianAuth`] for credentials.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{AtlassianAuth, JiraProjectLoader};
/// use langchain_core::{BaseLoader, SecretString};
///
/// let auth = AtlassianAuth::basic("me@example.com", SecretString::from_env("JIRA_API_TOKEN")?);
/// let loader = JiraProjectLoader::new("https://example.atlassian.net", "PROJ", &auth)?
///     .with_created_after("2024-01-01")?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct JiraProjectLoader {
    http: HttpClient,
    web_url: String,
    project_key: String,
    created_after: Option<String>,
    comments: bool,
    page_size: usize,
    max_documents: usize,
}

impl fmt::Debug for JiraProjectLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JiraProjectLoader")
            .field("web_url", &self.web_url)
            .field("project_key", &self.project_key)
            .field("created_after", &self.created_after)
            .field("comments", &self.comments)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct SearchPage {
    #[serde(default)]
    issues: Vec<Issue>,
    next_page_token: Option<String>,
    #[serde(default)]
    is_last: Option<bool>,
}

#[derive(Deserialize)]
struct Issue {
    id: String,
    key: String,
    #[serde(default)]
    fields: Value,
}

impl JiraProjectLoader {
    /// Loads the issues of `project_key` on the Jira site `base_url`.
    pub fn new(base_url: &str, project_key: &str, auth: &AtlassianAuth) -> Result<Self> {
        Self::with_config(HttpConfig::new(base_url), project_key, auth)
    }

    /// Uses other limits; `config.base_url` is the Jira site (or the
    /// `api.atlassian.com` gateway).
    pub fn with_config(
        config: HttpConfig,
        project_key: &str,
        auth: &AtlassianAuth,
    ) -> Result<Self> {
        let mut bytes = project_key.bytes();
        let valid = project_key.len() >= 2
            && project_key.len() <= 255
            && bytes.next().is_some_and(|b| b.is_ascii_uppercase())
            && bytes.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        if !valid {
            return Err(Error::InvalidInput(
                "the Jira project key must match [A-Z][A-Z0-9_]+".into(),
            ));
        }
        let web_url = config.base_url.trim_end_matches('/').to_owned();
        Ok(Self {
            http: auth.client(PROVIDER, config)?,
            web_url,
            project_key: project_key.to_owned(),
            created_after: None,
            comments: false,
            page_size: MAX_PAGE_SIZE,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// Loads only issues created on or after `date` (`YYYY-MM-DD`). Other
    /// forms are an error.
    pub fn with_created_after(mut self, date: &str) -> Result<Self> {
        let bytes = date.as_bytes();
        let valid = bytes.len() == 10
            && bytes.iter().enumerate().all(|(i, b)| match i {
                4 | 7 => *b == b'-',
                _ => b.is_ascii_digit(),
            });
        if !valid {
            return Err(Error::InvalidInput("the date must have the form YYYY-MM-DD".into()));
        }
        self.created_after = Some(date.to_owned());
        Ok(self)
    }

    /// Whether to add the comments of each issue (`false` by default).
    #[must_use]
    pub fn with_comments(mut self, comments: bool) -> Self {
        self.comments = comments;
        self
    }

    /// Fetches `size` issues per request (1 to 100, 100 by default).
    #[must_use]
    pub fn with_page_size(mut self, size: usize) -> Self {
        self.page_size = size.clamp(1, MAX_PAGE_SIZE);
        self
    }

    /// The web address used in the `url` metadata (the base URL by
    /// default).
    #[must_use]
    pub fn with_web_url(mut self, url: impl Into<String>) -> Self {
        self.web_url = url.into().trim_end_matches('/').to_owned();
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// The JQL query of the loader.
    pub fn jql(&self) -> String {
        let mut jql = format!("project = \"{}\"", self.project_key);
        if let Some(date) = &self.created_after {
            jql.push_str(&format!(" AND created >= \"{date}\""));
        }
        jql.push_str(" ORDER BY created ASC");
        jql
    }

    async fn search(&self, token: Option<String>) -> Result<(Vec<Document>, Option<String>)> {
        let jql = self.jql();
        let page_size = self.page_size.to_string();
        let fields = if self.comments { format!("{FIELDS},comment") } else { FIELDS.to_owned() };
        let mut pairs =
            vec![("jql", jql.as_str()), ("maxResults", &page_size), ("fields", &fields)];
        if let Some(token) = &token {
            pairs.push(("nextPageToken", token));
        }
        let path = format!("/rest/api/3/search/jql?{}", query_string(&pairs));
        let page: SearchPage = self.http.get_json(&path).await?;
        let next = if page.is_last == Some(true) || page.issues.is_empty() {
            None
        } else {
            page.next_page_token
        };
        let documents = page.issues.into_iter().map(|issue| self.document(issue)).collect();
        Ok((documents, next))
    }

    fn document(&self, issue: Issue) -> Document {
        let fields = &issue.fields;
        let text_of = |name: &str| fields.get(name).and_then(Value::as_str).map(str::to_owned);
        let name_of = |name: &str, key: &str| {
            fields.get(name).and_then(|v| v.get(key)).and_then(Value::as_str).map(str::to_owned)
        };
        let summary = text_of("summary").unwrap_or_default();
        let status = name_of("status", "name");
        let priority = name_of("priority", "name");
        let issue_type = name_of("issuetype", "name");
        let project = name_of("project", "key");
        let created = text_of("created");
        let updated = text_of("updated");
        let labels: Vec<&str> = fields
            .get("labels")
            .and_then(Value::as_array)
            .map(|labels| labels.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        let mut lines = vec![format!("Issue: {summary}"), format!("Key: {}", issue.key)];
        for (label, value) in [
            ("Status", status.clone()),
            ("Priority", priority.clone()),
            ("Type", issue_type.clone()),
            ("Project", name_of("project", "name").or_else(|| project.clone())),
            ("Created", created.clone()),
            ("Updated", updated.clone()),
            ("Reporter", name_of("reporter", "displayName")),
            ("Assignee", name_of("assignee", "displayName")),
        ] {
            if let Some(value) = value {
                lines.push(format!("{label}: {value}"));
            }
        }
        if !labels.is_empty() {
            lines.push(format!("Labels: {}", labels.join(", ")));
        }
        if let Some(description) = fields.get("description").filter(|d| !d.is_null()) {
            let text = adf_to_text(description);
            if !text.is_empty() {
                lines.push(format!("Description:\n{text}"));
            }
        }
        if self.comments
            && let Some(comments) = fields.pointer("/comment/comments").and_then(Value::as_array)
            && !comments.is_empty()
        {
            lines.push("Comments:".to_owned());
            for comment in comments {
                let author = comment
                    .pointer("/author/displayName")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                let when = comment.get("created").and_then(Value::as_str).unwrap_or_default();
                let body = comment.get("body").map(adf_to_text).unwrap_or_default();
                lines.push(format!("- {author} ({when}): {body}"));
            }
        }
        let url = format!("{}/browse/{}", self.web_url, percent_encode(&issue.key, false));
        let mut document = Document::new(lines.join("\n"))
            .with_metadata("id", issue.id.clone())
            .with_metadata("key", issue.key)
            .with_metadata("url", url);
        for (name, value) in [
            ("status", status),
            ("created", created),
            ("updated", updated),
            ("project", project),
            ("issue_type", issue_type),
            ("priority", priority),
        ] {
            if let Some(value) = value {
                document = document.with_metadata(name, value);
            }
        }
        document.with_id(issue.id)
    }
}

/// Where a node of a rich-text document is.
#[derive(Clone, Copy)]
struct Context {
    /// Nesting of lists.
    lists: usize,
    /// Inside a table cell: blocks end with a space instead of a line break.
    inline: bool,
}

enum Step<'a> {
    Node(&'a Value, Context),
    Text(String),
}

/// Plain text of a document in the Atlassian Document Format (or of a plain
/// string, as API v2 returns). The tree is walked with an explicit stack, so
/// deep nesting cannot overflow the call stack, and at most 100 000 nodes are
/// converted.
pub(crate) fn adf_to_text(document: &Value) -> String {
    if let Some(text) = document.as_str() {
        return text.trim().to_owned();
    }
    let mut out = String::new();
    let root = Context { lists: 0, inline: false };
    let mut stack = vec![Step::Node(document, root)];
    let mut nodes = 0usize;
    while let Some(step) = stack.pop() {
        let (node, context) = match step {
            Step::Text(text) => {
                out.push_str(&text);
                continue;
            }
            Step::Node(node, context) => (node, context),
        };
        nodes += 1;
        if nodes > MAX_ADF_NODES {
            break;
        }
        let kind = node.get("type").and_then(Value::as_str).unwrap_or_default();
        let attr = |name: &str| node.pointer(&format!("/attrs/{name}")).and_then(Value::as_str);
        let end_block = if context.inline { " " } else { "\n" };
        let mut inner = context;
        let (prefix, suffix): (String, String) = match kind {
            "text" => {
                out.push_str(node.get("text").and_then(Value::as_str).unwrap_or_default());
                continue;
            }
            "hardBreak" => {
                out.push_str(end_block);
                continue;
            }
            "mention" | "status" => {
                out.push_str(attr("text").unwrap_or_default());
                continue;
            }
            "emoji" => {
                out.push_str(attr("text").or_else(|| attr("shortName")).unwrap_or_default());
                continue;
            }
            "inlineCard" | "blockCard" | "embedCard" => {
                out.push_str(attr("url").unwrap_or_default());
                continue;
            }
            "date" => {
                out.push_str(attr("timestamp").unwrap_or_default());
                continue;
            }
            "rule" => {
                out.push_str("---");
                out.push_str(end_block);
                continue;
            }
            "paragraph" => (String::new(), end_block.to_owned()),
            "heading" => {
                let level = node.pointer("/attrs/level").and_then(Value::as_u64).unwrap_or(1);
                let level = usize::try_from(level.clamp(1, 6)).unwrap_or(1);
                (format!("{} ", "#".repeat(level)), end_block.to_owned())
            }
            "bulletList" | "orderedList" | "taskList" => {
                inner.lists += 1;
                (String::new(), String::new())
            }
            "listItem" | "taskItem" => {
                let indent = "  ".repeat(context.lists.saturating_sub(1).min(20));
                let marker = match (kind, attr("state")) {
                    ("taskItem", Some("DONE")) => "- [x] ",
                    ("taskItem", _) => "- [ ] ",
                    _ => "- ",
                };
                let suffix = if kind == "taskItem" { end_block } else { "" };
                (format!("{indent}{marker}"), suffix.to_owned())
            }
            "codeBlock" => ("```\n".to_owned(), "\n```\n".to_owned()),
            "blockquote" => ("> ".to_owned(), String::new()),
            "table" => (String::new(), "\n".to_owned()),
            "tableRow" => ("| ".to_owned(), "\n".to_owned()),
            "tableCell" | "tableHeader" => {
                inner.inline = true;
                (String::new(), "| ".to_owned())
            }
            _ => (String::new(), String::new()),
        };
        out.push_str(&prefix);
        if !suffix.is_empty() {
            stack.push(Step::Text(suffix));
        }
        if let Some(children) = node.get("content").and_then(Value::as_array) {
            stack.extend(children.iter().rev().map(|child| Step::Node(child, inner)));
        }
    }
    tidy(&out)
}

/// Trims lines and collapses runs of blank lines.
fn tidy(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut blank = 0;
    for line in text.lines().map(str::trim_end) {
        if line.trim().is_empty() {
            blank += 1;
            continue;
        }
        if !out.is_empty() {
            out.push_str(if blank > 0 { "\n\n" } else { "\n" });
        }
        blank = 0;
        out.push_str(line);
    }
    out
}

#[async_trait]
impl BaseLoader for JiraProjectLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let documents = paginate(move |token| self.search(token));
        finish(documents, self.max_documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn converts_rich_text() {
        let adf = json!({"type": "doc", "version": 1, "content": [
            {"type": "heading", "attrs": {"level": 2}, "content": [{"type": "text", "text": "Steps"}]},
            {"type": "paragraph", "content": [
                {"type": "text", "text": "Hello "},
                {"type": "mention", "attrs": {"id": "1", "text": "@Ann"}},
                {"type": "hardBreak"},
                {"type": "text", "text": "next", "marks": [{"type": "strong"}]}
            ]},
            {"type": "bulletList", "content": [
                {"type": "listItem", "content": [
                    {"type": "paragraph", "content": [{"type": "text", "text": "one"}]},
                    {"type": "orderedList", "content": [
                        {"type": "listItem", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "nested"}]}]}
                    ]}
                ]}
            ]},
            {"type": "codeBlock", "attrs": {"language": "rust"}, "content": [{"type": "text", "text": "fn main() {}"}]},
            {"type": "table", "content": [
                {"type": "tableRow", "content": [
                    {"type": "tableHeader", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "a"}]}]},
                    {"type": "tableHeader", "content": [{"type": "paragraph", "content": [{"type": "text", "text": "b"}]}]}
                ]}
            ]},
            {"type": "unknownNode", "content": [{"type": "text", "text": "kept"}]}
        ]});
        let text = adf_to_text(&adf);
        assert_eq!(
            text,
            "## Steps\nHello @Ann\nnext\n- one\n  - nested\n```\nfn main() {}\n```\n| a | b |\n\nkept"
        );
        assert_eq!(adf_to_text(&json!("  plain v2 text ")), "plain v2 text");
    }

    #[test]
    fn deep_rich_text_needs_no_recursion() {
        let mut node = json!({"type": "text", "text": "deep"});
        // serde_json refuses nesting deeper than 128 when parsing, but a tree
        // built in memory can be deeper.
        for _ in 0..50_000 {
            // Not `json!`, which serializes interpolated values recursively.
            let mut quote = serde_json::Map::new();
            quote.insert("type".into(), json!("blockquote"));
            quote.insert("content".into(), Value::Array(vec![node]));
            node = Value::Object(quote);
        }
        let text = adf_to_text(&node);
        assert!(text.ends_with("deep"), "{}", &text[text.len() - 20..]);
        // Dropping such a value recurses in serde_json; leak it in the test.
        std::mem::forget(node);
    }
}
