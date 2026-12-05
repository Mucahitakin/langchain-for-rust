//! Notion pages and databases over the Notion API, like `NotionAPILoader` of
//! LangChain JS.
//!
//! Requests carry `Notion-Version: 2022-06-28`, the version whose
//! `POST /v1/databases/{id}/query` lists the pages of a database (later
//! versions moved it to data sources).

use std::collections::VecDeque;
use std::fmt;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::common::{DEFAULT_MAX_DOCUMENTS, finish, paginate, query_string};

const PROVIDER: &str = "notion";
const ENDPOINT: &str = "https://api.notion.com/v1";
const TOKEN_VARIABLE: &str = "NOTION_INTEGRATION_TOKEN";
/// The pinned version of the Notion API.
pub const NOTION_VERSION: &str = "2022-06-28";
/// Most results Notion returns in one page.
const PAGE_SIZE: usize = 100;

/// What a [`NotionApiLoader`] loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotionTarget {
    /// One page.
    Page,
    /// Every page of a database.
    Database,
}

/// Loads a Notion page, or every page of a Notion database, one document
/// per page, through the Notion API with an integration token
/// (`NOTION_INTEGRATION_TOKEN`, shared with the pages it should read).
///
/// The text of a page is its blocks as Markdown-like text: headings,
/// bulleted, numbered and to-do lists, toggles, quotes and callouts, code
/// blocks, equations, dividers, simple tables, and links to images, files
/// and bookmarks; rich text keeps bold, italic, strikethrough, code and
/// links. Nested blocks are fetched (with `start_cursor` pagination) and
/// walked with an explicit stack, indented two spaces per level; child pages
/// and databases are named but not loaded. A page deeper than
/// [`with_max_depth`](Self::with_max_depth) levels (10) or with more than
/// [`with_max_blocks`](Self::with_max_blocks) blocks (10 000) is cut there
/// and gets the metadata `truncated: true`.
///
/// Metadata: the page's properties by name (title and text as strings,
/// numbers, checkboxes, selects, multi-selects and people as names, dates
/// as their start, relations as ids, formulas as their value), then `id`,
/// `url`, `source` (the URL), `title`, `created_time` and
/// `last_edited_time`.
///
/// Ids are 32 hexadecimal digits, with or without dashes; anything else is
/// refused. Database pages are listed 100 at a time and streamed, 2 pages
/// loaded at once (Notion allows about 3 requests a second).
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::NotionApiLoader;
/// use langchain_core::BaseLoader;
///
/// let loader = NotionApiLoader::database("0123456789abcdef0123456789abcdef")?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct NotionApiLoader {
    http: HttpClient,
    target: NotionTarget,
    id: String,
    max_depth: usize,
    max_blocks: usize,
    concurrency: usize,
    max_documents: usize,
}

impl fmt::Debug for NotionApiLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NotionApiLoader")
            .field("target", &self.target)
            .field("id", &self.id)
            .field("max_depth", &self.max_depth)
            .field("max_blocks", &self.max_blocks)
            .finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
struct Listing {
    #[serde(default)]
    results: Vec<Value>,
    #[serde(default)]
    has_more: bool,
    next_cursor: Option<String>,
}

impl Listing {
    fn next(&self) -> Option<String> {
        if self.has_more { self.next_cursor.clone() } else { None }
    }
}

/// `id` as a dashed UUID when it is 32 hexadecimal digits, with or without
/// dashes.
pub(crate) fn notion_id(id: &str) -> Result<String> {
    let hex: String = id.chars().filter(|c| *c != '-').collect();
    let dashes_ok = id.len() == 32
        || (id.len() == 36 && [8, 13, 18, 23].iter().all(|&i| id.as_bytes()[i] == b'-'));
    if hex.len() != 32 || !dashes_ok || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(Error::InvalidInput("a Notion id must be 32 hexadecimal digits".into()));
    }
    let hex = hex.to_ascii_lowercase();
    Ok(format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..]))
}

/// One level of the walk over a page's blocks.
struct Frame {
    blocks: VecDeque<Value>,
    depth: usize,
    /// Number of the next item of a numbered list.
    number: usize,
    /// Rows written so far, when the frame holds the rows of a table.
    table_rows: Option<usize>,
}

impl NotionApiLoader {
    /// Loads the page `id` with the token in `NOTION_INTEGRATION_TOKEN`.
    pub fn page(id: &str) -> Result<Self> {
        let token = SecretString::from_env(TOKEN_VARIABLE)?;
        Self::with_config(NotionTarget::Page, id, HttpConfig::new(ENDPOINT), &token)
    }

    /// Loads the pages of the database `id` with the token in
    /// `NOTION_INTEGRATION_TOKEN`.
    pub fn database(id: &str) -> Result<Self> {
        let token = SecretString::from_env(TOKEN_VARIABLE)?;
        Self::with_config(NotionTarget::Database, id, HttpConfig::new(ENDPOINT), &token)
    }

    /// Uses another endpoint or limits (`config.base_url` is the API root,
    /// such as `https://api.notion.com/v1`) and `token`.
    pub fn with_config(
        target: NotionTarget,
        id: &str,
        config: HttpConfig,
        token: &SecretString,
    ) -> Result<Self> {
        let id = notion_id(id)?;
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("notion-version", NOTION_VERSION)?
            .with_secret("authorization", "Bearer ", token)?;
        Ok(Self {
            http,
            target,
            id,
            max_depth: 10,
            max_blocks: 10_000,
            concurrency: 2,
            max_documents: DEFAULT_MAX_DOCUMENTS,
        })
    }

    /// Fetches nested blocks at most `depth` levels below the page (10 by
    /// default).
    #[must_use]
    pub fn with_max_depth(mut self, depth: usize) -> Self {
        self.max_depth = depth;
        self
    }

    /// Converts at most `max` blocks of a page (10 000 by default).
    #[must_use]
    pub fn with_max_blocks(mut self, max: usize) -> Self {
        self.max_blocks = max;
        self
    }

    /// Loads up to `concurrency` pages of a database at once (2 by default,
    /// at most 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    async fn query(&self, cursor: Option<String>) -> Result<(Vec<Value>, Option<String>)> {
        let mut body = json!({"page_size": PAGE_SIZE});
        if let Some(cursor) = cursor {
            body["start_cursor"] = Value::String(cursor);
        }
        let listing: Listing =
            self.http.post_json(&format!("/databases/{}/query", self.id), &body).await?;
        let next = listing.next();
        Ok((listing.results, next))
    }

    async fn children(&self, block_id: &str) -> Result<VecDeque<Value>> {
        let id = notion_id(block_id)?;
        let mut blocks = VecDeque::new();
        let mut cursor: Option<String> = None;
        loop {
            let size = PAGE_SIZE.to_string();
            let mut pairs = vec![("page_size", size.as_str())];
            if let Some(cursor) = &cursor {
                pairs.push(("start_cursor", cursor));
            }
            let path = format!("/blocks/{id}/children?{}", query_string(&pairs));
            let listing: Listing = self.http.get_json(&path).await?;
            let next = listing.next();
            blocks.extend(listing.results);
            if blocks.len() > self.max_blocks {
                break;
            }
            match next {
                Some(next) if Some(&next) != cursor.as_ref() => cursor = Some(next),
                Some(_) => return Err(Error::Parse("Notion repeated a page cursor".into())),
                None => break,
            }
        }
        Ok(blocks)
    }

    /// The text of the page `id` and whether it was cut short.
    async fn page_text(&self, id: &str) -> Result<(String, bool)> {
        let mut lines: Vec<String> = Vec::new();
        let mut truncated = false;
        let mut count = 0usize;
        let first =
            Frame { blocks: self.children(id).await?, depth: 0, number: 1, table_rows: None };
        let mut stack = vec![first];
        while let Some(frame) = stack.last_mut() {
            let Some(block) = frame.blocks.pop_front() else {
                stack.pop();
                continue;
            };
            count += 1;
            if count > self.max_blocks {
                truncated = true;
                break;
            }
            let depth = frame.depth;
            let kind = block.get("type").and_then(Value::as_str).unwrap_or_default();
            if kind == "numbered_list_item" {
                lines.extend(render_block(&block, depth, frame.number));
                frame.number += 1;
            } else if kind == "table_row" {
                let row = frame.table_rows.unwrap_or(0);
                lines.extend(render_block(&block, depth, 0));
                if row == 0
                    && let Some(cells) = block.pointer("/table_row/cells").and_then(Value::as_array)
                {
                    let separator = vec!["---"; cells.len()].join(" | ");
                    lines.push(format!("{}| {separator} |", "  ".repeat(depth)));
                }
                frame.table_rows = Some(row + 1);
            } else {
                frame.number = 1;
                lines.extend(render_block(&block, depth, 0));
            }
            let has_children = block.get("has_children").and_then(Value::as_bool) == Some(true);
            if has_children && !matches!(kind, "child_page" | "child_database") {
                if depth + 1 > self.max_depth {
                    truncated = true;
                    continue;
                }
                let block_id = block.get("id").and_then(Value::as_str).unwrap_or_default();
                let children = self.children(block_id).await?;
                // Children of a table are its rows, written one level up.
                let (depth, table_rows) =
                    if kind == "table" { (depth, Some(0)) } else { (depth + 1, None) };
                stack.push(Frame { blocks: children, depth, number: 1, table_rows });
            }
        }
        Ok((lines.join("\n"), truncated))
    }

    async fn load_page(&self, page: Value) -> Result<Document> {
        let id = page.get("id").and_then(Value::as_str).unwrap_or_default().to_owned();
        let (text, truncated) = self.page_text(&id).await?;
        let mut metadata = Map::new();
        let mut title = None;
        if let Some(properties) = page.get("properties").and_then(Value::as_object) {
            for (name, property) in properties {
                if property.get("type").and_then(Value::as_str) == Some("title") {
                    title = property.get("title").map(plain_text);
                }
                if let Some(value) = property_value(property) {
                    metadata.insert(name.clone(), value);
                }
            }
        }
        let url = page.get("url").and_then(Value::as_str).map(str::to_owned);
        metadata.insert("id".into(), Value::String(id.clone()));
        if let Some(url) = &url {
            metadata.insert("url".into(), Value::String(url.clone()));
            metadata.insert("source".into(), Value::String(url.clone()));
        }
        if let Some(title) = title {
            metadata.insert("title".into(), Value::String(title));
        }
        for name in ["created_time", "last_edited_time"] {
            if let Some(value) = page.get(name).filter(|v| v.is_string()) {
                metadata.insert(name.into(), value.clone());
            }
        }
        if truncated {
            metadata.insert("truncated".into(), Value::Bool(true));
        }
        let mut document = Document::new(text).with_id(id);
        document.metadata = metadata;
        Ok(document)
    }
}

/// The plain text of a rich-text array.
fn plain_text(rich: &Value) -> String {
    rich.as_array()
        .map(|parts| {
            parts.iter().filter_map(|p| p.get("plain_text").and_then(Value::as_str)).collect()
        })
        .unwrap_or_default()
}

/// A rich-text array as Markdown-like text.
fn rich_text(rich: Option<&Value>) -> String {
    let Some(parts) = rich.and_then(Value::as_array) else { return String::new() };
    let mut out = String::new();
    for part in parts {
        let text = part.get("plain_text").and_then(Value::as_str).unwrap_or_default();
        if text.is_empty() {
            continue;
        }
        let flag = |name: &str| {
            part.pointer(&format!("/annotations/{name}")).and_then(Value::as_bool) == Some(true)
        };
        let mut text = text.to_owned();
        if flag("code") {
            text = format!("`{text}`");
        }
        if flag("bold") {
            text = format!("**{text}**");
        }
        if flag("italic") {
            text = format!("_{text}_");
        }
        if flag("strikethrough") {
            text = format!("~~{text}~~");
        }
        if let Some(href) = part.get("href").and_then(Value::as_str) {
            text = format!("[{text}]({href})");
        }
        out.push_str(&text);
    }
    out
}

/// The lines of one block, indented by `depth`. `number` is the number of a
/// numbered list item.
fn render_block(block: &Value, depth: usize, number: usize) -> Vec<String> {
    let kind = block.get("type").and_then(Value::as_str).unwrap_or_default();
    let data = block.get(kind).unwrap_or(&Value::Null);
    let text = || rich_text(data.get("rich_text"));
    let caption = || rich_text(data.get("caption"));
    let file_url = || {
        data.pointer("/file/url")
            .or_else(|| data.pointer("/external/url"))
            .or_else(|| data.get("url"))
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let line = match kind {
        "paragraph" => text(),
        "heading_1" => format!("# {}", text()),
        "heading_2" => format!("## {}", text()),
        "heading_3" => format!("### {}", text()),
        "bulleted_list_item" | "toggle" => format!("- {}", text()),
        "numbered_list_item" => format!("{number}. {}", text()),
        "to_do" => {
            let checked = data.get("checked").and_then(Value::as_bool) == Some(true);
            format!("- [{}] {}", if checked { "x" } else { " " }, text())
        }
        "quote" => format!("> {}", text()),
        "callout" => {
            let icon = data.pointer("/icon/emoji").and_then(Value::as_str).unwrap_or_default();
            format!("> {icon} {}", text()).replace(">  ", "> ")
        }
        "code" => {
            let language = data.get("language").and_then(Value::as_str).unwrap_or_default();
            let code: String = plain_text(data.get("rich_text").unwrap_or(&Value::Null));
            format!("```{language}\n{code}\n```")
        }
        "equation" => {
            format!("$${}$$", data.get("expression").and_then(Value::as_str).unwrap_or_default())
        }
        "divider" => "---".to_owned(),
        "child_page" | "child_database" => {
            let title = data.get("title").and_then(Value::as_str).unwrap_or_default();
            format!("[{}: {title}]", kind.replace('_', " "))
        }
        "image" | "video" | "file" | "pdf" | "audio" => {
            let label = match caption() {
                caption if caption.is_empty() => kind.to_owned(),
                caption => caption,
            };
            format!("[{label}]({})", file_url())
        }
        "bookmark" | "embed" | "link_preview" => {
            let url = file_url();
            let label = match caption() {
                caption if caption.is_empty() => url.clone(),
                caption => caption,
            };
            format!("[{label}]({url})")
        }
        "table_row" => {
            let cells: Vec<String> = data
                .get("cells")
                .and_then(Value::as_array)
                .map(|cells| cells.iter().map(|cell| rich_text(Some(cell))).collect())
                .unwrap_or_default();
            format!("| {} |", cells.join(" | "))
        }
        _ => String::new(),
    };
    if line.is_empty() {
        return Vec::new();
    }
    let indent = "  ".repeat(depth);
    line.lines().map(|l| format!("{indent}{l}")).collect()
}

/// A page property as a metadata value.
fn property_value(property: &Value) -> Option<Value> {
    let kind = property.get("type").and_then(Value::as_str)?;
    let data = property.get(kind)?;
    let name = |v: &Value| v.get("name").and_then(Value::as_str).map(|s| Value::String(s.into()));
    Some(match kind {
        "title" | "rich_text" => Value::String(plain_text(data)),
        "number" | "checkbox" | "url" | "email" | "phone_number" | "created_time"
        | "last_edited_time" => data.clone(),
        "select" | "status" => name(data).unwrap_or(Value::Null),
        "multi_select" | "people" => {
            Value::Array(data.as_array()?.iter().filter_map(name).collect())
        }
        "created_by" | "last_edited_by" => name(data).unwrap_or(Value::Null),
        "date" => data.get("start").cloned().unwrap_or(Value::Null),
        "relation" => {
            Value::Array(data.as_array()?.iter().filter_map(|r| r.get("id").cloned()).collect())
        }
        "formula" => {
            let inner = data.get("type").and_then(Value::as_str)?;
            match data.get(inner)? {
                Value::Object(date) => date.get("start").cloned().unwrap_or(Value::Null),
                value => value.clone(),
            }
        }
        "unique_id" => {
            let number = data.get("number")?;
            match data.get("prefix").and_then(Value::as_str) {
                Some(prefix) => Value::String(format!("{prefix}-{number}")),
                None => number.clone(),
            }
        }
        _ => return None,
    })
}

#[async_trait]
impl BaseLoader for NotionApiLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        match self.target {
            NotionTarget::Page => {
                let page = async move {
                    let page: Value = self.http.get_json(&format!("/pages/{}", self.id)).await?;
                    self.load_page(page).await
                };
                finish(stream::once(page), self.max_documents)
            }
            NotionTarget::Database => {
                let pages = paginate(move |cursor| self.query(cursor)).take(self.max_documents);
                let documents = pages
                    .map(move |page| async move {
                        match page {
                            Ok(page) => self.load_page(page).await,
                            Err(error) => Err(error),
                        }
                    })
                    .buffered(self.concurrency);
                finish(documents, self.max_documents)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn checks_ids() {
        let dashed = "01234567-89ab-cdef-0123-456789abcdef";
        assert_eq!(notion_id("0123456789ABCDEF0123456789abcdef").unwrap(), dashed);
        assert_eq!(notion_id(dashed).unwrap(), dashed);
        for bad in [
            "",
            "../0123456789abcdef0123456789abcd",
            "0123456789abcdef0123456789abcdeg",
            "0123-456789abcdef0123456789abcdef",
            "0123456789abcdef0123456789abcdef/..",
            "0123456789abcdef",
        ] {
            assert!(notion_id(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn renders_blocks_and_properties() {
        let rich = json!([
            {"plain_text": "bold", "annotations": {"bold": true}},
            {"plain_text": " and "},
            {"plain_text": "link", "href": "https://x.test"}
        ]);
        assert_eq!(rich_text(Some(&rich)), "**bold** and [link](https://x.test)");
        let todo = json!({"type": "to_do", "to_do": {"checked": true, "rich_text": [{"plain_text": "done"}]}});
        assert_eq!(render_block(&todo, 1, 0), ["  - [x] done"]);
        let code = json!({"type": "code", "code": {"language": "rust", "rich_text": [{"plain_text": "fn a() {}"}]}});
        assert_eq!(render_block(&code, 0, 0), ["```rust", "fn a() {}", "```"]);
        let select =
            json!({"type": "multi_select", "multi_select": [{"name": "a"}, {"name": "b"}]});
        assert_eq!(property_value(&select).unwrap(), json!(["a", "b"]));
        let formula = json!({"type": "formula", "formula": {"type": "number", "number": 3}});
        assert_eq!(property_value(&formula).unwrap(), json!(3));
        assert!(property_value(&json!({"type": "rollup", "rollup": {}})).is_none());
    }
}
