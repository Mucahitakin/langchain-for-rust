//! Papers from arXiv, like `ArxivRetriever` of LangChain JS.

use std::fmt;

use async_trait::async_trait;
use langchain_core::retrievers::Retriever;
use langchain_core::{Document, Error, Result};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const PROVIDER: &str = "arxiv";
const ENDPOINT: &str = "https://export.arxiv.org";
/// Most results arXiv returns for one request.
const MAX_RESULTS: usize = 2000;
/// Longest query sent, in characters; longer ones are cut, as in LangChain
/// Python.
const MAX_QUERY_CHARS: usize = 300;

/// Searches arXiv through its Atom API (`/api/query`) and returns one
/// document per paper: the abstract as content, with metadata `entry_id`,
/// `title`, `authors` (a list), `published`, `updated`, `links` (each with
/// `href`, and `rel`, `title` and `type` where given), `pdf_url`,
/// `primary_category`, `categories`, and `doi`, `journal_ref` and `comment`
/// where the paper has them. Whitespace in titles and abstracts is
/// collapsed. Full texts (PDFs) are not downloaded.
///
/// A query of arXiv ids (such as `2101.00001` or `hep-th/9901001v2`,
/// separated by spaces or commas) fetches those papers. A query containing
/// `:` is passed on as arXiv search syntax (`ti:attention AND au:vaswani`);
/// any other query searches all fields. arXiv asks clients to wait three
/// seconds between requests; this retriever does not enforce it.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::retrievers::ArxivRetriever;
/// use langchain_core::Retriever;
///
/// let retriever = ArxivRetriever::new()?.with_max_results(5);
/// let papers = retriever.retrieve("retrieval augmented generation").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ArxivRetriever {
    http: HttpClient,
    max_results: usize,
}

impl fmt::Debug for ArxivRetriever {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArxivRetriever").field("max_results", &self.max_results).finish()
    }
}

impl ArxivRetriever {
    /// Returns up to 10 papers from `export.arxiv.org`.
    pub fn new() -> Result<Self> {
        Self::with_config(HttpConfig::new(ENDPOINT))
    }

    /// Uses another endpoint or limits; `config.base_url` is the host,
    /// without `/api/query`.
    pub fn with_config(config: HttpConfig) -> Result<Self> {
        Ok(Self { http: HttpClient::new(PROVIDER, config)?, max_results: 10 })
    }

    /// Returns at most `max_results` papers (1 to 2000), like
    /// `maxSearchResults` in LangChain JS.
    #[must_use]
    pub fn with_max_results(mut self, max_results: usize) -> Self {
        self.max_results = max_results.clamp(1, MAX_RESULTS);
        self
    }

    /// The path and query string of the request for `query`.
    fn path(&self, query: &str) -> Result<String> {
        let query: String = query.trim().chars().take(MAX_QUERY_CHARS).collect();
        if query.is_empty() {
            return Err(Error::InvalidInput("the arXiv query is empty".into()));
        }
        let ids: Vec<&str> = query
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.is_empty())
            .collect();
        let search = if ids.iter().all(|id| is_arxiv_id(id)) {
            format!("id_list={}", percent_encode(&ids.join(",")))
        } else if query.contains(':') {
            format!("search_query={}", percent_encode(&query))
        } else {
            format!("search_query={}", percent_encode(&format!("all:{query}")))
        };
        Ok(format!("/api/query?{search}&start=0&max_results={}", self.max_results))
    }
}

/// New-style ids (`2101.00001`, `0704.0001v2`) and old-style ids
/// (`hep-th/9901001`, `math.GT/0309136v1`).
fn is_arxiv_id(text: &str) -> bool {
    let base = match text.rsplit_once('v') {
        Some((base, version))
            if !version.is_empty() && version.bytes().all(|b| b.is_ascii_digit()) =>
        {
            base
        }
        _ => text,
    };
    if let Some((left, right)) = base.split_once('.')
        && !base.contains('/')
    {
        return left.len() == 4
            && left.bytes().all(|b| b.is_ascii_digit())
            && (4..=5).contains(&right.len())
            && right.bytes().all(|b| b.is_ascii_digit());
    }
    if let Some((archive, number)) = base.split_once('/') {
        return !archive.is_empty()
            && archive.bytes().all(|b| b.is_ascii_alphabetic() || b == b'-' || b == b'.')
            && number.len() == 7
            && number.bytes().all(|b| b.is_ascii_digit());
    }
    false
}

/// Percent-encodes everything but ASCII letters, digits and `-._~`.
fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

#[derive(Deserialize)]
struct Feed {
    #[serde(rename = "entry", default)]
    entries: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    #[serde(default)]
    id: String,
    #[serde(default)]
    updated: Option<String>,
    #[serde(default)]
    published: Option<String>,
    #[serde(default)]
    title: String,
    #[serde(default)]
    summary: String,
    #[serde(rename = "author", default)]
    authors: Vec<Author>,
    #[serde(rename = "link", default)]
    links: Vec<Link>,
    #[serde(rename = "category", default)]
    categories: Vec<Category>,
    #[serde(rename = "arxiv:primary_category", alias = "primary_category", default)]
    primary_category: Option<Category>,
    #[serde(rename = "arxiv:doi", alias = "doi", default)]
    doi: Option<String>,
    #[serde(rename = "arxiv:journal_ref", alias = "journal_ref", default)]
    journal_ref: Option<String>,
    #[serde(rename = "arxiv:comment", alias = "comment", default)]
    comment: Option<String>,
}

#[derive(Deserialize)]
struct Author {
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct Link {
    #[serde(rename = "@href", default)]
    href: String,
    #[serde(rename = "@rel", default)]
    rel: Option<String>,
    #[serde(rename = "@title", default)]
    title: Option<String>,
    #[serde(rename = "@type", default)]
    kind: Option<String>,
}

#[derive(Deserialize)]
struct Category {
    #[serde(rename = "@term", default)]
    term: String,
}

fn squash(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Documents from an Atom feed of the arXiv API.
fn parse_feed(xml: &str) -> Result<Vec<Document>> {
    let feed: Feed = quick_xml::de::from_str(xml)
        .map_err(|e| Error::Parse(format!("unexpected arXiv response: {e}")))?;
    let mut documents = Vec::with_capacity(feed.entries.len());
    for entry in feed.entries {
        if entry.id.contains("/api/errors") {
            return Err(Error::Provider {
                provider: PROVIDER.into(),
                status: None,
                message: squash(&entry.summary),
                retryable: false,
                retry_after: None,
            });
        }
        documents.push(entry_document(entry));
    }
    Ok(documents)
}

fn entry_document(entry: Entry) -> Document {
    let mut metadata = Map::new();
    let mut put = |key: &str, value: Value| {
        metadata.insert(key.to_owned(), value);
    };
    put("entry_id", json!(entry.id.trim()));
    put("title", json!(squash(&entry.title)));
    let authors: Vec<String> = entry.authors.iter().map(|a| squash(&a.name)).collect();
    put("authors", json!(authors));
    if let Some(published) = &entry.published {
        put("published", json!(published.trim()));
    }
    if let Some(updated) = &entry.updated {
        put("updated", json!(updated.trim()));
    }
    let links: Vec<Value> = entry
        .links
        .iter()
        .map(|link| {
            let mut value = Map::new();
            value.insert("href".into(), json!(link.href));
            for (key, field) in [("rel", &link.rel), ("title", &link.title), ("type", &link.kind)] {
                if let Some(field) = field {
                    value.insert(key.into(), json!(field));
                }
            }
            Value::Object(value)
        })
        .collect();
    let pdf = entry.links.iter().find(|link| {
        link.title.as_deref() == Some("pdf") || link.kind.as_deref() == Some("application/pdf")
    });
    if let Some(pdf) = pdf {
        put("pdf_url", json!(pdf.href));
    }
    put("links", Value::Array(links));
    if let Some(primary) = &entry.primary_category {
        put("primary_category", json!(primary.term));
    }
    let categories: Vec<&str> = entry.categories.iter().map(|c| c.term.as_str()).collect();
    put("categories", json!(categories));
    for (key, field) in
        [("doi", &entry.doi), ("journal_ref", &entry.journal_ref), ("comment", &entry.comment)]
    {
        if let Some(field) = field {
            put(key, json!(squash(field)));
        }
    }
    let id = entry.id.trim().to_owned();
    let mut document = Document::new(squash(&entry.summary));
    document.metadata = metadata;
    if !id.is_empty() {
        document.id = Some(id);
    }
    document
}

#[async_trait]
impl Retriever for ArxivRetriever {
    async fn retrieve(&self, query: &str) -> Result<Vec<Document>> {
        let bytes = self.http.get_bytes(&self.path(query)?).await?;
        let xml = std::str::from_utf8(&bytes)
            .map_err(|_| Error::Parse("the arXiv response is not UTF-8".into()))?;
        let mut documents = parse_feed(xml)?;
        documents.truncate(self.max_results);
        Ok(documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    const FEED: &str = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <id>https://arxiv.org/api/x</id>
  <title>arXiv Query</title>
  <updated>2024-01-01T00:00:00Z</updated>
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/2101.00001v1</id>
    <updated>2021-01-02T00:00:00Z</updated>
    <published>2021-01-01T00:00:00Z</published>
    <title>Attention &amp; Retrieval:
      a Study</title>
    <summary>  We study
      retrieval &lt;fast&gt;.
    </summary>
    <author><name>Ada Lovelace</name><arxiv:affiliation>Analytical</arxiv:affiliation></author>
    <author><name>Alan Turing</name></author>
    <arxiv:doi>10.1000/xyz</arxiv:doi>
    <link title="doi" href="http://dx.doi.org/10.1000/xyz" rel="related"/>
    <arxiv:comment>12 pages</arxiv:comment>
    <link href="http://arxiv.org/abs/2101.00001v1" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/2101.00001v1" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.IR" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v2</id>
    <published>1999-01-01T00:00:00Z</published>
    <title>Old</title>
    <summary>Strings.</summary>
    <author><name>Someone</name></author>
    <link href="http://arxiv.org/abs/hep-th/9901001v2" rel="alternate" type="text/html"/>
    <category term="hep-th" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
</feed>"#;

    #[test]
    fn parses_entries_into_documents() {
        let documents = parse_feed(FEED).unwrap();
        assert_eq!(documents.len(), 2);
        let first = &documents[0];
        assert_eq!(first.page_content, "We study retrieval <fast>.");
        assert_eq!(first.id.as_deref(), Some("http://arxiv.org/abs/2101.00001v1"));
        let m = &first.metadata;
        assert_eq!(m["title"], "Attention & Retrieval: a Study");
        assert_eq!(m["authors"], json!(["Ada Lovelace", "Alan Turing"]));
        assert_eq!(m["published"], "2021-01-01T00:00:00Z");
        assert_eq!(m["updated"], "2021-01-02T00:00:00Z");
        assert_eq!(m["pdf_url"], "http://arxiv.org/pdf/2101.00001v1");
        assert_eq!(m["links"].as_array().unwrap().len(), 3);
        assert_eq!(m["links"][1]["type"], "text/html");
        assert_eq!(m["primary_category"], "cs.CL");
        assert_eq!(m["categories"], json!(["cs.CL", "cs.IR"]));
        assert_eq!(m["doi"], "10.1000/xyz");
        assert_eq!(m["comment"], "12 pages");
        let second = &documents[1].metadata;
        assert!(second.get("pdf_url").is_none() && second.get("doi").is_none());
        assert_eq!(second["categories"], json!(["hep-th"]));
    }

    #[test]
    fn reports_errors_and_empty_feeds() {
        let error = r#"<feed xmlns="http://www.w3.org/2005/Atom"><entry>
            <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>
            <title>Error</title><summary>incorrect id format for 1234</summary>
            </entry></feed>"#;
        let error = parse_feed(error).unwrap_err().to_string();
        assert!(error.contains("incorrect id format"), "{error}");
        assert!(
            parse_feed(r#"<feed xmlns="http://www.w3.org/2005/Atom"></feed>"#).unwrap().is_empty()
        );
        assert!(parse_feed("not xml <").is_err());
    }

    #[test]
    fn builds_queries() {
        let retriever = ArxivRetriever::new().unwrap().with_max_results(5000);
        assert_eq!(
            retriever.path("2101.00001v2, hep-th/9901001").unwrap(),
            "/api/query?id_list=2101.00001v2%2Chep-th%2F9901001&start=0&max_results=2000"
        );
        assert_eq!(
            retriever.path("ti:attention AND au:vaswani").unwrap(),
            "/api/query?search_query=ti%3Aattention%20AND%20au%3Avaswani&start=0&max_results=2000"
        );
        let retriever = retriever.with_max_results(0);
        assert_eq!(
            retriever.path("rag & co").unwrap(),
            "/api/query?search_query=all%3Arag%20%26%20co&start=0&max_results=1"
        );
        assert!(retriever.path("  ").is_err());
        assert!(retriever.path(&"x".repeat(1000)).unwrap().len() < 400);
        for id in ["2101.00001", "0704.0001v12", "math.GT/0309136v1", "hep-th/9901001"] {
            assert!(is_arxiv_id(id), "{id}");
        }
        for not in ["attention", "2101.1", "v2", "a/b", "2101.00001vx"] {
            assert!(!is_arxiv_id(not), "{not}");
        }
    }
}
