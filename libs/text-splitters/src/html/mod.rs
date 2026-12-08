//! HTML splitters (feature `html`).
//!
//! Ports of Python's `HTMLHeaderTextSplitter`, `HTMLSectionSplitter` and
//! `HTMLSemanticPreservingSplitter`. HTML is parsed into a tree shaped like
//! BeautifulSoup's `html.parser` tree (see [`dom`]), so text extraction and
//! nesting follow the Python implementation.

mod dom;
mod semantic_preserving;

use std::path::Path;

use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};

use crate::base::TextSplitter;
use crate::py_str;
use crate::recursive::RecursiveCharacterTextSplitter;
use dom::{Dom, Kind, NodeId, ROOT};

pub use semantic_preserving::{CustomHandler, HtmlSemanticPreservingSplitter};

/// A read-only view of an element, passed to custom handlers.
#[derive(Clone, Copy)]
pub struct HtmlElement<'a> {
    dom: &'a Dom,
    id: NodeId,
}

impl<'a> HtmlElement<'a> {
    /// The lowercase tag name.
    pub fn name(&self) -> &'a str {
        self.dom.name(self.id).unwrap_or_default()
    }

    /// An attribute value (`tag.get(name)`).
    pub fn attr(&self, name: &str) -> Option<&'a str> {
        self.dom.attr(self.id, name)
    }

    /// All attributes in source order.
    pub fn attrs(&self) -> impl Iterator<Item = (&'a str, &'a str)> {
        self.dom.attrs(self.id).iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    /// The element's text (`tag.get_text()`).
    pub fn text(&self) -> String {
        self.dom.text(self.id, false)
    }
}

impl std::fmt::Debug for HtmlElement<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HtmlElement").field("name", &self.name()).finish_non_exhaustive()
    }
}

/// Splits HTML at header elements and records the enclosing headers of each
/// piece of text as metadata.
///
/// Every header yields its own document. Other elements' own text (not their
/// children's) is aggregated per header section, joined with `"  \n"`, unless
/// [`with_return_each_element`](Self::with_return_each_element) is set.
#[derive(Debug, Clone)]
pub struct HtmlHeaderTextSplitter {
    headers_to_split_on: Vec<(String, String)>,
    return_each_element: bool,
}

impl HtmlHeaderTextSplitter {
    /// Creates a splitter for `(tag, metadata key)` pairs such as
    /// `("h1", "Header 1")`. Tags must be `h` followed by a level number.
    pub fn new<S: Into<String>, N: Into<String>>(
        headers_to_split_on: impl IntoIterator<Item = (S, N)>,
    ) -> Result<Self> {
        let mut headers = Vec::new();
        for (tag, name) in headers_to_split_on {
            let (tag, name): (String, String) = (tag.into(), name.into());
            let level = header_level(&tag).ok_or_else(|| {
                Error::InvalidInput(format!("invalid literal for int() with base 10: {tag:?}"))
            })?;
            headers.push((level, tag, name));
        }
        headers.sort_by_key(|(level, _, _)| *level);
        Ok(Self {
            headers_to_split_on: headers.into_iter().map(|(_, t, n)| (t, n)).collect(),
            return_each_element: false,
        })
    }

    /// Returns every element's text as its own document.
    #[must_use]
    pub fn with_return_each_element(mut self, return_each_element: bool) -> Self {
        self.return_each_element = return_each_element;
        self
    }

    fn header_name(&self, tag: &str) -> Option<&str> {
        // `dict(...)`: the last pair for a tag wins.
        self.headers_to_split_on.iter().rev().find(|(t, _)| t == tag).map(|(_, n)| n.as_str())
    }

    /// Reads an HTML file (UTF-8) and splits it.
    pub fn split_text_from_file(&self, path: impl AsRef<Path>) -> Result<Vec<Document>> {
        let html = std::fs::read_to_string(path.as_ref())
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.as_ref().display())))?;
        Ok(self.split_text(&html))
    }

    /// Splits HTML into documents.
    pub fn split_text(&self, text: &str) -> Vec<Document> {
        let dom = Dom::parse(text);
        let start = dom.find(ROOT, "body").unwrap_or(ROOT);
        // Header metadata key -> (text, level, DOM depth), in insertion order.
        let mut active: Vec<(String, String, usize, usize)> = Vec::new();
        let mut chunk: Vec<String> = Vec::new();
        let mut out = Vec::new();
        let metadata = |active: &[(String, String, usize, usize)]| -> Map<String, Value> {
            active.iter().map(|(k, v, _, _)| (k.clone(), Value::String(v.clone()))).collect()
        };
        let finalize = |chunk: &mut Vec<String>, active: &[(String, String, usize, usize)]| {
            if chunk.is_empty() {
                return None;
            }
            let text = chunk
                .iter()
                .filter(|line| !py_str::strip(line).is_empty())
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join("  \n");
            chunk.clear();
            if py_str::strip(&text).is_empty() {
                return None;
            }
            Some(document(text, metadata(active)))
        };

        let mut stack = vec![start];
        while let Some(node) = stack.pop() {
            stack.extend(dom.children(node).iter().rev().filter(|&&c| dom.is_element(c)));
            let Some(tag) = dom.name(node) else { continue };
            let node_text = dom
                .direct_strings(node)
                .into_iter()
                .map(py_str::strip)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            if node_text.is_empty() {
                continue;
            }
            let depth = dom.depth(node);
            if let Some(name) = self.header_name(tag) {
                if !self.return_each_element
                    && let Some(doc) = finalize(&mut chunk, &active)
                {
                    out.push(doc);
                }
                let level = header_level(tag).unwrap_or(9999);
                active.retain(|(_, _, l, _)| *l < level);
                let entry = (name.to_owned(), node_text.clone(), level, depth);
                match active.iter_mut().find(|(k, _, _, _)| k == name) {
                    Some(slot) => *slot = entry,
                    None => active.push(entry),
                }
                out.push(document(node_text, metadata(&active)));
            } else {
                active.retain(|(_, _, _, d)| depth >= *d);
                if self.return_each_element {
                    out.push(document(node_text, metadata(&active)));
                } else {
                    chunk.push(node_text);
                }
            }
        }
        if !self.return_each_element
            && let Some(doc) = finalize(&mut chunk, &active)
        {
            out.push(doc);
        }
        out
    }
}

/// `int(tag[1:])`.
fn header_level(tag: &str) -> Option<usize> {
    let mut chars = tag.chars();
    chars.next()?;
    py_str::strip(chars.as_str()).parse().ok()
}

fn document(text: String, metadata: Map<String, Value>) -> Document {
    let mut document = Document::new(text);
    document.metadata = metadata;
    document
}

/// Splits HTML into sections at the configured headers, treating any element
/// styled with a `font-size` above 20px as an `h1`.
///
/// [`split_documents`](Self::split_documents) further splits the sections with
/// a [`RecursiveCharacterTextSplitter`] (Python's defaults unless replaced).
#[derive(Debug, Clone)]
pub struct HtmlSectionSplitter {
    headers_to_split_on: Vec<(String, String)>,
    text_splitter: RecursiveCharacterTextSplitter,
}

/// One section found by [`HtmlSectionSplitter::split_html_by_headers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HtmlSection {
    /// The header text; `#TITLE#` for the text before the first header.
    pub header: String,
    /// The section's strings joined with spaces.
    pub content: String,
    /// The header's tag; `h1` for the first section.
    pub tag_name: String,
}

impl HtmlSectionSplitter {
    /// Creates a splitter for `(tag, metadata key)` pairs such as
    /// `("h1", "Header 1")`.
    pub fn new<S: Into<String>, N: Into<String>>(
        headers_to_split_on: impl IntoIterator<Item = (S, N)>,
    ) -> Self {
        let mut headers: Vec<(String, String)> = Vec::new();
        for (tag, name) in headers_to_split_on {
            let (tag, name) = (tag.into(), name.into());
            match headers.iter_mut().find(|(t, _)| *t == tag) {
                Some(entry) => entry.1 = name,
                None => headers.push((tag, name)),
            }
        }
        Self {
            headers_to_split_on: headers,
            text_splitter: RecursiveCharacterTextSplitter::default(),
        }
    }

    /// Replaces the splitter used by [`split_documents`](Self::split_documents).
    #[must_use]
    pub fn with_text_splitter(mut self, text_splitter: RecursiveCharacterTextSplitter) -> Self {
        self.text_splitter = text_splitter;
        self
    }

    /// Splits HTML into one document per section, with the header under its
    /// metadata key. The text before the first header is reported under the
    /// `h1` key as `#TITLE#`; this fails if `h1` is not configured, as in
    /// Python.
    pub fn split_text(&self, text: &str) -> Result<Vec<Document>> {
        let html = convert_possible_tags_to_header(Dom::parse(text));
        split_html_by_headers(&html, &self.headers_to_split_on)
            .into_iter()
            .map(|section| {
                let key = self
                    .headers_to_split_on
                    .iter()
                    .find(|(t, _)| *t == section.tag_name)
                    .map(|(_, n)| n.clone())
                    .ok_or_else(|| {
                        Error::InvalidInput(format!("KeyError: {:?}", section.tag_name))
                    })?;
                let mut metadata = Map::new();
                metadata.insert(key, Value::String(section.header));
                Ok(document(section.content, metadata))
            })
            .collect()
    }

    /// Splits HTML into sections without building documents.
    pub fn split_html_by_headers(&self, html: &str) -> Vec<HtmlSection> {
        split_html_by_headers(&Dom::parse(html), &self.headers_to_split_on)
    }

    /// Splits each text and merges the matching metadata into its sections. A
    /// `#TITLE#` header is replaced with the metadata's `Title`, which must
    /// then exist.
    pub fn create_documents(
        &self,
        texts: &[String],
        metadatas: Option<&[Map<String, Value>]>,
    ) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let base = metadatas.and_then(|m| m.get(i)).cloned().unwrap_or_default();
            for chunk in self.split_text(text)? {
                let mut metadata = base.clone();
                for (key, value) in chunk.metadata {
                    let value = if value == "#TITLE#" {
                        base.get("Title")
                            .cloned()
                            .ok_or_else(|| Error::InvalidInput("KeyError: 'Title'".into()))?
                    } else {
                        value
                    };
                    metadata.insert(key, value);
                }
                documents.push(document(chunk.page_content, metadata));
            }
        }
        Ok(documents)
    }

    /// Splits documents into sections, then splits the sections with the text
    /// splitter.
    pub fn split_documents(&self, documents: &[Document]) -> Result<Vec<Document>> {
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let metadatas: Vec<Map<String, Value>> =
            documents.iter().map(|d| d.metadata.clone()).collect();
        let sections = self.create_documents(&texts, Some(&metadatas))?;
        self.text_splitter.split_documents(&sections)
    }
}

/// The XSLT step of the Python splitter: an element whose `style` contains
/// `font-size` with a value above 20 (`font-size:` ... `px`) becomes an `h1`.
fn convert_possible_tags_to_header(mut dom: Dom) -> Dom {
    for node in dom.descendants(ROOT) {
        let Some(style) = dom.attr(node, "style") else { continue };
        if !style.contains("font-size") {
            continue;
        }
        let size = style
            .split_once("font-size:")
            .and_then(|(_, after)| after.split_once("px"))
            .map_or("", |(before, _)| before);
        if xpath_number(size).is_some_and(|n| n > 20.0) {
            dom.rename(node, "h1");
        }
    }
    dom
}

/// XPath `number()` on a string: optional whitespace, an optional minus sign,
/// digits with an optional decimal point; anything else is `NaN` (`None`).
fn xpath_number(s: &str) -> Option<f64> {
    let s = s.trim_matches(|c| matches!(c, ' ' | '\t' | '\n' | '\r'));
    let digits = s.strip_prefix('-').unwrap_or(s);
    let valid = !digits.is_empty()
        && digits != "."
        && digits.chars().all(|c| c.is_ascii_digit() || c == '.')
        && digits.matches('.').count() <= 1;
    if valid { s.parse().ok() } else { None }
}

fn split_html_by_headers(dom: &Dom, headers_to_split_on: &[(String, String)]) -> Vec<HtmlSection> {
    let mut names: Vec<&str> = vec!["body"];
    names.extend(headers_to_split_on.iter().map(|(t, _)| t.as_str()));
    let mut headers = dom.find_all(ROOT, Some(&names), true);
    // lxml always produces a <body>; without one the text starts at the top.
    let pseudo_body = !headers.first().is_some_and(|&h| dom.name(h) == Some("body"));
    if pseudo_body {
        headers.insert(0, ROOT);
    }
    let order = dom.descendants(ROOT);
    let position = |id: NodeId| order.iter().position(|&n| n == id);
    let skipped: Vec<NodeId> = if pseudo_body {
        dom.find_all(ROOT, Some(&["head", "title"]), true)
            .into_iter()
            .flat_map(|h| dom.descendants(h))
            .collect()
    } else {
        Vec::new()
    };

    let mut sections = Vec::new();
    for (i, &header) in headers.iter().enumerate() {
        let (current_header, tag_name) = if i == 0 {
            ("#TITLE#".to_owned(), "h1".to_owned())
        } else {
            (
                py_str::strip(&dom.text(header, false)).to_owned(),
                dom.name(header).unwrap_or_default().to_owned(),
            )
        };
        let start =
            if header == ROOT { 0 } else { position(header).map_or(order.len(), |p| p + 1) };
        let end = headers.get(i + 1).and_then(|&next| position(next)).unwrap_or(order.len());
        let parts: Vec<&str> = order[start.min(end)..end]
            .iter()
            .filter(|n| !skipped.contains(n))
            .filter(|&&n| !(pseudo_body && matches!(dom.kind(n), Kind::Doctype(_))))
            .filter_map(|&n| dom.string(n))
            .collect();
        let content = py_str::strip(&parts.join(" ")).to_owned();
        if !content.is_empty() {
            sections.push(HtmlSection { header: current_header, content, tag_name });
        }
    }
    sections
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xpath_numbers() {
        assert_eq!(xpath_number(" 22"), Some(22.0));
        assert_eq!(xpath_number("-3.5 "), Some(-3.5));
        assert_eq!(xpath_number("1e3"), None);
        assert_eq!(xpath_number(""), None);
        assert_eq!(xpath_number("+2"), None);
    }
}
