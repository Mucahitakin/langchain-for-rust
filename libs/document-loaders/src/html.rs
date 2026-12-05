//! HTML files.

use ego_tree::iter::Edge;
use langchain_core::Document;
use scraper::{Html, Node};

use crate::{DocumentLoader, Error, Input, Limits, Result};

/// Elements whose contents are never text.
const SKIPPED: &[&str] = &[
    "script", "style", "noscript", "template", "head", "svg", "math", "iframe", "object", "embed",
    "canvas",
];

/// Elements that start a new paragraph.
const PARAGRAPH: &[&str] = &[
    "p",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "table",
    "ul",
    "ol",
    "dl",
    "pre",
    "blockquote",
    "section",
    "article",
    "header",
    "footer",
    "aside",
    "nav",
    "main",
    "figure",
    "form",
    "hr",
];

/// Elements that start a new line.
const LINE: &[&str] = &[
    "br",
    "div",
    "li",
    "tr",
    "dt",
    "dd",
    "caption",
    "figcaption",
    "address",
    "details",
    "summary",
    "fieldset",
    "legend",
    "option",
    "body",
    "html",
];

/// Loads the visible text of an HTML page as one document.
///
/// Scripts, styles and other non-text elements are dropped, whitespace is collapsed and block
/// elements become line breaks. Metadata: `source`, `title` (when the page has a non-empty
/// `<title>`) and `language` (the `lang` attribute of `<html>`, when present).
///
/// The input is decoded as UTF-8 with invalid sequences replaced; `<meta charset>` is not
/// honoured. Parsing never touches the network and only starts after the size check; the tree
/// is walked without recursion. Because the parser slows down quadratically with nesting
/// depth, a quick scan rejects input nested deeper than [`Limits::max_html_depth`] with
/// [`Error::LimitExceeded`] before parsing.
#[derive(Debug, Clone)]
pub struct HtmlLoader {
    input: Input,
    limits: Limits,
}

impl HtmlLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer. A `String` works too.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self { input, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

impl DocumentLoader for HtmlLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let data = self.input.read(self.limits.max_bytes)?;
        let source = self.input.source_name();
        let page = html_to_text(&data, &self.limits, &source)?;
        let mut document = Document::new(page.text).with_metadata("source", source);
        if let Some(title) = page.title {
            document = document.with_metadata("title", title);
        }
        if let Some(language) = page.language {
            document = document.with_metadata("language", language);
        }
        Ok(vec![document])
    }
}

/// The text of an HTML page.
pub(crate) struct HtmlText {
    /// The visible text.
    pub(crate) text: String,
    /// The non-empty `<title>`, whitespace-collapsed.
    pub(crate) title: Option<String>,
    /// The `lang` attribute of the root element.
    pub(crate) language: Option<String>,
}

/// Extracts the visible text of an HTML (or XHTML) page, rejecting nesting deeper than
/// [`Limits::max_html_depth`] before parsing. The size of `data` is the caller's to check.
pub(crate) fn html_to_text(data: &[u8], limits: &Limits, source: &str) -> Result<HtmlText> {
    let depth = estimate_depth(data, limits.max_html_depth);
    if depth > limits.max_html_depth {
        return Err(Error::LimitExceeded(format!(
            "{source} nests HTML elements deeper than {}",
            limits.max_html_depth
        )));
    }
    let html = Html::parse_document(&String::from_utf8_lossy(data));
    Ok(HtmlText {
        text: extract_text(&html),
        title: title(&html),
        language: html.root_element().value().attr("lang").map(|lang| lang.trim().to_owned()),
    })
}

fn title(html: &Html) -> Option<String> {
    let node = html
        .tree
        .nodes()
        .find(|node| matches!(node.value(), Node::Element(element) if element.name() == "title"))?;
    let mut text = String::new();
    for descendant in node.descendants() {
        if let Node::Text(fragment) = descendant.value() {
            text.push_str(fragment);
        }
    }
    let title = text.split_whitespace().collect::<Vec<_>>().join(" ");
    (!title.is_empty()).then_some(title)
}

/// Accumulates text, collapsing whitespace and limiting blank lines to one.
struct TextBuilder {
    out: String,
    pending_space: bool,
    pending_breaks: u8,
}

impl TextBuilder {
    fn push_text(&mut self, text: &str) {
        for c in text.chars() {
            if c.is_whitespace() {
                self.pending_space = true;
                continue;
            }
            if !self.out.is_empty() {
                if self.pending_breaks > 0 {
                    for _ in 0..self.pending_breaks {
                        self.out.push('\n');
                    }
                } else if self.pending_space {
                    self.out.push(' ');
                }
            }
            self.pending_breaks = 0;
            self.pending_space = false;
            self.out.push(c);
        }
    }

    fn push_break(&mut self, breaks: u8) {
        self.pending_breaks = self.pending_breaks.max(breaks);
    }
}

fn extract_text(html: &Html) -> String {
    let mut builder = TextBuilder { out: String::new(), pending_space: false, pending_breaks: 0 };
    let mut skip_depth = 0usize;
    for edge in html.tree.root().traverse() {
        match edge {
            Edge::Open(node) => match node.value() {
                Node::Element(element) => {
                    let name = element.name();
                    if skip_depth > 0 || SKIPPED.contains(&name) {
                        skip_depth += 1;
                    } else {
                        block_break(&mut builder, name);
                    }
                }
                Node::Text(text) if skip_depth == 0 => builder.push_text(text),
                _ => {}
            },
            Edge::Close(node) => {
                if let Node::Element(element) = node.value() {
                    if skip_depth > 0 {
                        skip_depth -= 1;
                    } else {
                        block_break(&mut builder, element.name());
                    }
                }
            }
        }
    }
    builder.out
}

fn block_break(builder: &mut TextBuilder, name: &str) {
    if PARAGRAPH.contains(&name) {
        builder.push_break(2);
    } else if LINE.contains(&name) {
        builder.push_break(1);
    } else if name == "td" || name == "th" {
        builder.pending_space = true;
    }
}

/// Elements that never contain others, or whose end tag is optional and usually implied.
/// Neither adds to the estimated depth.
const NOT_NESTING: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track",
    "wbr", "param", "keygen", "basefont", "bgsound", "frame", "image", "p", "li", "dt", "dd", "tr",
    "td", "th", "option", "optgroup", "thead", "tbody", "tfoot", "colgroup", "caption", "rb", "rt",
    "rp", "rtc", "html", "head", "body",
];

/// Elements whose contents are raw text, so `<` inside them is not a tag.
const RAW_TEXT: &[&str] =
    &["script", "style", "textarea", "title", "xmp", "iframe", "noembed", "noframes", "plaintext"];

fn find(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack
        .get(from..)?
        .windows(needle.len())
        .position(|w| w.eq_ignore_ascii_case(needle))
        .map(|p| p + from)
}

/// Estimates the deepest element nesting with a lexical scan, stopping early above `max`.
/// Over-counts only for unclosed non-void elements, which the parser also keeps open.
fn estimate_depth(data: &[u8], max: usize) -> usize {
    let mut depth = 0usize;
    let mut deepest = 0usize;
    let mut i = 0;
    while let Some(start) = find(data, b"<", i) {
        let rest = &data[start + 1..];
        if rest.starts_with(b"!--") {
            i = find(data, b"-->", start + 4).map_or(data.len(), |end| end + 3);
            continue;
        }
        if rest.starts_with(b"!") || rest.starts_with(b"?") {
            i = find(data, b">", start).map_or(data.len(), |end| end + 1);
            continue;
        }
        let closing = rest.starts_with(b"/");
        let name_start = start + 1 + usize::from(closing);
        let name_len = data[name_start..]
            .iter()
            .take_while(|b| b.is_ascii_alphanumeric() || **b == b'-' || **b == b':')
            .count();
        if name_len == 0 {
            i = start + 1;
            continue;
        }
        let name =
            String::from_utf8_lossy(&data[name_start..name_start + name_len]).to_ascii_lowercase();
        let Some(end) = find(data, b">", name_start) else { break };
        i = end + 1;
        let nesting = !NOT_NESTING.contains(&name.as_str());
        if closing {
            if nesting {
                depth = depth.saturating_sub(1);
            }
            continue;
        }
        if RAW_TEXT.contains(&name.as_str()) {
            let close = format!("</{name}");
            i = find(data, close.as_bytes(), i).unwrap_or(data.len());
            continue;
        }
        let self_closing = end > 0 && data[end - 1] == b'/';
        if nesting && !self_closing {
            depth += 1;
            deepest = deepest.max(depth);
            if deepest > max {
                break;
            }
        }
    }
    deepest
}

#[cfg(test)]
mod tests {
    use super::estimate_depth;

    #[test]
    fn depth_estimate() {
        assert_eq!(estimate_depth(b"<div><span>a</span><div>b</div></div>", 100), 2);
        assert_eq!(estimate_depth(b"<ul><li>a<li>b<li>c</ul><br><img/>", 100), 1);
        assert_eq!(estimate_depth(b"<script>if (a<b) { '<div>' }</script><!-- <div> -->", 100), 0);
        assert_eq!(estimate_depth(b"<svg><path/><path/></svg>", 100), 1);
        assert_eq!(estimate_depth("<div>".repeat(1000).as_bytes(), 10), 11);
    }
}
