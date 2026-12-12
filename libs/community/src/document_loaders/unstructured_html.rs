//! `unstructured.partition.html.partition_html` (the default `v1` parser of
//! `unstructured.partition.html.parser`): HTML as document elements.
//!
//! The document is parsed as `lxml` parses it (see `html_libxml`),
//! KaTeX markup is reduced to its MathML, `del`, `link`, `meta`,
//! `noscript`, `script` and `style` elements are dropped (and `header` and
//! `footer` with `skip_headers_and_footers`), and the content of `<main>`,
//! else `<body>`, else the root is walked: every block (`<p>`, `<div>`,
//! headings, list items, ...) becomes one element of its whitespace
//! normalized text, with the emphasis (`<b>`, `<strong>`, `<i>`, `<em>`)
//! and link (`<a href>`) annotations of its phrasing, `category_depth` for
//! headings and list items and `page_number` from `data-page-number`.
//! Tables become `Table` elements with `text_as_html`, images `Image`
//! elements, `<pre>` `CodeSnippet`s and display math `UncategorizedText`.

use std::cell::RefCell;
use std::collections::VecDeque;

use serde_json::Value;

use super::html_libxml::{self, Dom};
use super::unstructured_elements::{
    Element, clean_bullets, derive_element_type_from_text, py_split_join, py_strip,
};

/// The behavior lxml's custom element class gives each tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Flow,
    BlockItem,
    Heading,
    ListBlock,
    ListItemBlock,
    Pre,
    Image,
    Table,
    RemovedBlock,
    Math,
    Phrasing,
    Anchor,
    Bold,
    Italic,
    LineBreak,
    RemovedPhrasing,
    Default,
}

impl Kind {
    fn of(tag: &str) -> Self {
        match tag {
            "address" | "article" | "aside" | "blockquote" | "body" | "center" | "div"
            | "footer" | "header" | "hgroup" | "main" | "section" => Self::Flow,
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => Self::Heading,
            "p" | "dt" => Self::BlockItem,
            "pre" => Self::Pre,
            "dl" | "ol" | "ul" => Self::ListBlock,
            "dd" | "li" => Self::ListItemBlock,
            "img" => Self::Image,
            "table" => Self::Table,
            "math" => Self::Math,
            "a" => Self::Anchor,
            "b" | "strong" => Self::Bold,
            "em" | "i" => Self::Italic,
            "br" => Self::LineBreak,
            "abbr" | "bdi" | "bdo" | "big" | "cite" | "code" | "data" | "dfn" | "kbd" | "mark"
            | "meter" | "q" | "s" | "samp" | "small" | "span" | "strike" | "sub" | "sup"
            | "time" | "tt" | "u" | "var" | "wbr" => Self::Phrasing,
            "button" | "label" | "audio" | "canvas" | "datalist" | "dialog" | "head" | "iframe"
            | "ix:header" | "noembed" | "noframes" | "object" | "select" | "svg" | "textarea"
            | "title" | "video" | "xml" => Self::RemovedPhrasing,
            "details" | "figure" | "hr" | "nav" | "template" | "form" | "input" | "summary" => {
                Self::RemovedBlock
            }
            _ => Self::Default,
        }
    }

    /// `isinstance(element, Flow)`.
    fn is_flow(self) -> bool {
        !matches!(
            self,
            Self::Phrasing
                | Self::Anchor
                | Self::Bold
                | Self::Italic
                | Self::LineBreak
                | Self::RemovedPhrasing
        )
    }
}

/// `TEX_ENCODINGS`.
const TEX_ENCODINGS: &[&str] = &["application/x-tex", "tex", "latex", "application/x-latex"];

/// An annotation: keys with their values, in insertion order.
type Annotation = Vec<(&'static str, Vec<String>)>;

/// `_consolidate_annotations`.
fn consolidate<'a>(annotations: impl IntoIterator<Item = &'a Annotation>) -> Annotation {
    let mut out: Annotation = Vec::new();
    for annotation in annotations {
        for (key, values) in annotation {
            match out.iter_mut().find(|(k, _)| k == key) {
                Some((_, existing)) => existing.extend(values.iter().cloned()),
                None => out.push((key, values.clone())),
            }
        }
    }
    out
}

#[derive(Debug, Clone)]
struct Segment {
    text: String,
    annotation: Annotation,
}

enum Item {
    Segment(Segment),
    Element(Element),
}

enum PhraseOrElement {
    Phrase(Vec<Segment>),
    Element(Element),
}

/// Python's `int(text)` of a `data-page-number` value.
fn py_int(text: &str) -> Option<i64> {
    let text = py_strip(text);
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.chars().all(|c| c.is_ascii_digit() || c == '_')
    {
        return None;
    }
    let value: i64 = digits.replace('_', "").parse().ok()?;
    Some(if negative { -value } else { value })
}

/// `html.escape(text)` (with quotes).
fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

struct Partitioner<'a> {
    dom: &'a Dom,
    /// The first error of the text classifiers, which stops the rest.
    error: RefCell<Option<langchain_core::Error>>,
}

impl Partitioner<'_> {
    fn kind(&self, e: usize) -> Kind {
        Kind::of(self.dom.tag(e))
    }

    fn is_phrasing(&self, e: usize) -> bool {
        match self.kind(e) {
            Kind::Math => {
                self.dom.get(e, "display").map_or(String::new(), |d| py_strip(d).to_lowercase())
                    != "block"
            }
            kind => !kind.is_flow() || kind == Kind::Default,
        }
    }

    fn text(&self, e: usize) -> String {
        self.dom.text(e).unwrap_or_default()
    }

    fn tail(&self, e: usize) -> String {
        self.dom.tail(e).unwrap_or_default()
    }

    /// `Flow._page_number` (`Math` looks through every ancestor).
    fn page_number(&self, e: usize) -> Option<i64> {
        let math = self.kind(e) == Kind::Math;
        let mut element = Some(e);
        while let Some(x) = element {
            if !math && !self.kind(x).is_flow() {
                break;
            }
            if let Some(number) = self.dom.get(x, "data-page-number").and_then(py_int) {
                return Some(number);
            }
            element = self.dom.parent(x);
        }
        None
    }

    /// `Math._latex`.
    fn latex(&self, e: usize) -> Option<String> {
        let children = self.dom.elements(e);
        if children.len() == 1
            && py_strip(&self.text(e)).is_empty()
            && py_strip(&self.tail(children[0])).is_empty()
        {
            let semantics = children.iter().copied().find(|c| self.dom.tag(*c) == "semantics");
            if let Some(semantics) = semantics {
                for child in self.dom.elements(semantics) {
                    if self.dom.tag(child) != "annotation" {
                        continue;
                    }
                    let Some(encoding) = self.dom.get(child, "encoding") else { continue };
                    if !TEX_ENCODINGS.contains(&py_strip(encoding).to_lowercase().as_str()) {
                        continue;
                    }
                    if let Some(latex) = self.dom.text(child) {
                        let latex = py_strip(&latex);
                        if !latex.is_empty() {
                            return Some(latex.to_owned());
                        }
                    }
                }
            }
        }
        self.dom.get(e, "alttext").filter(|a| !py_strip(a).is_empty()).map(str::to_owned)
    }

    // -- flow -----------------------------------------------------------------------------------

    /// `Flow.iter_elements()` and its overrides.
    fn iter_elements(&self, e: usize) -> Vec<Element> {
        match self.kind(e) {
            Kind::ListItemBlock => self.list_item_elements(e),
            Kind::Image => self.image_elements(e),
            Kind::Table => self.table_elements(e),
            Kind::RemovedBlock => Vec::new(),
            Kind::Math => self.latex(e).map_or_else(Vec::new, |latex| {
                let mut element = Element::new("UncategorizedText", latex);
                if let Some(page) = self.page_number(e) {
                    element.metadata.insert("page_number".into(), Value::from(page));
                }
                vec![element]
            }),
            _ => self.flow_elements(e),
        }
    }

    fn element_cls(&self, e: usize) -> Option<&'static str> {
        match self.kind(e) {
            Kind::Heading => Some("Title"),
            Kind::ListItemBlock => Some("ListItem"),
            Kind::Pre => Some("CodeSnippet"),
            _ => None,
        }
    }

    fn flow_elements(&self, e: usize) -> Vec<Element> {
        let mut out = Vec::new();
        let mut q: VecDeque<usize> = self.dom.elements(e).into();
        self.element_from_text_or_tail(e, self.text(e), &mut q, self.element_cls(e), &mut out);
        while let Some(block) = q.pop_front() {
            out.extend(self.iter_elements(block));
            self.element_from_text_or_tail(e, self.tail(block), &mut q, None, &mut out);
        }
        out
    }

    /// `ListItemBlock.iter_elements()`: a sole text block is adopted.
    fn list_item_elements(&self, e: usize) -> Vec<Element> {
        let children = self.dom.elements(e);
        if children.len() == 1 && py_strip(&self.text(e)).is_empty() {
            let child = children[0];
            if matches!(self.kind(child), Kind::Flow | Kind::BlockItem)
                && py_strip(&self.tail(child)).is_empty()
                && self.dom.descendants(child).into_iter().all(|d| self.is_phrasing(d))
            {
                let mut out = Vec::new();
                let mut q: VecDeque<usize> = self.dom.elements(child).into();
                self.element_from_text_or_tail(
                    e,
                    self.text(child),
                    &mut q,
                    Some("ListItem"),
                    &mut out,
                );
                let page = self.page_number(child);
                for element in &mut out {
                    match page {
                        Some(page) => {
                            element.metadata.insert("page_number".into(), Value::from(page));
                        }
                        None => {
                            element.metadata.remove("page_number");
                        }
                    }
                }
                return out;
            }
        }
        self.flow_elements(e)
    }

    /// `ImageBlock.iter_elements()`.
    fn image_elements(&self, e: usize) -> Vec<Element> {
        let data_src = py_strip(self.dom.get(e, "data-src").unwrap_or(""));
        let src = if data_src.is_empty() {
            py_strip(self.dom.get(e, "src").unwrap_or(""))
        } else {
            data_src
        };
        let alt = py_strip(self.dom.get(e, "alt").unwrap_or(""));
        if src.is_empty() {
            return Vec::new();
        }
        // -- `^data:(image/[^;]+);base64,(.*)`; the base64 payload is not kept
        // -- (`extract_image_block_to_payload` is off) --
        let base64 = src.strip_prefix("data:image/").and_then(|rest| {
            let (mime, after) = rest.split_once(';')?;
            if mime.is_empty() {
                return None;
            }
            let payload = after.strip_prefix("base64,")?;
            Some(payload.split('\n').next().unwrap_or(""))
        });
        let mut element = Element::new("Image", alt);
        if base64.is_none_or(str::is_empty) {
            element.metadata.insert("image_url".into(), Value::from(src));
        }
        if let Some(page) = self.page_number(e) {
            element.metadata.insert("page_number".into(), Value::from(page));
        }
        vec![element]
    }

    /// The text nodes of a table cell, with each image's `alt`.
    fn cell_text_nodes(&self, node: usize, out: &mut Vec<String>) {
        if let Some(text) = self.dom.text(node).filter(|t| !t.is_empty()) {
            out.push(text);
        }
        for child in self.dom.elements(node) {
            if self.dom.tag(child) == "img" {
                if let Some(alt) = self.dom.get(child, "alt").filter(|a| !a.is_empty()) {
                    out.push(alt.to_owned());
                }
            } else {
                self.cell_text_nodes(child, out);
            }
            if let Some(tail) = self.dom.tail(child).filter(|t| !t.is_empty()) {
                out.push(tail);
            }
        }
    }

    fn sanitized_text_and_html(&self, node: usize) -> (String, String) {
        let mut nodes = Vec::new();
        self.cell_text_nodes(node, &mut nodes);
        let text = nodes.iter().map(|t| py_strip(t)).filter(|t| !t.is_empty()).collect::<Vec<_>>();
        let text = text.join(" ");
        let escaped = html_escape(&text);
        let body = py_split_join(&escaped.split('\n').collect::<Vec<_>>().join("<br/>"));
        let tag = self.dom.tag(node);
        let html =
            if body.is_empty() { format!("<{tag}/>") } else { format!("<{tag}>{body}</{tag}>") };
        (text, html)
    }

    /// `TableBlock.iter_elements()`.
    fn table_elements(&self, e: usize) -> Vec<Element> {
        let mut parts = vec!["<table>".to_owned()];
        let mut captions: Vec<String> = Vec::new();
        let mut rows: Vec<String> = Vec::new();
        let mut append_row = |tr: usize, parts: &mut Vec<String>| {
            let mut htmls = Vec::new();
            let mut texts = Vec::new();
            for cell in self.dom.elements(tr) {
                if !matches!(self.dom.tag(cell), "th" | "td") {
                    continue;
                }
                let (text, html) = self.sanitized_text_and_html(cell);
                texts.push(text);
                htmls.push(html);
            }
            rows.push(texts.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(" "));
            if !htmls.is_empty() {
                parts.push("<tr>".into());
                parts.push(htmls.concat());
                parts.push("</tr>".into());
            }
        };
        for child in self.dom.elements(e) {
            match self.dom.tag(child) {
                "caption" => {
                    let (text, html) = self.sanitized_text_and_html(child);
                    if !text.is_empty() {
                        captions.push(text);
                        parts.push(html);
                    }
                }
                "tr" => append_row(child, &mut parts),
                group @ ("thead" | "tbody" | "tfoot") => {
                    parts.push(format!("<{group}>"));
                    for tr in self.dom.elements(child) {
                        if self.dom.tag(tr) == "tr" {
                            append_row(tr, &mut parts);
                        }
                    }
                    parts.push(format!("</{group}>"));
                }
                _ => {}
            }
        }
        if py_strip(&rows.join(" ")).is_empty() {
            return Vec::new();
        }
        let text =
            py_strip(&captions.into_iter().chain(rows).collect::<Vec<_>>().join(" ")).to_owned();
        parts.push("</table>".into());
        let mut element = Element::new("Table", text);
        element.metadata.insert("text_as_html".into(), Value::from(parts.concat()));
        if let Some(page) = self.page_number(e) {
            element.metadata.insert("page_number".into(), Value::from(page));
        }
        vec![element]
    }

    /// `Flow._element_from_text_or_tail()`.
    fn element_from_text_or_tail(
        &self,
        owner: usize,
        text: String,
        q: &mut VecDeque<usize>,
        cls: Option<&'static str>,
        out: &mut Vec<Element>,
    ) {
        let mut segments = vec![Segment { text, annotation: Vec::new() }];
        while let Some(&front) = q.front() {
            if !self.is_phrasing(front) {
                break;
            }
            q.pop_front();
            for item in self.iter_text_segments(front, "") {
                match item {
                    Item::Segment(s) => segments.push(s),
                    Item::Element(element) => {
                        self.flush(owner, &mut segments, cls, out);
                        out.push(element);
                    }
                }
            }
        }
        self.flush(owner, &mut segments, cls, out);
    }

    /// `_ElementAccumulator.flush()`.
    fn flush(
        &self,
        owner: usize,
        segments: &mut Vec<Segment>,
        cls: Option<&'static str>,
        out: &mut Vec<Element>,
    ) {
        let segments = std::mem::take(segments);
        let joined: String = segments.iter().map(|s| s.text.as_str()).collect();
        let normalized = if self.kind(owner) == Kind::Pre {
            let start = usize::from(joined.starts_with('\n'));
            let end = if joined.ends_with('\n') { joined.len() - 1 } else { joined.len() };
            joined.get(start..end.max(start)).unwrap_or("").to_owned()
        } else {
            py_split_join(&joined)
        };
        if segments.is_empty() || normalized.is_empty() || self.error.borrow().is_some() {
            return;
        }
        let (category, text) = match cls {
            Some(cls) => (cls, normalized),
            None => match derive_element_type_from_text(&normalized).unwrap_or_else(|error| {
                *self.error.borrow_mut() = Some(error);
                None
            }) {
                None => return,
                Some("ListItem") => {
                    let cleaned = clean_bullets(&normalized);
                    if cleaned.is_empty() {
                        return;
                    }
                    ("ListItem", cleaned)
                }
                Some(category) => (category, normalized),
            },
        };
        let mut element = Element::new(category, text);
        let annotation = consolidate(segments.iter().map(|s| &s.annotation));
        for (key, values) in annotation {
            element.metadata.insert(key.into(), Value::from(values));
        }
        let depth = match category {
            "ListItem" => Some(if matches!(self.dom.tag(owner), "li" | "dd") {
                let mut count = 0;
                let mut x = self.dom.parent(owner);
                while let Some(p) = x {
                    if matches!(self.dom.tag(p), "dl" | "ol" | "ul") {
                        count += 1;
                    }
                    x = self.dom.parent(p);
                }
                count
            } else {
                0
            }),
            "Title" => Some(match self.dom.tag(owner) {
                "h1" => 0,
                "h2" => 1,
                "h3" => 2,
                "h4" => 3,
                "h5" => 4,
                "h6" => 5,
                _ => 0,
            }),
            _ => None,
        };
        if let Some(depth) = depth {
            element.metadata.insert("category_depth".into(), Value::from(depth));
        }
        if let Some(page) = self.page_number(owner) {
            element.metadata.insert("page_number".into(), Value::from(page));
        }
        out.push(element);
    }

    // -- phrasing -------------------------------------------------------------------------------

    /// `Phrasing._annotation()`.
    fn annotation(text: &str, emphasis: &str) -> Annotation {
        let normalized = py_split_join(text);
        if normalized.is_empty() || emphasis.is_empty() {
            return Vec::new();
        }
        vec![
            ("emphasized_text_contents", vec![normalized]),
            ("emphasized_text_tags", vec![emphasis.to_owned()]),
        ]
    }

    fn inside_emphasis(&self, e: usize, enclosing: &str) -> String {
        let added = match self.kind(e) {
            Kind::Bold => 'b',
            Kind::Italic => 'i',
            _ => return enclosing.to_owned(),
        };
        let mut chars: Vec<char> = enclosing.chars().chain(std::iter::once(added)).collect();
        chars.sort_unstable();
        chars.dedup();
        chars.into_iter().collect()
    }

    fn tail_segment(&self, e: usize, emphasis: &str, out: &mut Vec<Item>) {
        let tail = self.tail(e);
        if !tail.is_empty() {
            let annotation = Self::annotation(&tail, emphasis);
            out.push(Item::Segment(Segment { text: tail, annotation }));
        }
    }

    /// `Phrasing.iter_text_segments()` and its overrides.
    fn iter_text_segments(&self, e: usize, enclosing: &str) -> Vec<Item> {
        let mut out = Vec::new();
        match self.kind(e) {
            Kind::Anchor => return self.anchor_segments(e, enclosing),
            Kind::LineBreak => {
                out.push(Item::Segment(Segment { text: "\n".into(), annotation: Vec::new() }));
            }
            Kind::RemovedPhrasing => {}
            Kind::Math => {
                if let Some(latex) = self.latex(e) {
                    let annotation = Self::annotation(&latex, enclosing);
                    out.push(Item::Segment(Segment { text: latex, annotation }));
                }
            }
            _ => {
                let inside = self.inside_emphasis(e, enclosing);
                let text = self.text(e);
                if !text.is_empty() {
                    let annotation = Self::annotation(&text, &inside);
                    out.push(Item::Segment(Segment { text, annotation }));
                }
                self.child_text_segments(e, &inside, &mut out);
            }
        }
        self.tail_segment(e, enclosing, &mut out);
        out
    }

    /// `Phrasing._iter_child_text_segments()`.
    fn child_text_segments(&self, e: usize, emphasis: &str, out: &mut Vec<Item>) {
        let mut q: VecDeque<usize> = self.dom.elements(e).into();
        while let Some(child) = q.pop_front() {
            if self.is_phrasing(child) {
                out.extend(self.iter_text_segments(child, emphasis));
            } else {
                out.extend(self.iter_elements(child).into_iter().map(Item::Element));
                let tail = self.tail(child);
                if !tail.is_empty() {
                    let annotation = Self::annotation(&tail, emphasis);
                    out.push(Item::Segment(Segment { text: tail, annotation }));
                }
                while let Some(&front) = q.front() {
                    if !self.is_phrasing(front) {
                        break;
                    }
                    q.pop_front();
                    out.extend(self.iter_text_segments(front, emphasis));
                }
            }
        }
    }

    /// `Anchor.iter_text_segments()`: the first phrase or element with
    /// text gets the link annotation.
    fn anchor_segments(&self, e: usize, enclosing: &str) -> Vec<Item> {
        let href = self.dom.get(e, "href").filter(|h| !h.is_empty());
        let mut q: VecDeque<PhraseOrElement> = self.phrases_and_elements(e, enclosing).into();
        let mut out = Vec::new();
        while let Some(x) = q.pop_front() {
            match x {
                PhraseOrElement::Element(mut element) => {
                    if let Some(href) = href
                        && !element.text.is_empty()
                    {
                        for (key, value) in
                            [("link_texts", element.text.clone()), ("link_urls", href.to_owned())]
                        {
                            let mut list = match element.metadata.remove(key) {
                                Some(Value::Array(list)) => list,
                                _ => Vec::new(),
                            };
                            list.push(Value::from(value));
                            element.metadata.insert(key.into(), Value::Array(list));
                        }
                    }
                    out.push(Item::Element(element));
                    break;
                }
                PhraseOrElement::Phrase(phrase) => {
                    let consolidated: String = phrase.iter().map(|s| s.text.as_str()).collect();
                    let link_text = py_split_join(&consolidated);
                    match href {
                        Some(href) if !link_text.is_empty() => {
                            let link: Annotation = vec![
                                ("link_texts", vec![link_text]),
                                ("link_urls", vec![href.to_owned()]),
                            ];
                            let annotation = consolidate(
                                std::iter::once(&link).chain(phrase.iter().map(|s| &s.annotation)),
                            );
                            out.push(Item::Segment(Segment { text: consolidated, annotation }));
                            break;
                        }
                        _ => out.extend(phrase.into_iter().map(Item::Segment)),
                    }
                }
            }
        }
        for x in q {
            match x {
                PhraseOrElement::Element(element) => out.push(Item::Element(element)),
                PhraseOrElement::Phrase(phrase) => {
                    out.extend(phrase.into_iter().map(Item::Segment))
                }
            }
        }
        self.tail_segment(e, enclosing, &mut out);
        out
    }

    /// `Anchor._iter_phrases_and_elements()`.
    fn phrases_and_elements(&self, e: usize, emphasis: &str) -> Vec<PhraseOrElement> {
        let mut out = Vec::new();
        let mut q: VecDeque<usize> = self.dom.elements(e).into();
        self.phrasing(self.text(e), &mut q, emphasis, &mut out);
        while let Some(block) = q.pop_front() {
            out.extend(self.iter_elements(block).into_iter().map(PhraseOrElement::Element));
            self.phrasing(self.tail(block), &mut q, emphasis, &mut out);
        }
        out
    }

    /// `Anchor._iter_phrasing()`.
    fn phrasing(
        &self,
        text: String,
        q: &mut VecDeque<usize>,
        emphasis: &str,
        out: &mut Vec<PhraseOrElement>,
    ) {
        let mut phrase: Vec<Segment> = Vec::new();
        if !text.is_empty() {
            let annotation = Self::annotation(&text, emphasis);
            phrase.push(Segment { text, annotation });
        }
        while let Some(&front) = q.front() {
            if !self.is_phrasing(front) {
                break;
            }
            q.pop_front();
            for x in self.iter_text_segments(front, emphasis) {
                match x {
                    Item::Segment(s) => phrase.push(s),
                    Item::Element(element) => {
                        if !phrase.is_empty() {
                            out.push(PhraseOrElement::Phrase(std::mem::take(&mut phrase)));
                        }
                        out.push(PhraseOrElement::Element(element));
                    }
                }
            }
        }
        if !phrase.is_empty() {
            out.push(PhraseOrElement::Phrase(phrase));
        }
    }
}

/// The class tokens of an attribute as `concat(' ', normalize-space(@class), ' ')`
/// sees them.
fn xpath_class_tokens(class: &str) -> impl Iterator<Item = &str> {
    class.split([' ', '\t', '\n', '\r']).filter(|t| !t.is_empty())
}

/// `Math._normalize_katex()`: the visual HTML of KaTeX markup is dropped
/// when its MathML gives the LaTeX.
fn normalize_katex(dom: &mut Dom, root: usize) {
    let katexes: Vec<usize> = dom
        .descendants(root)
        .into_iter()
        .filter(|e| {
            dom.get(*e, "class").is_some_and(|c| xpath_class_tokens(c).any(|t| t == "katex"))
        })
        .collect();
    for katex in katexes {
        let mut mathml = None;
        let mut visual = None;
        for child in dom.elements(katex) {
            let Some(classes) = dom.get(child, "class") else { continue };
            let classes: Vec<&str> =
                classes.split(super::unstructured_elements::is_py_space).collect();
            if classes.contains(&"katex-mathml") {
                mathml = Some(child);
            } else if classes.contains(&"katex-html") {
                visual = Some(child);
            }
        }
        let (Some(mathml), Some(visual)) = (mathml, visual) else { continue };
        let mut ancestor = dom.parent(katex);
        let mut in_table = false;
        while let Some(a) = ancestor {
            if dom.tag(a) == "table" {
                in_table = true;
                break;
            }
            ancestor = dom.parent(a);
        }
        if in_table {
            continue;
        }
        let Some(math) = dom.descendants(mathml).into_iter().find(|d| dom.tag(*d) == "math") else {
            continue;
        };
        if (Partitioner { dom, error: RefCell::new(None) }).latex(math).is_none() {
            continue;
        }
        dom.remove(visual);
    }
}

/// `etree.strip_elements(root, tags, with_tail=False)`.
fn strip_elements(dom: &mut Dom, root: usize, tags: &[&str]) {
    for e in dom.descendants(root) {
        if tags.contains(&dom.tag(e)) {
            dom.remove(e);
        }
    }
}

/// Options of `partition_html`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HtmlOptions {
    /// `skip_headers_and_footers`: drop `<header>` and `<footer>` content.
    pub skip_headers_and_footers: bool,
}

/// The elements `partition_html(text=html)` gives, before the metadata
/// its `apply_metadata` decorator adds (see
/// [`super::unstructured_elements::apply_metadata`]). Blank text gives no
/// elements; a document without any element is an error, as in `lxml`.
pub fn partition_html(html: &str, options: HtmlOptions) -> langchain_core::Result<Vec<Element>> {
    if py_strip(html).is_empty() {
        return Ok(Vec::new());
    }
    let mut dom = html_libxml::parse(html);
    let Some(root) = dom.root() else {
        return Err(langchain_core::Error::Parse("Document is empty".into()));
    };
    normalize_katex(&mut dom, root);
    strip_elements(&mut dom, root, &["del", "link", "meta", "noscript", "script", "style"]);
    if options.skip_headers_and_footers {
        strip_elements(&mut dom, root, &["header", "footer"]);
    }
    let descendants = dom.descendants(root);
    let main = descendants
        .iter()
        .copied()
        .find(|e| dom.tag(*e) == "main")
        .or_else(|| descendants.iter().copied().find(|e| dom.tag(*e) == "body"))
        .unwrap_or(root);
    let partitioner = Partitioner { dom: &dom, error: RefCell::new(None) };
    let elements = partitioner.iter_elements(main);
    partitioner.error.into_inner().map_or(Ok(elements), Err)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn run(html: &str) -> Vec<Element> {
        partition_html(html, HtmlOptions::default()).unwrap()
    }

    fn texts(elements: &[Element]) -> Vec<(&str, &str)> {
        elements.iter().map(|e| (e.category, e.text.as_str())).collect()
    }

    #[test]
    fn headings_lists_and_emphasis() {
        let elements = run(concat!(
            "<html><head><title>T</title><script>x()</script></head><body>",
            "<h2>Results</h2><p>Some <b>bold <i>and</i></b> text</p>",
            "<ul><li>one</li><li>two<ul><li>- nested</li></ul></li></ul>",
            "<ol><li><p>Item <em>x</em></p></li></ol></body></html>\n tail"
        ));
        assert_eq!(
            texts(&elements),
            vec![
                ("Title", "Results"),
                ("UncategorizedText", "Some bold and text"),
                ("ListItem", "one"),
                ("ListItem", "two"),
                ("ListItem", "- nested"),
                ("ListItem", "Item x"),
            ]
        );
        assert_eq!(elements[0].metadata["category_depth"], 1);
        assert_eq!(elements[1].metadata["emphasized_text_contents"], json!(["bold", "and"]));
        assert_eq!(elements[1].metadata["emphasized_text_tags"], json!(["b", "bi"]));
        assert_eq!(elements[3].metadata["category_depth"], 1);
        assert_eq!(elements[4].metadata["category_depth"], 2);
        assert_eq!(elements[5].metadata["emphasized_text_tags"], json!(["i"]));
        assert!(!elements[1].metadata.contains_key("category_depth"));
    }

    #[test]
    fn tables_keep_their_html() {
        let elements = run(concat!(
            "<table><caption>Cap</caption><thead><tr><th>A &amp; B</th><th></th></tr></thead>",
            "<tr><td>it's\n x</td><td><img alt=\"Yes\"></td></tr></table>",
            "<table><caption>Only</caption><tr><td> </td></tr></table>"
        ));
        assert_eq!(elements.len(), 1);
        assert_eq!(elements[0].category, "Table");
        assert_eq!(elements[0].text, "Cap A & B it's\n x Yes");
        assert_eq!(
            elements[0].metadata["text_as_html"],
            concat!(
                "<table><caption>Cap</caption><thead><tr><th>A &amp; B</th><th/></tr></thead>",
                "<tr><td>it&#x27;s<br/> x</td><td>Yes</td></tr></table>"
            )
        );
    }

    #[test]
    fn links_images_code_and_pages() {
        let elements = run(concat!(
            "<div data-page-number=\"3\"><p>See <a href=\"https://x.y\">the <b>docs</b></a> now</p>",
            "<img src=\" a.png \" alt=\" Alt \"><img src=\"data:image/png;base64,AAAA\" alt=\"b\">",
            "<pre>\n  let x = 1;\n</pre><span>before<div>inside</div>after</span></div>"
        ));
        assert_eq!(
            texts(&elements),
            vec![
                ("NarrativeText", "See the docs now"),
                ("Image", "Alt"),
                ("Image", "b"),
                ("CodeSnippet", "  let x = 1;"),
                ("UncategorizedText", "before"),
                ("UncategorizedText", "inside"),
                ("UncategorizedText", "after"),
            ]
        );
        let m = &elements[0].metadata;
        assert_eq!(m["link_texts"], json!(["the docs"]));
        assert_eq!(m["link_urls"], json!(["https://x.y"]));
        assert_eq!(m["emphasized_text_contents"], json!(["docs"]));
        assert_eq!(m["page_number"], 3);
        assert_eq!(elements[1].metadata["image_url"], "a.png");
        assert!(!elements[2].metadata.contains_key("image_url"));
        // -- the `<span>` stops the page-number walk of the nested `<div>` --
        assert_eq!(elements[4].metadata["page_number"], 3);
        assert!(!elements[5].metadata.contains_key("page_number"));
    }

    #[test]
    fn libxml2_tree_rules() {
        // -- implied elements, `<p>` closing `<p>`, character references --
        assert_eq!(
            texts(&run("Plain text here<p>one<p>caf&eacute; &notit; &#x41;&#65 &amp")),
            vec![
                ("UncategorizedText", "Plain text here"),
                ("UncategorizedText", "one"),
                ("UncategorizedText", "café ¬it; AA &"),
            ]
        );
        // -- `<br>` separates words, removed elements keep their tail --
        assert_eq!(
            texts(&run("<p>a<br>b<button>no</button>c<!-- x -->d</p><nav>menu</nav>")),
            vec![("UncategorizedText", "a bcd")]
        );
        // -- `<main>` is preferred, raw text is not markup --
        assert_eq!(
            texts(&run(
                "<body><p>skip me</p><main><textarea><p>x</p></textarea>ok go</main></body>"
            )),
            vec![("NarrativeText", "ok go")]
        );
        // -- e-mail addresses and US addresses --
        assert_eq!(
            texts(&run("<div>joe@example.com</div><div>Doylestown, PA 18901</div><div>x</div>")),
            vec![("EmailAddress", "joe@example.com"), ("Address", "Doylestown, PA 18901")]
        );
        assert!(run("  \n").is_empty());
        assert!(partition_html("<!-- only -->", HtmlOptions::default()).is_err());
    }

    #[test]
    fn headers_footers_and_katex() {
        let html = concat!(
            "<header>Site name</header><p>Body text</p><footer>Copyright</footer>",
            "<p><span class=\"katex\"><span class=\"katex-mathml\"><math><semantics><mrow/>",
            "<annotation encoding=\"application/x-tex\"> x^2 </annotation></semantics></math>",
            "</span><span class=\"katex-html\">x2</span> tail</span></p>"
        );
        let all = run(html);
        assert_eq!(all[0].text, "Site name");
        assert_eq!(all.last().unwrap().text, "x^2 tail");
        let skipped = partition_html(html, HtmlOptions { skip_headers_and_footers: true }).unwrap();
        assert_eq!(texts(&skipped)[0], ("UncategorizedText", "Body text"));
        assert_eq!(skipped.len(), 2);
    }

    #[test]
    fn parser_tree() {
        let dom = html_libxml::parse("<table><tr><td>a<td>b</table><b>x<p>y</b>z");
        let root = dom.root().unwrap();
        let names: Vec<&str> = dom.descendants(root).into_iter().map(|e| dom.tag(e)).collect();
        assert_eq!(names, vec!["body", "table", "tr", "td", "td", "b", "p"]);
        let p = dom.descendants(root)[6];
        assert_eq!(dom.text(p).as_deref(), Some("yz"));
    }
}
