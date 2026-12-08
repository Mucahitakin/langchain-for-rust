//! XML parser. Python's `langchain_core.output_parsers.xml`.

use std::sync::LazyLock;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use regex::Regex;
use serde_json::{Map, Value};

use super::format_instructions::XML_FORMAT_INSTRUCTIONS;
use super::{BaseOutputParser, BaseTransformOutputParser};
use crate::utils::python::repr_str_list;
use crate::{Error, Result};

/// What the event reader reports.
#[derive(Debug, Clone, PartialEq)]
enum Event {
    Start(String),
    /// An element closed, with its text before the first child.
    End {
        tag: String,
        text: Option<String>,
    },
}

struct Open {
    tag: String,
    /// Character data seen so far before the first child.
    data: String,
    has_data: bool,
    /// Set when the first child starts.
    text: Option<Option<String>>,
}

/// An incremental, well-formedness-checking XML reader that reports element
/// starts and ends, like Python's `XMLPullParser(["start", "end"])`.
///
/// It understands elements, attributes, character and entity references,
/// CDATA, comments, processing instructions, and a DOCTYPE (skipped).
/// Namespaces are not resolved: `a:b` stays the tag name.
#[derive(Default)]
struct XmlReader {
    data: String,
    pos: usize,
    stack: Vec<Open>,
    root_seen: bool,
    root_done: bool,
    failed: bool,
}

fn is_name_start(c: char) -> bool {
    c.is_alphabetic() || c == '_' || c == ':' || (!c.is_ascii() && !c.is_whitespace())
}

fn is_name_char(c: char) -> bool {
    is_name_start(c) || c.is_numeric() || c == '-' || c == '.'
}

fn valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(is_name_start) && chars.all(is_name_char)
}

fn decode_entities(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let tail = &rest[at + 1..];
        let end = tail.find(';')?;
        let name = &tail[..end];
        let c = match name {
            "lt" => '<',
            "gt" => '>',
            "amp" => '&',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let code = if let Some(hex) =
                    name.strip_prefix("#x").or_else(|| name.strip_prefix("#X"))
                {
                    u32::from_str_radix(hex, 16).ok()?
                } else {
                    name.strip_prefix('#')?.parse().ok()?
                };
                char::from_u32(code).filter(|c| *c != '\0')?
            }
        };
        out.push(c);
        rest = &tail[end + 1..];
    }
    out.push_str(rest);
    Some(out)
}

impl XmlReader {
    fn error(&mut self, at: usize, what: &str) -> Error {
        self.failed = true;
        let before = &self.data[..at.min(self.data.len())];
        let line = before.matches('\n').count() + 1;
        let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count());
        Error::Parse(format!("{what}: line {line}, column {column}"))
    }

    fn feed(&mut self, chunk: &str) -> Vec<Result<Event>> {
        self.data.push_str(chunk);
        self.drain(false)
    }

    fn close(&mut self) -> Vec<Result<Event>> {
        let mut events = self.drain(true);
        if !self.failed && !self.root_done {
            let at = self.data.len();
            events.push(Err(self.error(at, "no element found")));
        }
        events
    }

    fn drain(&mut self, last: bool) -> Vec<Result<Event>> {
        let mut events = Vec::new();
        while !self.failed && self.pos < self.data.len() {
            match self.step(last) {
                Ok(Some(Some(event))) => events.push(Ok(event)),
                Ok(Some(None)) => {}
                Ok(None) => break,
                Err(e) => events.push(Err(e)),
            }
        }
        events
    }

    /// Reads one token: `Ok(None)` when it is not complete yet.
    fn step(&mut self, last: bool) -> Result<Option<Option<Event>>> {
        let start = self.pos;
        let rest = &self.data[start..];
        if !rest.starts_with('<') {
            let end = match rest.find('<') {
                Some(end) => end,
                None if last => rest.len(),
                None => return Ok(None),
            };
            let raw = rest[..end].to_owned();
            self.pos = start + end;
            return self.text(start, &raw).map(|()| Some(None));
        }
        let incomplete_prefix = |full: &str| full.starts_with(rest) && rest.len() < full.len();
        if !last && (incomplete_prefix("<!--") || incomplete_prefix("<![CDATA[")) {
            return Ok(None);
        }
        if let Some(body) = rest.strip_prefix("<!--") {
            let Some(end) = body.find("-->") else { return self.wait(start, last) };
            self.pos = start + 4 + end + 3;
            return Ok(Some(None));
        }
        if let Some(body) = rest.strip_prefix("<![CDATA[") {
            let Some(end) = body.find("]]>") else { return self.wait(start, last) };
            if self.stack.is_empty() {
                return Err(self.error(start, "syntax error"));
            }
            let text = body[..end].to_owned();
            self.pos = start + 9 + end + 3;
            self.push_data(&text);
            return Ok(Some(None));
        }
        if rest.starts_with("<!") {
            let Some(end) = rest.find('>') else { return self.wait(start, last) };
            if self.root_seen {
                return Err(self.error(start, "syntax error"));
            }
            self.pos = start + end + 1;
            return Ok(Some(None));
        }
        if let Some(body) = rest.strip_prefix("<?") {
            let Some(end) = body.find("?>") else { return self.wait(start, last) };
            self.pos = start + 2 + end + 2;
            return Ok(Some(None));
        }
        if let Some(body) = rest.strip_prefix("</") {
            let Some(end) = body.find('>') else { return self.wait(start, last) };
            let name = body[..end].trim_end().to_owned();
            self.pos = start + 2 + end + 1;
            if !valid_name(&name) {
                return Err(self.error(start, "not well-formed (invalid token)"));
            }
            return match self.stack.last() {
                Some(open) if open.tag == name => Ok(Some(Some(self.end_element()))),
                _ => Err(self.error(start, "mismatched tag")),
            };
        }
        let Some(end) = tag_end(rest) else { return self.wait(start, last) };
        if !rest[end..].starts_with('>') {
            self.pos = start + end;
            return Err(self.error(start, "not well-formed (invalid token)"));
        }
        let inner = &rest[1..end];
        let (inner, self_closing) = match inner.strip_suffix('/') {
            Some(inner) => (inner, true),
            None => (inner, false),
        };
        let name_end = inner.find(|c: char| c.is_whitespace()).unwrap_or(inner.len());
        let name = inner[..name_end].to_owned();
        let attributes = &inner[name_end..];
        self.pos = start + end + 1;
        if !valid_name(&name) || !valid_attributes(attributes) {
            return Err(self.error(start, "not well-formed (invalid token)"));
        }
        if self.root_done {
            return Err(self.error(start, "junk after document element"));
        }
        if let Some(parent) = self.stack.last_mut()
            && parent.text.is_none()
        {
            parent.text = Some(parent.has_data.then(|| std::mem::take(&mut parent.data)));
        }
        self.root_seen = true;
        self.stack.push(Open {
            tag: name.clone(),
            data: String::new(),
            has_data: false,
            text: None,
        });
        if self_closing {
            // Python reports both events; the end is read on the next step.
            self.pos = start;
            self.data.replace_range(start..start + end + 1, &format!("</{name}>"));
        }
        Ok(Some(Some(Event::Start(name))))
    }

    fn wait(&mut self, start: usize, last: bool) -> Result<Option<Option<Event>>> {
        if last {
            let what =
                if self.root_done { "junk after document element" } else { "unclosed token" };
            Err(self.error(start, what))
        } else {
            Ok(None)
        }
    }

    fn text(&mut self, start: usize, raw: &str) -> Result<()> {
        if self.stack.is_empty() {
            if raw.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
                return Ok(());
            }
            let what = if self.root_done { "junk after document element" } else { "syntax error" };
            return Err(self.error(start, what));
        }
        let Some(text) = decode_entities(raw) else {
            return Err(self.error(start, "undefined entity"));
        };
        self.push_data(&text);
        Ok(())
    }

    fn push_data(&mut self, text: &str) {
        if let Some(open) = self.stack.last_mut()
            && open.text.is_none()
            && !text.is_empty()
        {
            open.data.push_str(text);
            open.has_data = true;
        }
    }

    fn end_element(&mut self) -> Event {
        let Some(open) = self.stack.pop() else {
            return Event::End { tag: String::new(), text: None };
        };
        let text = match open.text {
            Some(text) => text,
            None => open.has_data.then_some(open.data),
        };
        if self.stack.is_empty() {
            self.root_done = true;
        }
        Event::End { tag: open.tag, text }
    }
}

/// The index of the `>` that ends a start tag, skipping quoted values.
fn tag_end(text: &str) -> Option<usize> {
    let mut quote = None;
    for (at, c) in text.char_indices().skip(1) {
        match (quote, c) {
            (Some(q), c) if c == q => quote = None,
            (Some(_), _) => {}
            (None, '"' | '\'') => quote = Some(c),
            (None, '>') => return Some(at),
            (None, '<') => return Some(at),
            _ => {}
        }
    }
    None
}

fn valid_attributes(mut text: &str) -> bool {
    let mut seen = Vec::new();
    loop {
        let trimmed = text.trim_start();
        if trimmed.is_empty() {
            return true;
        }
        if trimmed.len() == text.len() {
            return false;
        }
        let Some(eq) = trimmed.find('=') else { return false };
        let name = trimmed[..eq].trim_end();
        if !valid_name(name) || seen.contains(&name) {
            return false;
        }
        seen.push(name);
        let value = trimmed[eq + 1..].trim_start();
        let Some(quote) = value.chars().next().filter(|c| *c == '"' || *c == '\'') else {
            return false;
        };
        let Some(close) = value[1..].find(quote) else { return false };
        let inner = &value[1..1 + close];
        if inner.contains('<') || decode_entities(inner).is_none() {
            return false;
        }
        text = &value[close + 2..];
    }
}

#[derive(Debug)]
struct Element {
    tag: String,
    text: Option<String>,
    children: Vec<Element>,
}

fn parse_tree(text: &str) -> Result<Element> {
    let mut reader = XmlReader::default();
    let mut events = reader.feed(text);
    events.extend(reader.close());
    let mut stack: Vec<Element> = Vec::new();
    let mut root = None;
    for event in events {
        match event? {
            Event::Start(tag) => stack.push(Element { tag, text: None, children: Vec::new() }),
            Event::End { text, .. } => {
                let Some(mut element) = stack.pop() else { continue };
                element.text = text;
                match stack.last_mut() {
                    Some(parent) => parent.children.push(element),
                    None => root = Some(element),
                }
            }
        }
    }
    root.ok_or_else(|| Error::Parse("no element found: line 1, column 0".into()))
}

/// Python's `_root_to_dict`.
fn root_to_dict(root: Element) -> Value {
    let mut out = Map::new();
    if let Some(text) = root.text.as_ref().filter(|t| t.chars().any(|c| !c.is_whitespace())) {
        out.insert(root.tag, Value::String(text.clone()));
        return Value::Object(out);
    }
    let items = root
        .children
        .into_iter()
        .map(|child| {
            if child.children.is_empty() {
                let mut leaf = Map::new();
                leaf.insert(child.tag, child.text.map_or(Value::Null, Value::String));
                Value::Object(leaf)
            } else {
                root_to_dict(child)
            }
        })
        .collect();
    out.insert(root.tag, Value::Array(items));
    Value::Object(out)
}

static FENCE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"(?s)```(xml)?(.*)```").ok());
static ENCODING: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?ms)<([^>]*encoding[^>]*)>\n(.*)").ok());
static XML_START: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"<[a-zA-Z:_]").ok());

/// Parses XML into nested JSON: an element with text becomes
/// `{"tag": "text"}`, any other `{"tag": [child, ...]}`. Python's
/// `XMLOutputParser`.
///
/// The XML may be in a Markdown fence. Attributes are ignored, as in Python.
/// Parse errors give expat's wording but positions may differ slightly.
#[derive(Debug, Clone, Default)]
pub struct XmlOutputParser {
    tags: Option<Vec<String>>,
}

impl XmlOutputParser {
    /// Creates a parser without suggested tags.
    pub fn new() -> Self {
        Self::default()
    }

    /// Suggests tags in the format instructions. Python's `tags`.
    #[must_use]
    pub fn with_tags<S: Into<String>>(mut self, tags: impl IntoIterator<Item = S>) -> Self {
        self.tags = Some(tags.into_iter().map(Into::into).collect());
        self
    }
}

impl BaseOutputParser for XmlOutputParser {
    type Output = Value;

    fn parse(&self, text: &str) -> Result<Value> {
        let mut text = text;
        if let Some(inner) = FENCE.as_ref().and_then(|re| re.captures(text)).and_then(|c| c.get(2))
        {
            text = inner.as_str();
        }
        if let Some(body) =
            ENCODING.as_ref().and_then(|re| re.captures(text)).and_then(|c| c.get(2))
        {
            text = body.as_str();
        }
        let text = text.trim();
        parse_tree(text).map(root_to_dict).map_err(|e| {
            let detail = match e {
                Error::Parse(message) => message,
                other => other.to_string(),
            };
            Error::Parse(format!(
                "Failed to parse XML format from completion {text}. Got: {detail}"
            ))
        })
    }

    fn format_instructions(&self) -> Result<String> {
        let tags = self.tags.as_deref().map_or_else(|| "None".to_owned(), repr_str_list);
        Ok(XML_FORMAT_INSTRUCTIONS.replace("{tags}", &tags))
    }
}

/// Python's `nested_element`.
fn nested_element(path: &[String], tag: &str, text: Option<&String>) -> Value {
    let mut out = Map::new();
    match path.split_first() {
        None => {
            out.insert(tag.to_owned(), text.map_or(Value::Null, |t| Value::String(t.clone())));
        }
        Some((first, rest)) => {
            out.insert(first.clone(), Value::Array(vec![nested_element(rest, tag, text)]));
        }
    }
    Value::Object(out)
}

/// Python's `_StreamingParser`.
#[derive(Default)]
struct StreamingParser {
    reader: XmlReader,
    path: Vec<String>,
    path_has_children: bool,
    buffer: String,
    started: bool,
}

impl StreamingParser {
    fn parse(&mut self, chunk: &str) -> Vec<Result<Value>> {
        self.buffer.push_str(chunk);
        if !self.started {
            let Some(at) = XML_START.as_ref().and_then(|re| re.find(&self.buffer)) else {
                return Vec::new();
            };
            self.buffer.drain(..at.start());
            self.started = true;
        }
        let buffer = std::mem::take(&mut self.buffer);
        let mut out = Vec::new();
        for event in self.reader.feed(&buffer) {
            match event {
                Ok(Event::Start(tag)) => {
                    self.path.push(tag);
                    self.path_has_children = false;
                }
                Ok(Event::End { tag, text }) => {
                    self.path.pop();
                    if !self.path_has_children {
                        out.push(Ok(nested_element(&self.path, &tag, text.as_ref())));
                    }
                    if self.path.is_empty() {
                        self.started = false;
                    } else {
                        self.path_has_children = true;
                    }
                }
                Err(e) => {
                    // Junk after the document is ignored.
                    if !self.path.is_empty() {
                        out.push(Err(e));
                    }
                    break;
                }
            }
        }
        out
    }
}

impl BaseTransformOutputParser for XmlOutputParser {
    /// Each leaf element when it closes, nested under its ancestors, as
    /// Python streams them.
    type Chunk = Value;

    fn transform(
        &self,
        input: BoxStream<'static, Result<String>>,
    ) -> BoxStream<'static, Result<Value>> {
        let state = (input, StreamingParser::default());
        stream::unfold(Some(state), |state| async move {
            let (mut input, mut parser) = state?;
            match input.next().await {
                Some(Ok(chunk)) => {
                    let items = parser.parse(&chunk);
                    let failed = items.iter().any(Result::is_err);
                    Some((items, (!failed).then_some((input, parser))))
                }
                Some(Err(e)) => Some((vec![Err(e)], None)),
                None => None,
            }
        })
        .flat_map(stream::iter)
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;
    use serde_json::json;

    use super::*;

    #[test]
    fn parses_like_python() {
        let parser = XmlOutputParser::new();
        let text = "```xml\n<foo>\n  <bar>\n    <baz></baz>\n    <baz>slim &amp; shady</baz>\n  </bar>\n  <baz>tag</baz>\n</foo>\n```";
        assert_eq!(
            parser.parse(text).unwrap(),
            json!({"foo": [{"bar": [{"baz": null}, {"baz": "slim & shady"}]}, {"baz": "tag"}]})
        );
        assert_eq!(parser.parse("<a x='1'>hi</a>").unwrap(), json!({"a": "hi"}));
        let declared = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<a><b/></a>";
        assert_eq!(parser.parse(declared).unwrap(), json!({"a": [{"b": null}]}));
        for bad in ["<a><b></a>", "<a>", "text <a></a>", "<a></a><b></b>", "<a>&nope;</a>"] {
            let error = parser.parse(bad).unwrap_err().to_string();
            assert!(error.contains("Failed to parse XML format from completion"), "{bad}: {error}");
        }
    }

    #[test]
    fn format_instructions_list_tags() {
        let text = XmlOutputParser::new().with_tags(["foo", "bar"]).format_instructions().unwrap();
        assert!(text.ends_with("```\n['foo', 'bar']\n```"), "{text}");
        assert!(XmlOutputParser::new().format_instructions().unwrap().contains("```\nNone\n```"));
    }

    #[tokio::test]
    async fn streams_leaves() {
        let chunks = ["Sure: <fo", "o><bar>x</bar><b", "az>y</baz></foo> trailing <junk>"];
        let input = stream::iter(chunks.map(|c| Ok(c.to_owned())));
        let out: Vec<Value> =
            XmlOutputParser::new().transform(input.boxed()).try_collect().await.unwrap();
        assert_eq!(out, [json!({"foo": [{"bar": "x"}]}), json!({"foo": [{"baz": "y"}]})]);
    }
}
