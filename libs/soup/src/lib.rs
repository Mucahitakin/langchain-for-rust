//! Beautiful Soup 4.15's `html.parser` tree, in Rust.
//!
//! [`Soup::parse`] builds the tree `BeautifulSoup(markup, "html.parser")`
//! builds: the same tokenizer (a port of Python 3.14's `html.parser`, see
//! [`parser`]), the same tree rules (no `<html>` or `<body>` invented, end
//! tags close the nearest open element of their name, void elements,
//! whitespace-only strings collapsed to `" "` or `"\n"`), the same string
//! classes (comments, `<script>` and `<style>` text, CDATA, ...), and
//! [`Soup::decode`] renders it as `str(soup)` does, with the `"minimal"`
//! formatter. The LangChain loaders and transformers that call
//! BeautifulSoup use this tree so that their output matches Python's.

#![forbid(unsafe_code)]

mod entities;
pub mod parser;
pub mod pystr;
pub mod unescape;

use std::collections::HashMap;

/// Index of a node in a [`Soup`].
pub type NodeId = usize;

/// The kinds of `NavigableString` Beautiful Soup makes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StringKind {
    /// `NavigableString`: ordinary text.
    Text,
    /// `Comment`.
    Comment,
    /// `Doctype`.
    Doctype,
    /// `CData`.
    CData,
    /// `ProcessingInstruction`.
    ProcessingInstruction,
    /// `Declaration`.
    Declaration,
    /// `Script`: text inside `<script>`.
    Script,
    /// `Stylesheet`: text inside `<style>`.
    Stylesheet,
    /// `TemplateString`: text inside `<template>`.
    Template,
    /// `RubyTextString`: text inside `<rt>`.
    RubyText,
    /// `RubyParenthesisString`: text inside `<rp>`.
    RubyParenthesis,
}

impl StringKind {
    /// Whether this is a `PreformattedString`, written without entity
    /// substitution between a prefix and a suffix.
    fn affixes(self) -> Option<(&'static str, &'static str)> {
        Some(match self {
            Self::Comment => ("<!--", "-->"),
            Self::Doctype => ("<!DOCTYPE ", ">\n"),
            Self::CData => ("<![CDATA[", "]]>"),
            Self::ProcessingInstruction => ("<?", ">"),
            // Beautiful Soup writes a `Declaration` as `<?...?>`.
            Self::Declaration => ("<?", "?>"),
            _ => return None,
        })
    }
}

/// The value of an attribute.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttrValue {
    /// A plain value.
    Str(String),
    /// A value split on whitespace (`class`, `rel`, ...).
    List(Vec<String>),
    /// `<meta charset>`: written as the output encoding (`utf-8`).
    Charset(String),
    /// `<meta http-equiv="content-type" content>`: written with its
    /// `charset=` changed to the output encoding.
    ContentMeta(String),
}

impl AttrValue {
    /// The value as Python's `str` of it would read, lists joined with
    /// spaces as `" ".join` does. Charset values read as given.
    pub fn as_text(&self) -> String {
        match self {
            Self::Str(s) | Self::Charset(s) | Self::ContentMeta(s) => s.clone(),
            Self::List(values) => values.join(" "),
        }
    }

    /// The value written by `str(tag)` for a document encoded as UTF-8.
    fn output(&self) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::List(values) => values.join(" "),
            Self::Charset(_) => "utf-8".to_owned(),
            Self::ContentMeta(original) => substitute_charset(original),
        }
    }
}

/// `ContentMetaAttributeValue.substitute_encoding("utf-8")`: replaces each
/// match of `((^|;)\s*charset=)([^;]*)` (multiline) with its first group
/// and `utf-8`.
fn substitute_charset(original: &str) -> String {
    let bytes = original.as_bytes();
    let mut out = String::with_capacity(original.len());
    let mut copied = 0;
    let mut p = 0;
    while p <= bytes.len() {
        let line_start = p == 0 || bytes[p - 1] == b'\n';
        let try_at = |start: usize| -> Option<usize> {
            let rest = &original[start..];
            let spaces = rest.len() - rest.trim_start_matches(pystr::is_space).len();
            rest[spaces..].starts_with("charset=").then_some(start + spaces + "charset=".len())
        };
        let group_end = if line_start { try_at(p) } else { None }
            .or_else(|| (bytes.get(p) == Some(&b';')).then(|| try_at(p + 1)).flatten());
        match group_end {
            Some(group_end) => {
                let value_end =
                    original[group_end..].find(';').map_or(original.len(), |at| group_end + at);
                out.push_str(&original[copied..group_end]);
                out.push_str("utf-8");
                copied = value_end;
                p = value_end.max(p + 1);
            }
            None => p += original[p..].chars().next().map_or(1, char::len_utf8),
        }
    }
    out.push_str(&original[copied.min(original.len())..]);
    out
}

/// A node of the tree.
#[derive(Debug, Clone)]
pub enum Kind {
    /// The `BeautifulSoup` object (`[document]`).
    Document,
    /// A `Tag`.
    Element {
        /// The tag name, lowercased by the parser; `""` once decomposed.
        name: String,
        /// The attributes in the order they were first seen.
        attrs: Vec<(String, AttrValue)>,
    },
    /// A `NavigableString` of some kind.
    Text {
        /// The string.
        text: String,
        /// Its class.
        kind: StringKind,
    },
}

#[derive(Debug, Clone)]
struct Node {
    kind: Kind,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
}

/// The document node.
pub const ROOT: NodeId = 0;

/// Elements that are written as `<tag/>` and never take children
/// (`HTMLTreeBuilder.empty_element_tags`).
pub const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "keygen", "link", "menuitem",
    "meta", "param", "source", "track", "wbr", "basefont", "bgsound", "command", "frame", "image",
    "isindex", "nextid", "spacer",
];

/// Elements whose whitespace is kept as is.
const PRESERVE_WHITESPACE: &[&str] = &["pre", "textarea"];

/// Elements whose text is written without entity substitution.
const CDATA_CONTAINING: &[&str] = &["script", "style"];

/// ASCII spaces as Beautiful Soup counts them for collapsing strings.
const ASCII_SPACES: &[char] = &[' ', '\n', '\t', '\u{0c}', '\r'];

/// The string class of text inside an element (`DEFAULT_STRING_CONTAINERS`).
fn string_container(name: &str) -> Option<StringKind> {
    Some(match name {
        "rt" => StringKind::RubyText,
        "rp" => StringKind::RubyParenthesis,
        "style" => StringKind::Stylesheet,
        "script" => StringKind::Script,
        "template" => StringKind::Template,
        _ => return None,
    })
}

/// Whether `attr` of `tag` holds a whitespace-separated list
/// (`DEFAULT_CDATA_LIST_ATTRIBUTES`).
fn is_list_attribute(tag: &str, attr: &str) -> bool {
    matches!(attr, "class" | "accesskey" | "dropzone")
        || match tag {
            "a" | "link" => matches!(attr, "rel" | "rev"),
            "td" | "th" => attr == "headers",
            "form" => attr == "accept-charset",
            "object" => attr == "archive",
            "area" => attr == "rel",
            "icon" => attr == "sizes",
            "iframe" => attr == "sandbox",
            "output" => attr == "for",
            _ => false,
        }
}

/// A parsed document: an arena of nodes, node [`ROOT`] being the document.
#[derive(Debug, Clone)]
pub struct Soup {
    nodes: Vec<Node>,
}

impl Soup {
    /// `BeautifulSoup(markup, "html.parser")`.
    pub fn parse(markup: &str) -> Self {
        let mut builder = Builder::new();
        parser::parse(markup, &mut builder);
        builder.finish()
    }

    /// The node's kind.
    pub fn kind(&self, id: NodeId) -> &Kind {
        &self.nodes[id].kind
    }

    /// `tag.name`: `[document]` for the document, `None` for strings.
    pub fn name(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Document => Some("[document]"),
            Kind::Element { name, .. } => Some(name),
            Kind::Text { .. } => None,
        }
    }

    /// Whether the node is a tag (the document counts as one).
    pub fn is_tag(&self, id: NodeId) -> bool {
        !matches!(self.nodes[id].kind, Kind::Text { .. })
    }

    /// The text and class of a string node.
    pub fn string(&self, id: NodeId) -> Option<(&str, StringKind)> {
        match &self.nodes[id].kind {
            Kind::Text { text, kind } => Some((text, *kind)),
            _ => None,
        }
    }

    /// `tag.get(name)`.
    pub fn get(&self, id: NodeId, name: &str) -> Option<&AttrValue> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The attributes in their order.
    pub fn attrs(&self, id: NodeId) -> &[(String, AttrValue)] {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => attrs,
            _ => &[],
        }
    }

    /// `tag.contents`.
    pub fn children(&self, id: NodeId) -> &[NodeId] {
        &self.nodes[id].children
    }

    /// `element.parent`.
    pub fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id].parent
    }

    /// `tag.descendants`: everything below `id` in document order.
    pub fn descendants(&self, id: NodeId) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            out.push(node);
            stack.extend(self.children(node).iter().rev());
        }
        out
    }

    /// `tag.find_all()` (every tag below `id`) or `tag.find_all(name)`.
    pub fn find_all(&self, id: NodeId, name: Option<&str>) -> Vec<NodeId> {
        self.descendants(id)
            .into_iter()
            .filter(|&n| match &self.nodes[n].kind {
                Kind::Element { name: tag, .. } => name.is_none_or(|name| tag == name),
                _ => false,
            })
            .collect()
    }

    /// `tag.find_all(name, attrs={attr: value})`, also what
    /// `find_all(class_=value)` does: tags whose `attr` equals `value`, or,
    /// for a list attribute, has `value` among its values or joined.
    pub fn find_all_with(
        &self,
        id: NodeId,
        name: Option<&str>,
        attr: &str,
        value: &str,
    ) -> Vec<NodeId> {
        self.find_all(id, name)
            .into_iter()
            .filter(|&n| match self.get(n, attr) {
                None => false,
                Some(AttrValue::List(values)) => {
                    values.iter().any(|v| v == value)
                        || (values.len() != 1 && values.join(" ") == value)
                }
                Some(other) => other.as_text() == value,
            })
            .collect()
    }

    /// `tag.find(name)`.
    pub fn find(&self, id: NodeId, name: &str) -> Option<NodeId> {
        self.find_all(id, Some(name)).into_iter().next()
    }

    /// `element.decompose()`: removes the element from the tree. Its tags
    /// lose their name and contents, as Beautiful Soup's do.
    pub fn decompose(&mut self, id: NodeId) {
        if let Some(parent) = self.nodes[id].parent.take() {
            self.nodes[parent].children.retain(|&c| c != id);
        }
        let mut stack = vec![id];
        while let Some(node) = stack.pop() {
            let children = std::mem::take(&mut self.nodes[node].children);
            stack.extend(children);
            self.nodes[node].parent = None;
            if let Kind::Element { name, .. } = &mut self.nodes[node].kind {
                name.clear();
            }
        }
    }

    /// The string classes `get_text` reads below `id`
    /// (`interesting_string_types`).
    fn interesting(&self, id: NodeId) -> &'static [StringKind] {
        let container = self.name(id).and_then(string_container);
        match container {
            Some(StringKind::RubyText) => &[StringKind::RubyText],
            Some(StringKind::RubyParenthesis) => &[StringKind::RubyParenthesis],
            Some(StringKind::Stylesheet) => &[StringKind::Stylesheet],
            Some(StringKind::Script) => &[StringKind::Script],
            Some(StringKind::Template) => &[StringKind::Template],
            _ => &[StringKind::Text, StringKind::CData],
        }
    }

    /// `tag._all_strings(strip)`: the strings `get_text` joins.
    pub fn strings(&self, id: NodeId, strip: bool) -> Vec<&str> {
        if let Some((text, _)) = self.string(id) {
            // `NavigableString._all_strings`: the string itself.
            let text = if strip { pystr::strip(text) } else { text };
            return if text.is_empty() && strip { Vec::new() } else { vec![text] };
        }
        let wanted = self.interesting(id);
        self.descendants(id)
            .into_iter()
            .filter_map(|n| self.string(n))
            .filter(|(_, kind)| wanted.contains(kind))
            .filter_map(|(text, _)| {
                if strip {
                    let text = pystr::strip(text);
                    (!text.is_empty()).then_some(text)
                } else {
                    Some(text)
                }
            })
            .collect()
    }

    /// `tag.get_text(separator, strip)`.
    pub fn get_text(&self, id: NodeId, separator: &str, strip: bool) -> String {
        self.strings(id, strip).join(separator)
    }

    /// Whether `str()` writes the tag as `<tag/>` (`is_empty_element`).
    fn is_empty_element(&self, id: NodeId) -> bool {
        self.children(id).is_empty() && self.name(id).is_some_and(|n| VOID_ELEMENTS.contains(&n))
    }

    /// `str(element)`, with the `"minimal"` formatter.
    pub fn decode(&self, id: NodeId) -> String {
        let mut out = String::new();
        // (node, whether its end tag is due)
        let mut stack = vec![(id, false)];
        while let Some((node, closing)) = stack.pop() {
            match &self.nodes[node].kind {
                Kind::Document => {
                    if !closing {
                        stack.push((node, true));
                        stack.extend(self.children(node).iter().rev().map(|&c| (c, false)));
                    }
                }
                Kind::Element { name, attrs } => {
                    if closing {
                        out.push_str("</");
                        out.push_str(name);
                        out.push('>');
                        continue;
                    }
                    out.push('<');
                    out.push_str(name);
                    let mut sorted: Vec<&(String, AttrValue)> = attrs.iter().collect();
                    sorted.sort_by(|a, b| a.0.cmp(&b.0));
                    for (key, value) in sorted {
                        out.push(' ');
                        out.push_str(key);
                        out.push('=');
                        out.push_str(&quoted_attribute_value(&substitute_xml(&value.output())));
                    }
                    if self.is_empty_element(node) {
                        out.push_str("/>");
                    } else {
                        out.push('>');
                        stack.push((node, true));
                        stack.extend(self.children(node).iter().rev().map(|&c| (c, false)));
                    }
                }
                Kind::Text { text, kind } => match kind.affixes() {
                    Some((prefix, suffix)) => {
                        out.push_str(prefix);
                        out.push_str(text);
                        out.push_str(suffix);
                    }
                    None => {
                        let parent = self.parent(node).and_then(|p| self.name(p));
                        if parent.is_some_and(|p| CDATA_CONTAINING.contains(&p)) {
                            out.push_str(text);
                        } else {
                            out.push_str(&substitute_xml(text));
                        }
                    }
                },
            }
        }
        out
    }
}

/// `EntitySubstitution.substitute_xml`: `&`, `<` and `>` as entities.
pub fn substitute_xml(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for c in value.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            c => out.push(c),
        }
    }
    out
}

/// `EntitySubstitution.quoted_attribute_value`.
pub fn quoted_attribute_value(value: &str) -> String {
    if value.contains('"') {
        if value.contains('\'') {
            return format!("\"{}\"", value.replace('"', "&quot;"));
        }
        return format!("'{value}'");
    }
    format!("\"{value}\"")
}

/// Beautiful Soup's tree construction (`BeautifulSoup` with the
/// `BeautifulSoupHTMLParser` of the `html.parser` builder).
struct Builder {
    nodes: Vec<Node>,
    /// Open tags, the document first.
    stack: Vec<NodeId>,
    open_tag_counter: HashMap<String, usize>,
    preserve_whitespace_stack: Vec<NodeId>,
    string_container_stack: Vec<NodeId>,
    current_data: Vec<String>,
    /// Void tags closed without an end tag, whose end tag is then ignored.
    already_closed_empty_element: Vec<String>,
}

impl Builder {
    fn new() -> Self {
        Self {
            nodes: vec![Node { kind: Kind::Document, parent: None, children: Vec::new() }],
            stack: vec![ROOT],
            open_tag_counter: HashMap::new(),
            preserve_whitespace_stack: Vec::new(),
            string_container_stack: Vec::new(),
            current_data: Vec::new(),
            already_closed_empty_element: Vec::new(),
        }
    }

    fn current(&self) -> NodeId {
        self.stack.last().copied().unwrap_or(ROOT)
    }

    fn name(&self, id: NodeId) -> &str {
        match &self.nodes[id].kind {
            Kind::Element { name, .. } => name,
            Kind::Document => "[document]",
            Kind::Text { .. } => "",
        }
    }

    /// `_feed`'s end: the pending string, then every open tag closed.
    fn finish(mut self) -> Soup {
        self.end_data(None);
        while self.stack.len() > 1 {
            self.pop_tag();
        }
        Soup { nodes: self.nodes }
    }

    fn append(&mut self, kind: Kind) -> NodeId {
        let parent = self.current();
        self.nodes.push(Node { kind, parent: Some(parent), children: Vec::new() });
        let id = self.nodes.len() - 1;
        self.nodes[parent].children.push(id);
        id
    }

    /// `popTag`.
    fn pop_tag(&mut self) {
        let Some(tag) = self.stack.pop() else { return };
        let name = self.name(tag).to_owned();
        if let Some(count) = self.open_tag_counter.get_mut(&name) {
            *count = count.saturating_sub(1);
        }
        if self.preserve_whitespace_stack.last() == Some(&tag) {
            self.preserve_whitespace_stack.pop();
        }
        if self.string_container_stack.last() == Some(&tag) {
            self.string_container_stack.pop();
        }
    }

    /// `pushTag`.
    fn push_tag(&mut self, tag: NodeId) {
        self.stack.push(tag);
        let name = self.name(tag).to_owned();
        *self.open_tag_counter.entry(name.clone()).or_default() += 1;
        if PRESERVE_WHITESPACE.contains(&name.as_str()) {
            self.preserve_whitespace_stack.push(tag);
        }
        if string_container(&name).is_some() {
            self.string_container_stack.push(tag);
        }
    }

    /// `endData(containerClass)`.
    fn end_data(&mut self, class: Option<StringKind>) {
        if self.current_data.is_empty() {
            return;
        }
        let mut data = self.current_data.concat();
        self.current_data.clear();
        if self.preserve_whitespace_stack.is_empty()
            && data.chars().all(|c| ASCII_SPACES.contains(&c))
        {
            data = if data.contains('\n') { "\n".into() } else { " ".into() };
        }
        let kind = match class {
            Some(kind) => kind,
            None => self
                .string_container_stack
                .last()
                .and_then(|&tag| string_container(self.name(tag)))
                .unwrap_or(StringKind::Text),
        };
        self.append(Kind::Text { text: data, kind });
    }

    /// `_popToTag(name)`.
    fn pop_to_tag(&mut self, name: &str) {
        if name == "[document]" {
            return;
        }
        for i in (1..self.stack.len()).rev() {
            if self.open_tag_counter.get(name).copied().unwrap_or(0) == 0 {
                break;
            }
            let matches = self.name(self.stack[i]) == name;
            self.pop_tag();
            if matches {
                break;
            }
        }
    }

    /// `BeautifulSoupHTMLParser.handle_starttag`.
    fn handle_starttag(
        &mut self,
        tag: &str,
        attrs: Vec<(String, Option<String>)>,
        handle_empty_element: bool,
    ) {
        let mut dict: Vec<(String, String)> = Vec::new();
        for (key, value) in attrs {
            let value = value.unwrap_or_default();
            match dict.iter_mut().find(|(k, _)| *k == key) {
                Some(slot) => slot.1 = value,
                None => dict.push((key, value)),
            }
        }
        // `BeautifulSoup.handle_starttag`
        self.end_data(None);
        let mut attrs: Vec<(String, AttrValue)> = dict
            .into_iter()
            .map(|(key, value)| {
                let value = if is_list_attribute(&pystr::lower(tag), &key) {
                    AttrValue::List(pystr::non_space_runs(&value))
                } else {
                    AttrValue::Str(value)
                };
                (key, value)
            })
            .collect();
        if tag == "meta" {
            set_up_substitutions(&mut attrs);
        }
        let id = self.append(Kind::Element { name: tag.to_owned(), attrs });
        self.push_tag(id);
        if handle_empty_element && VOID_ELEMENTS.contains(&tag) {
            self.handle_endtag(tag, false);
            self.already_closed_empty_element.push(tag.to_owned());
        }
    }

    /// `BeautifulSoupHTMLParser.handle_endtag`.
    fn handle_endtag(&mut self, tag: &str, check_already_closed: bool) {
        if check_already_closed
            && let Some(at) = self.already_closed_empty_element.iter().position(|t| t == tag)
        {
            self.already_closed_empty_element.remove(at);
            return;
        }
        self.end_data(None);
        self.pop_to_tag(tag);
    }

    fn string(&mut self, data: &str, class: StringKind) {
        self.end_data(None);
        self.current_data.push(data.to_owned());
        self.end_data(Some(class));
    }
}

/// `HTMLTreeBuilder.set_up_substitutions` for a `<meta>` tag.
fn set_up_substitutions(attrs: &mut [(String, AttrValue)]) {
    let get = |attrs: &[(String, AttrValue)], name: &str| attrs.iter().position(|(k, _)| k == name);
    if let Some(at) = get(attrs, "charset") {
        let original = attrs[at].1.as_text();
        attrs[at].1 = AttrValue::Charset(original);
        return;
    }
    let content_type = get(attrs, "http-equiv").is_some_and(|at| match &attrs[at].1 {
        AttrValue::List(values) => values.iter().any(|v| pystr::lower(v) == "content-type"),
        value => pystr::lower(&value.as_text()) == "content-type",
    });
    if content_type && let Some(at) = get(attrs, "content") {
        let original = attrs[at].1.as_text();
        attrs[at].1 = AttrValue::ContentMeta(original);
    }
}

impl parser::Handler for Builder {
    fn start_tag(&mut self, tag: &str, attrs: Vec<(String, Option<String>)>) {
        self.handle_starttag(tag, attrs, true);
    }

    fn start_end_tag(&mut self, tag: &str, attrs: Vec<(String, Option<String>)>) {
        self.handle_starttag(tag, attrs, false);
        self.handle_endtag(tag, false);
    }

    fn end_tag(&mut self, tag: &str) {
        self.handle_endtag(tag, true);
    }

    fn data(&mut self, data: &str) {
        self.current_data.push(data.to_owned());
    }

    fn charref(&mut self, name: &str) {
        let (character, _, extra) = unescape::dereference_numeric(name);
        self.current_data.push(character);
        self.current_data.push(extra);
    }

    fn entityref(&mut self, name: &str) {
        let data = match unescape::bs4_entity(name) {
            Some(character) => character.to_owned(),
            None => format!("&{name}"),
        };
        self.current_data.push(data);
    }

    fn comment(&mut self, data: &str) {
        self.string(data, StringKind::Comment);
    }

    fn decl(&mut self, decl: &str) {
        self.string(pystr::skip_chars(decl, "DOCTYPE ".len()), StringKind::Doctype);
    }

    fn pi(&mut self, data: &str) {
        self.string(data, StringKind::ProcessingInstruction);
    }

    fn unknown_decl(&mut self, data: &str) {
        // `CDATA[` always starts what the parser passes here.
        let upper = data.to_uppercase();
        if upper.starts_with("CDATA[") {
            self.string(pystr::skip_chars(data, "CDATA[".len()), StringKind::CData);
        } else {
            self.string(data, StringKind::Declaration);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn substitutes_charsets() {
        assert_eq!(substitute_charset("text/html; charset=iso-8859-1"), "text/html; charset=utf-8");
        assert_eq!(substitute_charset("charset=x;charset=y"), "charset=utf-8;charset=utf-8");
        assert_eq!(substitute_charset("text/html"), "text/html");
    }

    #[test]
    fn builds_and_writes_like_beautiful_soup() {
        let soup = Soup::parse("<p class='a  b'>x &amp; y<br></br><!----></p>");
        assert_eq!(soup.decode(ROOT), "<p class=\"a b\">x &amp; y<br/><!-- --></p>");
        assert_eq!(soup.get_text(ROOT, "", false), "x & y");
    }
}
