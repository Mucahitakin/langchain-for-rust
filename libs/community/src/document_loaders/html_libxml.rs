//! The HTML parser of libxml2 2.14 (`HTMLparser.c`, the parser of
//! `lxml.etree.HTMLParser` in the lxml wheels `unstructured` runs on), with
//! the tree `xmlSAX2` builds from it.
//!
//! The tokenizer follows HTML5 (character references from the WHATWG table,
//! raw text, RCDATA, script data and plain text states); the tree is built
//! by libxml2's own rules, not HTML5's: start tags close the open elements
//! `htmlStartClose` lists, end tags close the elements above them unless
//! one of a higher `htmlEndPriority` is in between, `html`, `head` and
//! `body` are implied, and no `tbody` is inserted. Comments and processing
//! instructions are dropped (`remove_comments=True, remove_pis=True`); the
//! input is text, so a `<meta charset>` changes nothing.

use markup5ever::data::NAMED_ENTITIES;

/// A child of an element: text or another element.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Child {
    /// Text (or CDATA) content.
    Text(String),
    /// The element at this index of [`Dom::nodes`].
    Element(usize),
}

/// An element of the tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Node {
    /// The lower-case tag name.
    pub name: String,
    /// Attributes in source order (the first of duplicates).
    pub attrs: Vec<(String, String)>,
    /// Text and elements, in order.
    pub children: Vec<Child>,
    /// The parent element, `None` at the top or once removed.
    pub parent: Option<usize>,
}

/// The parsed document: every element, and the top-level ones.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Dom {
    /// All elements; indices are stable.
    pub nodes: Vec<Node>,
    /// The elements at the document level, in order.
    pub top: Vec<usize>,
}

impl Dom {
    /// The root element (`doc.getroot()`).
    pub fn root(&self) -> Option<usize> {
        self.top.first().copied()
    }

    /// The tag name of `e`.
    pub fn tag(&self, e: usize) -> &str {
        self.nodes.get(e).map_or("", |n| n.name.as_str())
    }

    /// `e.get(name)`.
    pub fn get(&self, e: usize, name: &str) -> Option<&str> {
        self.nodes.get(e)?.attrs.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    /// The element children of `e` (`list(e)`).
    pub fn elements(&self, e: usize) -> Vec<usize> {
        self.nodes.get(e).map_or_else(Vec::new, |n| {
            n.children
                .iter()
                .filter_map(|c| match c {
                    Child::Element(i) => Some(*i),
                    Child::Text(_) => None,
                })
                .collect()
        })
    }

    /// `e.text`: the text before the first child element (`None` when there
    /// is none).
    pub fn text(&self, e: usize) -> Option<String> {
        let node = self.nodes.get(e)?;
        collect_text(&node.children)
    }

    /// `e.tail`: the text after `e` up to the next element of its parent.
    pub fn tail(&self, e: usize) -> Option<String> {
        let parent = self.nodes.get(e)?.parent?;
        let siblings = &self.nodes.get(parent)?.children;
        let at = siblings.iter().position(|c| *c == Child::Element(e))?;
        collect_text(siblings.get(at + 1..)?)
    }

    /// `e.getparent()`.
    pub fn parent(&self, e: usize) -> Option<usize> {
        self.nodes.get(e)?.parent
    }

    /// The descendants of `e` in document order (`e.iterdescendants()`).
    pub fn descendants(&self, e: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut stack: Vec<usize> = self.elements(e).into_iter().rev().collect();
        while let Some(x) = stack.pop() {
            out.push(x);
            stack.extend(self.elements(x).into_iter().rev());
        }
        out
    }

    /// Unlinks `child` from its parent, leaving its tail in place (as
    /// `etree.strip_elements(..., with_tail=False)` does, and as
    /// `parent.remove(child)` followed by re-attaching the tail does).
    pub fn remove(&mut self, child: usize) {
        let Some(parent) = self.parent(child) else { return };
        if let Some(node) = self.nodes.get_mut(parent) {
            node.children.retain(|c| *c != Child::Element(child));
        }
        if let Some(node) = self.nodes.get_mut(child) {
            node.parent = None;
        }
    }
}

fn collect_text(children: &[Child]) -> Option<String> {
    let mut out: Option<String> = None;
    for child in children {
        match child {
            Child::Text(t) => out.get_or_insert_with(String::new).push_str(t),
            Child::Element(_) => break,
        }
    }
    out
}

const DATA_RCDATA: u8 = 1;
const DATA_RAWTEXT: u8 = 2;
const DATA_PLAINTEXT: u8 = 3;
const DATA_SCRIPT: u8 = 4;
const DATA_SCRIPT_ESC1: u8 = 5;
const DATA_SCRIPT_ESC2: u8 = 6;

const INSERT_IN_HEAD: u8 = 3;
const INSERT_IN_BODY: u8 = 10;

/// `HTML_PARSER_BUFFER_SIZE`: longer names are cut.
const NAME_BUFFER: usize = 100;

/// The elements `html40ElementTable` marks `empty`.
const EMPTY: &[&str] = &[
    "area", "base", "basefont", "br", "col", "frame", "hr", "img", "input", "isindex", "link",
    "meta", "param",
];

/// The `dataMode` of `html40ElementTable`.
fn data_mode(name: &str) -> u8 {
    match name {
        "iframe" | "noembed" | "noframes" | "style" | "xmp" => DATA_RAWTEXT,
        "plaintext" => DATA_PLAINTEXT,
        "script" => DATA_SCRIPT,
        "textarea" | "title" => DATA_RCDATA,
        _ => 0,
    }
}

/// `htmlEndPriority`.
fn end_priority(name: &str) -> u32 {
    match name {
        "div" => 150,
        "td" | "th" => 160,
        "tr" => 170,
        "thead" | "tbody" | "tfoot" => 180,
        "table" => 190,
        "head" | "body" => 200,
        "html" => 220,
        _ => 100,
    }
}

/// `htmlBooleanAttrs`: attributes whose value defaults to their name.
const BOOLEAN_ATTRS: &[&str] = &[
    "checked", "compact", "declare", "defer", "disabled", "ismap", "multiple", "nohref",
    "noresize", "noshade", "nowrap", "readonly", "selected",
];

/// `htmlC1Remap`.
const C1_REMAP: [u32; 32] = [
    0x20AC, 0x0081, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039,
    0x0152, 0x008D, 0x017D, 0x008F, 0x0090, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022, 0x2013, 0x2014,
    0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x009D, 0x017E, 0x0178,
];

/// `htmlStartClose`: (open element, start tag) pairs where the start tag closes the open element.
const START_CLOSE: &[(&str, &str)] = &[
    ("a", "a"),
    ("a", "fieldset"),
    ("a", "table"),
    ("a", "td"),
    ("a", "th"),
    ("address", "dd"),
    ("address", "dl"),
    ("address", "dt"),
    ("address", "form"),
    ("address", "li"),
    ("address", "ul"),
    ("b", "center"),
    ("b", "p"),
    ("b", "td"),
    ("b", "th"),
    ("big", "p"),
    ("caption", "col"),
    ("caption", "colgroup"),
    ("caption", "tbody"),
    ("caption", "tfoot"),
    ("caption", "thead"),
    ("caption", "tr"),
    ("col", "col"),
    ("col", "colgroup"),
    ("col", "tbody"),
    ("col", "tfoot"),
    ("col", "thead"),
    ("col", "tr"),
    ("colgroup", "colgroup"),
    ("colgroup", "tbody"),
    ("colgroup", "tfoot"),
    ("colgroup", "thead"),
    ("colgroup", "tr"),
    ("dd", "dt"),
    ("dir", "dd"),
    ("dir", "dl"),
    ("dir", "dt"),
    ("dir", "form"),
    ("dir", "ul"),
    ("dl", "form"),
    ("dl", "li"),
    ("dt", "dd"),
    ("dt", "dl"),
    ("font", "center"),
    ("font", "td"),
    ("font", "th"),
    ("form", "form"),
    ("h1", "fieldset"),
    ("h1", "form"),
    ("h1", "li"),
    ("h1", "p"),
    ("h1", "table"),
    ("h2", "fieldset"),
    ("h2", "form"),
    ("h2", "li"),
    ("h2", "p"),
    ("h2", "table"),
    ("h3", "fieldset"),
    ("h3", "form"),
    ("h3", "li"),
    ("h3", "p"),
    ("h3", "table"),
    ("h4", "fieldset"),
    ("h4", "form"),
    ("h4", "li"),
    ("h4", "p"),
    ("h4", "table"),
    ("h5", "fieldset"),
    ("h5", "form"),
    ("h5", "li"),
    ("h5", "p"),
    ("h5", "table"),
    ("h6", "fieldset"),
    ("h6", "form"),
    ("h6", "li"),
    ("h6", "p"),
    ("h6", "table"),
    ("head", "a"),
    ("head", "abbr"),
    ("head", "acronym"),
    ("head", "address"),
    ("head", "b"),
    ("head", "bdo"),
    ("head", "big"),
    ("head", "blockquote"),
    ("head", "body"),
    ("head", "br"),
    ("head", "center"),
    ("head", "cite"),
    ("head", "code"),
    ("head", "dd"),
    ("head", "dfn"),
    ("head", "dir"),
    ("head", "div"),
    ("head", "dl"),
    ("head", "dt"),
    ("head", "em"),
    ("head", "fieldset"),
    ("head", "font"),
    ("head", "form"),
    ("head", "frameset"),
    ("head", "h1"),
    ("head", "h2"),
    ("head", "h3"),
    ("head", "h4"),
    ("head", "h5"),
    ("head", "h6"),
    ("head", "hr"),
    ("head", "i"),
    ("head", "iframe"),
    ("head", "img"),
    ("head", "kbd"),
    ("head", "li"),
    ("head", "listing"),
    ("head", "map"),
    ("head", "menu"),
    ("head", "ol"),
    ("head", "p"),
    ("head", "pre"),
    ("head", "q"),
    ("head", "s"),
    ("head", "samp"),
    ("head", "small"),
    ("head", "span"),
    ("head", "strike"),
    ("head", "strong"),
    ("head", "sub"),
    ("head", "sup"),
    ("head", "table"),
    ("head", "tt"),
    ("head", "u"),
    ("head", "ul"),
    ("head", "var"),
    ("head", "xmp"),
    ("hr", "form"),
    ("i", "center"),
    ("i", "p"),
    ("i", "td"),
    ("i", "th"),
    ("legend", "fieldset"),
    ("li", "li"),
    ("link", "body"),
    ("link", "frameset"),
    ("listing", "dd"),
    ("listing", "dl"),
    ("listing", "dt"),
    ("listing", "fieldset"),
    ("listing", "form"),
    ("listing", "li"),
    ("listing", "table"),
    ("listing", "ul"),
    ("menu", "dd"),
    ("menu", "dl"),
    ("menu", "dt"),
    ("menu", "form"),
    ("menu", "ul"),
    ("ol", "form"),
    ("option", "optgroup"),
    ("option", "option"),
    ("p", "address"),
    ("p", "blockquote"),
    ("p", "body"),
    ("p", "caption"),
    ("p", "center"),
    ("p", "col"),
    ("p", "colgroup"),
    ("p", "dd"),
    ("p", "dir"),
    ("p", "div"),
    ("p", "dl"),
    ("p", "dt"),
    ("p", "fieldset"),
    ("p", "form"),
    ("p", "frameset"),
    ("p", "h1"),
    ("p", "h2"),
    ("p", "h3"),
    ("p", "h4"),
    ("p", "h5"),
    ("p", "h6"),
    ("p", "head"),
    ("p", "hr"),
    ("p", "li"),
    ("p", "listing"),
    ("p", "menu"),
    ("p", "ol"),
    ("p", "p"),
    ("p", "pre"),
    ("p", "table"),
    ("p", "tbody"),
    ("p", "td"),
    ("p", "tfoot"),
    ("p", "th"),
    ("p", "title"),
    ("p", "tr"),
    ("p", "ul"),
    ("p", "xmp"),
    ("pre", "dd"),
    ("pre", "dl"),
    ("pre", "dt"),
    ("pre", "fieldset"),
    ("pre", "form"),
    ("pre", "li"),
    ("pre", "table"),
    ("pre", "ul"),
    ("s", "p"),
    ("script", "noscript"),
    ("small", "p"),
    ("span", "td"),
    ("span", "th"),
    ("strike", "p"),
    ("style", "body"),
    ("style", "frameset"),
    ("tbody", "tbody"),
    ("tbody", "tfoot"),
    ("td", "tbody"),
    ("td", "td"),
    ("td", "tfoot"),
    ("td", "th"),
    ("td", "tr"),
    ("tfoot", "tbody"),
    ("th", "tbody"),
    ("th", "td"),
    ("th", "tfoot"),
    ("th", "th"),
    ("th", "tr"),
    ("thead", "tbody"),
    ("thead", "tfoot"),
    ("title", "body"),
    ("title", "frameset"),
    ("tr", "tbody"),
    ("tr", "tfoot"),
    ("tr", "tr"),
    ("tt", "p"),
    ("u", "p"),
    ("u", "td"),
    ("u", "th"),
    ("ul", "address"),
    ("ul", "form"),
    ("ul", "menu"),
    ("ul", "pre"),
    ("xmp", "dd"),
    ("xmp", "dl"),
    ("xmp", "dt"),
    ("xmp", "fieldset"),
    ("xmp", "form"),
    ("xmp", "li"),
    ("xmp", "table"),
    ("xmp", "ul"),
];

/// `IS_WS_HTML`.
fn is_ws(c: u8) -> bool {
    c == b' ' || (0x09..=0x0D).contains(&c) && c != 0x0B
}

/// `htmlCodePointToUtf8`.
fn code_point(cp: u32) -> String {
    let cp = if (0x80..0xA0).contains(&cp) {
        C1_REMAP.get((cp - 0x80) as usize).copied().unwrap_or(0xFFFD)
    } else if cp == 0 || (0xD800..0xE000).contains(&cp) || cp > 0x10FFFF {
        0xFFFD
    } else {
        cp
    };
    char::from_u32(cp).unwrap_or('\u{FFFD}').to_string()
}

/// `htmlFindEntityPrefix`: the longest named character reference at the
/// start of `s` (the text after `&`), as its replacement and the length of
/// the name (with its `;`). A name without `;` is only taken from the
/// legacy names, and in attributes not before a letter, digit or `=`.
fn find_entity(s: &[u8], attr: bool) -> Option<(String, usize)> {
    if s.len() < 2 || !s[0].is_ascii_alphabetic() {
        return None;
    }
    let mut best: Option<(String, usize)> = None;
    let mut n = 1;
    while n <= s.len() {
        let Ok(key) = std::str::from_utf8(&s[..n]) else { break };
        let Some(&(c1, c2)) = NAMED_ENTITIES.get(key) else { break };
        if c1 != 0 {
            let valid = if key.ends_with(';') {
                true
            } else {
                let next = s.get(n).copied().unwrap_or(0);
                !attr || (!next.is_ascii_alphanumeric() && next != b'=')
            };
            if valid {
                let mut text = String::new();
                text.extend(char::from_u32(c1));
                if c2 != 0 {
                    text.extend(char::from_u32(c2));
                }
                best = Some((text, n));
            }
        }
        n += 1;
    }
    best
}

/// A set of ASCII stop characters for [`Parser::parse_data`].
#[derive(Clone, Copy)]
enum Mask {
    DoubleQuote,
    SingleQuote,
    Gt,
    Dash,
    WsGt,
    DoubleQuoteGt,
    SingleQuoteGt,
}

impl Mask {
    fn matches(self, c: u8) -> bool {
        match self {
            Self::DoubleQuote => c == b'"',
            Self::SingleQuote => c == b'\'',
            Self::Gt => c == b'>',
            Self::Dash => c == b'-',
            Self::WsGt => c == b'>' || matches!(c, 0x09 | 0x0A | 0x0C | 0x0D | b' '),
            Self::DoubleQuoteGt => c == b'"' || c == b'>',
            Self::SingleQuoteGt => c == b'\'' || c == b'>',
        }
    }
}

/// The length of the UTF-8 sequence starting with `c`.
fn utf8_len(c: u8) -> usize {
    match c {
        0xF0..=0xFF => 4,
        0xE0..=0xEF => 3,
        0xC0..=0xDF => 2,
        _ => 1,
    }
}

struct Parser<'a> {
    input: &'a [u8],
    pos: usize,
    /// `nameTab` with the matching `ctxt->node` of each entry.
    stack: Vec<(String, usize)>,
    dom: Dom,
    /// `ctxt->html`: the insertion mode reached.
    insert: u8,
    /// `ctxt->depth`: `html`, `head` and `body` start tags that were dropped.
    depth: usize,
    /// `ctxt->endCheckState`.
    mode: u8,
}

impl Parser<'_> {
    fn cur(&self) -> u8 {
        self.nxt(0)
    }

    fn nxt(&self, n: usize) -> u8 {
        self.input.get(self.pos + n).copied().unwrap_or(0)
    }

    fn upp(&self, n: usize) -> u8 {
        self.nxt(n).to_ascii_uppercase()
    }

    fn at_end(&self) -> bool {
        self.pos >= self.input.len()
    }

    fn skip_blanks(&mut self) {
        while !self.at_end() && is_ws(self.cur()) {
            self.pos += 1;
        }
    }

    fn name(&self) -> Option<&str> {
        self.stack.last().map(|(n, _)| n.as_str())
    }

    // -- SAX ------------------------------------------------------------------------------------

    /// `htmlnamePush` and `xmlSAX2StartElement`.
    fn start_element(&mut self, name: &str, attrs: Vec<(String, Option<String>)>) {
        if self.insert < INSERT_IN_HEAD && name == "head" {
            self.insert = INSERT_IN_HEAD;
        }
        if self.insert < INSERT_IN_BODY && name == "body" {
            self.insert = INSERT_IN_BODY;
        }
        let parent = self.stack.last().map(|(_, n)| *n);
        let attrs = attrs
            .into_iter()
            .map(|(k, v)| {
                let v = match v {
                    Some(v) => v,
                    None if BOOLEAN_ATTRS.contains(&k.as_str()) => k.clone(),
                    None => String::new(),
                };
                (k, v)
            })
            .collect();
        let id = self.dom.nodes.len();
        self.dom.nodes.push(Node { name: name.to_owned(), attrs, children: Vec::new(), parent });
        match parent.and_then(|p| self.dom.nodes.get_mut(p)) {
            Some(p) => p.children.push(Child::Element(id)),
            None => self.dom.top.push(id),
        }
        self.stack.push((name.to_owned(), id));
    }

    /// `xmlSAX2EndElement` and `htmlnamePop`.
    fn end_element(&mut self) {
        self.stack.pop();
    }

    /// `xmlSAX2Characters` / `xmlSAX2CDataBlock`: text of the current node,
    /// dropped outside any element.
    fn characters(&mut self, text: &[u8]) {
        let Some(&(_, node)) = self.stack.last() else { return };
        let text = String::from_utf8_lossy(text);
        if let Some(node) = self.dom.nodes.get_mut(node) {
            if let Some(Child::Text(last)) = node.children.last_mut() {
                last.push_str(&text);
            } else {
                node.children.push(Child::Text(text.into_owned()));
            }
        }
    }

    // -- tree rules -----------------------------------------------------------------------------

    /// `htmlAutoClose`.
    fn auto_close(&mut self, newtag: &str) {
        while let Some(name) = self.name() {
            if START_CLOSE.binary_search(&(name, newtag)).is_err() {
                break;
            }
            self.end_element();
        }
    }

    /// `htmlAutoCloseOnClose`.
    fn auto_close_on_close(&mut self, newtag: &str) {
        let priority = end_priority(newtag);
        let mut found = false;
        for (name, _) in self.stack.iter().rev() {
            if name == newtag {
                found = true;
                break;
            }
            if end_priority(name) > priority {
                return;
            }
        }
        if !found {
            return;
        }
        while self.name().is_some_and(|n| n != newtag) {
            self.end_element();
        }
    }

    /// `htmlAutoCloseOnEnd`.
    fn auto_close_on_end(&mut self) {
        while !self.stack.is_empty() {
            self.end_element();
        }
    }

    /// `htmlCheckImplied`.
    fn check_implied(&mut self, newtag: &str) {
        if newtag == "html" {
            return;
        }
        if self.stack.is_empty() {
            self.start_element("html", Vec::new());
        }
        if newtag == "body" || newtag == "head" {
            return;
        }
        if self.stack.len() <= 1
            && matches!(newtag, "script" | "style" | "meta" | "link" | "title" | "base")
        {
            if self.insert >= INSERT_IN_HEAD {
                return;
            }
            self.start_element("head", Vec::new());
        } else if !matches!(newtag, "noframes" | "frame" | "frameset") {
            if self.insert >= INSERT_IN_BODY {
                return;
            }
            if self.stack.iter().any(|(n, _)| n == "body" || n == "head") {
                return;
            }
            self.start_element("body", Vec::new());
        }
    }

    /// `htmlStartCharData`.
    fn start_char_data(&mut self) {
        if self.name() == Some("head") {
            self.auto_close("p");
        }
        self.check_implied("p");
    }

    /// `htmlCharDataSAXCallback` (blanks are kept).
    fn char_data_callback(&mut self, mut buf: &[u8], mode: u8) {
        if mode == 0 || mode == DATA_RCDATA {
            if matches!(self.name(), None | Some("html" | "head")) {
                let blanks = buf.iter().take_while(|c| is_ws(**c)).count();
                if blanks > 0 {
                    self.characters(&buf[..blanks]);
                    buf = &buf[blanks..];
                }
                if buf.is_empty() {
                    return;
                }
                self.start_char_data();
            }
            self.characters(buf);
        } else {
            self.characters(buf);
        }
    }

    // -- tokenizer ------------------------------------------------------------------------------

    /// `htmlParseHTMLName`: lower-cased, stopping at `/`, `>`, white space
    /// (and `=` for attributes) after the first character.
    fn parse_html_name(&mut self, attr: bool) -> String {
        let mut buf: Vec<u8> = Vec::new();
        let mut count = 0;
        while !self.at_end() {
            let c = self.cur();
            if count != 0 && (c == b'/' || c == b'>' || (attr && c == b'=') || is_ws(c)) {
                break;
            }
            let size;
            if c == 0 {
                size = 1;
                if buf.len() + 3 <= NAME_BUFFER {
                    buf.extend_from_slice("\u{FFFD}".as_bytes());
                }
            } else if c < 0x80 {
                size = 1;
                if buf.len() < NAME_BUFFER {
                    buf.push(c.to_ascii_lowercase());
                }
            } else {
                size = utf8_len(c).min(self.input.len() - self.pos);
                if buf.len() + size <= NAME_BUFFER {
                    buf.extend_from_slice(&self.input[self.pos..self.pos + size]);
                }
            }
            count += 1;
            self.pos += size;
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// `htmlParseData`: text up to a `mask` character (not consumed, except
    /// a comment end), with references replaced when `refs`.
    fn parse_data(&mut self, mask: Mask, comment: bool, refs: bool) -> String {
        let mut out: Vec<u8> = Vec::new();
        let input = self.input;
        let mut term_skip: Option<usize> = None;
        loop {
            let chunk = self.pos;
            let mut i = chunk;
            let mut skip = 0;
            let mut repl: Option<String> = None;
            let mut ncr = 0u32;
            let mut ncr_size = 0usize;
            let mut cp = 0u32;
            loop {
                let avail = input.len() - i;
                if avail == 0 {
                    term_skip = Some(0);
                    break;
                }
                let cur = input[i];
                let mut size = 1;
                if mask.matches(cur) {
                    if comment {
                        let at = |k: usize| input.get(i + k).copied();
                        if avail < 2 {
                            term_skip = Some(1);
                        } else if at(1) == Some(b'-') {
                            if avail < 3 {
                                term_skip = Some(2);
                            } else if at(2) == Some(b'>') {
                                term_skip = Some(3);
                            } else if at(2) == Some(b'!') {
                                if avail < 4 {
                                    term_skip = Some(3);
                                } else if at(3) == Some(b'>') {
                                    term_skip = Some(4);
                                }
                            }
                        }
                        if term_skip.is_some() {
                            break;
                        }
                    } else {
                        term_skip = Some(0);
                        break;
                    }
                }
                if ncr != 0 {
                    let lc = cur | 0x20;
                    let digit = if cur.is_ascii_digit() {
                        u32::from(cur - b'0')
                    } else if ncr == 16 && (b'a'..=b'f').contains(&lc) {
                        u32::from(lc - b'a') + 10
                    } else {
                        if cur == b';' {
                            i += 1;
                            ncr_size += 1;
                        }
                        break;
                    };
                    cp = (cp * ncr + digit).min(0x11_0000);
                    ncr_size += 1;
                    i += 1;
                    continue;
                }
                match cur {
                    b'&' if refs => {
                        if input.get(i + 1) == Some(&b'#') {
                            let j = i + 2;
                            if let Some(&c) = input.get(j) {
                                if c | 0x20 == b'x' {
                                    if input.get(j + 1).is_some_and(u8::is_ascii_hexdigit) {
                                        ncr = 16;
                                        size = 3;
                                        ncr_size = 3;
                                        cp = 0;
                                    }
                                } else if c.is_ascii_digit() {
                                    ncr = 10;
                                    size = 2;
                                    ncr_size = 2;
                                    cp = 0;
                                }
                            }
                        } else if let Some((text, len)) = find_entity(&input[i + 1..], true) {
                            skip = len + 1;
                            repl = Some(text);
                            break;
                        }
                    }
                    0 => {
                        skip = 1;
                        repl = Some("\u{FFFD}".into());
                        break;
                    }
                    b'\r' => {
                        skip = 1;
                        if input.get(i + 1) != Some(&b'\n') {
                            repl = Some("\n".into());
                        }
                        break;
                    }
                    c if c >= 0x80 => size = utf8_len(c).min(avail),
                    _ => {}
                }
                i += size;
            }
            if ncr_size > 0 {
                skip = ncr_size;
                i -= ncr_size;
                repl = Some(code_point(cp));
            }
            out.extend_from_slice(&input[chunk..i]);
            self.pos = i + skip;
            if let Some(r) = repl {
                out.extend_from_slice(r.as_bytes());
            }
            if term_skip.is_some() {
                break;
            }
        }
        self.pos = (self.pos + term_skip.unwrap_or(0)).min(input.len());
        String::from_utf8_lossy(&out).into_owned()
    }

    /// `htmlParseCharData` (not partial): text up to the next markup, or the
    /// raw text up to the end tag of the current element.
    fn parse_char_data(&mut self) {
        let input = self.input;
        let mut mode = self.mode;
        let mut complete = false;
        loop {
            let chunk = self.pos;
            let mut i = chunk;
            let mut skip = 0;
            let mut repl: Option<String> = None;
            let mut ncr = 0u32;
            let mut ncr_size = 0usize;
            let mut cp = 0u32;
            let mut done = false;
            loop {
                let avail = input.len() - i;
                if avail == 0 {
                    done = true;
                    break;
                }
                let cur = input[i];
                let mut size = 1;
                if ncr != 0 {
                    let lc = cur | 0x20;
                    let digit = if cur.is_ascii_digit() {
                        u32::from(cur - b'0')
                    } else if ncr == 16 && (b'a'..=b'f').contains(&lc) {
                        u32::from(lc - b'a') + 10
                    } else {
                        if cur == b';' {
                            i += 1;
                            ncr_size += 1;
                        }
                        break;
                    };
                    cp = (cp * ncr + digit).min(0x11_0000);
                    ncr_size += 1;
                    i += 1;
                    continue;
                }
                match cur {
                    b'<' => {
                        if mode == 0 {
                            done = true;
                            complete = true;
                            break;
                        }
                        if mode != DATA_PLAINTEXT && avail > 1 {
                            let at = |k: usize| input.get(i + k).copied().unwrap_or(0);
                            let mut j = 1;
                            if mode == DATA_SCRIPT && at(j) == b'!' {
                                j += 1;
                                if j < avail && at(j) == b'-' {
                                    j += 1;
                                    if j < avail && at(j) == b'-' {
                                        mode = DATA_SCRIPT_ESC1;
                                    }
                                }
                            } else {
                                let mut solidus = false;
                                if at(j) == b'/' {
                                    j += 1;
                                    solidus = true;
                                }
                                if solidus || mode == DATA_SCRIPT_ESC1 {
                                    let name = self.name().unwrap_or("").as_bytes();
                                    let mut k = 0;
                                    while j < avail && k < name.len() && name[k] == at(j) | 0x20 {
                                        k += 1;
                                        j += 1;
                                    }
                                    if k == name.len() && j < avail {
                                        let c = at(j);
                                        if c == b'>' || c == b'/' || is_ws(c) {
                                            if mode == DATA_SCRIPT_ESC1 && !solidus {
                                                mode = DATA_SCRIPT_ESC2;
                                            } else if mode == DATA_SCRIPT_ESC2 {
                                                mode = DATA_SCRIPT_ESC1;
                                            } else {
                                                complete = true;
                                                done = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    b'-' => {
                        if (mode == DATA_SCRIPT_ESC1 || mode == DATA_SCRIPT_ESC2)
                            && input.get(i + 1) == Some(&b'-')
                            && input.get(i + 2) == Some(&b'>')
                        {
                            mode = DATA_SCRIPT;
                        }
                    }
                    b'&' if mode == 0 || mode == DATA_RCDATA => {
                        if input.get(i + 1) == Some(&b'#') {
                            let j = i + 2;
                            if let Some(&c) = input.get(j) {
                                if c | 0x20 == b'x' {
                                    if input.get(j + 1).is_some_and(u8::is_ascii_hexdigit) {
                                        ncr = 16;
                                        size = 3;
                                        ncr_size = 3;
                                        cp = 0;
                                    }
                                } else if c.is_ascii_digit() {
                                    ncr = 10;
                                    size = 2;
                                    ncr_size = 2;
                                    cp = 0;
                                }
                            }
                        } else if let Some((text, len)) = find_entity(&input[i + 1..], false) {
                            skip = len + 1;
                            repl = Some(text);
                            break;
                        }
                    }
                    0 => {
                        skip = 1;
                        repl = Some("\u{FFFD}".into());
                        break;
                    }
                    b'\r' => {
                        skip = 1;
                        if input.get(i + 1) != Some(&b'\n') {
                            repl = Some("\n".into());
                        }
                        break;
                    }
                    c if c >= 0x80 => size = utf8_len(c).min(avail),
                    _ => {}
                }
                i += size;
            }
            if ncr_size > 0 {
                skip = ncr_size;
                i -= ncr_size;
                repl = Some(code_point(cp));
            }
            if i > chunk {
                self.pos = i;
                self.char_data_callback(&input[chunk..i], mode);
            }
            self.pos = i + skip;
            if let Some(r) = repl {
                self.char_data_callback(r.as_bytes(), mode);
            }
            if done {
                break;
            }
        }
        self.mode = if complete { 0 } else { mode };
    }

    /// `htmlParseComment` (the comment itself is dropped).
    fn parse_comment(&mut self, bogus: bool) {
        if bogus {
            self.parse_data(Mask::Gt, false, false);
            if self.cur() == b'>' {
                self.pos += 1;
            }
        } else if self.cur() == b'>' {
            self.pos += 1;
        } else if self.cur() == b'-' && self.nxt(1) == b'>' {
            self.pos += 2;
        } else {
            self.parse_data(Mask::Dash, true, false);
        }
    }

    /// `htmlParseDoctypeLiteral`.
    fn parse_doctype_literal(&mut self) -> bool {
        let quote = self.cur();
        let mask = match quote {
            b'"' => Mask::DoubleQuoteGt,
            b'\'' => Mask::SingleQuoteGt,
            _ => return false,
        };
        self.pos += 1;
        self.parse_data(mask, false, false);
        if self.cur() == quote {
            self.pos += 1;
        }
        true
    }

    /// `htmlParseDocTypeDecl` (the DTD does not change the tree).
    fn parse_doctype(&mut self) {
        self.pos += 9;
        self.skip_blanks();
        if !self.at_end() && self.cur() != b'>' {
            self.parse_data(Mask::WsGt, false, false);
            self.skip_blanks();
        }
        let word = |p: &Self, w: &[u8]| w.iter().enumerate().all(|(k, c)| p.upp(k) == *c);
        if word(self, b"PUBLIC") {
            self.pos += 6;
            self.skip_blanks();
            if self.parse_doctype_literal() {
                self.skip_blanks();
                self.parse_doctype_literal();
            }
        } else if word(self, b"SYSTEM") {
            self.pos += 6;
            self.skip_blanks();
            self.parse_doctype_literal();
        }
        // -- htmlSkipBogusDoctype --
        while !self.at_end() {
            let c = self.cur();
            self.pos += 1;
            if c == b'>' {
                break;
            }
        }
    }

    /// `htmlParseAttribute`.
    fn parse_attribute(&mut self) -> (String, Option<String>) {
        let name = self.parse_html_name(true);
        self.skip_blanks();
        let mut value = None;
        if self.cur() == b'=' {
            self.pos += 1;
            self.skip_blanks();
            value = Some(match self.cur() {
                b'"' => {
                    self.pos += 1;
                    let v = self.parse_data(Mask::DoubleQuote, false, true);
                    if self.cur() == b'"' {
                        self.pos += 1;
                    }
                    v
                }
                b'\'' => {
                    self.pos += 1;
                    let v = self.parse_data(Mask::SingleQuote, false, true);
                    if self.cur() == b'\'' {
                        self.pos += 1;
                    }
                    v
                }
                _ => self.parse_data(Mask::WsGt, false, true),
            });
        }
        (name, value)
    }

    /// The attributes of a tag, up to `>` or `/>` (not consumed).
    fn parse_attributes(&mut self) -> Vec<(String, Option<String>)> {
        let mut attrs: Vec<(String, Option<String>)> = Vec::new();
        self.skip_blanks();
        while !self.at_end() && self.cur() != b'>' && !(self.cur() == b'/' && self.nxt(1) == b'>') {
            if self.cur() == b'/' {
                self.pos += 1;
                self.skip_blanks();
                continue;
            }
            let (name, value) = self.parse_attribute();
            if !attrs.iter().any(|(k, _)| *k == name) {
                attrs.push((name, value));
            }
            self.skip_blanks();
        }
        attrs
    }

    /// `htmlParseStartTag`.
    fn parse_start_tag(&mut self) {
        self.mode = 0;
        self.pos += 1;
        let name = self.parse_html_name(false);
        self.auto_close(&name);
        self.check_implied(&name);
        let mut discard = false;
        if !self.stack.is_empty() && name == "html" {
            discard = true;
            self.depth += 1;
        }
        if self.stack.len() != 1 && name == "head" {
            discard = true;
            self.depth += 1;
        }
        if name == "body" {
            for _ in self.stack.iter().filter(|(n, _)| n == "body") {
                discard = true;
                self.depth += 1;
            }
        }
        let attrs = self.parse_attributes();
        if self.at_end() {
            return;
        }
        if !discard {
            self.start_element(&name, attrs);
        }
    }

    /// `htmlParseEndTag`.
    fn parse_end_tag(&mut self) {
        self.mode = 0;
        self.pos += 2;
        if self.at_end() {
            self.start_char_data();
            self.characters(b"</");
            return;
        }
        if self.cur() == b'>' {
            self.pos += 1;
            return;
        }
        if !self.cur().is_ascii_alphabetic() {
            self.parse_comment(true);
            return;
        }
        let name = self.parse_html_name(false);
        self.parse_attributes();
        if self.cur() == b'>' {
            self.pos += 1;
        } else if self.cur() == b'/' && self.nxt(1) == b'>' {
            self.pos += 2;
        } else {
            return;
        }
        if self.depth > 0 && matches!(name.as_str(), "html" | "body" | "head") {
            self.depth -= 1;
            return;
        }
        if !self.stack.iter().any(|(n, _)| *n == name) {
            return;
        }
        self.auto_close_on_close(&name);
        if self.name() == Some(name.as_str()) {
            self.end_element();
        }
    }

    /// `htmlParseElementInternal`.
    fn parse_element(&mut self) {
        self.parse_start_tag();
        let Some(name) = self.name().map(str::to_owned) else { return };
        if self.cur() == b'/' && self.nxt(1) == b'>' {
            self.pos += 2;
            self.end_element();
            return;
        }
        if self.cur() != b'>' {
            return;
        }
        self.pos += 1;
        if EMPTY.contains(&name.as_str()) {
            self.end_element();
            return;
        }
        self.mode = data_mode(&name);
    }

    /// `htmlParseContent`.
    fn parse_content(&mut self) {
        while !self.at_end() {
            if self.mode == 0 && self.cur() == b'<' {
                let next = self.nxt(1);
                if next == b'/' {
                    self.parse_end_tag();
                } else if next == b'!' {
                    if (2..9).all(|k| self.upp(k) == b"  DOCTYPE"[k]) {
                        self.parse_doctype();
                    } else if self.nxt(2) == b'-' && self.nxt(3) == b'-' {
                        self.pos += 4;
                        self.parse_comment(false);
                    } else {
                        self.pos += 2;
                        self.parse_comment(true);
                    }
                } else if next == b'?' {
                    self.pos += 1;
                    self.parse_comment(true);
                } else if next.is_ascii_alphabetic() {
                    self.parse_element();
                } else {
                    self.start_char_data();
                    self.characters(b"<");
                    self.pos += 1;
                }
            } else {
                self.parse_char_data();
            }
        }
        self.auto_close_on_end();
    }

    /// `htmlParseDocument`.
    fn parse_document(&mut self) {
        if self.input.starts_with("\u{FEFF}".as_bytes()) {
            self.pos = 3;
        }
        self.skip_blanks();
        self.parse_prolog_comments();
        if self.cur() == b'<'
            && self.nxt(1) == b'!'
            && (2..9).all(|k| self.upp(k) == b"  DOCTYPE"[k])
        {
            self.parse_doctype();
        }
        self.skip_blanks();
        self.parse_prolog_comments();
        self.parse_content();
    }

    fn parse_prolog_comments(&mut self) {
        while self.cur() == b'<' {
            if self.nxt(1) == b'!' && self.nxt(2) == b'-' && self.nxt(3) == b'-' {
                self.pos += 4;
                self.parse_comment(false);
            } else if self.nxt(1) == b'?' {
                self.pos += 1;
                self.parse_comment(true);
            } else {
                break;
            }
            self.skip_blanks();
        }
    }
}

/// Parses `html` as `lxml.etree.fromstring(html, HTMLParser(remove_comments=True,
/// remove_pis=True))` reads it.
pub(crate) fn parse(html: &str) -> Dom {
    let mut parser = Parser {
        input: html.as_bytes(),
        pos: 0,
        stack: Vec::new(),
        dom: Dom::default(),
        insert: 1,
        depth: 0,
        mode: 0,
    };
    parser.parse_document();
    parser.dom
}
