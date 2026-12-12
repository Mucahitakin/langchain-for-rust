//! Python-Markdown 3.11.4 with the extensions `partition_md` uses
//! (`tables` and `fenced_code`), as `markdown.markdown(text)` runs it:
//! the preprocessors and the block parser. The HTML preprocessor is in
//! [`super::markdown_html`], the inline patterns, tree processors and the
//! serializer are in [`super::markdown_inline`].

use std::collections::HashMap;
use std::sync::OnceLock;

use fancy_regex::{Captures, Regex, RegexBuilder};

use super::super::unstructured_elements::{is_py_space, py_strip};
use super::markdown_html;
use super::markdown_inline::{self, Inline};

pub(super) const STX: char = '\u{2}';
pub(super) const ETX: char = '\u{3}';

/// `tab_length`
const TAB: &str = "    ";

/// The nesting at which Python nears its recursion limit, where lists and
/// quotes are no longer recognized (three frames for each level).
const MAX_DEPTH: usize = 270;

/// A compiled pattern, made on first use.
macro_rules! pattern {
    ($pattern:expr) => {{
        static RE: std::sync::OnceLock<Option<fancy_regex::Regex>> = std::sync::OnceLock::new();
        RE.get_or_init(|| $crate::document_loaders::unstructured_auto::markdown::compile($pattern))
            .as_ref()
    }};
}
pub(super) use pattern;

pub(super) fn compile(pattern: &str) -> Option<Regex> {
    RegexBuilder::new(pattern).backtrack_limit(100_000_000).build().ok()
}

/// `pattern.search(text, at)`
pub(super) fn search<'t>(
    re: Option<&Regex>,
    text: &'t str,
    at: usize,
) -> Option<Captures<'t, str>> {
    re?.captures_from_pos(text, at).ok().flatten()
}

/// The start and end of a group.
pub(super) fn span(captures: &Captures<'_, str>, group: usize) -> (usize, usize) {
    captures.get(group).map_or((0, 0), |m| (m.start(), m.end()))
}

pub(super) fn group<'t>(captures: &Captures<'t, str>, group: usize) -> Option<&'t str> {
    captures.get(group).map(|m| m.as_str())
}

/// `util.BLOCK_LEVEL_ELEMENTS`
const BLOCK_LEVEL: &[&str] = &[
    "address",
    "article",
    "aside",
    "blockquote",
    "details",
    "div",
    "dl",
    "fieldset",
    "figcaption",
    "figure",
    "footer",
    "form",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hgroup",
    "hr",
    "main",
    "menu",
    "nav",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "ul",
    "canvas",
    "colgroup",
    "dd",
    "body",
    "dt",
    "group",
    "html",
    "iframe",
    "li",
    "legend",
    "math",
    "map",
    "noscript",
    "output",
    "object",
    "option",
    "progress",
    "script",
    "style",
    "summary",
    "tbody",
    "td",
    "textarea",
    "tfoot",
    "th",
    "thead",
    "tr",
    "video",
    "center",
];

pub(super) fn is_block_level(tag: &str) -> bool {
    BLOCK_LEVEL.contains(&tag.to_lowercase().trim_end_matches('/'))
}

/// The class of a Python string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Kind {
    #[default]
    Plain,
    /// `AtomicString`: not looked at by the inline patterns.
    Atomic,
    /// `EvaluatedText`: emphasis in it is already resolved.
    Evaluated,
}

/// The text or tail of an element.
#[derive(Debug, Clone, Default)]
pub(super) struct Text {
    pub value: String,
    pub kind: Kind,
}

impl Text {
    pub(super) fn plain(value: impl Into<String>) -> Self {
        Self { value: value.into(), kind: Kind::Plain }
    }

    pub(super) fn atomic(value: impl Into<String>) -> Self {
        Self { value: value.into(), kind: Kind::Atomic }
    }
}

/// An element of the tree.
#[derive(Debug, Default)]
pub(super) struct Node {
    pub tag: String,
    pub attributes: Vec<(&'static str, String)>,
    pub text: Option<Text>,
    pub tail: Option<Text>,
    pub children: Vec<usize>,
}

/// Every element, by its index.
#[derive(Debug, Default)]
pub(super) struct Tree(pub Vec<Node>);

impl Tree {
    pub(super) fn element(&mut self, tag: &str) -> usize {
        self.0.push(Node { tag: tag.to_owned(), ..Node::default() });
        self.0.len() - 1
    }

    fn sub_element(&mut self, parent: usize, tag: &str) -> usize {
        let id = self.element(tag);
        self.0[parent].children.push(id);
        id
    }

    fn last_child(&self, parent: usize) -> Option<usize> {
        self.0[parent].children.last().copied()
    }

    fn tag(&self, id: usize) -> &str {
        &self.0[id].tag
    }

    fn text(&self, id: usize) -> &str {
        self.0[id].text.as_ref().map_or("", |t| &t.value)
    }

    fn set_text(&mut self, id: usize, text: impl Into<String>) {
        self.0[id].text = Some(Text::plain(text));
    }
}

/// A link reference: its address and title.
pub(super) type Reference = (String, Option<String>);

/// What the parts of `Markdown` share.
#[derive(Debug, Default)]
pub(super) struct Shared {
    /// `htmlStash.rawHtmlBlocks`
    pub stash: Vec<String>,
    pub references: HashMap<String, Reference>,
}

impl Shared {
    /// `htmlStash.store`
    pub(super) fn store(&mut self, html: String) -> String {
        self.stash.push(html);
        format!("{STX}wzxhzdk:{}{ETX}", self.stash.len() - 1)
    }
}

/// `util.code_escape`
pub(super) fn code_escape(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

pub(super) fn py_rstrip(text: &str) -> &str {
    text.trim_end_matches(is_py_space)
}

fn py_lstrip(text: &str) -> &str {
    text.trim_start_matches(is_py_space)
}

/// `NormalizeWhitespace`
fn normalize(source: &str) -> String {
    let source = source.replace([STX, ETX], "").replace("\r\n", "\n").replace('\r', "\n");
    let mut out = String::with_capacity(source.len() + 2);
    let mut column = 0;
    for c in source.chars().chain("\n\n".chars()) {
        match c {
            '\t' => {
                let width = 4 - column % 4;
                out.push_str(&TAB[..width]);
                column += width;
            }
            '\n' => {
                out.push(c);
                column = 0;
            }
            _ => {
                out.push(c);
                column += 1;
            }
        }
    }
    let mut lines: Vec<&str> = out.split('\n').collect();
    let last = lines.len() - 1;
    // -- a line of spaces after a line break, and not the last one, is empty --
    for line in lines.iter_mut().take(last).skip(1) {
        if line.bytes().all(|b| b == b' ') {
            *line = "";
        }
    }
    lines.join("\n")
}

/// The language of `{...}` after a fence (the first class), `None` when
/// `get_attrs_and_remainder` leaves a remainder.
fn fence_attributes(attributes: &str) -> Option<String> {
    let token = pattern!(r#"\A(?:([^ =}]+=".*?")|([^ =}]+='.*?')|([^ =}]+=[^ =}]+)|([^ =}]+)| )"#);
    let mut rest = attributes;
    let mut language = None;
    while !rest.is_empty() {
        let found = search(token, rest, 0)?;
        if let Some(word) = group(&found, 4).and_then(|w| w.strip_prefix('.')) {
            language.get_or_insert_with(|| word.to_owned());
        }
        rest = &rest[span(&found, 0).1..];
    }
    Some(language.unwrap_or_default())
}

/// `FencedBlockPreprocessor`
fn fenced_code(text: &str, shared: &mut Shared) -> String {
    let fence = pattern!(concat!(
        r"(?ms)(?P<fence>^(?:~{3,}|`{3,}))[ ]*",
        r"((\{(?P<attrs>[^\n]*)\})|",
        r"(\.?(?P<lang>[\w#.+-]*)[ ]*)?",
        r#"(hl_lines=(?P<quot>"|')(?P<hl_lines>.*?)(?P=quot)[ ]*)?)"#,
        r"\n(?P<code>.*?)(?<=\n)(?P=fence)[ ]*$"
    ));
    let mut out = String::new();
    let (mut last, mut index) = (0, 0);
    while let Some(m) = search(fence, text, index) {
        let (start, end) = span(&m, 0);
        let named = |name: &str| m.name(name).map(|g| g.as_str()).filter(|s| !s.is_empty());
        let language = if let Some(attributes) = m.name("attrs").filter(|a| !a.as_str().is_empty())
        {
            match fence_attributes(attributes.as_str()) {
                Some(language) => language,
                None => {
                    index = attributes.end();
                    continue;
                }
            }
        } else {
            named("lang").unwrap_or_default().to_owned()
        };
        let class = if language.is_empty() {
            String::new()
        } else {
            format!(" class=\"language-{}\"", markdown_inline::escape_attribute(&language))
        };
        let code = code_escape(named("code").unwrap_or_default()).replace('"', "&quot;");
        let placeholder = shared.store(format!("<pre><code{class}>{code}</code></pre>"));
        out.push_str(&text[last..start]);
        out.push_str(&format!("\n{placeholder}\n"));
        (index, last) = (end, end);
    }
    out.push_str(&text[last..]);
    out
}

/// The states of the block parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Detabbed,
    List,
    LooseList,
    BlockQuote,
}

/// `\d`
fn is_digit(c: char) -> bool {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    c.is_ascii_digit()
        || (!c.is_ascii()
            && search(RE.get_or_init(|| compile(r"\d")).as_ref(), c.encode_utf8(&mut [0; 4]), 0)
                .is_some())
}

/// A list item line: whether it is ordered, and its text. `indent` is the
/// range of spaces allowed before the marker.
fn list_item(line: &str, indent: std::ops::RangeInclusive<usize>) -> Option<(bool, &str)> {
    let line = line.split('\n').next().unwrap_or_default();
    let rest = line.trim_start_matches(' ');
    if !indent.contains(&(line.len() - rest.len())) {
        return None;
    }
    let digits = rest.trim_start_matches(is_digit);
    let (ordered, after) = if digits.len() < rest.len() {
        (true, digits.strip_prefix('.')?)
    } else {
        (false, rest.strip_prefix(['*', '+', '-'])?)
    };
    let text = after.trim_start_matches(' ');
    (text.len() < after.len()).then_some((ordered, text))
}

struct Blocks<'a> {
    tree: Tree,
    state: Vec<State>,
    shared: &'a mut Shared,
    depth: usize,
    /// Whether the table `is_table` found has borders, and its second row.
    borders: bool,
    separator: Vec<String>,
}

/// `detab`: the indented lines without their indent, and the rest.
fn detab(text: &str) -> (String, String) {
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out = Vec::new();
    for line in &lines {
        if let Some(rest) = line.strip_prefix(TAB) {
            out.push(rest);
        } else if py_strip(line).is_empty() {
            out.push("");
        } else {
            break;
        }
    }
    (out.join("\n"), lines[out.len()..].join("\n"))
}

/// `looseDetab`
fn loose_detab(text: &str, level: usize) -> String {
    let indent = TAB.repeat(level);
    text.split('\n')
        .map(|line| line.strip_prefix(indent.as_str()).unwrap_or(line))
        .collect::<Vec<_>>()
        .join("\n")
}

fn is_list(tag: &str) -> bool {
    tag == "ul" || tag == "ol"
}

/// `RE_END_BORDER`: the row without its last border.
fn strip_end_border(row: &str) -> Option<&str> {
    let before = row.strip_suffix('|')?;
    let slashes = before.len() - before.trim_end_matches('\\').len();
    (slashes % 2 == 0).then(|| &before[..before.len() - slashes])
}

/// `TableProcessor._split`
fn split_row(row: &str) -> Vec<String> {
    let bytes = row.as_bytes();
    let run = |at: usize| bytes[at..].iter().take_while(|b| **b == b'`').count();
    let (mut pipes, mut ticks) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if bytes.get(i + 1) == Some(&b'\\') => i += 2,
            b'\\' if bytes.get(i + 1) == Some(&b'`') => {
                let count = run(i + 1);
                // -- (ticks, start, end, escaped) --
                ticks.push((count, i, i + count, 1));
                i += 1 + count;
            }
            b'\\' if bytes.get(i + 1) == Some(&b'|') => i += 2,
            b'`' => {
                let count = run(i);
                ticks.push((count, i, i + count - 1, 0));
                i += count;
            }
            b'|' => {
                pipes.push(i);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let mut regions = Vec::new();
    let mut at = 0;
    while let Some(&(count, start, _, escaped)) = ticks.get(at) {
        let size = count - escaped;
        match ticks[at + 1..].iter().position(|t| t.0 == size) {
            Some(index) if size > 0 => {
                regions.push((start, ticks[at + 1 + index].2));
                at += index + 2;
            }
            _ => at += 1,
        }
    }
    let mut out = Vec::new();
    let mut last = 0;
    for pipe in pipes {
        if !regions.iter().any(|(start, end)| (*start..=*end).contains(&pipe)) {
            out.push(row[last..pipe].to_owned());
            last = pipe + 1;
        }
    }
    out.push(row[last..].to_owned());
    out
}

impl Blocks<'_> {
    fn is_state(&self, state: State) -> bool {
        self.state.last() == Some(&state)
    }

    fn parse_chunk(&mut self, parent: usize, text: &str) {
        self.parse_blocks(parent, text.split("\n\n").map(str::to_owned).collect());
    }

    /// `parseBlocks`
    fn parse_blocks(&mut self, parent: usize, mut blocks: Vec<String>) {
        // -- the next block is the last one of the vector --
        blocks.reverse();
        self.depth += 1;
        while let Some(block) = blocks.pop() {
            self.parse_block(parent, &block, &mut blocks);
        }
        self.depth -= 1;
    }

    fn parse_block(&mut self, parent: usize, block: &str, blocks: &mut Vec<String>) {
        let deep = self.depth >= MAX_DEPTH;
        let last = self.tree.last_child(parent);
        if block.is_empty() || block.starts_with('\n') {
            return self.empty(last, block, blocks);
        }
        if block.starts_with(TAB) {
            let in_list = self.tree.tag(parent) == "li"
                || last.is_some_and(|child| is_list(self.tree.tag(child)));
            if !self.is_state(State::Detabbed) && !deep && in_list {
                return self.list_indent(parent, block);
            }
            return self.code(parent, last, block, blocks);
        }
        if self.is_table(block) {
            return self.table(parent, block);
        }
        if (block.starts_with('#') || block.contains("\n#"))
            && self.hash_header(parent, block, blocks)
        {
            return;
        }
        let setext = pattern!(r"\A.*?\n(?:=+|-+)[ ]*(?:\n|\z)");
        if search(setext, block, 0).is_some() {
            let mut lines = block.splitn(3, '\n');
            let title = lines.next().unwrap_or_default();
            let first = lines.next().unwrap_or_default().starts_with('=');
            let header = self.tree.sub_element(parent, if first { "h1" } else { "h2" });
            self.tree.set_text(header, py_strip(title));
            if let Some(rest) = lines.next() {
                blocks.push(rest.to_owned());
            }
            return;
        }
        let rule = pattern!(concat!(
            r"(?m)^[ ]{0,3}(?=(?P<a>(-+[ ]{0,2}){3,}|(_+[ ]{0,2}){3,}|(\*+[ ]{0,2}){3,}))",
            r"(?P=a)[ ]*$"
        ));
        if let Some(m) = search(rule, block, 0) {
            let (start, end) = span(&m, 0);
            let before = block[..start].trim_end_matches('\n');
            if !before.is_empty() {
                self.parse_blocks(parent, vec![before.to_owned()]);
            }
            self.tree.sub_element(parent, "hr");
            let after = block[end..].trim_start_matches('\n');
            if !after.is_empty() {
                blocks.push(after.to_owned());
            }
            return;
        }
        if !deep && let Some((ordered, _)) = list_item(block, 0..=3) {
            return self.list(parent, last, block, if ordered { "ol" } else { "ul" });
        }
        if !deep && self.quote(parent, block) {
            return;
        }
        if self.references(block, blocks) {
            return;
        }
        self.paragraph(parent, block);
    }

    /// `HashHeaderProcessor`: whether the block has a header.
    fn hash_header(&mut self, parent: usize, block: &str, blocks: &mut Vec<String>) -> bool {
        let hash = pattern!(
            r"(?:\A|\n)(?P<level>#{1,6})(?P<header>(?:\\.|[^\\#]|#+(?=[^#\n]))*?)#*(?:\n|\z)"
        );
        let Some(m) = search(hash, block, 0) else { return false };
        let (start, end) = span(&m, 0);
        if start > 0 {
            self.parse_blocks(parent, vec![block[..start].to_owned()]);
        }
        let level = group(&m, 1).map_or(1, str::len);
        let header = self.tree.sub_element(parent, &format!("h{level}"));
        self.tree.set_text(header, py_strip(group(&m, 2).unwrap_or_default()));
        if end < block.len() {
            let after = &block[end..];
            blocks.push(if self.is_state(State::LooseList) {
                loose_detab(after, 1)
            } else {
                after.to_owned()
            });
        }
        true
    }

    /// `BlockQuoteProcessor`: whether the block has a quote.
    fn quote(&mut self, parent: usize, block: &str) -> bool {
        let quote = pattern!(r"(\A|\n)[ ]{0,3}>[ ]?(.*)");
        let Some(m) = search(quote, block, 0) else { return false };
        let start = span(&m, 0).0;
        self.parse_blocks(parent, vec![block[..start].to_owned()]);
        let clean = |line| {
            let rest = str::trim_start_matches(line, ' ');
            if py_strip(line) == ">" {
                ""
            } else if line.len() - rest.len() <= 3
                && let Some(quoted) = rest.strip_prefix('>')
            {
                quoted.strip_prefix(' ').unwrap_or(quoted)
            } else {
                line
            }
        };
        let text = block[start..].split('\n').map(clean).collect::<Vec<&str>>().join("\n");
        let quote = match self.tree.last_child(parent) {
            Some(child) if self.tree.tag(child) == "blockquote" => child,
            _ => self.tree.sub_element(parent, "blockquote"),
        };
        self.state.push(State::BlockQuote);
        self.parse_chunk(quote, &text);
        self.state.pop();
        true
    }

    /// The `code` of a `pre` that holds one.
    fn code_of(&self, element: Option<usize>) -> Option<usize> {
        let pre = element.filter(|e| self.tree.tag(*e) == "pre")?;
        self.tree.0[pre].children.first().copied().filter(|c| self.tree.tag(*c) == "code")
    }

    /// `EmptyBlockProcessor`
    fn empty(&mut self, last: Option<usize>, block: &str, blocks: &mut Vec<String>) {
        let filler = match block.strip_prefix('\n') {
            Some(rest) => {
                if !rest.is_empty() {
                    blocks.push(rest.to_owned());
                }
                "\n"
            }
            None => "\n\n",
        };
        if let Some(code) = self.code_of(last) {
            let text = format!("{}{filler}", self.tree.text(code));
            self.tree.0[code].text = Some(Text::atomic(text));
        }
    }

    /// `CodeBlockProcessor`
    fn code(&mut self, parent: usize, last: Option<usize>, block: &str, blocks: &mut Vec<String>) {
        let (block, rest) = detab(block);
        let block = code_escape(py_rstrip(&block));
        let (code, text) = match self.code_of(last) {
            Some(code) => (code, format!("{}\n{block}\n", self.tree.text(code))),
            None => {
                let pre = self.tree.sub_element(parent, "pre");
                (self.tree.sub_element(pre, "code"), format!("{block}\n"))
            }
        };
        self.tree.0[code].text = Some(Text::atomic(text));
        if !rest.is_empty() {
            blocks.push(rest);
        }
    }

    /// Moves the text of a list item into a paragraph of its own.
    fn text_to_paragraph(&mut self, item: usize) {
        if !self.tree.text(item).is_empty() {
            let paragraph = self.tree.element("p");
            self.tree.0[paragraph].text = self.tree.0[item].text.replace(Text::plain(""));
            self.tree.0[item].children.insert(0, paragraph);
        }
    }

    /// `ListIndentProcessor`
    fn list_indent(&mut self, parent: usize, block: &str) {
        let indent = (block.len() - block.trim_start_matches(' ').len()) / 4;
        let mut level = usize::from(self.is_state(State::List));
        let mut sibling = parent;
        while indent > level {
            let Some(child) = self.tree.last_child(sibling) else { break };
            let tag = self.tree.tag(child);
            if is_list(tag) {
                level += 1;
            } else if tag != "li" {
                break;
            }
            sibling = child;
        }
        let block = loose_detab(block, level);
        self.state.push(State::Detabbed);
        let last = self.tree.last_child(sibling);
        if self.tree.tag(parent) == "li" {
            let target = match self.tree.last_child(parent) {
                Some(child) if is_list(self.tree.tag(child)) => child,
                _ => parent,
            };
            self.parse_blocks(target, vec![block]);
        } else if self.tree.tag(sibling) == "li" {
            self.parse_blocks(sibling, vec![block]);
        } else if let Some(item) = last.filter(|child| self.tree.tag(*child) == "li") {
            self.text_to_paragraph(item);
            self.parse_chunk(item, &block);
        } else {
            let item = self.tree.sub_element(sibling, "li");
            self.parse_blocks(item, vec![block]);
        }
        self.state.pop();
    }

    /// `OListProcessor` and `UListProcessor`
    fn list(&mut self, parent: usize, last: Option<usize>, block: &str, tag: &str) {
        let mut items: Vec<String> = Vec::new();
        for line in block.split('\n') {
            if let Some((_, text)) = list_item(line, 0..=3) {
                items.push(text.to_owned());
                continue;
            }
            let nested = list_item(line, 4..=7).is_some();
            match items.last_mut() {
                Some(item) if !nested || item.starts_with(TAB) => {
                    item.push('\n');
                    item.push_str(line);
                }
                _ => items.push(line.to_owned()),
            }
        }
        let mut items = items.into_iter();
        let list = if let Some(list) = last.filter(|child| is_list(self.tree.tag(*child))) {
            // -- a list after a blank line: a loose item --
            if let Some(item) = self.tree.last_child(list) {
                self.text_to_paragraph(item);
                let tail = self
                    .tree
                    .last_child(item)
                    .and_then(|child| self.tree.0[child].tail.as_mut())
                    .filter(|tail| !tail.value.is_empty())
                    .map(std::mem::take);
                if let Some(tail) = tail {
                    let paragraph = self.tree.sub_element(item, "p");
                    self.tree.set_text(paragraph, py_lstrip(&tail.value));
                }
            }
            let item = self.tree.sub_element(list, "li");
            self.state.push(State::LooseList);
            self.parse_blocks(item, items.next().into_iter().collect());
            self.state.pop();
            list
        } else if is_list(self.tree.tag(parent)) {
            parent
        } else {
            self.tree.sub_element(parent, tag)
        };
        self.state.push(State::List);
        for text in items {
            let item = match self.tree.last_child(list) {
                Some(item) if text.starts_with(TAB) => item,
                _ => self.tree.sub_element(list, "li"),
            };
            self.parse_blocks(item, vec![text]);
        }
        self.state.pop();
    }

    /// `ReferenceProcessor`: whether the block defines link references.
    fn references(&mut self, block: &str, blocks: &mut Vec<String>) -> bool {
        let reference = pattern!(concat!(
            r"(?m)^[ ]{0,3}\[([^\[\]]*)\]:[ ]*(?:\n[ ]*)?([^\s]+)[ ]*",
            r#"(?:\n[ ]*)?((["'])(.*)\4[ ]*|\((.*)\)[ ]*)?$"#
        ));
        let Some(first) = search(reference, block, 0) else { return false };
        let start = span(&first, 0).0;
        let mut end = start;
        let mut found = Some(first);
        while let Some(m) = found {
            let (from, to) = span(&m, 0);
            let gap = block.get(end..from).unwrap_or_default();
            if from > start
                && (!gap.trim_matches('\n').is_empty() || block[from..to].contains('\n'))
            {
                break;
            }
            let id = py_strip(group(&m, 1).unwrap_or_default()).to_lowercase();
            let link = group(&m, 2).unwrap_or_default();
            let link = link.trim_start_matches('<').trim_end_matches('>');
            let title = group(&m, 5).filter(|t| !t.is_empty()).or_else(|| group(&m, 6));
            self.shared.references.insert(id, (link.to_owned(), title.map(str::to_owned)));
            end = to;
            found = search(reference, block, to);
        }
        if !py_strip(&block[end..]).is_empty() {
            blocks.push(block[end..].trim_start_matches('\n').to_owned());
        }
        if !py_strip(&block[..start]).is_empty() {
            blocks.push(block[..start].trim_end_matches('\n').to_owned());
        }
        true
    }

    /// `ParagraphProcessor`
    fn paragraph(&mut self, parent: usize, block: &str) {
        if py_strip(block).is_empty() {
            return;
        }
        if !self.is_state(State::List) {
            let paragraph = self.tree.sub_element(parent, "p");
            self.tree.set_text(paragraph, py_lstrip(block));
        } else if let Some(sibling) = self.tree.last_child(parent) {
            let tail = self.tree.0[sibling].tail.as_ref().map_or("", |t| &t.value);
            let tail = format!("{tail}\n{block}");
            self.tree.0[sibling].tail = Some(Text::plain(tail));
        } else if self.tree.text(parent).is_empty() {
            self.tree.set_text(parent, py_lstrip(block));
        } else {
            let text = format!("{}\n{block}", self.tree.text(parent));
            self.tree.set_text(parent, text);
        }
    }

    /// `TableProcessor._split_row`
    fn split_row(&self, row: &str) -> Vec<String> {
        if !self.borders {
            return split_row(row);
        }
        let row = row.strip_prefix('|').unwrap_or(row);
        split_row(strip_end_border(row).unwrap_or(row))
    }

    /// `TableProcessor.test`
    fn is_table(&mut self, block: &str) -> bool {
        let mut lines = block.split('\n').map(|line| line.trim_matches(' '));
        let (Some(header), Some(second)) = (lines.next(), lines.next()) else { return false };
        let bordered = |row: &str| row.starts_with('|') || strip_end_border(row).is_some();
        self.borders = bordered(header);
        let columns = self.split_row(header).len();
        if columns < 2 && !(self.borders && bordered(second) && lines.all(bordered)) {
            return false;
        }
        let separator = self.split_row(second);
        let found = separator.len() == columns
            && separator.iter().all(|cell| cell.chars().all(|c| "|:- ".contains(c)));
        if found {
            self.separator = separator;
        }
        found
    }

    fn table(&mut self, parent: usize, block: &str) {
        let align: Vec<Option<&str>> = std::mem::take(&mut self.separator)
            .iter()
            .map(|cell| {
                let cell = cell.trim_matches(' ');
                match (cell.starts_with(':'), cell.ends_with(':')) {
                    (true, true) => Some("center"),
                    (true, false) => Some("left"),
                    (false, true) => Some("right"),
                    (false, false) => None,
                }
            })
            .collect();
        let mut rows = block.split('\n').map(|row| row.trim_matches(' '));
        let table = self.tree.sub_element(parent, "table");
        let head = self.tree.sub_element(table, "thead");
        self.table_row(head, rows.next().unwrap_or_default(), &align, "th");
        let body = self.tree.sub_element(table, "tbody");
        let rows: Vec<&str> = rows.skip(1).collect();
        if rows.is_empty() {
            let row = self.tree.sub_element(body, "tr");
            for _ in &align {
                self.tree.sub_element(row, "td");
            }
        }
        for row in rows {
            self.table_row(body, row, &align, "td");
        }
    }

    fn table_row(&mut self, parent: usize, row: &str, align: &[Option<&str>], tag: &str) {
        let element = self.tree.sub_element(parent, "tr");
        let cells = self.split_row(row);
        for (i, align) in align.iter().enumerate() {
            let cell = self.tree.sub_element(element, tag);
            self.tree.set_text(cell, cells.get(i).map_or("", |c| c.trim_matches(' ')));
            if let Some(align) = align {
                self.tree.0[cell].attributes.push(("style", format!("text-align: {align};")));
            }
        }
    }
}

/// `RawHtmlPostprocessor`: the stashed HTML in place of its placeholders.
fn raw_html(text: &str, stash: &[String]) -> String {
    let placeholder = pattern!("<p>\u{2}wzxhzdk:([0-9]+)\u{3}</p>|\u{2}wzxhzdk:([0-9]+)\u{3}");
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    while let Some(m) = search(placeholder, text, last) {
        let (start, end) = span(&m, 0);
        out.push_str(&text[last..start]);
        last = end;
        let wrapped = group(&m, 1);
        let key = wrapped.or_else(|| group(&m, 2)).and_then(|k| k.parse::<usize>().ok());
        let Some(html) = key.and_then(|key| stash.get(key)) else {
            out.push_str(&text[start..end]);
            continue;
        };
        // -- `^\<\/?([^ >]+)` --
        let tag = html.strip_prefix('<').map(|rest| rest.strip_prefix('/').unwrap_or(rest));
        let name = tag.and_then(|t| t.split([' ', '>']).next()).filter(|t| !t.is_empty());
        let block = name.is_some_and(|n| n.starts_with(['!', '?', '@', '%']) || is_block_level(n));
        if wrapped.is_some() && !block {
            out.push_str(&raw_html(&format!("<p>{html}</p>"), stash));
        } else {
            out.push_str(&raw_html(html, stash));
        }
    }
    out.push_str(&text[last..]);
    out
}

/// `markdown.markdown(text, extensions=["tables", "fenced_code"])`
pub(super) fn to_html(source: &str) -> String {
    if py_strip(source).is_empty() {
        return String::new();
    }
    let mut shared = Shared::default();
    let text = fenced_code(&normalize(source), &mut shared);
    let text = markdown_html::extract(&text, &mut shared);
    let mut blocks = Blocks {
        tree: Tree::default(),
        state: Vec::new(),
        shared: &mut shared,
        depth: 0,
        borders: false,
        separator: Vec::new(),
    };
    let root = blocks.tree.element("div");
    blocks.parse_chunk(root, &text);
    let tree = blocks.tree;
    let html = Inline::new(tree, &mut shared).run(root);
    let start = html.find("<div>").map_or(0, |i| i + 5);
    let end = html.rfind("</div>").unwrap_or(html.len());
    let html = py_strip(html.get(start..end).unwrap_or_default());
    py_strip(&raw_html(html, &shared.stash).replace("\u{2}amp\u{3}", "&")).to_owned()
}

#[cfg(test)]
mod tests {
    use super::to_html;

    #[test]
    fn markdown() {
        let cases: &[(&str, &str)] = &[
            ("", ""),
            ("# Title #\ntext\nmore", "<h1>Title</h1>\n<p>text\nmore</p>"),
            ("Title\n=====\n\nSub\n---", "<h1>Title</h1>\n<h2>Sub</h2>"),
            (
                "* a\n* b\n    * c\n\n1. x\n2. y",
                "<ul>\n<li>a</li>\n<li>\n<p>b</p>\n<ul>\n<li>c</li>\n</ul>\n</li>\n<li>\n<p>x</p>\n</li>\n<li>y</li>\n</ul>",
            ),
            (
                "- a\n\n    b\n\n- c",
                "<ul>\n<li>\n<p>a</p>\n<p>b</p>\n</li>\n<li>\n<p>c</p>\n</li>\n</ul>",
            ),
            (
                "> quote\nlazy\n\n---\n\n    code <x>\n\n    more",
                "<blockquote>\n<p>quote\nlazy</p>\n</blockquote>\n<hr />\n<pre><code>code &lt;x&gt;\n\nmore\n</code></pre>",
            ),
            (
                "```rust\nlet a = 1 < 2;\n```\nafter",
                "<pre><code class=\"language-rust\">let a = 1 &lt; 2;\n</code></pre>\n<p>after</p>",
            ),
            (
                "a | b\n--|:-:\n1 | `x|y`\n2",
                "<table>\n<thead>\n<tr>\n<th>a</th>\n<th style=\"text-align: center;\">b</th>\n</tr>\n</thead>\n<tbody>\n<tr>\n<td>1</td>\n<td style=\"text-align: center;\"><code>x|y</code></td>\n</tr>\n<tr>\n<td>2</td>\n<td style=\"text-align: center;\"></td>\n</tr>\n</tbody>\n</table>",
            ),
            (
                "*em* **strong** ***both*** _a_ b_c_d **a *b* c**",
                "<p><em>em</em> <strong>strong</strong> <strong><em>both</em></strong> <em>a</em> b_c_d <strong>a <em>b</em> c</strong></p>",
            ),
            (
                "[text](http://x.y \"t\") ![alt](i.png) [ref][r] [r] [no]\n\n[r]: <http://r.s> 'T'",
                "<p><a href=\"http://x.y\" title=\"t\">text</a> <img alt=\"alt\" src=\"i.png\" /> <a href=\"http://r.s\" title=\"T\">ref</a> <a href=\"http://r.s\" title=\"T\">r</a> [no]</p>",
            ),
            (
                "<http://a.b> `co*d*e` \\*x\\* &amp; & < a  \nb",
                "<p><a href=\"http://a.b\">http://a.b</a> <code>co*d*e</code> *x* &amp; &amp; &lt; a<br />\nb</p>",
            ),
            (
                "<me@x.y>",
                "<p><a href=\"&#109;&#97;&#105;&#108;&#116;&#111;&#58;&#109;&#101;&#64;&#120;&#46;&#121;\">&#109;&#101;&#64;&#120;&#46;&#121;</a></p>",
            ),
            (
                "<div>\n*raw*\n</div>\n\nx <b>y</b> <!-- c -->",
                "<div>\n*raw*\n</div>\n\n<p>x <b>y</b> <!-- c --></p>",
            ),
            (
                "<script>\nif (a < b) {}\n</script>\n\ntail",
                "<script>\nif (a < b) {}\n</script>\n\n<p>tail</p>",
            ),
            (
                "[a **b** c](u) and *[l](v)*",
                "<p><a href=\"u\">a <strong>b</strong> c</a> and <em><a href=\"v\">l</a></em></p>",
            ),
        ];
        for (source, html) in cases {
            assert_eq!(to_html(source), *html, "{source:?}");
        }
    }
}
