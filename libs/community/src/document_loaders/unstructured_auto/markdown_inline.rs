//! The inline patterns, the tree processors and the XHTML serializer of
//! Python-Markdown.

use std::collections::{HashMap, VecDeque};

use super::super::unstructured_elements::{is_py_space, py_strip};
use super::markdown::{
    ETX, Kind, STX, Shared, Text, Tree, code_escape, group, is_block_level, pattern, py_rstrip,
    search, span,
};

/// `INLINE_PLACEHOLDER_PREFIX`
const PREFIX: &str = "\u{2}klzzwxh:";

/// `Markdown.ESCAPED_CHARS`, with the `|` of the `tables` extension.
const ESCAPED: &[char] =
    &['\\', '`', '*', '_', '{', '}', '[', ']', '(', ')', '>', '#', '+', '-', '.', '!', '|'];

/// The inline patterns by their priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pattern {
    Backtick,
    Escape,
    Reference,
    Link,
    ImageLink,
    ImageReference,
    ShortReference,
    ShortImageReference,
    Autolink,
    Automail,
    LineBreak,
    Html,
    Entity,
    Emphasis,
}

const PATTERNS: &[Pattern] = &[
    Pattern::Backtick,
    Pattern::Escape,
    Pattern::Reference,
    Pattern::Link,
    Pattern::ImageLink,
    Pattern::ImageReference,
    Pattern::ShortReference,
    Pattern::ShortImageReference,
    Pattern::Autolink,
    Pattern::Automail,
    Pattern::LineBreak,
    Pattern::Html,
    Pattern::Entity,
    Pattern::Emphasis,
];

/// What a pattern gives for a match.
enum Found {
    Element(usize),
    Text(String),
}

/// The result of `handleMatch`: the node and the range it stands for.
type Match = (Option<Found>, usize, usize);

/// A run of `*` or `_` that may still open emphasis.
#[derive(Debug, Clone, Copy)]
struct Opener {
    start: usize,
    end: usize,
    ambiguous: bool,
    /// The length of the run, and how much of it is left.
    original: usize,
    size: usize,
    /// Stands for the identity of the tuple in Python.
    id: usize,
}

/// A resolved pair of delimiters: the opening one is `start..open`, the
/// closing one `close..end`.
#[derive(Debug, Clone, Copy)]
struct Region {
    start: usize,
    open: usize,
    close: usize,
    end: usize,
    size: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Boundary {
    Ambiguous,
    End,
    Start,
}

/// The state of `DelimiterProcessor`, for `*` and `_`.
#[derive(Debug, Default)]
struct Delimiters {
    stacks: [Vec<Opener>; 2],
    regions: Vec<Region>,
    /// The elements found: the node, its range and its anchor.
    cache: Vec<(usize, usize, usize, usize)>,
    cache_index: usize,
    cache_position: usize,
    /// `self.stack`: the ends of the openers left, by their starts.
    left: Vec<(usize, usize)>,
    positions: Vec<usize>,
    searched: HashMap<(usize, usize), (usize, usize)>,
    remainder: Option<(char, char)>,
    next_id: usize,
}

const TOKENS: [u8; 2] = *b"*_";

fn token_index(byte: u8) -> Option<usize> {
    TOKENS.iter().position(|t| *t == byte)
}

fn char_before(text: &str, at: usize) -> Option<char> {
    text[..at].chars().next_back()
}

/// `\w`
fn is_word(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// The end of the run of the delimiter at `at`.
fn run_end(data: &str, at: usize) -> usize {
    let bytes = data.as_bytes();
    at + bytes[at..].iter().take_while(|b| **b == bytes[at]).count()
}

/// `boundary.match(data, at)`: `_` does not open or close emphasis in a word.
fn boundary(data: &str, at: usize, before: Option<char>) -> Option<(Boundary, usize)> {
    let token = char::from(*data.as_bytes().get(at)?);
    let end = run_end(data, at);
    let after = data[end..].chars().next();
    let smart = token == '_';
    let closes = before.is_some_and(|c| !is_py_space(c) && c != token);
    let opens = after.is_some_and(|c| !is_py_space(c));
    let starts = opens && !(smart && before.is_some_and(is_word));
    let ends = closes && !(smart && after.is_some_and(is_word));
    let kind = if closes && starts && ends {
        Boundary::Ambiguous
    } else if ends {
        Boundary::End
    } else if starts {
        Boundary::Start
    } else {
        return None;
    };
    Some((kind, end))
}

impl Delimiters {
    /// `reset`
    fn reset(&mut self) {
        let next_id = self.next_id;
        *self = Self { next_id, ..Self::default() };
    }

    fn opener(&mut self, token: usize, mut opener: Opener) {
        self.next_id += 1;
        opener.id = self.next_id;
        self.stacks[token].push(opener);
    }

    /// `search`
    fn search(&mut self, data: &str, from: usize) -> Option<(usize, Boundary, usize, usize)> {
        for (i, byte) in data.bytes().enumerate().skip(from) {
            let Some(token) = token_index(byte) else { continue };
            self.positions.push(i);
            if let Some((kind, end)) = boundary(data, i, char_before(data, i))
                && !(self.stacks[token].is_empty() && kind == Boundary::End)
            {
                return Some((token, kind, i, end));
            }
        }
        None
    }

    /// `add_region`, which drops the openers inside the region.
    fn add_region(&mut self, region: Region) {
        self.regions.push(region);
        for stack in &mut self.stacks {
            while stack.last().is_some_and(|o| (region.start..region.end).contains(&o.start)) {
                stack.pop();
            }
        }
    }

    /// Resolves the delimiters of `data` from `start` on into `regions`.
    fn resolve(&mut self, data: &str, start: usize, kind: Boundary, end: usize) {
        let rule_of_3 = |a: usize, b: usize| {
            (a + b).is_multiple_of(3) && !(a.is_multiple_of(3) && b.is_multiple_of(3))
        };
        let token = usize::from(data.as_bytes()[start] == TOKENS[1]);
        let length = end - start;
        let ambiguous = kind != Boundary::Start;
        self.opener(token, Opener { start, end, ambiguous, original: length, size: length, id: 0 });
        let mut from = end;
        while self.stacks.iter().any(|s| !s.is_empty()) {
            let Some((token, kind, found, end)) = self.search(data, from) else { break };
            from = end;
            let other = 1 - token;
            let mut start = found;
            let mut current = end - start;
            let mut is_start = kind != Boundary::End;
            let mut is_end = kind != Boundary::Start;
            let ambiguous = is_start && is_end;
            let mut last = self.stacks[token].last().map_or(0, |o| o.size);
            if ambiguous
                && current != last
                && let Some(top) = self.stacks[token].last()
                && rule_of_3(top.original, current)
            {
                let stack = &mut self.stacks[token];
                let mut lowest = 0;
                let key = (token, current);
                if let Some((depth, id)) = self.searched.get(&key)
                    && *depth < stack.len()
                    && *depth > 0
                    && stack[depth - 1].id == *id
                {
                    lowest = *depth;
                }
                let match_at = (lowest..stack.len() - 1)
                    .rev()
                    .find(|i| stack[*i].size == current && !rule_of_3(stack[*i].original, current));
                if let Some(i) = match_at {
                    stack.truncate(i + 1);
                    last = current;
                } else if stack.len() > 1 {
                    let depth = stack.len() - 1;
                    self.searched.insert(key, (depth, stack[depth - 1].id));
                }
            }
            let closes = self.stacks[token].last().is_some_and(|top| {
                (current > last && (!ambiguous || !rule_of_3(top.original, current)))
                    || current == last
                    || current >= 3
            });
            if is_end && closes {
                is_start = false;
                let original = current;
                while current > 0 && last <= current {
                    let Some(opener) = self.stacks[token].pop() else { break };
                    let size = opener.size.min(if opener.size == 3 { 1 } else { 2 });
                    self.add_region(Region {
                        start: opener.end - size,
                        open: opener.end,
                        close: start,
                        end: start + size,
                        size,
                    });
                    start += size;
                    current -= size;
                    if size < opener.size {
                        let end = opener.end - size;
                        self.opener(token, Opener { end, size: opener.size - size, ..opener });
                    }
                    let Some(top) = self.stacks[token].last() else { break };
                    last = top.size;
                }
                if original >= 3 && current > 0 && ambiguous {
                    let start = found + (original - current);
                    self.opener(
                        token,
                        Opener { start, end, ambiguous: false, original, size: current, id: 0 },
                    );
                    is_end = false;
                } else {
                    is_end = current > 0 && !self.stacks[token].is_empty() && last > current;
                }
            }
            if is_end
                && (last >= 3 || !ambiguous)
                && last > current
                && let Some(mut opener) = self.stacks[token].pop()
            {
                while opener.size != 3
                    && opener.ambiguous
                    && let Some(next) = self.stacks[token].pop()
                {
                    opener = next;
                    last = opener.size;
                }
                if opener.ambiguous && opener.size != 3 {
                    if self.stacks[other].is_empty() {
                        break;
                    }
                    self.stacks[token].clear();
                    continue;
                }
                is_start = false;
                let mut close = opener.end;
                while current > 0 {
                    let size = current.min(if current == 3 { 1 } else { 2 });
                    self.add_region(Region {
                        start: opener.start + last.saturating_sub(size),
                        open: close,
                        close: start,
                        end: start + size,
                        size,
                    });
                    start += size;
                    current -= size;
                    last = last.saturating_sub(size);
                    close = close.saturating_sub(size);
                }
                if last > 0 {
                    self.opener(
                        token,
                        Opener { end: close, ambiguous: false, size: last, ..opener },
                    );
                }
            }
            if is_start {
                self.opener(
                    token,
                    Opener { start, end, ambiguous, original: current, size: current, id: 0 },
                );
            }
        }
    }
}

/// `_findBracketEnds`
fn bracket_ends(data: &str) -> Vec<Option<usize>> {
    let mut ends = vec![None; data.len() + 1];
    // -- after a bracket closes, the positions inside it are done --
    let mut open: Vec<Vec<usize>> = vec![Vec::new()];
    let mark = |ends: &mut Vec<Option<usize>>, inside: Option<Vec<usize>>, at: usize| {
        for position in inside.into_iter().flatten() {
            ends[position] = Some(at);
        }
    };
    for (i, byte) in data.bytes().enumerate() {
        // -- only the positions after a `[` are asked for --
        match byte {
            b'[' => open.push(vec![i + 1]),
            b']' => {
                mark(&mut ends, open.pop(), i + 1);
                if open.is_empty() {
                    open.push(Vec::new());
                }
            }
            _ => {}
        }
    }
    ends
}

/// The inline patterns and tree processors at work on a tree.
pub(super) struct Inline<'a> {
    tree: Tree,
    shared: &'a mut Shared,
    /// `stashed_nodes`
    stash: Vec<Found>,
    delimiters: Delimiters,
    /// The text the bracket ends are of.
    brackets: (String, Vec<Option<usize>>),
}

/// The positions of the next placeholder at or after `from`, and its node.
fn placeholder(data: &str, from: usize) -> Option<(usize, usize, usize)> {
    let mut from = from;
    loop {
        let start = from + data.get(from..)?.find(PREFIX)?;
        let digits = start + PREFIX.len();
        let count = data[digits..].bytes().take_while(u8::is_ascii_digit).count();
        let end = digits + count;
        if count > 0 && data[end..].starts_with(ETX) {
            // -- an id has at least four digits --
            return Some((start, end + 1, data[digits..end].parse().unwrap_or(usize::MAX)));
        }
        from = digits;
    }
}

impl<'a> Inline<'a> {
    pub(super) fn new(tree: Tree, shared: &'a mut Shared) -> Self {
        Self {
            tree,
            shared,
            stash: Vec::new(),
            delimiters: Delimiters::default(),
            brackets: (String::new(), vec![None]),
        }
    }

    /// Runs the tree processors and the serializer.
    pub(super) fn run(mut self, root: usize) -> String {
        self.patterns(root);
        self.prettify(root);
        self.unescape_tree(root);
        let mut out = String::new();
        self.serialize(root, &mut out);
        out
    }

    /// `''.join(value.itertext())`
    fn inner_text(&self, id: usize, out: &mut String) {
        let node = &self.tree.0[id];
        out.push_str(node.text.as_ref().map_or("", |t| &t.value));
        for child in &node.children {
            self.inner_text(*child, out);
            out.push_str(self.tree.0[*child].tail.as_ref().map_or("", |t| &t.value));
        }
    }

    /// `Pattern.unescape`, or the one of `HtmlInlineProcessor`.
    fn unescape(&self, text: &str, html: bool) -> String {
        let mut out = String::new();
        let mut last = 0;
        while let Some((start, end, id)) = placeholder(text, last) {
            out.push_str(&text[last..start]);
            last = end;
            match self.stash.get(id) {
                Some(Found::Text(value)) => {
                    if html {
                        out.push('\\');
                    }
                    out.push_str(value);
                }
                Some(Found::Element(node)) if html => {
                    let mut inner = String::new();
                    self.serialize(*node, &mut inner);
                    out.push_str(&self.unescape(&inner, true));
                }
                Some(Found::Element(node)) => self.inner_text(*node, &mut out),
                None => {}
            }
        }
        out.push_str(&text[last..]);
        out
    }

    /// `__handleInline`
    fn handle_inline(&mut self, mut data: Text, mut pattern: usize) -> Text {
        if data.kind == Kind::Atomic {
            return data;
        }
        let mut start = 0;
        while let Some(current) = PATTERNS.get(pattern) {
            match self.apply(*current, pattern, &data, start) {
                Some((new, next)) => {
                    if let Some(new) = new {
                        data = Text::plain(new);
                    }
                    start = next;
                }
                None => {
                    pattern += 1;
                    start = 0;
                }
            }
        }
        data
    }

    /// `__applyPattern`: the new text, if it changed, and where to go on;
    /// `None` without a match.
    fn apply(
        &mut self,
        pattern: Pattern,
        index: usize,
        data: &Text,
        start: usize,
    ) -> Option<(Option<String>, usize)> {
        let text = data.value.as_str();
        let mut at = start;
        let (found, start, end) = loop {
            let (start, end, inner) = find(pattern, text, at)?;
            if let Some(found) = self.handle_match(pattern, data, start, end, inner.as_deref()) {
                break found;
            }
            at = end;
        };
        let Some(found) = found else { return Some((None, end)) };
        if let Found::Element(node) = found
            && self.tree.0[node].text.as_ref().is_none_or(|t| t.kind != Kind::Atomic)
        {
            let children = self.tree.0[node].children.clone();
            for child in std::iter::once(node).chain(children) {
                if let Some(text) = self.tree.0[child].text.take_if(|t| !t.value.is_empty()) {
                    let text = self.handle_inline(text, index + 1);
                    self.tree.0[child].text = Some(text);
                }
                if let Some(tail) = self.tree.0[child].tail.take_if(|t| !t.value.is_empty()) {
                    let tail = self.handle_inline(tail, index);
                    self.tree.0[child].tail = Some(tail);
                }
            }
        }
        let placeholder = format!("{PREFIX}{:04}{ETX}", self.stash.len());
        self.stash.push(found);
        let next = start + placeholder.len();
        Some((Some(format!("{}{placeholder}{}", &text[..start], &text[end..])), next))
    }

    fn new_element(&mut self, tag: &str, attributes: &[(&'static str, &str)]) -> usize {
        let id = self.tree.element(tag);
        self.tree.0[id].attributes =
            attributes.iter().map(|(name, value)| (*name, (*value).to_owned())).collect();
        id
    }

    /// A link to, or an image at, `address`.
    fn link(&mut self, image: bool, address: &str, title: Option<&str>, text: &str) -> Found {
        let id = if image {
            let alt = self.unescape(text, false);
            self.new_element("img", &[("src", address), ("alt", &alt)])
        } else {
            let id = self.new_element("a", &[("href", address)]);
            self.tree.0[id].text = Some(Text::plain(text));
            id
        };
        if let Some(title) = title {
            self.tree.0[id].attributes.push(("title", title.to_owned()));
        }
        Found::Element(id)
    }

    /// `handleMatch`; `None` goes on with the next match.
    fn handle_match(
        &mut self,
        pattern: Pattern,
        data: &Text,
        start: usize,
        end: usize,
        inner: Option<&str>,
    ) -> Option<Match> {
        let text = data.value.as_str();
        let node = match pattern {
            Pattern::Backtick => return Some(self.backtick(text, start, end, inner)),
            Pattern::Escape => inner
                .and_then(|i| i.chars().next())
                .filter(|c| ESCAPED.contains(c))
                .map(|c| Found::Text(format!("{STX}{}{ETX}", u32::from(c)))),
            Pattern::Link | Pattern::ImageLink => {
                let (label, after) = self.bracket_text(text, end)?;
                let (href, title, after) = self.link_target(text, after)?;
                let image = pattern == Pattern::ImageLink;
                return Some((
                    Some(self.link(image, &href, title.as_deref(), &label)),
                    start,
                    after,
                ));
            }
            Pattern::Reference
            | Pattern::ImageReference
            | Pattern::ShortReference
            | Pattern::ShortImageReference => {
                let (label, after) = self.bracket_text(text, end)?;
                let mut id = label.to_lowercase();
                let mut after = after;
                if matches!(pattern, Pattern::Reference | Pattern::ImageReference) {
                    let found = search(pattern!(r"\G\s?\[([^\]]*)\]"), text, after)?;
                    after = span(&found, 0).1;
                    let named = group(&found, 1).unwrap_or_default().to_lowercase();
                    if !named.is_empty() {
                        id = named;
                    }
                }
                let id = collapse_spaces(&id);
                let Some((href, title)) = self.shared.references.get(&id).cloned() else {
                    return Some((None, start, after));
                };
                let image =
                    matches!(pattern, Pattern::ImageReference | Pattern::ShortImageReference);
                let title = title.as_deref().filter(|t| !t.is_empty());
                return Some((Some(self.link(image, &href, title, &label)), start, after));
            }
            Pattern::Autolink => {
                let href = self.unescape(inner.unwrap_or_default(), false);
                let id = self.new_element("a", &[("href", &href)]);
                self.tree.0[id].text = Some(Text::atomic(inner.unwrap_or_default()));
                Some(Found::Element(id))
            }
            Pattern::Automail => {
                // -- entity names decode to the same characters as numbers --
                let encode = |text: &str| {
                    text.chars().map(|c| format!("{STX}amp{ETX}#{};", u32::from(c))).collect()
                };
                let address = self.unescape(inner.unwrap_or_default(), false);
                let address = address.strip_prefix("mailto:").unwrap_or(&address);
                let href: String = encode(&format!("mailto:{address}"));
                let id = self.new_element("a", &[("href", &href)]);
                self.tree.0[id].text = Some(Text::atomic(encode(address)));
                Some(Found::Element(id))
            }
            Pattern::LineBreak => Some(Found::Element(self.tree.element("br"))),
            Pattern::Html | Pattern::Entity => {
                let html = unescape_codes(&self.unescape(inner.unwrap_or_default(), true));
                Some(Found::Text(self.shared.store(html)))
            }
            Pattern::Emphasis => return Some(self.emphasis(data, start)),
        };
        Some((node, start, end))
    }

    /// `BacktickInlineProcessor`
    fn backtick(&mut self, text: &str, start: usize, end: usize, slashes: Option<&str>) -> Match {
        if let Some(slashes) = slashes {
            let escaped = slashes.replace("\\\\", "\u{2}92\u{3}");
            return (Some(Found::Text(escaped)), start, end);
        }
        let (from, to) = code_span(text, start);
        let Some(to) = to else { return (None, start, from) };
        let code = text.get(from..to).unwrap_or_default();
        let id = self.tree.element("code");
        self.tree.0[id].text = Some(Text::atomic(code_escape(py_strip(code))));
        (Some(Found::Element(id)), start, to + (from - start))
    }

    /// `getText`: the text up to the bracket that closes, and its end.
    fn bracket_text(&mut self, data: &str, at: usize) -> Option<(String, usize)> {
        // -- the ends are kept as long as the text is the same --
        if self.brackets.0 != data {
            self.brackets = (data.to_owned(), bracket_ends(data));
        }
        let end = self.brackets.1.get(at).copied().flatten()?;
        Some((data[at..end - 1].to_owned(), end))
    }

    /// `getLink`: the address, the title and the end of `(address "title")`.
    fn link_target(&self, data: &str, at: usize) -> Option<(String, Option<String>, usize)> {
        let link = pattern!(r#"(?s)\G\(\s*(?:(<[^<>]*>)\s*(?:('[^']*'|"[^"]*")\s*)?\))?"#);
        let found = search(link, data, at)?;
        let (href, title, end) = match group(&found, 1) {
            Some(href) => {
                let title = group(&found, 2).map(|t| &t[1..t.len() - 1]);
                (py_strip(&href[1..href.len() - 1]), title, span(&found, 0).1)
            }
            None => plain_target(data, span(&found, 0).1)?,
        };
        let title = title.map(|title| {
            let title = self.unescape(py_strip(title), false);
            let quoted = ['"', '\''].iter().any(|q| title.starts_with(*q) && title.ends_with(*q));
            let title = match quoted {
                true => title.get(1..title.len() - 1).unwrap_or_default(),
                false => title.as_str(),
            };
            title.chars().map(|c| if is_py_space(c) { ' ' } else { c }).collect()
        });
        Some((py_strip(&self.unescape(href, false)).to_owned(), title, end))
    }

    /// `DelimiterProcessor.handleMatch`
    fn emphasis(&mut self, data: &Text, at: usize) -> Match {
        let remainder = self.delimiters.remainder.take();
        let (found, start, end) = self.resolve_emphasis(data, at, remainder);
        let text = data.value.as_str();
        let bytes = text.as_bytes();
        if found.is_some() && end > 0 && end < bytes.len() && bytes[end] == bytes[end - 1] {
            let run = text[..end].trim_end_matches(char::from(bytes[end]));
            if let Some(before) = run.chars().next_back() {
                self.delimiters.remainder = Some((char::from(bytes[end]), before));
            }
        }
        (found.map(Found::Element), start, end)
    }

    /// `_handle_match`
    fn resolve_emphasis(
        &mut self,
        data: &Text,
        at: usize,
        remainder: Option<(char, char)>,
    ) -> (Option<usize>, usize, usize) {
        let text = data.value.as_str();
        if !self.delimiters.cache.is_empty() {
            if data.kind == Kind::Evaluated {
                return (None, at, run_end(text, at));
            }
            return self.cached(Some(at));
        }
        let mut before = char_before(text, at);
        if let Some((token, previous)) = remainder
            && before == Some(ETX)
            && text[at..].starts_with(token)
        {
            before = Some(previous);
        }
        let (kind, end) = match boundary(text, at, before) {
            Some((kind, end)) if kind != Boundary::End => (kind, end),
            _ => return (None, at, run_end(text, at)),
        };
        self.delimiters.resolve(text, at, kind, end);
        let state = &mut self.delimiters;
        let left = state.stacks.iter().flatten().map(|o| (o.start, o.end));
        state.left.extend(left);
        state.left.sort_by_key(|(start, _)| *start);
        if state.regions.is_empty() {
            let end = state.left.last().map_or(at + 1, |(_, end)| *end);
            state.reset();
            return (None, at, end);
        }
        let mut regions = std::mem::take(&mut state.regions);
        regions.sort_by_key(|r| r.start);
        let positions = std::mem::take(&mut state.positions);
        let mut index = 0;
        while index < regions.len() {
            let (element, count) = self.build_element(text, &regions[index..]);
            let Region { start, end, .. } = regions[index];
            let next = text.as_bytes().get(end).copied().and_then(token_index);
            let anchor = match next {
                Some(_) => end,
                None => positions.get(positions.partition_point(|p| *p < end)).map_or(end, |p| *p),
            };
            self.delimiters.cache.push((element, start, end, anchor));
            index += count;
        }
        self.delimiters.cache_index = 0;
        self.cached(None)
    }

    /// `get_cached_result`
    fn cached(&mut self, at: Option<usize>) -> (Option<usize>, usize, usize) {
        let state = &mut self.delimiters;
        let Some(&(element, start, end, anchor)) = state.cache.get(state.cache_index) else {
            state.reset();
            return (None, at.unwrap_or_default(), at.unwrap_or_default() + 1);
        };
        let move_by = |position: usize| match at {
            Some(at) => (position + at).saturating_sub(state.cache_position),
            None => position,
        };
        let (start, end) = (move_by(start), move_by(end));
        state.cache_index += 1;
        if state.cache_index < state.cache.len() {
            state.cache_position = anchor;
        } else {
            state.reset();
        }
        (Some(element), start, end)
    }

    /// `_build_element`: the element of the first region with the ones in
    /// it, and their count.
    fn build_element(&mut self, data: &str, regions: &[Region]) -> (usize, usize) {
        let part = |from: usize, to: usize| data.get(from..to).unwrap_or_default().to_owned();
        let evaluated =
            |from: usize, to: usize| Some(Text { value: part(from, to), kind: Kind::Evaluated });
        let limit = regions.first().map_or(0, |r| r.end);
        let count = regions.iter().take_while(|r| r.start < limit).count();
        let mut outer: Vec<(usize, Region)> = Vec::new();
        let mut previous: Option<(usize, Region)> = None;
        let mut root = 0;
        for (i, region) in regions[..count].iter().enumerate() {
            let element = self.tree.element(if region.size == 2 { "strong" } else { "em" });
            if let (Some((last, before)), Some(&(top, top_region))) = (previous, outer.last()) {
                let nodes = &mut self.tree.0;
                if nodes[last].text.is_none() {
                    let end = before.close.min(region.start);
                    nodes[last].text = Some(Text::plain(part(before.open, end)));
                }
                if last != top && nodes[last].tail.is_none() {
                    if region.start < top_region.end {
                        nodes[last].tail = evaluated(before.end, region.start);
                    } else {
                        nodes[last].tail = evaluated(before.end, top_region.close);
                        nodes[top].tail = evaluated(top_region.end, region.start);
                    }
                }
            }
            if outer.is_empty() {
                root = element;
                outer.push((element, *region));
            } else {
                while outer.len() > 1 && outer.last().is_some_and(|(_, o)| region.end > o.end) {
                    outer.pop();
                }
                if let Some((top, _)) = outer.last() {
                    self.tree.0[*top].children.push(element);
                }
                // -- the next region may belong to the next element --
                if regions.get(i + 1).is_some_and(|next| region.end > next.end) {
                    outer.push((element, *region));
                }
            }
            previous = Some((element, *region));
        }
        while let Some(&(top, top_region)) = outer.last() {
            if let Some((last, before)) = previous {
                let nodes = &mut self.tree.0;
                if nodes[last].text.is_none() {
                    nodes[last].text = Some(Text::plain(part(before.open, before.close)));
                }
                if nodes[last].tail.is_none() && last != top {
                    nodes[last].tail = evaluated(before.end, top_region.close);
                }
            }
            previous = outer.pop();
        }
        (root, count)
    }

    /// `InlineProcessor.run`
    fn patterns(&mut self, root: usize) {
        let mut queue = VecDeque::from([root]);
        while let Some(current) = queue.pop_front() {
            let mut insert = Vec::new();
            let mut i = 0;
            // -- the nodes put after a child are gone through too --
            while let Some(child) = self.tree.0[current].children.get(i).copied() {
                i += 1;
                let text = self.tree.0[child]
                    .text
                    .take_if(|t| !t.value.is_empty() && t.kind != Kind::Atomic);
                if let Some(text) = text {
                    let text = self.handle_inline(text, 0);
                    let nodes = self.process_placeholders(&text, child, true);
                    queue.extend(&nodes);
                    insert.push((child, nodes));
                }
                if let Some(tail) = self.tree.0[child].tail.take_if(|t| !t.value.is_empty()) {
                    let tail = self.handle_inline(tail, 0);
                    let nodes = self.process_placeholders(&tail, child, false);
                    self.tree.0[current].children.splice(i..i, nodes);
                }
                if !self.tree.0[child].children.is_empty() {
                    queue.push_back(child);
                }
            }
            for (element, nodes) in insert {
                self.tree.0[element].children.splice(0..0, nodes);
            }
        }
    }

    /// `__processPlaceholders`: the nodes the placeholders in `data` stand
    /// for. The text around them becomes their tails, or the text or tail of
    /// `parent`, which must be unset.
    fn process_placeholders(&mut self, data: &Text, parent: usize, is_text: bool) -> Vec<usize> {
        fn link(
            tree: &mut Tree,
            last: Option<usize>,
            (parent, is_text): (usize, bool),
            text: Text,
        ) {
            if text.value.is_empty() {
                return;
            }
            let slot = match last {
                Some(node) => &mut tree.0[node].tail,
                None if is_text => &mut tree.0[parent].text,
                None => &mut tree.0[parent].tail,
            };
            match slot {
                Some(old) if !old.value.is_empty() => {
                    old.value.push_str(&text.value);
                    old.kind = Kind::Plain;
                }
                _ => *slot = Some(text),
            }
        }
        let mut nodes: Vec<usize> = Vec::new();
        let target = (parent, is_text);
        let text = data.value.as_str();
        let mut at = 0;
        while let Some((start, end, id)) = placeholder(text, at) {
            let before = Text::plain(&text[at..start]);
            link(&mut self.tree, nodes.last().copied(), target, before);
            at = end;
            match self.stash.get(id) {
                Some(Found::Text(value)) => {
                    let value = Text::plain(value.as_str());
                    link(&mut self.tree, nodes.last().copied(), target, value);
                }
                Some(Found::Element(node)) => {
                    let node = *node;
                    let children = self.tree.0[node].children.clone();
                    for child in std::iter::once(node).chain(children) {
                        self.process_element_text(node, child, false);
                        self.process_element_text(child, child, true);
                    }
                    nodes.push(node);
                }
                None => {
                    let raw = Text::plain(&text[start..end]);
                    link(&mut self.tree, nodes.last().copied(), target, raw);
                }
            }
        }
        let kind = if data.kind == Kind::Atomic { Kind::Atomic } else { Kind::Plain };
        let rest = Text { value: text[at..].to_owned(), kind };
        link(&mut self.tree, nodes.last().copied(), target, rest);
        nodes
    }

    /// `__processElementText`
    fn process_element_text(&mut self, node: usize, sub_node: usize, is_text: bool) {
        let element = &mut self.tree.0[sub_node];
        let slot = if is_text { &mut element.text } else { &mut element.tail };
        let Some(text) = slot.take_if(|t| !py_strip(&t.value).is_empty()) else { return };
        let nodes = self.process_placeholders(&text, sub_node, is_text);
        let children = &mut self.tree.0[node].children;
        let at = match children.iter().position(|c| *c == sub_node) {
            Some(i) if !is_text => i + 1,
            _ => 0,
        };
        children.splice(at..at, nodes);
    }

    /// `PrettifyTreeprocessor`
    fn prettify(&mut self, root: usize) {
        self.prettify_element(root);
        let blank = |t: &Option<Text>| t.as_ref().is_none_or(|t| py_strip(&t.value).is_empty());
        for id in self.descendants(root) {
            let node = &mut self.tree.0[id];
            if node.tag == "br" {
                let tail = match &node.tail {
                    Some(tail) if !blank(&node.tail) => format!("\n{}", tail.value),
                    _ => "\n".to_owned(),
                };
                node.tail = Some(Text::plain(tail));
            } else if node.tag == "pre"
                && let Some(code) = node.children.first().copied()
            {
                let code = &mut self.tree.0[code];
                if code.tag == "code"
                    && code.children.is_empty()
                    && let Some(text) = &code.text
                {
                    code.text = Some(Text::atomic(format!("{}\n", py_rstrip(&text.value))));
                }
            }
        }
    }

    fn prettify_element(&mut self, id: usize) {
        let blank = |t: &Option<Text>| t.as_ref().is_none_or(|t| py_strip(&t.value).is_empty());
        let node = &self.tree.0[id];
        if is_block_level(&node.tag) && node.tag != "pre" {
            let children = node.children.clone();
            let first = children.first().is_some_and(|c| is_block_level(&self.tree.0[*c].tag));
            if blank(&node.text) && first {
                self.tree.0[id].text = Some(Text::plain("\n"));
            }
            for child in children {
                if is_block_level(&self.tree.0[child].tag) {
                    self.prettify_element(child);
                }
            }
        }
        if blank(&self.tree.0[id].tail) {
            self.tree.0[id].tail = Some(Text::plain("\n"));
        }
    }

    /// `root.iter()`
    fn descendants(&self, root: usize) -> Vec<usize> {
        let mut out = vec![root];
        let mut i = 0;
        while let Some(id) = out.get(i) {
            out.extend(&self.tree.0[*id].children);
            i += 1;
        }
        out
    }

    /// `UnescapeTreeprocessor`
    fn unescape_tree(&mut self, root: usize) {
        for id in self.descendants(root) {
            let node = &mut self.tree.0[id];
            if node.tag != "code"
                && let Some(text) = &mut node.text
            {
                text.value = unescape_codes(&text.value);
            }
            if let Some(tail) = &mut node.tail {
                tail.value = unescape_codes(&tail.value);
            }
            for (_, value) in &mut node.attributes {
                *value = unescape_codes(value);
            }
        }
    }

    /// `to_xhtml_string`
    fn serialize(&self, id: usize, out: &mut String) {
        let node = &self.tree.0[id];
        out.push('<');
        out.push_str(&node.tag);
        let mut attributes: Vec<_> = node.attributes.iter().collect();
        attributes.sort();
        for (name, value) in attributes {
            out.push_str(&format!(" {name}=\"{}\"", escape_attribute(value)));
        }
        if matches!(node.tag.as_str(), "br" | "hr" | "img") {
            out.push_str(" />");
        } else {
            out.push('>');
            out.push_str(&escape_text(node.text.as_ref().map_or("", |t| &t.value)));
            for child in &node.children {
                self.serialize(*child, out);
            }
            out.push_str(&format!("</{}>", node.tag));
        }
        out.push_str(&escape_text(node.tail.as_ref().map_or("", |t| &t.value)));
    }
}

/// `_escape_cdata`: `&` stays when it starts a reference.
fn escape_text(text: &str) -> String {
    let reference = pattern!(r"(?i)\A&(?:#[0-9]+|#x[0-9a-f]+|[0-9a-z]+);");
    let mut out = String::with_capacity(text.len());
    for (i, c) in text.char_indices() {
        match c {
            '&' if search(reference, &text[i..], 0).is_none() => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(c),
        }
    }
    out
}

/// `_escape_attrib_html`
pub(super) fn escape_attribute(text: &str) -> String {
    escape_text(text).replace('"', "&quot;")
}

/// `\x02(\d+)\x03` as the character with that number.
fn unescape_codes(text: &str) -> String {
    let code = pattern!("\u{2}([0-9]+)\u{3}");
    let mut out = String::new();
    let mut last = 0;
    while let Some(found) = search(code, text, last) {
        let (start, end) = span(&found, 0);
        out.push_str(&text[last..start]);
        let c = group(&found, 1).and_then(|n| n.parse().ok()).and_then(char::from_u32);
        out.extend(c);
        last = end;
    }
    out.push_str(&text[last..]);
    out
}

/// `NEWLINE_CLEANUP_RE.sub(" ", id)`
fn collapse_spaces(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut space = false;
    for c in text.chars() {
        if !is_py_space(c) {
            out.push(c);
        } else if !space {
            out.push(' ');
        }
        space = is_py_space(c);
    }
    out
}

/// The next match of a pattern from `at` on, with the group its processor
/// reads.
fn find(pattern: Pattern, text: &str, at: usize) -> Option<(usize, usize, Option<String>)> {
    let rest = text.get(at..)?;
    let plain = |start: usize, length: usize| Some((at + start, at + start + length, None));
    let re = match pattern {
        Pattern::Link | Pattern::Reference | Pattern::ShortReference => {
            let start =
                rest.match_indices('[').map(|(i, _)| i).find(|i| !text[..at + i].ends_with('!'))?;
            return plain(start, 1);
        }
        Pattern::ImageLink | Pattern::ImageReference | Pattern::ShortImageReference => {
            return plain(rest.find("![")?, 2);
        }
        Pattern::LineBreak => return plain(rest.find("  \n")?, 3),
        Pattern::Emphasis => return plain(rest.find(['*', '_'])?, 1),
        Pattern::Backtick => pattern!(r"(?:(?<!\\)((?:\\{2})+)(?=`+)|(?<!\\)`)"),
        Pattern::Escape => pattern!(r"(?s)\\(.)"),
        Pattern::Autolink => pattern!(r"<([A-Za-z][A-Za-z0-9+.-]*://[^<>]*)>"),
        Pattern::Automail => pattern!(r"<([^<> !]+@[^@<> ]+)>"),
        Pattern::Html => pattern!(concat!(
            r#"(?s)(<(/?+[a-zA-Z][^\s"'<>@]*+(?:\s+[^\s"'=<>]++(?:\s*+=\s*+(?:"[^"]*+"|"#,
            r#"'[^']*+'|[^\s"'=<>]++))?+)*+\s*+/?|!--(?:(?!<!--|-->).)*--|[?](?:(?!<[?]|[?]>).)*[?]|"#,
            r"!\[CDATA\[(?:(?!<!\[CDATA\[|\]\]>).)*\]\])>)"
        )),
        Pattern::Entity => pattern!(r"(&(?:#[0-9]+|#x[0-9a-fA-F]+|[a-zA-Z0-9]+);)"),
    };
    let found = search(re, text, at)?;
    let (start, end) = span(&found, 0);
    Some((start, end, group(&found, 1).map(str::to_owned)))
}

/// `find_code_spans`
fn code_span(text: &str, start: usize) -> (usize, Option<usize>) {
    let bytes = text.as_bytes();
    let ticks = bytes[start..].iter().take_while(|b| **b == b'`').count();
    let start = start + ticks;
    let (mut longest, mut longest_end) = (0, 0);
    let mut i = start;
    while i < bytes.len() {
        let span = bytes[i..].iter().take_while(|b| **b == b'`').count();
        if span == 0 {
            i += 1;
            continue;
        }
        i += span;
        if span == ticks {
            return (start, Some(i - span));
        }
        if span > longest {
            (longest, longest_end) = (span, i);
        }
    }
    if 0 < longest && longest < ticks {
        return (start - (ticks - longest), Some(longest_end - longest));
    }
    // -- Python counts the backticks twice, which skips the text after them --
    let skipped = text[start..].char_indices().nth(ticks);
    (skipped.map_or(text.len(), |(i, _)| start + i), None)
}

/// The address and the title of a link without `<...>`, from its start to
/// the `)` that closes it.
fn plain_target(data: &str, start: usize) -> Option<(&str, Option<&str>, usize)> {
    let (mut brackets, mut backtrack) = (1_usize, 1_usize);
    let mut last_bracket = None;
    let (mut quote, mut other) = (None, None);
    let (mut quote_start, mut other_start) = (0, 0);
    let (mut quote_end, mut other_end) = (None, None);
    let mut ignore = false;
    let mut last = None;
    for (i, c) in data[start..].char_indices() {
        let index = start + i;
        match c {
            '(' if !ignore => brackets += 1,
            '(' => backtrack = backtrack.saturating_sub(1),
            ')' => {
                if (quote_end.is_some() && quote == last) || (other_end.is_some() && other == last)
                {
                    brackets = 0;
                } else if !ignore {
                    brackets -= 1;
                } else if backtrack > 0 {
                    backtrack -= 1;
                    if backtrack == 0 {
                        last_bracket = Some(index + 1);
                    }
                }
            }
            '\'' | '"' => {
                if quote.is_none() {
                    ignore = true;
                    backtrack = brackets;
                    brackets = 1;
                    quote_start = index + 1;
                    quote = Some(c);
                } else if quote == Some(c) {
                    quote_end = Some(index + 1);
                } else if other.is_none() {
                    other_start = index + 1;
                    other = Some(c);
                } else {
                    other_end = Some(index + 1);
                }
            }
            _ => {}
        }
        if brackets == 0 {
            let part = |from: usize, to: usize| data.get(from..to).unwrap_or_default();
            let (href, title) = match (quote_end, other_end) {
                (Some(end), _) if quote == last => {
                    (part(start, quote_start - 1), Some(part(quote_start, end - 1)))
                }
                (_, Some(end)) if other == last => {
                    (part(start, other_start - 1), Some(part(other_start, end - 1)))
                }
                _ => (part(start, index), None),
            };
            return Some((href, title, index + 1));
        }
        if c != ' ' {
            last = Some(c);
        }
    }
    if backtrack > 0 {
        return None;
    }
    // -- without a bracket Python counts from the end: `data[start:-2]` and -1 --
    let from_end = |count| data.char_indices().nth_back(count).map_or(0, |(i, _)| i);
    let (close, end) = last_bracket.map_or_else(|| (from_end(1), from_end(0)), |at| (at - 1, at));
    Some((data.get(start..close).unwrap_or_default(), None, end))
}
