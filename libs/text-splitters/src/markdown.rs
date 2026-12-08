//! Markdown splitters that track the heading hierarchy as metadata.

use std::collections::HashMap;

use langchain_core::Document;
use serde_json::{Map, Value};

use crate::py_str::{self, StrDict};

/// One line (or block of lines) with the headings it sits under, as produced
/// before aggregation by [`MarkdownHeaderTextSplitter`].
#[derive(Debug, Clone, PartialEq)]
pub struct LineType {
    /// Heading metadata, mapping the configured name to the heading text.
    pub metadata: Map<String, Value>,
    /// The text.
    pub content: String,
}

#[derive(Debug, Clone)]
struct Line {
    metadata: StrDict,
    content: String,
}

struct Header {
    level: usize,
    name: String,
}

/// Splits Markdown on the configured headings and records, for each chunk,
/// the headings it belongs to.
///
/// Lines inside fenced code blocks (```` ``` ```` or `~~~`) are never treated
/// as headings.
#[derive(Debug, Clone)]
pub struct MarkdownHeaderTextSplitter {
    headers_to_split_on: Vec<(String, String)>,
    return_each_line: bool,
    strip_headers: bool,
    custom_header_patterns: HashMap<String, usize>,
}

impl MarkdownHeaderTextSplitter {
    /// Creates a splitter for `(marker, metadata key)` pairs such as
    /// `("#", "Header 1")`. Lines are aggregated into chunks and headings are
    /// stripped from the content.
    pub fn new<S: Into<String>, N: Into<String>>(
        headers_to_split_on: impl IntoIterator<Item = (S, N)>,
    ) -> Self {
        let mut headers: Vec<(String, String)> =
            headers_to_split_on.into_iter().map(|(s, n)| (s.into(), n.into())).collect();
        // Longest marker first, so "##" is tried before "#".
        headers.sort_by_key(|(sep, _)| std::cmp::Reverse(sep.chars().count()));
        Self {
            headers_to_split_on: headers,
            return_each_line: false,
            strip_headers: true,
            custom_header_patterns: HashMap::new(),
        }
    }

    /// Returns each line with its headings instead of aggregating lines that
    /// share them.
    #[must_use]
    pub fn with_return_each_line(mut self, return_each_line: bool) -> Self {
        self.return_each_line = return_each_line;
        self
    }

    /// Whether headings are removed from the chunk content (default `true`).
    #[must_use]
    pub fn with_strip_headers(mut self, strip_headers: bool) -> Self {
        self.strip_headers = strip_headers;
        self
    }

    /// Treats lines wrapped in a marker as headings of the given level, for
    /// example `("**", 1)` makes `**Title**` a level-1 heading. The marker must
    /// also be listed in `headers_to_split_on`.
    #[must_use]
    pub fn with_custom_header_patterns<S: Into<String>>(
        mut self,
        patterns: impl IntoIterator<Item = (S, usize)>,
    ) -> Self {
        self.custom_header_patterns = patterns.into_iter().map(|(s, l)| (s.into(), l)).collect();
        self
    }

    /// Whether `line` is `<sep>text<sep>` for a custom pattern, with exactly one
    /// marker on each side and real text between them.
    fn is_custom_header(&self, line: &str, sep: &str) -> bool {
        if !self.custom_header_patterns.contains_key(sep) || sep.is_empty() {
            return false;
        }
        let Some(rest) = line.strip_prefix(sep) else { return false };
        if rest.starts_with(sep) {
            return false;
        }
        let Some(inner) = rest.strip_suffix(sep) else { return false };
        // `(.+?)(?<!sep)sep$`: text before the closing marker must not end with it.
        if inner.is_empty() || line[..line.len() - sep.len()].ends_with(sep) {
            return false;
        }
        let content = py_str::strip(inner);
        !content.is_empty() && !content.chars().filter(|&c| c != ' ').all(|c| sep.contains(c))
    }

    /// Joins consecutive lines that share metadata into chunks.
    pub fn aggregate_lines_to_chunks(&self, lines: &[LineType]) -> Vec<Document> {
        let lines: Vec<Line> = lines
            .iter()
            .map(|line| {
                let mut metadata = StrDict::default();
                for (key, value) in &line.metadata {
                    let value = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
                    metadata.insert(key, value);
                }
                Line { metadata, content: line.content.clone() }
            })
            .collect();
        self.aggregate(lines)
    }

    fn aggregate(&self, lines: Vec<Line>) -> Vec<Document> {
        let mut aggregated: Vec<Line> = Vec::new();
        for line in lines {
            match aggregated.last_mut() {
                Some(last) if last.metadata == line.metadata => {
                    last.content.push_str("  \n");
                    last.content.push_str(&line.content);
                }
                Some(last)
                    if last.metadata.len() < line.metadata.len()
                        && last.content.rsplit('\n').next().is_some_and(|l| l.starts_with('#'))
                        && !self.strip_headers =>
                {
                    last.content.push_str("  \n");
                    last.content.push_str(&line.content);
                    last.metadata = line.metadata;
                }
                _ => aggregated.push(line),
            }
        }
        aggregated.into_iter().map(into_document).collect()
    }

    /// Splits Markdown into documents carrying their headings as metadata.
    pub fn split_text(&self, text: &str) -> Vec<Document> {
        let mut lines_with_metadata: Vec<Line> = Vec::new();
        let mut current_content: Vec<String> = Vec::new();
        let mut current_metadata = StrDict::default();
        let mut header_stack: Vec<Header> = Vec::new();
        let mut initial_metadata = StrDict::default();
        let mut in_code_block = false;
        let mut opening_fence = "";

        for line in text.split('\n') {
            let stripped: String =
                py_str::strip(line).chars().filter(|&c| py_str::is_printable(c)).collect();
            if !in_code_block {
                if stripped.starts_with("```") && stripped.matches("```").count() == 1 {
                    in_code_block = true;
                    opening_fence = "```";
                } else if stripped.starts_with("~~~") {
                    in_code_block = true;
                    opening_fence = "~~~";
                }
            } else if stripped.starts_with(opening_fence) {
                in_code_block = false;
                opening_fence = "";
            }

            if in_code_block {
                current_content.push(stripped);
                continue;
            }

            let mut matched = false;
            for (sep, name) in &self.headers_to_split_on {
                let is_standard = stripped
                    .strip_prefix(sep.as_str())
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with(' '));
                let is_custom = self.is_custom_header(&stripped, sep);
                if !is_standard && !is_custom {
                    continue;
                }
                let level = self
                    .custom_header_patterns
                    .get(sep)
                    .copied()
                    .unwrap_or_else(|| sep.matches('#').count());
                while header_stack.last().is_some_and(|h| h.level >= level) {
                    if let Some(popped) = header_stack.pop() {
                        initial_metadata.remove(&popped.name);
                    }
                }
                let data = if is_custom {
                    let inner = &stripped[sep.len()..stripped.len() - sep.len()];
                    py_str::strip(inner)
                } else {
                    py_str::strip(&stripped[sep.len()..])
                };
                header_stack.push(Header { level, name: name.clone() });
                initial_metadata.insert(name, data.to_owned());

                if !current_content.is_empty() {
                    lines_with_metadata.push(Line {
                        content: current_content.join("\n"),
                        metadata: current_metadata.clone(),
                    });
                    current_content.clear();
                }
                if !self.strip_headers {
                    current_content.push(stripped.clone());
                }
                matched = true;
                break;
            }
            if !matched {
                if !stripped.is_empty() {
                    current_content.push(stripped);
                } else if !current_content.is_empty() {
                    lines_with_metadata.push(Line {
                        content: current_content.join("\n"),
                        metadata: current_metadata.clone(),
                    });
                    current_content.clear();
                }
            }
            current_metadata = initial_metadata.clone();
        }

        if !current_content.is_empty() {
            lines_with_metadata
                .push(Line { content: current_content.join("\n"), metadata: current_metadata });
        }

        if self.return_each_line {
            lines_with_metadata.into_iter().map(into_document).collect()
        } else {
            self.aggregate(lines_with_metadata)
        }
    }
}

fn into_document(line: Line) -> Document {
    let mut document = Document::new(line.content);
    document.metadata = line.metadata.to_map();
    document
}

/// The default headings of [`ExperimentalMarkdownSyntaxTextSplitter`].
const DEFAULT_HEADERS: [(&str, &str); 6] = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
    ("####", "Header 4"),
    ("#####", "Header 5"),
    ("######", "Header 6"),
];

/// Splits Markdown on headings, fenced code blocks and horizontal rules while
/// keeping the original whitespace.
///
/// Code blocks become their own chunks with the fence's info string under the
/// `Code` metadata key.
#[derive(Debug, Clone)]
pub struct ExperimentalMarkdownSyntaxTextSplitter {
    splittable_headers: Vec<(String, String)>,
    return_each_line: bool,
    strip_headers: bool,
}

impl Default for ExperimentalMarkdownSyntaxTextSplitter {
    fn default() -> Self {
        Self::new(Vec::<(String, String)>::new())
    }
}

impl ExperimentalMarkdownSyntaxTextSplitter {
    /// Creates a splitter for `(marker, metadata key)` pairs. An empty list
    /// selects `#` through `######` as `Header 1` through `Header 6`.
    pub fn new<S: Into<String>, N: Into<String>>(
        headers_to_split_on: impl IntoIterator<Item = (S, N)>,
    ) -> Self {
        let mut headers: Vec<(String, String)> = Vec::new();
        for (sep, name) in headers_to_split_on {
            let (sep, name) = (sep.into(), name.into());
            match headers.iter_mut().find(|(s, _)| *s == sep) {
                Some(entry) => entry.1 = name,
                None => headers.push((sep, name)),
            }
        }
        if headers.is_empty() {
            headers =
                DEFAULT_HEADERS.iter().map(|(s, n)| ((*s).to_owned(), (*n).to_owned())).collect();
        }
        Self { splittable_headers: headers, return_each_line: false, strip_headers: true }
    }

    /// Returns each non-blank line as its own document.
    #[must_use]
    pub fn with_return_each_line(mut self, return_each_line: bool) -> Self {
        self.return_each_line = return_each_line;
        self
    }

    /// Whether headings are removed from the chunk content (default `true`).
    #[must_use]
    pub fn with_strip_headers(mut self, strip_headers: bool) -> Self {
        self.strip_headers = strip_headers;
        self
    }

    fn header_name(&self, marker: &str) -> Option<&str> {
        self.splittable_headers.iter().find(|(s, _)| s == marker).map(|(_, n)| n.as_str())
    }

    /// `^(#{1,6}) (.*)` restricted to configured markers: depth and text.
    fn match_header<'a>(&self, line: &'a str) -> Option<(usize, &'a str)> {
        let depth = line.bytes().take_while(|&b| b == b'#').count();
        if !(1..=6).contains(&depth) {
            return None;
        }
        let rest = line[depth..].strip_prefix(' ')?;
        self.header_name(&line[..depth])?;
        Some((depth, until_newline(rest)))
    }

    /// `^```(.*)` or `^~~~(.*)`: the info string.
    fn match_code(line: &str) -> Option<&str> {
        line.strip_prefix("```").or_else(|| line.strip_prefix("~~~")).map(until_newline)
    }

    /// `^\*\*\*+\n`, `^---+\n` or `^___+\n`.
    fn match_horizontal_rule(line: &str) -> bool {
        ['*', '-', '_'].iter().any(|&marker| {
            let run = line.chars().take_while(|&c| c == marker).count();
            run >= 3 && line[run..].starts_with('\n')
        })
    }

    /// Splits Markdown into documents carrying headings, and the language of
    /// code blocks, as metadata.
    pub fn split_text(&self, text: &str) -> Vec<Document> {
        let mut state = ChunkState::default();
        let mut lines = py_str::splitlines(text, true).into_iter();

        while let Some(line) = lines.next() {
            if let Some((depth, header)) = self.match_header(line) {
                state.complete(self);
                if !self.strip_headers {
                    state.content.push_str(line);
                }
                if let Some(i) = state.header_stack.iter().position(|(d, _)| *d >= depth) {
                    state.header_stack.truncate(i);
                }
                state.header_stack.push((depth, header.to_owned()));
            } else if let Some(language) = Self::match_code(line) {
                state.complete(self);
                // An unclosed block yields no content and is discarded.
                let mut block = line.to_owned();
                let mut closed = false;
                for next in lines.by_ref() {
                    block.push_str(next);
                    if Self::match_code(next).is_some() {
                        closed = true;
                        break;
                    }
                }
                state.content = if closed { block } else { String::new() };
                state.metadata.insert("Code", language.to_owned());
                state.complete(self);
            } else if Self::match_horizontal_rule(line) {
                state.complete(self);
            } else {
                state.content.push_str(line);
            }
        }
        state.complete(self);

        if !self.return_each_line {
            return state.chunks.into_iter().map(into_document).collect();
        }
        state
            .chunks
            .into_iter()
            .flat_map(|chunk| {
                let metadata = chunk.metadata.to_map();
                py_str::splitlines(&chunk.content, false)
                    .into_iter()
                    .filter(|line| !line.is_empty() && !py_str::is_all_space(line))
                    .map(|line| {
                        let mut document = Document::new(line);
                        document.metadata = metadata.clone();
                        document
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}

/// The text matched by `.*`: everything up to the first `\n`.
fn until_newline(s: &str) -> &str {
    s.split('\n').next().unwrap_or_default()
}

#[derive(Default)]
struct ChunkState {
    chunks: Vec<Line>,
    content: String,
    metadata: StrDict,
    header_stack: Vec<(usize, String)>,
}

impl ChunkState {
    /// Stores the current chunk unless it is blank, then starts a new one.
    fn complete(&mut self, splitter: &ExperimentalMarkdownSyntaxTextSplitter) {
        let content = std::mem::take(&mut self.content);
        let mut metadata = std::mem::take(&mut self.metadata);
        if !content.is_empty() && !py_str::is_all_space(&content) {
            for (depth, value) in &self.header_stack {
                if let Some(key) = splitter.header_name(&"#".repeat(*depth)) {
                    metadata.insert(key, value.clone());
                }
            }
            self.chunks.push(Line { metadata, content });
        }
    }
}
