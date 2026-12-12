//! `HtmlBlockPreprocessor` of Python-Markdown: the raw HTML blocks are put in
//! the stash and replaced by placeholders. It runs on Python's
//! `html.parser.HTMLParser` with `convert_charrefs=False` and the changes of
//! `markdown.htmlparser`.

use super::super::unstructured_elements::{is_py_space, py_strip};
use super::markdown::{Shared, compile, group, is_block_level, pattern, search, span};

/// `HTMLParser.CDATA_CONTENT_ELEMENTS`
const CDATA_CONTENT: &[&str] = &["script", "style", "xmp", "iframe", "noembed", "noframes"];

/// `void_tags`
const VOID_TAGS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

/// `htmlparser.locatetagend`, as Markdown changes it.
const LOCATE_TAG_END: &str = concat!(
    r"\G[a-zA-Z][^`\t\n\r\f />]*[\t\n\r\f /]*",
    r#"(?:(?<=['"\t\n\r\f /])[^`\t\n\r\f />][^\t\n\r\f /=>]*"#,
    r#"(?:=(?:'[^']*'|"[^"]*"|(?!['"])[^>\t\n\r\f ]*))?[\t\n\r\f /]*)*>?"#
);

/// `tagfind_tolerant` of `html.parser`
const TAG_FIND: &str = r"\G([a-zA-Z][^\t\n\r\f />]*)(?:[\t\n\r\f ]|/(?!>))*";

/// `attrfind_tolerant` of `html.parser`
const ATTRIBUTE_FIND: &str = concat!(
    r#"\G((?<=['"\t\n\r\f /])[^\t\n\r\f />][^\t\n\r\f /=>]*)"#,
    r#"([\t\n\r\f ]*=[\t\n\r\f ]*('[^']*'|"[^"]*"|(?!['"])[^>\t\n\r\f ]*))?"#,
    r"(?:[\t\n\r\f ]|/(?!>))*"
);

/// `^([ ]*\n){2}`
fn starts_blank(text: &str) -> bool {
    let line = |text: &str| text.trim_start_matches(' ').strip_prefix('\n').map(str::len);
    line(text).and_then(|rest| line(&text[text.len() - rest..])).is_some()
}

/// The start of the first `\n[ \t]*\n`.
fn blank_line(text: &str) -> Option<usize> {
    text.match_indices('\n')
        .map(|(i, _)| i)
        .find(|i| text[i + 1..].trim_start_matches([' ', '\t']).starts_with('\n'))
}

/// `HTMLExtractor`
struct Extractor<'a> {
    shared: &'a mut Shared,
    /// `rawdata`
    raw: String,
    line: usize,
    offset: usize,
    /// `lineno_start_cache`
    line_starts: Vec<usize>,
    /// `cdata_elem`
    raw_text: Option<String>,
    start_tag: String,
    in_raw: bool,
    in_tail: bool,
    stack: Vec<String>,
    inline_stack: Vec<String>,
    cache: String,
    clean: Vec<String>,
    /// The position from which no comment is closed.
    no_comment_close: Option<usize>,
}

impl Extractor<'_> {
    /// `rawdata[start:end]`
    fn slice(&self, start: usize, end: usize) -> &str {
        self.raw.get(start.min(self.raw.len())..end.min(self.raw.len())).unwrap_or_default()
    }

    fn update(&mut self, from: usize, to: usize) -> usize {
        if from < to {
            let text = &self.raw[from..to];
            match text.rfind('\n') {
                Some(last) => {
                    self.line += text.bytes().filter(|b| *b == b'\n').count();
                    self.offset = text.len() - last - 1;
                }
                None => self.offset += text.len(),
            }
        }
        to
    }

    /// `line_offset`: the start of the line in `rawdata`. The cache keeps the
    /// starts it found before `rawdata` was cut, as in Python.
    fn line_offset(&mut self) -> usize {
        for i in self.line_starts.len() - 1..self.line - 1 {
            let start = self.line_starts[i];
            let rest = self.raw.get(start..).unwrap_or_default();
            let feed = rest.find('\n').map_or(self.raw.len(), |at| start + at);
            self.line_starts.push(feed + 1);
        }
        self.line_starts[self.line - 1]
    }

    fn at_line_start(&mut self) -> bool {
        if self.offset == 0 {
            return true;
        }
        let start = self.line_offset();
        let text = self.slice(start, start + self.offset);
        text.chars().count() <= 3 && text.chars().all(is_py_space)
    }

    /// The text `length` bytes after the current position.
    fn after(&mut self, length: usize) -> &str {
        let start = self.line_offset() + self.offset + length;
        self.slice(start, usize::MAX)
    }

    fn store_cache(&mut self) {
        let html = std::mem::take(&mut self.cache);
        let placeholder = self.shared.store(html);
        self.clean.push(placeholder);
    }

    fn handle_start_tag(&mut self, tag: &str) {
        if tag == "hr" {
            return self.handle_start_end_tag(tag);
        }
        if is_block_level(tag) && (self.in_tail || (self.at_line_start() && !self.in_raw)) {
            self.in_raw = true;
            self.clean.push("\n".into());
        }
        let text = self.start_tag.clone();
        if self.in_raw {
            self.stack.push(tag.to_owned());
            self.cache.push_str(&text);
        } else {
            self.clean.push(text);
            if !is_block_level(tag) && !VOID_TAGS.contains(&tag) {
                self.inline_stack.push(tag.to_owned());
            }
            if CDATA_CONTENT.contains(&tag) {
                self.raw_text = None;
            }
        }
    }

    fn handle_end_tag(&mut self, tag: &str) {
        let start = self.line_offset() + self.offset;
        let rest = self.slice(start, usize::MAX);
        let text = match rest.find('>') {
            Some(end) => rest[..=end].to_owned(),
            None => format!("</{tag}>"),
        };
        let close = |stack: &mut Vec<String>| {
            if let Some(at) = stack.iter().rposition(|t| t == tag) {
                stack.truncate(at);
            }
        };
        if !self.in_raw {
            self.clean.push(text);
            return close(&mut self.inline_stack);
        }
        self.cache.push_str(&text);
        close(&mut self.stack);
        if self.stack.is_empty() {
            if starts_blank(self.after(text.len())) {
                self.cache.push('\n');
            } else {
                self.in_tail = true;
            }
            self.in_raw = false;
            self.store_cache();
            self.clean.push("\n\n".into());
        }
    }

    fn handle_data(&mut self, data: &str) {
        if self.in_tail && data.contains('\n') {
            self.in_tail = false;
        }
        if self.in_raw {
            self.cache.push_str(data);
        } else {
            if blank_line(data).is_some() {
                self.inline_stack.clear();
            }
            self.clean.push(data.to_owned());
        }
    }

    fn handle_empty_tag(&mut self, mut data: String, block: bool) {
        if self.in_raw || self.in_tail {
            self.cache.push_str(&data);
        } else if self.at_line_start() && block {
            if starts_blank(self.after(data.len())) {
                data.push('\n');
            } else {
                self.in_tail = true;
            }
            let last = self.clean.last().map_or("", String::as_str);
            if last.ends_with('\n') && !last.ends_with("\n\n") {
                self.clean.push("\n".into());
            }
            let placeholder = self.shared.store(data);
            self.clean.push(placeholder);
            self.clean.push("\n\n".into());
        } else {
            self.clean.push(data);
        }
    }

    fn handle_start_end_tag(&mut self, tag: &str) {
        self.handle_empty_tag(self.start_tag.clone(), is_block_level(tag));
    }

    /// `inline_close_follows`
    fn inline_close_follows(&mut self, length: usize) -> bool {
        if self.inline_stack.is_empty() {
            return false;
        }
        let tags = self.inline_stack.clone();
        let rest = self.after(length);
        let rest = blank_line(rest).map_or(rest, |end| &rest[..end]);
        tags.iter().any(|tag| {
            let close = compile(&format!(r"(?i)</\s*{}\s*>", fancy_regex::escape(tag)));
            search(close.as_ref(), rest, 0).is_some()
        })
    }

    fn handle_comment(&mut self, data: &str) {
        let text = format!("<!--{data}-->");
        let block = blank_line(data).is_some() || !self.inline_close_follows(text.len());
        self.handle_empty_tag(text, block);
    }

    /// `unknown_decl`
    fn handle_cdata(&mut self, data: &str) {
        self.handle_empty_tag(format!("<![{data}]]>"), true);
    }

    fn handle_declaration(&mut self, data: &str) {
        self.handle_empty_tag(format!("<!{data}>"), true);
    }

    fn handle_instruction(&mut self, data: &str) {
        self.handle_empty_tag(format!("<?{data}?>"), true);
    }

    /// `handle_data(rawdata[start:end])`
    fn data(&mut self, start: usize, end: usize) -> usize {
        let data = self.slice(start, end).to_owned();
        self.handle_data(&data);
        end
    }

    /// The end of the tag whose name starts at `at`, if it is complete.
    fn tag_end(&self, at: usize) -> Option<usize> {
        let found = search(pattern!(LOCATE_TAG_END), &self.raw, at)?;
        group(&found, 0)?.ends_with('>').then(|| span(&found, 0).1)
    }

    fn parse_start_tag(&mut self, i: usize) -> usize {
        if self.raw[i..].starts_with("</>") {
            return self.data(i, i + 3);
        }
        self.start_tag.clear();
        let (Some(end), Some(found)) =
            (self.tag_end(i + 1), search(pattern!(TAG_FIND), &self.raw, i + 1))
        else {
            return self.data(i, i + 1);
        };
        let tag = group(&found, 1).unwrap_or_default().to_lowercase();
        let mut k = span(&found, 0).1;
        while k < end {
            let Some(found) = search(pattern!(ATTRIBUTE_FIND), &self.raw, k) else { break };
            k = span(&found, 0).1;
        }
        self.start_tag = self.slice(i, end).to_owned();
        match py_strip(self.slice(k, end)) {
            "/>" => self.handle_start_end_tag(&tag),
            ">" => {
                if CDATA_CONTENT.contains(&tag.as_str()) {
                    self.raw_text = Some(tag.clone());
                }
                self.handle_start_tag(&tag);
            }
            _ => {
                self.data(i, end);
            }
        }
        end
    }

    fn parse_end_tag(&mut self, i: usize) -> usize {
        let letter = self.raw.as_bytes().get(i + 2).is_some_and(u8::is_ascii_alphabetic);
        let end = if letter { self.tag_end(i + 2) } else { None };
        let Some(end) = end else { return self.data(i, i + 2) };
        let tag = search(pattern!(TAG_FIND), &self.raw, i + 2)
            .and_then(|found| group(&found, 1).map(str::to_lowercase))
            .unwrap_or_default();
        self.handle_end_tag(&tag);
        self.raw_text = None;
        end
    }

    fn parse_comment(&mut self, i: usize) -> usize {
        let start = i + 4;
        let close = if self.no_comment_close.is_some_and(|at| start >= at) {
            None
        } else {
            let rest = self.slice(start, usize::MAX);
            [rest.find("-->").map(|at| (at, 3)), rest.find("--!>").map(|at| (at, 4))]
                .into_iter()
                .flatten()
                .min()
        };
        let Some((at, length)) = close else {
            self.no_comment_close = Some(start);
            self.handle_data("<");
            return i + 1;
        };
        let comment = self.slice(start, start + at).to_owned();
        self.handle_comment(&comment);
        start + at + length
    }

    /// `parse_pi`, `None` when it is not terminated.
    fn parse_instruction(&mut self, i: usize) -> Option<usize> {
        if !self.at_line_start() && !self.in_tail {
            return Some(self.data(i, i + 2));
        }
        let end = i + 2 + self.slice(i + 2, usize::MAX).find("?>")?;
        let instruction = self.slice(i + 2, end).to_owned();
        self.handle_instruction(&instruction);
        Some(end + 2)
    }

    fn parse_bogus_comment(&mut self, i: usize) -> Option<usize> {
        let end = i + 3 + self.slice(i + 2, usize::MAX).find('>')?;
        self.handle_empty_tag(self.slice(i, end).to_owned(), false);
        Some(end)
    }

    /// `parse_html_declaration`, `None` when it is not terminated.
    fn parse_declaration(&mut self, i: usize) -> Option<usize> {
        if !self.at_line_start() && !self.in_tail {
            return Some(self.data(i, i + 2));
        }
        let rest = self.slice(i, usize::MAX);
        if rest.starts_with("<![CDATA[") {
            let end = i + 9 + self.slice(i + 9, usize::MAX).find("]]>")?;
            let data = self.slice(i + 3, end).to_owned();
            self.handle_cdata(&data);
            Some(end + 3)
        } else if rest.starts_with("<![") {
            Some(match self.parse_bogus_comment(i) {
                Some(end) => end,
                None => self.data(i, i + 1),
            })
        } else if is_doctype(rest) {
            let end = i + 9 + self.slice(i + 9, usize::MAX).find('>')?;
            let data = self.slice(i + 2, end).to_owned();
            self.handle_declaration(&data);
            Some(end + 1)
        } else {
            self.parse_bogus_comment(i)
        }
    }

    /// The next `<` or `&`, or the end tag of a raw text element.
    fn interesting(&self, at: usize) -> Option<usize> {
        let bytes = &self.raw.as_bytes()[at..];
        let Some(tag) = &self.raw_text else {
            return Some(
                bytes
                    .iter()
                    .position(|b| matches!(b, b'<' | b'&'))
                    .map_or(self.raw.len(), |i| at + i),
            );
        };
        let length = tag.len() + 2;
        bytes
            .windows(length + 1)
            .position(|w| {
                w.starts_with(b"</")
                    && w[2..length].eq_ignore_ascii_case(tag.as_bytes())
                    && matches!(w[length], b'\t' | b'\n' | b'\r' | b'\x0c' | b' ' | b'/' | b'>')
            })
            .map(|i| at + i)
    }

    /// `goahead`
    fn go_ahead(&mut self, end: bool) {
        let length = self.raw.len();
        let mut i = 0;
        while i < length {
            let Some(j) = self.interesting(i) else { break };
            if i < j {
                self.data(i, j);
            }
            i = self.update(i, j);
            if i == length {
                break;
            }
            let rest = &self.raw[i..];
            let second = rest.as_bytes().get(1).copied().unwrap_or_default();
            let next = if rest.starts_with('<') {
                let next = if second.is_ascii_alphabetic() || rest.starts_with("</>") {
                    Some(self.parse_start_tag(i))
                } else if second == b'/' {
                    Some(self.parse_end_tag(i))
                } else if rest.starts_with("<!--") {
                    Some(self.parse_comment(i))
                } else if second == b'?' {
                    self.parse_instruction(i)
                } else if second == b'!' {
                    self.parse_declaration(i)
                } else if i + 1 < length || end {
                    Some(self.data(i, i + 1))
                } else {
                    break;
                };
                match next {
                    Some(next) => next,
                    None if !end => break,
                    None => {
                        self.unterminated(i);
                        length
                    }
                }
            } else {
                match self.parse_reference(i, end) {
                    Some(next) => next,
                    None => break,
                }
            };
            i = self.update(i, next);
        }
        if end && i < length {
            self.data(i, length);
            i = self.update(i, length);
        }
        self.raw.drain(..i);
    }

    /// What is left of a construct that the end of the text cuts.
    fn unterminated(&mut self, i: usize) {
        let rest = self.slice(i, usize::MAX).to_owned();
        if rest.starts_with("<![CDATA[") {
            self.handle_cdata(&rest[3..]);
        } else if is_doctype(&rest) {
            self.handle_declaration(&rest[2..]);
        } else if let Some(comment) = rest.strip_prefix("<!") {
            self.handle_comment(comment);
        } else {
            self.handle_instruction(&rest[2..]);
        }
    }

    /// `&...` and `&#...`. A number with hexadecimal digits after it counts as
    /// cut, which makes the rest of the text its name.
    fn parse_reference(&mut self, i: usize, end: bool) -> Option<usize> {
        let rest = &self.raw[i..];
        if rest.starts_with("&#") {
            let number = pattern!(r"\A&#((?:[0-9]+|[xX][0-9a-fA-F]+))([^0-9a-fA-F])");
            let Some(found) = search(number, rest, 0) else {
                if search(pattern!(r"\A&#(?:[0-9]|[xX][0-9a-fA-F])"), rest, 0).is_none() {
                    return Some(self.data(i, i + 2));
                }
                if !end {
                    return None;
                }
                self.handle_empty_tag(format!("{rest};"), false);
                return Some(self.raw.len());
            };
            let end = i + span(&found, 1).1;
            let semicolon = group(&found, 2) == Some(";");
            let text = format!("&#{};", group(&found, 1).unwrap_or_default());
            self.handle_empty_tag(text, false);
            return Some(end + usize::from(semicolon));
        }
        match search(pattern!(r"\A&[a-zA-Z][-.a-zA-Z0-9]*;"), rest, 0) {
            Some(found) => {
                let end = i + span(&found, 0).1;
                self.handle_empty_tag(self.slice(i, end).to_owned(), false);
                Some(end)
            }
            None => Some(self.data(i, i + 1)),
        }
    }
}

fn is_doctype(text: &str) -> bool {
    text.as_bytes().get(..9).is_some_and(|start| start.eq_ignore_ascii_case(b"<!doctype"))
}

/// `HtmlBlockPreprocessor.run`
pub(super) fn extract(text: &str, shared: &mut Shared) -> String {
    let mut parser = Extractor {
        shared,
        raw: text.to_owned(),
        line: 1,
        offset: 0,
        line_starts: vec![0],
        raw_text: None,
        start_tag: String::new(),
        in_raw: false,
        in_tail: false,
        stack: Vec::new(),
        inline_stack: Vec::new(),
        cache: String::new(),
        clean: Vec::new(),
        no_comment_close: None,
    };
    parser.go_ahead(false);
    parser.no_comment_close = None;
    parser.go_ahead(true);
    if !parser.cache.is_empty() {
        parser.store_cache();
    }
    parser.clean.concat()
}
