//! E-mail files (`.eml`) as `unstructured`'s `partition_email` reads them
//! (langchain-community `UnstructuredEmailLoader`).
//!
//! The body is the `text/html` part (`content_source`, the default) or the
//! `text/plain` one, falling back to the other; HTML is partitioned by
//! [`partition_html`], plain text
//! by a port of `partition_text` (unstructured 0.27.39: `auto_paragraph_grouper`,
//! `group_broken_paragraphs`, paragraph splitting and `element_from_text`,
//! whose narrative-text and title checks are the shared classifier's), each
//! with the metadata of the
//! `apply_metadata` decorator (`filetype` `message/rfc822`, the file name,
//! the send date in UTC as `last_modified`, languages, hash ids and
//! `parent_id`). Every body element then carries `sent_from`, `sent_to`,
//! `cc_recipient`, `bcc_recipient`, `subject` and `email_message_id`.
//! Attachments (`process_attachments`, on by default) are partitioned when
//! they are HTML or plain text, with `attached_to_filename`.

use std::path::PathBuf;

use async_trait::async_trait;
use langchain_core::{BaseLoader, Document, Error, Result};
use mail_parser::{Address, AddressList, MessageParser, PartKind};
use serde_json::{Map, Value};

use super::unstructured_elements::{
    AMBIGUOUS_BULLETS, Element, LanguageOptions, UNAMBIGUOUS_BULLETS, UnstructuredMode,
    apply_metadata, clean_bullets, file_metadata, is_bulleted_text, is_email_address,
    is_possible_narrative_text, is_possible_numbered_list, is_possible_title, is_us_city_state_zip,
    py_strip, to_documents,
};
use super::unstructured_html::{HtmlOptions, partition_html};

/// Which body part is partitioned (`content_source`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ContentSource {
    /// `text/html`, else `text/plain`.
    #[default]
    Html,
    /// `text/plain`, else `text/html`.
    Plain,
}

/// Loads `.eml` files as `unstructured` does.
#[derive(Debug, Clone)]
pub struct UnstructuredEmailLoader {
    file_path: PathBuf,
    mode: UnstructuredMode,
    content_source: ContentSource,
    process_attachments: bool,
    languages: LanguageOptions,
    html: HtmlOptions,
}

/// `_format_address`: `name <address>`, the name quoted when it holds a
/// special character, with `\` and `"` escaped.
fn format_address(name: Option<&str>, address: &str) -> String {
    let Some(name) = name.filter(|n| !n.is_empty()) else { return address.to_owned() };
    let quotes = if name.chars().any(|c| "[]\\()<>@,:;\".".contains(c)) { "\"" } else { "" };
    let mut escaped = String::with_capacity(name.len());
    for c in name.chars() {
        if c == '\\' || c == '"' {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    format!("{quotes}{escaped}{quotes} <{address}>")
}

/// `_format_addresses`: every address of the header (group members
/// included), entries without an address dropped.
fn addresses(list: Option<AddressList<'_>>) -> Vec<String> {
    let mut out = Vec::new();
    let Some(list) = list else { return out };
    let mut push = |name: Option<&str>, address: Option<&str>| {
        if let Some(address) = address.filter(|a| !a.is_empty()) {
            out.push(format_address(name, address));
        }
    };
    for address in list.iter() {
        match address {
            Address::Mailbox(m) => push(m.name(), m.address()),
            Address::Group(g) => {
                for m in g.mailboxes() {
                    push(m.name(), m.address());
                }
            }
        }
    }
    out
}

/// Python's `str.isspace` for one character.
fn is_space(c: char) -> bool {
    super::unstructured_elements::is_py_space(c)
}

fn is_unambiguous_bullet(c: char) -> bool {
    UNAMBIGUOUS_BULLETS.contains(&c)
}

/// The byte ranges of the maximal runs of white space that contain at least
/// `newlines` newlines: the matches of `\s*\n\s*` (`newlines == 1`) and of
/// `(\s*\n\s*){2}` (`newlines == 2`), which start at the first white space
/// of such a run and, being greedy, end at its last.
fn whitespace_runs(text: &str, newlines: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut run: Option<(usize, usize)> = None;
    for (i, c) in text.char_indices().chain(std::iter::once((text.len(), 'x'))) {
        if i < text.len() && is_space(c) {
            let (start, count) = run.unwrap_or((i, 0));
            run = Some((start, count + usize::from(c == '\n')));
        } else if let Some((start, count)) = run.take()
            && count >= newlines
        {
            out.push((start, i));
        }
    }
    out
}

/// `re.split` by non-empty matches, with the matched text of the capturing
/// group after each piece when `group` is set.
fn split_by(text: &str, matches: &[(usize, usize)], group: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut last = 0;
    for &(start, end) in matches {
        out.push(text[last..start].to_owned());
        if group {
            out.push(text[start..end].to_owned());
        }
        last = end;
    }
    out.push(text[last..].to_owned());
    out
}

/// `PARAGRAPH_PATTERN_RE.sub(" ", text)` with `PARAGRAPH_PATTERN` =
/// `\s*\n\s*`.
fn join_paragraph_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for (start, end) in whitespace_runs(text, 1) {
        out.push_str(&text[last..start]);
        out.push(' ');
        last = end;
    }
    out.push_str(&text[last..]);
    out
}

/// The matches of `PARAGRAPH_PATTERN_RE`:
/// `((?:UNAMBIGUOUS_BULLETS)|\s*\n\s*)(?!UNAMBIGUOUS_BULLETS|$)`, found
/// leftmost-first with Python's backtracking order.
fn paragraph_pattern_matches(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte = |k: usize| chars.get(k).map_or(text.len(), |&(b, _)| b);
    // `(?!UNAMBIGUOUS_BULLETS|$)` at char index `k`; `$` is the end or the
    // position before a final newline.
    let lookahead_ok = |k: usize| {
        k < n && !(k + 1 == n && chars[k].1 == '\n') && !is_unambiguous_bullet(chars[k].1)
    };
    let mut out = Vec::new();
    let mut p = 0;
    'scan: while p < n {
        if is_unambiguous_bullet(chars[p].1) && lookahead_ok(p + 1) {
            out.push((byte(p), byte(p + 1)));
            p += 1;
            continue;
        }
        if is_space(chars[p].1) {
            let mut run_end = p;
            while run_end < n && is_space(chars[run_end].1) {
                run_end += 1;
            }
            // `\s*` greedy before the newline, then `\s*` greedy after it.
            for nl in (p..run_end).rev().filter(|&k| chars[k].1 == '\n') {
                for e in (nl + 1..=run_end).rev() {
                    if lookahead_ok(e) {
                        out.push((byte(p), byte(e)));
                        p = e;
                        continue 'scan;
                    }
                }
            }
        }
        p += 1;
    }
    out
}

/// `E_BULLET_PATTERN` (`^e(?=\s)`, multiline): the byte offsets of the
/// matching `e`s, at the start of the text or of a line.
fn e_bullets(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev: Option<char> = None;
    let mut iter = text.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        let line_start = prev.is_none_or(|p| p == '\n');
        if line_start && c == 'e' && iter.peek().is_some_and(|&(_, next)| is_space(next)) {
            out.push(i);
        }
        prev = Some(c);
    }
    out
}

/// The matches of `BULLET_SPLIT_RE_0W`, as `re.split` finds them: before an
/// unambiguous bullet not preceded by one (empty), or at the start of a
/// line, the indentation before an ambiguous bullet followed by white space
/// or the end.
fn bullet_split_matches(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let byte = |k: usize| chars.get(k).map_or(text.len(), |&(b, _)| b);
    let try_at = |i: usize, allow_empty: bool| -> Option<(usize, usize)> {
        let unambiguous = i < n
            && is_unambiguous_bullet(chars[i].1)
            && (i == 0 || !is_unambiguous_bullet(chars[i - 1].1));
        if unambiguous && allow_empty {
            return Some((i, i));
        }
        if i == 0 || chars[i - 1].1 == '\n' {
            let mut j = i;
            while j < n && is_space(chars[j].1) && chars[j].1 != '\n' && chars[j].1 != '\r' {
                j += 1;
            }
            let qualified = j < n
                && AMBIGUOUS_BULLETS.contains(&chars[j].1)
                && (j + 1 == n || is_space(chars[j + 1].1));
            if qualified && (allow_empty || j > i) {
                return Some((i, j));
            }
        }
        None
    };
    let mut out = Vec::new();
    let mut pos = 0;
    let mut forbid_empty_at = None;
    while pos <= n {
        match try_at(pos, forbid_empty_at != Some(pos)) {
            Some((start, end)) => {
                out.push((byte(start), byte(end)));
                forbid_empty_at = (start == end).then_some(end);
                pos = end;
            }
            None => pos += 1,
        }
    }
    out
}

/// `UNAMBIGUOUS_BULLETS_RE.search(text)`.
fn has_unambiguous_bullet(text: &str) -> bool {
    text.chars().any(is_unambiguous_bullet)
}

/// `group_bullet_paragraph`.
fn group_bullet_paragraph(paragraph: &str) -> Vec<String> {
    let mut replaced = String::with_capacity(paragraph.len());
    let mut last = 0;
    for i in e_bullets(paragraph) {
        replaced.push_str(&paragraph[last..i]);
        replaced.push('·');
        last = i + 1;
    }
    replaced.push_str(&paragraph[last..]);
    let paragraph = py_strip(&replaced);
    split_by(paragraph, &bullet_split_matches(paragraph), false)
        .into_iter()
        .filter(|bullet| !bullet.is_empty())
        .map(|bullet| join_paragraph_lines(&bullet))
        .collect()
}

const LEAD_IN_LIST_BULLETS: &[char] = &['\u{2022}', '\u{25cf}', '\u{25cb}'];

fn starts_with_lead_in(text: &str) -> bool {
    text.starts_with(LEAD_IN_LIST_BULLETS)
}

/// `_split_off_bullet_lists`.
fn split_off_bullet_lists(paragraph: &str) -> Vec<String> {
    let whole = || vec![paragraph.to_owned()];
    let stripped = py_strip(paragraph);
    if is_bulleted_text(stripped) || !e_bullets(stripped).is_empty() {
        return whole();
    }
    let lines: Vec<&str> = paragraph.split('\n').collect();
    for line in &lines {
        let text = py_strip(line);
        let is_item = starts_with_lead_in(text);
        let body = if is_item { text.chars().skip(1).collect::<String>() } else { text.to_owned() };
        if has_unambiguous_bullet(&body) || is_item != is_bulleted_text(text) {
            return whole();
        }
    }
    let mut parts = Vec::new();
    let mut start = 0;
    let mut in_list = false;
    for (idx, line) in lines.iter().enumerate() {
        let text = py_strip(line);
        if starts_with_lead_in(text) {
            // `lines[idx - 1]` wraps to the last line for the first one.
            let previous = lines[idx.checked_sub(1).unwrap_or(lines.len() - 1)];
            if !(in_list || py_strip(previous).ends_with(':')) {
                return whole();
            }
            if !in_list {
                parts.push(lines[start..idx].join("\n"));
                start = idx;
                in_list = true;
            }
            continue;
        }
        if !in_list || text.is_empty() {
            continue;
        }
        let next_is_item = lines.get(idx + 1).is_some_and(|l| starts_with_lead_in(py_strip(l)));
        if !(text.ends_with(':') && next_is_item) {
            return whole();
        }
        parts.push(lines[start..idx].join("\n"));
        start = idx;
        in_list = false;
    }
    parts.push(lines[start..].join("\n"));
    parts
}

/// `group_broken_paragraphs` with its default patterns.
pub fn group_broken_paragraphs(text: &str) -> String {
    let paragraphs: Vec<String> = split_by(text, &whitespace_runs(text, 2), true)
        .iter()
        .flat_map(|paragraph| split_off_bullet_lists(paragraph))
        .collect();
    let mut clean_paragraphs: Vec<String> = Vec::new();
    for paragraph in &paragraphs {
        let stripped = py_strip(paragraph);
        if stripped.is_empty() {
            continue;
        }
        let e_bullet =
            stripped.starts_with('e') && stripped[1..].chars().next().is_some_and(is_space);
        if is_bulleted_text(stripped) || e_bullet {
            clean_paragraphs.extend(group_bullet_paragraph(paragraph));
            continue;
        }
        let para_split = split_by(paragraph, &paragraph_pattern_matches(paragraph), true);
        let all_lines_short =
            para_split.iter().all(|line| py_strip(line).matches(' ').count() + 1 < 5);
        if all_lines_short {
            clean_paragraphs
                .extend(para_split.into_iter().filter(|line| !py_strip(line).is_empty()));
        } else {
            clean_paragraphs.push(join_paragraph_lines(paragraph));
        }
    }
    clean_paragraphs.join("\n\n")
}

/// `LINE_BREAK_RE.split(text)` (`(?<=\n)`): each line with its newline,
/// and a last, empty piece when the text ends with one.
fn split_after_newlines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut last = 0;
    for (i, c) in text.char_indices() {
        if c == '\n' {
            out.push(&text[last..=i]);
            last = i + 1;
        }
    }
    out.push(&text[last..]);
    out
}

/// `new_line_grouper`.
pub fn new_line_grouper(text: &str) -> String {
    let paragraphs: Vec<&str> =
        split_after_newlines(text).into_iter().filter(|p| !py_strip(p).is_empty()).collect();
    paragraphs.join("\n\n")
}

/// `auto_paragraph_grouper` with its defaults (`max_line_count=2000`,
/// `threshold=0.1`): blank-line grouping (`group_broken_paragraphs`) when
/// at least a tenth of the first lines are empty, new-line grouping
/// otherwise.
pub fn auto_paragraph_grouper(text: &str) -> String {
    let lines = split_after_newlines(text);
    let max_line_count = lines.len().min(2000);
    let empty = lines[..max_line_count].iter().filter(|l| py_strip(l).is_empty()).count();
    #[allow(clippy::cast_precision_loss)]
    let ratio = empty as f64 / max_line_count as f64;
    if ratio < 0.1 { new_line_grouper(text) } else { group_broken_paragraphs(text) }
}

/// `element_from_text` without coordinates.
pub fn element_from_text(text: &str) -> Element {
    if is_bulleted_text(text) {
        Element::new("ListItem", clean_bullets(text))
    } else if is_email_address(text) {
        Element::new("EmailAddress", text)
    } else if is_us_city_state_zip(text) {
        Element::new("Address", text)
    } else if is_possible_numbered_list(text) {
        Element::new("ListItem", text)
    } else if is_possible_narrative_text(text) {
        Element::new("NarrativeText", text)
    } else if is_possible_title(text) {
        Element::new("Title", text)
    } else {
        Element::new("UncategorizedText", text)
    }
}

/// `partition_text(text=...)` with the default `auto_paragraph_grouper`:
/// the grouped text split into paragraphs at `\s*\n\s*`, each stripped and,
/// unless empty or a lone bullet, turned into an element by
/// [`element_from_text`].
pub fn partition_text(text: &str) -> Vec<Element> {
    if py_strip(text).is_empty() {
        return Vec::new();
    }
    let file_text = auto_paragraph_grouper(text);
    let file_text = py_strip(&file_text);
    split_by(file_text, &whitespace_runs(file_text, 1), false)
        .iter()
        .map(|ctext| py_strip(ctext))
        .filter(|ctext| {
            !ctext.is_empty() && !(ctext.chars().count() == 1 && is_bulleted_text(ctext))
        })
        .map(element_from_text)
        .collect()
}

impl UnstructuredEmailLoader {
    /// Loads `file_path` in `mode` (Python's default is `single`).
    pub fn new(file_path: impl Into<PathBuf>, mode: UnstructuredMode) -> Self {
        Self {
            file_path: file_path.into(),
            mode,
            content_source: ContentSource::Html,
            process_attachments: true,
            languages: LanguageOptions::default(),
            html: HtmlOptions::default(),
        }
    }

    /// `content_source` (default `text/html`).
    #[must_use]
    pub fn with_content_source(mut self, source: ContentSource) -> Self {
        self.content_source = source;
        self
    }

    /// `process_attachments` (default `true`): HTML and plain-text
    /// attachments are partitioned, with `attached_to_filename`.
    #[must_use]
    pub fn with_process_attachments(mut self, process: bool) -> Self {
        self.process_attachments = process;
        self
    }

    /// `languages`, `detect_language_per_element` and `language_fallback`.
    #[must_use]
    pub fn with_languages(mut self, languages: LanguageOptions) -> Self {
        self.languages = languages;
        self
    }

    /// The `partition_html` options of an HTML body
    /// (`skip_headers_and_footers`).
    #[must_use]
    pub fn with_html_options(mut self, options: HtmlOptions) -> Self {
        self.html = options;
        self
    }

    /// `partition_html` or `partition_text` of a body or attachment, with
    /// the metadata of their `apply_metadata` decorator.
    fn partition(
        &self,
        text: &str,
        html: bool,
        common: &Map<String, Value>,
    ) -> Result<Vec<Element>> {
        let mut elements =
            if html { partition_html(text, self.html)? } else { partition_text(text) };
        apply_metadata(&mut elements, &self.languages, common);
        Ok(elements)
    }

    /// The elements of the message, as `partition_email`.
    pub fn elements(&self, data: &[u8]) -> Result<Vec<Element>> {
        let message = MessageParser::default()
            .parse(data)
            .ok_or_else(|| Error::Parse("the file is not an e-mail message".into()))?;
        let html = message
            .html_body()
            .enumerate()
            .find(|(_, p)| matches!(p.kind(), PartKind::Html))
            .and_then(|(i, _)| message.body_html(i));
        let plain = message
            .text_body()
            .enumerate()
            .find(|(_, p)| matches!(p.kind(), PartKind::Text))
            .and_then(|(i, _)| message.body_text(i));
        let body = match self.content_source {
            ContentSource::Html => html.map(|h| (h, true)).or(plain.map(|t| (t, false))),
            ContentSource::Plain => plain.map(|t| (t, false)).or(html.map(|h| (h, true))),
        };
        // -- `metadata_last_modified`: the send date in UTC, else the file's --
        let sent = message.date().and_then(|d| {
            chrono::DateTime::from_timestamp(d.to_timestamp(), 0)
                .map(|t| t.format("%Y-%m-%dT%H:%M:%S+00:00").to_string())
        });
        let mut common = file_metadata(&self.file_path, "message/rfc822");
        if let Some(sent) = &sent {
            common.insert("last_modified".into(), Value::from(sent.clone()));
        }
        let mut elements = match body {
            Some((text, html)) => self.partition(&text, html, &common)?,
            None => Vec::new(),
        };
        let mut meta = Map::new();
        let lists = [
            ("bcc_recipient", addresses(message.bcc())),
            ("cc_recipient", addresses(message.cc())),
            ("sent_from", addresses(message.from()).into_iter().take(1).collect()),
            ("sent_to", addresses(message.to())),
        ];
        for (key, values) in lists {
            if !values.is_empty() {
                meta.insert(key.into(), Value::from(values));
            }
        }
        if let Some(id) = message.message_id().filter(|i| !i.is_empty()) {
            meta.insert("email_message_id".into(), Value::from(py_strip_angles(id)));
        }
        if let Some(subject) = message.subject().filter(|s| !s.is_empty()) {
            meta.insert("subject".into(), Value::from(subject));
        }
        for element in &mut elements {
            element.metadata.extend(meta.clone());
        }
        if self.process_attachments {
            let parent = common.get("filename").cloned().unwrap_or(Value::Null);
            let last_modified = common.get("last_modified").cloned();
            for part in message.attachments() {
                if !part.is_text() {
                    continue;
                }
                let html = matches!(part.kind(), PartKind::Html);
                let mut attachment = Map::new();
                attachment.insert(
                    "filetype".into(),
                    Value::from(if html { "text/html" } else { "text/plain" }),
                );
                if let Some(name) = part.attachment_name() {
                    attachment.insert("filename".into(), Value::from(name));
                }
                if let Some(last_modified) = &last_modified {
                    attachment.insert("last_modified".into(), last_modified.clone());
                }
                let text = part.text().map_or_else(
                    || String::from_utf8_lossy(&part.decoded()).into_owned(),
                    |t| t.into_owned(),
                );
                let mut found = self.partition(&text, html, &attachment)?;
                for element in &mut found {
                    element.metadata.insert("attached_to_filename".into(), parent.clone());
                }
                elements.extend(found);
            }
        }
        Ok(elements)
    }
}

/// `raw_id.strip().strip("<>")`.
fn py_strip_angles(id: &str) -> &str {
    super::unstructured_elements::py_strip(id).trim_matches(['<', '>'])
}

#[async_trait]
impl BaseLoader for UnstructuredEmailLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let path = self.file_path.clone();
        let data = tokio::fs::read(&path)
            .await
            .map_err(|e| Error::InvalidInput(format!("{}: {e}", path.display())))?;
        let elements = self.elements(&data)?;
        Ok(to_documents(elements, self.mode, &self.file_path.to_string_lossy()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod partition_text_tests {
    use super::*;

    fn texts(text: &str) -> Vec<(String, &'static str)> {
        partition_text(text).into_iter().map(|e| (e.text, e.category)).collect()
    }

    #[test]
    fn blank_line_documents_rejoin_broken_paragraphs() {
        let out = texts(
            "Hello there,\nthis is a test of the paragraph grouping logic.\n\nSecond paragraph.",
        );
        let joined: Vec<&str> = out.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(
            joined,
            ["Hello there, this is a test of the paragraph grouping logic.", "Second paragraph."]
        );
    }

    #[test]
    fn short_lines_stay_separate() {
        let out = texts(
            "Apache License\nVersion 2.0, January 2004\nhttp://www.apache.org/licenses/\n\nEnd.",
        );
        let joined: Vec<&str> = out.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(
            joined,
            [
                "Apache License",
                "Version 2.0, January 2004",
                "http://www.apache.org/licenses/",
                "End."
            ]
        );
    }

    #[test]
    fn new_line_documents_keep_each_line() {
        let joined: Vec<String> = texts("Line one is here today.\nLine two is here too.")
            .into_iter()
            .map(|(t, _)| t)
            .collect();
        assert_eq!(joined, ["Line one is here today.", "Line two is here too."]);
        assert_eq!(new_line_grouper("a\nb\n"), "a\n\n\nb\n");
    }

    #[test]
    fn bullet_lists_after_a_lead_in_become_list_items() {
        assert_eq!(
            group_broken_paragraphs("Items:\n• first item\n• second item\n\nAfter."),
            "Items:\n\n• first item \n\n• second item\n\nAfter."
        );
        let out = texts("Items:\n• first item\n• second item\n\nAfter.");
        assert_eq!(out[1], ("first item".to_owned(), "ListItem"));
        assert_eq!(out[2], ("second item".to_owned(), "ListItem"));
        // A hyphen inside text is not a bullet; one starting a line is.
        assert_eq!(
            group_broken_paragraphs("- one\n- two 090-1234\n\nx"),
            "- one \n\n- two 090-1234\n\nx"
        );
    }

    #[test]
    fn element_types_and_empty_bullets() {
        let out = texts("•\n\njohn.doe@example.com\n\nSpringfield, IL 62701\n\n1. First step");
        assert_eq!(
            out,
            [
                ("john.doe@example.com".to_owned(), "EmailAddress"),
                ("Springfield, IL 62701".to_owned(), "Address"),
                ("1. First step".to_owned(), "ListItem"),
            ]
        );
        assert!(texts(" \n\t").is_empty());
    }
}
