//! Obsidian vaults.

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use langchain_core::Document;
use serde_json::{Map, Number, Value};

use crate::base::{DocumentIter, collect};
use crate::directory::factory;
use crate::markdown::{closes_fence, opens_fence};
use crate::{DirectoryLoader, DocumentLoader, Input, Limits, Result};

/// Loads an Obsidian vault: one document per Markdown note (`.md`).
///
/// The content is the note without its YAML front matter. Metadata:
///
/// - `source`: the path of the note.
/// - `created` and `last_modified`: file times in whole seconds since the Unix epoch, when the
///   platform reports them.
/// - every front matter field, parsed with a small, safe YAML subset: `key: value` pairs with
///   strings (plain, `'single'` or `"double"` quoted), integers, floats, booleans, `null`,
///   flow lists (`[a, b]`), block lists (`- a` lines) and `|`/`>` block strings. Nested
///   mappings and other YAML features (anchors, tags, multi-document streams) are skipped,
///   never evaluated. A front matter field may override `created` or `last_modified`.
/// - every Dataview inline field (`key:: value` on its own line, or `[key:: value]` /
///   `(key:: value)` inside a line), as a string; it overrides a front matter field of the
///   same name.
/// - `tags`: the front matter `tags` (or `tag`) followed by the inline `#tags` of the body,
///   without `#`, deduplicated. Text in fenced code blocks and inline code spans is ignored,
///   and a `#` must start a line or follow whitespace and be followed by at least one
///   non-digit tag character (so `# Heading` and `#123` are not tags).
/// - `wikilinks`: the targets of `[[Note]]`, `[[Note|alias]]`, `[[Note#Heading]]` and
///   `![[embed]]` links, without alias, heading or block part, deduplicated.
///
/// `source`, `tags` and `wikilinks` are always set by the loader. The front matter is only
/// recognised when the first line is `---`; it ends at the next `---` or `...` line, and
/// without one the whole file is content.
///
/// The vault is walked by a [`DirectoryLoader`], with the same safety rules: hidden files and
/// directories (`.obsidian`, `.trash`) are skipped, links are not followed and the walk is
/// bounded by [`Limits`]. Notes must be valid UTF-8.
#[derive(Debug, Clone)]
pub struct ObsidianLoader {
    inner: DirectoryLoader,
}

impl ObsidianLoader {
    /// Loads the vault under `root`, recursively.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self {
            inner: DirectoryLoader::without_loaders(root)
                .with_loader("md", factory(|input, limits| ObsidianNote { input, limits })),
        }
    }

    /// Skips notes that fail to load instead of stopping, as
    /// [`DirectoryLoader::silent_errors`] does.
    #[must_use]
    pub fn silent_errors(mut self, silent_errors: bool) -> Self {
        self.inner = self.inner.silent_errors(silent_errors);
        self
    }

    /// Sets the limits for the walk and for every note.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.inner = self.inner.with_limits(limits);
        self
    }
}

impl DocumentLoader for ObsidianLoader {
    fn load(&self) -> Result<Vec<Document>> {
        collect(self.load_iter())
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        self.inner.load_iter()
    }
}

/// One note.
struct ObsidianNote {
    input: Input,
    limits: Limits,
}

impl DocumentLoader for ObsidianNote {
    fn load(&self) -> Result<Vec<Document>> {
        let text = self.input.read_string(self.limits.max_bytes, false)?;
        let note = parse_note(&text);

        let mut metadata = Map::new();
        if let Some(file) = self.input.as_path().and_then(|path| std::fs::metadata(path).ok()) {
            if let Some(created) = file.created().ok().and_then(unix_seconds) {
                metadata.insert("created".to_owned(), Value::from(created));
            }
            if let Some(modified) = file.modified().ok().and_then(unix_seconds) {
                metadata.insert("last_modified".to_owned(), Value::from(modified));
            }
        }
        let mut tags = Vec::new();
        for (key, value) in note.front_matter {
            if key == "tags" || key == "tag" {
                tags.extend(front_matter_tags(&value));
            } else {
                metadata.insert(key, value);
            }
        }
        for (key, value) in note.fields {
            metadata.insert(key, Value::String(value));
        }
        tags.extend(note.tags);
        metadata.insert("tags".to_owned(), strings(dedup(tags)));
        metadata.insert("wikilinks".to_owned(), strings(dedup(note.wikilinks)));
        metadata.insert("source".to_owned(), Value::String(self.input.source_name()));

        let mut document = Document::new(note.body);
        document.metadata = metadata;
        Ok(vec![document])
    }
}

fn unix_seconds(time: SystemTime) -> Option<u64> {
    time.duration_since(UNIX_EPOCH).ok().map(|duration| duration.as_secs())
}

fn strings(values: Vec<String>) -> Value {
    Value::Array(values.into_iter().map(Value::String).collect())
}

fn dedup(values: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    values.into_iter().filter(|value| seen.insert(value.clone())).collect()
}

/// Tags from a front matter value: a list, or a string separated by commas or spaces.
fn front_matter_tags(value: &Value) -> Vec<String> {
    let raw: Vec<String> = match value {
        Value::Array(items) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .collect(),
        Value::String(s) => s.split([',', ' ', '\t']).map(str::to_owned).collect(),
        _ => Vec::new(),
    };
    raw.into_iter()
        .map(|tag| tag.trim().trim_start_matches('#').to_owned())
        .filter(|tag| !tag.is_empty())
        .collect()
}

/// A parsed note.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Note {
    /// The note without front matter.
    pub(crate) body: String,
    /// Front matter fields in order.
    pub(crate) front_matter: Vec<(String, Value)>,
    /// Inline `#tags`, without `#`.
    pub(crate) tags: Vec<String>,
    /// Wikilink targets.
    pub(crate) wikilinks: Vec<String>,
    /// Dataview inline fields.
    pub(crate) fields: Vec<(String, String)>,
}

pub(crate) fn parse_note(text: &str) -> Note {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let (front_matter, body) = split_front_matter(text);
    let mut note = Note {
        body: body.to_owned(),
        front_matter: front_matter.map(parse_yaml).unwrap_or_default(),
        ..Note::default()
    };
    let mut fence: Option<(char, usize)> = None;
    for line in body.lines() {
        if let Some((fence_char, fence_len)) = fence {
            if closes_fence(line, fence_char, fence_len) {
                fence = None;
            }
            continue;
        }
        if let Some(open) = opens_fence(line) {
            fence = Some(open);
            continue;
        }
        let line = blank_code_spans(line);
        collect_tags(&line, &mut note.tags);
        collect_wikilinks(&line, &mut note.wikilinks);
        collect_fields(&line, &mut note.fields);
    }
    note
}

/// Splits `---` front matter from the body. Returns `(None, text)` without front matter.
fn split_front_matter(text: &str) -> (Option<&str>, &str) {
    let mut lines = text.split_inclusive('\n');
    let Some(first) = lines.next() else { return (None, text) };
    if first.trim_end() != "---" {
        return (None, text);
    }
    let start = first.len();
    let mut offset = start;
    for line in lines {
        let trimmed = line.trim_end();
        if trimmed == "---" || trimmed == "..." {
            let body = &text[offset + line.len()..];
            return (Some(&text[start..offset]), body.trim_start_matches(['\r', '\n']));
        }
        offset += line.len();
    }
    (None, text)
}

/// Replaces the contents of inline code spans with spaces.
fn blank_code_spans(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find('`') {
        out.push_str(&rest[..start]);
        let run = rest[start..].bytes().take_while(|b| *b == b'`').count();
        let fence = &rest[start..start + run];
        let after = &rest[start + run..];
        // The closing run must have exactly the same length.
        let mut search = 0;
        let mut close = None;
        while let Some(found) = after[search..].find(fence) {
            let at = search + found;
            let len = after[at..].bytes().take_while(|b| *b == b'`').count();
            if len == run {
                close = Some(at);
                break;
            }
            search = at + len;
        }
        match close {
            Some(at) => {
                out.extend(std::iter::repeat_n(' ', run * 2 + at));
                rest = &after[at + run..];
            }
            None => {
                out.push_str(fence);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

fn is_tag_char(c: char) -> bool {
    c.is_alphanumeric() || matches!(c, '_' | '-' | '/')
}

fn collect_tags(line: &str, tags: &mut Vec<String>) {
    let mut previous: Option<char> = None;
    for (index, c) in line.char_indices() {
        if c == '#' && previous.is_none_or(char::is_whitespace) {
            let rest = &line[index + 1..];
            let len = rest.find(|c: char| !is_tag_char(c)).unwrap_or(rest.len());
            let tag = rest[..len].trim_end_matches('/');
            if !tag.is_empty() && tag.chars().any(|c| !c.is_ascii_digit()) {
                tags.push(tag.to_owned());
            }
        }
        previous = Some(c);
    }
}

fn collect_wikilinks(line: &str, links: &mut Vec<String>) {
    let mut rest = line;
    while let Some(start) = rest.find("[[") {
        let after = &rest[start + 2..];
        let Some(end) = after.find("]]") else { break };
        let inner = &after[..end];
        let target = inner.split('|').next().unwrap_or_default();
        let target = target.split(['#', '^']).next().unwrap_or_default().trim();
        if !target.is_empty() && !target.contains('[') {
            links.push(target.to_owned());
        }
        rest = &after[end + 2..];
    }
}

fn is_field_key(key: &str) -> bool {
    !key.is_empty()
        && key.chars().next().is_some_and(char::is_alphanumeric)
        && key.chars().all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | ' '))
}

fn collect_fields(line: &str, fields: &mut Vec<(String, String)>) {
    // A whole-line field.
    if let Some((key, value)) = line.split_once("::") {
        let key = key.trim();
        let key = key.strip_prefix("- ").or_else(|| key.strip_prefix("* ")).unwrap_or(key).trim();
        if is_field_key(key) && !value.trim_start().starts_with(':') {
            fields.push((key.to_owned(), value.trim().to_owned()));
            return;
        }
    }
    // Bracketed fields inside the line.
    for (open, close) in [('[', ']'), ('(', ')')] {
        let mut rest = line;
        while let Some(start) = rest.find(open) {
            let after = &rest[start + 1..];
            let Some(end) = after.find(close) else { break };
            if let Some((key, value)) = after[..end].split_once("::") {
                let key = key.trim();
                if is_field_key(key) {
                    fields.push((key.to_owned(), value.trim().to_owned()));
                }
            }
            rest = &after[end..];
        }
    }
}

/// Parses the supported YAML subset into fields, in order. Unsupported lines are skipped.
pub(crate) fn parse_yaml(yaml: &str) -> Vec<(String, Value)> {
    let lines: Vec<&str> = yaml.lines().collect();
    let mut fields: Vec<(String, Value)> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        i += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || line.starts_with([' ', '\t']) {
            continue;
        }
        let Some((key, value)) = split_key(line) else { continue };
        let value = strip_comment(value).trim();
        // Lines that belong to this key: indented, blank, or `- ` list items.
        let block_end = lines[i..]
            .iter()
            .position(|next| {
                !(next.trim().is_empty()
                    || next.starts_with([' ', '\t'])
                    || next.trim_start().starts_with("- ")
                    || next.trim() == "-")
            })
            .map_or(lines.len(), |offset| i + offset);
        let block = &lines[i..block_end];
        let parsed = if value.is_empty() {
            i = block_end;
            parse_block(block)
        } else if let Some(indicator) = value.strip_prefix(['|', '>']) {
            i = block_end;
            if indicator.chars().all(|c| matches!(c, '-' | '+' | '0'..='9')) {
                Some(Value::String(block_string(block, value.starts_with('>'))))
            } else {
                Some(parse_scalar(value))
            }
        } else if value.starts_with('[') {
            Some(parse_flow_list(value))
        } else if value.starts_with('{') {
            None
        } else {
            Some(parse_scalar(value))
        };
        if let Some(parsed) = parsed {
            match fields.iter_mut().find(|(existing, _)| *existing == key) {
                Some((_, existing)) => *existing = parsed,
                None => fields.push((key, parsed)),
            }
        }
    }
    fields
}

/// Splits `key: value`, with an optionally quoted key.
fn split_key(line: &str) -> Option<(String, &str)> {
    let (key, rest) = if let Some(quote @ ('"' | '\'')) = line.chars().next() {
        let end = line[1..].find(quote)? + 1;
        (line[1..end].to_owned(), line[end + 1..].trim_start())
    } else {
        let colon = line
            .match_indices(':')
            .map(|(at, _)| at)
            .find(|at| line[at + 1..].is_empty() || line[at + 1..].starts_with([' ', '\t']))?;
        (line[..colon].trim().to_owned(), &line[colon..])
    };
    let value = rest.strip_prefix(':')?;
    if !(value.is_empty() || value.starts_with([' ', '\t'])) || key.is_empty() {
        return None;
    }
    Some((key, value))
}

/// Drops a ` #comment` outside quotes.
fn strip_comment(value: &str) -> &str {
    let mut quote: Option<char> = None;
    let mut previous = ' ';
    for (index, c) in value.char_indices() {
        match quote {
            Some(q) if c == q => quote = None,
            Some(_) => {}
            None if (c == '"' || c == '\'') && previous.is_whitespace() => quote = Some(c),
            None if c == '#' && previous.is_whitespace() => return &value[..index],
            None => {}
        }
        previous = c;
    }
    value
}

/// The value of a key followed by indented lines: a block list, or `null` when empty.
/// Nested mappings are not supported and give `None`.
fn parse_block(block: &[&str]) -> Option<Value> {
    let mut items = Vec::new();
    let mut other = false;
    for line in block {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed == "-" {
            items.push(Value::Null);
        } else if let Some(item) = trimmed.strip_prefix("- ") {
            let item = strip_comment(item).trim();
            items.push(if item.starts_with('[') {
                parse_flow_list(item)
            } else {
                parse_scalar(item)
            });
        } else if items.is_empty() {
            other = true;
        }
    }
    if !items.is_empty() {
        Some(Value::Array(items))
    } else if other {
        None
    } else {
        Some(Value::Null)
    }
}

/// A `|` (literal) or `>` (folded) block string, without trailing newline.
fn block_string(block: &[&str], folded: bool) -> String {
    let indent = block
        .iter()
        .filter(|line| !line.trim().is_empty())
        .map(|line| line.len() - line.trim_start().len())
        .min()
        .unwrap_or(0);
    let lines: Vec<&str> =
        block.iter().map(|line| line.get(indent..).unwrap_or("").trim_end()).collect();
    let text = if folded {
        let mut out = String::new();
        for line in &lines {
            if line.is_empty() {
                out.push('\n');
            } else {
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push(' ');
                }
                out.push_str(line);
            }
        }
        out
    } else {
        lines.join("\n")
    };
    text.trim_end().to_owned()
}

/// A flow list `[a, "b, c", 3]` on one line; anything else is kept as a string.
fn parse_flow_list(value: &str) -> Value {
    let Some(inner) = value.strip_prefix('[').and_then(|v| v.strip_suffix(']')) else {
        return Value::String(value.to_owned());
    };
    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    for c in inner.chars() {
        match quote {
            Some(q) => {
                current.push(c);
                if c == q {
                    quote = None;
                }
            }
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                current.push(c);
            }
            None if c == ',' => items.push(std::mem::take(&mut current)),
            None => current.push(c),
        }
    }
    items.push(current);
    let items: Vec<Value> = items
        .iter()
        .map(|item| item.trim())
        .filter(|item| !item.is_empty())
        .map(parse_scalar)
        .collect();
    Value::Array(items)
}

/// A scalar: quoted string, `null`, boolean, integer, float or plain string.
fn parse_scalar(value: &str) -> Value {
    let value = value.trim();
    if let Some(inner) = value.strip_prefix('"').and_then(|v| v.strip_suffix('"')) {
        return Value::String(unescape_double(inner));
    }
    if let Some(inner) = value.strip_prefix('\'').and_then(|v| v.strip_suffix('\'')) {
        return Value::String(inner.replace("''", "'"));
    }
    match value {
        "" | "~" | "null" | "Null" | "NULL" => return Value::Null,
        "true" | "True" | "TRUE" => return Value::Bool(true),
        "false" | "False" | "FALSE" => return Value::Bool(false),
        _ => {}
    }
    let digits = value.strip_prefix(['-', '+']).unwrap_or(value);
    let leading_zero = digits.len() > 1 && digits.starts_with('0');
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && !leading_zero {
        if let Ok(integer) = value.parse::<i64>() {
            return Value::Number(integer.into());
        }
        return Value::String(value.to_owned());
    }
    let float_like =
        digits.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'-' | b'+'))
            && digits.bytes().next().is_some_and(|b| b.is_ascii_digit())
            && !(leading_zero && digits.as_bytes().get(1) != Some(&b'.'));
    if float_like
        && let Ok(float) = value.parse::<f64>()
        && let Some(number) = Number::from_f64(float)
    {
        return Value::Number(number);
    }
    Value::String(value.to_owned())
}

fn unescape_double(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('0') => out.push('\0'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::{blank_code_spans, parse_note, parse_yaml};

    fn yaml(text: &str) -> Value {
        Value::Object(parse_yaml(text).into_iter().collect())
    }

    #[test]
    fn yaml_subset() {
        let parsed = yaml(
            "title: \"Hello: world\"\nsingle: 'it''s'\ncount: 42\nratio: 1.5\nzip: 01234\n\
             version: 1.2.3\ndone: true\nnothing: ~\nempty:\nlist: [a, \"b, c\", 3]\n\
             block:\n  - x\n  - 2\nflat:\n- y\nnested:\n  key: value\ntext: |\n  line 1\n  line 2\n\
             folded: >-\n  one\n  two\ncomment: value # note\n# whole comment\n\"quoted key\": v\n",
        );
        assert_eq!(
            parsed,
            json!({
                "title": "Hello: world",
                "single": "it's",
                "count": 42,
                "ratio": 1.5,
                "zip": "01234",
                "version": "1.2.3",
                "done": true,
                "nothing": null,
                "empty": null,
                "list": ["a", "b, c", 3],
                "block": ["x", 2],
                "flat": ["y"],
                "text": "line 1\nline 2",
                "folded": "one two",
                "comment": "value",
                "quoted key": "v",
            })
        );
    }

    #[test]
    fn code_spans() {
        assert_eq!(blank_code_spans("a `#b` c"), format!("a{}c", " ".repeat(6)));
        assert_eq!(blank_code_spans("a ``x ` y`` #z"), format!("a{}#z", " ".repeat(11)));
        assert_eq!(blank_code_spans("unclosed ` #t"), "unclosed ` #t");
    }

    #[test]
    fn note_parts() {
        let note = parse_note(
            "---\ntags: [one, \"#two\"]\n---\n# Heading #inline\n\nText #three and #123, \
             not#four, `#five`.\n[[Target|Alias]] ![[Image.png]] [[Note#Part]] [[#Self]]\n\
             rating:: 5\nSee [mood:: happy] and (weather:: sunny).\n```\n#six [[Hidden]]\n```\n",
        );
        assert_eq!(note.tags, ["inline", "three"]);
        assert_eq!(note.wikilinks, ["Target", "Image.png", "Note"]);
        assert_eq!(
            note.fields,
            [
                ("rating".to_owned(), "5".to_owned()),
                ("mood".to_owned(), "happy".to_owned()),
                ("weather".to_owned(), "sunny".to_owned()),
            ]
        );
        assert!(note.body.starts_with("# Heading"));
    }
}
