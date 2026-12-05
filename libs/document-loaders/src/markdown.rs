//! Markdown files.

use langchain_core::Document;
use serde_json::Value;

use crate::{DocumentLoader, Input, Limits, Result};

/// How a [`MarkdownLoader`] divides a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MarkdownMode {
    /// The whole file is one document.
    #[default]
    Whole,
    /// One document per section, starting at each ATX heading (`#` to `######`) whose level is
    /// at most `max_level`. Deeper headings stay inside their parent section. Headings inside
    /// fenced code blocks are ignored; setext headings (underlined with `===`) are not
    /// recognised.
    ///
    /// Metadata: `headings` (the heading path, outermost first), `heading` and `heading_level`
    /// (the innermost heading). Text before the first heading becomes a document with an empty
    /// path. Sections with only a heading line and no body are skipped.
    Headings {
        /// Deepest heading level that starts a section, 1 to 6.
        max_level: u8,
    },
}

/// Loads Markdown, whole or split by headings.
#[derive(Debug, Clone)]
pub struct MarkdownLoader {
    input: Input,
    mode: MarkdownMode,
    lossy: bool,
    limits: Limits,
}

impl MarkdownLoader {
    /// Reads from a file.
    pub fn new(path: impl Into<std::path::PathBuf>) -> Self {
        Self::from_input(Input::path(path))
    }

    /// Reads from a buffer. A `String` works too.
    pub fn from_bytes(data: impl Into<Vec<u8>>) -> Self {
        Self::from_input(Input::bytes(data))
    }

    /// Reads from any [`Input`].
    pub fn from_input(input: Input) -> Self {
        Self { input, mode: MarkdownMode::Whole, lossy: false, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
    }

    /// Sets how the file is divided.
    #[must_use]
    pub fn with_mode(mut self, mode: MarkdownMode) -> Self {
        self.mode = mode;
        self
    }

    /// Shorthand for [`MarkdownMode::Headings`] with all six levels.
    #[must_use]
    pub fn split_by_headings(self) -> Self {
        self.with_mode(MarkdownMode::Headings { max_level: 6 })
    }

    /// Replaces invalid UTF-8 with U+FFFD instead of failing.
    #[must_use]
    pub fn lossy(mut self) -> Self {
        self.lossy = true;
        self
    }

    /// Sets the limits.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

impl DocumentLoader for MarkdownLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let text = self.input.read_string(self.limits.max_bytes, self.lossy)?;
        let source = self.input.source_name();
        match self.mode {
            MarkdownMode::Whole => Ok(vec![Document::new(text).with_metadata("source", source)]),
            MarkdownMode::Headings { max_level } => {
                split_sections(&text, max_level.clamp(1, 6), &source, &self.limits)
            }
        }
    }
}

struct Section {
    path: Vec<(u8, String)>,
    lines: Vec<String>,
    has_body: bool,
}

fn split_sections(
    text: &str,
    max_level: u8,
    source: &str,
    limits: &Limits,
) -> Result<Vec<Document>> {
    let mut documents = Vec::new();
    let mut stack: Vec<(u8, String)> = Vec::new();
    let mut current = Section { path: Vec::new(), lines: Vec::new(), has_body: false };
    let mut fence: Option<(char, usize)> = None;

    for line in text.lines() {
        if let Some((fence_char, fence_len)) = fence {
            if closes_fence(line, fence_char, fence_len) {
                fence = None;
            }
        } else if let Some(open) = opens_fence(line) {
            fence = Some(open);
        } else if let Some((level, heading)) = parse_heading(line)
            && level <= max_level
        {
            flush(&mut documents, std::mem::take(&mut current.lines), &current, source, limits)?;
            while stack.last().is_some_and(|(top, _)| *top >= level) {
                stack.pop();
            }
            stack.push((level, heading));
            current =
                Section { path: stack.clone(), lines: vec![line.to_owned()], has_body: false };
            continue;
        }
        if !line.trim().is_empty() {
            current.has_body = true;
        }
        current.lines.push(line.to_owned());
    }
    flush(&mut documents, std::mem::take(&mut current.lines), &current, source, limits)?;
    Ok(documents)
}

fn flush(
    documents: &mut Vec<Document>,
    lines: Vec<String>,
    section: &Section,
    source: &str,
    limits: &Limits,
) -> Result<()> {
    if !section.has_body {
        return Ok(());
    }
    limits.check_documents(documents.len() + 1)?;
    let content = lines.join("\n").trim().to_owned();
    let headings: Vec<Value> =
        section.path.iter().map(|(_, heading)| Value::String(heading.clone())).collect();
    let mut document = Document::new(content)
        .with_metadata("source", source)
        .with_metadata("headings", Value::Array(headings));
    if let Some((level, heading)) = section.path.last() {
        document = document
            .with_metadata("heading", heading.clone())
            .with_metadata("heading_level", u64::from(*level));
    }
    documents.push(document);
    Ok(())
}

/// Strips up to three spaces of indentation; `None` if the line is indented further.
fn strip_indent(line: &str) -> Option<&str> {
    let trimmed = line.trim_start_matches(' ');
    (line.len() - trimmed.len() <= 3).then_some(trimmed)
}

pub(crate) fn opens_fence(line: &str) -> Option<(char, usize)> {
    let rest = strip_indent(line)?;
    let fence_char = rest.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let len = rest.chars().take_while(|c| *c == fence_char).count();
    if len < 3 {
        return None;
    }
    // A backtick fence's info string cannot contain backticks.
    if fence_char == '`' && rest[len..].contains('`') {
        return None;
    }
    Some((fence_char, len))
}

pub(crate) fn closes_fence(line: &str, fence_char: char, fence_len: usize) -> bool {
    let Some(rest) = strip_indent(line) else { return false };
    let len = rest.chars().take_while(|c| *c == fence_char).count();
    len >= fence_len && rest[len * fence_char.len_utf8()..].trim().is_empty()
}

fn parse_heading(line: &str) -> Option<(u8, String)> {
    let rest = strip_indent(line)?;
    let level = rest.bytes().take_while(|b| *b == b'#').count();
    if !(1..=6).contains(&level) {
        return None;
    }
    let after = &rest[level..];
    if !(after.is_empty() || after.starts_with(' ') || after.starts_with('\t')) {
        return None;
    }
    let mut text = after.trim();
    // Optional closing sequence: spaces followed by only `#`s.
    let without_hashes = text.trim_end_matches('#');
    if without_hashes.is_empty() {
        text = "";
    } else if without_hashes.ends_with([' ', '\t']) {
        text = without_hashes.trim_end();
    }
    let level = u8::try_from(level).ok()?;
    Some((level, text.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::parse_heading;

    #[test]
    fn headings() {
        assert_eq!(parse_heading("# Title"), Some((1, "Title".to_owned())));
        assert_eq!(parse_heading("### A ###"), Some((3, "A".to_owned())));
        assert_eq!(parse_heading("## C#"), Some((2, "C#".to_owned())));
        assert_eq!(parse_heading("#hashtag"), None);
        assert_eq!(parse_heading("####### seven"), None);
        assert_eq!(parse_heading("    # code"), None);
    }
}
