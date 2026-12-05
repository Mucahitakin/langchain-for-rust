//! SubRip and WebVTT subtitles, behind the `srt` feature.

use langchain_core::Document;

use crate::{DocumentLoader, Error, Input, Limits, Result};

/// Loads SubRip (`.srt`) or WebVTT (`.vtt`) subtitles as one document: the text of every cue,
/// in file order, joined by single spaces (like LangChain's `SRTLoader`).
///
/// Cue numbers, identifiers, timing lines and cue settings are dropped, as are formatting tags
/// (`<i>`, `<b>`, `<font …>`, WebVTT `<c.class>`, `<v Speaker>` and inline timestamps) and
/// `{\an8}`-style positioning codes; `&amp;`, `&lt;`, `&gt;` and `&nbsp;` are decoded. WebVTT
/// is recognised by its `WEBVTT` header, and its `NOTE`, `STYLE` and `REGION` blocks are
/// skipped. A byte order mark, CRLF or CR line endings and a missing final blank line are
/// accepted.
///
/// Metadata: `source`. Invalid UTF-8 is an error unless [`lossy`](Self::lossy) is set. Input
/// that is not blank but has no cue (no `-->` timing line) fails with [`Error::Parse`].
#[derive(Debug, Clone)]
pub struct SrtLoader {
    input: Input,
    lossy: bool,
    limits: Limits,
}

impl SrtLoader {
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
        Self { input, lossy: false, limits: Limits::default() }
    }

    /// Sets the `source` reported for a buffer. Ignored for paths.
    #[must_use]
    pub fn with_source_name(mut self, name: impl Into<String>) -> Self {
        self.input.rename(name.into());
        self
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

impl DocumentLoader for SrtLoader {
    fn load(&self) -> Result<Vec<Document>> {
        let raw = self.input.read_string(self.limits.max_bytes, self.lossy)?;
        let source = self.input.source_name();
        let text = subtitle_text(&raw).ok_or_else(|| Error::Parse {
            format: "srt",
            source_name: source.clone(),
            message: "no subtitle cue (a line with `-->`) found".to_owned(),
        })?;
        Ok(vec![Document::new(text).with_metadata("source", source)])
    }
}

/// The text of all cues joined by spaces; `None` if the input is not blank but has no cue.
fn subtitle_text(raw: &str) -> Option<String> {
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let normalized = raw.replace("\r\n", "\n").replace('\r', "\n");
    let mut lines = normalized.split('\n').peekable();
    let vtt = lines.peek().is_some_and(|first| {
        first
            .strip_prefix("WEBVTT")
            .is_some_and(|rest| rest.is_empty() || rest.starts_with([' ', '\t']))
    });

    let mut words: Vec<String> = Vec::new();
    let mut found_cue = false;
    let mut other_text = false;
    // Blocks are separated by blank lines.
    let mut block: Vec<&str> = Vec::new();
    let mut first_block = true;
    let mut flush = |block: &mut Vec<&str>, first_block: &mut bool| {
        if block.is_empty() {
            return;
        }
        let is_header = vtt && *first_block;
        *first_block = false;
        let lines = std::mem::take(block);
        if is_header {
            return;
        }
        let Some(timing) = lines.iter().position(|line| line.contains("-->")) else {
            let first = lines.first().map_or("", |line| line.trim());
            let skipped = vtt
                && ["NOTE", "STYLE", "REGION"].iter().any(|keyword| {
                    first
                        .strip_prefix(keyword)
                        .is_some_and(|rest| rest.is_empty() || rest.starts_with([' ', '\t']))
                });
            if !skipped {
                other_text = true;
            }
            return;
        };
        found_cue = true;
        for line in &lines[timing + 1..] {
            let cleaned = clean_line(line);
            if !cleaned.is_empty() {
                words.push(cleaned);
            }
        }
    };
    for line in lines {
        if line.trim().is_empty() {
            flush(&mut block, &mut first_block);
        } else {
            block.push(line);
        }
    }
    flush(&mut block, &mut first_block);

    if !found_cue && other_text {
        return None;
    }
    Some(words.join(" "))
}

/// Longest tag or positioning code recognised, which keeps cleaning linear in the input.
const MAX_TAG_LEN: usize = 256;

/// Removes tags and positioning codes, decodes basic entities and collapses whitespace.
fn clean_line(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while let Some(c) = line[i..].chars().next() {
        let rest = &line[i..];
        let window = |from: usize| {
            let mut to = rest.len().min(from + MAX_TAG_LEN);
            while !rest.is_char_boundary(to) {
                to -= 1;
            }
            &rest[from..to]
        };
        let skip = match c {
            '<' => window(1).find('>').filter(|end| is_tag(&rest[1..1 + end])).map(|end| end + 2),
            '{' if rest.starts_with("{\\") => window(2).find('}').map(|end| end + 3),
            _ => None,
        };
        match skip {
            Some(len) => i += len,
            None => {
                out.push(c);
                i += c.len_utf8();
            }
        }
    }
    let decoded =
        out.replace("&nbsp;", " ").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&");
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Whether the text between `<` and `>` looks like a formatting tag rather than prose.
fn is_tag(tag: &str) -> bool {
    let tag = tag.strip_prefix('/').unwrap_or(tag);
    let Some(first) = tag.chars().next() else { return false };
    first.is_ascii_alphabetic() || first.is_ascii_digit()
}

#[cfg(test)]
mod tests {
    use super::clean_line;

    #[test]
    fn cleaning() {
        assert_eq!(clean_line("<i>Hello</i>, <b>world</b>"), "Hello, world");
        assert_eq!(clean_line("{\\an8}Top"), "Top");
        assert_eq!(clean_line("<v Bob>Hi <00:00:01.000>there"), "Hi there");
        assert_eq!(clean_line("a < b and c > d"), "a < b and c > d");
        assert_eq!(clean_line("Tom &amp; Jerry"), "Tom & Jerry");
    }
}
