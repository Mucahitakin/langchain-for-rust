//! Python `str` semantics that the ported splitters rely on.
//!
//! Rust's notion of whitespace, line breaks and printable characters differs
//! from Python's in a few code points; these helpers follow Python exactly.

use unicode_general_category::{GeneralCategory, get_general_category};

/// `str.isspace` for one character: Rust's `White_Space` plus the four
/// information separators U+001C..U+001F, which Python also treats as space.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()` without arguments.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.isspace()`: non-empty and whitespace only.
pub(crate) fn is_all_space(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_space)
}

/// `str.isprintable` for one character.
pub(crate) fn is_printable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    !matches!(
        get_general_category(c),
        GeneralCategory::Control
            | GeneralCategory::Format
            | GeneralCategory::Surrogate
            | GeneralCategory::PrivateUse
            | GeneralCategory::Unassigned
            | GeneralCategory::LineSeparator
            | GeneralCategory::ParagraphSeparator
            | GeneralCategory::SpaceSeparator
    )
}

/// Whether `c` matches Python's `\w` in a `str` pattern: letters, numbers of
/// any kind, and the underscore.
#[cfg(feature = "html")]
pub(crate) fn is_word(c: char) -> bool {
    c == '_'
        || matches!(
            get_general_category(c),
            GeneralCategory::UppercaseLetter
                | GeneralCategory::LowercaseLetter
                | GeneralCategory::TitlecaseLetter
                | GeneralCategory::ModifierLetter
                | GeneralCategory::OtherLetter
                | GeneralCategory::DecimalNumber
                | GeneralCategory::LetterNumber
                | GeneralCategory::OtherNumber
        )
}

/// Whether `c` ends a line for `str.splitlines`.
fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{0b}'
            | '\u{0c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// `str.splitlines(keepends)`.
pub(crate) fn splitlines(s: &str, keepends: bool) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        if !is_line_break(c) {
            continue;
        }
        let mut end = at + c.len_utf8();
        if c == '\r' && chars.peek().is_some_and(|&(_, next)| next == '\n') {
            chars.next();
            end += 1;
        }
        lines.push(if keepends { &s[start..end] } else { &s[start..at] });
        start = end;
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// `str.split()` without arguments: runs of whitespace, no empty parts.
#[cfg(feature = "html")]
pub(crate) fn split_whitespace(s: &str) -> impl Iterator<Item = &str> {
    s.split(is_space).filter(|part| !part.is_empty())
}

/// `re.sub(r"\s+", " ", s)`.
#[cfg(feature = "html")]
pub(crate) fn collapse_space(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_space = false;
    for c in s.chars() {
        if is_space(c) {
            if !in_space {
                out.push(' ');
            }
            in_space = true;
        } else {
            out.push(c);
            in_space = false;
        }
    }
    out
}

/// An insertion-ordered `dict[str, str]`.
#[derive(Debug, Clone, Default)]
pub(crate) struct StrDict(Vec<(String, String)>);

impl StrDict {
    pub(crate) fn insert(&mut self, key: &str, value: String) {
        match self.0.iter_mut().find(|(k, _)| k == key) {
            Some(entry) => entry.1 = value,
            None => self.0.push((key.to_owned(), value)),
        }
    }

    pub(crate) fn remove(&mut self, key: &str) {
        self.0.retain(|(k, _)| k != key);
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn to_map(&self) -> serde_json::Map<String, serde_json::Value> {
        self.0.iter().map(|(k, v)| (k.clone(), serde_json::Value::String(v.clone()))).collect()
    }
}

impl PartialEq for StrDict {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self.0.iter().all(|(k, v)| other.0.iter().any(|(ok, ov)| ok == k && ov == v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitlines_matches_python() {
        assert_eq!(splitlines("a\r\nb\rc\n\nd", true), ["a\r\n", "b\r", "c\n", "\n", "d"]);
        assert_eq!(splitlines("a\r\nb\x0bc\n", false), ["a", "b", "c"]);
        assert!(splitlines("", true).is_empty());
    }

    #[test]
    fn printable_and_space() {
        assert!(!is_printable('\u{feff}'));
        assert!(!is_printable('\t'));
        assert!(is_printable(' '));
        assert!(!is_printable('\u{a0}'));
        assert!(is_space('\u{1f}'));
        assert_eq!(strip("\u{1c} x \n"), "x");
        #[cfg(feature = "html")]
        assert!(is_word('²') && !is_word('\u{301}') && is_word('_'));
    }
}
