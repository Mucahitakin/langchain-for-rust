//! Python `re` compatibility: pattern translation and `re.split` semantics.

use fancy_regex::Regex;
use langchain_core::{Error, Result};

/// Whether `c` is whitespace for Python's `str.isspace` / `str.strip`.
///
/// Python also treats the information separators U+001C..U+001F as
/// whitespace, which Rust's `char::is_whitespace` does not.
pub(crate) fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()` without arguments.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(is_py_space)
}

/// Escapes `text` so it matches literally (Python's `re.escape`).
pub(crate) fn escape(text: &str) -> String {
    fancy_regex::escape(text).into_owned()
}

/// Compiles a Python `re` pattern.
pub(crate) fn compile(pattern: &str) -> Result<Regex> {
    let translated = translate(pattern);
    Regex::new(&translated)
        .map_err(|e| Error::InvalidInput(format!("invalid regular expression {pattern:?}: {e}")))
}

fn regex_error(e: &fancy_regex::Error) -> Error {
    Error::InvalidInput(format!("regular expression failed: {e}"))
}

/// Python's `re.search(pattern, text) is not None`.
pub(crate) fn search(regex: &Regex, text: &str) -> Result<bool> {
    regex.is_match(text).map_err(|e| regex_error(&e))
}

/// Python's `re.findall` for a pattern with exactly one group: the text of
/// group 1 for every match (empty when the group did not participate).
pub(crate) fn findall_group1(regex: &Regex, text: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    for caps in python_matches(regex, text)? {
        out.push(caps.get(1).map(str::to_owned).unwrap_or_default());
    }
    Ok(out)
}

/// One match: the whole span plus the text of each capture group.
pub(crate) struct PyMatch<'t> {
    pub start: usize,
    pub end: usize,
    groups: Vec<Option<&'t str>>,
}

impl<'t> PyMatch<'t> {
    fn get(&self, group: usize) -> Option<&'t str> {
        self.groups.get(group.wrapping_sub(1)).copied().flatten()
    }
}

/// Iterates matches like Python's `re.finditer` (3.7+): an empty match is
/// allowed right after a non-empty one, but never twice at one position.
pub(crate) fn python_matches<'t>(regex: &Regex, text: &'t str) -> Result<Vec<PyMatch<'t>>> {
    let mut out = Vec::new();
    let mut pos = 0;
    let mut forbid_empty_at = None;
    while pos <= text.len() {
        let Some(caps) = regex.captures_from_pos(text, pos).map_err(|e| regex_error(&e))? else {
            break;
        };
        let Some(whole) = caps.get(0) else { break };
        let (start, end) = (whole.start(), whole.end());
        if start == end && forbid_empty_at == Some(start) {
            // Python requires the next match to advance; retry one character on.
            match text[start..].chars().next() {
                Some(c) => {
                    pos = start + c.len_utf8();
                    forbid_empty_at = None;
                    continue;
                }
                None => break,
            }
        }
        let groups = (1..caps.len()).map(|i| caps.get(i).map(|m| m.as_str())).collect();
        out.push(PyMatch { start, end, groups });
        forbid_empty_at = (start == end).then_some(end);
        pos = end;
    }
    Ok(out)
}

/// Python's `re.split(pattern, text)`: the text between matches, with the
/// text of every capture group (or `None`) inserted after each piece.
pub(crate) fn split<'t>(regex: &Regex, text: &'t str) -> Result<Vec<Option<&'t str>>> {
    let mut out = Vec::new();
    let mut last = 0;
    for m in python_matches(regex, text)? {
        out.push(Some(&text[last..m.start]));
        out.extend(m.groups.iter().copied());
        last = m.end;
    }
    out.push(Some(&text[last..]));
    Ok(out)
}

/// Rewrites Python-only syntax into the `fancy-regex` dialect:
///
/// * `{` and `}` that do not form a repetition are literals in Python;
/// * `{,n}` means `{0,n}`;
/// * `$` (without multi-line mode) also matches before a final newline;
/// * `\Z` is the end of the text;
/// * inside a class, `[`, `&`, `~` and `-` used as set operators are literals.
fn translate(pattern: &str) -> String {
    let multiline = has_multiline_flag(pattern);
    let chars: Vec<char> = pattern.chars().collect();
    let mut out = String::with_capacity(pattern.len() + 8);
    let mut i = 0;
    let mut in_class = false;
    while i < chars.len() {
        let c = chars[i];
        if c == '\\' {
            match chars.get(i + 1) {
                Some('Z') => out.push_str("\\z"),
                Some(&next) => {
                    out.push('\\');
                    out.push(next);
                }
                None => out.push('\\'),
            }
            i += 2;
            continue;
        }
        if in_class {
            match c {
                ']' => {
                    in_class = false;
                    out.push(']');
                }
                '[' => out.push_str("\\["),
                '&' => out.push_str("\\&"),
                '~' => out.push_str("\\~"),
                '-' if chars.get(i + 1) == Some(&'-') => out.push_str("\\-"),
                _ => out.push(c),
            }
            i += 1;
            continue;
        }
        match c {
            '[' => {
                in_class = true;
                out.push('[');
                i += 1;
                if chars.get(i) == Some(&'^') {
                    out.push('^');
                    i += 1;
                }
                // A `]` right after the opening bracket is a literal.
                if chars.get(i) == Some(&']') {
                    out.push_str("\\]");
                    i += 1;
                }
                continue;
            }
            '{' => {
                if let Some((repetition, used)) = repetition(&chars[i..]) {
                    out.push_str(&repetition);
                    i += used;
                } else {
                    out.push_str("\\{");
                    i += 1;
                }
                continue;
            }
            '}' => out.push_str("\\}"),
            '$' if !multiline => out.push_str("(?=\\n?\\z)"),
            _ => out.push(c),
        }
        i += 1;
    }
    out
}

/// Parses a Python counted repetition at the start of `chars`, returning its
/// `fancy-regex` spelling and how many characters it spans.
fn repetition(chars: &[char]) -> Option<(String, usize)> {
    let mut i = 1;
    if chars.get(i) == Some(&'}') {
        return None;
    }
    let digits = |i: &mut usize| {
        let mut s = String::new();
        while let Some(d) = chars.get(*i).filter(|d| d.is_ascii_digit()) {
            s.push(*d);
            *i += 1;
        }
        s
    };
    let lo = digits(&mut i);
    let mut comma = false;
    let mut hi = String::new();
    if chars.get(i) == Some(&',') {
        comma = true;
        i += 1;
        hi = digits(&mut i);
    }
    if chars.get(i) != Some(&'}') {
        return None;
    }
    let lo = if lo.is_empty() { "0".to_owned() } else { lo };
    let spelled = if comma { format!("{{{lo},{hi}}}") } else { format!("{{{lo}}}") };
    Some((spelled, i + 1))
}

/// Whether the pattern turns on multi-line mode with an inline flag group.
fn has_multiline_flag(pattern: &str) -> bool {
    pattern.match_indices("(?").any(|(at, _)| {
        pattern[at + 2..]
            .chars()
            .take_while(|c| c.is_ascii_alphabetic() || *c == '-')
            .take_while(|c| *c != '-')
            .any(|c| c == 'm')
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn py_split(pattern: &str, text: &str) -> Vec<Option<String>> {
        split(&compile(pattern).unwrap(), text)
            .unwrap()
            .into_iter()
            .map(|s| s.map(str::to_owned))
            .collect()
    }

    fn some(items: &[&str]) -> Vec<Option<String>> {
        items.iter().map(|s| Some((*s).to_owned())).collect()
    }

    #[test]
    fn translates_python_only_syntax() {
        assert_eq!(translate("a{,3}"), "a{0,3}");
        assert_eq!(translate("\\\\chapter{"), "\\\\chapter\\{");
        assert_eq!(translate("x{}"), "x\\{\\}");
        assert_eq!(translate("[]a]"), "[\\]a]");
        assert_eq!(translate("$"), "(?=\\n?\\z)");
        assert_eq!(translate("(?m)$"), "(?m)$");
        assert_eq!(translate("[a&&b]"), "[a\\&\\&b]");
    }

    #[test]
    fn splits_like_python() {
        // re.split(r"\b", "a b") == ['', 'a', ' ', 'b', '']
        assert_eq!(py_split(r"\b", "a b"), some(&["", "a", " ", "b", ""]));
        // re.split("x*", "abxd") == ['', 'a', 'b', '', 'd', '']
        assert_eq!(py_split("x*", "abxd"), some(&["", "a", "b", "", "d", ""]));
        // re.split("(,)", "a,b") == ['a', ',', 'b']
        assert_eq!(py_split("(,)", "a,b"), some(&["a", ",", "b"]));
        // re.split("(a)|b", "xbx") == ['x', None, 'x']
        assert_eq!(py_split("(a)|b", "xbx"), vec![Some("x".into()), None, Some("x".into())]);
        // re.split("$", "a\n") == ['a', '\n', '']
        assert_eq!(py_split("$", "a\n"), some(&["a", "\n", ""]));
        // re.split("(?<=mid)", "abcmiddef") == ['abcmid', 'def']
        assert_eq!(py_split("(?<=mid)", "abcmiddef"), some(&["abcmid", "def"]));
        assert!(compile("\\\\chapter{").is_ok());
        assert!(compile("(").is_err());
    }

    #[test]
    fn strips_like_python() {
        assert_eq!(py_strip("\u{1c} a \u{a0}\n"), "a");
    }
}
