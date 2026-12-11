//! Text helpers of the TUI: Python's `unicode_security` (hidden-character
//! detection), `format_token_count`, `format_duration`, and line wrapping
//! of styled text to the terminal width (Textual lays text out itself).

use ratatui::style::Style;
use ratatui::text::{Line, Span};
use serde_json::Value;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Code points treated as deceptive or invisible, Python's
/// `_DANGEROUS_CODEPOINTS`, with their Unicode names.
const DANGEROUS: [(char, &str); 20] = [
    ('\u{202A}', "LEFT-TO-RIGHT EMBEDDING"),
    ('\u{202B}', "RIGHT-TO-LEFT EMBEDDING"),
    ('\u{202C}', "POP DIRECTIONAL FORMATTING"),
    ('\u{202D}', "LEFT-TO-RIGHT OVERRIDE"),
    ('\u{202E}', "RIGHT-TO-LEFT OVERRIDE"),
    ('\u{2066}', "LEFT-TO-RIGHT ISOLATE"),
    ('\u{2067}', "RIGHT-TO-LEFT ISOLATE"),
    ('\u{2068}', "FIRST STRONG ISOLATE"),
    ('\u{2069}', "POP DIRECTIONAL ISOLATE"),
    ('\u{200B}', "ZERO WIDTH SPACE"),
    ('\u{200C}', "ZERO WIDTH NON-JOINER"),
    ('\u{200D}', "ZERO WIDTH JOINER"),
    ('\u{200E}', "LEFT-TO-RIGHT MARK"),
    ('\u{200F}', "RIGHT-TO-LEFT MARK"),
    ('\u{2060}', "WORD JOINER"),
    ('\u{FEFF}', "ZERO WIDTH NO-BREAK SPACE"),
    ('\u{00AD}', "SOFT HYPHEN"),
    ('\u{034F}', "COMBINING GRAPHEME JOINER"),
    ('\u{115F}', "HANGUL CHOSEONG FILLER"),
    ('\u{1160}', "HANGUL JUNGSEONG FILLER"),
];

fn dangerous_name(c: char) -> Option<&'static str> {
    DANGEROUS.iter().find(|(d, _)| *d == c).map(|(_, name)| *name)
}

/// Python's `strip_dangerous_unicode`.
pub fn strip_dangerous_unicode(text: &str) -> String {
    text.chars().filter(|c| dangerous_name(*c).is_none()).collect()
}

/// Python's `detect_dangerous_unicode`, as `U+XXXX NAME` entries in order.
pub fn detect_dangerous_unicode(text: &str) -> Vec<String> {
    text.chars()
        .filter_map(|c| dangerous_name(c).map(|name| format!("U+{:04X} {name}", u32::from(c))))
        .collect()
}

/// Python's `summarize_issues` with `max_items=3`.
pub fn summarize_issues(issues: &[String]) -> String {
    let mut unique: Vec<&String> = Vec::new();
    for issue in issues {
        if !unique.contains(&issue) {
            unique.push(issue);
        }
    }
    let max_items = 3;
    let joined =
        |items: &[&String]| items.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", ");
    if unique.len() <= max_items {
        return joined(&unique);
    }
    let remainder = unique.len() - max_items;
    let suffix = if remainder == 1 { "entry" } else { "entries" };
    format!("{}, +{remainder} more {suffix}", joined(&unique[..max_items]))
}

/// Python's `render_with_unicode_markers`.
pub fn render_with_unicode_markers(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        match dangerous_name(c) {
            Some(name) => out.push_str(&format!("<U+{:04X} {name}>", u32::from(c))),
            None => out.push(c),
        }
    }
    out
}

/// Python's `iter_string_values`: `(path, text)` of every string leaf.
pub fn iter_string_values(value: &Value, prefix: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                let path = if prefix.is_empty() { key.clone() } else { format!("{prefix}.{key}") };
                match child {
                    Value::String(text) => out.push((path, text.clone())),
                    Value::Object(_) | Value::Array(_) => {
                        out.extend(iter_string_values(child, &path))
                    }
                    _ => {}
                }
            }
        }
        Value::Array(items) => {
            for (index, child) in items.iter().enumerate() {
                let path = format!("{prefix}[{index}]");
                match child {
                    Value::String(text) => out.push((path, text.clone())),
                    Value::Object(_) | Value::Array(_) => {
                        out.extend(iter_string_values(child, &path))
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// Python's `format_token_count`: `12.5K`, `1.2M`, `500`.
pub fn format_token_count(count: u64) -> String {
    // Display rounding of token counts; precision loss is irrelevant.
    #[allow(clippy::cast_precision_loss)]
    let value = count as f64;
    if count >= 1_000_000 {
        format!("{:.1}M", value / 1_000_000.0)
    } else if count >= 1000 {
        format!("{:.1}K", value / 1000.0)
    } else {
        count.to_string()
    }
}

/// The status bar's `_compact_tokens`: the count without a trailing `.0`.
pub fn compact_tokens(count: u64) -> String {
    format_token_count(count).replacen(".0", "", 1)
}

/// Python's `format_duration`: `5s`, `2.3s`, `5m 12s`, `1h 23m 4s`.
pub fn format_duration(seconds: f64) -> String {
    let rounded = (seconds * 10.0).round() / 10.0;
    if rounded < 60.0 {
        if (rounded % 1.0).abs() < f64::EPSILON {
            return format!("{rounded:.0}s");
        }
        return format!("{rounded:.1}s");
    }
    // Whole seconds of a non-negative duration.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let total = rounded as u64;
    let (minutes, secs) = (total / 60, total % 60);
    if minutes < 60 {
        return format!("{minutes}m {secs}s");
    }
    format!("{}h {}m {secs}s", minutes / 60, minutes % 60)
}

/// Python's `str` of a JSON value as `repr` would show it: strings quoted
/// with single quotes, `True`/`False`/`None`.
pub fn py_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => n.to_string(),
        Value::String(s) => crate::paths::py_repr(s),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(py_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", crate::paths::py_repr(k), py_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// Python's `str()` of a JSON value: strings bare, the rest as `repr`.
pub fn py_str(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_repr(other),
    }
}

/// Python's truthiness of a JSON value.
pub fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Number of characters, Python's `len` of a `str`.
pub fn char_len(text: &str) -> usize {
    text.chars().count()
}

/// The first `n` characters.
pub fn take_chars(text: &str, n: usize) -> String {
    text.chars().take(n).collect()
}

/// Terminal cell width of text.
pub fn width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Truncates text to `max` cells with a trailing ellipsis.
pub fn truncate_cells(text: &str, max: usize, ellipsis: &str) -> String {
    if width(text) <= max {
        return text.to_owned();
    }
    let room = max.saturating_sub(width(ellipsis));
    let mut out = String::new();
    let mut used = 0;
    for c in text.chars() {
        let w = c.width().unwrap_or(0);
        if used + w > room {
            break;
        }
        used += w;
        out.push(c);
    }
    if max <= width(ellipsis) {
        return take_chars(text, max);
    }
    out.push_str(ellipsis);
    out
}

/// Wraps a styled line to `width` cells, breaking after spaces where
/// possible and inside words otherwise. Continuation lines start with
/// `indent`.
pub fn wrap_line(
    line: &Line<'static>,
    width: usize,
    indent: &[Span<'static>],
) -> Vec<Line<'static>> {
    let width = width.max(1);
    let indent_width: usize = indent.iter().map(|s| s.width()).sum();
    let mut cells: Vec<(char, Style)> = Vec::new();
    for span in &line.spans {
        let style = line.style.patch(span.style);
        for c in span.content.chars() {
            if c == '\t' {
                for _ in 0..4 {
                    cells.push((' ', style));
                }
            } else if !c.is_control() {
                cells.push((c, style));
            }
        }
    }
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut start = 0;
    let mut first = true;
    while start < cells.len() || first {
        let budget = if first { width } else { width.saturating_sub(indent_width).max(1) };
        let mut used = 0;
        let mut end = start;
        let mut last_space: Option<usize> = None;
        while end < cells.len() {
            let w = cells[end].0.width().unwrap_or(0);
            if used + w > budget {
                break;
            }
            if cells[end].0 == ' ' {
                last_space = Some(end);
            }
            used += w;
            end += 1;
        }
        let mut cut = end;
        let mut skip_space = false;
        if end < cells.len() {
            if cells[end].0 == ' ' {
                skip_space = true;
            } else if let Some(space) = last_space
                && space > start
            {
                cut = space + 1;
            }
        }
        if cut == start && start < cells.len() {
            cut = start + 1;
        }
        let mut spans: Vec<Span<'static>> = if first { Vec::new() } else { indent.to_vec() };
        let mut current = String::new();
        let mut current_style: Option<Style> = None;
        for &(c, style) in &cells[start..cut] {
            if current_style != Some(style) {
                if let Some(s) = current_style
                    && !current.is_empty()
                {
                    spans.push(Span::styled(std::mem::take(&mut current), s));
                }
                current_style = Some(style);
            }
            current.push(c);
        }
        if let Some(s) = current_style
            && !current.is_empty()
        {
            spans.push(Span::styled(current, s));
        }
        out.push(Line::from(spans));
        start = cut + usize::from(skip_space);
        first = false;
    }
    out
}

/// Wraps every line.
pub fn wrap_lines(
    lines: &[Line<'static>],
    width: usize,
    indent: &[Span<'static>],
) -> Vec<Line<'static>> {
    lines.iter().flat_map(|line| wrap_line(line, width, indent)).collect()
}

/// Plain text of a line.
pub fn line_text(line: &Line<'_>) -> String {
    line.spans.iter().map(|s| s.content.as_ref()).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn token_counts_like_python() {
        assert_eq!(format_token_count(500), "500");
        assert_eq!(format_token_count(12_500), "12.5K");
        assert_eq!(compact_tokens(2000), "2K");
        assert_eq!(format_token_count(1_250_000), "1.2M");
    }

    #[test]
    fn durations_like_python() {
        assert_eq!(format_duration(5.0), "5s");
        assert_eq!(format_duration(2.34), "2.3s");
        assert_eq!(format_duration(312.0), "5m 12s");
        assert_eq!(format_duration(4984.0), "1h 23m 4s");
    }

    #[test]
    fn hidden_characters() {
        let text = "ab\u{202E}c\u{200B}";
        assert_eq!(strip_dangerous_unicode(text), "abc");
        let issues = detect_dangerous_unicode(text);
        assert_eq!(
            summarize_issues(&issues),
            "U+202E RIGHT-TO-LEFT OVERRIDE, U+200B ZERO WIDTH SPACE"
        );
    }

    #[test]
    fn wraps_on_spaces() {
        let line = Line::from("hello brave new world");
        let wrapped = wrap_line(&line, 11, &[]);
        let texts: Vec<String> = wrapped.iter().map(line_text).collect();
        assert_eq!(texts, vec!["hello brave", "new world"]);
    }
}
