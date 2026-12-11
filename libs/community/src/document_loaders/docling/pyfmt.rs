//! The Python string and number semantics the Markdown export relies on:
//! `str.isspace`/`strip`/`splitlines`, `textwrap.indent`, `str.capitalize`,
//! `repr()` of strings, floats and JSON-like values, the
//! string forms `int()` and `float()` accept, and `html.escape`.

use serde_json::Value;

/// `str.isspace()` for one character.
pub(crate) fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_space)
}

/// `str.lstrip()`.
pub(crate) fn lstrip(s: &str) -> &str {
    s.trim_start_matches(is_space)
}

/// `str.rstrip()`.
pub(crate) fn rstrip(s: &str) -> &str {
    s.trim_end_matches(is_space)
}

/// Whether `c` ends a line for `str.splitlines()`.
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
    let mut out = Vec::new();
    let mut start = 0;
    let mut iter = s.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        if !is_line_break(c) {
            continue;
        }
        let mut end = i + c.len_utf8();
        if c == '\r' && matches!(iter.peek(), Some((_, '\n'))) {
            iter.next();
            end += 1;
        }
        out.push(if keepends { &s[start..end] } else { &s[start..i] });
        start = end;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// `textwrap.indent(text, prefix)`: the prefix goes before every line that
/// is not whitespace only.
pub(crate) fn indent(text: &str, prefix: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in splitlines(text, true) {
        if !strip(line).is_empty() {
            out.push_str(prefix);
        }
        out.push_str(line);
    }
    out
}

/// `str.capitalize()`.
pub(crate) fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars.flat_map(char::to_lowercase)).collect(),
        None => String::new(),
    }
}

/// `str.isalnum()` for one character.
pub(crate) fn is_alnum(c: char) -> bool {
    c.is_alphanumeric()
}

/// `html.escape(s, quote=False)`.
pub(crate) fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// Whether `repr()` writes `c` as it is (`str.isprintable()`).
fn is_printable(c: char) -> bool {
    let cp = u32::from(c);
    if c == ' ' {
        return true;
    }
    if c.is_control() {
        return false;
    }
    // separators (Zs other than the space, Zl, Zp)
    if matches!(cp, 0xa0 | 0x1680 | 0x2000..=0x200a | 0x2028 | 0x2029 | 0x202f | 0x205f | 0x3000) {
        return false;
    }
    // format characters (Cf), surrogates and private use (Co)
    !matches!(
        cp,
        0xad | 0x600..=0x605
            | 0x61c
            | 0x6dd
            | 0x70f
            | 0x890..=0x891
            | 0x8e2
            | 0x180e
            | 0x200b..=0x200f
            | 0x202a..=0x202e
            | 0x2060..=0x2064
            | 0x2066..=0x206f
            | 0xe000..=0xf8ff
            | 0xfeff
            | 0xfff9..=0xfffb
            | 0x110bd
            | 0x110cd
            | 0x1bca0..=0x1bca3
            | 0x1d173..=0x1d17a
            | 0xe0001
            | 0xe0020..=0xe007f
            | 0xf0000..
    )
}

/// `repr(s)` of a `str`.
pub(crate) fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if is_printable(c) => out.push(c),
            c => {
                let cp = u32::from(c);
                if cp <= 0xff {
                    out.push_str(&format!("\\x{cp:02x}"));
                } else if cp <= 0xffff {
                    out.push_str(&format!("\\u{cp:04x}"));
                } else {
                    out.push_str(&format!("\\U{cp:08x}"));
                }
            }
        }
    }
    out.push(quote);
    out
}

/// `repr(f)` of a `float`.
pub(crate) fn repr_float(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // shortest round-trip digits, as Python's repr uses
    let sci = format!("{:e}", f.abs());
    let (mantissa, exp) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if f < 0.0 { "-" } else { "" };
    if (-4..16).contains(&exp) {
        let body = if exp >= 0 {
            let int_len = usize::try_from(exp).unwrap_or(0) + 1;
            if digits.len() <= int_len {
                format!("{digits}{}.0", "0".repeat(int_len - digits.len()))
            } else {
                format!("{}.{}", &digits[..int_len], &digits[int_len..])
            }
        } else {
            let zeros = usize::try_from(-exp - 1).unwrap_or(0);
            format!("0.{}{digits}", "0".repeat(zeros))
        };
        format!("{sign}{body}")
    } else {
        let mant =
            if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        let esign = if exp < 0 { '-' } else { '+' };
        format!("{sign}{mant}e{esign}{:02}", exp.abs())
    }
}

/// `repr()` of the Python value pydantic keeps for a JSON value (an
/// `extra` field: `dict`, `list`, `str`, `int`, `float`, `bool`, `None`).
pub(crate) fn repr_json(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) => repr_number(n),
        Value::String(s) => repr_str(s),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(repr_json).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", repr_str(k), repr_json(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `repr()` of a JSON number as Python reads it (`int` or `float`).
pub(crate) fn repr_number(n: &serde_json::Number) -> String {
    if n.is_f64() { repr_float(n.as_f64().unwrap_or(0.0)) } else { n.to_string() }
}

/// `str()` of the Python value of a JSON value.
pub(crate) fn str_json(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => repr_json(other),
    }
}

/// Whether a JSON value is falsy in Python.
pub(crate) fn json_falsy(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Bool(b) => !b,
        Value::Number(n) => n.as_f64() == Some(0.0),
        Value::String(s) => s.is_empty(),
        Value::Array(a) => a.is_empty(),
        Value::Object(o) => o.is_empty(),
    }
}

/// The zero of each Unicode decimal-digit (`Nd`) run Python accepts in
/// numbers, besides ASCII.
const DIGIT_ZEROS: &[u32] = &[
    0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66, 0xde6,
    0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90, 0x1b50,
    0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x11066, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6,
];

/// The ASCII digit of a decimal digit (`Nd`), if `c` is one.
fn decimal_digit(c: char) -> Option<char> {
    if c.is_ascii_digit() {
        return Some(c);
    }
    let cp = u32::from(c);
    DIGIT_ZEROS
        .iter()
        .find(|zero| (**zero..**zero + 10).contains(&cp))
        .and_then(|zero| char::from_digit(cp - zero, 10))
}

/// Whether `c` is a decimal digit (`Nd`, as `\d` matches it).
pub(crate) fn is_decimal_digit(c: char) -> bool {
    decimal_digit(c).is_some()
}

/// Reads a run of digits with single underscores between them from
/// `chars[*pos..]` into `out`; false when there is none or an underscore
/// is misplaced.
fn digit_run(chars: &[char], pos: &mut usize, out: &mut String) -> bool {
    let start = *pos;
    loop {
        match chars.get(*pos).copied().and_then(decimal_digit) {
            Some(d) => {
                out.push(d);
                *pos += 1;
            }
            None => return false,
        }
        if chars.get(*pos) == Some(&'_')
            && chars.get(*pos + 1).copied().and_then(decimal_digit).is_some()
        {
            *pos += 1;
        } else if chars.get(*pos).copied().and_then(decimal_digit).is_none() {
            return *pos > start;
        }
    }
}

/// Whether `int(s)` accepts `s`.
pub(crate) fn int_parses(s: &str) -> bool {
    let chars: Vec<char> = strip(s).chars().collect();
    let mut pos = usize::from(matches!(chars.first(), Some('+' | '-')));
    let mut digits = String::new();
    digit_run(&chars, &mut pos, &mut digits) && pos == chars.len()
}

/// The value `float(s)` reads from `s`, if it accepts `s`.
pub(crate) fn float_parse(s: &str) -> Option<f64> {
    let chars: Vec<char> = strip(s).chars().collect();
    let mut pos = 0;
    let mut ascii = String::new();
    if let Some(c @ ('+' | '-')) = chars.first() {
        ascii.push(*c);
        pos = 1;
    }
    let rest: String = chars[pos..].iter().collect::<String>().to_ascii_lowercase();
    match rest.as_str() {
        "inf" | "infinity" => {
            return Some(if ascii == "-" { f64::NEG_INFINITY } else { f64::INFINITY });
        }
        "nan" => return Some(f64::NAN),
        _ => {}
    }
    let mut any_digits = false;
    if chars.get(pos).copied().and_then(decimal_digit).is_some() {
        if !digit_run(&chars, &mut pos, &mut ascii) {
            return None;
        }
        any_digits = true;
    }
    if chars.get(pos) == Some(&'.') {
        ascii.push('.');
        pos += 1;
        if chars.get(pos).copied().and_then(decimal_digit).is_some() {
            if !digit_run(&chars, &mut pos, &mut ascii) {
                return None;
            }
            any_digits = true;
        }
    }
    if !any_digits {
        return None;
    }
    if let Some('e' | 'E') = chars.get(pos) {
        ascii.push('e');
        pos += 1;
        if let Some(c @ ('+' | '-')) = chars.get(pos) {
            ascii.push(*c);
            pos += 1;
        }
        if !digit_run(&chars, &mut pos, &mut ascii) {
            return None;
        }
    }
    if pos != chars.len() {
        return None;
    }
    ascii.parse::<f64>().ok()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use serde_json::json;

    #[test]
    fn float_repr_matches_python() {
        assert_eq!(repr_float(1.0), "1.0");
        assert_eq!(repr_float(0.95), "0.95");
        assert_eq!(repr_float(1e16), "1e+16");
        assert_eq!(repr_float(1.5e-5), "1.5e-05");
        assert_eq!(repr_float(0.0001), "0.0001");
        assert_eq!(repr_float(123456.5), "123456.5");
        assert_eq!(repr_float(-2.5e20), "-2.5e+20");
    }

    #[test]
    fn json_repr_matches_python() {
        assert_eq!(
            repr_json(&json!({"a": [1, 2.0, true, null], "b": "it's"})),
            "{'a': [1, 2.0, True, None], 'b': \"it's\"}"
        );
        assert_eq!(repr_str("a\nb\u{1}"), "'a\\nb\\x01'");
    }

    #[test]
    fn number_parsing_matches_python() {
        assert!(int_parses(" 1_000 "));
        assert!(!int_parses("1__0"));
        assert!(!int_parses("1.0"));
        assert!(int_parses("٣"));
        assert_eq!(float_parse("1e3"), Some(1000.0));
        assert_eq!(float_parse(".5"), Some(0.5));
        assert_eq!(float_parse("5."), Some(5.0));
        assert!(float_parse("1_.5").is_none());
        assert!(float_parse("e5").is_none());
        assert!(float_parse("Infinity").unwrap().is_infinite());
    }

    #[test]
    fn strings_match_python() {
        assert_eq!(splitlines("a\r\nb\rc\n", true), vec!["a\r\n", "b\r", "c\n"]);
        assert_eq!(indent("a\n\nb", "  "), "  a\n\n  b");
        assert_eq!(capitalize("bAR chart"), "Bar chart");
    }
}
