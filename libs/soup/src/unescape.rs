//! Character references: Python's `html.unescape`, the attribute rules of
//! `html.parser`, and Beautiful Soup's handling of references in text.

use crate::entities::HTML5;
use crate::pystr;

/// The characters of a named reference (`"amp;"`, `"amp"`), as
/// `html.entities.html5[name]`.
pub fn html5_entity(name: &str) -> Option<&'static str> {
    HTML5.binary_search_by(|(key, _)| (*key).cmp(name)).ok().map(|at| HTML5[at].1)
}

/// `EntitySubstitution.HTML_ENTITY_TO_CHARACTER.get(name)`: the HTML5 names
/// without their semicolon.
pub fn bs4_entity(name: &str) -> Option<&'static str> {
    if name.ends_with(';') {
        return None;
    }
    html5_entity(&format!("{name};")).or_else(|| html5_entity(name))
}

/// `html._invalid_charrefs`.
fn invalid_charref(num: i128) -> Option<&'static str> {
    Some(match num {
        0x00 => "\u{fffd}",
        0x0d => "\r",
        0x80 => "\u{20ac}",
        0x81 => "\u{81}",
        0x82 => "\u{201a}",
        0x83 => "\u{0192}",
        0x84 => "\u{201e}",
        0x85 => "\u{2026}",
        0x86 => "\u{2020}",
        0x87 => "\u{2021}",
        0x88 => "\u{02c6}",
        0x89 => "\u{2030}",
        0x8a => "\u{0160}",
        0x8b => "\u{2039}",
        0x8c => "\u{0152}",
        0x8d => "\u{8d}",
        0x8e => "\u{017d}",
        0x8f => "\u{8f}",
        0x90 => "\u{90}",
        0x91 => "\u{2018}",
        0x92 => "\u{2019}",
        0x93 => "\u{201c}",
        0x94 => "\u{201d}",
        0x95 => "\u{2022}",
        0x96 => "\u{2013}",
        0x97 => "\u{2014}",
        0x98 => "\u{02dc}",
        0x99 => "\u{2122}",
        0x9a => "\u{0161}",
        0x9b => "\u{203a}",
        0x9c => "\u{0153}",
        0x9d => "\u{9d}",
        0x9e => "\u{017e}",
        0x9f => "\u{0178}",
        _ => return None,
    })
}

/// A noncharacter: U+FDD0..U+FDEF or the last two code points of a plane.
fn is_noncharacter(num: i128) -> bool {
    (0xfdd0..=0xfdef).contains(&num) || (0..=0x10ffff).contains(&num) && num & 0xfffe == 0xfffe
}

/// `html._invalid_codepoints`.
fn is_invalid_codepoint(num: i128) -> bool {
    matches!(num, 0x1..=0x8 | 0xb | 0xe..=0x1f | 0x7f..=0x9f) || is_noncharacter(num)
}

/// `html._replace_charref` for the text after `&`.
fn replace_charref(s: &str) -> String {
    if let Some(number) = s.strip_prefix('#') {
        let (digits, base) = match number.strip_prefix(['x', 'X']) {
            Some(hex) => (hex, 16),
            None => (number, 10),
        };
        let num = pystr::int(digits.trim_end_matches(';'), base).unwrap_or(i128::MAX);
        if let Some(text) = invalid_charref(num) {
            return text.to_owned();
        }
        if (0xd800..=0xdfff).contains(&num) || num > 0x10ffff {
            return "\u{fffd}".to_owned();
        }
        if is_invalid_codepoint(num) {
            return String::new();
        }
        return u32::try_from(num)
            .ok()
            .and_then(char::from_u32)
            .map(String::from)
            .unwrap_or_default();
    }
    if let Some(text) = html5_entity(s) {
        return text.to_owned();
    }
    // The longest name that matches, as the standard defines it.
    let ends: Vec<usize> = s.char_indices().map(|(at, _)| at).skip(2).collect();
    for &end in ends.iter().rev() {
        if let Some(text) = html5_entity(&s[..end]) {
            return format!("{text}{}", &s[end..]);
        }
    }
    format!("&{s}")
}

/// Length in bytes of a match of `html._charref` (without the `&`) at the
/// start of `s`: `#[0-9]+;?`, `#[xX][0-9a-fA-F]+;?` or
/// `[^\t\n\f <&#;]{1,32};?`.
fn charref_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let semicolon = |at: usize| if bytes.get(at) == Some(&b';') { at + 1 } else { at };
    if bytes.first() == Some(&b'#') {
        let digits = bytes[1..].iter().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            return Some(semicolon(1 + digits));
        }
        if matches!(bytes.get(1), Some(b'x' | b'X')) {
            let digits = bytes[2..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            if digits > 0 {
                return Some(semicolon(2 + digits));
            }
        }
        return None;
    }
    let mut end = 0;
    for (count, (at, c)) in s.char_indices().enumerate() {
        if count == 32 || matches!(c, '\t' | '\n' | '\u{0c}' | ' ' | '<' | '&' | '#' | ';') {
            break;
        }
        end = at + c.len_utf8();
    }
    (end > 0).then(|| semicolon(end))
}

/// Python's `html.unescape`.
pub fn unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        match charref_len(after) {
            Some(len) => {
                out.push_str(&replace_charref(&after[..len]));
                rest = &after[len..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `html.parser._unescape_attrvalue`: numeric references always, named
/// ones only when the name (with or without its `;`) is an HTML5 name and
/// no `=` follows.
pub fn unescape_attribute_value(s: &str) -> String {
    if !s.contains('&') {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        match attr_charref_len(after) {
            Some(len) => {
                let reference = &rest[at..at + 1 + len];
                if reference.starts_with("&#")
                    || (!reference.ends_with('=') && html5_entity(&reference[1..]).is_some())
                {
                    out.push_str(&unescape(reference));
                } else {
                    out.push_str(reference);
                }
                rest = &after[len..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// Length of a match of `html.parser.attr_charref` (without the `&`):
/// `(#[0-9]+|#[xX][0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]*)[;=]?`.
fn attr_charref_len(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let end = if bytes.first() == Some(&b'#') {
        let digits = bytes[1..].iter().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0 {
            1 + digits
        } else if matches!(bytes.get(1), Some(b'x' | b'X')) {
            let digits = bytes[2..].iter().take_while(|b| b.is_ascii_hexdigit()).count();
            if digits == 0 {
                return None;
            }
            2 + digits
        } else {
            return None;
        }
    } else if bytes.first().is_some_and(u8::is_ascii_alphabetic) {
        1 + bytes[1..].iter().take_while(|b| b.is_ascii_alphanumeric()).count()
    } else {
        return None;
    };
    Some(if matches!(bytes.get(end), Some(b';' | b'=')) { end + 1 } else { end })
}

/// Windows-1252 characters Beautiful Soup puts for references to
/// U+0080..U+009F (`UnicodeDammit.WINDOWS_1252_TO_UTF8`).
fn windows_1252(num: i128) -> Option<&'static str> {
    match num {
        0x81 | 0x8d | 0x8f | 0x90 | 0x9d => None,
        _ => invalid_charref(num).filter(|_| (0x80..=0x9f).contains(&num)),
    }
}

/// `UnicodeDammit.numeric_character_reference`: the character and whether
/// it had to be replaced with U+FFFD.
pub fn numeric_character_reference(num: i128) -> (String, bool) {
    let replacement = ("\u{fffd}".to_owned(), true);
    if num == 0 || num > 0x10ffff || (0xd800..=0xdfff).contains(&num) {
        return replacement;
    }
    if (0..=0x10ffff).contains(&num) && is_noncharacter(num) {
        return (to_char(num).unwrap_or_default(), false);
    }
    if let Some(text) = windows_1252(num) {
        return (text.to_owned(), false);
    }
    match to_char(num) {
        Some(text) => (text, false),
        None => replacement,
    }
}

fn to_char(num: i128) -> Option<String> {
    u32::try_from(num).ok().and_then(char::from_u32).map(String::from)
}

/// `BeautifulSoupHTMLParser._dereference_numeric_character_reference`: the
/// character, whether U+FFFD replaced it, and the text after the number
/// that is plain data.
pub fn dereference_numeric(name: &str) -> (String, bool, String) {
    let (digits, base, hex) = match name.strip_prefix(['x', 'X']) {
        Some(rest) => (rest, 16, true),
        None => (name, 10, false),
    };
    let mut extra = String::new();
    let number = match pystr::int(digits, base) {
        Some(number) => Some(number),
        None => {
            // `^([0-9]+)(.*)` or `^([0-9a-f]+)(.*)`; `.` stops at a newline.
            let len = digits
                .bytes()
                .take_while(|b| {
                    if hex { matches!(b, b'0'..=b'9' | b'a'..=b'f') } else { b.is_ascii_digit() }
                })
                .count();
            if len > 0 {
                let rest = &digits[len..];
                extra = rest.split('\n').next().unwrap_or_default().to_owned();
                pystr::int(&digits[..len], base)
            } else {
                None
            }
        }
    };
    match number {
        Some(number) => {
            let (text, replaced) = numeric_character_reference(number);
            (text, replaced, extra)
        }
        None => (String::new(), false, name.to_owned()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unescapes_like_python() {
        assert_eq!(
            unescape("a &amp; b &lt &#65;&#x42; &#128; &#xD800; &#1;"),
            "a & b < AB \u{20ac} \u{fffd} "
        );
        assert_eq!(unescape("&notit; &amp=x &unknown;"), "\u{ac}it; &=x &unknown;");
        assert_eq!(
            unescape_attribute_value("a&amp;b&ampc&amp=1&#65=&notit;"),
            "a&b&ampc&amp=1A=&notit;"
        );
    }

    #[test]
    fn dereferences_like_beautiful_soup() {
        assert_eq!(dereference_numeric("65"), ("A".into(), false, String::new()));
        assert_eq!(dereference_numeric("x41"), ("A".into(), false, String::new()));
        assert_eq!(dereference_numeric("12a; b\nc"), ("\u{0c}".into(), false, "a; b".into()));
        assert_eq!(dereference_numeric("0"), ("\u{fffd}".into(), true, String::new()));
        assert_eq!(dereference_numeric("150"), ("\u{2013}".into(), false, String::new()));
        assert_eq!(dereference_numeric("129"), ("\u{81}".into(), false, String::new()));
        assert_eq!(dereference_numeric("z"), (String::new(), false, "z".into()));
    }

    #[test]
    fn finds_bs4_entities_without_semicolons() {
        assert_eq!(bs4_entity("amp"), Some("&"));
        assert_eq!(bs4_entity("notin"), Some("\u{2209}"));
        assert_eq!(bs4_entity("nope"), None);
    }
}
