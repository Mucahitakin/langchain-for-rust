//! Plain text de-encapsulated from RTF as `RTFDE` 0.1.2.2 does it for
//! `extract_msg` (`DeEncapsulator.deencapsulate` then `.text`).
//!
//! The steps are RTFDE's: `encode_escaped_control_chars`; the grammar's
//! tokens (control words keep their parameter and one trailing space,
//! `\uN` and runs of `\'XX` are tokens of their own); `TextDecoder`
//! (`\uN` replacement characters removed per group with a `\uc` count that
//! starts at one in every group, surrogate pairs merged, hex runs decoded
//! with the codec of the current font from the font table, else CP1252);
//! `HTMLRTF` stripping (the state enters groups and is restored when they
//! end); `StripNonVisibleRTFGroups` (groups whose first control word is
//! `\fonttbl`, `\colortbl` or `\context`, `\*\word` groups and
//! `\*\mhtmltag` groups are dropped, everything else is kept); and
//! `RTFCleaner` (`\par`, `\line` and `\tab` and the quote, bullet and dash
//! words become text only without a parameter, `\~`, `\_` and `\-` become
//! U+00A0, U+00AD and U+2027). `extract_msg` then decodes the bytes as
//! UTF-8.

use std::collections::HashMap;

use langchain_core::{Error, Result};

use super::outlook_message::code_page;

/// A token of RTFDE's grammar, after `TextDecoder`.
#[derive(Debug, Clone)]
enum Node {
    Group(Vec<Node>),
    /// A control word as matched: `\name`, its parameter and the space.
    Word(String),
    /// `\htmlrtf` with its digits: on unless they end with `0`.
    HtmlRtf(bool),
    /// `\*`.
    Star,
    /// `\htmltagN`.
    HtmlTag,
    /// `\mhtmltagN`.
    MHtmlTag,
    /// A control symbol's visible bytes (`\~`, `\_`, `\-`, `\|`, `\:`).
    Symbol(&'static str),
    /// One character of text (a raw byte).
    Char(u8),
    /// A space (`SPACE_SAVE`).
    Space,
    /// `\uN` (the text of N).
    Unicode(String),
    /// A run of `\'XX`.
    Hex(Vec<u8>),
    /// Decoded text (UTF-8).
    Text(String),
}

fn malformed(what: &str) -> Error {
    Error::Parse(format!("Malformed encapsulated RTF discovered: {what}"))
}

/// The tokens of `rtf` (after `encode_escaped_control_chars`) as a tree.
fn parse(rtf: &[u8]) -> Result<Vec<Node>> {
    let mut stack: Vec<Vec<Node>> = vec![Vec::new()];
    let mut i = 0;
    let push = |stack: &mut Vec<Vec<Node>>, node: Node| {
        if let Some(top) = stack.last_mut() {
            top.push(node);
        }
    };
    while i < rtf.len() {
        let c = rtf[i];
        match c {
            b'{' => {
                stack.push(Vec::new());
                i += 1;
            }
            b'}' => {
                let group = stack.pop().unwrap_or_default();
                if stack.is_empty() {
                    return Err(malformed("unbalanced group"));
                }
                push(&mut stack, Node::Group(group));
                i += 1;
            }
            b'\n' => i += 1,
            b'\r' if rtf.get(i + 1) == Some(&b'\n') => i += 2,
            b' ' => {
                push(&mut stack, Node::Space);
                i += 1;
            }
            b'\\' => {
                let next = rtf.get(i + 1).copied().unwrap_or(b' ');
                if next == b'\'' {
                    let mut bytes = Vec::new();
                    while rtf.get(i) == Some(&b'\\') && rtf.get(i + 1) == Some(&b'\'') {
                        let byte = rtf
                            .get(i + 2..i + 4)
                            .and_then(|h| std::str::from_utf8(h).ok())
                            .and_then(|h| u8::from_str_radix(h, 16).ok())
                            .ok_or_else(|| malformed("bad hex escape"))?;
                        bytes.push(byte);
                        i += 4;
                    }
                    push(&mut stack, Node::Hex(bytes));
                } else if next == b'u'
                    && rtf.get(i + 2).is_some_and(|b| *b == b'-' || b.is_ascii_digit())
                {
                    // -- `("\\u" /[-]*[0-9]+/)+`: adjacent escapes are one token --
                    let start = i;
                    let mut count = 0;
                    while rtf.get(i) == Some(&b'\\')
                        && rtf.get(i + 1) == Some(&b'u')
                        && rtf.get(i + 2).is_some_and(|b| *b == b'-' || b.is_ascii_digit())
                    {
                        let mut j = i + 2;
                        while rtf.get(j) == Some(&b'-') {
                            j += 1;
                        }
                        let digits = j;
                        while rtf.get(j).is_some_and(u8::is_ascii_digit) {
                            j += 1;
                        }
                        if j == digits {
                            break;
                        }
                        i = j;
                        count += 1;
                    }
                    if count == 0 {
                        return Err(malformed("bad unicode escape"));
                    }
                    let text = String::from_utf8_lossy(&rtf[start + 2..i]).into_owned();
                    push(&mut stack, Node::Unicode(text));
                } else if next.is_ascii_alphabetic() {
                    let start = i;
                    let mut j = i + 1;
                    while j < rtf.len() && j - i <= 32 && rtf[j].is_ascii_alphabetic() {
                        j += 1;
                    }
                    let name = String::from_utf8_lossy(&rtf[i + 1..j]).into_owned();
                    let html = matches!(name.as_str(), "htmlrtf" | "htmltag" | "mhtmltag");
                    if html {
                        let digits = j;
                        while j < rtf.len() && j - digits < 3 && rtf[j].is_ascii_digit() {
                            j += 1;
                        }
                    } else {
                        if rtf.get(j) == Some(&b'-') {
                            j += 1;
                        }
                        while rtf.get(j).is_some_and(u8::is_ascii_digit) {
                            j += 1;
                        }
                    }
                    if rtf.get(j) == Some(&b' ') {
                        j += 1;
                    }
                    let raw = String::from_utf8_lossy(&rtf[start..j]).into_owned();
                    i = j;
                    let node = match name.as_str() {
                        "htmlrtf" => Node::HtmlRtf(!raw.trim().ends_with('0')),
                        "htmltag" => Node::HtmlTag,
                        "mhtmltag" => Node::MHtmlTag,
                        _ => Node::Word(raw),
                    };
                    push(&mut stack, node);
                } else {
                    let symbol = match next {
                        b'*' => None,
                        b'~' => Some("\u{a0}"),
                        b'_' => Some("\u{ad}"),
                        b'-' => Some("\u{2027}"),
                        b'|' | b':' => Some(""),
                        _ => return Err(malformed("unknown control symbol")),
                    };
                    push(&mut stack, symbol.map_or(Node::Star, Node::Symbol));
                    i += 2;
                }
            }
            _ => {
                push(&mut stack, Node::Char(c));
                i += 1;
            }
        }
    }
    if stack.len() != 1 {
        return Err(malformed("unbalanced group"));
    }
    Ok(stack.pop().unwrap_or_default())
}

/// `is_codeword_with_numeric_arg`: `\{word}N` with N all digits.
fn numeric_arg(raw: &str, word: &str) -> Option<u32> {
    let rest = raw.trim().strip_prefix('\\')?.strip_prefix(word)?;
    if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    rest.parse().ok()
}

/// `get_codepage_num_from_fcharset`.
fn fcharset_codepage(n: u32) -> Option<u32> {
    Some(match n {
        0 => 1252,
        128 => 932,
        129 => 949,
        134 => 936,
        136 => 950,
        161 => 1253,
        162 => 1254,
        177 => 1255,
        178 => 1256,
        186 => 1257,
        204 => 1251,
        222 => 874,
        238 => 1250,
        _ => return None,
    })
}

/// `check_codepage_num`.
const ALLOWED_CODEPAGES: &[u32] = &[
    37, 437, 500, 708, 709, 710, 720, 737, 775, 850, 852, 855, 857, 858, 860, 861, 862, 863, 864,
    865, 866, 869, 870, 874, 875, 932, 936, 949, 950, 1026, 1047, 1140, 1141, 1142, 1143, 1144,
    1145, 1146, 1147, 1148, 1149, 1200, 1201, 1250, 1251, 1252, 1253, 1254, 1255, 1256, 1257, 1258,
    1361, 10000, 10001, 10002, 10003, 10004, 10005, 10006, 10007, 10008, 10010, 10017, 10021,
    10029, 10079, 10081, 10082, 12000, 12001, 20000, 20001, 20002, 20003, 20004, 20005, 20105,
    20106, 20107, 20108, 20127, 20261, 20269, 20273, 20277, 20278, 20280, 20284, 20285, 20290,
    20297, 20420, 20423, 20424, 20833, 20838, 20866, 20871, 20880, 20905, 20924, 20932, 20936,
    20949, 21025, 21027, 21866, 28591, 28592, 28593, 28594, 28595, 28596, 28597, 28598, 28599,
    28603, 28605, 29001, 38598, 50220, 50221, 50222, 50225, 50227, 50229, 50930, 50931, 50933,
    50935, 50936, 50937, 50939, 51932, 51936, 51949, 51950, 52936, 54936, 57002, 57003, 57004,
    57005, 57006, 57007, 57008, 57009, 57010, 57011, 65000, 65001,
];

/// `parse_font_tree`: font word as matched (with any trailing space) to
/// its code page.
fn font_table(doc: &[Node]) -> Result<HashMap<String, Option<u32>>> {
    let table = doc
        .iter()
        .take(20)
        .find_map(|n| match n {
            Node::Group(children) => match children.first() {
                Some(Node::Word(w)) if w.trim() == "\\fonttbl" => Some(children),
                _ => None,
            },
            _ => None,
        })
        .ok_or_else(|| Error::Parse("No font table found in tree".into()))?;
    let mut fonts = HashMap::new();
    for entry in table {
        let Node::Group(children) = entry else { continue };
        let (mut fnum, mut fcharset, mut cpg) = (None, None, None);
        for child in children {
            let Node::Word(w) = child else { continue };
            if numeric_arg(w, "f").is_some() {
                fnum = Some(w.clone());
            } else if let Some(n) = numeric_arg(w, "fcharset") {
                fcharset = fcharset_codepage(n);
            } else if let Some(n) = numeric_arg(w, "cpg") {
                cpg = Some(n);
            }
        }
        if let Some(fnum) = fnum {
            let page = fcharset
                .filter(|p| ALLOWED_CODEPAGES.contains(p))
                .or(cpg.filter(|p| ALLOWED_CODEPAGES.contains(p)));
            fonts.insert(fnum, page);
        }
    }
    Ok(fonts)
}

/// `bytes.decode(codec)`, strict.
fn decode_hex(bytes: &[u8], page: Option<u32>) -> Result<String> {
    let page = page.unwrap_or(1252);
    let bad = || Error::Parse(format!("RTF text is not valid in code page {page}"));
    // -- Python's cp1252 leaves these five bytes undefined --
    if page == 1252 && bytes.iter().any(|b| matches!(b, 0x81 | 0x8D | 0x8F | 0x90 | 0x9D)) {
        return Err(bad());
    }
    let encoding =
        code_page(page).ok_or_else(|| Error::Parse(format!("unknown encoding: cp{page}")))?;
    encoding
        .decode_without_bom_handling_and_without_replacement(bytes)
        .map(std::borrow::Cow::into_owned)
        .ok_or_else(bad)
}

/// The N of a `\uN` escape, an error where `chr(65536 + N)` raises.
fn unicode_value(text: &str) -> Result<i64> {
    let bad = || Error::Parse(format!("`\\u{text}` is not a valid escaped unicode character."));
    let digits = text.strip_prefix('-').unwrap_or(text);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return Err(bad());
    }
    let n: i64 = text.parse().map_err(|_| bad())?;
    if !(-65536..=0x10_FFFF - 65536).contains(&n) {
        return Err(bad());
    }
    Ok(n)
}

fn in_range(n: i64, lo: i64, hi: i64) -> bool {
    (lo..=hi).contains(&(65536 + n)) || (lo..=hi).contains(&n)
}

/// `TextDecoder.iterate_on_children` over one group's children.
fn decode(
    children: Vec<Node>,
    fonts: &HashMap<String, Option<u32>>,
    font_stack: &mut Vec<Option<String>>,
) -> Result<Vec<Node>> {
    // -- `remove_unicode_replacements`: the count restarts at one --
    let mut byte_count = 1usize;
    let mut pending = 0usize;
    let mut kept = Vec::with_capacity(children.len());
    for child in children {
        if pending > 0 {
            match &child {
                Node::Space => continue,
                Node::Char(c) if !c.is_ascii_whitespace() && *c != 0x0B => {
                    pending -= 1;
                    continue;
                }
                Node::Hex(bytes) => {
                    let removed = bytes.len().min(pending);
                    pending -= removed;
                    if removed == bytes.len() {
                        continue;
                    }
                    kept.push(Node::Hex(bytes[removed..].to_vec()));
                    continue;
                }
                _ => {}
            }
        }
        match &child {
            Node::Word(w) if w.starts_with("\\uc") => {
                byte_count = w[3..].trim().parse().map_err(|_| malformed("bad \\uc"))?;
            }
            Node::Unicode(_) => pending += byte_count,
            _ => {}
        }
        kept.push(child);
    }
    // -- `merge_surrogate_chars` --
    let mut merged: Vec<Node> = Vec::with_capacity(kept.len());
    let mut high: Option<(usize, i64)> = None;
    for child in kept {
        if let Node::Unicode(text) = &child {
            let n = unicode_value(text)?;
            if in_range(n, 0xD800, 0xDBFF) {
                high = Some((merged.len(), n));
            } else if let Some((at, h)) = high.take() {
                if !in_range(n, 0xDC00, 0xDFFF) {
                    return Err(Error::Parse(
                        "Standalone high-surrogate found. High surrogate followed by a illegal low-surrogate character.".into(),
                    ));
                }
                let h = if (0xD800..=0xDBFF).contains(&(65536 + h)) { 65536 + h } else { h };
                let l = if (0xDC00..=0xDFFF).contains(&(65536 + n)) { 65536 + n } else { n };
                let scalar = (h - 0xD800) * 0x400 + (l - 0xDC00) + 0x10000;
                let ch = u32::try_from(scalar)
                    .ok()
                    .and_then(char::from_u32)
                    .ok_or_else(|| malformed("bad surrogate pair"))?;
                merged[at] = Node::Text(ch.to_string());
                merged.push(Node::Text(String::new()));
                continue;
            }
        }
        merged.push(child);
    }
    let mut out = Vec::with_capacity(merged.len());
    let mut set_fonts = 0;
    for child in merged {
        match child {
            Node::Word(w) if numeric_arg(&w, "f").is_some() => {
                font_stack.push(Some(w.trim().to_owned()));
                set_fonts += 1;
            }
            Node::Unicode(text) => {
                let n = unicode_value(&text)?;
                let code = if n < 0 { 65536 + n } else { n };
                let ch = u32::try_from(code).ok().and_then(char::from_u32).ok_or_else(|| {
                    Error::Parse(format!("RTF unicode escape `\\u{text}` is a lone surrogate"))
                })?;
                out.push(Node::Text(ch.to_string()));
            }
            Node::Hex(bytes) => {
                let font = font_stack.last().cloned().flatten();
                let page = font.as_ref().and_then(|f| fonts.get(f)).ok_or_else(|| {
                    Error::Parse(format!("RTF font {font:?} is not in the font table"))
                })?;
                out.push(Node::Text(decode_hex(&bytes, *page)?));
            }
            Node::Group(children) => out.push(Node::Group(decode(children, fonts, font_stack)?)),
            other => out.push(other),
        }
    }
    for _ in 0..set_fonts {
        font_stack.pop();
    }
    Ok(out)
}

/// `get_stripped_HTMLRTF_values` + `DeleteTokensFromTree`.
fn strip_htmlrtf(children: Vec<Node>, state: bool) -> Vec<Node> {
    let mut on = state;
    let mut out = Vec::new();
    for child in children {
        match child {
            Node::Group(inner) => out.push(Node::Group(strip_htmlrtf(inner, on))),
            Node::HtmlRtf(toggle) => on = toggle,
            other if !on => out.push(other),
            _ => {}
        }
    }
    out
}

/// `StripNonVisibleRTFGroups` then `RTFCleaner`, appending the bytes.
fn clean(children: &[Node], out: &mut Vec<u8>) {
    for child in children {
        match child {
            Node::Group(inner) if visible(inner) => clean(inner, out),
            Node::Group(_) | Node::Star | Node::HtmlTag | Node::MHtmlTag | Node::HtmlRtf(_) => {}
            Node::Word(w) => {
                let text = match w.trim() {
                    "\\par" | "\\line" => "\n",
                    "\\tab" => "\t",
                    "\\lquote" => "\u{2018}",
                    "\\rquote" => "\u{2019}",
                    "\\ldblquote" => "\u{201C}",
                    "\\rdblquote" => "\u{201D}",
                    "\\bullet" => "\u{2022}",
                    "\\endash" => "\u{2013}",
                    "\\emdash" => "\u{2014}",
                    _ => "",
                };
                out.extend_from_slice(text.as_bytes());
            }
            Node::Symbol(s) => out.extend_from_slice(s.as_bytes()),
            Node::Char(c) => out.push(*c),
            Node::Space => out.push(b' '),
            Node::Text(t) => out.extend_from_slice(t.as_bytes()),
            Node::Unicode(_) | Node::Hex(_) => {}
        }
    }
}

/// Whether `StripNonVisibleRTFGroups.group` keeps a group.
fn visible(children: &[Node]) -> bool {
    match children.first() {
        None => return false,
        Some(Node::Star) => match children.get(1) {
            Some(Node::HtmlTag) => return true,
            Some(Node::MHtmlTag | Node::Word(_)) => return false,
            _ => {}
        },
        _ => {}
    }
    let first_word = children.iter().find_map(|c| match c {
        Node::Word(w) => Some(w.trim()),
        _ => None,
    });
    !matches!(first_word, Some("\\context" | "\\colortbl" | "\\fonttbl"))
}

/// The plain text RTFDE de-encapsulates from RTF that encapsulates text
/// (`\fromtext`); `None` when it encapsulates HTML or nothing.
pub(crate) fn deencapsulate_text(rtf: &[u8]) -> Result<Option<String>> {
    let escaped = escape_controls(rtf);
    let tree = parse(&escaped)?;
    let Some(Node::Group(doc)) = tree.into_iter().find(|n| matches!(n, Node::Group(_))) else {
        return Err(malformed("no document group"));
    };
    // -- `TextDecoder.set_font_info` runs before the header is validated --
    let fonts = font_table(&doc)?;
    // -- `validate_FROM_in_doc_header`: the first ten tokens --
    let mut content_type = None;
    for node in doc.iter().take(10) {
        let words: Vec<&str> = match node {
            Node::Word(w) => vec![w.trim()],
            Node::Group(inner) => inner
                .iter()
                .filter_map(|n| if let Node::Word(w) = n { Some(w.trim()) } else { None })
                .collect(),
            _ => Vec::new(),
        };
        if let Some(found) = words.into_iter().find(|w| matches!(*w, "\\fromhtml1" | "\\fromtext"))
        {
            content_type = Some(found);
            break;
        }
    }
    match content_type {
        Some("\\fromtext") => {}
        Some(_) => return Ok(None),
        None => return Ok(None),
    }
    // -- `validate_charset` over the header words before the first group --
    let header = doc.iter().take(20).take_while(|n| !matches!(n, Node::Group(_)));
    let charset = header
        .filter_map(|n| if let Node::Word(w) = n { Some(w.as_str()) } else { None })
        .any(|w| matches!(w, "\\ansi" | "\\mac" | "\\pc" | "\\pca"));
    if !charset {
        return Err(Error::Parse("RTF stream does not include charset control word.".into()));
    }
    let default = doc.iter().find_map(|n| match n {
        Node::Word(w) => numeric_arg(w, "deff").map(|_| format!("\\f{}", &w[5..])),
        _ => None,
    });
    let mut font_stack = vec![default];
    let doc = decode(doc, &fonts, &mut font_stack)?;
    let doc = strip_htmlrtf(doc, false);
    let mut bytes = Vec::new();
    clean(&doc, &mut bytes);
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|e| Error::Parse(format!("RTF body is not UTF-8: {e}")))
}

/// `encode_escaped_control_chars`.
fn escape_controls(rtf: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rtf.len());
    let mut i = 0;
    while i < rtf.len() {
        if rtf[i] == b'\\' && i + 1 < rtf.len() {
            let replacement: Option<&[u8]> = match rtf[i + 1] {
                b'\\' => Some(b"\\'5c"),
                b'{' => Some(b"\\'7b"),
                b'}' => Some(b"\\'7d"),
                _ => None,
            };
            if let Some(r) = replacement {
                out.extend_from_slice(r);
                i += 2;
                continue;
            }
        }
        out.push(rtf[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    const HEAD: &str = "{\\rtf1\\ansi\\ansicpg1252\\fromtext \\deff0{\\fonttbl{\\f0\\fswiss Arial;}{\\f1\\fnil\\fcharset204 X;}}";

    fn text(body: &str) -> String {
        deencapsulate_text(format!("{HEAD}{body}}}").as_bytes()).unwrap().unwrap()
    }

    #[test]
    fn control_words_without_parameters() {
        assert_eq!(text("a\\par b\\par0 c\\line d\\tab e\\pard f"), "a\nbc\nd\tef");
        assert_eq!(
            text("\\lquote x\\rquote \\emdash \\bullet"),
            "\u{2018}x\u{2019}\u{2014}\u{2022}"
        );
        assert_eq!(text("a\\~b\\-c\\_d"), "a\u{a0}b\u{2027}c\u{ad}d");
    }

    #[test]
    fn groups_unicode_and_hex() {
        assert_eq!(
            text("{\\colortbl;\\red0;}{\\*\\generator Riched;}{\\info {\\author me}}x"),
            "mex"
        );
        assert_eq!(text("caf\\'e9 \\u8364?\\tab x\\{y\\}\\\\"), "caf\u{e9} \u{20ac}\tx{y}\\");
        assert_eq!(text("{\\uc2\\u8364 ab}c\\u8364 dz"), "\u{20ac}c\u{20ac}z");
        assert_eq!(text("{\\f1 \\'c4\\'e0}"), "\u{414}\u{430}");
        assert_eq!(text("\\u-10179?\\u-8704?"), "\u{1F600}");
        assert!(deencapsulate_text(format!("{HEAD}\\u55357\\u56832}}").as_bytes()).is_err());
        assert!(deencapsulate_text(format!("{HEAD}\\'81}}").as_bytes()).is_err());
    }

    #[test]
    fn htmlrtf_and_headers() {
        assert_eq!(text("\\htmlrtf {hidden}\\htmlrtf0 shown"), "shown");
        assert_eq!(text("{\\*\\htmltag84 <b>}x{\\*\\mhtmltag1 y}"), "<b>x");
        let fonts = "{\\fonttbl{\\f0 A;}}";
        let html = format!("{{\\rtf1\\ansi\\fromhtml1 {fonts}x}}");
        assert!(deencapsulate_text(html.as_bytes()).unwrap().is_none());
        let plain = format!("{{\\rtf1\\ansi {fonts}plain}}");
        assert!(deencapsulate_text(plain.as_bytes()).unwrap().is_none());
        assert!(deencapsulate_text(b"{\\rtf1\\ansi\\fromtext x}").is_err());
        assert!(deencapsulate_text(b"{\\rtf1\\fromtext {\\fonttbl{\\f0 A;}}x}").is_err());
    }
}
