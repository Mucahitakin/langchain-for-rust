//! `json.loads` and `json.dumps(indent=2, sort_keys=True)` as Python has
//! them, and the JSON and NDJSON partitioners.

use std::collections::BTreeMap;

use langchain_core::utils::python::repr_float;
use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::super::unstructured_elements::{Element, is_py_space, py_strip};

/// A JSON value as Python holds it: integers of any size, and strings that
/// may hold lone surrogates.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
    Null,
    Bool(bool),
    Int(String),
    Float(f64),
    Str(Vec<u32>),
    List(Vec<Json>),
    Dict(BTreeMap<Vec<u32>, Json>),
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
    /// Whether `NaN`, `Infinity` and `-Infinity` are values.
    constants: bool,
}

/// The nesting that raises `RecursionError`, which callers treat as invalid
/// JSON too.
const MAX_DEPTH: usize = 900;

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn word(&mut self, word: &str, value: Json) -> Option<Json> {
        let rest = self.text.get(self.at..)?;
        rest.starts_with(word.as_bytes()).then(|| {
            self.at += word.len();
            value
        })
    }

    fn digits(&mut self) -> usize {
        let start = self.at;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.at += 1;
        }
        self.at - start
    }

    /// `(-?(?:0|[1-9]\d*))(\.\d+)?([eE][-+]?\d+)?`
    fn number(&mut self) -> Option<Json> {
        let start = self.at;
        if self.peek() == Some(b'-') {
            self.at += 1;
        }
        if self.peek() == Some(b'0') {
            self.at += 1;
        } else if self.digits() == 0 {
            return None;
        }
        let mut end = self.at;
        let integer_end = end;
        if self.peek() == Some(b'.') {
            self.at += 1;
            if self.digits() > 0 {
                end = self.at;
            }
            self.at = end;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if self.digits() > 0 {
                end = self.at;
            }
            self.at = end;
        }
        let text = std::str::from_utf8(self.text.get(start..end)?).ok()?;
        if end == integer_end {
            let text = if text == "-0" { "0" } else { text };
            Some(Json::Int(text.to_owned()))
        } else {
            text.parse().ok().map(Json::Float)
        }
    }

    fn hex4(&mut self) -> Option<u32> {
        let digits = self.text.get(self.at..self.at + 4)?;
        if !digits.iter().all(u8::is_ascii_hexdigit) {
            return None;
        }
        self.at += 4;
        u32::from_str_radix(std::str::from_utf8(digits).ok()?, 16).ok()
    }

    fn string(&mut self) -> Option<Vec<u32>> {
        self.at += 1;
        let mut out = Vec::new();
        loop {
            let start = self.at;
            while self.peek().is_some_and(|b| b != b'"' && b != b'\\' && b >= 0x20) {
                self.at += 1;
            }
            out.extend(
                std::str::from_utf8(self.text.get(start..self.at)?).ok()?.chars().map(u32::from),
            );
            match self.peek()? {
                b'"' => {
                    self.at += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.at += 1;
                    let escape = self.peek()?;
                    self.at += 1;
                    out.push(match escape {
                        b'"' | b'\\' | b'/' => u32::from(escape),
                        b'b' => 8,
                        b'f' => 12,
                        b'n' => 10,
                        b'r' => 13,
                        b't' => 9,
                        b'u' => {
                            let high = self.hex4()?;
                            let mut code = high;
                            if (0xd800..0xdc00).contains(&high)
                                && self.text.get(self.at..self.at + 2) == Some(b"\\u")
                            {
                                let back = self.at;
                                self.at += 2;
                                match self.hex4() {
                                    Some(low) if (0xdc00..0xe000).contains(&low) => {
                                        code = 0x10000 + ((high - 0xd800) << 10) + (low - 0xdc00);
                                    }
                                    _ => self.at = back,
                                }
                            }
                            code
                        }
                        _ => return None,
                    });
                }
                _ => return None,
            }
        }
    }

    fn value(&mut self, depth: usize) -> Option<Json> {
        if depth > MAX_DEPTH {
            return None;
        }
        if self.constants {
            let rest = self.text.get(self.at..)?;
            for (word, value) in
                [("NaN", f64::NAN), ("Infinity", f64::INFINITY), ("-Infinity", f64::NEG_INFINITY)]
            {
                if rest.starts_with(word.as_bytes()) {
                    self.at += word.len();
                    return Some(Json::Float(value));
                }
            }
        }
        match self.peek()? {
            b'"' => self.string().map(Json::Str),
            b'{' => {
                self.at += 1;
                let mut dict = BTreeMap::new();
                self.space();
                if self.peek()? == b'}' {
                    self.at += 1;
                    return Some(Json::Dict(dict));
                }
                loop {
                    if self.peek()? != b'"' {
                        return None;
                    }
                    let key = self.string()?;
                    self.space();
                    if self.peek()? != b':' {
                        return None;
                    }
                    self.at += 1;
                    self.space();
                    let value = self.value(depth + 1)?;
                    dict.insert(key, value);
                    self.space();
                    let next = self.peek()?;
                    self.at += 1;
                    match next {
                        b'}' => return Some(Json::Dict(dict)),
                        b',' => self.space(),
                        _ => return None,
                    }
                }
            }
            b'[' => {
                self.at += 1;
                let mut list = Vec::new();
                self.space();
                if self.peek()? == b']' {
                    self.at += 1;
                    return Some(Json::List(list));
                }
                loop {
                    list.push(self.value(depth + 1)?);
                    self.space();
                    let next = self.peek()?;
                    self.at += 1;
                    match next {
                        b']' => return Some(Json::List(list)),
                        b',' => self.space(),
                        _ => return None,
                    }
                }
            }
            b'n' => self.word("null", Json::Null),
            b't' => self.word("true", Json::Bool(true)),
            b'f' => self.word("false", Json::Bool(false)),
            _ => self.number(),
        }
    }
}

/// `loads_strict_json`: `json.loads` without `NaN` and `Infinity`; `None`
/// when it raises.
pub(crate) fn loads(text: &str) -> Option<Json> {
    parse(text, false)
}

/// Whether `json.loads` accepts `text`.
pub(crate) fn is_json(text: &str) -> bool {
    parse(text, true).is_some()
}

fn parse(text: &str, constants: bool) -> Option<Json> {
    let mut parser = Parser { text: text.as_bytes(), at: 0, constants };
    parser.space();
    let value = parser.value(0)?;
    parser.space();
    (parser.at == text.len()).then_some(value)
}

fn dump_string(text: &[u32], out: &mut String) {
    out.push('"');
    for &code in text {
        match code {
            0x22 => out.push_str("\\\""),
            0x5c => out.push_str("\\\\"),
            0x0a => out.push_str("\\n"),
            0x0d => out.push_str("\\r"),
            0x09 => out.push_str("\\t"),
            0x0c => out.push_str("\\f"),
            0x08 => out.push_str("\\b"),
            0x20..=0x7e => out.extend(char::from_u32(code)),
            0x10000.. => {
                let code = code - 0x10000;
                out.push_str(&format!(
                    "\\u{:04x}\\u{:04x}",
                    0xd800 + (code >> 10),
                    0xdc00 + (code & 0x3ff)
                ));
            }
            _ => out.push_str(&format!("\\u{code:04x}")),
        }
    }
    out.push('"');
}

fn dump(value: &Json, indent: usize, out: &mut String) {
    let new_line = |indent: usize, out: &mut String| {
        out.push('\n');
        out.push_str(&"  ".repeat(indent));
    };
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Json::Int(i) => out.push_str(i),
        Json::Float(f) if f.is_infinite() => {
            out.push_str(if *f > 0.0 { "Infinity" } else { "-Infinity" });
        }
        Json::Float(f) => out.push_str(&repr_float(*f)),
        Json::Str(s) => dump_string(s, out),
        Json::List(list) if list.is_empty() => out.push_str("[]"),
        Json::List(list) => {
            out.push('[');
            for (i, item) in list.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                new_line(indent + 1, out);
                dump(item, indent + 1, out);
            }
            new_line(indent, out);
            out.push(']');
        }
        Json::Dict(dict) if dict.is_empty() => out.push_str("{}"),
        Json::Dict(dict) => {
            out.push('{');
            for (i, (key, item)) in dict.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                new_line(indent + 1, out);
                dump_string(key, out);
                out.push_str(": ");
                dump(item, indent + 1, out);
            }
            new_line(indent, out);
            out.push('}');
        }
    }
}

/// `pretty_json_text`
fn pretty(value: &Json) -> String {
    let mut out = String::new();
    dump(value, 0, &mut out);
    out
}

fn string(text: &[u32]) -> String {
    text.iter().map(|c| char::from_u32(*c).unwrap_or('\u{fffd}')).collect()
}

fn to_value(value: &Json) -> Value {
    match value {
        Json::Null => Value::Null,
        Json::Bool(b) => Value::Bool(*b),
        Json::Int(i) => serde_json::from_str(i).unwrap_or(Value::Null),
        Json::Float(f) => langchain_core::utils::python::float_value(*f),
        Json::Str(s) => Value::String(string(s)),
        Json::List(list) => list.iter().map(to_value).collect(),
        Json::Dict(dict) => {
            Value::Object(dict.iter().map(|(k, v)| (string(k), to_value(v))).collect())
        }
    }
}

/// `TYPE_TO_TEXT_ELEMENT_MAP` with the category of the class it gives, and
/// the `TableChunk` and `CheckBox` elements beside it.
fn element_category(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "Title" | "Section-header" | "Headline" | "Subheadline" | "Field-Name" => "Title",
        "UncategorizedText" => "UncategorizedText",
        "CompositeElement" => "CompositeElement",
        "Text" | "NarrativeText" | "Paragraph" | "Abstract" | "Threading" | "Value" | "Link" => {
            "NarrativeText"
        }
        "Form" => "Form",
        "ListItem" | "BulletedText" | "List-item" => "ListItem",
        "Header" | "Page-header" => "Header",
        "Footer" | "Page-footer" | "Footnote" => "Footer",
        "FigureCaption" | "Caption" => "FigureCaption",
        "Image" | "Figure" | "Picture" => "Image",
        "Table" => "Table",
        "Address" => "Address",
        "EmailAddress" => "EmailAddress",
        "Formula" => "Formula",
        "PageBreak" => "PageBreak",
        "CodeSnippet" => "CodeSnippet",
        "PageNumber" => "PageNumber",
        "FormKeysValues" => "FormKeysValues",
        "DocumentData" => "DocumentData",
        "TableChunk" => "TableChunk",
        "CheckBox" => "CheckBox",
        _ => return None,
    })
}

/// `is_element_shaped_dict` and `elements_from_dicts` of one value: its
/// element, or `None` when it is not a serialized element.
fn rehydrate(value: &Json) -> Option<Element> {
    let Json::Dict(dict) = value else { return None };
    let get = |name: &str| dict.get(&name.chars().map(u32::from).collect::<Vec<_>>());
    let metadata = match get("metadata") {
        None | Some(Json::Null) => Map::new(),
        Some(value @ Json::Dict(_)) => match to_value(value) {
            // -- `to_dict()` drops the fields that are `None` --
            Value::Object(map) => map.into_iter().filter(|(_, v)| !v.is_null()).collect(),
            _ => Map::new(),
        },
        Some(_) => return None,
    };
    let Some(Json::Str(kind)) = get("type") else { return None };
    let category = element_category(&string(kind))?;
    let text = if category == "CheckBox" {
        let Some(Json::Bool(_)) = get("checked") else { return None };
        String::new()
    } else {
        let Some(Json::Str(text)) = get("text") else { return None };
        string(text)
    };
    let mut element = Element::new(category, text);
    element.metadata = metadata;
    if let Some(Json::Str(id)) = get("element_id") {
        element.element_id = Some(string(id));
    }
    Some(element)
}

/// `str.splitlines()`
pub(crate) fn split_lines(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = text.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        if !matches!(
            c,
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}'
                ..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        ) {
            continue;
        }
        out.push(&text[start..i]);
        start = i + c.len_utf8();
        if c == '\r' && chars.peek().is_some_and(|(_, next)| *next == '\n') {
            chars.next();
            start += 1;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// The values of the lines of `text` that are not blank, `None` when one is
/// not JSON.
pub(crate) fn line_values(text: &str) -> Option<Vec<Json>> {
    split_lines(text).into_iter().filter(|l| !l.chars().all(is_py_space)).map(loads).collect()
}

/// The elements of `partition_json`, and whether they were serialized
/// elements.
pub(crate) fn partition_json(text: &str) -> Result<(Vec<Element>, bool)> {
    if py_strip(text).is_empty() {
        return Ok((Vec::new(), false));
    }
    let value = loads(text).ok_or_else(|| Error::InvalidInput("Not a valid json".into()))?;
    let plain = |value: &Json| Element::new("UncategorizedText", pretty(value));
    Ok(match &value {
        Json::List(list) if list.is_empty() => (Vec::new(), false),
        Json::List(list) => {
            if let Some(elements) = list.iter().map(rehydrate).collect() {
                return Ok((elements, true));
            }
            if list.iter().all(|item| matches!(item, Json::Dict(_))) {
                (list.iter().map(plain).collect(), false)
            } else {
                (vec![plain(&value)], false)
            }
        }
        _ => (vec![plain(&value)], false),
    })
}

/// The elements of `partition_ndjson`.
pub(crate) fn partition_ndjson(text: &str) -> Result<Vec<Element>> {
    let values =
        line_values(text).ok_or_else(|| Error::InvalidInput("Not a valid ndjson".into()))?;
    Ok(values.iter().map(rehydrate).collect::<Option<Vec<_>>>().unwrap_or_else(|| {
        values.iter().map(|v| Element::new("UncategorizedText", pretty(v))).collect()
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn python_json() {
        let value = loads("{\"b\": [1.0, 1e400, 123456789012345678901234567890, -0], \"a\": \"é\\ud83d\\ude00\\ud800\", \"c\": {}, \"c\": []}").unwrap();
        assert_eq!(
            pretty(&value),
            "{\n  \"a\": \"\\u00e9\\ud83d\\ude00\\ud800\",\n  \"b\": [\n    1.0,\n    Infinity,\n    \
             123456789012345678901234567890,\n    0\n  ],\n  \"c\": []\n}"
        );
        for bad in ["NaN", "[1,]", "{'a': 1}", "01", "[1] x", "\"\t\"", "", "\u{feff}1", "1."] {
            assert_eq!(loads(bad), None, "{bad}");
        }
    }

    #[test]
    fn elements() {
        let (elements, rehydrated) = partition_json(
            r#"[{"type": "Section-header", "text": "T", "element_id": "x",
                "metadata": {"page_number": 2, "url": null}}]"#,
        )
        .unwrap();
        assert!(rehydrated);
        assert_eq!((elements[0].category, elements[0].text.as_str()), ("Title", "T"));
        assert_eq!(
            Value::Object(elements[0].metadata.clone()),
            serde_json::json!({"page_number": 2})
        );
        let (elements, _) = partition_json(r#"[{"a": 1}, {"type": "Title"}]"#).unwrap();
        assert_eq!(elements.len(), 2);
        assert_eq!(partition_json("[1, {}]").unwrap().0.len(), 1);
        assert!(partition_json(" \n").unwrap().0.is_empty());
        assert!(partition_json("[").unwrap_err().to_string().contains("Not a valid json"));
        assert_eq!(partition_ndjson("[]\n\n{\"a\":1}\r\n").unwrap()[0].text, "[]");
    }
}
