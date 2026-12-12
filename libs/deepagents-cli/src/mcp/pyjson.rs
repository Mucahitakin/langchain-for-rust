//! Python's `json.loads`, with its exact error messages and positions.
//!
//! MCP config errors quote the `json.JSONDecodeError` text (`Expecting ','
//! delimiter: line 3 column 10 (char 25)`) and derive hints from it, so the
//! decoder is reproduced here rather than mapped from `serde_json`'s errors.
//! Objects keep their key order; a repeated key keeps its first position
//! and its last value, as a Python `dict` does.

use serde_json::{Map, Value};

/// Python's `json.JSONDecodeError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonDecodeError {
    /// The bare message (`exc.msg`).
    pub msg: String,
    /// The offset in characters (`exc.pos`).
    pub pos: usize,
    /// 1-based line (`exc.lineno`).
    pub lineno: usize,
    /// 1-based column (`exc.colno`).
    pub colno: usize,
}

impl JsonDecodeError {
    /// An error at `pos` of `doc`, Python's `JSONDecodeError(msg, doc, pos)`.
    pub fn new(msg: impl Into<String>, doc: &[char], pos: usize) -> Self {
        let before = &doc[..pos.min(doc.len())];
        let lineno = before.iter().filter(|c| **c == '\n').count() + 1;
        let colno = match before.iter().rposition(|c| *c == '\n') {
            Some(newline) => pos - newline,
            None => pos + 1,
        };
        Self { msg: msg.into(), pos, lineno, colno }
    }
}

impl std::fmt::Display for JsonDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: line {} column {} (char {})", self.msg, self.lineno, self.colno, self.pos)
    }
}

/// Python's `json.loads(text)`.
///
/// `NaN`, `Infinity` and `-Infinity` are accepted as Python does; a JSON
/// value cannot hold them, so they become the `{"$python_float": ...}`
/// object of [`float_value`](langchain_core::utils::python::float_value).
///
/// # Errors
///
/// Python's `JSONDecodeError`.
pub fn loads(text: &str) -> Result<Value, JsonDecodeError> {
    let doc: Vec<char> = text.chars().collect();
    if doc.first() == Some(&'\u{feff}') {
        return Err(JsonDecodeError::new("Unexpected UTF-8 BOM (decode using utf-8-sig)", &doc, 0));
    }
    let parser = Parser { s: &doc };
    let start = parser.ws(0);
    let (value, end) = match parser.scan(start)? {
        Some(found) => found,
        None => return Err(parser.err("Expecting value", start)),
    };
    let end = parser.ws(end);
    if end != doc.len() {
        return Err(parser.err("Extra data", end));
    }
    Ok(value)
}

/// The characters of a document, Python's `doc`.
pub fn chars(text: &str) -> Vec<char> {
    text.chars().collect()
}

struct Parser<'a> {
    s: &'a [char],
}

impl Parser<'_> {
    fn err(&self, msg: &str, pos: usize) -> JsonDecodeError {
        JsonDecodeError::new(msg, self.s, pos)
    }

    fn at(&self, idx: usize) -> Option<char> {
        self.s.get(idx).copied()
    }

    fn ws(&self, mut idx: usize) -> usize {
        while matches!(self.at(idx), Some(' ' | '\t' | '\n' | '\r')) {
            idx += 1;
        }
        idx
    }

    fn starts_with(&self, idx: usize, word: &str) -> bool {
        word.chars().enumerate().all(|(offset, c)| self.at(idx + offset) == Some(c))
    }

    /// Python's `scan_once`: `None` is its `StopIteration`.
    fn scan(&self, idx: usize) -> Result<Option<(Value, usize)>, JsonDecodeError> {
        let Some(c) = self.at(idx) else { return Ok(None) };
        Ok(Some(match c {
            '"' => {
                let (text, end) = self.string(idx + 1)?;
                (Value::String(text), end)
            }
            '{' => self.object(idx + 1)?,
            '[' => self.array(idx + 1)?,
            'n' if self.starts_with(idx, "null") => (Value::Null, idx + 4),
            't' if self.starts_with(idx, "true") => (Value::Bool(true), idx + 4),
            'f' if self.starts_with(idx, "false") => (Value::Bool(false), idx + 5),
            'N' if self.starts_with(idx, "NaN") => {
                (langchain_core::utils::python::float_value(f64::NAN), idx + 3)
            }
            'I' if self.starts_with(idx, "Infinity") => {
                (langchain_core::utils::python::float_value(f64::INFINITY), idx + 8)
            }
            '-' if self.starts_with(idx, "-Infinity") => {
                (langchain_core::utils::python::float_value(f64::NEG_INFINITY), idx + 9)
            }
            _ => match self.number(idx) {
                Some(found) => found,
                None => return Ok(None),
            },
        }))
    }

    fn number(&self, idx: usize) -> Option<(Value, usize)> {
        let mut i = idx;
        if self.at(i) == Some('-') {
            i += 1;
        }
        match self.at(i) {
            Some('0') => i += 1,
            Some('1'..='9') => {
                while matches!(self.at(i), Some('0'..='9')) {
                    i += 1;
                }
            }
            _ => return None,
        }
        let int_end = i;
        let mut is_float = false;
        if self.at(i) == Some('.') && matches!(self.at(i + 1), Some('0'..='9')) {
            i += 1;
            while matches!(self.at(i), Some('0'..='9')) {
                i += 1;
            }
            is_float = true;
        }
        if matches!(self.at(i), Some('e' | 'E')) {
            let mut j = i + 1;
            if matches!(self.at(j), Some('+' | '-')) {
                j += 1;
            }
            if matches!(self.at(j), Some('0'..='9')) {
                while matches!(self.at(j), Some('0'..='9')) {
                    j += 1;
                }
                i = j;
                is_float = true;
            }
        }
        let end = if is_float { i } else { int_end };
        let text: String = self.s[idx..end].iter().collect();
        let value = if is_float {
            text.parse::<f64>().map_or(Value::Null, langchain_core::utils::python::float_value)
        } else if let Ok(n) = text.parse::<i64>() {
            Value::Number(n.into())
        } else if let Ok(n) = text.parse::<u64>() {
            Value::Number(n.into())
        } else {
            text.parse::<f64>().map_or(Value::Null, langchain_core::utils::python::float_value)
        };
        Some((value, end))
    }

    /// Python's `scanstring`, `idx` just after the opening quote.
    fn string(&self, idx: usize) -> Result<(String, usize), JsonDecodeError> {
        let begin = idx - 1;
        let mut out = String::new();
        let mut i = idx;
        loop {
            let Some(c) = self.at(i) else {
                return Err(self.err("Unterminated string starting at", begin));
            };
            match c {
                '"' => return Ok((out, i + 1)),
                '\\' => {
                    let Some(esc) = self.at(i + 1) else {
                        return Err(self.err("Unterminated string starting at", begin));
                    };
                    let simple = match esc {
                        '"' => Some('"'),
                        '\\' => Some('\\'),
                        '/' => Some('/'),
                        'b' => Some('\u{8}'),
                        'f' => Some('\u{c}'),
                        'n' => Some('\n'),
                        'r' => Some('\r'),
                        't' => Some('\t'),
                        'u' => None,
                        _ => return Err(self.err("Invalid \\escape", i)),
                    };
                    if let Some(ch) = simple {
                        out.push(ch);
                        i += 2;
                        continue;
                    }
                    let u = i + 1;
                    let first = self.hex4(u)?;
                    i = u + 5;
                    if (0xd800..0xdc00).contains(&first)
                        && self.at(i) == Some('\\')
                        && self.at(i + 1) == Some('u')
                    {
                        let second = self.hex4(i + 1)?;
                        if (0xdc00..0xe000).contains(&second) {
                            let code = 0x10000 + ((first - 0xd800) << 10) + (second - 0xdc00);
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                            i += 6;
                            continue;
                        }
                    }
                    out.push(char::from_u32(first).unwrap_or('\u{fffd}'));
                }
                c if (c as u32) < 0x20 => {
                    return Err(self.err("Invalid control character at", i));
                }
                c => {
                    out.push(c);
                    i += 1;
                }
            }
        }
    }

    /// Four hex digits after the `u` at `u`.
    fn hex4(&self, u: usize) -> Result<u32, JsonDecodeError> {
        // Python requires a character after the four digits.
        if u + 5 >= self.s.len() {
            return Err(self.err("Invalid \\uXXXX escape", u));
        }
        let mut value = 0;
        for k in 0..4 {
            let Some(d) = self.at(u + 1 + k).and_then(|c| c.to_digit(16)) else {
                return Err(self.err("Invalid \\uXXXX escape", u));
            };
            value = value * 16 + d;
        }
        Ok(value)
    }

    fn object(&self, idx: usize) -> Result<(Value, usize), JsonDecodeError> {
        let mut map = Map::new();
        let mut i = self.ws(idx);
        match self.at(i) {
            Some('}') => return Ok((Value::Object(map), i + 1)),
            Some('"') => {}
            _ => return Err(self.err("Expecting property name enclosed in double quotes", i)),
        }
        loop {
            let (key, end) = self.string(i + 1)?;
            i = self.ws(end);
            if self.at(i) != Some(':') {
                return Err(self.err("Expecting ':' delimiter", i));
            }
            i = self.ws(i + 1);
            let Some((value, end)) = self.scan(i)? else {
                return Err(self.err("Expecting value", i));
            };
            map.insert(key, value);
            i = self.ws(end);
            match self.at(i) {
                Some('}') => return Ok((Value::Object(map), i + 1)),
                Some(',') => {}
                _ => return Err(self.err("Expecting ',' delimiter", i)),
            }
            let comma = i;
            i = self.ws(i + 1);
            if self.at(i) == Some('}') {
                return Err(self.err("Illegal trailing comma before end of object", comma));
            }
            if self.at(i) != Some('"') {
                return Err(self.err("Expecting property name enclosed in double quotes", i));
            }
        }
    }

    fn array(&self, idx: usize) -> Result<(Value, usize), JsonDecodeError> {
        let mut items = Vec::new();
        let mut i = self.ws(idx);
        if self.at(i) == Some(']') {
            return Ok((Value::Array(items), i + 1));
        }
        loop {
            let Some((value, end)) = self.scan(i)? else {
                return Err(self.err("Expecting value", i));
            };
            items.push(value);
            i = self.ws(end);
            match self.at(i) {
                Some(']') => return Ok((Value::Array(items), i + 1)),
                Some(',') => {}
                _ => return Err(self.err("Expecting ',' delimiter", i)),
            }
            let comma = i;
            i = self.ws(i + 1);
            if self.at(i) == Some(']') {
                return Err(self.err("Illegal trailing comma before end of array", comma));
            }
        }
    }
}

/// Python's `str.splitlines()` (without the line ends).
pub fn splitlines(doc: &[char]) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < doc.len() {
        let c = doc[i];
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            lines.push(std::mem::take(&mut current));
            if c == '\r' && doc.get(i + 1) == Some(&'\n') {
                i += 1;
            }
        } else {
            current.push(c);
        }
        i += 1;
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

/// Python's `str(UnicodeDecodeError)` for bytes that are not UTF-8.
pub fn utf8_error(bytes: &[u8], error: &std::str::Utf8Error) -> String {
    let at = error.valid_up_to();
    let byte = bytes.get(at).copied().unwrap_or(0);
    let reason = match error.error_len() {
        None => "unexpected end of data",
        Some(_) if (0x80..0xc2).contains(&byte) || byte > 0xf4 => "invalid start byte",
        Some(_) => "invalid continuation byte",
    };
    format!("'utf-8' codec can't decode byte 0x{byte:02x} in position {at}: {reason}")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn err(text: &str) -> String {
        loads(text).unwrap_err().to_string()
    }

    #[test]
    fn messages_match_python() {
        assert_eq!(err(""), "Expecting value: line 1 column 1 (char 0)");
        assert_eq!(
            err("{"),
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"
        );
        assert_eq!(
            err("{\"a\": 1,}"),
            "Illegal trailing comma before end of object: line 1 column 8 (char 7)"
        );
        assert_eq!(
            err("[1,2,]"),
            "Illegal trailing comma before end of array: line 1 column 5 (char 4)"
        );
        assert_eq!(err("{\"a\" 1}"), "Expecting ':' delimiter: line 1 column 6 (char 5)");
        assert_eq!(err("{\"a\": 1 \"b\": 2}"), "Expecting ',' delimiter: line 1 column 9 (char 8)");
        assert_eq!(err("{\"a\": \"x"), "Unterminated string starting at: line 1 column 7 (char 6)");
        assert_eq!(err("{\"a\": \"\\q\"}"), "Invalid \\escape: line 1 column 8 (char 7)");
        assert_eq!(err("{\"a\": \"\\u12\"}"), "Invalid \\uXXXX escape: line 1 column 9 (char 8)");
        assert_eq!(err("{\"a\": \"\\u12zz\"}"), "Invalid \\uXXXX escape: line 1 column 9 (char 8)");
        assert_eq!(err("{\"a\": 1} x"), "Extra data: line 1 column 10 (char 9)");
        assert_eq!(
            err("\u{feff}{}"),
            "Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)"
        );
        assert_eq!(
            err("{\"a\": \"b\nc\"}"),
            "Invalid control character at: line 1 column 9 (char 8)"
        );
        assert_eq!(
            err("{\"a\":1,\n}"),
            "Illegal trailing comma before end of object: line 1 column 7 (char 6)"
        );
        assert_eq!(err("1."), "Extra data: line 1 column 2 (char 1)");
        assert_eq!(err("-"), "Expecting value: line 1 column 1 (char 0)");
        assert_eq!(err("{\"a\": tru}"), "Expecting value: line 1 column 7 (char 6)");
        assert_eq!(err("{\"a\":1"), "Expecting ',' delimiter: line 1 column 7 (char 6)");
        assert_eq!(err("[1,"), "Expecting value: line 1 column 4 (char 3)");
    }

    #[test]
    fn repeated_keys_keep_first_position_and_last_value() {
        let value = loads("{\"a\":1,\"b\":3,\"a\":2}").unwrap();
        assert_eq!(serde_json::to_string(&value).unwrap(), "{\"a\":2,\"b\":3}");
    }
}
