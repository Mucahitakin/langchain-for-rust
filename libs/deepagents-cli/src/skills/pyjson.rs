//! Python's `json.loads` (with its `JSONDecodeError` messages) and
//! `json.dumps(indent=..., sort_keys=...)`, as the plugin and trust stores
//! read and write their files.

use serde_json::{Map, Value};

/// `json.loads(text)`; the error is `str()` of the `JSONDecodeError`.
///
/// # Errors
///
/// Python's message, such as `Expecting value: line 1 column 1 (char 0)`.
pub fn loads(text: &str) -> Result<Value, String> {
    let chars: Vec<char> = text.chars().collect();
    let parser = Parser { s: &chars };
    let fail = |msg: &str, pos: usize| Err(format_error(&chars, msg, pos));
    if chars.first() == Some(&'\u{feff}') {
        return fail("Unexpected UTF-8 BOM (decode using utf-8-sig)", 0);
    }
    let start = parser.ws(0);
    let (value, end) = match parser.scan(start) {
        Ok(found) => found,
        Err(Stop::NoValue(pos)) => return fail("Expecting value", pos),
        Err(Stop::Error(msg, pos)) => return fail(&msg, pos),
    };
    let end = parser.ws(end);
    if end != chars.len() {
        return fail("Extra data", end);
    }
    Ok(value)
}

fn format_error(chars: &[char], msg: &str, pos: usize) -> String {
    let before = &chars[..pos.min(chars.len())];
    let lineno = before.iter().filter(|c| **c == '\n').count() + 1;
    let colno = match before.iter().rposition(|c| *c == '\n') {
        Some(at) => pos - at,
        None => pos + 1,
    };
    format!("{msg}: line {lineno} column {colno} (char {pos})")
}

enum Stop {
    NoValue(usize),
    Error(String, usize),
}

struct Parser<'a> {
    s: &'a [char],
}

impl Parser<'_> {
    fn ws(&self, mut i: usize) -> usize {
        while i < self.s.len() && matches!(self.s[i], ' ' | '\t' | '\n' | '\r') {
            i += 1;
        }
        i
    }

    fn starts(&self, i: usize, word: &str) -> bool {
        let w: Vec<char> = word.chars().collect();
        self.s.len() >= i + w.len() && self.s[i..i + w.len()] == w[..]
    }

    fn scan(&self, i: usize) -> Result<(Value, usize), Stop> {
        let Some(&c) = self.s.get(i) else { return Err(Stop::NoValue(i)) };
        match c {
            '"' => self.string(i + 1).map(|(s, e)| (Value::String(s), e)),
            '{' => self.object(i + 1),
            '[' => self.array(i + 1),
            'n' if self.starts(i, "null") => Ok((Value::Null, i + 4)),
            't' if self.starts(i, "true") => Ok((Value::Bool(true), i + 4)),
            'f' if self.starts(i, "false") => Ok((Value::Bool(false), i + 5)),
            'N' if self.starts(i, "NaN") => {
                Ok((langchain_core::utils::python::float_value(f64::NAN), i + 3))
            }
            'I' if self.starts(i, "Infinity") => {
                Ok((langchain_core::utils::python::float_value(f64::INFINITY), i + 8))
            }
            '-' if self.starts(i, "-Infinity") => {
                Ok((langchain_core::utils::python::float_value(f64::NEG_INFINITY), i + 9))
            }
            '-' | '0'..='9' => self.number(i),
            _ => Err(Stop::NoValue(i)),
        }
    }

    fn number(&self, i: usize) -> Result<(Value, usize), Stop> {
        let s = self.s;
        let digit = |k: usize| s.get(k).is_some_and(char::is_ascii_digit);
        let mut j = i;
        if s.get(j) == Some(&'-') {
            j += 1;
        }
        if s.get(j) == Some(&'0') {
            j += 1;
        } else if s.get(j).is_some_and(|c| ('1'..='9').contains(c)) {
            while digit(j) {
                j += 1;
            }
        } else {
            return Err(Stop::NoValue(i));
        }
        let mut is_float = false;
        if s.get(j) == Some(&'.') && digit(j + 1) {
            j += 1;
            while digit(j) {
                j += 1;
            }
            is_float = true;
        }
        if matches!(s.get(j), Some('e' | 'E')) {
            let mut k = j + 1;
            if matches!(s.get(k), Some('+' | '-')) {
                k += 1;
            }
            if digit(k) {
                while digit(k) {
                    k += 1;
                }
                j = k;
                is_float = true;
            }
        }
        let text: String = s[i..j].iter().collect();
        let value = if is_float {
            text.parse::<f64>().map_or(Value::Null, langchain_core::utils::python::float_value)
        } else if let Ok(n) = text.parse::<i64>() {
            Value::from(n)
        } else if let Ok(n) = text.parse::<u64>() {
            Value::from(n)
        } else {
            text.parse::<f64>().map_or(Value::Null, langchain_core::utils::python::float_value)
        };
        Ok((value, j))
    }

    fn hex4(&self, at: usize) -> Option<u32> {
        if at + 4 > self.s.len() {
            return None;
        }
        let text: String = self.s[at..at + 4].iter().collect();
        if !text.chars().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        u32::from_str_radix(&text, 16).ok()
    }

    fn string(&self, start: usize) -> Result<(String, usize), Stop> {
        let begin = start - 1;
        let s = self.s;
        let mut out = String::new();
        let mut i = start;
        loop {
            let Some(&c) = s.get(i) else {
                return Err(Stop::Error("Unterminated string starting at".into(), begin));
            };
            match c {
                '"' => return Ok((out, i + 1)),
                '\\' => {
                    let Some(&e) = s.get(i + 1) else {
                        return Err(Stop::Error("Unterminated string starting at".into(), begin));
                    };
                    match e {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let bad = || Stop::Error("Invalid \\uXXXX escape".into(), i + 1);
                            let unit = self.hex4(i + 2).ok_or_else(bad)?;
                            i += 6;
                            if (0xd800..0xdc00).contains(&unit)
                                && s.get(i) == Some(&'\\')
                                && s.get(i + 1) == Some(&'u')
                                && let Some(low) = self.hex4(i + 2)
                                && (0xdc00..0xe000).contains(&low)
                            {
                                let code = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                                out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                                i += 6;
                            } else {
                                out.push(char::from_u32(unit).unwrap_or('\u{fffd}'));
                            }
                            continue;
                        }
                        _ => return Err(Stop::Error("Invalid \\escape".into(), i)),
                    }
                    i += 2;
                }
                c if (c as u32) < 0x20 => {
                    return Err(Stop::Error("Invalid control character at".into(), i));
                }
                c => {
                    out.push(c);
                    i += 1;
                }
            }
        }
    }

    fn value_at(&self, i: usize) -> Result<(Value, usize), Stop> {
        match self.scan(i) {
            Err(Stop::NoValue(pos)) => Err(Stop::Error("Expecting value".into(), pos)),
            other => other,
        }
    }

    fn object(&self, start: usize) -> Result<(Value, usize), Stop> {
        let s = self.s;
        let mut map = Map::new();
        let mut i = self.ws(start);
        if s.get(i) == Some(&'}') {
            return Ok((Value::Object(map), i + 1));
        }
        loop {
            if s.get(i) != Some(&'"') {
                return Err(Stop::Error(
                    "Expecting property name enclosed in double quotes".into(),
                    i,
                ));
            }
            let (key, next) = self.string(i + 1)?;
            i = self.ws(next);
            if s.get(i) != Some(&':') {
                return Err(Stop::Error("Expecting ':' delimiter".into(), i));
            }
            i = self.ws(i + 1);
            let (value, next) = self.value_at(i)?;
            map.insert(key, value);
            i = self.ws(next);
            match s.get(i) {
                Some('}') => return Ok((Value::Object(map), i + 1)),
                Some(',') => {}
                _ => return Err(Stop::Error("Expecting ',' delimiter".into(), i)),
            }
            let comma = i;
            i = self.ws(i + 1);
            if s.get(i) == Some(&'}') {
                return Err(Stop::Error(
                    "Illegal trailing comma before end of object".into(),
                    comma,
                ));
            }
        }
    }

    fn array(&self, start: usize) -> Result<(Value, usize), Stop> {
        let s = self.s;
        let mut items = Vec::new();
        let mut i = self.ws(start);
        if s.get(i) == Some(&']') {
            return Ok((Value::Array(items), i + 1));
        }
        loop {
            let (value, next) = self.value_at(i)?;
            items.push(value);
            i = self.ws(next);
            match s.get(i) {
                Some(']') => return Ok((Value::Array(items), i + 1)),
                Some(',') => {}
                _ => return Err(Stop::Error("Expecting ',' delimiter".into(), i)),
            }
            let comma = i;
            i = self.ws(i + 1);
            if s.get(i) == Some(&']') {
                return Err(Stop::Error(
                    "Illegal trailing comma before end of array".into(),
                    comma,
                ));
            }
        }
    }
}

/// `json.dumps(value, indent=indent, sort_keys=sort_keys)` (ASCII only).
pub fn dumps(value: &Value, indent: usize, sort_keys: bool) -> String {
    let mut out = String::new();
    write(value, indent, sort_keys, 0, &mut out);
    out
}

fn write(value: &Value, indent: usize, sort_keys: bool, depth: usize, out: &mut String) {
    let pad = |d: usize| " ".repeat(indent * d);
    if langchain_core::utils::python::non_finite_float(value).is_some() {
        out.push_str(&langchain_core::utils::python::json_dumps(value));
        return;
    }
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&pad(depth + 1));
                write(item, indent, sort_keys, depth + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(depth));
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                out.push_str(&pad(depth + 1));
                out.push_str(&crate::output::py_dumps(&Value::String(key.clone())));
                out.push_str(": ");
                write(item, indent, sort_keys, depth + 1, out);
            }
            out.push('\n');
            out.push_str(&pad(depth));
            out.push('}');
        }
        Value::Number(n) if n.is_f64() => out.push_str(&py_float(n.as_f64().unwrap_or(0.0))),
        other => out.push_str(&crate::output::py_dumps(other)),
    }
}

/// Python's `repr(float)` for the common cases.
fn py_float(f: f64) -> String {
    if f.is_finite() && f.fract() == 0.0 && f.abs() < 1e16 {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

/// Python's `type(value).__name__` for a decoded JSON value.
pub fn type_name(value: &Value) -> &'static str {
    if langchain_core::utils::python::non_finite_float(value).is_some() {
        return "float";
    }
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `repr` of a decoded JSON value.
pub fn py_repr(value: &Value) -> String {
    if let Some(float) = langchain_core::utils::python::non_finite_float(value) {
        return langchain_core::utils::python::repr_float(float);
    }
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(n) if n.is_f64() => py_float(n.as_f64().unwrap_or(0.0)),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_finite_floats_round_trip_as_in_python() {
        let value = loads("[NaN, Infinity, -Infinity, 1e400]").unwrap();
        assert_eq!(dumps(&value, 0, false), "[\nNaN,\nInfinity,\n-Infinity,\nInfinity\n]");
        assert_eq!(py_repr(&value), "[nan, inf, -inf, inf]");
        assert_eq!(type_name(&value[0]), "float");
    }

    #[test]
    fn python_errors() {
        let cases = [
            ("", "Expecting value: line 1 column 1 (char 0)"),
            (" ", "Expecting value: line 1 column 2 (char 1)"),
            ("{", "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ("{\"a\"", "Expecting ':' delimiter: line 1 column 5 (char 4)"),
            ("{\"a\":", "Expecting value: line 1 column 6 (char 5)"),
            ("{\"a\":1", "Expecting ',' delimiter: line 1 column 7 (char 6)"),
            ("{\"a\":1,}", "Illegal trailing comma before end of object: line 1 column 7 (char 6)"),
            ("[1,]", "Illegal trailing comma before end of array: line 1 column 3 (char 2)"),
            ("\"abc", "Unterminated string starting at: line 1 column 1 (char 0)"),
            ("\"a\nb\"", "Invalid control character at: line 1 column 3 (char 2)"),
            ("\"\\x\"", "Invalid \\escape: line 1 column 2 (char 1)"),
            ("\"\\u12\"", "Invalid \\uXXXX escape: line 1 column 3 (char 2)"),
            ("[1] x", "Extra data: line 1 column 5 (char 4)"),
            ("01", "Extra data: line 1 column 2 (char 1)"),
            ("1.5e", "Extra data: line 1 column 4 (char 3)"),
            ("[-]", "Expecting value: line 1 column 2 (char 1)"),
            ("\n\n  {\"a\": x}", "Expecting value: line 3 column 9 (char 10)"),
            (
                "\u{feff}{}",
                "Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)",
            ),
        ];
        for (text, message) in cases {
            assert_eq!(loads(text).unwrap_err(), message, "{text:?}");
        }
        assert_eq!(loads("{\"a\": [1, 2.5, \"\\u00e9\"]}").unwrap()["a"][2], "é");
    }

    #[test]
    fn python_dumps() {
        let value = loads(r#"{"b":[],"a":{},"c":[1,{"x":"é"}],"d":1.0,"e":null}"#).unwrap();
        assert_eq!(
            dumps(&value, 2, true),
            "{\n  \"a\": {},\n  \"b\": [],\n  \"c\": [\n    1,\n    {\n      \"x\": \"\\u00e9\"\n    }\n  ],\n  \"d\": 1.0,\n  \"e\": null\n}"
        );
    }
}
