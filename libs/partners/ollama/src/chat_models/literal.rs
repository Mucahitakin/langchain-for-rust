//! `ast.literal_eval` of Python literals (dicts, lists, tuples, strings,
//! numbers, `True`, `False`, `None`), LangChain's fallback for tool call
//! arguments that are not JSON.

use serde_json::{Map, Value};

/// The value of a Python literal, `None` when `text` is not one.
pub(super) fn literal_eval(text: &str) -> Option<Value> {
    let chars: Vec<char> = text.chars().collect();
    let mut pos = 0;
    let value = parse_literal(&chars, &mut pos)?;
    skip_ws(&chars, &mut pos);
    (pos == chars.len()).then_some(value)
}

/// The message of the error `ast.literal_eval(text)` raises for text that is
/// not a literal: a `SyntaxError` for what does not parse, a `ValueError`
/// for a name (Python adds the node's address, left out here).
pub(super) fn literal_error(text: &str) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return "invalid syntax (<unknown>, line 0)".into();
    }
    let is_name = trimmed.chars().next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && trimmed.chars().all(|c| c.is_alphanumeric() || c == '_');
    if is_name {
        "malformed node or string on line 1: <ast.Name object>".into()
    } else {
        "invalid syntax (<unknown>, line 1)".into()
    }
}

fn key_text(key: Value) -> String {
    match key {
        Value::String(text) => text,
        other => other.to_string(),
    }
}

fn skip_ws(c: &[char], pos: &mut usize) {
    while *pos < c.len() && c[*pos].is_whitespace() {
        *pos += 1;
    }
}

fn parse_sequence(c: &[char], pos: &mut usize, close: char) -> Option<Value> {
    *pos += 1;
    let mut items = Vec::new();
    loop {
        skip_ws(c, pos);
        if c.get(*pos) == Some(&close) {
            *pos += 1;
            return Some(Value::Array(items));
        }
        items.push(parse_literal(c, pos)?);
        skip_ws(c, pos);
        match *c.get(*pos)? {
            ',' => *pos += 1,
            x if x == close => {}
            _ => return None,
        }
    }
}

fn parse_dict(c: &[char], pos: &mut usize) -> Option<Value> {
    *pos += 1;
    let mut map = Map::new();
    loop {
        skip_ws(c, pos);
        if c.get(*pos) == Some(&'}') {
            *pos += 1;
            return Some(Value::Object(map));
        }
        let key = parse_literal(c, pos)?;
        skip_ws(c, pos);
        if c.get(*pos) != Some(&':') {
            return None;
        }
        *pos += 1;
        let value = parse_literal(c, pos)?;
        map.insert(key_text(key), value);
        skip_ws(c, pos);
        match *c.get(*pos)? {
            ',' => *pos += 1,
            '}' => {}
            _ => return None,
        }
    }
}

fn parse_string(c: &[char], pos: &mut usize, quote: char) -> Option<Value> {
    *pos += 1;
    let mut out = String::new();
    while let Some(&ch) = c.get(*pos) {
        *pos += 1;
        if ch == quote {
            return Some(Value::String(out));
        }
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        let esc = *c.get(*pos)?;
        *pos += 1;
        match esc {
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            '\\' => out.push('\\'),
            '\'' => out.push('\''),
            '"' => out.push('"'),
            'x' | 'u' | 'U' => {
                let n = match esc {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let hex: String = c.get(*pos..*pos + n)?.iter().collect();
                *pos += n;
                out.push(char::from_u32(u32::from_str_radix(&hex, 16).ok()?)?);
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    None
}

fn parse_literal(c: &[char], pos: &mut usize) -> Option<Value> {
    skip_ws(c, pos);
    match *c.get(*pos)? {
        '[' => parse_sequence(c, pos, ']'),
        '(' => parse_sequence(c, pos, ')'),
        '{' => parse_dict(c, pos),
        q @ ('\'' | '"') => parse_string(c, pos, q),
        _ => {
            let start = *pos;
            while *pos < c.len() && (c[*pos].is_alphanumeric() || "-+._".contains(c[*pos])) {
                *pos += 1;
            }
            let word: String = c[start..*pos].iter().collect();
            match word.as_str() {
                "True" => Some(Value::Bool(true)),
                "False" => Some(Value::Bool(false)),
                "None" => Some(Value::Null),
                _ => match word.parse::<i64>() {
                    Ok(i) => Some(Value::from(i)),
                    Err(_) => word
                        .parse::<f64>()
                        .ok()
                        .and_then(serde_json::Number::from_f64)
                        .map(Value::Number),
                },
            }
        }
    }
}
