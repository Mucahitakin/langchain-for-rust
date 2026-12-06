//! Field paths that select the text to embed, as in Python's
//! `langgraph.store.base.embed` (`tokenize_path`, `get_text_at_path`).

use serde_json::{Map, Number, Value};

/// Splits a field path into tokens: names, `[i]` / `[-1]` / `[*]` array
/// selectors and `{a,b}` multi-field selectors. Python `tokenize_path`.
///
/// Never fails: like Python, malformed paths just select nothing.
///
/// ```
/// use langgraph_checkpoint::store::tokenize_path;
/// assert_eq!(tokenize_path("a.b[*].c"), ["a", "b", "[*]", "c"]);
/// assert_eq!(tokenize_path("a.{x,y}"), ["a", "{x,y}"]);
/// ```
pub fn tokenize_path(path: &str) -> Vec<String> {
    let chars: Vec<char> = path.chars().collect();
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '[' || c == '{' {
            let close = if c == '[' { ']' } else { '}' };
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            let mut depth = 1;
            let mut token = String::from(c);
            i += 1;
            while i < chars.len() && depth > 0 {
                if chars[i] == c {
                    depth += 1;
                } else if chars[i] == close {
                    depth -= 1;
                }
                token.push(chars[i]);
                i += 1;
            }
            tokens.push(token);
            continue;
        }
        if c == '.' {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
        } else {
            current.push(c);
        }
        i += 1;
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// The texts at `path` in `value`, as Python `get_text_at_path` produces
/// them: `"$"` or an empty path gives the whole value as JSON with sorted
/// keys; strings as they are; numbers and booleans as Python's `str()`
/// (`"True"`, `"1.0"`); arrays and objects as JSON; nulls and missing fields
/// give nothing.
///
/// ```
/// use langgraph_checkpoint::store::get_text_at_path;
/// use serde_json::json;
/// let doc = json!({"a": [{"t": "x"}, {"t": 2}], "b": true});
/// assert_eq!(get_text_at_path(&doc, "a[*].t"), ["x", "2"]);
/// assert_eq!(get_text_at_path(&doc, "a[-1].t"), ["2"]);
/// assert_eq!(get_text_at_path(&doc, "b"), ["True"]);
/// assert_eq!(get_text_at_path(&json!({"b": 1, "a": "é"}), "$"), [r#"{"a": "é", "b": 1}"#]);
/// ```
pub fn get_text_at_path(value: &Value, path: &str) -> Vec<String> {
    if path.is_empty() || path == "$" {
        return vec![python_json(value)];
    }
    let tokens = tokenize_path(path);
    let mut out = Vec::new();
    extract(value, &tokens, &mut out);
    out
}

fn leaf(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Null => {}
        Value::String(s) => out.push(s.clone()),
        Value::Bool(b) => out.push(if *b { "True" } else { "False" }.into()),
        Value::Number(n) => out.push(python_number(n)),
        Value::Array(_) | Value::Object(_) => out.push(python_json(value)),
    }
}

fn extract(value: &Value, tokens: &[String], out: &mut Vec<String>) {
    let Some((token, rest)) = tokens.split_first() else {
        leaf(value, out);
        return;
    };
    if let Some(inner) = token.strip_prefix('[').and_then(|t| t.strip_suffix(']')) {
        let Value::Array(items) = value else { return };
        if inner == "*" {
            for item in items {
                extract(item, rest, out);
            }
        } else if let Ok(index) = inner.trim().parse::<i64>() {
            let len = i64::try_from(items.len()).unwrap_or(i64::MAX);
            let index = if index < 0 { len + index } else { index };
            if let Some(item) = usize::try_from(index).ok().and_then(|i| items.get(i)) {
                extract(item, rest, out);
            }
        }
    } else if let Some(inner) = token.strip_prefix('{').and_then(|t| t.strip_suffix('}')) {
        // Python selects each listed field and ignores any tokens after it.
        let Value::Object(_) = value else { return };
        for field in inner.split(',').map(str::trim) {
            let nested = tokenize_path(field);
            if nested.is_empty() {
                continue;
            }
            let mut current = Some(value);
            for name in &nested {
                current = current.and_then(Value::as_object).and_then(|m| m.get(name));
            }
            if let Some(found) = current {
                leaf(found, out);
            }
        }
    } else if token == "*" {
        match value {
            Value::Object(map) => map.values().for_each(|v| extract(v, rest, out)),
            Value::Array(items) => items.iter().for_each(|v| extract(v, rest, out)),
            _ => {}
        }
    } else if let Some(found) = value.as_object().and_then(|m| m.get(token.as_str())) {
        extract(found, rest, out);
    }
}

/// `json.dumps(value, sort_keys=True, ensure_ascii=False)`.
pub(crate) fn python_json(value: &Value) -> String {
    let mut out = String::new();
    write_json(value, &mut out);
    out
}

fn write_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&python_number(n)),
        Value::String(s) => out.push_str(&Value::String(s.clone()).to_string()),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => write_object(map, out),
    }
}

fn write_object(map: &Map<String, Value>, out: &mut String) {
    let mut entries: Vec<_> = map.iter().collect();
    entries.sort_by(|a, b| a.0.cmp(b.0));
    out.push('{');
    for (i, (key, item)) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&Value::String(key.clone()).to_string());
        out.push_str(": ");
        write_json(item, out);
    }
    out.push('}');
}

/// Python's `str()` / `repr()` of a JSON number.
fn python_number(n: &Number) -> String {
    match n.as_f64() {
        Some(f) if n.is_f64() => python_float(f),
        _ => n.to_string(),
    }
}

/// Python's `repr(float)`: shortest round-trip digits, positional for
/// exponents from -4 to 15, otherwise `1e+16` style.
fn python_float(f: f64) -> String {
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    if !f.is_finite() {
        return if f.is_nan() {
            "nan".into()
        } else if f > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let sci = format!("{:e}", f.abs());
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if f < 0.0 { "-" } else { "" };
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        let body = if point <= 0 {
            format!("0.{}{digits}", "0".repeat(usize::try_from(-point).unwrap_or(0)))
        } else {
            let point = usize::try_from(point).unwrap_or(0);
            if digits.len() <= point {
                format!("{digits}{}.0", "0".repeat(point - digits.len()))
            } else {
                format!("{}.{}", &digits[..point], &digits[point..])
            }
        };
        format!("{sign}{body}")
    } else {
        let mantissa =
            if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits };
        let esign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{esign}{:02}", exponent.abs())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn tokenizes_like_python() {
        assert_eq!(tokenize_path(""), Vec::<String>::new());
        assert_eq!(tokenize_path("a..b"), ["a", "b"]);
        assert_eq!(tokenize_path("a[0][*]"), ["a", "[0]", "[*]"]);
        assert_eq!(tokenize_path("s[*].p[*].t"), ["s", "[*]", "p", "[*]", "t"]);
        assert_eq!(tokenize_path("m.{a, b.c}"), ["m", "{a, b.c}"]);
    }

    #[test]
    fn extracts_like_python() {
        let doc = json!({
            "title": "T", "n": 1.0, "i": 3, "none": null,
            "tags": ["x", "y"], "meta": {"a": [1, 2], "b": 2},
            "sections": [{"p": [{"t": "1"}, {"t": "2"}]}, {"p": [{"t": "3"}]}]
        });
        assert_eq!(get_text_at_path(&doc, "title"), ["T"]);
        assert_eq!(get_text_at_path(&doc, "n"), ["1.0"]);
        assert_eq!(get_text_at_path(&doc, "i"), ["3"]);
        assert!(get_text_at_path(&doc, "none").is_empty());
        assert!(get_text_at_path(&doc, "missing.x").is_empty());
        assert_eq!(get_text_at_path(&doc, "tags"), [r#"["x", "y"]"#]);
        assert_eq!(get_text_at_path(&doc, "tags[*]"), ["x", "y"]);
        assert_eq!(get_text_at_path(&doc, "tags[-1]"), ["y"]);
        assert!(get_text_at_path(&doc, "tags[5]").is_empty());
        assert!(get_text_at_path(&doc, "tags[x]").is_empty());
        assert_eq!(get_text_at_path(&doc, "meta"), [r#"{"a": [1, 2], "b": 2}"#]);
        assert_eq!(get_text_at_path(&doc, "sections[*].p[*].t"), ["1", "2", "3"]);
        assert_eq!(get_text_at_path(&doc, "meta.*"), ["[1, 2]", "2"]);
        assert_eq!(get_text_at_path(&doc, "{title, meta.b}"), ["T", "2"]);
        assert_eq!(get_text_at_path(&json!("s"), "$"), [r#""s""#]);
    }

    #[test]
    fn floats_print_like_python() {
        let cases = [
            (1.0, "1.0"),
            (1.5, "1.5"),
            (-2.25, "-2.25"),
            (100.0, "100.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
            (1e16, "1e+16"),
            (1.234e20, "1.234e+20"),
            (123456789012345.0, "123456789012345.0"),
            (0.1, "0.1"),
        ];
        for (f, expected) in cases {
            assert_eq!(python_float(f), expected, "{f}");
        }
    }
}
