//! Python's `str` and `repr` of JSON values, for translators that write
//! values into query text the way Python formats them.

#![cfg_attr(
    not(all(feature = "milvus", feature = "pgvector", feature = "supabase")),
    allow(dead_code)
)]

use serde_json::{Number, Value};

/// Python's `repr` of a float.
pub(crate) fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
            return format!("{sign}0.{zeros}{digits}");
        }
        let point = usize::try_from(point).unwrap_or(0);
        if digits.len() <= point {
            return format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()));
        }
        return format!("{sign}{}.{}", &digits[..point], &digits[point..]);
    }
    let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{}{rest}e{exponent_sign}{:02}", &digits[..1], exponent.unsigned_abs())
}

/// Python's `str` of a JSON number: integers as written, floats as `repr`.
pub(crate) fn python_number(number: &Number) -> String {
    match (number.as_i64(), number.as_u64(), number.as_f64()) {
        (Some(n), _, _) => n.to_string(),
        (_, Some(n), _) => n.to_string(),
        (_, _, Some(n)) => python_float(n),
        _ => number.to_string(),
    }
}

/// Python's `repr` of the value: `None`, `True`, `'text'`, `[1, 'a']`,
/// `{'k': 1}`.
pub(crate) fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::Number(number) => python_number(number),
        Value::String(text) => {
            let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
            let mut out = String::from(quote);
            for c in text.chars() {
                match c {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == quote => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                        out.push_str(&format!("\\x{:02x}", u32::from(c)));
                    }
                    c => out.push(c),
                }
            }
            out.push(quote);
            out
        }
        Value::Array(items) => {
            format!("[{}]", items.iter().map(python_repr).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> = map
                .iter()
                .map(|(k, v)| {
                    format!("{}: {}", python_repr(&Value::String(k.clone())), python_repr(v))
                })
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// Python's `str` of the value: strings as they are, others as `repr`.
pub(crate) fn python_str(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => python_repr(other),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn formats_like_python() {
        for (value, expected) in [
            (1.4, "1.4"),
            (2.0, "2.0"),
            (-0.5, "-0.5"),
            (1e16, "1e+16"),
            (123_456_789_012_345.6, "123456789012345.6"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1.5e-7, "1.5e-07"),
        ] {
            assert_eq!(python_float(value), expected);
        }
        assert_eq!(python_str(&json!("a'b")), "a'b");
        assert_eq!(
            python_repr(&json!(["bar", "it's", 1, 2.5, true, null])),
            r#"['bar', "it's", 1, 2.5, True, None]"#
        );
        assert_eq!(
            python_repr(&json!({"date": "2023-01-01", "type": "date"})),
            "{'date': '2023-01-01', 'type': 'date'}"
        );
    }
}
