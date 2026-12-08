//! Helpers shared by the clients: ids, Python-style JSON text, checks of
//! values that go into URL paths, and the Cloudflare reply envelope.

use std::fmt::Write as _;

use langchain_core::{Error, Result, SecretString};
use serde_json::{Map, Value};

/// A random version 4 UUID in its usual text form, like Python's
/// `str(uuid.uuid4())`.
pub(crate) fn uuid4() -> String {
    let mut bytes = [0u8; 16];
    for byte in &mut bytes {
        *byte = fastrand::u8(..);
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let mut text = String::with_capacity(36);
    for (i, byte) in bytes.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            text.push('-');
        }
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// JSON text as Python's `json.dumps` writes it: `", "` and `": "`
/// separators, non-ASCII characters escaped, and with `indent` one item per
/// line.
pub(crate) fn py_json(value: &Value, indent: Option<usize>) -> String {
    let mut out = String::new();
    write_py(&mut out, value, indent, 0);
    out
}

fn write_py(out: &mut String, value: &Value, indent: Option<usize>, depth: usize) {
    let newline = |out: &mut String, depth: usize| {
        if let Some(width) = indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', width * depth));
        }
    };
    let separator = if indent.is_some() { "," } else { ", " };
    match value {
        Value::Array(items) if !items.is_empty() => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(separator);
                }
                newline(out, depth + 1);
                write_py(out, item, indent, depth + 1);
            }
            newline(out, depth);
            out.push(']');
        }
        Value::Object(map) if !map.is_empty() => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(separator);
                }
                newline(out, depth + 1);
                write_py_string(out, key);
                out.push_str(": ");
                write_py(out, item, indent, depth + 1);
            }
            newline(out, depth);
            out.push('}');
        }
        Value::String(text) => write_py_string(out, text),
        other => out.push_str(&other.to_string()),
    }
}

fn write_py_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if c.is_ascii() && !c.is_ascii_control() => out.push(c),
            c => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
        }
    }
    out.push('"');
}

/// Checks an account id, which goes into URL paths.
pub(crate) fn check_account_id(account_id: &str) -> Result<String> {
    let account_id = account_id.trim();
    if account_id.is_empty() {
        return Err(Error::Config(
            "a Cloudflare account id must be given, or set in CF_ACCOUNT_ID".into(),
        ));
    }
    if !account_id.bytes().all(|b| b.is_ascii_alphanumeric()) || account_id.len() > 64 {
        return Err(Error::Config("the Cloudflare account id must be letters and digits".into()));
    }
    Ok(account_id.to_owned())
}

/// Checks a name that becomes one URL path segment (index, instance,
/// namespace, database): letters, digits, `-` and `_`.
pub(crate) fn check_segment(what: &str, value: &str) -> Result<String> {
    let valid = !value.is_empty()
        && value.len() <= 256
        && value.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "the {what} `{value}` must be letters, digits, `-` and `_`"
        )));
    }
    Ok(value.to_owned())
}

/// Checks a model id such as `@cf/meta/llama-3.1-8b-instruct`, which goes
/// into the URL path as Python puts it there: its `/` separate segments.
pub(crate) fn check_model(model: &str) -> Result<String> {
    let valid = !model.is_empty()
        && model.len() <= 256
        && model.bytes().all(|b| {
            b.is_ascii_alphanumeric() || matches!(b, b'@' | b'/' | b'-' | b'_' | b'.' | b':')
        })
        && model.split('/').all(|part| !part.is_empty() && part != "." && part != "..");
    if !valid {
        return Err(Error::Config(format!("`{model}` is not a valid Workers AI model id")));
    }
    Ok(model.to_owned())
}

/// A token that must not be empty.
pub(crate) fn check_token(token: &SecretString, message: &str) -> Result<SecretString> {
    let token = token.expose().trim();
    if token.is_empty() {
        return Err(Error::Config(message.to_owned()));
    }
    Ok(SecretString::new(token))
}

/// An environment variable, or `None` when it is unset or empty.
pub(crate) fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// The account id from `CF_ACCOUNT_ID`.
pub(crate) fn account_from_env() -> Result<String> {
    env(crate::ACCOUNT_ID_VARIABLE).ok_or_else(|| {
        Error::Config("a Cloudflare account id must be given, or set in CF_ACCOUNT_ID".into())
    })
}

/// Adds `options.rejectIfBusy` to a request body, keeping other options,
/// like Python's `apply_reject_if_busy`.
pub(crate) fn apply_reject_if_busy(body: &mut Map<String, Value>, reject_if_busy: bool) {
    if !reject_if_busy {
        return;
    }
    let mut options = match body.remove("options") {
        Some(Value::Object(options)) => options,
        _ => Map::new(),
    };
    options.insert("rejectIfBusy".into(), Value::Bool(true));
    body.insert("options".into(), Value::Object(options));
}

/// The `result` of a Cloudflare reply. A reply that says it failed
/// (`"success": false`) becomes an error with its messages.
pub(crate) fn envelope_result(provider: &str, mut reply: Value) -> Result<Value> {
    if reply.get("success").and_then(Value::as_bool) == Some(false) {
        let messages: Vec<String> = reply
            .get("errors")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|e| match (e.get("code"), e.get("message").and_then(Value::as_str)) {
                (Some(code), Some(message)) => format!("{code}: {message}"),
                (_, Some(message)) => message.to_owned(),
                _ => e.to_string(),
            })
            .collect();
        return Err(Error::Provider {
            provider: provider.to_owned(),
            status: None,
            message: if messages.is_empty() {
                "the request failed".into()
            } else {
                messages.join("; ")
            },
            retryable: false,
            retry_after: None,
        });
    }
    Ok(reply.get_mut("result").map(Value::take).unwrap_or(Value::Null))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn writes_json_like_python() {
        let value = json!({"a": [1, "é"], "b": {}});
        assert_eq!(py_json(&value, None), r#"{"a": [1, "\u00e9"], "b": {}}"#);
        assert_eq!(
            py_json(&value, Some(2)),
            "{\n  \"a\": [\n    1,\n    \"\\u00e9\"\n  ],\n  \"b\": {}\n}"
        );
    }

    #[test]
    fn makes_uuids_and_checks_paths() {
        let id = uuid4();
        assert_eq!(id.len(), 36);
        assert_eq!(id.as_bytes()[14], b'4');
        assert!(check_model("@cf/meta/llama-3.1-8b-instruct").is_ok());
        assert!(check_model("@cf/../x").is_err());
        assert!(check_model("a?b").is_err());
        assert!(check_segment("index", "my-index_1").is_ok());
        assert!(check_segment("index", "a/b").is_err());
        assert!(check_account_id("abc123").is_ok());
        assert!(check_account_id("abc/1").is_err());
    }

    #[test]
    fn adds_reject_if_busy() {
        let mut body = Map::new();
        body.insert("options".into(), json!({"x": 1}));
        apply_reject_if_busy(&mut body, true);
        assert_eq!(Value::Object(body), json!({"options": {"x": 1, "rejectIfBusy": true}}));
    }
}
