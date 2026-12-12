//! Machine-readable output, Python's `deepagents_code.output`.

use std::io::Write;

use serde_json::Value;

/// JSON as Python's `json.dumps` writes it by default: `", "` and `": "`
/// separators and non-ASCII characters escaped.
pub fn py_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(value, &mut out);
    out
}

fn write_value(value: &Value, out: &mut String) {
    if langchain_core::utils::python::non_finite_float(value).is_some() {
        out.push_str(&langchain_core::utils::python::json_dumps(value));
        return;
    }
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => write_str(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_str(key, out);
                out.push_str(": ");
                write_value(item, out);
            }
            out.push('}');
        }
    }
}

fn write_str(text: &str, out: &mut String) {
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
            c if (c as u32) < 0x20 || (c as u32) > 0x7f => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Writes `{"schema_version": 1, "command": ..., "data": ...}` and a
/// newline, Python's `write_json`.
///
/// # Errors
///
/// When the output cannot be written.
pub fn write_json(out: &mut dyn Write, command: &str, data: Value) -> std::io::Result<()> {
    let mut envelope = serde_json::Map::new();
    envelope.insert("schema_version".into(), Value::from(1));
    envelope.insert("command".into(), Value::from(command));
    envelope.insert("data".into(), data);
    writeln!(out, "{}", py_dumps(&Value::Object(envelope)))?;
    out.flush()
}
