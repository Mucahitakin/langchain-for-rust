//! Native tool names mapped to the compatible wire names, Python's
//! `deepagents_code.hooks.tools`.

use serde_json::{Map, Value};

use super::models::ToolCallData;

fn select(args: &Map<String, Value>, fields: &[&str]) -> Map<String, Value> {
    fields
        .iter()
        .filter_map(|field| args.get(*field).map(|value| ((*field).to_owned(), value.clone())))
        .collect()
}

/// Python's `isinstance(value, int) and not isinstance(value, bool)`.
fn as_int(value: &Value) -> Option<i128> {
    match value {
        Value::Number(n) if n.is_i64() => n.as_i64().map(i128::from),
        Value::Number(n) if n.is_u64() => n.as_u64().map(i128::from),
        _ => None,
    }
}

fn int_value(value: i128) -> Value {
    i64::try_from(value)
        .map(Value::from)
        .or_else(|_| u64::try_from(value).map(Value::from))
        .unwrap_or_else(|_| Value::from(value as f64))
}

/// Python's `re.escape`.
pub fn re_escape(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len());
    for c in pattern.chars() {
        match c {
            '(' | ')' | '[' | ']' | '{' | '}' | '?' | '*' | '+' | '-' | '|' | '^' | '$' | '\\'
            | '.' | '&' | '~' | '#' | ' ' => {
                out.push('\\');
                out.push(c);
            }
            '\t' => out.push_str("\\\t"),
            '\n' => out.push_str("\\\n"),
            '\r' => out.push_str("\\\r"),
            '\u{0b}' => out.push_str("\\\u{0b}"),
            '\u{0c}' => out.push_str("\\\u{0c}"),
            _ => out.push(c),
        }
    }
    out
}

fn adapt(name: &str, args: &Map<String, Value>) -> Option<(&'static str, Map<String, Value>)> {
    Some(match name {
        "execute" => {
            let mut result = select(args, &["command"]);
            if let Some(timeout) = args.get("timeout") {
                let value =
                    as_int(timeout).map_or_else(|| timeout.clone(), |t| int_value(t * 1000));
                result.insert("timeout".into(), value);
            }
            ("Bash", result)
        }
        "write_file" => ("Write", select(args, &["file_path", "content"])),
        "edit_file" => {
            ("Edit", select(args, &["file_path", "old_string", "new_string", "replace_all"]))
        }
        "read_file" => {
            let mut result = select(args, &["file_path", "limit"]);
            if let Some(offset) = args.get("offset") {
                let value = as_int(offset).map_or_else(|| offset.clone(), |o| int_value(o + 1));
                result.insert("offset".into(), value);
            }
            ("Read", result)
        }
        "glob" => ("Glob", select(args, &["pattern", "path"])),
        "grep" => {
            let mut result = select(args, &["path", "glob", "output_mode"]);
            if let Some(pattern) = args.get("pattern") {
                let value = match pattern {
                    Value::String(text) => Value::String(re_escape(text)),
                    other => other.clone(),
                };
                result.insert("pattern".into(), value);
            }
            if let Some(max) = args.get("max_count") {
                result.insert("head_limit".into(), max.clone());
            }
            ("Grep", result)
        }
        "ls" => ("LS", select(args, &["path"])),
        _ => return None,
    })
}

/// Python's `_MCP_WIRE_RE.fullmatch`: `mcp__.+__.+`.
fn is_mcp_wire(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("mcp__") else { return false };
    if name.contains('\n') {
        return false;
    }
    // `.+__.+`: some `__` with at least one character on each side.
    rest.char_indices().any(|(i, _)| i > 0 && rest[i..].starts_with("__") && rest.len() > i + 2)
}

/// Python's `format_mcp_wire_name`.
pub fn format_mcp_wire_name(server: &str, tool: &str) -> String {
    format!("mcp__{server}__{tool}")
}

/// Python's `to_wire_tool_name`.
pub fn to_wire_tool_name(name: &str, mcp_server: Option<&str>, mcp_tool: Option<&str>) -> String {
    if let (Some(server), Some(tool)) = (mcp_server, mcp_tool) {
        return format_mcp_wire_name(server, tool);
    }
    if is_mcp_wire(name) {
        return name.to_owned();
    }
    if let Some(server) = mcp_server {
        let prefix = format!("{server}_");
        let tool = name.strip_prefix(&prefix).unwrap_or(name);
        return format_mcp_wire_name(server, tool);
    }
    adapt(name, &Map::new()).map_or_else(|| name.to_owned(), |(wire, _)| wire.to_owned())
}

/// Python's `to_wire_tool_input`.
pub fn to_wire_tool_input(name: &str, args: &Map<String, Value>) -> Map<String, Value> {
    adapt(name, args).map_or_else(|| args.clone(), |(_, input)| input)
}

/// Python's `to_wire_call`: `(tool_name, tool_input)`.
pub fn to_wire_call(call: &ToolCallData) -> (String, Map<String, Value>) {
    let name = to_wire_tool_name(&call.name, call.mcp_server.as_deref(), call.mcp_tool.as_deref());
    if call.mcp_server.is_some() || is_mcp_wire(&call.name) {
        return (name, call.args.clone());
    }
    (name, to_wire_tool_input(&call.name, &call.args))
}
