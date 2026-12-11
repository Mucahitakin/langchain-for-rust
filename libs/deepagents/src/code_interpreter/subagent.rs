//! Python's `langchain_quickjs._subagent`: the `task()` dispatch id, the
//! `response_schema` checks, and the `{"type": "subagent"}` lifecycle events
//! on the custom stream.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Python's `SUBAGENT_STREAM_EVENT_TYPE`.
pub const SUBAGENT_STREAM_EVENT_TYPE: &str = "subagent";

const SCHEMA_MAX_BYTES: usize = 4096;
const SCHEMA_MAX_DEPTH: usize = 5;
const SCHEMA_MAX_PROPERTIES: usize = 32;
const EVENT_DESCRIPTION_MAX_CHARS: usize = 200;
const EVENT_LABEL_MAX_CHARS: usize = 120;
const EVENT_LABEL_FALLBACK_MAX_CHARS: usize = 60;
const DISPATCH_ID_SALT: &str = "langchain-quickjs-subagent-dispatch-v1";
const DEFAULT_SCHEMA_TITLE: &str = "subagent_response";

/// Python's `json.dumps` with `ensure_ascii`, the given separators, and
/// optionally `sort_keys`.
fn py_dumps(value: &Value, item_sep: &str, key_sep: &str, sort_keys: bool, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match n.as_f64() {
            Some(f) if n.is_f64() && f.fract() == 0.0 && f.abs() < 1e16 => {
                out.push_str(&format!("{f:.1}"));
            }
            _ => out.push_str(&n.to_string()),
        },
        Value::String(s) => py_str(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                py_dumps(item, item_sep, key_sep, sort_keys, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            if sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (i, (key, item)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                py_str(key, out);
                out.push_str(key_sep);
                py_dumps(item, item_sep, key_sep, sort_keys, out);
            }
            out.push('}');
        }
    }
}

/// Python's `ensure_ascii` string encoding: printable ASCII as is, the
/// rest escaped.
fn py_str(text: &str, out: &mut String) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// Python's `_validate_response_schema`.
pub fn validate_response_schema(schema: &Map<String, Value>) -> Result<(), String> {
    let mut serialized = String::new();
    py_dumps(&Value::Object(schema.clone()), ", ", ": ", false, &mut serialized);
    let size = serialized.chars().count();
    if size > SCHEMA_MAX_BYTES {
        return Err(format!(
            "response_schema exceeds {SCHEMA_MAX_BYTES} byte limit ({size} bytes)"
        ));
    }
    fn check(node: &Map<String, Value>, depth: usize, count: &mut usize) -> Result<(), String> {
        if depth > SCHEMA_MAX_DEPTH {
            return Err(format!(
                "response_schema exceeds maximum nesting depth of {SCHEMA_MAX_DEPTH}"
            ));
        }
        if let Some(Value::Object(props)) = node.get("properties") {
            *count += props.len();
            if *count > SCHEMA_MAX_PROPERTIES {
                return Err(format!(
                    "response_schema exceeds maximum of {SCHEMA_MAX_PROPERTIES} properties"
                ));
            }
            for value in props.values() {
                if let Value::Object(child) = value {
                    check(child, depth + 1, count)?;
                }
            }
        }
        if let Some(Value::Object(items)) = node.get("items") {
            check(items, depth + 1, count)?;
        }
        Ok(())
    }
    check(schema, 0, &mut 0)
}

/// Python's `_ensure_schema_title`.
pub fn ensure_schema_title(schema: &Map<String, Value>) -> Map<String, Value> {
    if schema.get("title").and_then(Value::as_str).is_some_and(|t| !t.trim().is_empty()) {
        return schema.clone();
    }
    let mut titled = schema.clone();
    titled.insert("title".into(), DEFAULT_SCHEMA_TITLE.into());
    titled
}

/// Python's `_derive_dispatch_id`: stable across replays of the same eval,
/// random without a parent eval id.
pub fn derive_dispatch_id(
    eval_id: Option<&str>,
    task_tool_name: &str,
    dispatch_ordinal: usize,
    description: &str,
    subagent_type: &str,
    label: Option<&str>,
    response_schema: Option<&Map<String, Value>>,
) -> String {
    let Some(eval_id) = eval_id.filter(|id| !id.is_empty()) else {
        return format!(
            "ptc_{task_tool_name}_{:016x}{:016x}",
            fastrand::u64(..),
            fastrand::u64(..)
        );
    };
    let payload = Value::Array(vec![
        DISPATCH_ID_SALT.into(),
        eval_id.into(),
        task_tool_name.into(),
        dispatch_ordinal.into(),
        subagent_type.into(),
        description.into(),
        label.map_or(Value::Null, Into::into),
        response_schema.map_or(Value::Null, |s| Value::Object(s.clone())),
    ]);
    let mut text = String::new();
    py_dumps(&payload, ",", ":", true, &mut text);
    let digest = Sha256::digest(text.as_bytes());
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    format!("ptc_{task_tool_name}_{}", &hex[..32])
}

/// Python's `_event_label`.
pub fn event_label(label: Option<&str>, description: &str) -> String {
    let explicit =
        label.map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default();
    if !explicit.is_empty() {
        return explicit.chars().take(EVENT_LABEL_MAX_CHARS).collect();
    }
    description
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(EVENT_LABEL_FALLBACK_MAX_CHARS)
        .collect()
}

/// The `start` event.
pub fn start_event(
    id: &str,
    eval_id: Option<&str>,
    subagent_type: &str,
    label: Option<&str>,
    description: &str,
) -> Value {
    let mut event = Map::new();
    event.insert("type".into(), SUBAGENT_STREAM_EVENT_TYPE.into());
    event.insert("phase".into(), "start".into());
    event.insert("id".into(), id.into());
    event.insert("subagent_type".into(), subagent_type.into());
    event.insert("label".into(), event_label(label, description).into());
    event.insert(
        "description".into(),
        description.chars().take(EVENT_DESCRIPTION_MAX_CHARS).collect::<String>().into(),
    );
    if let Some(eval_id) = eval_id {
        event.insert("eval_id".into(), eval_id.into());
    }
    Value::Object(event)
}

/// The `complete` event, or the `error` event when `error` is set.
pub fn finish_event(
    id: &str,
    eval_id: Option<&str>,
    duration_ms: u64,
    error: Option<&str>,
) -> Value {
    let mut event = Map::new();
    event.insert("type".into(), SUBAGENT_STREAM_EVENT_TYPE.into());
    event.insert("phase".into(), if error.is_some() { "error" } else { "complete" }.into());
    event.insert("id".into(), id.into());
    event.insert("duration_ms".into(), duration_ms.into());
    if let Some(error) = error {
        event.insert("error".into(), error.into());
    }
    if let Some(eval_id) = eval_id {
        event.insert("eval_id".into(), eval_id.into());
    }
    Value::Object(event)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn dispatch_id_matches_python() {
        // hashlib.sha256(json.dumps([SALT, "call_1", "task", 0, "general-purpose",
        // "Find ü", None, None], sort_keys=True, separators=(",", ":"))
        // .encode()).hexdigest()[:32]
        let mut text = String::new();
        py_dumps(
            &json!([DISPATCH_ID_SALT, "call_1", "task", 0, "general-purpose", "Find ü", null, {"b": 1, "a": [1.0]}]),
            ",",
            ":",
            true,
            &mut text,
        );
        assert_eq!(
            text,
            r#"["langchain-quickjs-subagent-dispatch-v1","call_1","task",0,"general-purpose","Find \u00fc",null,{"a":[1.0],"b":1}]"#
        );
        let id = derive_dispatch_id(Some("call_1"), "task", 0, "x", "y", None, None);
        assert!(id.starts_with("ptc_task_") && id.len() == "ptc_task_".len() + 32);
        // Python: the digest of `[SALT, "call_1", "task", 0, "y", "x", null, null]`.
        assert_eq!(id, "ptc_task_0694d1264aa38a03c5d4f0670bfb619c");
        assert_ne!(id, derive_dispatch_id(Some("call_1"), "task", 1, "x", "y", None, None));
    }

    #[test]
    fn schema_limits_and_title() {
        let deep = json!({"items": {"items": {"items": {"items": {"items": {"items": {}}}}}}});
        assert_eq!(
            validate_response_schema(deep.as_object().unwrap_or(&Map::new())),
            Err("response_schema exceeds maximum nesting depth of 5".into())
        );
        let titled = ensure_schema_title(&Map::new());
        assert_eq!(titled.get("title"), Some(&json!("subagent_response")));
        assert_eq!(event_label(Some("  "), "a  b\nc"), "a b c");
    }
}
