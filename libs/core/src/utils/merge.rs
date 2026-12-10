//! Merging the dictionaries of streamed chunks, LangChain's
//! `langchain_core.utils._merge`.

use serde_json::{Map, Value};

use crate::utils::python::truthy;
use crate::{Error, Result};

/// Merges `right` into `left` as LangChain's `merge_dicts` does, as chunks'
/// `response_metadata` and `additional_kwargs` are joined:
///
/// - a key only in `right`, or `null` in `left`, takes `right`'s value; a
///   `null` in `right` changes nothing;
/// - strings are concatenated, except equal values of `id`,
///   `output_version` and `model_provider` (kept once) and an `index` that
///   starts with `lc_`;
/// - objects are merged recursively and lists with [`merge_lists`];
/// - equal values are kept once; differing integers are added, except
///   `index`, `created` and `timestamp`, where `right`'s value wins.
///
/// Values of different types, or other values that differ, are an
/// [`Error::Parse`] (Python raises `TypeError`).
pub fn merge_dicts(left: &mut Map<String, Value>, right: Map<String, Value>) -> Result<()> {
    for (key, right_value) in right {
        let Some(left_value) = left.get_mut(&key) else {
            left.insert(key, right_value);
            continue;
        };
        if left_value.is_null() {
            *left_value = right_value;
            continue;
        }
        if right_value.is_null() {
            continue;
        }
        match (left_value, right_value) {
            (Value::String(l), Value::String(r)) => {
                let keep = (key == "index" && l.starts_with("lc_"))
                    || (matches!(key.as_str(), "id" | "output_version" | "model_provider")
                        && *l == r);
                if !keep {
                    l.push_str(&r);
                }
            }
            (Value::Object(l), Value::Object(r)) => merge_dicts(l, r)?,
            (Value::Array(l), Value::Array(r)) => merge_lists(l, r)?,
            (l, r) if *l == r => {}
            (Value::Number(l), Value::Number(r)) => {
                if matches!(key.as_str(), "index" | "created" | "timestamp")
                    && is_integer(l)
                    && is_integer(&r)
                {
                    *l = r;
                } else {
                    *l = add_numbers(&key, l, &r)?;
                }
            }
            (l, r) => {
                return Err(Error::Parse(format!(
                    "cannot merge additional_kwargs or response_metadata: key {key:?} has \
                     {l} and {r}"
                )));
            }
        }
    }
    Ok(())
}

fn add_numbers(
    key: &str,
    l: &serde_json::Number,
    r: &serde_json::Number,
) -> Result<serde_json::Number> {
    if let (Some(a), Some(b)) = (l.as_u64(), r.as_u64()) {
        return Ok(a.saturating_add(b).into());
    }
    if let (Some(a), Some(b)) = (l.as_i64(), r.as_i64()) {
        return Ok(a.saturating_add(b).into());
    }
    Err(Error::Parse(format!(
        "cannot merge additional_kwargs or response_metadata: key {key:?} has values {l} \
         and {r} of an unsupported type"
    )))
}

fn is_integer(n: &serde_json::Number) -> bool {
    n.is_i64() || n.is_u64()
}

/// Whether `id` counts as absent for `merge_lists`: missing, `null` or `""`.
fn id_absent(id: Option<&Value>) -> bool {
    match id {
        None | Some(Value::Null) => true,
        Some(Value::String(s)) => s.is_empty(),
        Some(_) => false,
    }
}

/// `value` without its `type` key; Python's
/// `{k: v for k, v in value.items() if k != "type"}`.
fn without_type(value: &Value) -> Result<Map<String, Value>> {
    let Value::Object(map) = value else {
        return Err(Error::Parse(format!(
            "cannot merge a non_standard block whose value is not an object: {value}"
        )));
    };
    Ok(map.iter().filter(|(k, _)| *k != "type").map(|(k, v)| (k.clone(), v.clone())).collect())
}

/// Appends `right` to `left` as LangChain's `merge_lists` does. An object
/// whose `index` is an integer or a string starting with `lc_` is merged
/// (with [`merge_dicts`]) into the first element of `left` with the same
/// `index` whose `id` is consistent with it (either is missing, `null` or
/// `""`, or both are equal); otherwise it is appended.
///
/// The merged element loses its `type`. A `non_standard` block with a
/// `value` merges that value (without its `type`) into the target's
/// `extras` when the target has another type, or into the target's `value`
/// when the target is `non_standard` too.
pub fn merge_lists(left: &mut Vec<Value>, right: Vec<Value>) -> Result<()> {
    for element in right {
        let Value::Object(e) = element else {
            left.push(element);
            continue;
        };
        let index = match e.get("index") {
            Some(Value::Number(n)) if is_integer(n) => Some(Value::Number(n.clone())),
            Some(Value::String(s)) if s.starts_with("lc_") => Some(Value::String(s.clone())),
            _ => None,
        };
        let target = index.as_ref().and_then(|index| {
            left.iter_mut().filter_map(Value::as_object_mut).find(|l| {
                l.get("index") == Some(index)
                    && (id_absent(l.get("id"))
                        || id_absent(e.get("id"))
                        || l.get("id") == e.get("id"))
            })
        });
        let Some(target) = target else {
            left.push(Value::Object(e));
            continue;
        };
        let left_type = target.get("type").filter(|t| truthy(t)).cloned();
        let new_e = match (left_type, e.get("value")) {
            (Some(left_type), Some(value))
                if e.get("type").and_then(Value::as_str) == Some("non_standard") =>
            {
                let value = Value::Object(without_type(value)?);
                let mut new_e = Map::new();
                if left_type.as_str() == Some("non_standard") {
                    new_e.insert("value".into(), value);
                    if let Some(index) = e.get("index") {
                        new_e.insert("index".into(), index.clone());
                    }
                } else {
                    new_e.insert("extras".into(), value);
                }
                new_e
            }
            _ => {
                let mut e = e;
                e.remove("type");
                e
            }
        };
        merge_dicts(target, new_e)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    fn obj(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap()
    }

    #[test]
    fn merges_like_python() {
        let mut left = obj(json!({
            "model_provider": "openai", "id": "a", "finish_reason": null, "n": 1,
            "nested": {"x": "a"}, "list": [{"index": 0, "text": "a", "type": "t"}],
        }));
        merge_dicts(
            &mut left,
            obj(json!({
                "model_provider": "openai", "id": "a", "finish_reason": "stop", "n": 2,
                "nested": {"x": "b", "y": true}, "list": [{"index": 0, "text": "b", "type": "t"}, {"index": 1}],
                "skip": null,
            })),
        )
        .unwrap();
        assert_eq!(
            Value::Object(left),
            json!({
                "model_provider": "openai", "id": "a", "finish_reason": "stop", "n": 3,
                "nested": {"x": "ab", "y": true},
                "list": [{"index": 0, "text": "ab", "type": "t"}, {"index": 1}],
                "skip": null,
            })
        );
    }

    #[test]
    fn different_types_do_not_merge() {
        let mut left = obj(json!({"a": "x"}));
        assert!(merge_dicts(&mut left, obj(json!({"a": 1}))).is_err());
        let mut left = obj(json!({"a": 1.5}));
        assert!(merge_dicts(&mut left, obj(json!({"a": 2.5}))).is_err());
    }

    #[test]
    fn index_created_and_timestamp_are_last_wins() {
        let mut left = obj(json!({"index": 0, "created": 100, "timestamp": 5, "tokens": 1}));
        merge_dicts(
            &mut left,
            obj(json!({"index": 1, "created": 200, "timestamp": 6, "tokens": 2})),
        )
        .unwrap();
        assert_eq!(
            Value::Object(left),
            json!({"index": 1, "created": 200, "timestamp": 6, "tokens": 3})
        );
    }

    #[test]
    fn merge_lists_matches_python() {
        // `lc_` string indexes merge; other strings are appended.
        let mut left = vec![json!({"index": "lc_txt_0", "type": "text", "text": "a"})];
        merge_lists(
            &mut left,
            vec![
                json!({"index": "lc_txt_0", "type": "text", "text": "b"}),
                json!({"index": "other", "text": "c"}),
                json!({"index": "other", "text": "d"}),
            ],
        )
        .unwrap();
        assert_eq!(
            left,
            vec![
                json!({"index": "lc_txt_0", "type": "text", "text": "ab"}),
                json!({"index": "other", "text": "c"}),
                json!({"index": "other", "text": "d"}),
            ]
        );

        // Inconsistent ids are not merged; missing or empty ids are.
        let mut left = vec![json!({"index": 0, "id": "a", "args": "x"})];
        merge_lists(
            &mut left,
            vec![
                json!({"index": 0, "id": "b", "args": "y"}),
                json!({"index": 0, "id": "", "args": "z"}),
                json!({"index": 0, "args": "w"}),
            ],
        )
        .unwrap();
        assert_eq!(
            left,
            vec![
                json!({"index": 0, "id": "a", "args": "xzw"}),
                json!({"index": 0, "id": "b", "args": "y"}),
            ]
        );

        // non_standard after a standard block goes into extras.
        let mut left = vec![json!({"index": 0, "type": "text", "text": "a"})];
        merge_lists(
            &mut left,
            vec![json!({"index": 0, "type": "non_standard", "value": {"type": "x", "k": 1}})],
        )
        .unwrap();
        assert_eq!(
            left,
            vec![json!({"index": 0, "type": "text", "text": "a", "extras": {"k": 1}})]
        );

        // non_standard + non_standard merges the values.
        let mut left =
            vec![json!({"index": 0, "type": "non_standard", "value": {"type": "x", "s": "a"}})];
        merge_lists(
            &mut left,
            vec![json!({"index": 0, "type": "non_standard", "value": {"type": "x", "s": "b"}})],
        )
        .unwrap();
        assert_eq!(
            left,
            vec![json!({"index": 0, "type": "non_standard", "value": {"type": "x", "s": "ab"}})]
        );
    }
}
