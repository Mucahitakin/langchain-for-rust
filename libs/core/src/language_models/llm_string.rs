//! The `llm_string` LangChain Python's chat models give a cache
//! (`BaseChatModel._get_llm_string`), so that a cache can be shared with a
//! Python process.
//!
//! A model class that is LangChain-serializable gives
//! `json.dumps(model.to_json(), sort_keys=True) + "---" +
//! str(sorted({**kwargs, "stop": stop}.items()))` ([`SerializedModel`]).
//! Other classes give `str(sorted(params.items()))` of their invocation
//! parameters ([`params_llm_string`]).

use serde_json::{Map, Value, json};

use crate::messages::python_json_dumps;
use crate::utils::python::{repr_str, repr_value};

/// `_MAX_CLEANUP_DEPTH`
const MAX_CLEANUP_DEPTH: usize = 100;
/// `_LC_ESCAPED_KEY`
const ESCAPED: &str = "__lc_escaped__";

/// A setting kept as `f32`, as the Python float with the same decimal
/// digits: `0.7`, not `0.699999988079071`.
pub fn python_float(value: f32) -> Value {
    value.to_string().parse::<f64>().map_or(Value::Null, Value::from)
}

/// What `to_json()` of a LangChain-serializable chat model holds: the class
/// path and the constructor arguments that differ from their defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct SerializedModel {
    id: Vec<String>,
    kwargs: Map<String, Value>,
}

impl SerializedModel {
    /// A model of `class`, with `namespace` its `get_lc_namespace()`.
    pub fn new(namespace: &[&str], class: &str) -> Self {
        let id = namespace.iter().chain([&class]).map(|part| (*part).to_owned()).collect();
        Self { id, kwargs: Map::new() }
    }

    /// Adds the field `name` (Python's field name, not its alias). `None`
    /// is a field Python leaves out (`_is_field_useful`): one that is not
    /// required, is falsy and equals its default. A truthy value is kept
    /// even at its default. Dicts that look like LangChain objects are
    /// escaped, as `dumpd` does.
    #[must_use]
    pub fn field(mut self, name: &str, value: Option<impl Into<Value>>) -> Self {
        if let Some(value) = value {
            self.kwargs.insert(name.to_owned(), escaped(value.into()));
        }
        self
    }

    /// Adds the secret `name`, written as a reference to the environment
    /// variable `id`; its value is never written. Python writes it only when
    /// the model has a value for it.
    #[must_use]
    pub fn secret(mut self, name: &str, id: &str) -> Self {
        self.kwargs.insert(name.to_owned(), json!({"lc": 1, "type": "secret", "id": [id]}));
        self
    }

    /// The `llm_string` of a call with the keyword arguments `kwargs`.
    /// An empty `stop` is Python's `None`.
    pub fn llm_string(self, kwargs: Map<String, Value>, stop: &[String]) -> String {
        // `RunnableSerializable.to_json` adds the name, by default the class's.
        let mut value = json!({
            "lc": 1,
            "type": "constructor",
            "name": self.id.last(),
            "id": self.id,
            "kwargs": self.kwargs,
        });
        cleanup(&mut value, 1);
        let mut params = kwargs;
        params.insert("stop".into(), stop_value(stop));
        format!("{}---{}", python_json_dumps(&sort_keys(value)), sorted_items(params))
    }
}

/// The `llm_string` of a chat model that is not LangChain-serializable:
/// `params` is its `dict()` (`_identifying_params` and `_type`), `kwargs`
/// the call's keyword arguments, which win. An empty `stop` is `None`.
pub fn params_llm_string(
    params: Map<String, Value>,
    kwargs: Map<String, Value>,
    stop: &[String],
) -> String {
    let mut params = params;
    params.insert("stop".into(), stop_value(stop));
    params.extend(kwargs);
    sorted_items(params)
}

fn stop_value(stop: &[String]) -> Value {
    if stop.is_empty() { Value::Null } else { json!(stop) }
}

/// `str(sorted(params.items()))`. The keys differ, so values never decide
/// the order.
fn sorted_items(params: Map<String, Value>) -> String {
    let mut items: Vec<_> = params.into_iter().collect();
    items.sort_by(|a, b| a.0.cmp(&b.0));
    let items: Vec<_> = items
        .iter()
        .map(|(key, value)| format!("({}, {})", repr_str(key), repr_value(value)))
        .collect();
    format!("[{}]", items.join(", "))
}

/// `_serialize_value` of user data.
fn escaped(value: Value) -> Value {
    match value {
        Value::Object(map)
            if map.contains_key("lc") || (map.len() == 1 && map.contains_key(ESCAPED)) =>
        {
            json!({ ESCAPED: map })
        }
        Value::Object(map) => {
            Value::Object(map.into_iter().map(|(k, v)| (k, escaped(v))).collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(escaped).collect()),
        scalar => scalar,
    }
}

/// `_cleanup_llm_representation`
fn cleanup(value: &mut Value, depth: usize) {
    if depth > MAX_CLEANUP_DEPTH {
        return;
    }
    let Value::Object(map) = value else { return };
    if map.get("type").and_then(Value::as_str) == Some("not_implemented") {
        map.shift_remove("repr");
    }
    map.shift_remove("graph");
    if let Some(Value::Object(kwargs)) = map.get_mut("kwargs") {
        for value in kwargs.values_mut() {
            cleanup(value, depth + 1);
        }
    }
}

/// `sort_keys=True`
fn sort_keys(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.into_iter().map(|(k, v)| (k, sort_keys(v))).collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            Value::Object(entries.into_iter().collect())
        }
        Value::Array(items) => Value::Array(items.into_iter().map(sort_keys).collect()),
        scalar => scalar,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn object(value: Value) -> Map<String, Value> {
        value.as_object().cloned().unwrap_or_default()
    }

    #[test]
    fn serializable_models() {
        let model = SerializedModel::new(&["langchain", "chat_models", "openai"], "ChatOpenAI")
            .field("model_name", Some("gpt-ü"))
            .field("temperature", Some(python_float(0.7)))
            .field("seed", None::<i64>)
            .field("extra_body", Some(json!({"z": 1, "a": {"lc": 1, "graph": 2}})))
            .secret("openai_api_key", "OPENAI_API_KEY");
        let kwargs = object(json!({"tools": [{"b": true, "a": null}], "max_tokens": 5}));
        assert_eq!(
            model.clone().llm_string(kwargs, &["x".to_owned()]),
            concat!(
                r#"{"id": ["langchain", "chat_models", "openai", "ChatOpenAI"], "#,
                r#""kwargs": {"extra_body": {"a": {"__lc_escaped__": {"graph": 2, "lc": 1}}, "#,
                r#""z": 1}, "model_name": "gpt-\u00fc", "openai_api_key": {"id": "#,
                r#"["OPENAI_API_KEY"], "lc": 1, "type": "secret"}, "temperature": 0.7}, "#,
                r#""lc": 1, "name": "ChatOpenAI", "type": "constructor"}---[('max_tokens', 5), ('stop', ['x']), "#,
                r#"('tools', [{'b': True, 'a': None}])]"#,
            )
        );
        assert!(model.llm_string(Map::new(), &[]).ends_with("---[('stop', None)]"));
    }

    #[test]
    fn other_models() {
        let params = object(json!({"model": "m", "temperature": 0.0, "_type": "chat-x"}));
        let kwargs = object(json!({"temperature": python_float(1.0)}));
        assert_eq!(
            params_llm_string(params, kwargs, &[]),
            "[('_type', 'chat-x'), ('model', 'm'), ('stop', None), ('temperature', 1.0)]"
        );
    }

    #[test]
    fn cleanup_follows_nested_kwargs() {
        let mut value = json!({"graph": 1, "kwargs": {
            "a": {"type": "not_implemented", "repr": "X()", "graph": 1},
            "b": {"c": {"graph": 1}},
        }});
        cleanup(&mut value, 1);
        assert_eq!(
            value,
            json!({"kwargs": {"a": {"type": "not_implemented"}, "b": {"c": {"graph": 1}}}})
        );
    }
}
