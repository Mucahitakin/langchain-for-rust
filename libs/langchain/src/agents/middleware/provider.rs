//! Helpers for provider-specific request settings.

use langchain_core::ChatRequest;
use serde_json::{Map, Value};

/// Changes the provider's entry of the request's provider options, which
/// starts empty if it is missing or not an object.
pub(super) fn update(
    chat: &mut ChatRequest,
    provider: &str,
    change: impl FnOnce(&mut Map<String, Value>),
) {
    let mut map = match chat.provider_options.remove(provider) {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    };
    change(&mut map);
    chat.provider_options.insert(provider.to_owned(), Value::Object(map));
}

/// Appends values to an array field, replacing anything that is not an array.
pub(super) fn push_all(
    map: &mut Map<String, Value>,
    key: &str,
    values: impl IntoIterator<Item = Value>,
) {
    let field = map.entry(key).or_insert_with(|| Value::Array(Vec::new()));
    if !field.is_array() {
        *field = Value::Array(Vec::new());
    }
    if let Value::Array(items) = field {
        items.extend(values);
    }
}
