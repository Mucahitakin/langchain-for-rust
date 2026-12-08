//! The Exa client and request bodies built like `exa_py`'s.

use std::fmt;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde_json::{Map, Value, json};

use crate::{API_KEY_VARIABLE, BASE_URL, BASE_URL_VARIABLE, DEFAULT_MAX_CHARACTERS};

const PROVIDER: &str = "exa";

/// Content options that `exa_py` sends inside `contents`.
const NESTED_CONTENTS_FIELDS: [&str; 12] = [
    "text",
    "summary",
    "highlights",
    "context",
    "subpages",
    "subpage_target",
    "livecrawl",
    "livecrawl_timeout",
    "max_age_hours",
    "snapshot_as_of",
    "filter_empty_results",
    "extras",
];

/// A client of the Exa API with a key.
#[derive(Clone)]
pub(crate) struct ExaClient {
    http: HttpClient,
}

impl fmt::Debug for ExaClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExaClient").finish_non_exhaustive()
    }
}

impl ExaClient {
    pub(crate) fn new(api_key: &SecretString, config: HttpConfig) -> Result<Self> {
        if api_key.expose().trim().is_empty() {
            return Err(Error::Config(
                "the Exa API key is empty; set EXA_API_KEY or pass a key".into(),
            ));
        }
        let http = HttpClient::new(PROVIDER, config)?.with_secret("x-api-key", "", api_key)?;
        Ok(Self { http })
    }

    /// The key from `EXA_API_KEY`, and the endpoint from `EXA_BASE_URL` or
    /// the default one.
    pub(crate) fn env() -> Result<(SecretString, HttpConfig)> {
        let key = SecretString::from_env(API_KEY_VARIABLE)?;
        let base_url = std::env::var(BASE_URL_VARIABLE)
            .ok()
            .map(|url| url.trim().trim_end_matches('/').to_owned())
            .filter(|url| !url.is_empty())
            .unwrap_or_else(|| BASE_URL.to_owned());
        Ok((key, HttpConfig::new(base_url)))
    }

    pub(crate) async fn search(&self, body: &Value) -> Result<Value> {
        self.http.post_json("/search", body).await
    }

    pub(crate) async fn find_similar(&self, body: &Value) -> Result<Value> {
        self.http.post_json("/findSimilar", body).await
    }
}

/// A request body as `exa_py` builds it: `first` (the query or URL), the
/// options that are set, text up to 10 000 characters unless one of
/// `content_keys` is set, content options nested in `contents`, and keys in
/// camelCase.
pub(crate) fn body(
    first: (&str, Value),
    options: Vec<(&str, Option<Value>)>,
    content_keys: &[&str],
) -> Value {
    let mut top = Map::new();
    top.insert(first.0.to_owned(), first.1);
    for (name, value) in options {
        if let Some(value) = value.filter(|v| !v.is_null()) {
            top.insert(name.to_owned(), value);
        }
    }
    if !content_keys.iter().any(|key| top.contains_key(*key)) {
        top.insert("text".into(), json!({"max_characters": DEFAULT_MAX_CHARACTERS}));
    }
    let mut contents = Map::new();
    for field in NESTED_CONTENTS_FIELDS {
        if let Some(value) = top.remove(field) {
            contents.insert(field.to_owned(), value);
        }
    }
    top.insert("contents".into(), Value::Object(contents));
    to_camel_case(Value::Object(top))
}

/// Turns the keys of objects (and of objects inside them, but not inside
/// lists or under `schema`) from snake_case into camelCase, and drops
/// `null` values, as `exa_py`'s `to_camel_case` does.
fn to_camel_case(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(_, v)| !v.is_null())
                .map(|(key, v)| {
                    let v = if key == "schema" || !v.is_object() { v } else { to_camel_case(v) };
                    (snake_to_camel(&key), v)
                })
                .collect(),
        ),
        other => other,
    }
}

/// `max_characters` → `maxCharacters`, with Python's `str.title` on every
/// part after the first.
fn snake_to_camel(key: &str) -> String {
    let mut parts = key.split('_');
    let mut camel = parts.next().unwrap_or_default().to_owned();
    for part in parts {
        let mut previous_is_letter = false;
        for c in part.chars() {
            if previous_is_letter {
                camel.extend(c.to_lowercase());
            } else {
                camel.extend(c.to_uppercase());
            }
            previous_is_letter = c.is_alphabetic();
        }
    }
    camel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_bodies_like_exa_py() {
        let built = body(
            ("query", json!("rust")),
            vec![
                ("num_results", Some(json!(3))),
                ("highlights", Some(json!({"num_sentences": 2, "schema": {"a_b": 1}}))),
                ("livecrawl", Some(json!("always"))),
                ("use_autoprompt", None),
                ("summary", Some(Value::Null)),
            ],
            &["text", "summary", "extras"],
        );
        assert_eq!(
            built,
            json!({
                "query": "rust",
                "numResults": 3,
                "contents": {
                    "text": {"maxCharacters": 10_000},
                    "highlights": {"numSentences": 2, "schema": {"a_b": 1}},
                    "livecrawl": "always",
                },
            })
        );
        let built = body(("url", json!("u")), vec![("text", Some(json!(true)))], &["text"]);
        assert_eq!(built, json!({"url": "u", "contents": {"text": true}}));
        assert_eq!(snake_to_camel("a_b2c_DEF"), "aB2CDef");
    }
}
