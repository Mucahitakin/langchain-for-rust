//! Converting between `Document`s and Pinecone records.

use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};

const MAX_ID_LEN: usize = 512;

/// Pinecone ids are 1 to 512 characters in `\x01`..=`\x7F`.
pub(crate) fn validate_id(id: &str) -> Result<()> {
    if is_valid_id(id) {
        return Ok(());
    }
    Err(Error::InvalidInput(format!(
        "Pinecone ids must be 1 to {MAX_ID_LEN} ASCII characters without NUL, got {:?}",
        shorten(id)
    )))
}

pub(crate) fn is_valid_id(id: &str) -> bool {
    (1..=MAX_ID_LEN).contains(&id.len()) && id.bytes().all(|b| (0x01..=0x7F).contains(&b))
}

/// 128 random bits as hex, so ids from separate processes do not collide.
pub(crate) fn fresh_id() -> String {
    format!("{:032x}", fastrand::u128(..))
}

/// Builds the metadata stored with a vector: the document's own metadata plus
/// its text under `text_key`. Values Pinecone cannot store are rejected rather
/// than dropped, so a round trip never loses data silently.
pub(crate) fn to_pinecone(document: &Document, text_key: &str) -> Result<Map<String, Value>> {
    let mut out = Map::with_capacity(document.metadata.len() + 1);
    for (key, value) in &document.metadata {
        let bad = |why: &str| {
            Error::InvalidInput(format!("metadata key {:?} cannot be stored: {why}", shorten(key)))
        };
        if key.starts_with('$') {
            return Err(bad("keys must not start with `$`"));
        }
        if key == text_key {
            return Err(bad("it is the key that holds the document text"));
        }
        match value {
            Value::String(_) | Value::Bool(_) => {}
            Value::Number(n) if n.as_f64().is_some_and(f64::is_finite) => {}
            Value::Array(items) if items.iter().all(Value::is_string) => {}
            Value::Number(_) => return Err(bad("the number is out of range")),
            Value::Null => return Err(bad("null is not supported")),
            Value::Array(_) => return Err(bad("lists may only contain strings")),
            Value::Object(_) => return Err(bad("nested objects are not supported")),
        }
        out.insert(key.clone(), value.clone());
    }
    out.insert(text_key.to_owned(), Value::String(document.page_content.clone()));
    Ok(out)
}

/// Rebuilds a document from a query match. A record without text (written by
/// another tool, say) keeps its metadata and gets empty content.
pub(crate) fn from_pinecone(
    id: String,
    mut metadata: Map<String, Value>,
    text_key: &str,
) -> Document {
    let page_content = match metadata.remove(text_key) {
        Some(Value::String(text)) => text,
        Some(other) => other.to_string(),
        None => String::new(),
    };
    Document { id: Some(id), page_content, metadata }
}

fn shorten(text: &str) -> String {
    text.chars().take(64).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_ids() {
        for good in ["a", "doc-1", "\x7f", &"x".repeat(512)] {
            assert!(validate_id(good).is_ok(), "{good:?}");
        }
        for bad in ["", "\0", "é", &"x".repeat(513)] {
            assert!(validate_id(bad).is_err(), "{bad:?}");
        }
        let id = fresh_id();
        assert!(is_valid_id(&id));
        assert_ne!(id, fresh_id());
    }

    #[test]
    fn converts_and_rejects_metadata() {
        let doc = Document::new("hello")
            .with_metadata("s", "x")
            .with_metadata("n", 1.5)
            .with_metadata("b", true)
            .with_metadata("l", json!(["a", "b"]));
        let meta = to_pinecone(&doc, "text").unwrap();
        assert_eq!(
            Value::Object(meta.clone()),
            json!({"s": "x", "n": 1.5, "b": true, "l": ["a", "b"], "text": "hello"})
        );
        let back = from_pinecone("i".into(), meta, "text");
        assert_eq!(back, doc.clone().with_id("i"));

        for (key, value) in [
            ("$bad", json!("x")),
            ("text", json!("x")),
            ("null", Value::Null),
            ("obj", json!({"a": 1})),
            ("mixed", json!(["a", 1])),
        ] {
            let doc = Document::new("t").with_metadata(key, value);
            let error = to_pinecone(&doc, "text").unwrap_err().to_string();
            assert!(error.contains(key), "{error}");
        }
    }

    #[test]
    fn tolerates_records_without_text() {
        let doc = from_pinecone("i".into(), Map::new(), "text");
        assert_eq!(doc.page_content, "");
        let doc =
            from_pinecone("i".into(), json!({"text": 3}).as_object().unwrap().clone(), "text");
        assert_eq!(doc.page_content, "3");
    }
}
