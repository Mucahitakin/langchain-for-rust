//! Durable checkpoints and long-term memory in MongoDB. Python packages
//! `langgraph-checkpoint-mongodb` (`MongoDBSaver`, `AsyncMongoDBSaver`) and
//! `langgraph-store-mongodb` (`MongoDBStore`).
//!
//! [`MongoDBSaver`] and [`MongoDBStore`] keep Python's collections, field
//! names and indexes, so that Python and Rust programs can share a
//! database:
//!
//! | Collection (default name)       | Documents                                  |
//! |---------------------------------|--------------------------------------------|
//! | `checkpointing_db.checkpoints`  | one per checkpoint                         |
//! | `checkpointing_db.checkpoint_writes` | one per pending write of a task       |
//! | `checkpointing_db.persistent-store` | one store item                         |
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use langchain_core::SecretString;
//! use langgraph_checkpoint::StoreConfig;
//! use langgraph_checkpoint_mongodb::{MongoDBSaver, MongoDBStore};
//!
//! let uri = SecretString::new("mongodb://localhost:27017");
//! let saver = MongoDBSaver::connect(&uri).await?;
//! let store = MongoDBStore::connect(&uri, StoreConfig::default()).await?;
//! # Ok(())
//! # }
//! ```
//!
//! Rust has only async methods, so one type covers Python's `MongoDBSaver`
//! and `AsyncMongoDBSaver`. Checkpoints, metadata values and writes are
//! stored through a [`Serializer`](langgraph_checkpoint::Serializer),
//! MessagePack by default as in Python; store values are stored as BSON.
//! Integers beyond the signed 64-bit range and keys starting with `$`
//! cannot be stored in BSON documents and are refused with
//! [`Error::InvalidInput`]. Data is not encrypted at rest by this crate;
//! protect the database like the conversations themselves.
//!
//! # Checkpoints of earlier versions
//!
//! Earlier versions of this crate stored a checkpoint as JSON of another
//! format (state, scheduled tasks and joins in one document, without
//! `metadata`) and the progress of each task as one write document without
//! `channel`, and kept a counter per thread in `checkpoint_sequences`.
//! Such checkpoints are converted when read, with their progress documents
//! as pending writes, and are listed and filtered like new ones; nothing is
//! rewritten. Writes stored on them later are added to the converted ones.
//! The `checkpoint_sequences` collection is no longer used and can be
//! dropped.
//!
//! # Testing
//!
//! The tests that need a server read its URI from `LANGGRAPH_TEST_MONGODB_URL`
//! and pass without running when it is unset. `docker-compose.yml` in this
//! crate starts a suitable server.

mod saver;
mod store;

pub use mongodb::{Client, Collection, Database, bson};
pub use saver::{
    DEFAULT_CHECKPOINT_COLLECTION, DEFAULT_DB_NAME, DEFAULT_WRITES_COLLECTION, MongoDBSaver,
    MongoDBSaverOptions,
};
pub use store::{DEFAULT_STORE_COLLECTION, MongoDBStore, NAMESPACE_SEPARATOR};

use langchain_core::{Error, Result, SecretString};
use mongodb::bson::{Bson, Document};
use mongodb::error::{ErrorKind, RETRYABLE_WRITE_ERROR, TRANSIENT_TRANSACTION_ERROR};
use serde_json::{Map, Value};

/// Connects with a connection string. Errors never contain the URI or its
/// password.
async fn open(uri: &SecretString) -> Result<(Client, Vec<SecretString>)> {
    let mut secrets = vec![SecretString::new(uri.expose().trim())];
    secrets.extend(uri_password(uri.expose()).map(SecretString::new));
    let client =
        Client::with_uri_str(uri.expose().trim()).await.map_err(|e| convert(e, &secrets))?;
    Ok((client, secrets))
}

fn uri_password(uri: &str) -> Option<String> {
    let rest = uri.trim().split_once("://")?.1;
    let authority = rest.split(['/', '?']).next()?;
    let userinfo = authority.rsplit_once('@')?.0;
    let password = userinfo.split_once(':')?.1;
    (!password.is_empty()).then(|| password.to_owned())
}

/// Describes a driver error without the secrets in it.
fn convert(error: mongodb::error::Error, secrets: &[SecretString]) -> Error {
    let retryable = error.contains_label(RETRYABLE_WRITE_ERROR)
        || error.contains_label(TRANSIENT_TRANSACTION_ERROR)
        || matches!(
            *error.kind,
            ErrorKind::Io(_)
                | ErrorKind::ServerSelection { .. }
                | ErrorKind::ConnectionPoolCleared { .. }
        );
    let mut message: String = error.to_string().chars().take(2000).collect();
    for secret in secrets.iter().map(SecretString::expose).filter(|s| !s.is_empty()) {
        message = message.replace(secret, "[REDACTED]");
    }
    Error::Transport { message: format!("mongodb: {message}"), retryable }
}

fn corrupt(what: &str) -> Error {
    Error::Parse(format!("stored {what} is not readable"))
}

/// A JSON value as BSON: integers as `Int64`, other numbers as `Double`.
fn to_bson(value: &Value) -> Result<Bson> {
    if let Some(float) = langchain_core::utils::python::non_finite_float(value) {
        return Ok(Bson::Double(float));
    }
    Ok(match value {
        Value::Null => Bson::Null,
        Value::Bool(b) => Bson::Boolean(*b),
        Value::Number(n) => match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => Bson::Int64(i),
            (None, Some(f)) if n.is_f64() && f.is_finite() => Bson::Double(f),
            _ => {
                return Err(Error::InvalidInput(format!(
                    "the number {n} cannot be stored in MongoDB"
                )));
            }
        },
        Value::String(s) => Bson::String(s.clone()),
        Value::Array(items) => Bson::Array(items.iter().map(to_bson).collect::<Result<_>>()?),
        Value::Object(map) => Bson::Document(to_document(map)?),
    })
}

fn to_document(map: &Map<String, Value>) -> Result<Document> {
    let mut document = Document::new();
    for (key, value) in map {
        if key.starts_with('$') || key.contains('\0') {
            return Err(Error::InvalidInput(format!(
                "the key {:?} cannot be stored in MongoDB",
                key.chars().take(64).collect::<String>()
            )));
        }
        document.insert(key.clone(), to_bson(value)?);
    }
    Ok(document)
}

/// BSON written by [`to_bson`] back as JSON.
fn to_json(value: &Bson) -> Result<Value> {
    Ok(match value {
        Bson::Null | Bson::Undefined => Value::Null,
        Bson::Boolean(b) => Value::Bool(*b),
        Bson::Int32(i) => Value::from(*i),
        Bson::Int64(i) => Value::from(*i),
        Bson::Double(f) => langchain_core::utils::python::float_value(*f),
        Bson::String(s) => Value::String(s.clone()),
        Bson::Array(items) => Value::Array(items.iter().map(to_json).collect::<Result<_>>()?),
        Bson::Document(document) => Value::Object(
            document.iter().map(|(k, v)| Ok((k.clone(), to_json(v)?))).collect::<Result<_>>()?,
        ),
        other => other.clone().into_relaxed_extjson(),
    })
}

/// Milliseconds as a BSON date.
fn date(ms: u64) -> Bson {
    Bson::DateTime(mongodb::bson::DateTime::from_millis(i64::try_from(ms).unwrap_or(i64::MAX)))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn json_survives_bson() {
        let value = json!({"a": [1, 1.0, -2.5, null, true, "x"], "b": {"c.d": i64::MIN},
            "f": {"$python_float": "NaN"}});
        assert_eq!(to_json(&to_bson(&value).unwrap()).unwrap(), value);
        assert!(to_bson(&json!(u64::MAX)).is_err());
        assert!(to_bson(&json!({"$where": 1})).is_err());
        assert!(to_bson(&json!({"a": {"$gt": 1}})).is_err());
    }

    #[test]
    fn passwords_are_found() {
        assert_eq!(uri_password("mongodb://u:p%40ss@h/db?x=1").as_deref(), Some("p%40ss"));
        assert_eq!(uri_password("mongodb://h:27017"), None);
    }
}
