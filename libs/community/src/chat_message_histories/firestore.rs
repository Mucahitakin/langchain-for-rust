//! Conversation histories in Cloud Firestore, like
//! `FirestoreChatMessageHistory` of LangChain JS.

use std::fmt;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result};
pub use langchain_google_vertexai::GoogleCredentials;
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Value, json};

const PROVIDER: &str = "firestore";
const ENDPOINT: &str = "https://firestore.googleapis.com/v1";
const MESSAGES: &str = "messages";
/// Writes per commit, Firestore's limit.
const COMMIT_BATCH: usize = 500;
const MAX_ID_BYTES: usize = 512;

/// The messages of one session as documents of a Firestore subcollection:
/// `{collection}/{session id}/messages/{random id}`, each with the message
/// as a JSON string (`message`) and an integer (`seq`) that orders them.
///
/// Reads and deletes use queries on the subcollection; one call's messages
/// are written in one atomic commit. Requests go to the Firestore REST API
/// with an OAuth token from [`GoogleCredentials`] (the `cloud-platform`
/// scope covers Firestore); tokens are cached, refreshed, and removed from
/// errors.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::chat_message_histories::FirestoreChatMessageHistory;
/// use langchain_core::Message;
/// use langchain_core::chat_history::ChatMessageHistory;
///
/// let history = FirestoreChatMessageHistory::from_env("chat_histories", "user-42")?;
/// history.add_message(Message::human("hello")).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FirestoreChatMessageHistory {
    http: HttpClient,
    /// `projects/{project}/databases/{database}`.
    database: Arc<String>,
    collection: Arc<String>,
    session_id: String,
}

impl fmt::Debug for FirestoreChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FirestoreChatMessageHistory")
            .field("database", &self.database)
            .field("collection", &self.collection)
            .field("session_id", &self.session_id)
            .finish()
    }
}

impl FirestoreChatMessageHistory {
    /// Application Default Credentials (see
    /// [`GoogleCredentials::application_default`]) and the project in
    /// `GOOGLE_CLOUD_PROJECT`, or else the credentials' own project.
    pub fn from_env(collection: &str, session_id: &str) -> Result<Self> {
        let credentials = GoogleCredentials::application_default()?;
        let project = std::env::var("GOOGLE_CLOUD_PROJECT")
            .ok()
            .map(|p| p.trim().to_owned())
            .filter(|p| !p.is_empty())
            .or_else(|| credentials.project_id().map(str::to_owned))
            .ok_or_else(|| Error::Config("GOOGLE_CLOUD_PROJECT is not set".into()))?;
        Self::new(&project, collection, session_id, &credentials)
    }

    /// The history of `session_id` in `collection` of the `(default)`
    /// database of `project`.
    pub fn new(
        project: &str,
        collection: &str,
        session_id: &str,
        credentials: &GoogleCredentials,
    ) -> Result<Self> {
        Self::with_config(project, collection, session_id, credentials, HttpConfig::new(ENDPOINT))
    }

    /// Uses another endpoint or limits, for example the Firestore emulator
    /// or a test server; `config.base_url` is the root of the v1 API.
    pub fn with_config(
        project: &str,
        collection: &str,
        session_id: &str,
        credentials: &GoogleCredentials,
        config: HttpConfig,
    ) -> Result<Self> {
        validate_id("project", project)?;
        validate_id("collection", collection)?;
        validate_id("session id", session_id)?;
        let http = HttpClient::new(PROVIDER, config)?.with_token_source(
            "authorization",
            "Bearer ",
            Arc::new(credentials.clone()),
        );
        Ok(Self {
            http,
            database: Arc::new(format!("projects/{project}/databases/(default)")),
            collection: Arc::new(collection.into()),
            session_id: session_id.into(),
        })
    }

    /// Uses the named database instead of `(default)`.
    pub fn with_database(mut self, database: &str) -> Result<Self> {
        validate_id("database", database)?;
        let project = self
            .database
            .strip_prefix("projects/")
            .and_then(|rest| rest.split('/').next())
            .unwrap_or_default()
            .to_owned();
        self.database = Arc::new(format!("projects/{project}/databases/{database}"));
        Ok(self)
    }

    /// The history of another session in the same collection.
    pub fn session(&self, session_id: &str) -> Result<Self> {
        validate_id("session id", session_id)?;
        Ok(Self { session_id: session_id.into(), ..self.clone() })
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// `projects/{p}/databases/{d}/documents/{collection}/{session}`.
    fn session_document(&self) -> String {
        format!("{}/documents/{}/{}", self.database, self.collection, self.session_id)
    }

    /// The documents of the session in order, with only the named fields.
    async fn query(&self, fields: &[&str]) -> Result<Vec<FirestoreDocument>> {
        let select: Vec<Value> = fields.iter().map(|f| json!({ "fieldPath": f })).collect();
        let body = json!({
            "structuredQuery": {
                "select": { "fields": select },
                "from": [{ "collectionId": MESSAGES }],
                "orderBy": [{ "field": { "fieldPath": "seq" }, "direction": "ASCENDING" }],
            }
        });
        let path = format!("/{}:runQuery", self.session_document());
        let items: Vec<QueryItem> = self.http.post_json(&path, &body).await?;
        Ok(items.into_iter().filter_map(|item| item.document).collect())
    }

    async fn commit(&self, writes: Vec<Value>) -> Result<()> {
        let path = format!("/{}/documents:commit", self.database);
        for batch in writes.chunks(COMMIT_BATCH) {
            self.http.post_json::<Value>(&path, &json!({ "writes": batch })).await?;
        }
        Ok(())
    }
}

/// Firestore ids: 1 to 512 bytes of ASCII letters, digits, `_`, `-` and
/// `.`, not `.`, `..` or `__…__` (which Firestore reserves), so they stay
/// one path segment.
fn validate_id(what: &str, id: &str) -> Result<()> {
    let valid = (1..=MAX_ID_BYTES).contains(&id.len())
        && id != "."
        && id != ".."
        && !(id.starts_with("__") && id.ends_with("__"))
        && id.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "the Firestore {what} must be 1 to {MAX_ID_BYTES} ASCII letters, digits, `_`, `-` \
             or `.`"
        )));
    }
    Ok(())
}

#[derive(Deserialize)]
struct QueryItem {
    document: Option<FirestoreDocument>,
}

#[derive(Deserialize)]
struct FirestoreDocument {
    name: String,
    #[serde(default)]
    fields: serde_json::Map<String, Value>,
}

/// A random document id of 20 letters and digits, as Firestore's clients
/// make.
fn document_id() -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    (0..20).map(|_| char::from(CHARS[fastrand::usize(..CHARS.len())])).collect()
}

#[async_trait]
impl ChatMessageHistory for FirestoreChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        self.query(&["message", "seq"])
            .await?
            .iter()
            .map(|document| {
                let text = document
                    .fields
                    .get("message")
                    .and_then(|v| v.get("stringValue"))
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Parse("a Firestore message has no text".into()))?;
                serde_json::from_str(text)
                    .map_err(|e| Error::Parse(format!("unreadable message in Firestore: {e}")))
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        // Nanoseconds since 1970 fit an int64 until 2262.
        let start = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .and_then(|d| i64::try_from(d.as_nanos()).ok())
            .ok_or_else(|| Error::Config("the system clock is out of range".into()))?;
        let parent = self.session_document();
        let mut writes = Vec::with_capacity(messages.len());
        for (offset, message) in (0_i64..).zip(&messages) {
            let text = serde_json::to_string(message)
                .map_err(|e| Error::InvalidInput(format!("message cannot be encoded: {e}")))?;
            writes.push(json!({
                "update": {
                    "name": format!("{parent}/{MESSAGES}/{}", document_id()),
                    "fields": {
                        "seq": { "integerValue": (start + offset).to_string() },
                        "message": { "stringValue": text },
                    },
                },
                "currentDocument": { "exists": false },
            }));
        }
        if writes.len() > COMMIT_BATCH {
            return Err(Error::InvalidInput(format!(
                "at most {COMMIT_BATCH} messages can be added at once"
            )));
        }
        self.commit(writes).await
    }

    async fn clear(&self) -> Result<()> {
        let writes: Vec<Value> = self
            .query(&["__name__"])
            .await?
            .into_iter()
            .map(|document| json!({ "delete": document.name }))
            .collect();
        self.commit(writes).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn checks_ids() {
        for good in ["chats", "user-42", "a.b_c"] {
            assert!(validate_id("x", good).is_ok(), "{good}");
        }
        for bad in ["", ".", "..", "__x__", "a/b", "a b", "é", &"x".repeat(513)] {
            assert!(validate_id("x", bad).is_err(), "{bad}");
        }
        let id = document_id();
        assert_eq!(id.len(), 20);
        assert_ne!(id, document_id());
    }
}
