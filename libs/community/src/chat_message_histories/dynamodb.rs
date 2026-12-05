//! Conversation histories in a DynamoDB table, like
//! `DynamoDBChatMessageHistory` of LangChain JS.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::Message;
use langchain_core::{Error, Result};
use langchain_http::aws_sigv4::region_from_env;
pub use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

const PROVIDER: &str = "dynamodb";
const CONTENT_TYPE: &str = "application/x-amz-json-1.0";
const MAX_SESSION_BYTES: usize = 1024;

/// The messages of one session in one DynamoDB item, as a list attribute
/// of JSON strings, oldest first.
///
/// The item's key is `{partition key: session id}` (the partition key
/// attribute is `id` unless set), plus a fixed sort key when the table has
/// one. Appends use `UpdateItem` with `list_append`, so concurrent writers do
/// not overwrite each other; reads are strongly consistent. An item holds at
/// most 400 KB, which bounds the length of one conversation.
///
/// The table must exist. Requests are signed with AWS Signature Version 4;
/// credentials come from `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
/// `AWS_SESSION_TOKEN`, the region from `AWS_REGION`, for
/// [`from_env`](Self::from_env). Secrets are never logged and are removed
/// from errors.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::chat_message_histories::DynamoDBChatMessageHistory;
/// use langchain_core::Message;
/// use langchain_core::chat_history::ChatMessageHistory;
///
/// let history = DynamoDBChatMessageHistory::from_env("chat_histories", "user-42")?;
/// history.add_message(Message::human("hello")).await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct DynamoDBChatMessageHistory {
    http: HttpClient,
    settings: Arc<Settings>,
    session_id: String,
}

#[derive(Debug, Clone)]
struct Settings {
    table: String,
    partition_key: String,
    sort_key: Option<(String, String)>,
    message_attribute: String,
    ttl: Option<(String, Duration)>,
}

impl fmt::Debug for DynamoDBChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DynamoDBChatMessageHistory")
            .field("settings", &self.settings)
            .field("session_id", &self.session_id)
            .finish()
    }
}

impl DynamoDBChatMessageHistory {
    /// The history of `session_id` in `table`, with credentials and region
    /// from the environment.
    pub fn from_env(table: &str, session_id: &str) -> Result<Self> {
        Self::new(table, session_id, AwsCredentials::from_env()?, &region_from_env()?)
    }

    /// The history of `session_id` in `table` of `region`.
    pub fn new(
        table: &str,
        session_id: &str,
        credentials: AwsCredentials,
        region: &str,
    ) -> Result<Self> {
        let signer = SigV4Signer::new(credentials, region, PROVIDER)?;
        let config = HttpConfig::new(format!("https://dynamodb.{region}.amazonaws.com"));
        Self::with_config(table, session_id, signer, config)
    }

    /// Uses another endpoint or limits, for example DynamoDB Local or a
    /// test server; `signer` signs for the endpoint's region.
    pub fn with_config(
        table: &str,
        session_id: &str,
        signer: SigV4Signer,
        config: HttpConfig,
    ) -> Result<Self> {
        validate_name("table", table, 3, 255)?;
        check_session(session_id)?;
        let mut http = HttpClient::new(PROVIDER, config)?;
        // The signer adds the secrets as headers; keep them out of errors too.
        let credentials = signer.credentials().clone();
        http = http.with_redacted(credentials.secret_access_key());
        if let Some(token) = credentials.session_token() {
            http = http.with_redacted(token);
        }
        let http = http.with_signer(Arc::new(signer));
        let settings = Settings {
            table: table.into(),
            partition_key: "id".into(),
            sort_key: None,
            message_attribute: "messages".into(),
            ttl: None,
        };
        Ok(Self { http, settings: Arc::new(settings), session_id: session_id.into() })
    }

    /// The history of another session in the same table.
    pub fn session(&self, session_id: &str) -> Result<Self> {
        check_session(session_id)?;
        Ok(Self { session_id: session_id.into(), ..self.clone() })
    }

    /// Names the partition key attribute (a string), `id` by default.
    pub fn with_partition_key(mut self, name: &str) -> Result<Self> {
        validate_name("attribute", name, 1, 255)?;
        Arc::make_mut(&mut self.settings).partition_key = name.into();
        Ok(self)
    }

    /// For tables with a sort key (a string): its name and the value used
    /// for every item.
    pub fn with_sort_key(mut self, name: &str, value: &str) -> Result<Self> {
        validate_name("attribute", name, 1, 255)?;
        if value.is_empty() {
            return Err(Error::InvalidInput("the sort key value must not be empty".into()));
        }
        Arc::make_mut(&mut self.settings).sort_key = Some((name.into(), value.into()));
        Ok(self)
    }

    /// Names the list attribute holding the messages, `messages` by default.
    pub fn with_message_attribute(mut self, name: &str) -> Result<Self> {
        validate_name("attribute", name, 1, 255)?;
        Arc::make_mut(&mut self.settings).message_attribute = name.into();
        Ok(self)
    }

    /// Sets the attribute `name` to the time `ttl` after each write, in
    /// epoch seconds, for the table's Time to Live setting to act on.
    pub fn with_ttl(mut self, name: &str, ttl: Duration) -> Result<Self> {
        validate_name("attribute", name, 1, 255)?;
        Arc::make_mut(&mut self.settings).ttl = Some((name.into(), ttl));
        Ok(self)
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    fn key(&self) -> Value {
        let mut key = Map::new();
        key.insert(self.settings.partition_key.clone(), json!({ "S": self.session_id }));
        if let Some((name, value)) = &self.settings.sort_key {
            key.insert(name.clone(), json!({ "S": value }));
        }
        Value::Object(key)
    }

    async fn call<R: serde::de::DeserializeOwned>(
        &self,
        operation: &str,
        body: &Value,
    ) -> Result<R> {
        let target = format!("DynamoDB_20120810.{operation}");
        let http = self.http.clone().with_header("x-amz-target", &target)?;
        let bytes = serde_json::to_vec(body)
            .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
        http.post_bytes("/", CONTENT_TYPE, bytes).await
    }
}

fn check_session(session_id: &str) -> Result<()> {
    if session_id.is_empty() || session_id.len() > MAX_SESSION_BYTES {
        return Err(Error::InvalidInput(format!(
            "session ids must be 1 to {MAX_SESSION_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Table names: 3 to 255 of `A-Z a-z 0-9 _ - .`; attribute names are only
/// used through expression placeholders, so any 1 to 255 bytes do.
fn validate_name(what: &str, name: &str, min: usize, max: usize) -> Result<()> {
    let charset_ok = what != "table"
        || name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if !(min..=max).contains(&name.len()) || !charset_ok {
        return Err(Error::InvalidInput(format!(
            "invalid DynamoDB {what} name; see the DynamoDB naming rules"
        )));
    }
    Ok(())
}

#[derive(Deserialize)]
struct GetItemReply {
    #[serde(rename = "Item")]
    item: Option<Map<String, Value>>,
}

#[async_trait]
impl ChatMessageHistory for DynamoDBChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        let body = json!({
            "TableName": self.settings.table,
            "Key": self.key(),
            "ConsistentRead": true,
            "ProjectionExpression": "#m",
            "ExpressionAttributeNames": { "#m": self.settings.message_attribute },
        });
        let reply: GetItemReply = self.call("GetItem", &body).await?;
        let Some(item) = reply.item else { return Ok(Vec::new()) };
        let Some(list) = item.get(&self.settings.message_attribute) else {
            return Ok(Vec::new());
        };
        let bad = || Error::Parse("unexpected message list in DynamoDB".to_owned());
        let entries = list.get("L").and_then(Value::as_array).ok_or_else(bad)?;
        entries
            .iter()
            .map(|entry| {
                let text = entry.get("S").and_then(Value::as_str).ok_or_else(bad)?;
                serde_json::from_str(text)
                    .map_err(|e| Error::Parse(format!("unreadable message in DynamoDB: {e}")))
            })
            .collect()
    }

    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        if messages.is_empty() {
            return Ok(());
        }
        let mut entries = Vec::with_capacity(messages.len());
        for message in &messages {
            let text = serde_json::to_string(message)
                .map_err(|e| Error::InvalidInput(format!("message cannot be encoded: {e}")))?;
            entries.push(json!({ "S": text }));
        }
        let mut names = Map::new();
        names.insert("#m".into(), Value::from(self.settings.message_attribute.as_str()));
        let mut values = Map::new();
        values.insert(":empty".into(), json!({ "L": [] }));
        values.insert(":new".into(), json!({ "L": entries }));
        let mut update = "SET #m = list_append(if_not_exists(#m, :empty), :new)".to_owned();
        if let Some((name, ttl)) = &self.settings.ttl {
            let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            let expires = now.saturating_add(*ttl).as_secs();
            names.insert("#t".into(), Value::from(name.as_str()));
            values.insert(":t".into(), json!({ "N": expires.to_string() }));
            update.push_str(", #t = :t");
        }
        let body = json!({
            "TableName": self.settings.table,
            "Key": self.key(),
            "UpdateExpression": update,
            "ExpressionAttributeNames": names,
            "ExpressionAttributeValues": values,
        });
        self.call::<Value>("UpdateItem", &body).await.map(|_| ())
    }

    async fn clear(&self) -> Result<()> {
        let body = json!({ "TableName": self.settings.table, "Key": self.key() });
        self.call::<Value>("DeleteItem", &body).await.map(|_| ())
    }
}
