//! Conversation histories in a MongoDB collection, langchain-mongodb's
//! `MongoDBChatMessageHistory`.

use std::fmt;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::chat_history::ChatMessageHistory;
use langchain_core::messages::{Message, message_from_dict, message_to_dict};
use langchain_core::{Error, Result, SecretString};
use mongodb::bson::{Document as BsonDocument, doc};
use mongodb::error::ErrorKind;
use mongodb::{Client, Collection, IndexModel};

use crate::connect::connect;
use crate::store::convert_error;

/// Database used unless another is set, `DEFAULT_DBNAME`.
pub const DEFAULT_DBNAME: &str = "chat_history";
/// Collection used unless another is set, `DEFAULT_COLLECTION_NAME`.
pub const DEFAULT_COLLECTION_NAME: &str = "message_store";
/// Field holding the session id unless another is set,
/// `DEFAULT_SESSION_ID_KEY`.
pub const DEFAULT_SESSION_ID_KEY: &str = "SessionId";
/// Field holding a message unless another is set, `DEFAULT_HISTORY_KEY`.
pub const DEFAULT_HISTORY_KEY: &str = "History";

/// Options of [`MongoDBChatMessageHistory`], Python's keyword arguments.
#[derive(Debug, Clone)]
pub struct MongoHistoryOptions {
    /// The database, `database_name`.
    pub database_name: String,
    /// The collection, `collection_name`.
    pub collection_name: String,
    /// The field holding the session id, `session_id_key`.
    pub session_id_key: String,
    /// The field holding the message, `history_key`.
    pub history_key: String,
    /// Whether to create an index on the session id field, `create_index`.
    pub create_index: bool,
    /// How many of the most recent messages to read, `history_size`; all
    /// when `None`.
    pub history_size: Option<u64>,
}

impl Default for MongoHistoryOptions {
    fn default() -> Self {
        Self {
            database_name: DEFAULT_DBNAME.into(),
            collection_name: DEFAULT_COLLECTION_NAME.into(),
            session_id_key: DEFAULT_SESSION_ID_KEY.into(),
            history_key: DEFAULT_HISTORY_KEY.into(),
            create_index: true,
            history_size: None,
        }
    }
}

/// The messages of one session in a MongoDB collection, one document per
/// message: `{SessionId: …, History: json.dumps(message_to_dict(message))}`,
/// the layout langchain-mongodb uses, so Python and Rust processes share
/// histories.
///
/// As in Python, a failed write (a `WriteError`) or a failed read (an
/// `OperationFailure`) is logged and not raised: the message is not stored,
/// or the history reads as empty. Other failures, such as a lost
/// connection, are errors.
#[derive(Clone)]
pub struct MongoDBChatMessageHistory {
    collection: Collection<BsonDocument>,
    session_id: String,
    options: MongoHistoryOptions,
    secrets: Vec<SecretString>,
}

impl fmt::Debug for MongoDBChatMessageHistory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBChatMessageHistory")
            .field("session_id", &self.session_id)
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl MongoDBChatMessageHistory {
    /// Connects with `connection_string` and, with `create_index`, creates
    /// the index on the session id field.
    ///
    /// # Errors
    ///
    /// A connection or index error.
    pub async fn connect(
        connection_string: &SecretString,
        session_id: &str,
        options: MongoHistoryOptions,
    ) -> Result<Self> {
        let (client, secrets) = connect(connection_string).await?;
        let mut history = Self::with_client(&client, session_id, options).await?;
        history.secrets = secrets;
        Ok(history)
    }

    /// Uses a client you configured yourself, Python's `client`.
    ///
    /// # Errors
    ///
    /// An index error.
    pub async fn with_client(
        client: &Client,
        session_id: &str,
        options: MongoHistoryOptions,
    ) -> Result<Self> {
        let collection =
            client.database(&options.database_name).collection(&options.collection_name);
        let history =
            Self { collection, session_id: session_id.to_owned(), options, secrets: Vec::new() };
        if history.options.create_index {
            let index =
                IndexModel::builder().keys(doc! {&history.options.session_id_key: 1}).build();
            history.collection.create_index(index).await.map_err(|e| history.error(e))?;
        }
        Ok(history)
    }

    /// The session id.
    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert_error(error, &self.secrets)
    }

    fn filter(&self) -> BsonDocument {
        doc! {&self.options.session_id_key: &self.session_id}
    }

    async fn read(&self) -> std::result::Result<Vec<BsonDocument>, mongodb::error::Error> {
        let skip = match self.options.history_size {
            None => 0,
            Some(size) => {
                let count = self.collection.count_documents(self.filter()).await?;
                count.saturating_sub(size)
            }
        };
        let cursor = self.collection.find(self.filter()).skip(skip).await?;
        cursor.try_collect().await
    }
}

#[async_trait]
impl ChatMessageHistory for MongoDBChatMessageHistory {
    async fn get_messages(&self) -> Result<Vec<Message>> {
        match self.read().await {
            Ok(documents) => documents
                .iter()
                .map(|document| {
                    let key = &self.options.history_key;
                    let text = document.get_str(key).map_err(|_| {
                        Error::Parse(format!("a stored message has no text in `{key}`"))
                    })?;
                    let value = serde_json::from_str(text)
                        .map_err(|e| Error::Parse(format!("a stored message is not JSON: {e}")))?;
                    message_from_dict(&value)
                })
                .collect(),
            Err(error) if matches!(*error.kind, ErrorKind::Command(_)) => {
                tracing::error!(target: "langchain_mongodb", "{}", self.error(error));
                Ok(Vec::new())
            }
            Err(error) => Err(self.error(error)),
        }
    }

    /// One `insert_one` per message, as Python's `add_message` in a loop.
    async fn add_messages(&self, messages: Vec<Message>) -> Result<()> {
        for message in messages {
            let text = serde_json::to_string(&message_to_dict(&message))
                .map_err(|e| Error::InvalidInput(format!("the message cannot be encoded: {e}")))?;
            let record = doc! {
                &self.options.session_id_key: &self.session_id,
                &self.options.history_key: text,
            };
            match self.collection.insert_one(record).await {
                Ok(_) => {}
                Err(error) if matches!(*error.kind, ErrorKind::Write(_)) => {
                    tracing::error!(target: "langchain_mongodb", "{}", self.error(error));
                }
                Err(error) => return Err(self.error(error)),
            }
        }
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        match self.collection.delete_many(self.filter()).await {
            Ok(_) => Ok(()),
            Err(error) if matches!(*error.kind, ErrorKind::Write(_)) => {
                tracing::error!(target: "langchain_mongodb", "{}", self.error(error));
                Ok(())
            }
            Err(error) => Err(self.error(error)),
        }
    }
}
