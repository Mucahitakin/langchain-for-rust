//! Chat message histories, one module per integration, each behind the
//! feature of the same name. All implement
//! `langchain_core::chat_history::ChatMessageHistory`, so they plug into
//! `langchain_core::chat_history::WithMessageHistory`.
//!
//! | Feature            | Type                             | Storage                         |
//! |--------------------|----------------------------------|---------------------------------|
//! | `dynamodb`         | `DynamoDBChatMessageHistory`     | One DynamoDB item per session   |
//! | `file-history`     | `FileChatMessageHistory`         | One JSON file per session       |
//! | `firestore`        | `FirestoreChatMessageHistory`    | A Firestore subcollection       |
//! | `postgres-history` | `PostgresChatMessageHistory`     | Rows of a PostgreSQL table      |
//! | `upstash-redis`    | `UpstashRedisChatMessageHistory` | An Upstash Redis list           |
//!
//! The Redis history is `RedisChatMessageHistory` in `langchain-redis`.
//! Agents normally keep their conversation in a `langgraph` checkpointer
//! instead.

#[cfg(feature = "dynamodb")]
pub mod dynamodb;
#[cfg(feature = "file-history")]
pub mod file;
#[cfg(feature = "firestore")]
pub mod firestore;
#[cfg(feature = "postgres-history")]
pub mod postgres;

#[cfg(feature = "upstash-redis")]
pub use crate::upstash_redis::UpstashRedisChatMessageHistory;
#[cfg(feature = "dynamodb")]
pub use dynamodb::DynamoDBChatMessageHistory;
#[cfg(feature = "file-history")]
pub use file::FileChatMessageHistory;
#[cfg(feature = "firestore")]
pub use firestore::FirestoreChatMessageHistory;
#[cfg(feature = "postgres-history")]
pub use postgres::PostgresChatMessageHistory;
