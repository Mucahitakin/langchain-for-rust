//! Record managers for the indexing API
//! (`langchain_core::indexing`). Each module is behind its feature.

#[cfg(feature = "sqlite-record-manager")]
pub mod sqlite;

#[cfg(feature = "sqlite-record-manager")]
pub use sqlite::SqliteRecordManager;
