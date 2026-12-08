//! A throwaway database on the server named by `LANGGRAPH_TEST_MONGODB_URL`.

#![allow(clippy::unwrap_used, dead_code)]

use std::sync::atomic::{AtomicU32, Ordering};

use langgraph_checkpoint_mongodb::{Client, Database};

/// Names the test server.
pub const URL_VAR: &str = "LANGGRAPH_TEST_MONGODB_URL";

/// A database that only this test uses.
pub struct TestDb {
    /// Connected to the server.
    pub client: Client,
    /// Database name.
    pub name: String,
}

impl TestDb {
    /// `None`, after printing a note, when no server is configured.
    pub async fn new() -> Option<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let Some(url) = std::env::var(URL_VAR).ok().filter(|url| !url.trim().is_empty()) else {
            eprintln!("skipped: set {URL_VAR} to run the MongoDB tests");
            return None;
        };
        let client = Client::with_uri_str(url.trim()).await.unwrap();
        let name = format!(
            "lg_test_{}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst),
            langgraph_checkpoint::now_ms() % 1_000_000
        );
        Some(Self { client, name })
    }

    /// The database.
    pub fn database(&self) -> Database {
        self.client.database(&self.name)
    }

    /// Drops the database.
    pub async fn drop_database(self) {
        self.database().drop().await.unwrap();
    }
}
