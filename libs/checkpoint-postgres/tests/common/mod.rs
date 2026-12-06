//! A throwaway schema in the database named by `LANGGRAPH_TEST_POSTGRES_URL`.

#![allow(clippy::unwrap_used, dead_code)]

use std::sync::atomic::{AtomicU32, Ordering};

use langgraph_checkpoint_postgres::{ConnectOptions, Pool, connect_pool};

pub const URL_VAR: &str = "LANGGRAPH_TEST_POSTGRES_URL";

/// A schema that only this test uses, first on the search path of `pool`.
pub struct TestDb {
    pub pool: Pool,
    admin: Pool,
    schema: String,
}

impl TestDb {
    /// `None`, after printing a note, when no database is configured.
    pub async fn new() -> Option<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let Some(url) = std::env::var(URL_VAR).ok().filter(|url| !url.trim().is_empty()) else {
            eprintln!("skipped: set {URL_VAR} to run the PostgreSQL tests");
            return None;
        };
        let options = ConnectOptions::default().with_max_connections(4);
        let admin = connect_pool(&url, &options).await.unwrap();
        let schema = format!(
            "lg_test_{}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::SeqCst),
            langgraph_checkpoint::now_ms()
        );
        let client = admin.get().await.unwrap();
        // pgvector is installed once per database. Install it in `public`, on
        // every test's search path, so that no test schema owns it and drops
        // it with the schema. Failures (no pgvector, a concurrent install)
        // are fine: the stores then work without it or find it installed.
        let _ = client.batch_execute("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public").await;
        client.batch_execute(&format!("CREATE SCHEMA {schema}")).await.unwrap();
        drop(client);
        let scoped = if url.contains("://") {
            let separator = if url.contains('?') { '&' } else { '?' };
            format!("{url}{separator}options=-c%20search_path%3D{schema}%2Cpublic")
        } else {
            format!("{url} options='-c search_path={schema},public'")
        };
        let pool = connect_pool(&scoped, &options).await.unwrap();
        Some(Self { pool, admin, schema })
    }

    /// Drops the schema and everything in it.
    pub async fn drop_schema(self) {
        self.pool.close();
        let client = self.admin.get().await.unwrap();
        client.batch_execute(&format!("DROP SCHEMA {} CASCADE", self.schema)).await.unwrap();
    }
}
