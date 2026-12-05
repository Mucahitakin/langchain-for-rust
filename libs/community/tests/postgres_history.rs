//! The PostgreSQL chat message history against the database named by
//! `LANGCHAIN_TEST_POSTGRES_URL`. Skipped when unset.

#![cfg(feature = "postgres-history")]
#![allow(clippy::unwrap_used)]

use langchain_community::chat_message_histories::postgres::{
    ConnectOptions, PostgresChatMessageHistory, connect_pool,
};
use langchain_core::Message;
use langchain_core::chat_history::ChatMessageHistory;

const URL_VAR: &str = "LANGCHAIN_TEST_POSTGRES_URL";

#[tokio::test]
async fn appends_reads_and_clears() {
    let Ok(url) = std::env::var(URL_VAR) else {
        eprintln!("skipped: set {URL_VAR} to run the PostgreSQL history tests");
        return;
    };
    let pool =
        connect_pool(&url, &ConnectOptions::default().with_max_connections(2)).await.unwrap();
    let table = format!("lc_test_history_{}", std::process::id());
    let base = PostgresChatMessageHistory::new(pool, "unused").unwrap().with_table(&table).unwrap();
    let history = base.session("s1").unwrap();
    let other = base.session("s2").unwrap();
    // The table is created on first use, once, even by concurrent sessions.
    let (a, b) = tokio::join!(
        history.add_messages(vec![Message::human("hi"), Message::ai("hello")]),
        other.add_message(Message::human("other")),
    );
    a.unwrap();
    b.unwrap();
    history.add_message(Message::human("again")).await.unwrap();
    let texts: Vec<String> =
        history.get_messages().await.unwrap().iter().map(Message::text).collect();
    assert_eq!(texts, ["hi", "hello", "again"]);
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    history.clear().await.unwrap();
    assert!(history.get_messages().await.unwrap().is_empty());
    assert_eq!(other.get_messages().await.unwrap().len(), 1);
    assert!(history.add_message(Message::human("nul \u{0}")).await.is_err());
    let client = base.pool().get().await.unwrap();
    client.batch_execute(&format!("DROP TABLE \"{table}\"")).await.unwrap();
}
