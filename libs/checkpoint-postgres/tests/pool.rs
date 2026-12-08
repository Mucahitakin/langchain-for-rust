//! Pool settings like Python's `PoolConfig`, against a real database.

#![allow(clippy::unwrap_used)]

mod common;

use std::time::{Duration, Instant};

use langgraph_checkpoint::StoreConfig;
use langgraph_checkpoint_postgres::{
    ConnectOptions, PoolConfig, PostgresSaver, PostgresStore, connect_pool,
};

fn url() -> Option<String> {
    let url = std::env::var(common::URL_VAR).ok().filter(|url| !url.trim().is_empty());
    if url.is_none() {
        eprintln!("skipped: set {} to run the PostgreSQL tests", common::URL_VAR);
    }
    url
}

/// Connections of the database server with this application name.
async fn server_connections(url: &str, application: &str) -> i64 {
    let admin =
        connect_pool(url, &ConnectOptions::default().with_min_connections(0)).await.unwrap();
    let client = admin.get().await.unwrap();
    let row = client
        .query_one(
            "SELECT count(*) FROM pg_stat_activity WHERE application_name = $1",
            &[&application],
        )
        .await
        .unwrap();
    row.get(0)
}

#[tokio::test(flavor = "multi_thread")]
async fn opens_and_keeps_min_size_connections() {
    let Some(url) = url() else { return };
    let application = format!("lg_pool_min_{}", std::process::id());
    let options: ConnectOptions =
        PoolConfig { min_size: 3, max_size: Some(5), ..PoolConfig::default() }
            .with_kwarg("application_name", application.clone())
            .into();
    let pool = connect_pool(&url, &options).await.unwrap();
    let status = pool.status();
    assert_eq!((status.size, status.available, status.max_size), (3, 3, 5));
    assert_eq!(server_connections(&url, &application).await, 3);

    // The parameter reached the session.
    let client = pool.get().await.unwrap();
    let row = client.query_one("SHOW application_name", &[]).await.unwrap();
    assert_eq!(row.get::<_, String>(0), application);
    drop(client);

    // End every connection on the server; the pool drops the broken ones and
    // opens new ones up to the minimum, without being used.
    let admin =
        connect_pool(&url, &ConnectOptions::default().with_min_connections(0)).await.unwrap();
    admin
        .get()
        .await
        .unwrap()
        .execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE application_name = $1",
            &[&application],
        )
        .await
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(10);
    while server_connections(&url, &application).await != 3 || pool.status().size != 3 {
        assert!(Instant::now() < deadline, "the pool was not refilled: {:?}", pool.status());
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    // Closing the pool ends the refilling and its connections.
    pool.close();
    let deadline = Instant::now() + Duration::from_secs(10);
    while server_connections(&url, &application).await != 0 {
        assert!(Instant::now() < deadline, "connections survived close");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn saver_and_store_take_pool_settings() {
    let Some(url) = url() else { return };
    let application = format!("lg_pool_cs_{}", std::process::id());
    let options: ConnectOptions =
        PoolConfig { min_size: 2, max_size: None, ..PoolConfig::default() }
            .with_kwarg("application_name", application.clone())
            .into();
    let saver = PostgresSaver::connect_with(&url, &options).await.unwrap();
    let store = PostgresStore::connect_with(&url, &options, StoreConfig::default()).await.unwrap();
    for pool in [saver.pool(), store.pool()] {
        let status = pool.status();
        assert_eq!((status.size, status.max_size), (2, 2));
    }
    assert_eq!(server_connections(&url, &application).await, 4);
    saver.pool().close();
    store.pool().close();
}
