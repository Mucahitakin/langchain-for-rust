//! Versioned schema changes.

use deadpool_postgres::{Object, Transaction};
use langchain_core::{Error, Result};

use crate::database;

/// Serializes `setup` across processes; an arbitrary constant.
const LOCK: i64 = 0x6c67_5f72_735f_6d67;

const TABLE: &str = "CREATE TABLE IF NOT EXISTS langgraph_migrations (
    component TEXT NOT NULL,
    version INTEGER NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (component, version)
)";

/// Starts a transaction that holds the migration lock until it ends, so
/// that one `setup` at a time changes tables, whichever process runs it.
pub(crate) async fn lock(client: &mut Object) -> Result<Transaction<'_>> {
    let transaction = client.transaction().await.map_err(database)?;
    transaction.execute("SELECT pg_advisory_xact_lock($1)", &[&LOCK]).await.map_err(database)?;
    Ok(transaction)
}

/// [`lock`], then creates `langgraph_migrations` if needed.
pub(crate) async fn begin(client: &mut Object) -> Result<Transaction<'_>> {
    let transaction = lock(client).await?;
    transaction.batch_execute(TABLE).await.map_err(database)?;
    Ok(transaction)
}

/// Applies the steps of `component` not applied yet; step `i` is version
/// `i + 1`. Steps are never edited once released, only appended.
pub(crate) async fn apply(
    transaction: &Transaction<'_>,
    component: &str,
    steps: &[&str],
) -> Result<()> {
    let applied: i32 = transaction
        .query_one(
            "SELECT COALESCE(MAX(version), 0) FROM langgraph_migrations WHERE component = $1",
            &[&component],
        )
        .await
        .map_err(database)?
        .try_get(0)
        .map_err(database)?;
    let applied = usize::try_from(applied).unwrap_or(0);
    if applied > steps.len() {
        return Err(Error::InvalidInput(format!(
            "the {component} tables were created by a newer version (schema {applied})"
        )));
    }
    for (index, step) in steps.iter().enumerate().skip(applied) {
        let version = i32::try_from(index + 1).unwrap_or(i32::MAX);
        transaction.batch_execute(step).await.map_err(database)?;
        transaction
            .execute(
                "INSERT INTO langgraph_migrations (component, version) VALUES ($1, $2)",
                &[&component, &version],
            )
            .await
            .map_err(database)?;
    }
    Ok(())
}

/// Applies `steps` in their own transaction.
pub(crate) async fn migrate(client: &mut Object, component: &str, steps: &[&str]) -> Result<()> {
    let transaction = begin(client).await?;
    apply(&transaction, component, steps).await?;
    transaction.commit().await.map_err(database)
}
