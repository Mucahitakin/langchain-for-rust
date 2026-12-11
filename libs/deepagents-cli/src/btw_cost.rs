//! Python's `deepagents_code.btw_cost`: side-question and thread-naming
//! spend, kept in the sessions database (`dcode_btw_costs`) outside the
//! graph's checkpoints. Readers add it to the graph's total; it is never fed
//! back into the graph's recorder or cost channels. A charge whose write
//! fails stays queued (already priced) and is retried by the next settle or
//! load.

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::path::Path;
use std::sync::{LazyLock, Mutex, PoisonError};

use langchain::agents::AgentState;
use rusqlite::{Connection, OptionalExtension};

use crate::cost_tracking::{
    CostBreakdown, merge_cost_breakdowns, prepare_operation_cost, with_thread_scope,
};

/// Python's `_PENDING_COSTS` under `_SETTLEMENT_LOCK`: priced charges per
/// thread whose write has not succeeded yet.
static PENDING: LazyLock<Mutex<HashMap<String, VecDeque<CostBreakdown>>>> =
    LazyLock::new(Mutex::default);

const CREATE: &str = "CREATE TABLE IF NOT EXISTS dcode_btw_costs (thread_id TEXT PRIMARY KEY \
                      NOT NULL, breakdown TEXT NOT NULL)";

fn read_cost(conn: &Connection, thread_id: &str) -> rusqlite::Result<Option<CostBreakdown>> {
    let exists: Option<i64> = conn
        .query_row(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'dcode_btw_costs'",
            [],
            |r| r.get(0),
        )
        .optional()?;
    if exists.is_none() {
        return Ok(None);
    }
    let row: Option<String> = conn
        .query_row("SELECT breakdown FROM dcode_btw_costs WHERE thread_id = ?", [thread_id], |r| {
            r.get(0)
        })
        .optional()?;
    Ok(row.and_then(|text| serde_json::from_str::<CostBreakdown>(&text).ok()))
}

/// Python's `delete_cost`: erases the thread's spend, keeping a tombstone so
/// late completions cannot resurrect it.
///
/// # Errors
///
/// The database error.
pub fn delete_cost(db: &Path, thread_id: &str) -> rusqlite::Result<()> {
    let conn = Connection::open(db)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute(CREATE, [])?;
    conn.execute(
        "INSERT INTO dcode_btw_costs VALUES (?, 'null') ON CONFLICT(thread_id) DO UPDATE SET \
         breakdown = 'null'",
        [thread_id],
    )?;
    Ok(())
}

/// Python's `_persist_cost`: the new subtotal, `None` when nothing was
/// written (no requests, or a deleted thread).
fn persist_cost(
    db: &Path,
    thread_id: &str,
    charge: &CostBreakdown,
) -> rusqlite::Result<Option<CostBreakdown>> {
    if charge.request_count == 0 {
        return Ok(None);
    }
    let mut conn = Connection::open(db)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    let tx = conn.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
    tx.execute(CREATE, [])?;
    let deleted: Option<i64> = tx
        .query_row(
            "SELECT 1 FROM dcode_btw_costs WHERE thread_id = ? AND breakdown = 'null'",
            [thread_id],
            |r| r.get(0),
        )
        .optional()?;
    if deleted.is_some() {
        return Ok(None);
    }
    let previous = read_cost(&tx, thread_id)?.map(|b| b.to_value());
    let total = merge_cost_breakdowns(previous.as_ref(), Some(&charge.to_value()));
    tx.execute(
        "INSERT INTO dcode_btw_costs VALUES (?1, ?2) ON CONFLICT(thread_id) DO UPDATE SET \
         breakdown = excluded.breakdown",
        rusqlite::params![thread_id, langchain_core::utils::python::json_dumps(&total.to_value())],
    )?;
    tx.commit()?;
    Ok(Some(total))
}

/// Python's `_retry_pending_costs`, with the pending map locked.
fn retry_pending(
    pending: &mut HashMap<String, VecDeque<CostBreakdown>>,
    db: &Path,
    thread_id: &str,
) -> Option<CostBreakdown> {
    let mut total = None;
    if let Some(queue) = pending.get_mut(thread_id) {
        while let Some(charge) = queue.front() {
            match persist_cost(db, thread_id, charge) {
                Ok(persisted) => {
                    queue.pop_front();
                    if persisted.is_some() {
                        total = persisted;
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        "Could not save side-request costs; settlement remains pending: {error}"
                    );
                    return total;
                }
            }
        }
    }
    pending.remove(thread_id);
    total
}

/// Python's `load_cost`: retries pending settlements and reads the saved
/// subtotal.
pub fn load_cost(db: &Path, thread_id: &str) -> Option<CostBreakdown> {
    let mut pending = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    retry_pending(&mut pending, db, thread_id);
    drop(pending);
    if !db.exists() {
        return None;
    }
    let conn = Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
    let _ = conn.busy_timeout(std::time::Duration::from_millis(50));
    read_cost(&conn, thread_id).unwrap_or_else(|error| {
        tracing::warn!("Could not read side-request costs: {error}");
        None
    })
}

/// Python's `_settle_cost`.
fn settle_cost(db: &Path, thread_id: &str, charge: CostBreakdown) -> Option<CostBreakdown> {
    let mut pending = PENDING.lock().unwrap_or_else(PoisonError::into_inner);
    pending.entry(thread_id.to_owned()).or_default().push_back(charge);
    retry_pending(&mut pending, db, thread_id)
}

/// Python's `answer_with_cost`: runs a tool-free side request with its own
/// recorder, prices its usage against the thread's checkpoint (`state`,
/// with `_model_spec` as the fallback) and saves it before returning the
/// answer and the saved subtotal.
pub async fn answer_with_cost<T, F: Future<Output = T>>(
    answer: F,
    db: Option<&Path>,
    thread_id: &str,
    state: &AgentState,
) -> (T, Option<CostBreakdown>) {
    // Python's fresh `_SessionCostRecorder`: a scope no graph step drains.
    let scope = format!("\u{0}side:{thread_id}:{}", uuid::Uuid::now_v7());
    let value = with_thread_scope(&scope, answer).await;
    let mut prepared = prepare_operation_cost(state, &scope, ("", ""));
    prepared.commit();
    let charge = prepared.breakdown.clone();
    let Some(db) = db else { return (value, None) };
    let db = db.to_owned();
    let thread = thread_id.to_owned();
    let total = tokio::task::spawn_blocking(move || settle_cost(&db, &thread, charge))
        .await
        .unwrap_or_else(|error| {
            tracing::warn!("Could not save side-request costs: {error}");
            None
        });
    (value, total)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tombstone_blocks_late_charges() {
        let dir = std::env::temp_dir().join(format!("btw-cost-{}", uuid::Uuid::now_v7()));
        let _ = std::fs::create_dir_all(&dir);
        let db = dir.join("sessions.db");
        let mut charge = crate::cost_tracking::empty_cost_breakdown(true);
        charge.request_count = 1;
        charge.priced_request_count = 1;
        charge.total_cost_usd = 0.25;
        let saved = settle_cost(&db, "t", charge.clone());
        assert!(saved.is_some_and(|b| (b.total_cost_usd - 0.25).abs() < 1e-12));
        let again = settle_cost(&db, "t", charge.clone());
        assert!(again.is_some_and(|b| (b.total_cost_usd - 0.5).abs() < 1e-12));
        assert!(delete_cost(&db, "t").is_ok());
        assert!(settle_cost(&db, "t", charge).is_none());
        assert!(load_cost(&db, "t").is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
