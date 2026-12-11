//! Conversation threads in `sessions.db`, Python's `deepagents_code.sessions`.

use std::io::Write;
use std::path::Path;

use chrono::{DateTime, Local, NaiveDateTime, TimeZone};
use langgraph::channels::{DeltaChannel, overwrite_value};
use langgraph::{CheckpointConfig, CheckpointSaver};
use langgraph_checkpoint_sqlite::SqliteSaver;
use rusqlite::{Connection, OptionalExtension, params_from_iter};
use serde_json::{Value, json};

use crate::paths::Paths;

/// Threads listed by default, Python's `DEFAULT_THREAD_LIMIT`.
pub const DEFAULT_THREAD_LIMIT: usize = 100;
/// Overrides the limit, Python's `RECENT_THREADS`.
pub const RECENT_THREADS_ENV: &str = "DEEPAGENTS_CODE_RECENT_THREADS";

/// A thread, Python's `ThreadInfo`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadInfo {
    /// Its identifier.
    pub thread_id: String,
    /// The agent it ran with.
    pub agent_name: Option<String>,
    /// Last update, ISO 8601.
    pub updated_at: Option<String>,
    /// Newest checkpoint.
    pub latest_checkpoint_id: Option<String>,
    /// Creation, ISO 8601.
    pub created_at: Option<String>,
    /// Git branch at the time.
    pub git_branch: Option<String>,
    /// Working directory.
    pub cwd: Option<String>,
    /// Its name, if renamed.
    pub thread_name: Option<String>,
    /// Number of messages.
    pub message_count: usize,
    /// The first human message, for `-v`.
    pub initial_prompt: Option<String>,
}

impl ThreadInfo {
    fn to_json(&self, verbose: bool) -> Value {
        let mut map = serde_json::Map::new();
        map.insert("thread_id".into(), json!(self.thread_id));
        map.insert("agent_name".into(), json!(self.agent_name));
        map.insert("updated_at".into(), json!(self.updated_at));
        map.insert("latest_checkpoint_id".into(), json!(self.latest_checkpoint_id));
        map.insert("created_at".into(), json!(self.created_at));
        map.insert("git_branch".into(), json!(self.git_branch));
        map.insert("cwd".into(), json!(self.cwd));
        if let Some(name) = &self.thread_name {
            map.insert("thread_name".into(), json!(name));
        }
        map.insert("message_count".into(), json!(self.message_count));
        if verbose {
            map.insert("initial_prompt".into(), json!(self.initial_prompt));
        }
        Value::Object(map)
    }
}

/// Filters and order of [`list_threads`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThreadFilter {
    /// Only this agent.
    pub agent_name: Option<String>,
    /// Only this branch.
    pub branch: Option<String>,
    /// Only this working directory, compared exactly.
    pub cwd: Option<String>,
    /// `created` or `updated`.
    pub sort_by: String,
    /// At most this many.
    pub limit: usize,
}

fn table_exists(conn: &Connection, table: &str) -> rusqlite::Result<bool> {
    conn.query_row("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [table], |_| Ok(()))
        .optional()
        .map(|row| row.is_some())
}

/// Lists threads from the `checkpoints` table, Python's `list_threads`.
///
/// # Errors
///
/// Database errors, or a `sort_by` other than `updated`/`created`.
pub async fn list_threads(
    db: &Path,
    filter: &ThreadFilter,
    details: bool,
) -> Result<Vec<ThreadInfo>, String> {
    if !db.exists() {
        return Ok(Vec::new());
    }
    let mut threads = {
        let conn = Connection::open(db).map_err(|e| e.to_string())?;
        if !table_exists(&conn, "checkpoints").map_err(|e| e.to_string())? {
            return Ok(Vec::new());
        }
        if filter.sort_by != "updated" && filter.sort_by != "created" {
            return Err(format!(
                "Invalid sort_by '{}'; expected 'updated' or 'created'",
                filter.sort_by
            ));
        }
        let order = if filter.sort_by == "created" { "created_at" } else { "updated_at" };
        let mut wheres = Vec::new();
        let mut args: Vec<String> = Vec::new();
        for (key, value) in [
            ("agent_name", &filter.agent_name),
            ("git_branch", &filter.branch),
            ("cwd", &filter.cwd),
        ] {
            if let Some(value) = value.as_ref().filter(|v| !v.is_empty()) {
                wheres.push(format!("json_extract(metadata, '$.{key}') = ?"));
                args.push(value.clone());
            }
        }
        let where_sql = if wheres.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", wheres.join(" AND "))
        };
        let query = format!(
            "SELECT thread_id, MAX(json_extract(metadata, '$.agent_name')) as agent_name, \
             MAX(json_extract(metadata, '$.updated_at')) as updated_at, MAX(checkpoint_id) as latest_checkpoint_id, \
             MIN(COALESCE(json_extract(metadata, '$.created_at'), json_extract(metadata, '$.updated_at'))) as \
             created_at, MAX(json_extract(metadata, '$.git_branch')) as git_branch, \
             MAX(json_extract(metadata, '$.cwd')) as cwd FROM checkpoints {where_sql} GROUP BY thread_id ORDER BY \
             {order} DESC LIMIT {}",
            filter.limit
        );
        let mut statement = conn.prepare(&query).map_err(|e| e.to_string())?;
        let rows = statement
            .query_map(params_from_iter(args.iter()), |row| {
                Ok(ThreadInfo {
                    thread_id: row.get(0)?,
                    agent_name: row.get(1)?,
                    updated_at: row.get(2)?,
                    latest_checkpoint_id: row.get(3)?,
                    created_at: row.get(4)?,
                    git_branch: row.get(5)?,
                    cwd: row.get(6)?,
                    ..ThreadInfo::default()
                })
            })
            .map_err(|e| e.to_string())?;
        let mut threads = rows.collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
        if table_exists(&conn, "dcode_thread_names").map_err(|e| e.to_string())? {
            for thread in &mut threads {
                thread.thread_name = conn
                    .query_row(
                        "SELECT name FROM dcode_thread_names WHERE thread_id = ?",
                        [&thread.thread_id],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(|e| e.to_string())?;
            }
        }
        threads
    };
    if details && !threads.is_empty() {
        let saver = SqliteSaver::open(db).map_err(|e| e.to_string())?;
        for thread in &mut threads {
            let Ok(Some(tuple)) =
                saver.get_tuple(&CheckpointConfig::new(thread.thread_id.clone())).await
            else {
                continue;
            };
            // `messages` is a delta channel: rebuilt from the nearest
            // snapshot and the writes since, as Python's
            // `_count_messages_from_deltas`.
            let rebuilt = match tuple.checkpoint.channel_values.get("messages") {
                Some(saved) => Some(DeltaChannel::snapshot_value(saved).unwrap_or(saved).clone()),
                None => rebuild_messages(&saver, &tuple.config).await,
            };
            let messages = rebuilt.as_ref().and_then(Value::as_array);
            thread.message_count = messages.map_or(0, Vec::len);
            thread.initial_prompt = messages.and_then(|m| m.iter().find_map(human_text));
        }
    }
    Ok(threads)
}

/// The text of a stored human message.
fn human_text(message: &Value) -> Option<String> {
    let kind = message.get("type").or_else(|| message.get("role")).and_then(Value::as_str)?;
    if kind != "human" && kind != "user" {
        return None;
    }
    match message.get("content")? {
        Value::String(text) => Some(text.clone()),
        Value::Array(blocks) => {
            let text: Vec<&str> =
                blocks.iter().filter_map(|b| b.get("text").and_then(Value::as_str)).collect();
            (!text.is_empty()).then(|| text.join(" "))
        }
        _ => None,
    }
}

/// Whether a thread has checkpoints, Python's `thread_exists`.
pub fn thread_exists(db: &Path, thread_id: &str) -> bool {
    let Ok(conn) = Connection::open(db) else { return false };
    if !db.exists() || !table_exists(&conn, "checkpoints").unwrap_or(false) {
        return false;
    }
    conn.query_row("SELECT 1 FROM checkpoints WHERE thread_id = ? LIMIT 1", [thread_id], |_| Ok(()))
        .optional()
        .is_ok_and(|row| row.is_some())
}

/// Deletes a thread's rows, Python's `delete_thread`: true when checkpoints
/// were removed.
///
/// # Errors
///
/// Database errors.
pub fn delete_thread(db: &Path, thread_id: &str) -> Result<bool, String> {
    if !db.exists() {
        return Ok(false);
    }
    let mut conn = Connection::open(db).map_err(|e| e.to_string())?;
    let db_err = |e: rusqlite::Error| e.to_string();
    // One transaction, as Python's single commit: the side-cost tombstone
    // (Python's `delete_cost`) keeps a late side charge from bringing the
    // deleted spend back.
    let conn = conn.transaction().map_err(db_err)?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS dcode_btw_costs (thread_id TEXT PRIMARY KEY NOT NULL, \
         breakdown TEXT NOT NULL)",
        [],
    )
    .map_err(db_err)?;
    conn.execute(
        "INSERT INTO dcode_btw_costs VALUES (?, 'null') ON CONFLICT(thread_id) DO UPDATE SET \
         breakdown = 'null'",
        [thread_id],
    )
    .map_err(db_err)?;
    for table in ["dcode_btw_prompts", "dcode_thread_names", "dcode_thread_message_counts"] {
        if table_exists(&conn, table).map_err(db_err)? {
            conn.execute(&format!("DELETE FROM {table} WHERE thread_id = ?"), [thread_id])
                .map_err(db_err)?;
        }
    }
    let mut deleted = false;
    if table_exists(&conn, "checkpoints").map_err(db_err)? {
        deleted = conn
            .execute("DELETE FROM checkpoints WHERE thread_id = ?", [thread_id])
            .map_err(db_err)?
            > 0;
        if table_exists(&conn, "writes").map_err(db_err)? {
            conn.execute("DELETE FROM writes WHERE thread_id = ?", [thread_id]).map_err(db_err)?;
        }
    }
    conn.commit().map_err(db_err)?;
    Ok(deleted)
}

/// The thread limit, Python's `get_thread_limit`.
pub fn thread_limit(env: &crate::env::Env) -> usize {
    env.get(RECENT_THREADS_ENV)
        .and_then(|raw| raw.trim().parse::<i64>().ok())
        .map_or(DEFAULT_THREAD_LIMIT, |n| usize::try_from(n.max(1)).unwrap_or(1))
}

fn parse_local(iso: &str) -> Option<DateTime<Local>> {
    if let Ok(dt) = DateTime::parse_from_rfc3339(iso) {
        return Some(dt.with_timezone(&Local));
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f%:z", "%Y-%m-%d %H:%M:%S%.f%:z"] {
        if let Ok(dt) = DateTime::parse_from_str(iso, format) {
            return Some(dt.with_timezone(&Local));
        }
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M", "%Y-%m-%d"] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(iso, format) {
            return Local.from_local_datetime(&naive).earliest();
        }
    }
    None
}

/// `dec 05, 6:10pm`, Python's `format_timestamp`.
pub fn format_timestamp(iso: Option<&str>) -> String {
    let Some(dt) = iso.filter(|s| !s.is_empty()).and_then(parse_local) else {
        return String::new();
    };
    let hour = dt.format("%I").to_string().parse::<u32>().unwrap_or(12);
    format!("{}, {}:{}", dt.format("%b %d"), hour, dt.format("%M%p")).to_lowercase()
}

/// `5m ago`, Python's `format_relative_timestamp`.
pub fn format_relative_timestamp(iso: Option<&str>, now: DateTime<Local>) -> String {
    let Some(dt) = iso.filter(|s| !s.is_empty()).and_then(parse_local) else {
        return String::new();
    };
    let seconds = (now - dt).num_seconds();
    if seconds < 0 {
        return "just now".into();
    }
    if seconds < 60 {
        return format!("{seconds}s ago");
    }
    let minutes = seconds / 60;
    if minutes < 60 {
        return format!("{minutes}m ago");
    }
    let hours = minutes / 60;
    if hours < 24 {
        return format!("{hours}h ago");
    }
    let days = hours / 24;
    if days < 30 {
        return format!("{days}d ago");
    }
    if days < 365 {
        return format!("{}mo ago", days / 30);
    }
    format!("{}y ago", days / 365)
}

/// A path under the home directory with `~`, Python's `format_path`.
pub fn format_path(path: Option<&str>, home: Option<&Path>) -> String {
    let Some(path) = path.filter(|p| !p.is_empty()) else { return String::new() };
    if let Some(home) = home {
        let home = home.display().to_string();
        if path == home {
            return "~".into();
        }
        if let Some(rest) = path.strip_prefix(&format!("{home}/")) {
            return format!("~/{rest}");
        }
    }
    path.to_owned()
}

/// Options of `threads list`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ListOptions {
    /// The filters, order and limit.
    pub filter: ThreadFilter,
    /// Show all columns.
    pub verbose: bool,
    /// Relative timestamps.
    pub relative: bool,
    /// `--json`.
    pub json: bool,
}

/// `threads list`, Python's `list_threads_command`.
///
/// # Errors
///
/// Database and output errors.
pub async fn list_threads_command(
    paths: &Paths,
    options: &ListOptions,
    out: &mut (dyn Write + Send),
) -> Result<(), String> {
    let db = paths.sessions_file();
    let threads = list_threads(&db, &options.filter, true).await?;
    let io = |e: std::io::Error| e.to_string();
    if options.json {
        let data: Vec<Value> = threads.iter().map(|t| t.to_json(options.verbose)).collect();
        return crate::output::write_json(out, "threads list", Value::Array(data)).map_err(io);
    }
    let filter = &options.filter;
    let mut parts = Vec::new();
    if let Some(agent) = filter.agent_name.as_ref().filter(|s| !s.is_empty()) {
        parts.push(format!("agent '{agent}'"));
    }
    if let Some(branch) = filter.branch.as_ref().filter(|s| !s.is_empty()) {
        parts.push(format!("branch '{branch}'"));
    }
    if let Some(cwd) = filter.cwd.as_ref().filter(|s| !s.is_empty()) {
        parts.push(format!("cwd '{cwd}'"));
    }
    if threads.is_empty() {
        if parts.is_empty() {
            writeln!(out, "No threads found.").map_err(io)?;
        } else {
            writeln!(out, "No threads found for {}.", parts.join(" and ")).map_err(io)?;
        }
        if filter.cwd.as_ref().is_some_and(|c| !c.is_empty()) {
            let unfiltered =
                list_threads(&db, &ThreadFilter { cwd: None, ..filter.clone() }, false).await?;
            let legacy =
                unfiltered.iter().filter(|t| t.cwd.as_ref().is_none_or(String::is_empty)).count();
            if legacy > 0 {
                let (verb, them) = if legacy == 1 { (" has", "it") } else { ("s have", "them") };
                writeln!(
                    out,
                    "{legacy} older thread{verb} no cwd metadata; run without --cwd to see {them}."
                )
                .map_err(io)?;
            }
        }
        writeln!(out, "Start a conversation with: deepagents").map_err(io)?;
        return Ok(());
    }
    let title_filter =
        if parts.is_empty() { String::new() } else { format!(" for {}", parts.join(" and ")) };
    let title =
        format!("Recent Threads{title_filter} (last {}, by {})", filter.limit, filter.sort_by);
    let now = Local::now();
    let fmt = |iso: Option<&String>| {
        if options.relative {
            format_relative_timestamp(iso.map(String::as_str), now)
        } else {
            format_timestamp(iso.map(String::as_str))
        }
    };
    let mut header = vec!["Thread ID", "Name", "Agent", "Messages"];
    if options.verbose {
        header.push("Created");
    }
    header.push(if filter.sort_by == "updated" { "Updated" } else { "Last Used" });
    if options.verbose {
        header.extend(["Branch", "Location", "Prompt"]);
    }
    let mut rows: Vec<Vec<String>> = Vec::new();
    for t in &threads {
        let mut row = vec![
            t.thread_id.clone(),
            truncate(t.thread_name.clone().unwrap_or_default(), 50),
            t.agent_name.clone().filter(|a| !a.is_empty()).unwrap_or_else(|| "unknown".into()),
            t.message_count.to_string(),
        ];
        if options.verbose {
            row.push(fmt(t.created_at.as_ref()));
        }
        row.push(fmt(t.updated_at.as_ref()));
        if options.verbose {
            let mut prompt = t
                .initial_prompt
                .clone()
                .unwrap_or_default()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if prompt.chars().count() > 40 {
                prompt = prompt.chars().take(37).collect::<String>() + "...";
            }
            row.push(t.git_branch.clone().unwrap_or_default());
            row.push(format_path(t.cwd.as_deref(), paths.launch_home.as_deref()));
            row.push(prompt);
        }
        rows.push(row);
    }
    writeln!(out).map_err(io)?;
    write_table(out, &title, &header, &rows).map_err(io)?;
    if threads.len() >= filter.limit {
        writeln!(
            out,
            "Showing last {} threads. Override with -n/--limit or {RECENT_THREADS_ENV}.",
            filter.limit
        )
        .map_err(io)?;
    }
    writeln!(out).map_err(io)
}

fn truncate(text: String, max: usize) -> String {
    if text.chars().count() <= max {
        text
    } else {
        text.chars().take(max - 1).collect::<String>() + "…"
    }
}

/// A plain-text table; Python draws it with `rich.table.Table`.
fn write_table(
    out: &mut dyn Write,
    title: &str,
    header: &[&str],
    rows: &[Vec<String>],
) -> std::io::Result<()> {
    let mut widths: Vec<usize> = header.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }
    let line = |cells: &[String]| {
        cells
            .iter()
            .enumerate()
            .map(|(i, c)| format!("{c:<w$}", w = widths[i]))
            .collect::<Vec<_>>()
            .join("  ")
    };
    writeln!(out, "{title}")?;
    writeln!(
        out,
        "{}",
        line(&header.iter().map(|h| (*h).to_owned()).collect::<Vec<_>>()).trim_end()
    )?;
    for row in rows {
        writeln!(out, "{}", line(row).trim_end())?;
    }
    Ok(())
}

/// `threads delete`, Python's `delete_thread_command`. Returns the exit code.
///
/// # Errors
///
/// Database and output errors.
pub fn delete_thread_command(
    paths: &Paths,
    offload: (&crate::env::Env, &Path),
    thread_id: &str,
    dry_run: bool,
    json_output: bool,
    out: &mut dyn Write,
) -> Result<i32, String> {
    let db = paths.sessions_file();
    let io = |e: std::io::Error| e.to_string();
    if dry_run {
        let exists = thread_exists(&db, thread_id);
        if json_output {
            crate::output::write_json(
                out,
                "threads delete",
                json!({"thread_id": thread_id, "exists": exists, "dry_run": true}),
            )
            .map_err(io)?;
            return Ok(0);
        }
        if exists {
            writeln!(out, "Would delete thread '{thread_id}'.").map_err(io)?;
        } else {
            writeln!(out, "Thread '{thread_id}' not found. Nothing to delete.").map_err(io)?;
        }
        writeln!(out, "No changes made.").map_err(io)?;
        return Ok(0);
    }
    let deleted = delete_thread(&db, thread_id)?;
    // Python's `delete_thread` ends with `delete_offloaded_history`.
    crate::offload::delete_offloaded_history(paths, offload.0, offload.1, thread_id);
    if json_output {
        crate::output::write_json(
            out,
            "threads delete",
            json!({"thread_id": thread_id, "deleted": deleted}),
        )
        .map_err(io)?;
        return Ok(0);
    }
    if deleted {
        writeln!(out, "Thread '{thread_id}' deleted.").map_err(io)?;
    } else {
        writeln!(out, "Thread '{thread_id}' not found or already deleted.").map_err(io)?;
    }
    Ok(0)
}

/// The agent a thread ran with, Python's `get_thread_agent`.
pub fn thread_agent(db: &Path, thread_id: &str) -> Option<String> {
    let conn = Connection::open(db).ok()?;
    conn.query_row(
        "SELECT json_extract(metadata, '$.agent_name') FROM checkpoints WHERE thread_id = ? AND \
         json_extract(metadata, '$.agent_name') IS NOT NULL ORDER BY checkpoint_id DESC LIMIT 1",
        [thread_id],
        |row| row.get::<_, Option<String>>(0),
    )
    .ok()
    .flatten()
}

/// The newest thread, of an agent if given, Python's `get_most_recent`.
pub fn most_recent_thread(db: &Path, agent_name: Option<&str>) -> Option<String> {
    if !db.exists() {
        return None;
    }
    let conn = Connection::open(db).ok()?;
    match agent_name {
        Some(agent) => conn
            .query_row(
                "SELECT thread_id FROM checkpoints WHERE json_extract(metadata, '$.agent_name') = ? ORDER BY \
                 checkpoint_id DESC LIMIT 1",
                [agent],
                |row| row.get(0),
            )
            .ok(),
        None => conn.query_row("SELECT thread_id FROM checkpoints ORDER BY checkpoint_id DESC LIMIT 1", [], |row| row.get(0)).ok(),
    }
}

/// The `messages` of a checkpoint that does not store them: the nearest
/// stored value with the writes since folded in.
async fn rebuild_messages(saver: &SqliteSaver, config: &CheckpointConfig) -> Option<Value> {
    let channel = "messages".to_owned();
    let mut history =
        saver.get_delta_channel_history(config, std::slice::from_ref(&channel)).await.ok()?;
    let history = history.remove(&channel)?;
    let mut base = history.seed.as_ref().map_or(Value::Array(Vec::new()), |seed| {
        DeltaChannel::snapshot_value(seed).unwrap_or(seed).clone()
    });
    let mut writes = Vec::new();
    for (_, _, value) in history.writes {
        if let Some(overwrite) = overwrite_value(&value) {
            base = if overwrite.is_null() { Value::Array(Vec::new()) } else { overwrite.clone() };
            writes.clear();
        } else {
            writes.push(value);
        }
    }
    if writes.is_empty() {
        return Some(base);
    }
    langgraph::messages_delta_reducer_json(base, writes).ok()
}

/// Thread ids starting with `prefix`, Python's `find_similar_threads`.
pub fn find_similar_threads(db: &Path, prefix: &str, limit: usize) -> Vec<String> {
    let Ok(conn) = Connection::open(db) else { return Vec::new() };
    if !db.exists() || !table_exists(&conn, "checkpoints").unwrap_or(false) {
        return Vec::new();
    }
    let Ok(mut stmt) = conn.prepare(
        "SELECT DISTINCT thread_id FROM checkpoints WHERE thread_id LIKE ? ORDER BY thread_id \
         LIMIT ?",
    ) else {
        return Vec::new();
    };
    let limit = i64::try_from(limit).unwrap_or(i64::MAX);
    stmt.query_map(rusqlite::params![format!("{prefix}%"), limit], |row| row.get::<_, String>(0))
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
}

/// The newest thread of `agent_name` other than `exclude`, Python's
/// `get_most_recent(agent_name, exclude_thread_id=...)`.
pub fn most_recent_thread_excluding(db: &Path, agent_name: &str, exclude: &str) -> Option<String> {
    if !db.exists() {
        return None;
    }
    let conn = Connection::open(db).ok()?;
    conn.query_row(
        "SELECT thread_id FROM checkpoints WHERE json_extract(metadata, '$.agent_name') = ? AND \
         thread_id != ? ORDER BY checkpoint_id DESC LIMIT 1",
        [agent_name, exclude],
        |row| row.get(0),
    )
    .ok()
}

/// Threads newest first, of an agent if given, Python's
/// `get_recent_thread_ids`.
pub fn recent_thread_ids(db: &Path, agent_name: Option<&str>) -> Vec<String> {
    if !db.exists() {
        return Vec::new();
    }
    let Ok(conn) = Connection::open(db) else { return Vec::new() };
    let Ok(mut stmt) = conn.prepare(
        "SELECT thread_id FROM checkpoints WHERE (?1 IS NULL OR json_extract(metadata, \
         '$.agent_name') = ?1) GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC",
    ) else {
        return Vec::new();
    };
    stmt.query_map([agent_name], |row| row.get::<_, String>(0))
        .map(|rows| rows.filter_map(Result::ok).collect())
        .unwrap_or_default()
}
