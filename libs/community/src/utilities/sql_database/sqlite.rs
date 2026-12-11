//! The SQLite side of `SQLDatabase`, on `rusqlite`: the catalog read as
//! SQLAlchemy's SQLite dialect reads it, and values and errors as Python's
//! `sqlite3` gives them.

use std::sync::{Arc, Mutex};

use langchain_core::{Error, Result};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, ErrorCode};

use super::sqlite_ddl as ddl;
use super::value::PyValue;
use super::{Column, ForeignKey, Index, Rows, SampleKind, Table, quote};

#[derive(Clone)]
pub(crate) struct Sqlite {
    connection: Arc<Mutex<Connection>>,
}

fn config(error: rusqlite::Error) -> Error {
    Error::Config(format!("sqlite: {error}"))
}

fn plain(message: String) -> Error {
    Error::Transport { message, retryable: false }
}

fn storage(error: rusqlite::Error) -> Error {
    Error::Transport { message: format!("sqlite: {error}"), retryable: false }
}

impl Sqlite {
    pub(crate) fn new(connection: Connection) -> Self {
        Self { connection: Arc::new(Mutex::new(connection)) }
    }

    pub(crate) fn memory() -> Result<Self> {
        Ok(Self::new(Connection::open_in_memory().map_err(config)?))
    }

    pub(crate) fn open(path: &str) -> Result<Self> {
        Ok(Self::new(Connection::open(path).map_err(config)?))
    }

    async fn with<T: Send + 'static>(
        &self,
        f: impl FnOnce(&Connection) -> T + Send + 'static,
    ) -> Result<T> {
        let connection = Arc::clone(&self.connection);
        tokio::task::spawn_blocking(move || {
            let guard = connection.lock().map_err(|_| plain("sqlite: lock poisoned".into()))?;
            Ok(f(&guard))
        })
        .await
        .map_err(|e| plain(format!("sqlite: {e}")))?
    }

    pub(crate) async fn table_names(
        &self,
        schema: Option<&str>,
        views: bool,
    ) -> Result<Vec<String>> {
        let master = master(schema);
        self.with(move |c| {
            let mut names = query_names(
                c,
                &format!(
                    "SELECT name FROM {master} WHERE type='table' AND name NOT LIKE 'sqlite~_%' \
                     ESCAPE '~' ORDER BY name"
                ),
            )?;
            if views {
                names.extend(query_names(
                    c,
                    &format!("SELECT name FROM {master} WHERE type='view' ORDER BY name"),
                )?);
            }
            Ok(names)
        })
        .await?
    }

    pub(crate) async fn reflect(&self, schema: Option<&str>, table: &str) -> Result<Table> {
        let prefix = schema.map(|s| format!("{}.", quote_always(s))).unwrap_or_default();
        let table = table.to_owned();
        self.with(move |c| reflect(c, &prefix, &table)).await?
    }

    pub(crate) async fn indexes(&self, table: &str) -> Result<Vec<Index>> {
        let table = table.to_owned();
        self.with(move |c| {
            let mut list = c
                .prepare(&format!("PRAGMA index_list({})", quote_always(&table)))
                .map_err(storage)?;
            let entries: Vec<(String, bool)> = list
                .query_map([], |r| Ok((r.get::<_, String>(1)?, r.get::<_, i64>(2)? != 0)))
                .map_err(storage)?
                .collect::<rusqlite::Result<_>>()
                .map_err(storage)?;
            let mut indexes = Vec::new();
            for (name, unique) in entries {
                if name.starts_with("sqlite_autoindex") {
                    continue;
                }
                let columns = index_columns(c, &name)?.into_iter().map(Some).collect();
                indexes.push(Index { name, unique, columns });
            }
            indexes.sort_by(|a, b| a.name.cmp(&b.name));
            Ok(indexes)
        })
        .await?
    }

    pub(crate) async fn execute(
        &self,
        command: &str,
    ) -> std::result::Result<Rows, std::result::Result<String, Error>> {
        let command = command.to_owned();
        match self.with(move |c| execute(c, &command)).await {
            Ok(result) => result.map_err(Ok),
            Err(error) => Err(Err(error)),
        }
    }

    pub(crate) async fn sample_rows(
        &self,
        schema: Option<&str>,
        table: &Table,
        limit: usize,
    ) -> Result<Option<Vec<Vec<PyValue>>>> {
        let columns: Vec<String> = table.columns.iter().map(|c| quote(&c.name)).collect();
        let full = match schema {
            Some(s) => format!("{}.{}", quote(s), quote(&table.name)),
            None => quote(&table.name),
        };
        let sql = format!("SELECT {} \nFROM {full}\n LIMIT {limit} OFFSET 0", columns.join(", "));
        let kinds: Vec<SampleKind> = table.columns.iter().map(|c| c.kind).collect();
        self.with(move |c| match execute(c, &sql) {
            Ok(rows) => Some(
                rows.rows
                    .into_iter()
                    .map(|row| row.into_iter().zip(&kinds).map(|(v, k)| process(v, *k)).collect())
                    .collect(),
            ),
            Err(_) => None,
        })
        .await
    }
}

/// SQLAlchemy's result processors for SQLite.
fn process(value: PyValue, kind: SampleKind) -> PyValue {
    match (kind, value) {
        (SampleKind::Decimal(scale), PyValue::Float(f)) => PyValue::Decimal(format!("{f:.scale$}")),
        (SampleKind::Decimal(scale), PyValue::Int(n)) => {
            #[allow(clippy::cast_precision_loss)]
            let f = n as f64;
            PyValue::Decimal(format!("{f:.scale$}"))
        }
        (SampleKind::Boolean, PyValue::Int(n)) => PyValue::Bool(n != 0),
        (_, value) => value,
    }
}

fn master(schema: Option<&str>) -> String {
    match schema {
        Some(s) => format!("{}.sqlite_master", quote_always(s)),
        None => "sqlite_master".into(),
    }
}

fn quote_always(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn query_names(c: &Connection, sql: &str) -> Result<Vec<String>> {
    let mut statement = c.prepare(sql).map_err(storage)?;
    let names = statement
        .query_map([], |r| r.get::<_, String>(0))
        .map_err(storage)?
        .collect::<rusqlite::Result<_>>()
        .map_err(storage)?;
    Ok(names)
}

fn index_columns(c: &Connection, index: &str) -> Result<Vec<String>> {
    let mut statement =
        c.prepare(&format!("PRAGMA index_info({})", quote_always(index))).map_err(storage)?;
    let mut columns: Vec<(i64, String)> = statement
        .query_map([], |r| {
            Ok((r.get::<_, i64>(0)?, r.get::<_, Option<String>>(2)?.unwrap_or_default()))
        })
        .map_err(storage)?
        .collect::<rusqlite::Result<_>>()
        .map_err(storage)?;
    columns.sort_by_key(|(seq, _)| *seq);
    Ok(columns.into_iter().map(|(_, name)| name).collect())
}

/// The SQLAlchemy type of a declared SQLite type, with the result
/// processing of the type, or `None` for `NullType`.
fn resolve_type(declared: &str) -> (Option<String>, SampleKind) {
    let declared = declared.trim();
    let name_end =
        declared.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(declared.len());
    let name = declared[..name_end].to_uppercase();
    let args: Vec<i64> = declared[name_end..]
        .trim_start()
        .strip_prefix('(')
        .and_then(|rest| rest.split_once(')'))
        .map(|(inside, _)| inside.split(',').filter_map(|a| a.trim().parse().ok()).collect())
        .unwrap_or_default();
    let known = match name.as_str() {
        "BIGINT" | "BLOB" | "CHAR" | "DATE" | "DATETIME" | "DOUBLE" | "DECIMAL" | "FLOAT"
        | "INTEGER" | "JSON" | "NUMERIC" | "REAL" | "SMALLINT" | "TEXT" | "TIME" | "TIMESTAMP"
        | "VARCHAR" | "NVARCHAR" | "NCHAR" | "BOOLEAN" => Some(name.clone()),
        "BOOL" => Some("BOOLEAN".into()),
        "INT" => Some("INTEGER".into()),
        "DATE_CHAR" => Some("DATE".into()),
        "DATETIME_CHAR" => Some("DATETIME".into()),
        "TIME_CHAR" => Some("TIME".into()),
        _ => None,
    };
    let base = match known {
        Some(base) => base,
        None if name.contains("INT") => "INTEGER".into(),
        None if name.contains("CHAR") || name.contains("CLOB") || name.contains("TEXT") => {
            "TEXT".into()
        }
        None if name.contains("BLOB") || name.is_empty() => return (None, SampleKind::Plain),
        None if name.contains("REAL") || name.contains("FLOA") || name.contains("DOUB") => {
            "REAL".into()
        }
        None => "NUMERIC".into(),
    };
    let takes_args = matches!(
        base.as_str(),
        "CHAR" | "NCHAR" | "VARCHAR" | "NVARCHAR" | "TEXT" | "NUMERIC" | "DECIMAL" | "FLOAT"
    );
    let max_args = if matches!(base.as_str(), "NUMERIC" | "DECIMAL") { 2 } else { 1 };
    let rendered = if takes_args && !args.is_empty() && args.len() <= max_args {
        let list: Vec<String> = args.iter().map(i64::to_string).collect();
        format!("{base}({})", list.join(", "))
    } else {
        base.clone()
    };
    let kind = match base.as_str() {
        "NUMERIC" | "DECIMAL" => {
            let scale = if max_args == 2 { args.get(1).copied() } else { None };
            SampleKind::Decimal(scale.and_then(|s| usize::try_from(s).ok()).unwrap_or(10))
        }
        "BOOLEAN" => SampleKind::Boolean,
        _ => SampleKind::Plain,
    };
    (Some(rendered), kind)
}

fn reflect(c: &Connection, prefix: &str, table: &str) -> Result<Table> {
    let quoted = quote_always(table);
    // `table_xinfo` (SQLite 3.31+) also lists generated columns: hidden 2
    // is virtual, 3 stored; 1 is a virtual table's hidden column, skipped.
    let mut info = c.prepare(&format!("PRAGMA {prefix}table_xinfo({quoted})")).map_err(storage)?;
    type InfoRow = (String, String, bool, Option<String>, i64, i64);
    let rows: Vec<InfoRow> = info
        .query_map([], |r| {
            Ok((
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?.unwrap_or_default(),
                r.get::<_, i64>(3)? != 0,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, i64>(5)?,
                r.get::<_, i64>(6)?,
            ))
        })
        .map_err(storage)?
        .collect::<rusqlite::Result<_>>()
        .map_err(storage)?;
    let sql = table_sql(c, prefix, table)?;
    let mut columns = Vec::new();
    let mut primary: Vec<(i64, String)> = Vec::new();
    for (name, declared, notnull, default, pk, hidden) in rows {
        if hidden == 1 {
            continue;
        }
        let generated = hidden != 0;
        let declared = if generated { ddl::strip_generated(&declared)? } else { declared };
        let (sql_type, kind) = resolve_type(&declared);
        if pk > 0 {
            primary.push((pk, name.clone()));
        }
        let computed =
            if generated { Some((ddl::computed_sqltext(&sql, &name)?, hidden == 3)) } else { None };
        columns.push(Column {
            name,
            sql_type,
            nullable: !notnull,
            default,
            kind,
            identity: None,
            computed,
        });
    }
    primary.sort_by_key(|(i, _)| *i);
    let primary_key = Some((ddl::pk_name(&sql)?, primary.into_iter().map(|(_, n)| n).collect()));

    let mut fk =
        c.prepare(&format!("PRAGMA {prefix}foreign_key_list({quoted})")).map_err(storage)?;
    type FkRow = (i64, String, String, Option<String>, String, String);
    let fk_rows: Vec<FkRow> = fk
        .query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
                r.get::<_, Option<String>>(4)?,
                r.get::<_, String>(5)?,
                r.get::<_, String>(6)?,
            ))
        })
        .map_err(storage)?
        .collect::<rusqlite::Result<_>>()
        .map_err(storage)?;
    let mut foreign_keys: Vec<(i64, ForeignKey, bool)> = Vec::new();
    for (id, referred, from, to, on_update, on_delete) in fk_rows {
        let action = |a: &str| (a != "NO ACTION").then(|| a.to_owned());
        if let Some((_, key, missing_to)) = foreign_keys.iter_mut().find(|(i, _, _)| *i == id) {
            key.columns.push(from);
            if let Some(to) = to {
                key.referred_columns.push(to);
            } else {
                *missing_to = true;
            }
            continue;
        }
        let missing_to = to.is_none();
        foreign_keys.push((
            id,
            ForeignKey {
                name: None,
                columns: vec![from],
                referred_schema: None,
                referred_table: referred,
                referred_columns: to.into_iter().collect(),
                on_delete: action(&on_delete),
                on_update: action(&on_update),
                deferrable: None,
                initially: None,
            },
            missing_to,
        ));
    }
    let mut pragma_keys = Vec::new();
    for (_, mut key, missing_to) in foreign_keys {
        if missing_to {
            // A reference without columns names the primary key.
            let referred = reflect_pk(c, prefix, &key.referred_table)?;
            key.referred_columns = referred;
        }
        pragma_keys.push(Some(key));
    }
    // `get_foreign_keys`: the keys the DDL declares, in its order, with
    // their names and deferral; then those it could not match.
    let mut keys = Vec::new();
    for parsed in ddl::foreign_keys(&sql)? {
        let found = pragma_keys.iter_mut().find(|k| {
            k.as_ref().is_some_and(|k| {
                k.columns == parsed.columns
                    && k.referred_table == parsed.referred_table
                    && k.referred_columns == parsed.referred_columns
            })
        });
        if let Some(mut key) = found.and_then(Option::take) {
            key.name = parsed.name;
            key.deferrable = parsed.deferrable;
            key.initially = parsed.initially;
            keys.push(key);
        }
    }
    keys.extend(pragma_keys.into_iter().flatten());

    // `get_unique_constraints`: the DDL's UNIQUE constraints that have an
    // automatic index.
    let mut list = c.prepare(&format!("PRAGMA {prefix}index_list({quoted})")).map_err(storage)?;
    let auto_names: Vec<String> = list
        .query_map([], |r| r.get::<_, String>(1))
        .map_err(storage)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(storage)?
        .into_iter()
        .filter(|n| n.starts_with("sqlite_autoindex"))
        .collect();
    let mut auto_sigs = Vec::new();
    for name in auto_names {
        auto_sigs.push(Some(index_columns(c, &name)?));
    }
    let mut unique = Vec::new();
    for (name, columns) in ddl::unique_constraints(&sql)? {
        if let Some(slot) = auto_sigs.iter_mut().find(|s| s.as_ref() == Some(&columns)) {
            *slot = None;
            unique.push((name, columns));
        }
    }
    Ok(Table {
        name: table.to_owned(),
        columns,
        primary_key,
        foreign_keys: keys,
        unique,
        checks: ddl::check_constraints(&sql),
    })
}

/// `_get_table_sql`: the `CREATE` text of a table or view, from the main
/// and temporary catalogs (or the schema's).
fn table_sql(c: &Connection, prefix: &str, table: &str) -> Result<String> {
    let union = if prefix.is_empty() {
        "(SELECT * FROM sqlite_master UNION ALL SELECT * FROM sqlite_temp_master)".to_owned()
    } else {
        format!("{prefix}sqlite_master")
    };
    let read = |source: &str| {
        c.query_row(
            &format!("SELECT sql FROM {source} WHERE name = ?1 AND type in ('table', 'view')"),
            [table],
            |r| r.get::<_, Option<String>>(0),
        )
    };
    match read(&union) {
        Ok(sql) => Ok(sql.unwrap_or_default()),
        Err(rusqlite::Error::QueryReturnedNoRows) => Ok(String::new()),
        Err(_) => match read(&format!("{prefix}sqlite_master")) {
            Ok(sql) => Ok(sql.unwrap_or_default()),
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(String::new()),
            Err(error) => Err(storage(error)),
        },
    }
}

fn reflect_pk(c: &Connection, prefix: &str, table: &str) -> Result<Vec<String>> {
    let mut info = c
        .prepare(&format!("PRAGMA {prefix}table_info({})", quote_always(table)))
        .map_err(storage)?;
    let mut pk: Vec<(i64, String)> = info
        .query_map([], |r| Ok((r.get::<_, i64>(5)?, r.get::<_, String>(1)?)))
        .map_err(storage)?
        .collect::<rusqlite::Result<Vec<_>>>()
        .map_err(storage)?
        .into_iter()
        .filter(|(i, _)| *i > 0)
        .collect();
    pk.sort_by_key(|(i, _)| *i);
    Ok(pk.into_iter().map(|(_, n)| n).collect())
}

/// SQLAlchemy's text for an error of Python's `sqlite3`.
fn sqlalchemy_error(class: &str, message: &str, sql: &str) -> String {
    let code = match class {
        "IntegrityError" => "gkpj",
        "ProgrammingError" => "f405",
        "DataError" => "9h9h",
        "InterfaceError" => "rvf5",
        "DatabaseError" => "4xp6",
        _ => "e3q8",
    };
    format!(
        "(sqlite3.{class}) {message}\n[SQL: {sql}]\n(Background on this error at: \
         https://sqlalche.me/e/20/{code})"
    )
}

fn driver_error(error: &rusqlite::Error, sql: &str) -> String {
    match error {
        rusqlite::Error::MultipleStatement => sqlalchemy_error(
            "ProgrammingError",
            "You can only execute one statement at a time.",
            sql,
        ),
        rusqlite::Error::SqliteFailure(failure, message) => {
            let class = match failure.code {
                ErrorCode::ConstraintViolation | ErrorCode::TypeMismatch => "IntegrityError",
                ErrorCode::TooBig => "DataError",
                ErrorCode::ParameterOutOfRange => "InterfaceError",
                ErrorCode::NotADatabase => "DatabaseError",
                _ => "OperationalError",
            };
            let text = message.clone().unwrap_or_else(|| failure.to_string());
            sqlalchemy_error(class, &text, sql)
        }
        other => sqlalchemy_error("OperationalError", &other.to_string(), sql),
    }
}

/// Runs one statement in a transaction, as `engine.begin()` does.
fn execute(c: &Connection, sql: &str) -> std::result::Result<Rows, String> {
    let in_transaction = !c.is_autocommit();
    if !in_transaction {
        c.execute_batch("BEGIN").map_err(|e| driver_error(&e, sql))?;
    }
    let result = run(c, sql);
    if !in_transaction {
        let end = if result.is_ok() { "COMMIT" } else { "ROLLBACK" };
        if let Err(e) = c.execute_batch(end)
            && result.is_ok()
        {
            return Err(driver_error(&e, sql));
        }
    }
    result
}

fn run(c: &Connection, sql: &str) -> std::result::Result<Rows, String> {
    let mut statement = c.prepare(sql).map_err(|e| driver_error(&e, sql))?;
    let columns: Vec<String> = statement.column_names().map(str::to_owned).collect();
    let returns_rows = !columns.is_empty();
    let mut rows = statement.raw_query();
    let mut values = Vec::new();
    while let Some(row) = rows.next().map_err(|e| driver_error(&e, sql))? {
        let mut out = Vec::with_capacity(columns.len());
        for i in 0..columns.len() {
            let value = row.get_ref(i).map_err(|e| driver_error(&e, sql))?;
            out.push(match value {
                ValueRef::Null => PyValue::None,
                ValueRef::Integer(n) => PyValue::Int(n),
                ValueRef::Real(f) => PyValue::Float(f),
                ValueRef::Text(t) => PyValue::Str(String::from_utf8_lossy(t).into_owned()),
                ValueRef::Blob(b) => PyValue::Bytes(b.to_vec()),
            });
        }
        values.push(out);
    }
    Ok(Rows { columns, rows: values, returns_rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_types_like_sqlalchemy() {
        assert_eq!(resolve_type("NVARCHAR(160)").0.as_deref(), Some("NVARCHAR(160)"));
        assert_eq!(resolve_type("INT").0.as_deref(), Some("INTEGER"));
        assert_eq!(resolve_type("INTEGER(11)").0.as_deref(), Some("INTEGER"));
        assert_eq!(resolve_type("NUMERIC(10,2)").0.as_deref(), Some("NUMERIC(10, 2)"));
        assert_eq!(resolve_type("NUMERIC(10,2)").1, SampleKind::Decimal(2));
        assert_eq!(resolve_type("character varying").0.as_deref(), Some("TEXT"));
        assert_eq!(resolve_type("").0, None);
        assert_eq!(resolve_type("money").0.as_deref(), Some("NUMERIC"));
    }
}
