//! LangChain's `SQLDatabase`: what the SQL tools know of a database, on
//! SQLite (`rusqlite`, feature `sql-database`) and PostgreSQL
//! (`tokio-postgres`, feature `sql-database-postgres`).
//!
//! Python reads the schema with SQLAlchemy and renders each table with
//! `CreateTable`; this port reads the catalog itself and writes the same
//! text: `CREATE TABLE` with SQLAlchemy's layout and quoting, column types
//! as SQLAlchemy reflects them, `NOT NULL`, `DEFAULT`, generated columns and
//! PostgreSQL identity columns, then the primary key, foreign key, unique and
//! check constraints with their names. On SQLite, constraint names,
//! foreign key deferral, unique and check constraints are parsed out of
//! the `CREATE TABLE` text with SQLAlchemy's patterns. Columns whose type
//! SQLAlchemy cannot reflect (no declared type on SQLite, extension types
//! on PostgreSQL) are left out, as Python leaves out `NullType` columns.
//! Query results are written as Python writes the rows of `sqlite3` and
//! `psycopg2` (`[(1, 'a')]`, `Decimal('1.50')`, `datetime.datetime(…)`
//! with `tzinfo` for `timestamptz`, `datetime.timedelta(…)` for
//! `interval`, lists for arrays, `<memory at 0x…>` for `bytea`, which is
//! `b'…'` in sample rows); a command of several statements gives the
//! typed rows of its last statement, as `PQexec` and psycopg2 do. Errors
//! are written as SQLAlchemy writes them (`(sqlite3.OperationalError) no
//! such table: x` with the statement and the link to the error's page),
//! PostgreSQL's with libpq's `LINE n:` display, cut around the error
//! position on long lines.
//!
//! Known differences: the address in a `memoryview`'s `repr` is derived
//! from its bytes (Python's is a process address), and libpq's screen
//! widths for the error display are approximated (two columns for East
//! Asian wide characters, one for everything else).

mod sqlite;
mod sqlite_ddl;
mod value;

#[cfg(feature = "sql-database-postgres")]
mod postgres;

#[cfg(feature = "sql-database-postgres")]
pub use crate::postgres::{ConnectOptions, Pool, connect_pool};

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use langchain_core::{Error, Result};

use self::value::{PyValue, repr_str, truncate_word};

/// The result of a statement: column names and rows, or nothing when the
/// statement returns no rows.
#[derive(Debug, Default)]
pub(crate) struct Rows {
    pub(crate) columns: Vec<String>,
    pub(crate) rows: Vec<Vec<PyValue>>,
    pub(crate) returns_rows: bool,
}

/// A column as SQLAlchemy reflects it.
#[derive(Debug, Clone)]
pub(crate) struct Column {
    pub(crate) name: String,
    /// The SQLAlchemy type as rendered, or `None` for `NullType`.
    pub(crate) sql_type: Option<String>,
    pub(crate) nullable: bool,
    pub(crate) default: Option<String>,
    /// How sample values of this column are converted, as SQLAlchemy's
    /// result processors do.
    pub(crate) kind: SampleKind,
    /// An identity column, `GENERATED … AS IDENTITY`.
    pub(crate) identity: Option<Identity>,
    /// A generated column: its expression and whether it is stored.
    pub(crate) computed: Option<(String, bool)>,
}

/// The identity options SQLAlchemy reflects from PostgreSQL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Identity {
    pub(crate) always: bool,
    pub(crate) start: i64,
    pub(crate) increment: i64,
    pub(crate) minvalue: i64,
    pub(crate) maxvalue: i64,
    pub(crate) cache: i64,
    pub(crate) cycle: bool,
}

impl Identity {
    /// `visit_identity_column` with `get_identity_options`.
    fn render(&self) -> String {
        format!(
            "GENERATED {} AS IDENTITY (INCREMENT BY {} START WITH {} MINVALUE {} MAXVALUE {} \
             CACHE {} {})",
            if self.always { "ALWAYS" } else { "BY DEFAULT" },
            self.increment,
            self.start,
            self.minvalue,
            self.maxvalue,
            self.cache,
            if self.cycle { "CYCLE" } else { "NO CYCLE" }
        )
    }
}

/// The result processing of a reflected column type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SampleKind {
    /// Values as the driver returns them.
    Plain,
    /// `Numeric` on SQLite: `Decimal` with this many digits after the point.
    Decimal(usize),
    /// `Boolean` on SQLite.
    Boolean,
}

/// A constraint shown after the columns.
#[derive(Debug, Clone)]
pub(crate) struct ForeignKey {
    pub(crate) name: Option<String>,
    pub(crate) columns: Vec<String>,
    pub(crate) referred_schema: Option<String>,
    pub(crate) referred_table: String,
    pub(crate) referred_columns: Vec<String>,
    pub(crate) on_delete: Option<String>,
    pub(crate) on_update: Option<String>,
    pub(crate) deferrable: Option<bool>,
    pub(crate) initially: Option<String>,
}

/// A table as SQLAlchemy reflects it.
#[derive(Debug, Clone, Default)]
pub(crate) struct Table {
    pub(crate) name: String,
    pub(crate) columns: Vec<Column>,
    pub(crate) primary_key: Option<(Option<String>, Vec<String>)>,
    pub(crate) foreign_keys: Vec<ForeignKey>,
    pub(crate) unique: Vec<(Option<String>, Vec<String>)>,
    pub(crate) checks: Vec<(Option<String>, String)>,
}

/// An index as the inspector's `get_indexes` returns it.
#[derive(Debug, Clone)]
pub(crate) struct Index {
    pub(crate) name: String,
    pub(crate) unique: bool,
    pub(crate) columns: Vec<Option<String>>,
}

#[derive(Clone)]
enum Backend {
    Sqlite(sqlite::Sqlite),
    #[cfg(feature = "sql-database-postgres")]
    Postgres(postgres::Postgres),
}

impl Backend {
    fn dialect(&self) -> &'static str {
        match self {
            Self::Sqlite(_) => "sqlite",
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(_) => "postgresql",
        }
    }

    async fn table_names(&self, schema: Option<&str>, views: bool) -> Result<Vec<String>> {
        match self {
            Self::Sqlite(db) => db.table_names(schema, views).await,
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(db) => db.table_names(schema, views).await,
        }
    }

    async fn reflect(&self, schema: Option<&str>, table: &str) -> Result<Table> {
        match self {
            Self::Sqlite(db) => db.reflect(schema, table).await,
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(db) => db.reflect(schema, table).await,
        }
    }

    async fn indexes(&self, table: &str) -> Result<Vec<Index>> {
        match self {
            Self::Sqlite(db) => db.indexes(table).await,
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(db) => db.indexes(table).await,
        }
    }

    /// Runs `command`; `Err(Ok(text))` is a database error as SQLAlchemy
    /// writes it, `Err(Err(e))` a failure of this library.
    async fn execute(
        &self,
        schema: Option<&str>,
        command: &str,
    ) -> std::result::Result<Rows, std::result::Result<String, Error>> {
        match self {
            // Python sets no schema for SQLite.
            Self::Sqlite(db) => {
                let _ = schema;
                db.execute(command).await
            }
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(db) => db.execute(schema, command).await,
        }
    }

    async fn sample_rows(
        &self,
        schema: Option<&str>,
        table: &Table,
        limit: usize,
    ) -> Result<Option<Vec<Vec<PyValue>>>> {
        match self {
            Self::Sqlite(db) => db.sample_rows(schema, table, limit).await,
            #[cfg(feature = "sql-database-postgres")]
            Self::Postgres(db) => db.sample_rows(schema, table, limit).await,
        }
    }
}

/// Options of [`SQLDatabase`], the keyword arguments of Python's
/// `SQLDatabase(...)` with their defaults.
#[derive(Debug, Clone)]
pub struct SQLDatabaseOptions {
    /// The schema (SQLite: attached database) to use, `schema`.
    pub schema: Option<String>,
    /// Tables to leave out, `ignore_tables`.
    pub ignore_tables: Vec<String>,
    /// The only tables to use, `include_tables`.
    pub include_tables: Vec<String>,
    /// Sample rows shown with each table, `sample_rows_in_table_info` (3).
    pub sample_rows_in_table_info: usize,
    /// Whether to show the indexes of each table, `indexes_in_table_info`.
    pub indexes_in_table_info: bool,
    /// Text shown instead of the reflected schema, by table,
    /// `custom_table_info`.
    pub custom_table_info: BTreeMap<String, String>,
    /// Whether views (and materialized views) count as tables,
    /// `view_support`.
    pub view_support: bool,
    /// Longest string value in query results before it is cut,
    /// `max_string_length` (300).
    pub max_string_length: usize,
}

impl Default for SQLDatabaseOptions {
    fn default() -> Self {
        Self {
            schema: None,
            ignore_tables: Vec::new(),
            include_tables: Vec::new(),
            sample_rows_in_table_info: 3,
            indexes_in_table_info: false,
            custom_table_info: BTreeMap::new(),
            view_support: false,
            max_string_length: 300,
        }
    }
}

/// How rows are fetched, Python's `fetch`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Fetch {
    /// Every row, `"all"`.
    #[default]
    All,
    /// The first row, `"one"`.
    One,
}

/// LangChain's `SQLDatabase` over SQLite or PostgreSQL.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::utilities::{SQLDatabase, SQLDatabaseOptions};
///
/// let db = SQLDatabase::from_uri("sqlite:///Chinook.db", SQLDatabaseOptions::default()).await?;
/// println!("{}", db.get_table_info(None).await?);
/// println!("{}", db.run_no_throw("SELECT * FROM Artist LIMIT 3").await?);
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct SQLDatabase {
    backend: Backend,
    options: Arc<SQLDatabaseOptions>,
    all_tables: Arc<BTreeSet<String>>,
}

impl fmt::Debug for SQLDatabase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SQLDatabase")
            .field("dialect", &self.dialect())
            .field("options", &self.options)
            .finish_non_exhaustive()
    }
}

impl SQLDatabase {
    /// Connects to `database_uri`, Python's `SQLDatabase.from_uri`:
    /// `sqlite://` (in memory), `sqlite:///relative.db`,
    /// `sqlite:////absolute.db`, or (feature `sql-database-postgres`)
    /// `postgresql://…` (also `postgres://` and `postgresql+psycopg2://`).
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for an unknown scheme or bad options, or the
    /// connection's error.
    pub async fn from_uri(database_uri: &str, options: SQLDatabaseOptions) -> Result<Self> {
        if let Some(rest) = database_uri.strip_prefix("sqlite://") {
            let path = rest.strip_prefix('/').unwrap_or(rest);
            let path = path.split('?').next().unwrap_or("");
            let backend = if path.is_empty() || path == ":memory:" {
                sqlite::Sqlite::memory()?
            } else {
                sqlite::Sqlite::open(path)?
            };
            return Self::new(Backend::Sqlite(backend), options).await;
        }
        #[cfg(feature = "sql-database-postgres")]
        {
            let scheme = database_uri.split("://").next().unwrap_or("");
            if matches!(scheme, "postgresql" | "postgres")
                || scheme.starts_with("postgresql+")
                || scheme.starts_with("postgres+")
            {
                let rest = database_uri.split_once("://").map_or("", |(_, rest)| rest);
                let url = format!("postgresql://{rest}");
                let pool = crate::postgres::connect_pool(&url, &Default::default()).await?;
                return Self::from_postgres_pool(pool, options).await;
            }
        }
        Err(Error::Config(format!(
            "`{}` is not a database URI this build can open",
            database_uri.split("://").next().unwrap_or(database_uri)
        )))
    }

    /// Wraps an open SQLite connection.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for bad options, or a database error.
    pub async fn from_sqlite(
        connection: rusqlite::Connection,
        options: SQLDatabaseOptions,
    ) -> Result<Self> {
        Self::new(Backend::Sqlite(sqlite::Sqlite::new(connection)), options).await
    }

    /// Wraps a PostgreSQL pool, such as one from `connect_pool`.
    ///
    /// # Errors
    ///
    /// [`Error::Config`] for bad options, or a database error.
    #[cfg(feature = "sql-database-postgres")]
    pub async fn from_postgres_pool(
        pool: deadpool_postgres::Pool,
        options: SQLDatabaseOptions,
    ) -> Result<Self> {
        Self::new(Backend::Postgres(postgres::Postgres::new(pool)), options).await
    }

    async fn new(backend: Backend, mut options: SQLDatabaseOptions) -> Result<Self> {
        if !options.include_tables.is_empty() && !options.ignore_tables.is_empty() {
            return Err(Error::Config(
                "Cannot specify both include_tables and ignore_tables".into(),
            ));
        }
        let schema = options.schema.as_deref();
        let all_tables: BTreeSet<String> =
            backend.table_names(schema, options.view_support).await?.into_iter().collect();
        for (list, name) in
            [(&options.include_tables, "include_tables"), (&options.ignore_tables, "ignore_tables")]
        {
            let missing: BTreeSet<&String> =
                list.iter().filter(|t| !all_tables.contains(*t)).collect();
            if !missing.is_empty() {
                return Err(Error::Config(format!(
                    "{name} {} not found in database",
                    python_set(missing.iter().map(|s| s.as_str()))
                )));
            }
        }
        options.custom_table_info.retain(|table, _| all_tables.contains(table));
        Ok(Self { backend, options: Arc::new(options), all_tables: Arc::new(all_tables) })
    }

    /// The dialect's name, `sqlite` or `postgresql`, Python's `dialect`.
    pub fn dialect(&self) -> &'static str {
        self.backend.dialect()
    }

    /// The names of the tables the tools may use, sorted,
    /// `get_usable_table_names()`.
    pub fn get_usable_table_names(&self) -> Vec<String> {
        if !self.options.include_tables.is_empty() {
            let set: BTreeSet<&String> = self.options.include_tables.iter().collect();
            return set.into_iter().cloned().collect();
        }
        let ignored: BTreeSet<&String> = self.options.ignore_tables.iter().collect();
        self.all_tables.iter().filter(|t| !ignored.contains(t)).cloned().collect()
    }

    /// The schema and sample rows of the tables (all usable tables when
    /// `None`), `get_table_info(table_names)`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidInput`] with Python's `ValueError` text for unknown
    /// tables, or a database error.
    pub async fn get_table_info(&self, table_names: Option<&[String]>) -> Result<String> {
        let usable = self.get_usable_table_names();
        let names: Vec<String> = match table_names {
            Some(names) => {
                let missing: BTreeSet<&str> = names
                    .iter()
                    .map(String::as_str)
                    .filter(|n| !usable.iter().any(|u| u == n))
                    .collect();
                if !missing.is_empty() {
                    return Err(Error::InvalidInput(format!(
                        "table_names {} not found in database",
                        python_set(missing.into_iter())
                    )));
                }
                names.iter().collect::<BTreeSet<_>>().into_iter().cloned().collect()
            }
            None => usable,
        };
        let schema = self.options.schema.as_deref();
        let mut tables = Vec::new();
        for name in &names {
            if self.dialect() == "sqlite" && name.starts_with("sqlite_") {
                continue;
            }
            if let Some(custom) = self.options.custom_table_info.get(name) {
                tables.push(custom.clone());
                continue;
            }
            let mut table = self.backend.reflect(schema, name).await?;
            table.columns.retain(|c| c.sql_type.is_some());
            let mut info = create_table(&table, schema, self.dialect());
            let samples = self.options.sample_rows_in_table_info;
            let has_extra = self.options.indexes_in_table_info || samples > 0;
            if has_extra {
                info.push_str("\n\n/*");
            }
            if self.options.indexes_in_table_info {
                let indexes = self.backend.indexes(name).await?;
                let lines: Vec<String> = indexes.iter().map(format_index).collect();
                info.push_str(&format!("\nTable Indexes:\n{}\n", lines.join("\n")));
            }
            if samples > 0 {
                let columns: Vec<&str> = table.columns.iter().map(|c| c.name.as_str()).collect();
                let rows = self.backend.sample_rows(schema, &table, samples).await?;
                let rows: Vec<String> = rows
                    .unwrap_or_default()
                    .iter()
                    .map(|row| {
                        row.iter()
                            .map(|v| v.str().chars().take(100).collect::<String>())
                            .collect::<Vec<_>>()
                            .join("\t")
                    })
                    .collect();
                info.push_str(&format!(
                    "\n{samples} rows from {name} table:\n{}\n{}\n",
                    columns.join("\t"),
                    rows.join("\n")
                ));
            }
            if has_extra {
                info.push_str("*/");
            }
            tables.push(info);
        }
        tables.sort();
        Ok(tables.join("\n\n"))
    }

    /// [`get_table_info`](Self::get_table_info), with an unknown table
    /// answered as `Error: …`, `get_table_info_no_throw`.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn get_table_info_no_throw(&self, table_names: Option<&[String]>) -> Result<String> {
        match self.get_table_info(table_names).await {
            Err(Error::InvalidInput(message)) => Ok(format!("Error: {message}")),
            other => other,
        }
    }

    /// Runs `command` and writes the rows as Python does (`str` of a list of
    /// tuples, or of dicts with `include_columns`), or `""` without rows;
    /// strings are cut to `max_string_length`. Python's `run`.
    ///
    /// # Errors
    ///
    /// [`Error::Tool`] with SQLAlchemy's text for a database error.
    pub async fn run(&self, command: &str, fetch: Fetch, include_columns: bool) -> Result<String> {
        let schema = self.options.schema.as_deref();
        let result = match self.backend.execute(schema, command).await {
            Ok(rows) => rows,
            Err(Ok(message)) => return Err(Error::Tool(message)),
            Err(Err(error)) => return Err(error),
        };
        if !result.returns_rows {
            return Ok(String::new());
        }
        let mut rows = result.rows;
        if fetch == Fetch::One {
            rows.truncate(1);
        }
        if rows.is_empty() {
            return Ok(String::new());
        }
        let max = self.options.max_string_length;
        let cut = |v: &PyValue| match v {
            PyValue::Str(text) => PyValue::Str(truncate_word(text, max)),
            other => other.clone(),
        };
        let written: Vec<String> = rows
            .iter()
            .map(|row| {
                if include_columns {
                    // `_asdict()`: a repeated name keeps its first place and
                    // its last value.
                    let mut order: Vec<&str> = Vec::new();
                    let mut values: BTreeMap<&str, PyValue> = BTreeMap::new();
                    for (name, value) in result.columns.iter().zip(row) {
                        if !values.contains_key(name.as_str()) {
                            order.push(name);
                        }
                        values.insert(name, cut(value));
                    }
                    let items: Vec<String> = order
                        .iter()
                        .map(|name| {
                            let value = values.get(name).map(PyValue::repr).unwrap_or_default();
                            format!("{}: {value}", repr_str(name))
                        })
                        .collect();
                    format!("{{{}}}", items.join(", "))
                } else {
                    let items: Vec<String> = row.iter().map(|v| cut(v).repr()).collect();
                    if items.len() == 1 {
                        format!("({},)", items[0])
                    } else {
                        format!("({})", items.join(", "))
                    }
                }
            })
            .collect();
        Ok(format!("[{}]", written.join(", ")))
    }

    /// [`run`](Self::run) with all rows and no column names, a database
    /// error answered as `Error: …`, Python's `run_no_throw(command)`.
    ///
    /// # Errors
    ///
    /// Failures that are not database errors (a lost connection pool, …).
    pub async fn run_no_throw(&self, command: &str) -> Result<String> {
        match self.run(command, Fetch::All, false).await {
            Err(Error::Tool(message)) => Ok(format!("Error: {message}")),
            other => other,
        }
    }

    /// `table_info` and `table_names` for a prompt, `get_context()`.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn get_context(&self) -> Result<BTreeMap<String, String>> {
        let table_names = self.get_usable_table_names().join(", ");
        let table_info = self.get_table_info_no_throw(None).await?;
        Ok(BTreeMap::from([
            ("table_info".to_owned(), table_info),
            ("table_names".to_owned(), table_names),
        ]))
    }
}

/// Python's `str` of a set of strings, with the members sorted.
fn python_set<'a>(items: impl Iterator<Item = &'a str>) -> String {
    format!("{{{}}}", items.map(repr_str).collect::<Vec<_>>().join(", "))
}

/// `_format_index`.
fn format_index(index: &Index) -> String {
    let columns: Vec<String> = index
        .columns
        .iter()
        .map(|c| c.as_deref().map_or_else(|| "None".to_owned(), repr_str))
        .collect();
    format!(
        "Name: {}, Unique: {}, Columns: [{}]",
        index.name,
        if index.unique { "True" } else { "False" },
        columns.join(", ")
    )
}

/// Words SQLAlchemy quotes as identifiers.
const RESERVED_WORDS: &[&str] = &[
    "all",
    "analyse",
    "analyze",
    "and",
    "any",
    "array",
    "as",
    "asc",
    "asymmetric",
    "authorization",
    "between",
    "binary",
    "both",
    "case",
    "cast",
    "check",
    "collate",
    "column",
    "constraint",
    "create",
    "cross",
    "current_date",
    "current_role",
    "current_time",
    "current_timestamp",
    "current_user",
    "default",
    "deferrable",
    "desc",
    "distinct",
    "do",
    "else",
    "end",
    "except",
    "false",
    "for",
    "foreign",
    "freeze",
    "from",
    "full",
    "grant",
    "group",
    "having",
    "ilike",
    "in",
    "initially",
    "inner",
    "intersect",
    "into",
    "is",
    "isnull",
    "join",
    "leading",
    "left",
    "like",
    "limit",
    "localtime",
    "localtimestamp",
    "natural",
    "new",
    "not",
    "notnull",
    "null",
    "off",
    "offset",
    "old",
    "on",
    "only",
    "or",
    "order",
    "outer",
    "overlaps",
    "placing",
    "primary",
    "references",
    "right",
    "select",
    "session_user",
    "set",
    "similar",
    "some",
    "symmetric",
    "table",
    "then",
    "to",
    "trailing",
    "true",
    "union",
    "unique",
    "user",
    "using",
    "verbose",
    "when",
    "where",
];

/// SQLAlchemy's `quote`: identifiers with capitals, reserved words or other
/// characters are double-quoted.
pub(crate) fn quote(name: &str) -> String {
    let legal = !name.is_empty()
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'$');
    let initial_ok = name.bytes().next().is_some_and(|b| !b.is_ascii_digit() && b != b'$');
    let lower = name.to_lowercase() == name;
    if legal && initial_ok && lower && !RESERVED_WORDS.contains(&name) {
        name.to_owned()
    } else {
        format!("\"{}\"", name.replace('"', "\"\""))
    }
}

fn quoted_list(names: &[String]) -> String {
    names.iter().map(|n| quote(n)).collect::<Vec<_>>().join(", ")
}

fn named(name: Option<&String>) -> String {
    name.map(|n| format!("CONSTRAINT {} ", quote(n))).unwrap_or_default()
}

/// `str(CreateTable(table).compile(engine)).rstrip()`.
fn create_table(table: &Table, schema: Option<&str>, dialect: &str) -> String {
    let full = match schema {
        Some(schema) => format!("{}.{}", quote(schema), quote(&table.name)),
        None => quote(&table.name),
    };
    let mut parts: Vec<String> = table
        .columns
        .iter()
        .map(|c| {
            // `get_column_specification` of the dialect's DDL compiler.
            let mut spec = quote(&c.name);
            if let Some(serial) = serial(table, c, dialect) {
                spec.push(' ');
                spec.push_str(serial);
            } else {
                spec.push(' ');
                spec.push_str(c.sql_type.as_deref().unwrap_or(""));
                if let Some(default) = &c.default {
                    spec.push_str(&column_default(default, dialect));
                }
            }
            // `visit_computed_column`.
            let computed = c.computed.as_ref().map(|(expression, stored)| {
                let kind = if *stored { "STORED" } else { "VIRTUAL" };
                format!(" GENERATED ALWAYS AS ({expression}) {kind}")
            });
            if dialect == "sqlite" {
                // SQLite: `NOT NULL`, then the generated clause.
                if !c.nullable {
                    spec.push_str(" NOT NULL");
                }
                spec.push_str(computed.as_deref().unwrap_or(""));
                return spec;
            }
            spec.push_str(computed.as_deref().unwrap_or(""));
            if let Some(identity) = &c.identity {
                spec.push(' ');
                spec.push_str(&identity.render());
            }
            match (c.nullable, c.identity.is_some()) {
                (false, false) => spec.push_str(" NOT NULL"),
                (true, true) => spec.push_str(" NULL"),
                _ => {}
            }
            spec
        })
        .collect();
    if let Some((name, columns)) = &table.primary_key
        && !columns.is_empty()
    {
        parts.push(format!("{}PRIMARY KEY ({})", named(name.as_ref()), quoted_list(columns)));
    }
    for fk in &table.foreign_keys {
        let referred = match &fk.referred_schema {
            Some(schema) => format!("{}.{}", quote(schema), quote(&fk.referred_table)),
            None => quote(&fk.referred_table),
        };
        let mut spec = format!(
            "{}FOREIGN KEY({}) REFERENCES {referred} ({})",
            named(fk.name.as_ref()),
            quoted_list(&fk.columns),
            quoted_list(&fk.referred_columns)
        );
        if let Some(action) = &fk.on_delete {
            spec.push_str(&format!(" ON DELETE {action}"));
        }
        if let Some(action) = &fk.on_update {
            spec.push_str(&format!(" ON UPDATE {action}"));
        }
        match fk.deferrable {
            Some(true) => spec.push_str(" DEFERRABLE"),
            Some(false) => spec.push_str(" NOT DEFERRABLE"),
            None => {}
        }
        if let Some(initially) = &fk.initially {
            spec.push_str(&format!(" INITIALLY {initially}"));
        }
        parts.push(spec);
    }
    for (name, columns) in &table.unique {
        parts.push(format!("{}UNIQUE ({})", named(name.as_ref()), quoted_list(columns)));
    }
    for (name, text) in &table.checks {
        parts.push(format!("{}CHECK ({text})", named(name.as_ref())));
    }
    format!("\nCREATE TABLE {full} (\n\t{}\n)", parts.join(", \n\t"))
}

/// The `DEFAULT` clause: SQLite puts expressions with other characters in
/// parentheses.
fn column_default(default: &str, dialect: &str) -> String {
    if dialect == "sqlite" {
        let starts_quoted = default.trim_start().starts_with(['\'', '"', '(']);
        let has_non_word = default.chars().any(|c| !(c.is_alphanumeric() || c == '_'));
        if !starts_quoted && has_non_word {
            return format!(" DEFAULT ({default})");
        }
    }
    format!(" DEFAULT {default}")
}

/// PostgreSQL's `SERIAL` for the table's autoincrement column: the only
/// primary key column, of an integer type, not a foreign key, with no
/// default or a sequence's.
fn serial(table: &Table, column: &Column, dialect: &str) -> Option<&'static str> {
    if dialect != "postgresql" {
        return None;
    }
    if column.identity.is_some() {
        return None;
    }
    let (_, primary) = table.primary_key.as_ref()?;
    if primary.len() != 1 || primary[0] != column.name {
        return None;
    }
    if table.foreign_keys.iter().any(|fk| fk.columns.contains(&column.name)) {
        return None;
    }
    if column.default.as_deref().is_some_and(|d| !d.starts_with("nextval(")) {
        return None;
    }
    match column.sql_type.as_deref()? {
        "INTEGER" => Some("SERIAL"),
        "BIGINT" => Some("BIGSERIAL"),
        "SMALLINT" => Some("SMALLSERIAL"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_like_sqlalchemy() {
        assert_eq!(quote("users"), "users");
        assert_eq!(quote("Album"), "\"Album\"");
        assert_eq!(quote("order"), "\"order\"");
        assert_eq!(quote("1st"), "\"1st\"");
        assert_eq!(quote("first name"), "\"first name\"");
    }
}
