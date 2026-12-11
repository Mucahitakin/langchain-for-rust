//! The PostgreSQL side of `SQLDatabase`, on `tokio-postgres`: the catalog
//! read as SQLAlchemy's PostgreSQL dialect reads it, and values and errors
//! as `psycopg2` gives them.

use deadpool_postgres::Pool;
use langchain_core::{Error, Result};
use tokio_postgres::types::{Kind, Type};
use tokio_postgres::{Client, SimpleQueryMessage};

use super::value::PyValue;
use super::{Column, ForeignKey, Identity, Index, Rows, SampleKind, Table, quote};
use crate::postgres::{database, pool_error};

#[derive(Clone)]
pub(crate) struct Postgres {
    pool: Pool,
}

const SCHEMA: &str = "coalesce($1::text, current_schema())";

impl Postgres {
    pub(crate) fn new(pool: Pool) -> Self {
        Self { pool }
    }

    pub(crate) async fn table_names(
        &self,
        schema: Option<&str>,
        views: bool,
    ) -> Result<Vec<String>> {
        let client = self.pool.get().await.map_err(pool_error)?;
        let kinds: Vec<&str> = if views { vec!["r", "p", "v", "m"] } else { vec!["r", "p"] };
        let rows = client
            .query(
                &format!(
                    "SELECT c.relname::text FROM pg_class c JOIN pg_namespace n \
                     ON n.oid = c.relnamespace WHERE n.nspname = {SCHEMA} \
                     AND c.relkind::text = ANY($2) ORDER BY c.relname"
                ),
                &[&schema, &kinds],
            )
            .await
            .map_err(database)?;
        Ok(rows.iter().map(|r| r.get(0)).collect())
    }

    async fn oid(client: &Client, schema: Option<&str>, table: &str) -> Result<u32> {
        let row = client
            .query_opt(
                &format!(
                    "SELECT c.oid FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace \
                     WHERE n.nspname = {SCHEMA} AND c.relname = $2"
                ),
                &[&schema, &table],
            )
            .await
            .map_err(database)?;
        row.map(|r| r.get(0)).ok_or_else(|| {
            Error::InvalidInput(format!("table_names {{'{table}'}} not found in database"))
        })
    }

    pub(crate) async fn reflect(&self, schema: Option<&str>, table: &str) -> Result<Table> {
        let client = self.pool.get().await.map_err(pool_error)?;
        let oid = Self::oid(&client, schema, table).await?;
        let columns = client
            .query(
                "SELECT a.attname::text, format_type(a.atttypid, a.atttypmod), a.attnotnull, \
                 pg_get_expr(d.adbin, d.adrelid), t.typtype::text, t.typname::text, \
                 a.attidentity::text, a.attgenerated::text, s.seqstart, s.seqincrement, \
                 s.seqmin, s.seqmax, s.seqcache, s.seqcycle \
                 FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid \
                 LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum \
                 LEFT JOIN pg_depend dep ON a.attidentity <> '' \
                   AND dep.classid = 'pg_class'::regclass AND dep.refobjid = a.attrelid \
                   AND dep.refobjsubid = a.attnum AND dep.deptype = 'i' \
                 LEFT JOIN pg_sequence s ON s.seqrelid = dep.objid \
                 WHERE a.attrelid = $1 AND a.attnum > 0 AND NOT a.attisdropped ORDER BY a.attnum",
                &[&oid],
            )
            .await
            .map_err(database)?;
        let columns = columns
            .iter()
            .map(|r| {
                let typtype: String = r.get(4);
                let typname: String = r.get(5);
                let identity_kind: String = r.get(6);
                let generated: String = r.get(7);
                let mut default: Option<String> = r.get(3);
                // A generated column's expression is its `computed`, not a
                // default (`attgenerated` `s` stored, `v` virtual).
                let computed = match generated.as_str() {
                    "s" | "v" => default.take().map(|e| (e, generated == "s")),
                    _ => None,
                };
                let identity = match (identity_kind.as_str(), r.get::<_, Option<i64>>(8)) {
                    ("a" | "d", Some(start)) => Some(Identity {
                        always: identity_kind == "a",
                        start,
                        increment: r.get(9),
                        minvalue: r.get(10),
                        maxvalue: r.get(11),
                        cache: r.get(12),
                        cycle: r.get(13),
                    }),
                    _ => None,
                };
                Column {
                    name: r.get(0),
                    sql_type: pg_type(r.get(1), &typtype, &typname),
                    nullable: !r.get::<_, bool>(2),
                    default,
                    kind: SampleKind::Plain,
                    identity,
                    computed,
                }
            })
            .collect();
        let constraints = client
            .query(
                "SELECT con.conname::text, con.contype::text, \
                 ARRAY(SELECT a.attname::text FROM unnest(con.conkey) WITH ORDINALITY k(n, i) \
                   JOIN pg_attribute a ON a.attrelid = con.conrelid AND a.attnum = k.n \
                   ORDER BY k.i), \
                 rn.nspname::text, rc.relname::text, \
                 ARRAY(SELECT a.attname::text FROM unnest(con.confkey) WITH ORDINALITY k(n, i) \
                   JOIN pg_attribute a ON a.attrelid = con.confrelid AND a.attnum = k.n \
                   ORDER BY k.i), \
                 con.confdeltype::text, con.confupdtype::text, con.condeferrable, \
                 con.condeferred, pg_get_constraintdef(con.oid), \
                 (rn.oid = (SELECT relnamespace FROM pg_class WHERE oid = $1)) \
                 FROM pg_constraint con LEFT JOIN pg_class rc ON rc.oid = con.confrelid \
                 LEFT JOIN pg_namespace rn ON rn.oid = rc.relnamespace \
                 WHERE con.conrelid = $1 ORDER BY con.conname",
                &[&oid],
            )
            .await
            .map_err(database)?;
        let mut out = Table { name: table.to_owned(), columns, ..Table::default() };
        for r in &constraints {
            let name: String = r.get(0);
            let kind: String = r.get(1);
            let cols: Vec<String> = r.get(2);
            match kind.as_str() {
                "p" => out.primary_key = Some((Some(name), cols)),
                "u" => out.unique.push((Some(name), cols)),
                "c" => {
                    let def: String = r.get(10);
                    let text = def
                        .strip_prefix("CHECK ")
                        .map(|t| t.trim_end_matches(" NOT VALID"))
                        .and_then(|t| t.strip_prefix('('))
                        .and_then(|t| t.strip_suffix(')'))
                        .unwrap_or(&def)
                        .to_owned();
                    out.checks.push((Some(name), text));
                }
                "f" => {
                    let same_schema: Option<bool> = r.get(11);
                    let action = |code: String| match code.as_str() {
                        "c" => Some("CASCADE".to_owned()),
                        "n" => Some("SET NULL".to_owned()),
                        "d" => Some("SET DEFAULT".to_owned()),
                        "r" => Some("RESTRICT".to_owned()),
                        _ => None,
                    };
                    let deferrable: bool = r.get(8);
                    let deferred: bool = r.get(9);
                    out.foreign_keys.push(ForeignKey {
                        name: Some(name),
                        columns: cols,
                        referred_schema: if same_schema == Some(true) { None } else { r.get(3) },
                        referred_table: r.get::<_, Option<String>>(4).unwrap_or_default(),
                        referred_columns: r.get(5),
                        on_delete: action(r.get(6)),
                        on_update: action(r.get(7)),
                        deferrable: deferrable.then_some(true),
                        initially: deferred.then(|| "DEFERRED".to_owned()),
                    });
                }
                _ => {}
            }
        }
        Ok(out)
    }

    pub(crate) async fn indexes(&self, table: &str) -> Result<Vec<Index>> {
        let client = self.pool.get().await.map_err(pool_error)?;
        let oid = Self::oid(&client, None, table).await?;
        let rows = client
            .query(
                "SELECT i.relname::text, ix.indisunique, \
                 ARRAY(SELECT a.attname::text FROM unnest(ix.indkey) WITH ORDINALITY k(n, o) \
                   LEFT JOIN pg_attribute a ON a.attrelid = ix.indrelid AND a.attnum = k.n \
                   ORDER BY k.o) \
                 FROM pg_index ix JOIN pg_class i ON i.oid = ix.indexrelid \
                 WHERE ix.indrelid = $1 AND NOT ix.indisprimary ORDER BY i.relname",
                &[&oid],
            )
            .await
            .map_err(database)?;
        Ok(rows
            .iter()
            .map(|r| Index { name: r.get(0), unique: r.get(1), columns: r.get(2) })
            .collect())
    }

    pub(crate) async fn execute(
        &self,
        schema: Option<&str>,
        command: &str,
    ) -> std::result::Result<Rows, std::result::Result<String, Error>> {
        let client = self.pool.get().await.map_err(|e| Err(pool_error(e)))?;
        client.batch_execute("BEGIN").await.map_err(|e| Err(database(e)))?;
        let result = run(&client, schema, command).await;
        let end = if result.is_ok() { "COMMIT" } else { "ROLLBACK" };
        if let Err(error) = client.batch_execute(end).await
            && result.is_ok()
        {
            return Err(Ok(driver_error(&error, command)));
        }
        result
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
        let sql = format!("SELECT {} \nFROM {full} \n LIMIT {limit}", columns.join(", "));
        match self.execute(None, &sql).await {
            // The typed select converts as SQLAlchemy's result processors do.
            Ok(rows) => Ok(Some(
                rows.rows
                    .into_iter()
                    .map(|row| row.into_iter().map(PyValue::processed).collect())
                    .collect(),
            )),
            Err(Ok(message)) if is_programming(&message) => Ok(None),
            Err(Ok(message)) => Err(Error::Tool(message)),
            Err(Err(error)) => Err(error),
        }
    }
}

fn is_programming(message: &str) -> bool {
    message.ends_with("f405)")
}

/// A result's column names and its rows as text.
type TextResult = (Vec<String>, Vec<Vec<Option<String>>>);

async fn run(
    client: &Client,
    schema: Option<&str>,
    command: &str,
) -> std::result::Result<Rows, std::result::Result<String, Error>> {
    if let Some(schema) = schema {
        let literal = format!("'{}'", schema.replace('\'', "''"));
        client
            .batch_execute(&format!("SET search_path TO {literal}"))
            .await
            .map_err(|e| Ok(driver_error(&e, command)))?;
    }
    // The column types, to read the values as psycopg2 does. A command of
    // several statements cannot be prepared before it runs; its last
    // statement is prepared afterwards, in the same transaction.
    let mut types: Option<Vec<Type>> = match client.prepare(command).await {
        Ok(statement) => Some(statement.columns().iter().map(|c| c.type_().clone()).collect()),
        Err(error)
            if error.as_db_error().is_some_and(|e| e.code().code() == "42601")
                && error.to_string().contains("multiple commands") =>
        {
            None
        }
        Err(error) => return Err(Ok(driver_error(&error, command))),
    };
    let messages = client.simple_query(command).await.map_err(|e| Ok(driver_error(&e, command)))?;
    // libpq's `PQexec` keeps the result of the last statement only.
    let mut current: Option<TextResult> = None;
    let mut last = None;
    for message in messages {
        match message {
            SimpleQueryMessage::RowDescription(columns) => {
                let names = columns.iter().map(|c| c.name().to_owned()).collect();
                current = Some((names, Vec::new()));
            }
            SimpleQueryMessage::Row(row) => {
                let (_, rows) = current.get_or_insert_with(|| {
                    (row.columns().iter().map(|c| c.name().to_owned()).collect(), Vec::new())
                });
                rows.push((0..row.len()).map(|i| row.get(i).map(str::to_owned)).collect());
            }
            SimpleQueryMessage::CommandComplete(_) => last = Some(current.take()),
            _ => {}
        }
    }
    let Some((columns, raw)) = last.flatten().or(current) else { return Ok(Rows::default()) };
    if types.is_none()
        && let Some(statement) = last_statement(command)
        && let Ok(prepared) = client.prepare(statement).await
    {
        types = Some(prepared.columns().iter().map(|c| c.type_().clone()).collect());
    }
    let rows = raw
        .iter()
        .map(|row| {
            row.iter()
                .enumerate()
                .map(|(i, text)| to_value(text.as_deref(), types.as_ref().and_then(|t| t.get(i))))
                .collect()
        })
        .collect();
    Ok(Rows { columns, rows, returns_rows: true })
}

/// The last non-empty statement of `sql`, split at semicolons outside
/// quotes (`'…'`, `E'…'`, `"…"`, `$tag$…$tag$`) and comments.
fn last_statement(sql: &str) -> Option<&str> {
    let bytes = sql.as_bytes();
    let mut starts = vec![0];
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\'' => {
                let escapes = i > 0 && matches!(bytes[i - 1], b'E' | b'e');
                i += 1;
                while i < bytes.len() {
                    if escapes && bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\'' {
                        if bytes.get(i + 1) == Some(&b'\'') {
                            i += 2;
                            continue;
                        }
                        break;
                    }
                    i += 1;
                }
            }
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    i += 1;
                }
            }
            b'-' if bytes.get(i + 1) == Some(&b'-') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                let mut depth = 0usize;
                while i < bytes.len() {
                    if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                        depth += 1;
                        i += 2;
                    } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                        depth -= 1;
                        i += 2;
                        if depth == 0 {
                            break;
                        }
                    } else {
                        i += 1;
                    }
                }
                continue;
            }
            b'$' => {
                let tag_end = sql[i + 1..]
                    .find(|c: char| !(c.is_alphanumeric() || c == '_'))
                    .map(|n| i + 1 + n);
                if let Some(end) = tag_end.filter(|e| bytes[*e] == b'$')
                    && !(i > 0 && (bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                    && !sql[i + 1..end].starts_with(|c: char| c.is_ascii_digit())
                {
                    let tag = &sql[i..=end];
                    match sql[end + 1..].find(tag) {
                        Some(close) => i = end + 1 + close + tag.len() - 1,
                        None => i = bytes.len(),
                    }
                }
            }
            b';' => starts.push(i + 1),
            _ => {}
        }
        i += 1;
    }
    let mut ends: Vec<usize> = starts.iter().skip(1).map(|s| s - 1).collect();
    ends.push(bytes.len());
    starts
        .iter()
        .zip(ends)
        .rev()
        .map(|(s, e)| sql[*s..e.min(bytes.len())].trim())
        .find(|statement| !statement.is_empty() && !only_comments(statement))
}

fn only_comments(statement: &str) -> bool {
    let mut rest = statement.trim();
    loop {
        if let Some(after) = rest.strip_prefix("--") {
            rest = after.split_once('\n').map_or("", |(_, r)| r).trim();
        } else if let Some(after) = rest.strip_prefix("/*") {
            rest = after.split_once("*/").map_or("", |(_, r)| r).trim();
        } else {
            return rest.is_empty();
        }
    }
}

/// A value of the text protocol, as psycopg2 converts it.
fn to_value(text: Option<&str>, ty: Option<&Type>) -> PyValue {
    let Some(text) = text else { return PyValue::None };
    let Some(ty) = ty else { return PyValue::Str(text.to_owned()) };
    match *ty {
        Type::BOOL => PyValue::Bool(text == "t"),
        Type::INT2 | Type::INT4 | Type::INT8 | Type::OID => {
            text.parse().map_or_else(|_| PyValue::BigInt(text.to_owned()), PyValue::Int)
        }
        Type::FLOAT4 | Type::FLOAT8 => match text {
            "NaN" => PyValue::Float(f64::NAN),
            "Infinity" => PyValue::Float(f64::INFINITY),
            "-Infinity" => PyValue::Float(f64::NEG_INFINITY),
            _ => text.parse().map_or_else(|_| PyValue::Str(text.to_owned()), PyValue::Float),
        },
        Type::NUMERIC => PyValue::Decimal(text.to_owned()),
        Type::DATE => PyValue::Date(text.to_owned()),
        Type::TIMESTAMP => PyValue::DateTime(text.to_owned()),
        Type::TIMESTAMPTZ => PyValue::DateTimeTz(text.to_owned()),
        Type::TIME | Type::TIMETZ => PyValue::Time(text.to_owned()),
        Type::INTERVAL => {
            parse_interval(text).map_or_else(|| PyValue::Str(text.to_owned()), PyValue::TimeDelta)
        }
        Type::BYTEA => {
            bytea(text).map_or_else(|| PyValue::Str(text.to_owned()), PyValue::MemoryView)
        }
        Type::JSON | Type::JSONB => {
            serde_json::from_str(text).map_or_else(|_| PyValue::Str(text.to_owned()), PyValue::Json)
        }
        _ => match ty.kind() {
            Kind::Array(member) if has_array_caster(member) => parse_array(text)
                .map_or_else(|| PyValue::Str(text.to_owned()), |items| list(items, member)),
            _ => PyValue::Str(text.to_owned()),
        },
    }
}

/// psycopg2's `typecast_PYINTERVAL_cast`: an interval in PostgreSQL's
/// output style as microseconds, with a year as 365 days and a month as
/// 30; a bare integer is microseconds (`interval_from_usecs`).
fn parse_interval(text: &str) -> Option<i128> {
    const DAY: i128 = 86_400_000_000;
    if let Ok(micros) = text.trim().parse::<i64>() {
        return Some(i128::from(micros));
    }
    let mut days: i128 = 0;
    let mut time: i128 = 0;
    let mut tokens = text.split_whitespace().peekable();
    let mut parsed = false;
    while let Some(token) = tokens.next() {
        if token.contains(':') {
            let (sign, clock) = match token.as_bytes().first() {
                Some(b'-') => (-1, &token[1..]),
                Some(b'+') => (1, &token[1..]),
                _ => (1, token),
            };
            let (clock, fraction) = clock.split_once('.').unwrap_or((clock, ""));
            let mut parts = clock.split(':');
            let hours: i128 = parts.next()?.parse().ok()?;
            let minutes: i128 = parts.next()?.parse().ok()?;
            let seconds: i128 = parts.next().map_or(Some(0), |s| s.parse().ok())?;
            if !fraction.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            let mut digits: String = fraction.chars().take(7).collect();
            while digits.len() < 7 {
                digits.push('0');
            }
            let tenths: i128 = digits.parse().ok()?;
            let micros = (tenths + 5) / 10;
            time += sign * (((hours * 60 + minutes) * 60 + seconds) * 1_000_000 + micros);
            parsed = true;
            continue;
        }
        let value: i128 = token.parse().ok()?;
        let unit = tokens.next()?;
        match unit.as_bytes().first()? {
            b'y' => days += value * 365,
            b'm' => days += value * 30,
            b'd' => days += value,
            _ => return None,
        }
        parsed = true;
    }
    parsed.then_some(days * DAY + time)
}

/// An array element parsed from its text: text, `NULL`, or a nested array.
enum Element {
    Null,
    Text(String),
    Nested(Vec<Element>),
}

fn list(items: Vec<Element>, member: &Type) -> PyValue {
    PyValue::List(
        items
            .into_iter()
            .map(|item| match item {
                Element::Null => PyValue::None,
                Element::Text(text) => to_value(Some(&text), Some(member)),
                Element::Nested(items) => list(items, member),
            })
            .collect(),
    )
}

/// The element types psycopg2 registers array casters for; other arrays
/// stay text.
fn has_array_caster(member: &Type) -> bool {
    matches!(
        *member,
        Type::BOOL
            | Type::BYTEA
            | Type::CHAR
            | Type::BPCHAR
            | Type::VARCHAR
            | Type::TEXT
            | Type::NAME
            | Type::INT2
            | Type::INT4
            | Type::INT8
            | Type::OID
            | Type::FLOAT4
            | Type::FLOAT8
            | Type::NUMERIC
            | Type::DATE
            | Type::TIME
            | Type::TIMETZ
            | Type::TIMESTAMP
            | Type::TIMESTAMPTZ
            | Type::INTERVAL
            | Type::JSON
            | Type::JSONB
    )
}

/// Parses PostgreSQL's array text, `{a,"b c",NULL,{1,2}}`, as psycopg2's
/// array caster does (a `[l:u]=` bounds prefix is skipped).
fn parse_array(text: &str) -> Option<Vec<Element>> {
    let text = match text.find("={") {
        Some(at) if text.starts_with('[') => &text[at + 1..],
        _ => text,
    };
    let mut chars = text.chars().peekable();
    let items = parse_items(&mut chars)?;
    chars.next().is_none().then_some(items)
}

fn parse_items(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Option<Vec<Element>> {
    if chars.next()? != '{' {
        return None;
    }
    let mut items = Vec::new();
    if chars.peek() == Some(&'}') {
        chars.next();
        return Some(items);
    }
    loop {
        let item = match chars.peek()? {
            '{' => Element::Nested(parse_items(chars)?),
            '"' => {
                chars.next();
                let mut text = String::new();
                loop {
                    match chars.next()? {
                        '\\' => text.push(chars.next()?),
                        '"' => break,
                        c => text.push(c),
                    }
                }
                Element::Text(text)
            }
            _ => {
                let mut text = String::new();
                while let Some(&c) = chars.peek() {
                    if c == ',' || c == '}' {
                        break;
                    }
                    text.push(c);
                    chars.next();
                }
                let text = text.trim().to_owned();
                if text.eq_ignore_ascii_case("NULL") { Element::Null } else { Element::Text(text) }
            }
        };
        items.push(item);
        match chars.next()? {
            ',' => {}
            '}' => return Some(items),
            _ => return None,
        }
    }
}

/// The bytes of a `bytea` in the hex (`\\x…`) or escape output format.
fn bytea(text: &str) -> Option<Vec<u8>> {
    if let Some(hex) = text.strip_prefix("\\x") {
        let digits = hex.as_bytes();
        if digits.len() % 2 != 0 {
            return None;
        }
        return digits
            .chunks(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok())
            .collect();
    }
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            if bytes.get(i + 1) == Some(&b'\\') {
                out.push(b'\\');
                i += 2;
                continue;
            }
            let octal = std::str::from_utf8(bytes.get(i + 1..i + 4)?).ok()?;
            out.push(u8::from_str_radix(octal, 8).ok()?);
            i += 4;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    Some(out)
}

/// The SQLAlchemy type of a `format_type` result, or `None` for a type
/// SQLAlchemy cannot reflect.
fn pg_type(formatted: &str, typtype: &str, typname: &str) -> Option<String> {
    if typtype == "e" {
        return Some(quote(typname));
    }
    let (base, array) = match formatted.strip_suffix("[]") {
        Some(base) => (base, "[]"),
        None => (formatted, ""),
    };
    let (name, args, rest) = match base.split_once('(') {
        Some((name, tail)) => {
            let (args, rest) = tail.split_once(')').unwrap_or((tail, ""));
            (name.trim(), Some(args.replace(',', ", ")), rest.trim())
        }
        None => (base.trim(), None, ""),
    };
    let with_args = |sql: &str| match &args {
        Some(args) => format!("{sql}({args})"),
        None => sql.to_owned(),
    };
    let rendered = match (name, rest) {
        ("integer", _) => "INTEGER".into(),
        ("bigint", _) => "BIGINT".into(),
        ("smallint", _) => "SMALLINT".into(),
        ("text", _) => "TEXT".into(),
        ("boolean", _) => "BOOLEAN".into(),
        ("real", _) => "REAL".into(),
        ("double precision", _) => "DOUBLE PRECISION".into(),
        ("numeric", _) => with_args("NUMERIC"),
        ("character varying", _) => with_args("VARCHAR"),
        ("character", _) => with_args("CHAR"),
        ("\"char\"", _) => "CHAR".into(),
        ("timestamp without time zone", _) => {
            format!("{} WITHOUT TIME ZONE", with_args("TIMESTAMP"))
        }
        ("timestamp with time zone", _) => format!("{} WITH TIME ZONE", with_args("TIMESTAMP")),
        ("timestamp", r) if r.contains("without") => {
            format!("{} WITHOUT TIME ZONE", with_args("TIMESTAMP"))
        }
        ("timestamp", r) if r.contains("with") => {
            format!("{} WITH TIME ZONE", with_args("TIMESTAMP"))
        }
        ("time without time zone", _) => format!("{} WITHOUT TIME ZONE", with_args("TIME")),
        ("time with time zone", _) => format!("{} WITH TIME ZONE", with_args("TIME")),
        ("time", r) if r.contains("without") => format!("{} WITHOUT TIME ZONE", with_args("TIME")),
        ("time", r) if r.contains("with") => format!("{} WITH TIME ZONE", with_args("TIME")),
        ("date", _) => "DATE".into(),
        // `visit_INTERVAL`: the fields as reflected, then the precision.
        (n, _) if n == "interval" || n.starts_with("interval ") => {
            let mut text = "INTERVAL".to_owned();
            if let Some(fields) = n.strip_prefix("interval ") {
                text.push(' ');
                text.push_str(fields);
            }
            if let Some(precision) = &args {
                text.push_str(&format!(" ({precision})"));
            }
            text
        }
        ("bytea", _) => "BYTEA".into(),
        ("json", _) => "JSON".into(),
        ("jsonb", _) => "JSONB".into(),
        ("uuid", _) => "UUID".into(),
        ("inet", _) => "INET".into(),
        ("cidr", _) => "CIDR".into(),
        ("macaddr", _) => "MACADDR".into(),
        ("money", _) => "MONEY".into(),
        ("oid", _) => "OID".into(),
        ("tsvector", _) => "TSVECTOR".into(),
        ("bit", _) => with_args("BIT"),
        ("bit varying", _) => with_args("BIT VARYING"),
        ("int4range" | "int8range" | "numrange" | "daterange" | "tsrange" | "tstzrange", _) => {
            name.to_uppercase()
        }
        _ => return None,
    };
    Some(format!("{rendered}{array}"))
}

/// The psycopg2 exception class of a SQLSTATE, and SQLAlchemy's code for
/// its DBAPI class.
fn classify(code: &str) -> (String, &'static str) {
    let named = match code {
        "42P01" => Some("UndefinedTable"),
        "42703" => Some("UndefinedColumn"),
        "42601" => Some("SyntaxError"),
        "42883" => Some("UndefinedFunction"),
        "42804" => Some("DatatypeMismatch"),
        "42P07" => Some("DuplicateTable"),
        "42501" => Some("InsufficientPrivilege"),
        "42702" => Some("AmbiguousColumn"),
        "42803" => Some("GroupingError"),
        "23505" => Some("UniqueViolation"),
        "23503" => Some("ForeignKeyViolation"),
        "23502" => Some("NotNullViolation"),
        "23514" => Some("CheckViolation"),
        "22P02" => Some("InvalidTextRepresentation"),
        "22012" => Some("DivisionByZero"),
        "22003" => Some("NumericValueOutOfRange"),
        "22001" => Some("StringDataRightTruncation"),
        "22007" => Some("InvalidDatetimeFormat"),
        "22008" => Some("DatetimeFieldOverflow"),
        "25006" => Some("ReadOnlySqlTransaction"),
        "57014" => Some("QueryCanceled"),
        "0A000" => Some("FeatureNotSupported"),
        "40001" => Some("SerializationFailure"),
        "40P01" => Some("DeadlockDetected"),
        _ => None,
    };
    let class = &code[..code.len().min(2)];
    let (base, sqla) = match class {
        "0A" => ("NotSupportedError", "tw8g"),
        "22" => ("DataError", "9h9h"),
        "23" => ("IntegrityError", "gkpj"),
        "08" | "53" | "54" | "55" | "57" | "58" => ("OperationalError", "e3q8"),
        "20" | "21" | "27" | "28" | "3D" | "3F" | "42" | "44" => ("ProgrammingError", "f405"),
        "24" | "25" | "26" | "2B" | "2D" | "2F" | "34" | "38" | "39" | "3B" | "40" | "F0"
        | "P0" | "XX" => ("InternalError", "2j85"),
        _ => ("DatabaseError", "4xp6"),
    };
    let name = named.map_or_else(|| format!("psycopg2.{base}"), |n| format!("psycopg2.errors.{n}"));
    (name, sqla)
}

/// SQLAlchemy's text for an error of psycopg2.
fn driver_error(error: &tokio_postgres::Error, sql: &str) -> String {
    let Some(db) = error.as_db_error() else {
        return format!(
            "(psycopg2.OperationalError) {error}\n\n[SQL: {sql}]\n(Background on this error at: \
             https://sqlalche.me/e/20/e3q8)"
        );
    };
    let (class, code) = classify(db.code().code());
    // libpq's `pqBuildErrorMessage3` at the default verbosity, without the
    // severity psycopg2 strips.
    let mut message = format!("{}\n", db.message());
    match db.position() {
        Some(tokio_postgres::error::ErrorPosition::Original(position)) => {
            message.push_str(&caret(sql, *position as usize));
        }
        Some(tokio_postgres::error::ErrorPosition::Internal { position, query }) => {
            message.push_str(&caret(query, *position as usize));
        }
        None => {}
    }
    if let Some(detail) = db.detail() {
        message.push_str(&format!("DETAIL:  {detail}\n"));
    }
    if let Some(hint) = db.hint() {
        message.push_str(&format!("HINT:  {hint}\n"));
    }
    if let Some(tokio_postgres::error::ErrorPosition::Internal { query, .. }) = db.position() {
        message.push_str(&format!("QUERY:  {query}\n"));
    }
    if let Some(context) = db.where_() {
        message.push_str(&format!("CONTEXT:  {context}\n"));
    }
    format!(
        "({class}) {message}\n[SQL: {sql}]\n(Background on this error at: https://sqlalche.me/e/20/{code})"
    )
}

/// The screen width libpq's `pg_encoding_dsplen` gives a character in
/// UTF-8: two for East Asian wide characters, one otherwise (control and
/// combining characters count as one, as `reportErrorPosition` makes
/// them).
fn display_width(c: char) -> usize {
    let u = u32::from(c);
    let wide = (0x1100..=0x115f).contains(&u)
        || (0x2e80..=0xa4cf).contains(&u) && u != 0x303f
        || (0xac00..=0xd7a3).contains(&u)
        || (0xf900..=0xfaff).contains(&u)
        || (0xfe30..=0xfe6f).contains(&u)
        || (0xff00..=0xff5f).contains(&u)
        || (0xffe0..=0xffe6).contains(&u)
        || (0x1f300..=0x1f64f).contains(&u)
        || (0x1f900..=0x1f9ff).contains(&u)
        || (0x20000..=0x2fffd).contains(&u)
        || (0x30000..=0x3fffd).contains(&u);
    if wide { 2 } else { 1 }
}

/// libpq's `reportErrorPosition`: `LINE n: …` and a caret under the
/// 1-based character `position`, a line wider than 60 columns cut down
/// around it with `...`.
fn caret(query: &str, position: usize) -> String {
    const DISPLAY_SIZE: usize = 60;
    const MIN_RIGHT_CUT: usize = 10;
    let Some(loc) = position.checked_sub(1) else { return String::new() };
    let chars: Vec<char> = query.chars().map(|c| if c == '\t' { ' ' } else { c }).collect();
    let mut scr = Vec::with_capacity(chars.len() + 1);
    let mut column = 0;
    let (mut loc_line, mut ibeg, mut iend) = (1, 0, None);
    for (cno, &c) in chars.iter().enumerate() {
        scr.push(column);
        if c == '\r' || c == '\n' {
            if cno < loc {
                if c == '\r' || cno == 0 || chars[cno - 1] != '\r' {
                    loc_line += 1;
                }
                ibeg = cno + 1;
            } else {
                iend = Some(cno);
                break;
            }
        }
        column += display_width(c);
    }
    let mut iend = match iend {
        Some(end) => end,
        None => {
            scr.push(column);
            chars.len()
        }
    };
    if loc > iend {
        return String::new();
    }
    let (mut beg_trunc, mut end_trunc) = (false, false);
    if scr[iend] - scr[ibeg] > DISPLAY_SIZE {
        if scr[ibeg] + DISPLAY_SIZE >= scr[loc] + MIN_RIGHT_CUT {
            while scr[iend] - scr[ibeg] > DISPLAY_SIZE {
                iend -= 1;
            }
            end_trunc = true;
        } else {
            while scr[loc] + MIN_RIGHT_CUT < scr[iend] {
                iend -= 1;
                end_trunc = true;
            }
            while scr[iend] - scr[ibeg] > DISPLAY_SIZE {
                ibeg += 1;
                beg_trunc = true;
            }
        }
    }
    let mut prefix = format!("LINE {loc_line}: ");
    if beg_trunc {
        prefix.push_str("...");
    }
    let line: String = chars[ibeg..iend].iter().collect();
    let pad = prefix.chars().map(display_width).sum::<usize>() + scr[loc] - scr[ibeg];
    let suffix = if end_trunc { "..." } else { "" };
    format!("{prefix}{line}{suffix}\n{}^\n", " ".repeat(pad))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_types_like_sqlalchemy() {
        assert_eq!(
            pg_type("character varying(50)", "b", "varchar").as_deref(),
            Some("VARCHAR(50)")
        );
        assert_eq!(pg_type("numeric(10,2)", "b", "numeric").as_deref(), Some("NUMERIC(10, 2)"));
        assert_eq!(
            pg_type("timestamp(3) without time zone", "b", "timestamp").as_deref(),
            Some("TIMESTAMP(3) WITHOUT TIME ZONE")
        );
        assert_eq!(pg_type("integer[]", "b", "_int4").as_deref(), Some("INTEGER[]"));
        assert_eq!(pg_type("vector(3)", "b", "vector"), None);
        assert_eq!(
            pg_type("interval day to second(3)", "b", "interval").as_deref(),
            Some("INTERVAL day to second (3)")
        );
    }

    #[test]
    fn points_at_the_error() {
        assert_eq!(
            caret("SELECT * FROM foo", 15),
            "LINE 1: SELECT * FROM foo\n                      ^\n"
        );
    }
}

#[cfg(test)]
mod value_tests {
    use super::*;

    #[test]
    fn reads_arrays_bytea_and_aware_times_as_psycopg2() {
        assert_eq!(to_value(Some("{1,NULL,3}"), Some(&Type::INT4_ARRAY)).repr(), "[1, None, 3]");
        assert_eq!(
            to_value(Some("{{\"a b\",c},{\"q\\\"x\",NULL}}"), Some(&Type::TEXT_ARRAY)).repr(),
            "[['a b', 'c'], ['q\"x', None]]"
        );
        assert_eq!(to_value(Some("{}"), Some(&Type::INT4_ARRAY)).repr(), "[]");
        assert_eq!(to_value(Some("{a}"), Some(&Type::UUID_ARRAY)).repr(), "'{a}'");
        assert_eq!(
            to_value(Some("\\x00ff41"), Some(&Type::BYTEA)).processed().repr(),
            "b'\\x00\\xffA'"
        );
        assert_eq!(bytea("a\\\\b\\001"), Some(b"a\\b\x01".to_vec()));
        assert_eq!(
            to_value(Some("2024-05-06 07:08:09+02"), Some(&Type::TIMESTAMPTZ)).repr(),
            "datetime.datetime(2024, 5, 6, 7, 8, 9, \
             tzinfo=datetime.timezone(datetime.timedelta(seconds=7200)))"
        );
    }
}

#[cfg(test)]
mod libpq_tests {
    use super::*;

    #[test]
    fn shortens_long_lines_as_libpq() {
        let query = format!("SELECT {}nope FROM t", "a, ".repeat(30));
        let expected = format!("LINE 1: ...{}...\n{}^\n", &query[47..107], " ".repeat(61));
        assert_eq!(caret(&query, 98), expected);
        assert_eq!(caret("SELECT 1,\n\tnope", 12), "LINE 2:  nope\n         ^\n");
    }

    #[test]
    fn finds_the_last_statement() {
        assert_eq!(
            last_statement("SELECT 1; SELECT 'a;b' AS x; -- done\n"),
            Some("SELECT 'a;b' AS x")
        );
        assert_eq!(last_statement("DO $$ BEGIN; END $$; SELECT 2"), Some("SELECT 2"));
        assert_eq!(
            last_statement("SELECT \"x;y\" FROM t /* ; */"),
            Some("SELECT \"x;y\" FROM t /* ; */")
        );
    }

    #[test]
    fn reads_intervals_as_psycopg2() {
        let value = |text| to_value(Some(text), Some(&Type::INTERVAL));
        assert_eq!(
            value("1 year 2 mons 3 days 04:05:06.5").repr(),
            "datetime.timedelta(days=428, seconds=14706, microseconds=500000)"
        );
        assert_eq!(value("-1 days +02:00:00").repr(), "datetime.timedelta(days=-1, seconds=7200)");
        assert_eq!(value("-1 days +02:00:00").str(), "-1 day, 2:00:00");
        assert_eq!(value("00:00:00").repr(), "datetime.timedelta(0)");
        assert_eq!(value("-00:00:01").str(), "-1 day, 23:59:59");
        assert_eq!(value("3 days").str(), "3 days, 0:00:00");
    }
}
