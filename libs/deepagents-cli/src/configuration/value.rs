//! Python-shaped configuration values: what `tomllib` parses and what the
//! resolver hands back, with Python's `str`, `repr`, truthiness and
//! `json.dumps(..., default=str)` renderings.

use std::path::PathBuf;

use serde_json::Value as Json;
use toml_edit::{Datetime, Offset};

use crate::paths::py_repr;

/// One configuration value, shaped like the Python object it stands for.
#[derive(Debug, Clone, PartialEq)]
pub enum PyValue {
    /// `None`.
    None,
    /// A `bool`.
    Bool(bool),
    /// An `int`.
    Int(i64),
    /// A `float`.
    Float(f64),
    /// A `str`.
    Str(String),
    /// A `list`.
    List(Vec<PyValue>),
    /// A `tuple` (validated model allowlists).
    Tuple(Vec<PyValue>),
    /// A `dict` with string keys, in insertion order.
    Dict(Vec<(String, PyValue)>),
    /// A TOML date, time or datetime (`datetime.date`/`time`/`datetime`).
    Datetime(Datetime),
    /// A `pathlib.Path`.
    Path(PathBuf),
}

impl PyValue {
    /// A string value.
    pub fn str(text: impl Into<String>) -> Self {
        Self::Str(text.into())
    }

    /// The string, when this is one.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(text) => Some(text),
            _ => None,
        }
    }

    /// The table, when this is one.
    pub fn as_dict(&self) -> Option<&[(String, PyValue)]> {
        match self {
            Self::Dict(items) => Some(items),
            _ => None,
        }
    }

    /// Whether this is a `dict`.
    pub fn is_dict(&self) -> bool {
        matches!(self, Self::Dict(_))
    }

    /// One key of a table.
    pub fn get(&self, key: &str) -> Option<&PyValue> {
        self.as_dict()?.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// Python's `bool(value)`.
    pub fn truthy(&self) -> bool {
        match self {
            Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::List(items) | Self::Tuple(items) => !items.is_empty(),
            Self::Dict(items) => !items.is_empty(),
            Self::Datetime(_) | Self::Path(_) => true,
        }
    }

    /// Python's `type(value).__name__`.
    pub fn type_name(&self) -> &'static str {
        match self {
            Self::None => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::List(_) => "list",
            Self::Tuple(_) => "tuple",
            Self::Dict(_) => "dict",
            Self::Datetime(dt) => match (dt.date.is_some(), dt.time.is_some()) {
                (true, true) => "datetime",
                (true, false) => "date",
                _ => "time",
            },
            Self::Path(_) => path_class(),
        }
    }

    /// Python's `str(value)`.
    pub fn py_str(&self) -> String {
        match self {
            Self::Str(text) => text.clone(),
            Self::Datetime(dt) => datetime_str(dt),
            Self::Path(path) => path.display().to_string(),
            other => other.py_repr(),
        }
    }

    /// Python's `repr(value)`.
    pub fn py_repr(&self) -> String {
        match self {
            Self::None => "None".into(),
            Self::Bool(true) => "True".into(),
            Self::Bool(false) => "False".into(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => float_repr(*f),
            Self::Str(text) => py_repr(text),
            Self::List(items) => {
                format!("[{}]", items.iter().map(Self::py_repr).collect::<Vec<_>>().join(", "))
            }
            Self::Tuple(items) if items.len() == 1 => format!("({},)", items[0].py_repr()),
            Self::Tuple(items) => {
                format!("({})", items.iter().map(Self::py_repr).collect::<Vec<_>>().join(", "))
            }
            Self::Dict(items) => format!(
                "{{{}}}",
                items
                    .iter()
                    .map(|(k, v)| format!("{}: {}", py_repr(k), v.py_repr()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Datetime(dt) => datetime_repr(dt),
            Self::Path(path) => {
                let posix = path.display().to_string().replace('\\', "/");
                format!("{}({})", path_class(), py_repr(&posix))
            }
        }
    }

    /// `json.dumps(value, default=str)` as a JSON value: dates and paths
    /// become their `str`, tuples become arrays.
    pub fn to_json(&self) -> Json {
        match self {
            Self::None => Json::Null,
            Self::Bool(b) => Json::Bool(*b),
            Self::Int(i) => Json::from(*i),
            Self::Float(f) => serde_json::Number::from_f64(*f)
                .map_or_else(|| Json::String(float_repr(*f)), Json::Number),
            Self::Str(text) => Json::String(text.clone()),
            Self::List(items) | Self::Tuple(items) => {
                Json::Array(items.iter().map(Self::to_json).collect())
            }
            Self::Dict(items) => {
                Json::Object(items.iter().map(|(k, v)| (k.clone(), v.to_json())).collect())
            }
            Self::Datetime(_) | Self::Path(_) => Json::String(self.py_str()),
        }
    }

    /// Deep equality the way Python's `==` compares these values (an int
    /// equals a float of the same value).
    pub fn py_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Float(b)) | (Self::Float(b), Self::Int(a)) => {
                #[allow(clippy::cast_precision_loss)]
                let a = *a as f64;
                a == *b
            }
            (Self::Bool(a), Self::Int(b)) | (Self::Int(b), Self::Bool(a)) => i64::from(*a) == *b,
            (Self::List(a), Self::List(b)) | (Self::Tuple(a), Self::Tuple(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.py_eq(y))
            }
            (Self::Dict(a), Self::Dict(b)) => {
                a.len() == b.len()
                    && a.iter().all(|(k, v)| b.iter().any(|(k2, v2)| k == k2 && v.py_eq(v2)))
            }
            _ => self == other,
        }
    }
}

fn path_class() -> &'static str {
    if cfg!(windows) { "WindowsPath" } else { "PosixPath" }
}

/// Python's `repr(float)`: the shortest round-tripping digits, in
/// scientific notation below `1e-4` and from `1e16`.
pub fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{value:e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((sci.as_str(), "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let sign = if negative { "-" } else { "" };
    if !(-4..16).contains(&exponent) {
        let (first, rest) = digits.split_at(1);
        let mantissa = if rest.is_empty() { first.to_owned() } else { format!("{first}.{rest}") };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        return format!("{sign}{mantissa}e{exp_sign}{:02}", exponent.abs());
    }
    let point = exponent + 1;
    let body = if point <= 0 {
        format!("0.{}{digits}", "0".repeat(usize::try_from(-point).unwrap_or(0)))
    } else {
        let point = usize::try_from(point).unwrap_or(0);
        if digits.len() <= point {
            format!("{digits}{}.0", "0".repeat(point - digits.len()))
        } else {
            format!("{}.{}", &digits[..point], &digits[point..])
        }
    };
    format!("{sign}{body}")
}

fn microseconds(nanosecond: Option<u32>) -> u32 {
    nanosecond.unwrap_or(0) / 1000
}

fn offset_seconds(offset: Offset) -> i32 {
    match offset {
        Offset::Z => 0,
        Offset::Custom { minutes } => i32::from(minutes) * 60,
    }
}

fn offset_str(offset: Offset) -> String {
    let seconds = offset_seconds(offset);
    let sign = if seconds < 0 { '-' } else { '+' };
    let abs = seconds.abs();
    format!("{sign}{:02}:{:02}", abs / 3600, (abs % 3600) / 60)
}

fn time_str(hour: u8, minute: u8, second: u8, micro: u32) -> String {
    if micro == 0 {
        format!("{hour:02}:{minute:02}:{second:02}")
    } else {
        format!("{hour:02}:{minute:02}:{second:02}.{micro:06}")
    }
}

/// Python's `str` of a `tomllib` date, time or datetime.
fn datetime_str(dt: &Datetime) -> String {
    let date = dt.date.map(|d| format!("{:04}-{:02}-{:02}", d.year, d.month, d.day));
    let time = dt
        .time
        .map(|t| time_str(t.hour, t.minute, t.second.unwrap_or(0), microseconds(t.nanosecond)));
    let offset = dt.offset.map(offset_str).unwrap_or_default();
    match (date, time) {
        (Some(d), Some(t)) => format!("{d} {t}{offset}"),
        (Some(d), None) => d,
        (None, Some(t)) => t,
        (None, None) => String::new(),
    }
}

fn tz_repr(offset: Offset) -> String {
    let seconds = offset_seconds(offset);
    if seconds == 0 {
        return "datetime.timezone.utc".into();
    }
    let delta = if seconds < 0 {
        format!("datetime.timedelta(days=-1, seconds={})", 86_400 + seconds)
    } else {
        format!("datetime.timedelta(seconds={seconds})")
    };
    format!("datetime.timezone({delta})")
}

/// Python's `repr` of a `tomllib` date, time or datetime.
fn datetime_repr(dt: &Datetime) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(d) = dt.date {
        parts.extend([d.year.to_string(), d.month.to_string(), d.day.to_string()]);
    }
    if let Some(t) = dt.time {
        parts.extend([t.hour.to_string(), t.minute.to_string()]);
        let second = t.second.unwrap_or(0);
        let micro = microseconds(t.nanosecond);
        if second != 0 || micro != 0 {
            parts.push(second.to_string());
        }
        if micro != 0 {
            parts.push(micro.to_string());
        }
    }
    if let Some(offset) = dt.offset {
        parts.push(format!("tzinfo={}", tz_repr(offset)));
    }
    let class = match (dt.date.is_some(), dt.time.is_some()) {
        (true, true) => "datetime",
        (true, false) => "date",
        _ => "time",
    };
    format!("datetime.{class}({})", parts.join(", "))
}

/// The value of a `toml_edit` value, as `tomllib` returns it.
pub fn from_toml_value(value: &toml_edit::Value) -> PyValue {
    match value {
        toml_edit::Value::String(s) => PyValue::Str(s.value().clone()),
        toml_edit::Value::Integer(i) => PyValue::Int(*i.value()),
        toml_edit::Value::Float(f) => PyValue::Float(*f.value()),
        toml_edit::Value::Boolean(b) => PyValue::Bool(*b.value()),
        toml_edit::Value::Datetime(d) => PyValue::Datetime(*d.value()),
        toml_edit::Value::Array(items) => {
            PyValue::List(items.iter().map(from_toml_value).collect())
        }
        toml_edit::Value::InlineTable(table) => {
            PyValue::Dict(table.iter().map(|(k, v)| (k.to_owned(), from_toml_value(v))).collect())
        }
    }
}

/// The value of a `toml_edit` item, as `tomllib` returns it.
pub fn from_toml_item(item: &toml_edit::Item) -> PyValue {
    match item {
        toml_edit::Item::None => PyValue::None,
        toml_edit::Item::Value(value) => from_toml_value(value),
        toml_edit::Item::Table(table) => from_toml_table(table),
        toml_edit::Item::ArrayOfTables(tables) => {
            PyValue::List(tables.iter().map(from_toml_table).collect())
        }
    }
}

/// A `toml_edit` table as a Python `dict`.
pub fn from_toml_table(table: &toml_edit::Table) -> PyValue {
    PyValue::Dict(table.iter().map(|(k, v)| (k.to_owned(), from_toml_item(v))).collect())
}

/// Parses TOML text as `tomllib.loads` does.
///
/// # Errors
///
/// The parse error, rendered like `tomllib`'s message with its position.
pub fn parse_toml(text: &str) -> Result<PyValue, String> {
    match text.parse::<toml_edit::DocumentMut>() {
        Ok(doc) => Ok(from_toml_table(doc.as_table())),
        Err(err) => {
            let message = err.message().lines().next().unwrap_or("Invalid TOML").trim().to_owned();
            let message = if message.is_empty() { "Invalid TOML".to_owned() } else { message };
            let Some(span) = err.span() else { return Err(message) };
            let before = text.get(..span.start).unwrap_or(text);
            let line = before.matches('\n').count() + 1;
            let column = before.rsplit('\n').next().map_or(0, |l| l.chars().count()) + 1;
            Err(format!("{message} (at line {line}, column {column})"))
        }
    }
}
