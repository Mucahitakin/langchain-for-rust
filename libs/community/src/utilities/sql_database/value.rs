//! Values read from a database, written as Python's `str` and `repr` of
//! what the Python drivers return for them (`sqlite3`, `psycopg2`).

use std::fmt::Write as _;

use serde_json::Value;

/// A value as the Python driver hands it over.
// Some variants only come from PostgreSQL.
#[cfg_attr(not(feature = "sql-database-postgres"), allow(dead_code))]
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PyValue {
    /// `None`.
    None,
    /// `bool`.
    Bool(bool),
    /// `int`.
    Int(i64),
    /// `int` too large for 64 bits, as its digits.
    BigInt(String),
    /// `float`.
    Float(f64),
    /// `decimal.Decimal`, as its digits.
    Decimal(String),
    /// `str`.
    Str(String),
    /// `bytes`.
    Bytes(Vec<u8>),
    /// `datetime.date`, as `YYYY-MM-DD`.
    Date(String),
    /// `datetime.datetime` without a time zone, as `YYYY-MM-DD HH:MM:SS[.f]`.
    DateTime(String),
    /// `datetime.datetime` with a fixed-offset `datetime.timezone`, as
    /// PostgreSQL writes a `timestamptz` (`… HH:MM:SS[.f]+HH[:MM[:SS]]`).
    DateTimeTz(String),
    /// `datetime.time`, as `HH:MM:SS[.f]` with an optional offset.
    Time(String),
    /// `datetime.timedelta`, as microseconds; what psycopg2 returns for an
    /// `interval`.
    TimeDelta(i128),
    /// `memoryview`, what psycopg2 returns for `bytea`.
    MemoryView(Vec<u8>),
    /// `list`, what psycopg2 returns for an array.
    List(Vec<PyValue>),
    /// A parsed JSON value (`dict`, `list`, …).
    Json(Value),
}

impl PyValue {
    /// Python's `str`.
    pub(crate) fn str(&self) -> String {
        match self {
            Self::Str(text) | Self::Decimal(text) | Self::Date(text) | Self::BigInt(text) => {
                text.clone()
            }
            Self::DateTime(text) => normal_datetime(text).unwrap_or_else(|| text.clone()),
            Self::DateTimeTz(text) => match split_offset(text) {
                Some((local, offset)) => match normal_datetime(local) {
                    Some(local) => format!("{local}{}", iso_offset(offset)),
                    None => text.clone(),
                },
                None => text.clone(),
            },
            Self::Time(text) => {
                let (local, offset) = split_offset(text).unwrap_or((text, i64::MIN));
                match time_parts(local) {
                    Some((h, m, s, us)) => {
                        let mut out = format!("{h:02}:{m:02}:{s:02}");
                        if us != 0 {
                            let _ = write!(out, ".{us:06}");
                        }
                        if offset != i64::MIN {
                            out.push_str(&iso_offset(offset));
                        }
                        out
                    }
                    None => text.clone(),
                }
            }
            Self::TimeDelta(micros) => {
                let (days, seconds, us) = timedelta_parts(*micros);
                let mut out = String::new();
                if days != 0 {
                    let plural = if days.abs() == 1 { "" } else { "s" };
                    let _ = write!(out, "{days} day{plural}, ");
                }
                let _ =
                    write!(out, "{}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
                if us != 0 {
                    let _ = write!(out, ".{us:06}");
                }
                out
            }
            Self::Json(Value::String(text)) => text.clone(),
            other => other.repr(),
        }
    }

    /// Python's `repr`.
    pub(crate) fn repr(&self) -> String {
        match self {
            Self::None => "None".into(),
            Self::Bool(true) => "True".into(),
            Self::Bool(false) => "False".into(),
            Self::Int(n) => n.to_string(),
            Self::BigInt(text) => text.clone(),
            Self::Float(f) => python_float(*f),
            Self::Decimal(text) => format!("Decimal('{text}')"),
            Self::Str(text) => repr_str(text),
            Self::Bytes(bytes) => repr_bytes(bytes),
            Self::MemoryView(bytes) => repr_memoryview(bytes),
            Self::TimeDelta(micros) => {
                let (days, seconds, us) = timedelta_parts(*micros);
                let parts: Vec<String> =
                    [("days", days), ("seconds", seconds), ("microseconds", us)]
                        .into_iter()
                        .filter(|(_, v)| *v != 0)
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect();
                if parts.is_empty() {
                    "datetime.timedelta(0)".into()
                } else {
                    format!("datetime.timedelta({})", parts.join(", "))
                }
            }
            Self::List(items) => {
                format!("[{}]", items.iter().map(Self::repr).collect::<Vec<_>>().join(", "))
            }
            Self::Date(text) => match date_parts(text) {
                Some((y, m, d)) => format!("datetime.date({y}, {m}, {d})"),
                None => repr_str(text),
            },
            Self::DateTime(text) => repr_datetime(text, None).unwrap_or_else(|| repr_str(text)),
            Self::DateTimeTz(text) => split_offset(text)
                .and_then(|(local, offset)| repr_datetime(local, Some(offset)))
                .unwrap_or_else(|| repr_str(text)),
            Self::Time(text) => {
                let (local, offset) = match split_offset(text) {
                    Some((local, offset)) => (local, Some(offset)),
                    None => (text.as_str(), None),
                };
                match time_parts(local) {
                    Some((h, m, s, us)) => {
                        let mut out = format!("datetime.time({h}, {m}");
                        push_seconds(&mut out, s, us);
                        if let Some(offset) = offset {
                            let _ = write!(out, ", tzinfo={}", repr_timezone(offset));
                        }
                        out.push(')');
                        out
                    }
                    None => repr_str(text),
                }
            }
            Self::Json(value) => repr_json(value),
        }
    }

    /// The value as SQLAlchemy's result processing of a typed column
    /// leaves it: `LargeBinary` turns a `memoryview` into `bytes`.
    #[cfg_attr(not(feature = "sql-database-postgres"), allow(dead_code))]
    pub(crate) fn processed(self) -> Self {
        match self {
            Self::MemoryView(bytes) => Self::Bytes(bytes),
            Self::List(items) => Self::List(items.into_iter().map(Self::processed).collect()),
            other => other,
        }
    }
}

/// `timedelta`'s normalized days, seconds and microseconds.
fn timedelta_parts(micros: i128) -> (i128, i128, i128) {
    let days = micros.div_euclid(86_400_000_000);
    let rest = micros.rem_euclid(86_400_000_000);
    (days, rest / 1_000_000, rest % 1_000_000)
}

fn push_seconds(out: &mut String, s: u32, us: u32) {
    if s != 0 || us != 0 {
        let _ = write!(out, ", {s}");
    }
    if us != 0 {
        let _ = write!(out, ", {us}");
    }
}

fn repr_datetime(text: &str, offset: Option<i64>) -> Option<String> {
    let (y, mo, d, h, mi, s, us) = datetime_parts(text)?;
    let mut out = format!("datetime.datetime({y}, {mo}, {d}, {h}, {mi}");
    push_seconds(&mut out, s, us);
    if let Some(offset) = offset {
        let _ = write!(out, ", tzinfo={}", repr_timezone(offset));
    }
    out.push(')');
    Some(out)
}

/// Splits PostgreSQL's `+HH[:MM[:SS]]` (or `-…`) off the end of a time,
/// giving the offset in seconds.
fn split_offset(text: &str) -> Option<(&str, i64)> {
    let time_start = text.find([' ', 'T']).map_or(0, |i| i + 1);
    let at = text.get(time_start..)?.rfind(['+', '-'])? + time_start;
    let sign = if text.as_bytes()[at] == b'-' { -1 } else { 1 };
    let mut parts = text.get(at + 1..)?.split(':');
    let mut seconds = 0i64;
    for unit in [3600, 60, 1] {
        if let Some(part) = parts.next() {
            if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            seconds += part.parse::<i64>().ok()? * unit;
        }
    }
    if parts.next().is_some() {
        return None;
    }
    Some((text.get(..at)?, sign * seconds))
}

/// `datetime.timezone`'s `repr` for a fixed offset.
fn repr_timezone(offset: i64) -> String {
    if offset == 0 {
        return "datetime.timezone.utc".into();
    }
    let (days, seconds) = (offset.div_euclid(86_400), offset.rem_euclid(86_400));
    let delta = match (days, seconds) {
        (0, s) => format!("seconds={s}"),
        (d, 0) => format!("days={d}"),
        (d, s) => format!("days={d}, seconds={s}"),
    };
    format!("datetime.timezone(datetime.timedelta({delta}))")
}

/// The `+HH:MM[:SS]` that `str` of an aware datetime ends with.
fn iso_offset(offset: i64) -> String {
    let sign = if offset < 0 { '-' } else { '+' };
    let total = offset.unsigned_abs();
    let (h, m, s) = (total / 3600, total / 60 % 60, total % 60);
    if s == 0 { format!("{sign}{h:02}:{m:02}") } else { format!("{sign}{h:02}:{m:02}:{s:02}") }
}

/// `repr(memoryview)`: `<memory at 0x…>`. Python shows the object's
/// address, which means nothing outside the process; this one is derived
/// from the bytes.
fn repr_memoryview(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash = (hash ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
    format!("<memory at 0x{:012x}>", (hash & 0x0000_7fff_ffff_fff0) | 0x7f00_0000_0000)
}

fn time_parts(text: &str) -> Option<(u32, u32, u32, u32)> {
    let (clock, fraction) = text.split_once('.').unwrap_or((text, ""));
    let mut clock = clock.split(':');
    let h = clock.next()?.parse().ok()?;
    let m = clock.next()?.parse().ok()?;
    let s = clock.next().map_or(Some(0), |s| s.parse().ok())?;
    if !fraction.bytes().all(|b| b.is_ascii_digit()) || fraction.len() > 6 {
        return None;
    }
    let us = if fraction.is_empty() { 0 } else { format!("{fraction:0<6}").parse().ok()? };
    Some((h, m, s, us))
}

/// Python's `truncate_word(content, length=length)`.
pub(crate) fn truncate_word(content: &str, length: usize) -> String {
    const SUFFIX: &str = "...";
    if length == 0 || content.chars().count() <= length {
        return content.to_owned();
    }
    let head: String = content.chars().take(length.saturating_sub(SUFFIX.len())).collect();
    let head = head.rsplit_once(' ').map_or(head.as_str(), |(before, _)| before).to_owned();
    head + SUFFIX
}

fn date_parts(text: &str) -> Option<(i32, u32, u32)> {
    let mut parts = text.splitn(3, '-');
    let y = parts.next()?.parse().ok()?;
    let m = parts.next()?.parse().ok()?;
    let d = parts.next()?.parse().ok()?;
    Some((y, m, d))
}

type DateTimeParts = (i32, u32, u32, u32, u32, u32, u32);

fn datetime_parts(text: &str) -> Option<DateTimeParts> {
    let (date, time) = text.split_once([' ', 'T'])?;
    let (y, mo, d) = date_parts(date)?;
    let (clock, fraction) = time.split_once('.').unwrap_or((time, ""));
    let mut clock = clock.split(':');
    let h = clock.next()?.parse().ok()?;
    let mi = clock.next()?.parse().ok()?;
    let s = clock.next().map_or(Some(0), |s| s.parse().ok())?;
    if !fraction.bytes().all(|b| b.is_ascii_digit()) || fraction.len() > 6 {
        return None;
    }
    let us = if fraction.is_empty() { 0 } else { format!("{fraction:0<6}").parse().ok()? };
    Some((y, mo, d, h, mi, s, us))
}

/// `str(datetime)`: `YYYY-MM-DD HH:MM:SS` and `.ffffff` when not zero.
fn normal_datetime(text: &str) -> Option<String> {
    let (y, mo, d, h, mi, s, us) = datetime_parts(text)?;
    let mut out = format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02}");
    if us != 0 {
        let _ = write!(out, ".{us:06}");
    }
    Some(out)
}

/// Python's `repr` of a `str`.
pub(crate) fn repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if u32::from(c) < 0x20 || u32::from(c) == 0x7f => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c if (0x80..0xa0).contains(&u32::from(c)) => {
                let _ = write!(out, "\\x{:02x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

fn repr_bytes(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { b'"' } else { b'\'' };
    let mut out = String::from("b");
    out.push(char::from(quote));
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b if b == quote => {
                out.push('\\');
                out.push(char::from(b));
            }
            0x20..=0x7e => out.push(char::from(b)),
            b => {
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push(char::from(quote));
    out
}

fn repr_json(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(b) => PyValue::Bool(*b).repr(),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => i.to_string(),
            (_, Some(u), _) => u.to_string(),
            (_, _, Some(f)) => python_float(f),
            _ => n.to_string(),
        },
        Value::String(text) => repr_str(text),
        Value::Array(items) => {
            format!("[{}]", items.iter().map(repr_json).collect::<Vec<_>>().join(", "))
        }
        Value::Object(map) => {
            let items: Vec<String> =
                map.iter().map(|(k, v)| format!("{}: {}", repr_str(k), repr_json(v))).collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// Python's `repr` of a float.
pub(crate) fn python_float(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let scientific = format!("{value:e}");
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    if (-4..16).contains(&exponent) {
        let point = exponent + 1;
        if point <= 0 {
            let zeros = "0".repeat(usize::try_from(-point).unwrap_or(0));
            return format!("{sign}0.{zeros}{digits}");
        }
        let point = usize::try_from(point).unwrap_or(0);
        if digits.len() <= point {
            return format!("{sign}{digits}{}.0", "0".repeat(point - digits.len()));
        }
        return format!("{sign}{}.{}", &digits[..point], &digits[point..]);
    }
    let rest = if digits.len() > 1 { format!(".{}", &digits[1..]) } else { String::new() };
    let exponent_sign = if exponent < 0 { '-' } else { '+' };
    format!("{sign}{}{rest}e{exponent_sign}{:02}", &digits[..1], exponent.unsigned_abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_values_like_python() {
        assert_eq!(PyValue::Str("it's".into()).repr(), "\"it's\"");
        assert_eq!(PyValue::Float(1.0).repr(), "1.0");
        assert_eq!(PyValue::Float(1e20).repr(), "1e+20");
        assert_eq!(PyValue::Decimal("10.50".into()).repr(), "Decimal('10.50')");
        assert_eq!(
            PyValue::DateTime("2020-01-02 03:04:00".into()).repr(),
            "datetime.datetime(2020, 1, 2, 3, 4)"
        );
        assert_eq!(
            PyValue::DateTime("2020-01-02 03:04:05.5".into()).repr(),
            "datetime.datetime(2020, 1, 2, 3, 4, 5, 500000)"
        );
        assert_eq!(PyValue::Date("2020-01-02".into()).repr(), "datetime.date(2020, 1, 2)");
        assert_eq!(PyValue::Bytes(b"a\x00'".to_vec()).repr(), "b\"a\\x00'\"");
        assert_eq!(PyValue::Bool(true).str(), "True");
        assert_eq!(truncate_word("hello big world", 12), "hello...");
        assert_eq!(truncate_word("short", 12), "short");
    }
}

#[cfg(test)]
mod aware_tests {
    use super::*;

    #[test]
    fn writes_psycopg2_s_values_like_python() {
        let utc = PyValue::DateTimeTz("2024-01-02 03:04:05+00".into());
        assert_eq!(
            utc.repr(),
            "datetime.datetime(2024, 1, 2, 3, 4, 5, tzinfo=datetime.timezone.utc)"
        );
        assert_eq!(utc.str(), "2024-01-02 03:04:05+00:00");
        let west = PyValue::DateTimeTz("2024-01-02 03:04:00.25-08".into());
        assert_eq!(
            west.repr(),
            "datetime.datetime(2024, 1, 2, 3, 4, 0, 250000, \
             tzinfo=datetime.timezone(datetime.timedelta(days=-1, seconds=57600)))"
        );
        assert_eq!(west.str(), "2024-01-02 03:04:00.250000-08:00");
        let india = PyValue::DateTimeTz("2024-01-02 03:04:00+05:30".into());
        assert_eq!(
            india.repr(),
            "datetime.datetime(2024, 1, 2, 3, 4, \
             tzinfo=datetime.timezone(datetime.timedelta(seconds=19800)))"
        );
        assert_eq!(PyValue::Time("13:30:00".into()).repr(), "datetime.time(13, 30)");
        assert_eq!(PyValue::Time("13:30:00".into()).str(), "13:30:00");
        let list = PyValue::List(vec![PyValue::Int(1), PyValue::None, PyValue::Str("a".into())]);
        assert_eq!(list.repr(), "[1, None, 'a']");
        assert_eq!(list.str(), "[1, None, 'a']");
        assert!(PyValue::MemoryView(vec![0, 1]).repr().starts_with("<memory at 0x"));
        assert_eq!(PyValue::MemoryView(vec![0, 1]).processed().repr(), "b'\\x00\\x01'");
    }
}
