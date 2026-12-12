//! Metadata columns as the Python values langchain-postgres gives
//! documents: asyncpg's result types, in the JSON forms used for them here.
//!
//! | PostgreSQL | Python | here |
//! |---|---|---|
//! | `json`, `jsonb` | `json.loads` of the text | the same value, keys in their order |
//! | `real`, `double precision` | `float` (`real` widened) | number, or the `{"$python_float": …}` object |
//! | `numeric` | `Decimal` | number when a float holds its value exactly as written, else its digits |
//! | `date`, `time`, `timestamp` | `datetime` objects | `isoformat()` |
//! | `timestamptz` | `datetime` in UTC | `isoformat()` |
//! | `interval` | `timedelta` | `str()` |
//! | `bytea` | `bytes` | base64 text, as elsewhere in this workspace |
//! | arrays | `list` | array |
//! | other types | their text | the same |

use base64::Engine as _;
use chrono::{DateTime, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use langchain_core::utils::python::float_value;
use serde_json::{Value, json};

/// The select expression of column `name`: its type, its JSON form (dates in
/// ISO form whatever the session's `DateStyle`) and its text.
pub(super) fn select(name: &str) -> String {
    format!(
        "jsonb_build_object('t', pg_typeof(\"{name}\")::text, 'j', to_jsonb(\"{name}\"), 's', \
         \"{name}\"::text) AS \"{name}\""
    )
}

/// The value of a column selected with [`select`].
pub(super) fn read(selected: &Value) -> Value {
    let field = |key| selected.get(key).unwrap_or(&Value::Null);
    let kind = field("t").as_str().unwrap_or_default();
    let Some(text) = field("s").as_str() else { return Value::Null };
    match kind {
        // `to_jsonb` of a `json` value would sort and merge its keys.
        "json" => langchain_core::output_parsers::loads_strict(text)
            .unwrap_or_else(|_| field("j").clone()),
        "numeric" => decimal(text),
        _ => convert(kind, field("j")),
    }
}

fn convert(kind: &str, value: &Value) -> Value {
    if value.is_null() {
        return Value::Null;
    }
    if let Some(member) = kind.strip_suffix("[]") {
        return match value {
            // A dimension of a multidimensional array, or an item.
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::Array(_) if !matches!(member, "json" | "jsonb") => convert(kind, item),
                    item => convert(member, item),
                })
                .collect(),
            other => other.clone(),
        };
    }
    let text = value.as_str();
    let converted = match kind {
        "real" => match text {
            Some(text) => float(text),
            // The shortest digits of the `real`, widened as asyncpg does.
            None => value.to_string().parse::<f32>().ok().map(|f| float_value(f.into())),
        },
        "double precision" => match text {
            Some(text) => float(text),
            None => value.as_f64().map(float_value),
        },
        "numeric" => Some(decimal(&text.map_or_else(|| value.to_string(), str::to_owned))),
        "date" => text.and_then(date),
        "time without time zone" => text.and_then(time),
        "time with time zone" => text.and_then(time_with_zone),
        "timestamp without time zone" => text.and_then(timestamp).map(|t| iso(t, "")),
        "timestamp with time zone" => text.and_then(utc).map(|t| iso(t, "+00:00")),
        "interval" => text.and_then(interval).map(timedelta),
        "bytea" => text.and_then(bytea),
        _ => None,
    };
    converted.unwrap_or_else(|| value.clone())
}

fn float(text: &str) -> Option<Value> {
    text.parse::<f64>().ok().map(float_value)
}

/// `Decimal(text)`: the number when no digit is lost, else the digits.
fn decimal(text: &str) -> Value {
    if let Ok(integer) = text.parse::<i64>() {
        return integer.into();
    }
    // `Decimal` writes `NaN` and the infinities as PostgreSQL does.
    let Some(number) = text.parse::<f64>().ok().filter(|f| f.is_finite()) else {
        return text.into();
    };
    let plain = |digits: &str| match digits.split_once('.') {
        Some((whole, part)) => {
            format!("{whole}.{}", part.trim_end_matches('0')).trim_end_matches('.').to_owned()
        }
        None => digits.to_owned(),
    };
    if plain(&number.to_string()) == plain(text) { json!(number) } else { text.into() }
}

fn date(text: &str) -> Option<Value> {
    let date = match text {
        "infinity" => NaiveDate::from_ymd_opt(9999, 12, 31)?,
        "-infinity" => NaiveDate::from_ymd_opt(1, 1, 1)?,
        text => text.parse().ok()?,
    };
    Some(date.format("%Y-%m-%d").to_string().into())
}

/// `isoformat()` of a time: six digits of fraction, or none.
fn clock(time: NaiveTime) -> String {
    use chrono::Timelike as _;
    let format = if time.nanosecond() == 0 { "%H:%M:%S" } else { "%H:%M:%S%.6f" };
    time.format(format).to_string()
}

fn time(text: &str) -> Option<Value> {
    // PostgreSQL's `24:00:00` is `time(0, 0)` for asyncpg.
    let time = if text == "24:00:00" { NaiveTime::MIN } else { text.parse().ok()? };
    Some(clock(time).into())
}

fn time_with_zone(text: &str) -> Option<Value> {
    let at = text.rfind(['+', '-'])?;
    let (time, offset) = text.split_at(at);
    let offset = if offset.contains(':') { offset.to_owned() } else { format!("{offset}:00") };
    Some(format!("{}{offset}", clock(time.parse().ok()?)).into())
}

/// `datetime.max` and `datetime.min`, asyncpg's infinities.
fn infinity(text: &str) -> Option<NaiveDateTime> {
    match text {
        "infinity" => NaiveDate::from_ymd_opt(9999, 12, 31)?.and_hms_micro_opt(23, 59, 59, 999_999),
        "-infinity" => NaiveDate::from_ymd_opt(1, 1, 1)?.and_hms_opt(0, 0, 0),
        _ => None,
    }
}

fn timestamp(text: &str) -> Option<NaiveDateTime> {
    infinity(text).or_else(|| text.parse().ok())
}

fn utc(text: &str) -> Option<NaiveDateTime> {
    infinity(text).or_else(|| {
        DateTime::parse_from_rfc3339(text).ok().map(|t| t.with_timezone(&Utc).naive_utc())
    })
}

fn iso(time: NaiveDateTime, offset: &str) -> Value {
    format!("{}T{}{offset}", time.format("%Y-%m-%d"), clock(time.time())).into()
}

/// An interval in PostgreSQL's default output style as asyncpg's
/// `timedelta`, in days and microseconds: a year is 365 days, a month 30.
fn interval(text: &str) -> Option<(i64, i64)> {
    let (mut days, mut micros) = (0_i64, 0_i64);
    let mut tokens = text.split_whitespace();
    while let Some(token) = tokens.next() {
        if token.contains(':') {
            let sign = if token.starts_with('-') { -1 } else { 1 };
            let (whole, fraction) = token
                .trim_start_matches(['-', '+'])
                .split_once('.')
                .unwrap_or((token.trim_start_matches(['-', '+']), ""));
            let mut seconds = 0_i64;
            for part in whole.split(':') {
                seconds = seconds.checked_mul(60)?.checked_add(part.parse().ok()?)?;
            }
            let fraction: i64 = format!("{fraction:0<6}").get(..6)?.parse().ok()?;
            micros = sign * seconds.checked_mul(1_000_000)?.checked_add(fraction)?;
        } else {
            let count: i64 = token.parse().ok()?;
            let unit = match tokens.next()?.as_bytes().first()? {
                b'y' => 365,
                b'm' => 30,
                b'd' => 1,
                _ => return None,
            };
            days = days.checked_add(count.checked_mul(unit)?)?;
        }
    }
    Some((days, micros))
}

/// `str(timedelta)`.
fn timedelta((days, micros): (i64, i64)) -> Value {
    const DAY: i64 = 86_400_000_000;
    let days = days + micros.div_euclid(DAY);
    let micros = micros.rem_euclid(DAY);
    let seconds = micros / 1_000_000;
    let mut out = match days {
        0 => String::new(),
        1 | -1 => format!("{days} day, "),
        _ => format!("{days} days, "),
    };
    out.push_str(&format!("{}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60));
    if micros % 1_000_000 != 0 {
        out.push_str(&format!(".{:06}", micros % 1_000_000));
    }
    out.into()
}

fn bytea(text: &str) -> Option<Value> {
    let hex = text.strip_prefix("\\x")?;
    let bytes: Option<Vec<u8>> = (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(hex.get(i..i + 2)?, 16).ok())
        .collect();
    Some(base64::engine::general_purpose::STANDARD.encode(bytes?).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(kind: &str, json: Value, text: &str) -> Value {
        read(&json!({"t": kind, "j": json, "s": text}))
    }

    #[test]
    fn columns_read_as_asyncpg_s_values() {
        assert_eq!(read(&json!({"t": "date", "j": null, "s": null})), Value::Null);
        let same = |kind: &str, json: Value| {
            let text = json.as_str().map_or_else(|| json.to_string(), str::to_owned);
            value(kind, json, &text)
        };
        assert_eq!(same("integer", json!(3)), json!(3));
        assert_eq!(same("boolean", json!(true)), json!(true));
        assert_eq!(same("date", json!("2024-01-02")), "2024-01-02");
        let naive = "timestamp without time zone";
        assert_eq!(same(naive, json!("2024-01-02T03:04:05")), "2024-01-02T03:04:05");
        assert_eq!(same(naive, json!("2024-01-02T03:04:05.5")), "2024-01-02T03:04:05.500000");
        assert_eq!(same(naive, json!("infinity")), "9999-12-31T23:59:59.999999");
        let aware = "timestamp with time zone";
        assert_eq!(same(aware, json!("2024-01-02T01:04:05+03:00")), "2024-01-01T22:04:05+00:00");
        assert_eq!(same("time without time zone", json!("03:04:05.25")), "03:04:05.250000");
        assert_eq!(same("time with time zone", json!("03:04:05+02")), "03:04:05+02:00");
        assert_eq!(same("interval", json!("1 year 2 mons 1 day 02:00:00")), "426 days, 2:00:00");
        assert_eq!(same("interval", json!("-00:00:01.5")), "-1 day, 23:59:58.500000");
        assert_eq!(same("bytea", json!("\\x6869")), "aGk=");
        assert_eq!(same("uuid", json!("a-b")), "a-b");
    }

    #[test]
    fn numbers_keep_their_values() {
        assert_eq!(value("real", json!(0.1), "0.1"), json!(0.100_000_001_490_116_12));
        assert_eq!(value("double precision", json!("NaN"), "NaN"), json!({"$python_float": "NaN"}));
        assert_eq!(
            value("double precision", json!("-Infinity"), "-Infinity"),
            json!({"$python_float": "-Infinity"})
        );
        assert_eq!(value("numeric", json!(1.1), "1.10"), json!(1.1));
        assert_eq!(value("numeric", json!(7), "7"), json!(7));
        let digits = "0.1234567890123456789012345";
        assert_eq!(value("numeric", json!(0.12), digits), digits);
    }

    #[test]
    fn json_and_arrays_keep_their_structure() {
        let read = value("json", json!({"a": 1, "bb": 2}), r#"{"bb": 2, "a": 1}"#);
        assert_eq!(read.to_string(), r#"{"bb":2,"a":1}"#);
        let days = value("date[]", json!([["2024-01-02", null]]), "{{2024-01-02,NULL}}");
        assert_eq!(days, json!([["2024-01-02", null]]));
        let times = "timestamp with time zone[]";
        assert_eq!(
            value(times, json!(["2024-01-02T01:00:00+01:00"]), "{}"),
            json!(["2024-01-02T00:00:00+00:00"])
        );
        assert_eq!(value("jsonb[]", json!([[1], {"a": 1}]), "{}"), json!([[1], {"a": 1}]));
    }
}
