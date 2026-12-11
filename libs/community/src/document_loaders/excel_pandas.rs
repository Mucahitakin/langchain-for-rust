//! Worksheet cells as `pandas.read_excel(..., keep_default_na=False,
//! na_values=[""])` types them (openpyxl values, `maybe_convert_numeric`,
//! `maybe_convert_bool`, datetime inference, the `str` dtype of pandas 3)
//! and as `DataFrameFormatter.format_col` / `str()` render them.

use calamine::Data;
use chrono::{Duration, NaiveDate, NaiveDateTime, NaiveTime, Timelike};

use super::unstructured_elements::py_strip;

/// A worksheet value as openpyxl reads it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cell {
    /// A blank cell (`NaN` once read).
    Empty,
    /// A number without a fraction.
    Int(i64),
    /// Any other number.
    Float(f64),
    /// A boolean.
    Bool(bool),
    /// Text.
    Text(String),
    /// A date and time (millisecond precision).
    DateTime(NaiveDateTime),
    /// A time of day (a date value below one).
    Time(NaiveTime),
    /// A duration in microseconds (a `[h]:mm:ss` value).
    Duration(i64),
}

/// `from_excel` of openpyxl for the 1900 or 1904 epoch.
fn from_excel(value: f64, is_1904: bool) -> Option<Cell> {
    let day = value.div_euclid(1.0);
    let fraction = value - day;
    #[allow(clippy::cast_possible_truncation)]
    let ms = (fraction * 86_400_000.0).round_ties_even() as i64;
    if (0.0..1.0).contains(&value) && ms < 86_400_000 {
        let time = NaiveTime::MIN + Duration::milliseconds(ms);
        return Some(Cell::Time(time));
    }
    let (epoch, day) = if is_1904 {
        (NaiveDate::from_ymd_opt(1904, 1, 1)?, day)
    } else if 0.0 < value && value < 60.0 {
        (NaiveDate::from_ymd_opt(1899, 12, 30)?, day + 1.0)
    } else {
        (NaiveDate::from_ymd_opt(1899, 12, 30)?, day)
    };
    #[allow(clippy::cast_possible_truncation)]
    let days = Duration::try_days(day as i64)?;
    let at = epoch.and_time(NaiveTime::MIN).checked_add_signed(days)?;
    Some(Cell::DateTime(at.checked_add_signed(Duration::milliseconds(ms))?))
}

impl Cell {
    /// `_convert_cell` of pandas' openpyxl reader.
    pub(crate) fn from_data(data: &Data) -> Self {
        match data {
            Data::Empty | Data::Error(_) => Self::Empty,
            Data::String(s) if s.is_empty() => Self::Empty,
            Data::String(s) => Self::Text(s.clone()),
            Data::Int(i) => Self::Int(*i),
            Data::Float(f) => Self::number(*f),
            Data::Bool(b) => Self::Bool(*b),
            Data::DateTime(dt) => {
                let value = dt.as_f64();
                if dt.is_duration() {
                    // -- `timedelta(days=value)` rounded to milliseconds --
                    #[allow(clippy::cast_possible_truncation)]
                    let micros = (value * 86_400_000_000.0).round() as i64;
                    let rounded = if micros % 1_000_000 == 0 {
                        micros
                    } else {
                        let seconds = micros.div_euclid(1_000_000) * 1_000_000;
                        let rest = micros.rem_euclid(1_000_000);
                        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                        let rest = ((rest as f64) / 1000.0).round_ties_even() as i64 * 1000;
                        seconds + rest
                    };
                    return Self::Duration(rounded);
                }
                // -- the 1904 epoch is told by calamine's own conversion --
                let is_1904 = match (dt.as_datetime(), from_excel(value, false)) {
                    (Some(c), Some(Self::DateTime(mine))) => (c - mine).num_days().abs() > 1,
                    _ => false,
                };
                from_excel(value, is_1904).unwrap_or(Self::Float(value))
            }
            Data::DateTimeIso(s) => NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S%.f")
                .map(Self::DateTime)
                .or_else(|_| {
                    NaiveDate::parse_from_str(s, "%Y-%m-%d")
                        .map(|d| Self::DateTime(d.and_time(NaiveTime::MIN)))
                })
                .unwrap_or_else(|_| Self::Text(s.clone())),
            Data::DurationIso(s) => Self::Text(s.clone()),
        }
    }

    /// `int(value)` when it equals the value, else the float.
    fn number(f: f64) -> Self {
        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        if f.fract() == 0.0 && f.abs() < 9.223_372_036_854_775e18 {
            return Self::Int(f as i64);
        }
        Self::Float(f)
    }

    pub(crate) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }
}

/// The dtype pandas gives a column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dtype {
    Int,
    Float,
    Bool,
    DateTime,
    TimeDelta,
    Str,
    Object,
}

/// A number `maybe_convert_numeric` reads from text.
fn parse_numeric(text: &str) -> Option<Cell> {
    let t = text.trim_matches(|c: char| c.is_ascii_whitespace());
    let body = t.strip_prefix(['+', '-']).unwrap_or(t);
    if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
        return Some(match t.parse::<i64>() {
            Ok(i) => Cell::Int(i),
            Err(_) => Cell::Float(t.parse().ok()?),
        });
    }
    let lower = body.to_ascii_lowercase();
    if lower == "inf" || lower == "infinity" {
        return Some(Cell::Float(if t.starts_with('-') {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }));
    }
    let (mantissa, exponent) = match body.find(['e', 'E']) {
        Some(i) => (&body[..i], Some(&body[i + 1..])),
        None => (body, None),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = |s: &str| s.bytes().all(|b| b.is_ascii_digit());
    let mantissa_ok = digits(int)
        && digits(frac)
        && !(int.is_empty() && frac.is_empty())
        && (mantissa.contains('.') || exponent.is_some());
    let exponent_ok = exponent.is_none_or(|e| {
        let e = e.strip_prefix(['+', '-']).unwrap_or(e);
        !e.is_empty() && digits(e)
    });
    if mantissa_ok && exponent_ok { t.parse().ok().map(Cell::Float) } else { None }
}

/// Types a column as `read_excel` does, converting its values.
pub(crate) fn infer_column(values: &[Cell]) -> (Dtype, Vec<Cell>) {
    let present: Vec<&Cell> = values.iter().filter(|c| !c.is_empty()).collect();
    let any_empty = present.len() < values.len();
    if present.is_empty() {
        return (Dtype::Float, values.to_vec());
    }
    if present.iter().any(|c| matches!(c, Cell::DateTime(_) | Cell::Time(_) | Cell::Duration(_))) {
        let dtype = if present.iter().all(|c| matches!(c, Cell::DateTime(_))) {
            Dtype::DateTime
        } else if present.iter().all(|c| matches!(c, Cell::Duration(_))) {
            Dtype::TimeDelta
        } else {
            Dtype::Object
        };
        return (dtype, values.to_vec());
    }
    // -- `maybe_convert_numeric` --
    let numeric: Option<Vec<Cell>> = values
        .iter()
        .map(|c| match c {
            Cell::Text(t) => parse_numeric(t),
            other => Some(other.clone()),
        })
        .collect();
    if let Some(numeric) = numeric {
        let all_bool = present.iter().all(|c| matches!(c, Cell::Bool(_)));
        if all_bool && !any_empty {
            return (Dtype::Bool, values.to_vec());
        }
        let float = any_empty || numeric.iter().any(|c| matches!(c, Cell::Float(_)));
        #[allow(clippy::cast_precision_loss)]
        let converted = numeric
            .into_iter()
            .map(|c| match (c, float) {
                (Cell::Bool(b), true) => Cell::Float(f64::from(u8::from(b))),
                (Cell::Bool(b), false) => Cell::Int(i64::from(b)),
                (Cell::Int(i), true) => Cell::Float(i as f64),
                (c, _) => c,
            })
            .collect();
        return (if float { Dtype::Float } else { Dtype::Int }, converted);
    }
    // -- `maybe_convert_bool` with the default true and false values --
    let as_bool = |c: &Cell| match c {
        Cell::Bool(b) => Some(*b),
        Cell::Text(t) if matches!(t.as_str(), "True" | "TRUE" | "true") => Some(true),
        Cell::Text(t) if matches!(t.as_str(), "False" | "FALSE" | "false") => Some(false),
        _ => None,
    };
    if !any_empty && present.iter().all(|c| as_bool(c).is_some()) {
        let converted = values.iter().map(|c| as_bool(c).map_or(Cell::Empty, Cell::Bool)).collect();
        return (Dtype::Bool, converted);
    }
    let dtype =
        if present.iter().all(|c| matches!(c, Cell::Text(_))) { Dtype::Str } else { Dtype::Object };
    (dtype, values.to_vec())
}

/// `repr(float)` (and `str(numpy.float64)`): the shortest text that reads
/// back, in exponent form below 1e-4 and from 1e16.
pub(crate) fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let sci = format!("{f:e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if (-4..16).contains(&exponent) {
        let text = format!("{f}");
        if text.contains('.') { text } else { format!("{text}.0") }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

/// Python's `format(f, ".{digits}e")`.
fn py_exp(f: f64, digits: usize) -> String {
    if !f.is_finite() {
        return py_float_repr(f);
    }
    let text = format!("{f:.digits$e}");
    let (mantissa, exponent) = text.split_once('e').unwrap_or((&text, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let sign = if exponent < 0 { '-' } else { '+' };
    format!("{mantissa}e{sign}{:02}", exponent.abs())
}

/// Python's `format(f, ".{digits}f")`.
fn py_fixed(f: f64, digits: usize) -> String {
    if !f.is_finite() {
        return py_float_repr(f);
    }
    format!("{f:.digits$}")
}

/// `display.precision`.
const PRECISION: usize = 6;

/// `_trim_zeros_float`: drops the zeros every number ends with, keeping
/// one digit after the point.
fn trim_zeros_float(values: Vec<String>) -> Vec<String> {
    let is_number = |x: &str| {
        let x = x.trim_start();
        let x = x.strip_prefix(['+', '-']).unwrap_or(x);
        match x.split_once('.') {
            Some((int, frac)) => {
                !int.is_empty()
                    && int.bytes().all(|b| b.is_ascii_digit())
                    && frac.bytes().all(|b| b.is_ascii_digit())
            }
            None => false,
        }
    };
    let mut trimmed = values;
    loop {
        let numbers: Vec<&String> = trimmed.iter().filter(|x| is_number(x)).collect();
        if numbers.is_empty() || !numbers.iter().all(|x| x.ends_with('0')) {
            break;
        }
        for x in &mut trimmed {
            if is_number(x) {
                x.pop();
            }
        }
    }
    trimmed
        .into_iter()
        .map(|x| if is_number(&x) && x.ends_with('.') { x + "0" } else { x })
        .collect()
}

/// `FloatArrayFormatter` (fixed width, no leading space, `na_rep=""`).
fn format_floats(values: &[Option<f64>]) -> Vec<String> {
    let with = |f: &dyn Fn(f64) -> String| {
        trim_zeros_float(values.iter().map(|v| v.map_or_else(String::new, f)).collect())
    };
    let fixed = with(&|v| py_fixed(v, PRECISION));
    let maxlen = fixed.iter().map(|x| x.chars().count()).max().unwrap_or(0);
    let too_long = maxlen > PRECISION + 6;
    let present = values.iter().flatten().map(|v| v.abs());
    let has_large = present.clone().any(|v| v > 1e6);
    #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation)]
    let small = 10f64.powi(-(PRECISION as i32));
    let has_small = present.into_iter().any(|v| v < small && v > 0.0);
    if has_small || (too_long && has_large) { with(&|v| py_exp(v, PRECISION)) } else { fixed }
}

/// `_trim_zeros_single_float(f"{x: .6f}")` of an object column.
fn object_float(f: f64) -> String {
    let text = py_fixed(f, PRECISION);
    let text = text.trim_end_matches('0');
    if text.ends_with('.') { format!("{text}0") } else { text.to_owned() }
}

/// `str(datetime)` / `str(Timestamp)`.
fn datetime_str(dt: &NaiveDateTime) -> String {
    let micros = dt.nanosecond() / 1000;
    let base = dt.format("%Y-%m-%d %H:%M:%S").to_string();
    if micros == 0 { base } else { format!("{base}.{micros:06}") }
}

/// `str(time)`.
fn time_str(t: &NaiveTime) -> String {
    let micros = t.nanosecond() / 1000;
    let base = t.format("%H:%M:%S").to_string();
    if micros == 0 { base } else { format!("{base}.{micros:06}") }
}

/// `str(timedelta)`: `[D day[s], ]H:MM:SS[.ffffff]`.
fn timedelta_str(micros: i64) -> String {
    let days = micros.div_euclid(86_400_000_000);
    let rest = micros.rem_euclid(86_400_000_000);
    let (s, us) = (rest / 1_000_000, rest % 1_000_000);
    let mut out = String::new();
    if days != 0 {
        let plural = if days.abs() == 1 { "" } else { "s" };
        out.push_str(&format!("{days} day{plural}, "));
    }
    out.push_str(&format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60));
    if us != 0 {
        out.push_str(&format!(".{us:06}"));
    }
    out
}

/// `Timedelta._repr_base(format)`: `D days HH:MM:SS[.ffffff]`, or `D days`
/// for whole days unless `long`.
fn timedelta_repr(micros: i64, long: bool) -> String {
    let days = micros.div_euclid(86_400_000_000);
    let rest = micros.rem_euclid(86_400_000_000);
    if rest == 0 && !long {
        return format!("{days} days");
    }
    let (s, us) = (rest / 1_000_000, rest % 1_000_000);
    let seconds = if us == 0 { format!("{:02}", s % 60) } else { format!("{:02}.{us:06}", s % 60) };
    format!("{days} days {:02}:{:02}:{seconds}", s / 3600, s / 60 % 60)
}

/// `pprint_thing(text, escape_chars=("\t", "\r", "\n"))`.
fn escape_controls(text: &str) -> String {
    text.replace('\t', "\\t").replace('\r', "\\r").replace('\n', "\\n")
}

/// `str(value)` of a typed value (a single-cell row of a subtable).
pub(crate) fn value_str(cell: &Cell, dtype: Dtype) -> String {
    match cell {
        Cell::Empty => "nan".into(),
        Cell::Int(i) => i.to_string(),
        Cell::Float(f) => py_float_repr(*f),
        Cell::Bool(b) => if *b { "True" } else { "False" }.into(),
        Cell::Text(t) => t.clone(),
        Cell::DateTime(dt) => datetime_str(dt),
        Cell::Time(t) => time_str(t),
        Cell::Duration(us) if dtype == Dtype::TimeDelta => timedelta_repr(*us, true),
        Cell::Duration(us) => timedelta_str(*us),
    }
}

/// `format_col` of the values of one column of a (sub)table.
pub(crate) fn format_column(values: &[&Cell], dtype: Dtype) -> Vec<String> {
    match dtype {
        Dtype::Float => {
            let floats: Vec<Option<f64>> = values
                .iter()
                .map(|c| match c {
                    Cell::Float(f) => Some(*f),
                    #[allow(clippy::cast_precision_loss)]
                    Cell::Int(i) => Some(*i as f64),
                    _ => None,
                })
                .collect();
            format_floats(&floats)
        }
        Dtype::DateTime => {
            let present: Vec<&NaiveDateTime> = values
                .iter()
                .filter_map(|c| if let Cell::DateTime(d) = c { Some(d) } else { None })
                .collect();
            let dates_only = present.iter().all(|d| d.time() == NaiveTime::MIN);
            let show_us = present.iter().any(|d| d.nanosecond() / 1000 % 1000 != 0);
            let show_ms = present.iter().any(|d| d.nanosecond() != 0);
            values
                .iter()
                .map(|c| match c {
                    Cell::DateTime(d) if dates_only => d.format("%Y-%m-%d").to_string(),
                    Cell::DateTime(d) => {
                        let base = d.format("%Y-%m-%d %H:%M:%S").to_string();
                        let us = d.nanosecond() / 1000;
                        if show_us {
                            format!("{base}.{us:06}")
                        } else if show_ms {
                            format!("{base}.{:03}", us / 1000)
                        } else {
                            base
                        }
                    }
                    _ => String::new(),
                })
                .collect()
        }
        Dtype::TimeDelta => {
            let long = values
                .iter()
                .any(|c| matches!(c, Cell::Duration(us) if us.rem_euclid(86_400_000_000) != 0));
            values
                .iter()
                .map(|c| match c {
                    Cell::Duration(us) => timedelta_repr(*us, long),
                    _ => String::new(),
                })
                .collect()
        }
        _ => values
            .iter()
            .map(|c| match c {
                Cell::Empty => String::new(),
                Cell::Float(f) => object_float(*f),
                Cell::Text(t) => escape_controls(t),
                other => value_str(other, dtype),
            })
            .collect(),
    }
}

/// The column labels `read_excel(header=0)` makes of the first row:
/// `Unnamed: {i}` for blanks, duplicates as `name.1`, `name.2`, ...
pub(crate) fn header_labels(row: &[Cell]) -> Vec<String> {
    let mut seen: Vec<String> = Vec::new();
    let mut out = Vec::new();
    for (i, cell) in row.iter().enumerate() {
        let label = match cell {
            Cell::Empty => format!("Unnamed: {i}"),
            other => value_str(other, Dtype::Object),
        };
        let mut name = label.clone();
        let mut count = 0;
        while seen.contains(&name) {
            count += 1;
            name = format!("{label}.{count}");
        }
        seen.push(name.clone());
        out.push(name);
    }
    out
}

/// The text of a rendered cell, as `HtmlTable` normalizes it.
pub(crate) fn cell_text(value: &str) -> String {
    super::unstructured_elements::py_split_join(py_strip(value))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn text(s: &str) -> Cell {
        Cell::Text(s.into())
    }

    /// `infer_column` then `format_column`, cells normalized.
    fn render(values: &[Cell]) -> (Dtype, Vec<String>) {
        let (dtype, cells) = infer_column(values);
        let refs: Vec<&Cell> = cells.iter().collect();
        (dtype, format_column(&refs, dtype).iter().map(|v| cell_text(v)).collect())
    }

    // Expected values are what pandas 3.1.1 `read_excel(header=None,
    // keep_default_na=False, na_values=[""])` and `format_col` give for an
    // openpyxl workbook with these cells.
    #[test]
    fn numbers_as_pandas_formats_them() {
        use Cell::{Empty, Float, Int};
        let cases: Vec<(Vec<Cell>, Dtype, Vec<&str>)> = vec![
            (vec![Int(1), Int(2), Int(3), Empty], Dtype::Float, vec!["1.0", "2.0", "3.0", ""]),
            (vec![Int(1), Int(2)], Dtype::Int, vec!["1", "2"]),
            (
                vec![Float(1.5), Float(2.25), Empty, Int(3)],
                Dtype::Float,
                vec!["1.50", "2.25", "", "3.00"],
            ),
            (
                vec![Float(1e-7), Int(2), Int(3), Empty],
                Dtype::Float,
                vec!["1.000000e-07", "2.000000e+00", "3.000000e+00", ""],
            ),
            (
                vec![Float(1_234_567.123_456), Int(2), Int(1), Int(5)],
                Dtype::Float,
                vec!["1.234567e+06", "2.000000e+00", "1.000000e+00", "5.000000e+00"],
            ),
            (vec![Float(0.1), Float(1e16)], Dtype::Float, vec!["1.000000e-01", "1.000000e+16"]),
            (vec![Float(1e-5), Int(1)], Dtype::Float, vec!["0.00001", "1.00000"]),
            (vec![Cell::number(-0.0), Float(1.5)], Dtype::Float, vec!["0.0", "1.5"]),
            (
                vec![text("007"), text("12"), text(" 3 "), text("1e3")],
                Dtype::Float,
                vec!["7.0", "12.0", "3.0", "1000.0"],
            ),
            (vec![text("1"), Int(2)], Dtype::Int, vec!["1", "2"]),
            (vec![text("1."), text(".5")], Dtype::Float, vec!["1.0", "0.5"]),
            (vec![text("inf"), text("1")], Dtype::Float, vec!["inf", "1.0"]),
            (vec![text("nan"), text("1")], Dtype::Str, vec!["nan", "1"]),
            (vec![text("1_000"), text("2")], Dtype::Str, vec!["1_000", "2"]),
            (
                vec![text("a"), Int(1), Float(2.5), Float(0.1 + 0.2)],
                Dtype::Object,
                vec!["a", "1", "2.5", "0.3"],
            ),
        ];
        for (values, dtype, expected) in cases {
            assert_eq!(
                render(&values),
                (dtype, expected.iter().map(|s| (*s).to_owned()).collect()),
                "{values:?}"
            );
        }
    }

    #[test]
    fn booleans_dates_and_text() {
        use Cell::{Bool, Empty, Int};
        let dt = |y, m, d, h, mi, ms| {
            Cell::DateTime(
                NaiveDate::from_ymd_opt(y, m, d).unwrap().and_hms_milli_opt(h, mi, 0, ms).unwrap(),
            )
        };
        let cases: Vec<(Vec<Cell>, Dtype, Vec<&str>)> = vec![
            (vec![Bool(true), Bool(false)], Dtype::Bool, vec!["True", "False"]),
            (vec![Bool(true), Empty, Bool(false)], Dtype::Float, vec!["1.0", "", "0.0"]),
            (vec![Bool(true), Int(1)], Dtype::Int, vec!["1", "1"]),
            (vec![Bool(true), text("x")], Dtype::Object, vec!["True", "x"]),
            (vec![text("True"), text("False")], Dtype::Bool, vec!["True", "False"]),
            (vec![dt(2020, 1, 1, 0, 0, 0), Empty], Dtype::DateTime, vec!["2020-01-01", ""]),
            (
                vec![dt(2020, 1, 1, 10, 30, 0), dt(2021, 5, 6, 0, 0, 500)],
                Dtype::DateTime,
                vec!["2020-01-01 10:30:00.000", "2021-05-06 00:00:00.500"],
            ),
            (
                vec![dt(2020, 1, 1, 0, 0, 0), Int(1)],
                Dtype::Object,
                vec!["2020-01-01 00:00:00", "1"],
            ),
            (
                vec![Cell::Time(NaiveTime::from_hms_opt(10, 30, 0).unwrap()), Empty],
                Dtype::Object,
                vec!["10:30:00", ""],
            ),
            (
                vec![Cell::Duration(3_600_000_000), Cell::Duration(172_980_000_000)],
                Dtype::TimeDelta,
                vec!["0 days 01:00:00", "2 days 00:03:00"],
            ),
            (
                vec![Cell::Duration(93_601_500_000), text("x")],
                Dtype::Object,
                vec!["1 day, 2:00:01.500000", "x"],
            ),
            (
                vec![text("tab\there"), text("x<y&z"), Empty],
                Dtype::Str,
                vec!["tab\\there", "x<y&z", ""],
            ),
        ];
        for (values, dtype, expected) in cases {
            assert_eq!(
                render(&values),
                (dtype, expected.iter().map(|s| (*s).to_owned()).collect()),
                "{values:?}"
            );
        }
        assert_eq!(value_str(&Cell::Float(1e-7), Dtype::Float), "1e-07");
        assert_eq!(
            value_str(&dt(2021, 5, 6, 0, 0, 500), Dtype::DateTime),
            "2021-05-06 00:00:00.500000"
        );
    }

    #[test]
    fn serial_dates_and_labels() {
        assert_eq!(
            from_excel(43831.4375, false),
            Some(Cell::DateTime(
                NaiveDate::from_ymd_opt(2020, 1, 1).unwrap().and_hms_opt(10, 30, 0).unwrap()
            ))
        );
        assert_eq!(
            from_excel(0.5, false),
            Some(Cell::Time(NaiveTime::from_hms_opt(12, 0, 0).unwrap()))
        );
        let labels =
            header_labels(&[text("a"), Cell::Empty, text("a"), Cell::Int(1), Cell::Float(2.5)]);
        assert_eq!(labels, ["a", "Unnamed: 1", "a.1", "1", "2.5"]);
    }
}
