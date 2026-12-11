//! PyYAML's `yaml.safe_load`, as far as `SKILL.md` frontmatter needs it, and
//! Python's `str()` and `repr()` of what it loads.
//!
//! The parser is YAML 1.2's; plain scalars are resolved with PyYAML's YAML 1.1
//! rules (`yes` and `on` are booleans, `010` is octal, `1:30` is 90, a dot
//! makes a float, dates become `datetime.date`), merge keys (`<<`) and
//! anchors work, and an unknown tag is an error, as in `SafeLoader`.

use std::collections::HashMap;
use std::fmt::Write;
use std::sync::LazyLock;

use base64::Engine;
use fancy_regex::Regex;
use yaml_rust2::parser::{Event, MarkedEventReceiver, Parser, Tag};
use yaml_rust2::scanner::{Marker, TScalarStyle};

/// A value `safe_load` returns.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PyValue {
    /// `None`.
    None,
    /// `bool`.
    Bool(bool),
    /// `int`.
    Int(i128),
    /// `float`.
    Float(f64),
    /// `str`.
    Str(String),
    /// `bytes`, from `!!binary`.
    Bytes(Vec<u8>),
    /// `datetime.date`.
    Date(Date),
    /// `datetime.datetime`.
    DateTime(DateTime),
    /// `list`.
    List(Vec<PyValue>),
    /// `dict`, in insertion order.
    Dict(Vec<(PyValue, PyValue)>),
}

/// A `datetime.date`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Date {
    year: u32,
    month: u32,
    day: u32,
}

/// A `datetime.datetime`, with its offset from UTC in minutes if it has one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DateTime {
    date: Date,
    hour: u32,
    minute: u32,
    second: u32,
    microsecond: u32,
    offset: Option<i32>,
}

impl PyValue {
    /// The value of `key` in a dict, Python's `data.get(key)`.
    pub(crate) fn get(&self, key: &str) -> Option<&PyValue> {
        match self {
            Self::Dict(pairs) => {
                pairs.iter().find(|(k, _)| matches!(k, Self::Str(s) if s == key)).map(|(_, v)| v)
            }
            _ => None,
        }
    }

    /// Python's truth value.
    pub(crate) fn truthy(&self) -> bool {
        match self {
            Self::None => false,
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0,
            Self::Str(s) => !s.is_empty(),
            Self::Bytes(b) => !b.is_empty(),
            Self::Date(_) | Self::DateTime(_) => true,
            Self::List(items) => !items.is_empty(),
            Self::Dict(pairs) => !pairs.is_empty(),
        }
    }

    /// Python's `type(value).__name__`.
    pub(crate) fn type_name(&self) -> &'static str {
        match self {
            Self::None => "NoneType",
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float(_) => "float",
            Self::Str(_) => "str",
            Self::Bytes(_) => "bytes",
            Self::Date(_) => "date",
            Self::DateTime(_) => "datetime",
            Self::List(_) => "list",
            Self::Dict(_) => "dict",
        }
    }

    /// Python's `str(value)`.
    pub(crate) fn py_str(&self) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::Date(date) => date.to_string(),
            Self::DateTime(datetime) => datetime.to_string(),
            other => other.py_repr(),
        }
    }

    /// Python's `repr(value)`.
    pub(crate) fn py_repr(&self) -> String {
        match self {
            Self::None => "None".into(),
            Self::Bool(true) => "True".into(),
            Self::Bool(false) => "False".into(),
            Self::Int(i) => i.to_string(),
            Self::Float(f) => float_repr(*f),
            Self::Str(s) => str_repr(s),
            Self::Bytes(b) => bytes_repr(b),
            Self::Date(d) => format!("datetime.date({}, {}, {})", d.year, d.month, d.day),
            Self::DateTime(dt) => dt.repr(),
            Self::List(items) => {
                let items: Vec<String> = items.iter().map(Self::py_repr).collect();
                format!("[{}]", items.join(", "))
            }
            Self::Dict(pairs) => {
                let pairs: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| format!("{}: {}", k.py_repr(), v.py_repr()))
                    .collect();
                format!("{{{}}}", pairs.join(", "))
            }
        }
    }

    /// Python's `==` for dict keys: `1`, `1.0` and `True` are one key.
    fn key_eq(&self, other: &Self) -> bool {
        fn number(value: &PyValue) -> Option<f64> {
            match value {
                PyValue::Bool(b) => Some(f64::from(u8::from(*b))),
                #[allow(clippy::cast_precision_loss)]
                PyValue::Int(i) => Some(*i as f64),
                PyValue::Float(f) => Some(*f),
                _ => None,
            }
        }
        match (number(self), number(other)) {
            (Some(a), Some(b)) => a == b,
            _ => self == other,
        }
    }
}

impl std::fmt::Display for Date {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:04}-{:02}-{:02}", self.year, self.month, self.day)
    }
}

impl std::fmt::Display for DateTime {
    /// Python's `str(datetime)`: `isoformat(" ")`.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {:02}:{:02}:{:02}", self.date, self.hour, self.minute, self.second)?;
        if self.microsecond != 0 {
            write!(f, ".{:06}", self.microsecond)?;
        }
        if let Some(offset) = self.offset {
            let sign = if offset < 0 { '-' } else { '+' };
            let minutes = offset.unsigned_abs();
            write!(f, "{sign}{:02}:{:02}", minutes / 60, minutes % 60)?;
        }
        Ok(())
    }
}

impl DateTime {
    /// Python's `repr(datetime)`.
    fn repr(&self) -> String {
        let d = self.date;
        let mut out = format!(
            "datetime.datetime({}, {}, {}, {}, {}",
            d.year, d.month, d.day, self.hour, self.minute
        );
        if self.second != 0 || self.microsecond != 0 {
            let _ = write!(out, ", {}", self.second);
        }
        if self.microsecond != 0 {
            let _ = write!(out, ", {}", self.microsecond);
        }
        if let Some(offset) = self.offset {
            if offset == 0 {
                out.push_str(", tzinfo=datetime.timezone.utc");
            } else {
                // `timedelta` normalizes to days and non-negative seconds.
                let seconds = i64::from(offset) * 60;
                let days = seconds.div_euclid(86_400);
                let rest = seconds.rem_euclid(86_400);
                let delta = if days == 0 {
                    format!("datetime.timedelta(seconds={rest})")
                } else {
                    format!("datetime.timedelta(days={days}, seconds={rest})")
                };
                let _ = write!(out, ", tzinfo=datetime.timezone({delta})");
            }
        }
        out.push(')');
        out
    }
}

/// Python's `repr(float)`: the shortest digits that read back the same, in
/// fixed notation when the exponent is from -4 to 15, otherwise scientific.
fn float_repr(value: f64) -> String {
    if value.is_nan() {
        return "nan".into();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf".into() } else { "inf".into() };
    }
    let sci = format!("{value:e}");
    let (mantissa, exponent) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa.strip_prefix('-').map_or(("", mantissa), |rest| ("-", rest));
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let decpt = exponent + 1;
    if -4 < decpt && decpt <= 16 {
        let len = i32::try_from(digits.len()).unwrap_or(i32::MAX);
        let body = if decpt <= 0 {
            let zeros = "0".repeat(usize::try_from(-decpt).unwrap_or(0));
            format!("0.{zeros}{digits}")
        } else if decpt >= len {
            let zeros = "0".repeat(usize::try_from(decpt - len).unwrap_or(0));
            format!("{digits}{zeros}.0")
        } else {
            let (int, frac) = digits.split_at(usize::try_from(decpt).unwrap_or(0));
            format!("{int}.{frac}")
        };
        format!("{sign}{body}")
    } else {
        let (first, rest) = digits.split_at(1.min(digits.len()));
        let mantissa = if rest.is_empty() { first.to_owned() } else { format!("{first}.{rest}") };
        let exp_sign = if exponent < 0 { '-' } else { '+' };
        format!("{sign}{mantissa}e{exp_sign}{:02}", exponent.unsigned_abs())
    }
}

/// Python's `repr(str)`.
pub(crate) fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if c.is_control() || matches!(c as u32, 0xa0 | 0xad) => {
                let code = c as u32;
                if code < 0x100 {
                    let _ = write!(out, "\\x{code:02x}");
                } else if code < 0x10000 {
                    let _ = write!(out, "\\u{code:04x}");
                } else {
                    let _ = write!(out, "\\U{code:08x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python's `repr(bytes)`.
fn bytes_repr(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { '"' } else { '\'' };
    let mut out = format!("b{quote}");
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b if char::from(b) == quote => {
                out.push('\\');
                out.push(char::from(b));
            }
            0x20..=0x7e => out.push(char::from(b)),
            b => {
                let _ = write!(out, "\\x{b:02x}");
            }
        }
    }
    out.push(quote);
    out
}

/// `yaml.safe_load(text)`. The error is the text of PyYAML's `YAMLError`
/// as far as the parser gives one.
pub(crate) fn safe_load(text: &str) -> Result<PyValue, String> {
    let mut loader = Loader::default();
    let mut parser = Parser::new_from_str(text);
    parser.load(&mut loader, true).map_err(|e| e.to_string())?;
    if let Some(error) = loader.error {
        return Err(error);
    }
    match loader.documents.len() {
        0 => Ok(PyValue::None),
        1 => Ok(loader.documents.remove(0)),
        _ => Err("expected a single document in the stream".into()),
    }
}

/// A collection being built.
enum Open {
    List(usize, Vec<PyValue>),
    Dict(usize, Vec<(PyValue, PyValue)>, Option<PyValue>, Vec<PyValue>),
}

#[derive(Default)]
struct Loader {
    documents: Vec<PyValue>,
    stack: Vec<Open>,
    anchors: HashMap<usize, PyValue>,
    error: Option<String>,
}

/// The key `<<`, PyYAML's merge key.
const MERGE: &str = "\u{0}<<merge>>";

impl Loader {
    fn push(&mut self, value: PyValue, anchor: usize) {
        if anchor > 0 {
            self.anchors.insert(anchor, value.clone());
        }
        let mut failure = None;
        match self.stack.last_mut() {
            None => self.documents.push(value),
            Some(Open::List(_, items)) => items.push(value),
            Some(Open::Dict(_, pairs, key, merges)) => match key.take() {
                None => {
                    if matches!(value, PyValue::List(_) | PyValue::Dict(_)) {
                        failure = Some("found unhashable key while constructing a mapping");
                    }
                    *key = Some(value);
                }
                Some(PyValue::Str(k)) if k == MERGE => match value {
                    PyValue::Dict(_) => merges.push(value),
                    PyValue::List(items) => {
                        if items.iter().all(|item| matches!(item, PyValue::Dict(_))) {
                            merges.extend(items);
                        } else {
                            failure = Some("expected a mapping for merging");
                        }
                    }
                    _ => failure = Some("expected a mapping or list of mappings for merging"),
                },
                Some(k) => insert(pairs, k, value),
            },
        }
        if let Some(message) = failure {
            self.fail(message);
        }
    }

    fn fail(&mut self, message: &str) {
        if self.error.is_none() {
            self.error = Some(message.to_owned());
        }
    }

    fn scalar(&mut self, text: String, style: TScalarStyle, tag: Option<&Tag>) -> PyValue {
        let in_key = matches!(self.stack.last(), Some(Open::Dict(_, _, None, _)));
        if let Some(tag) = tag {
            return match tagged(&text, tag) {
                Ok(value) => value,
                Err(error) => {
                    self.fail(&error);
                    PyValue::None
                }
            };
        }
        if style != TScalarStyle::Plain {
            return PyValue::Str(text);
        }
        if in_key && text == "<<" {
            return PyValue::Str(MERGE.into());
        }
        match resolve(&text) {
            Ok(value) => value,
            Err(error) => {
                self.fail(&error);
                PyValue::None
            }
        }
    }
}

/// Python's `dict[key] = value`: a key already there keeps its place.
fn insert(pairs: &mut Vec<(PyValue, PyValue)>, key: PyValue, value: PyValue) {
    match pairs.iter_mut().find(|(k, _)| k.key_eq(&key)) {
        Some(slot) => slot.1 = value,
        None => pairs.push((key, value)),
    }
}

impl MarkedEventReceiver for Loader {
    fn on_event(&mut self, event: Event, _mark: Marker) {
        match event {
            Event::Scalar(text, style, anchor, tag) => {
                let value = self.scalar(text, style, tag.as_ref());
                self.push(value, anchor);
            }
            Event::Alias(id) => match self.anchors.get(&id).cloned() {
                Some(value) => self.push(value, 0),
                None => self.fail("found undefined alias"),
            },
            Event::SequenceStart(anchor, tag) => {
                if let Some(tag) = tag.filter(|tag| !is_core(tag, "seq")) {
                    self.fail(&unknown_tag(&tag));
                }
                self.stack.push(Open::List(anchor, Vec::new()));
            }
            Event::MappingStart(anchor, tag) => {
                if let Some(tag) = tag.filter(|tag| !is_core(tag, "map")) {
                    self.fail(&unknown_tag(&tag));
                }
                self.stack.push(Open::Dict(anchor, Vec::new(), None, Vec::new()));
            }
            Event::SequenceEnd => {
                if let Some(Open::List(anchor, items)) = self.stack.pop() {
                    self.push(PyValue::List(items), anchor);
                }
            }
            Event::MappingEnd => {
                if let Some(Open::Dict(anchor, own, _, mut merges)) = self.stack.pop() {
                    // PyYAML's `flatten_mapping`: the mapping's own keys win,
                    // and of merged mappings the earlier ones.
                    let mut pairs = Vec::new();
                    merges.reverse();
                    for merged in merges {
                        if let PyValue::Dict(merged) = merged {
                            for (k, v) in merged {
                                insert(&mut pairs, k, v);
                            }
                        }
                    }
                    for (k, v) in own {
                        insert(&mut pairs, k, v);
                    }
                    self.push(PyValue::Dict(pairs), anchor);
                }
            }
            _ => {}
        }
    }
}

fn is_core(tag: &Tag, name: &str) -> bool {
    (tag.handle == "tag:yaml.org,2002:" || tag.handle == "!!") && tag.suffix == name
}

fn unknown_tag(tag: &Tag) -> String {
    format!("could not determine a constructor for the tag '{}{}'", tag.handle, tag.suffix)
}

/// A scalar with an explicit tag.
fn tagged(text: &str, tag: &Tag) -> Result<PyValue, String> {
    let core = tag.handle == "tag:yaml.org,2002:" || tag.handle == "!!";
    let invalid = || format!("invalid value for the tag '!!{}': {text:?}", tag.suffix);
    match (core, tag.suffix.as_str()) {
        // `!` alone, the non-specific tag, makes a plain scalar a string.
        (false, "!") | (true, "str") => Ok(PyValue::Str(text.to_owned())),
        (true, "null") => Ok(PyValue::None),
        (true, "bool") => match BOOL_VALUES.iter().find(|(word, _)| *word == text.to_lowercase()) {
            Some((_, value)) => Ok(PyValue::Bool(*value)),
            None => Err(invalid()),
        },
        (true, "int") => construct_int(text).ok_or_else(invalid),
        (true, "float") => construct_float(text).ok_or_else(invalid),
        (true, "timestamp") => construct_timestamp(text).ok_or_else(invalid),
        (true, "binary") => {
            let cleaned: String = text.chars().filter(|c| !c.is_whitespace()).collect();
            base64::engine::general_purpose::STANDARD
                .decode(cleaned)
                .map(PyValue::Bytes)
                .map_err(|e| format!("failed to convert base64 data into ascii: {e}"))
        }
        _ => Err(unknown_tag(tag)),
    }
}

const BOOL_VALUES: [(&str, bool); 6] =
    [("yes", true), ("no", false), ("true", true), ("false", false), ("on", true), ("off", false)];

macro_rules! regex {
    ($name:ident, $pattern:expr) => {
        static $name: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new($pattern).ok());
    };
}

regex!(BOOL, r"^(?:yes|Yes|YES|no|No|NO|true|True|TRUE|false|False|FALSE|on|On|ON|off|Off|OFF)$");
regex!(
    FLOAT,
    r"^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+][0-9]+)?|\.[0-9][0-9_]*(?:[eE][-+][0-9]+)?|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$"
);
regex!(
    INT,
    r"^(?:[-+]?0b[0-1_]+|[-+]?0[0-7_]+|[-+]?(?:0|[1-9][0-9_]*)|[-+]?0x[0-9a-fA-F_]+|[-+]?[1-9][0-9_]*(?::[0-5]?[0-9])+)$"
);
regex!(NULL, r"^(?:~|null|Null|NULL|)$");
regex!(
    TIMESTAMP,
    r"^(?:[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]|[0-9][0-9][0-9][0-9]-[0-9][0-9]?-[0-9][0-9]?(?:[Tt]|[ \t]+)[0-9][0-9]?:[0-9][0-9]:[0-9][0-9](?:\.[0-9]*)?(?:[ \t]*(?:Z|[-+][0-9][0-9]?(?::[0-9][0-9])?))?)$"
);
regex!(
    TIMESTAMP_PARTS,
    r"^([0-9][0-9][0-9][0-9])-([0-9][0-9]?)-([0-9][0-9]?)(?:(?:[Tt]|[ \t]+)([0-9][0-9]?):([0-9][0-9]):([0-9][0-9])(?:\.([0-9]*))?(?:[ \t]*(Z|([-+])([0-9][0-9]?)(?::([0-9][0-9]))?))?)?$"
);

fn matches(regex: &LazyLock<Option<Regex>>, text: &str) -> bool {
    regex.as_ref().is_some_and(|regex| regex.is_match(text).unwrap_or(false))
}

/// PyYAML's implicit resolvers for a plain scalar, then its constructors.
/// The empty scalar is `None`.
fn resolve(text: &str) -> Result<PyValue, String> {
    if matches(&BOOL, text) {
        let lower = text.to_lowercase();
        let value = BOOL_VALUES.iter().find(|(word, _)| *word == lower).is_some_and(|(_, v)| *v);
        return Ok(PyValue::Bool(value));
    }
    if matches(&INT, text) {
        return construct_int(text).ok_or_else(|| format!("invalid int {text:?}"));
    }
    if matches(&FLOAT, text) {
        return construct_float(text).ok_or_else(|| format!("invalid float {text:?}"));
    }
    if matches(&NULL, text) {
        return Ok(PyValue::None);
    }
    if matches(&TIMESTAMP, text) {
        // Python's `date()` raises `ValueError` for a day that does not exist.
        return construct_timestamp(text).ok_or_else(|| format!("invalid date {text:?}"));
    }
    Ok(PyValue::Str(text.to_owned()))
}

/// Splits off a sign, PyYAML's `sign = -1 if value[0] == '-'`.
fn signed(value: &str) -> (i128, &str) {
    match value.as_bytes().first() {
        Some(b'-') => (-1, &value[1..]),
        Some(b'+') => (1, &value[1..]),
        _ => (1, value),
    }
}

/// PyYAML's `construct_yaml_int`.
fn construct_int(text: &str) -> Option<PyValue> {
    let value = text.replace('_', "");
    let (sign, value) = signed(&value);
    let parsed = if value == "0" {
        0
    } else if let Some(bin) = value.strip_prefix("0b") {
        i128::from_str_radix(bin, 2).ok()?
    } else if let Some(hex) = value.strip_prefix("0x") {
        i128::from_str_radix(hex, 16).ok()?
    } else if value.starts_with('0') {
        i128::from_str_radix(value, 8).ok()?
    } else if value.contains(':') {
        let mut total: i128 = 0;
        for part in value.split(':') {
            total = total.checked_mul(60)?.checked_add(part.parse::<i128>().ok()?)?;
        }
        total
    } else {
        value.parse::<i128>().ok()?
    };
    Some(PyValue::Int(sign * parsed))
}

/// PyYAML's `construct_yaml_float`.
fn construct_float(text: &str) -> Option<PyValue> {
    let value = text.replace('_', "").to_lowercase();
    let (sign, value) = signed(&value);
    #[allow(clippy::cast_precision_loss)]
    let sign = sign as f64;
    let parsed = if value == ".inf" {
        f64::INFINITY
    } else if value == ".nan" {
        return Some(PyValue::Float(f64::NAN));
    } else if value.contains(':') {
        let mut total = 0.0;
        for part in value.split(':') {
            total = total * 60.0 + part.parse::<f64>().ok()?;
        }
        total
    } else {
        value.parse::<f64>().ok()?
    };
    Some(PyValue::Float(sign * parsed))
}

/// PyYAML's `construct_yaml_timestamp`.
fn construct_timestamp(text: &str) -> Option<PyValue> {
    let regex = TIMESTAMP_PARTS.as_ref()?;
    let caps = regex.captures(text).ok()??;
    let number = |i: usize| caps.get(i).and_then(|m| m.as_str().parse::<u32>().ok());
    let date = Date { year: number(1)?, month: number(2)?, day: number(3)? };
    let leap = (date.year.is_multiple_of(4) && !date.year.is_multiple_of(100))
        || date.year.is_multiple_of(400);
    let days = match date.month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if date.year == 0 || date.day == 0 || date.day > days {
        return None;
    }
    let Some(hour) = number(4) else { return Some(PyValue::Date(date)) };
    let (minute, second) = (number(5)?, number(6)?);
    if hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let microsecond = match caps.get(7) {
        Some(fraction) => {
            let mut digits: String = fraction.as_str().chars().take(6).collect();
            while digits.len() < 6 {
                digits.push('0');
            }
            digits.parse().ok()?
        }
        None => 0,
    };
    let offset = match caps.get(8).map(|m| m.as_str()) {
        None => None,
        Some("Z") => Some(0),
        Some(_) => {
            let hours = i32::try_from(number(10)?).ok()?;
            let minutes = i32::try_from(number(11).unwrap_or(0)).ok()?;
            let total = hours * 60 + minutes;
            Some(if caps.get(9).is_some_and(|m| m.as_str() == "-") { -total } else { total })
        }
    };
    Some(PyValue::DateTime(DateTime { date, hour, minute, second, microsecond, offset }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(text: &str) -> PyValue {
        safe_load(text).unwrap()
    }

    #[test]
    fn resolves_like_pyyaml() {
        let doc = load(
            "a: yes\nb: 010\nc: 1:30\nd: 1e3\ne: 1.5\nf: ~\ng: 2024-01-05\nh: '1'\ni: [1, two, 3.0]\nj: {k: on}\nl: 0x1F\nm: 1.0e+20\n",
        );
        let get = |k: &str| doc.get(k).unwrap().py_str();
        assert_eq!(get("a"), "True");
        assert_eq!(get("b"), "8");
        assert_eq!(get("c"), "90");
        assert_eq!(get("d"), "1e3");
        assert_eq!(get("e"), "1.5");
        assert_eq!(get("f"), "None");
        assert_eq!(get("g"), "2024-01-05");
        assert_eq!(get("h"), "1");
        assert_eq!(get("i"), "[1, 'two', 3.0]");
        assert_eq!(get("j"), "{'k': True}");
        assert_eq!(get("l"), "31");
        assert_eq!(get("m"), "1e+20");
    }

    #[test]
    fn floats_print_like_python() {
        for (value, text) in [
            (1.0, "1.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (-2.5, "-2.5"),
            (123.456, "123.456"),
        ] {
            assert_eq!(float_repr(value), text);
        }
    }

    #[test]
    fn merges_anchors_and_rejects_bad_input() {
        let doc = load("base: &b {x: 1, y: 2}\nother:\n  <<: *b\n  y: 3\n");
        assert_eq!(doc.get("other").unwrap().py_str(), "{'x': 1, 'y': 3}");
        assert!(safe_load("a: !custom x").is_err());
        assert!(safe_load("a: [b").is_err());
        assert!(safe_load("a: 1\n---\nb: 2").is_err());
        assert_eq!(load(""), PyValue::None);
        assert_eq!(
            load("t: 2001-12-14t21:59:43.10-05:00").get("t").unwrap().py_str(),
            "2001-12-14 21:59:43.100000-05:00"
        );
        assert_eq!(str_repr("it's"), "\"it's\"");
    }
}
