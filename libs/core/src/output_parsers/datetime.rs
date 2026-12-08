//! Date and time parser. Python's `langchain.output_parsers.datetime`.

use chrono::format::{Parsed, StrftimeItems, parse};
use chrono::{Duration, Local, NaiveDate, NaiveDateTime};

use super::BaseOutputParser;
use crate::{Error, Result};

/// Parses a reply as a date and time in a `strftime` pattern. Python's
/// `DatetimeOutputParser`.
///
/// The pattern uses Python's directives; `%f` means microseconds (six digits
/// when written). Fields the pattern lacks default as in Python's `strptime`
/// (1900-01-01 00:00:00). Differences: a `%z` offset is checked but the
/// result is the naive local time, and `.%f` accepts up to nine digits.
#[derive(Debug, Clone)]
pub struct DatetimeOutputParser {
    format: String,
}

impl Default for DatetimeOutputParser {
    fn default() -> Self {
        Self { format: "%Y-%m-%dT%H:%M:%S.%fZ".into() }
    }
}

/// Rewrites Python's `%f` (microseconds) for chrono.
fn chrono_pattern(format: &str, parsing: bool) -> String {
    let mut out = String::with_capacity(format.len());
    let mut chars = format.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('f') if parsing && out.ends_with('.') => {
                out.pop();
                out.push_str("%.f");
            }
            Some('f') => out.push_str("%6f"),
            Some(other) => {
                out.push('%');
                out.push(other);
            }
            None => out.push('%'),
        }
    }
    out
}

impl DatetimeOutputParser {
    /// Creates a parser with Python's default pattern,
    /// `%Y-%m-%dT%H:%M:%S.%fZ`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses another pattern. Python's `format`.
    #[must_use]
    pub fn with_format(format: impl Into<String>) -> Self {
        Self { format: format.into() }
    }

    /// The pattern.
    pub fn format(&self) -> &str {
        &self.format
    }

    fn strptime(&self, text: &str) -> Option<NaiveDateTime> {
        let mut parsed = Parsed::new();
        parse(&mut parsed, text, StrftimeItems::new(&chrono_pattern(&self.format, true))).ok()?;
        let date = match parsed.to_naive_date() {
            Ok(date) => date,
            Err(_) => {
                if parsed.year().is_none()
                    && parsed.year_mod_100().is_none()
                    && parsed.isoyear().is_none()
                {
                    parsed.set_year(1900).ok()?;
                }
                if parsed.month().is_none() && parsed.ordinal().is_none() {
                    parsed.set_month(1).ok()?;
                }
                if parsed.day().is_none() && parsed.ordinal().is_none() {
                    parsed.set_day(1).ok()?;
                }
                parsed.to_naive_date().ok()?
            }
        };
        if parsed.hour_div_12().is_none() {
            parsed.set_ampm(false).ok()?;
        }
        if parsed.hour_mod_12().is_none() {
            parsed.set_hour12(12).ok()?;
        }
        if parsed.minute().is_none() {
            parsed.set_minute(0).ok()?;
        }
        if parsed.second().is_none() {
            parsed.set_second(0).ok()?;
        }
        Some(date.and_time(parsed.to_naive_time().ok()?))
    }
}

impl BaseOutputParser for DatetimeOutputParser {
    type Output = NaiveDateTime;

    fn parse(&self, text: &str) -> Result<NaiveDateTime> {
        self.strptime(text.trim())
            .ok_or_else(|| Error::Parse(format!("Could not parse datetime string: {text}")))
    }

    /// Python's text, with three random example dates between year 1 and
    /// ten years from now.
    fn format_instructions(&self) -> Result<String> {
        let start = NaiveDate::from_ymd_opt(1, 1, 1).and_then(|d| d.and_hms_opt(0, 0, 0));
        let start = start.ok_or_else(|| Error::Config("invalid start date".into()))?;
        let end = Local::now().naive_local() + Duration::days(3650);
        let span = (end - start).num_seconds().max(0) as f64;
        let pattern = chrono_pattern(&self.format, false);
        let examples: Vec<String> = (0..3)
            .map(|_| {
                let offset = Duration::milliseconds((fastrand::f64() * span * 1000.0) as i64);
                (start + offset).format(&pattern).to_string()
            })
            .collect();
        Ok(format!(
            "Write a datetime string that matches the following pattern: '{}'.\n\nExamples: {}\n\nReturn ONLY this string, no other words!",
            self.format,
            examples.join(", ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_python() {
        let parser = DatetimeOutputParser::new();
        let value = parser.parse(" 2023-07-04T14:30:00.000123Z ").unwrap();
        assert_eq!(value.to_string(), "2023-07-04 14:30:00.000123");
        assert!(parser.parse("July 4th").is_err());
        let date_only = DatetimeOutputParser::with_format("%Y-%m-%d").parse("2020-02-29").unwrap();
        assert_eq!(date_only.to_string(), "2020-02-29 00:00:00");
        let time_only = DatetimeOutputParser::with_format("%H:%M").parse("07:05").unwrap();
        assert_eq!(time_only.to_string(), "1900-01-01 07:05:00");
        let twelve = DatetimeOutputParser::with_format("%I %p").parse("03 PM").unwrap();
        assert_eq!(twelve.to_string(), "1900-01-01 15:00:00");
        let instructions = parser.format_instructions().unwrap();
        assert!(instructions.starts_with(
            "Write a datetime string that matches the following pattern: '%Y-%m-%dT%H:%M:%S.%fZ'.\n\nExamples: "
        ));
        assert!(instructions.ends_with("\n\nReturn ONLY this string, no other words!"));
    }
}
