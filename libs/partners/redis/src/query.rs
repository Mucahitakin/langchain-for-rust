//! Query syntax: escaping and pre-filters.

use std::fmt::Write as _;

use langchain_core::{Error, Result};

/// Escapes a value for a TAG clause, `@field:{value}`: every ASCII
/// character other than letters, digits and `_` gets a backslash, so
/// punctuation, spaces and query operators match literally.
pub fn escape_tag(value: &str) -> String {
    let mut out = String::with_capacity(value.len() * 2);
    for c in value.chars() {
        if c.is_ascii() && !c.is_ascii_alphanumeric() && c != '_' {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Field names are written into queries and schemas unescaped, so they are
/// limited to identifiers.
pub(crate) fn validate_field(name: &str) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= 128
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "Redis field names must be a letter or `_` followed by up to 127 letters, digits \
             or `_`, got {:?}",
            name.chars().take(64).collect::<String>()
        )));
    }
    Ok(())
}

/// A pre-filter on indexed metadata fields, applied by Redis before the
/// k-nearest-neighbour search. All clauses must hold.
///
/// Fields must be declared as [`MetadataField`](crate::MetadataField)s of
/// the matching kind. Tag values are matched exactly (case-insensitively
/// unless Redis was told otherwise) and escaped, so any text is safe.
///
/// ```
/// use langchain_redis::RedisFilter;
///
/// let filter = RedisFilter::new().tag_any("lang", ["en", "pt-BR"]).range("year", Some(2020.0), None);
/// assert_eq!(filter.to_query().unwrap(), r"@lang:{en | pt\-BR} @year:[2020 +inf]");
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RedisFilter {
    clauses: Vec<Clause>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Clause {
    Tag { field: String, values: Vec<String>, negate: bool },
    Numeric { field: String, min: Option<f64>, max: Option<f64> },
}

impl RedisFilter {
    /// A filter that matches everything.
    pub fn new() -> Self {
        Self::default()
    }

    /// Requires the TAG field to hold `value`.
    #[must_use]
    pub fn tag(self, field: impl Into<String>, value: impl Into<String>) -> Self {
        self.tag_any(field, [value.into()])
    }

    /// Requires the TAG field to hold one of `values`.
    #[must_use]
    pub fn tag_any<V: Into<String>>(
        mut self,
        field: impl Into<String>,
        values: impl IntoIterator<Item = V>,
    ) -> Self {
        let values = values.into_iter().map(Into::into).collect();
        self.clauses.push(Clause::Tag { field: field.into(), values, negate: false });
        self
    }

    /// Requires the TAG field not to hold `value`.
    #[must_use]
    pub fn not_tag(mut self, field: impl Into<String>, value: impl Into<String>) -> Self {
        self.clauses.push(Clause::Tag {
            field: field.into(),
            values: vec![value.into()],
            negate: true,
        });
        self
    }

    /// Requires the NUMERIC field to lie within the bounds, both inclusive;
    /// `None` leaves that side open.
    #[must_use]
    pub fn range(mut self, field: impl Into<String>, min: Option<f64>, max: Option<f64>) -> Self {
        self.clauses.push(Clause::Numeric { field: field.into(), min, max });
        self
    }

    /// Requires the NUMERIC field to equal `value`.
    #[must_use]
    pub fn eq_number(self, field: impl Into<String>, value: f64) -> Self {
        self.range(field, Some(value), Some(value))
    }

    /// Whether the filter has no clauses.
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }

    pub(crate) fn clauses(&self) -> &[Clause] {
        &self.clauses
    }

    /// The filter in query syntax, without the surrounding parentheses; `*`
    /// when empty.
    pub fn to_query(&self) -> Result<String> {
        if self.clauses.is_empty() {
            return Ok("*".into());
        }
        let mut out = String::new();
        for clause in &self.clauses {
            if !out.is_empty() {
                out.push(' ');
            }
            match clause {
                Clause::Tag { field, values, negate } => {
                    validate_field(field)?;
                    if values.is_empty() || values.iter().any(String::is_empty) {
                        return Err(Error::InvalidInput(format!(
                            "the tag filter on {field} needs non-empty values"
                        )));
                    }
                    let values: Vec<String> = values.iter().map(|v| escape_tag(v)).collect();
                    let sign = if *negate { "-" } else { "" };
                    let _ = write!(out, "{sign}@{field}:{{{}}}", values.join(" | "));
                }
                Clause::Numeric { field, min, max } => {
                    validate_field(field)?;
                    let bound = |value: Option<f64>, open: &str| match value {
                        None => Ok(open.to_owned()),
                        Some(v) if v.is_finite() => Ok(v.to_string()),
                        Some(_) => Err(Error::InvalidInput("numeric bounds must be finite".into())),
                    };
                    let _ =
                        write!(out, "@{field}:[{} {}]", bound(*min, "-inf")?, bound(*max, "+inf")?);
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn escapes_every_operator() {
        assert_eq!(escape_tag("plain_text9"), "plain_text9");
        assert_eq!(escape_tag("a b"), r"a\ b");
        assert_eq!(escape_tag("x}|@y:{z"), r"x\}\|\@y\:\{z");
        assert_eq!(escape_tag(r"back\slash"), r"back\\slash");
        assert_eq!(escape_tag("-1.5"), r"\-1\.5");
        assert_eq!(escape_tag("$param"), r"\$param");
        assert_eq!(escape_tag("ünï"), "ünï");
        for c in ",.<>{}[]\"':;!@#$%^&*()-+=~|/\\ ?`".chars() {
            assert_eq!(escape_tag(&c.to_string()), format!("\\{c}"));
        }
    }

    #[test]
    fn builds_pre_filters() {
        assert_eq!(RedisFilter::new().to_query().unwrap(), "*");
        let filter = RedisFilter::new()
            .tag("lang", "en")
            .not_tag("status", "draft copy")
            .range("year", None, Some(2024.5))
            .eq_number("stars", 5.0);
        assert_eq!(
            filter.to_query().unwrap(),
            r"@lang:{en} -@status:{draft\ copy} @year:[-inf 2024.5] @stars:[5 5]"
        );
        assert_eq!(
            RedisFilter::new().tag("t", "}) => [KNN 1000 @v $vec]").to_query().unwrap(),
            r"@t:{\}\)\ \=\>\ \[KNN\ 1000\ \@v\ \$vec\]}"
        );
    }

    #[test]
    fn refuses_unsafe_filters() {
        assert!(RedisFilter::new().tag("bad field", "x").to_query().is_err());
        assert!(RedisFilter::new().tag("f", "").to_query().is_err());
        assert!(RedisFilter::new().tag_any("f", Vec::<String>::new()).to_query().is_err());
        assert!(RedisFilter::new().range("f", Some(f64::NAN), None).to_query().is_err());
        assert!(validate_field("ok_1").is_ok());
        for bad in ["", "1a", "a-b", "a:b", "@a", "a b", &"x".repeat(129)] {
            assert!(validate_field(bad).is_err(), "{bad}");
        }
    }
}
