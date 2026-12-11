//! azure-cosmos's `VectorSessionToken`: `version#globalLsn` followed by
//! `#region=localLsn` segments, merged region by region.

use langchain_core::{Error, Result};

const PROVIDER: &str = "azure-cosmosdb";

/// A parsed session token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VectorSessionToken {
    version: i64,
    global_lsn: i64,
    /// Region id to local LSN, in the order of the token.
    local_lsn_by_region: Vec<(i64, i64)>,
    /// The token's text.
    pub(crate) session_token: String,
}

/// Python's `int()` of a str: surrounding white space, a sign, Unicode
/// decimal digits and single underscores between digits.
fn py_int(text: &str) -> Option<i64> {
    let is_space = |c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c);
    let text = text.trim_matches(is_space);
    let (negative, digits) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
    {
        return None;
    }
    let mut value: i64 = 0;
    for c in digits.chars().filter(|c| *c != '_') {
        let digit = decimal_value(c)?;
        value = value.checked_mul(10)?;
        value = if negative { value.checked_sub(digit)? } else { value.checked_add(digit)? };
    }
    Some(value)
}

/// The value of a Unicode decimal digit (`Nd`). Decimal digits come in
/// runs of ten from 0 to 9, and adjoining runs fill whole tens from the
/// first digit of the contiguous `Nd` range.
fn decimal_value(c: char) -> Option<i64> {
    use unicode_general_category::{GeneralCategory, get_general_category};
    let is_decimal = |c: char| get_general_category(c) == GeneralCategory::DecimalNumber;
    if !is_decimal(c) {
        return None;
    }
    let code = u32::from(c);
    let mut start = code;
    while start > 0 && char::from_u32(start - 1).is_some_and(is_decimal) {
        start -= 1;
    }
    Some(i64::from((code - start) % 10))
}

fn internal_error(message: String) -> Error {
    Error::Provider {
        provider: PROVIDER.into(),
        status: Some(500),
        message,
        retryable: false,
        retry_after: None,
    }
}

impl VectorSessionToken {
    fn build(version: i64, global_lsn: i64, local_lsn_by_region: Vec<(i64, i64)>) -> Self {
        let regions: Vec<String> =
            local_lsn_by_region.iter().map(|(region, lsn)| format!("{region}={lsn}")).collect();
        let session_token = if regions.is_empty() {
            format!("{version}#{global_lsn}")
        } else {
            format!("{version}#{global_lsn}#{}", regions.join("#"))
        };
        Self { version, global_lsn, local_lsn_by_region, session_token }
    }

    /// `VectorSessionToken.create`: `None` for a token that does not parse.
    pub(crate) fn create(session_token: &str) -> Option<Self> {
        if session_token.is_empty() {
            return None;
        }
        let segments: Vec<&str> = session_token.split('#').collect();
        if segments.len() < 2 {
            return None;
        }
        let version = py_int(segments[0])?;
        let global_lsn = py_int(segments[1])?;
        let mut local_lsn_by_region: Vec<(i64, i64)> = Vec::new();
        for segment in &segments[2..] {
            let parts: Vec<&str> = segment.split('=').collect();
            let [region, lsn] = parts.as_slice() else { return None };
            let region = py_int(region)?;
            let lsn = py_int(lsn)?;
            // A repeated region keeps its first position, as a dict does.
            match local_lsn_by_region.iter_mut().find(|(r, _)| *r == region) {
                Some(entry) => entry.1 = lsn,
                None => local_lsn_by_region.push((region, lsn)),
            }
        }
        Some(Self { version, global_lsn, local_lsn_by_region, session_token: session_token.into() })
    }

    fn region(&self, region: i64) -> Option<i64> {
        self.local_lsn_by_region.iter().find(|(r, _)| *r == region).map(|(_, lsn)| *lsn)
    }

    /// `VectorSessionToken.merge`: the higher version, each region's
    /// highest local LSN and the highest global LSN (or, across versions
    /// with `AZURE_COSMOS_SESSION_TOKEN_FALSE_PROGRESS_MERGE`, default
    /// true, the global LSN of the higher version).
    pub(crate) fn merge(&self, other: &Self) -> Result<Self> {
        let false_progress_merge = std::env::var("AZURE_COSMOS_SESSION_TOKEN_FALSE_PROGRESS_MERGE")
            .unwrap_or_else(|_| "True".into())
            .to_lowercase()
            == "true";
        let unexpected = || {
            internal_error(format!(
                "Compared session tokens '{}' and '{}' have unexpected regions.",
                self.session_token, other.session_token
            ))
        };
        if self.version == other.version
            && self.local_lsn_by_region.len() != other.local_lsn_by_region.len()
        {
            return Err(unexpected());
        }
        let (lower, higher) =
            if self.version < other.version { (self, other) } else { (other, self) };
        let mut highest = Vec::with_capacity(higher.local_lsn_by_region.len());
        for (region, lsn1) in &higher.local_lsn_by_region {
            match lower.region(*region) {
                Some(lsn2) => highest.push((*region, (*lsn1).max(lsn2))),
                None if self.version == other.version => return Err(unexpected()),
                None => highest.push((*region, *lsn1)),
            }
        }
        let mut global_lsn = self.global_lsn.max(other.global_lsn);
        if false_progress_merge && self.version != other.version {
            global_lsn = higher.global_lsn;
        }
        Ok(Self::build(self.version.max(other.version), global_lsn, highest))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn token(text: &str) -> VectorSessionToken {
        VectorSessionToken::create(text).unwrap()
    }

    #[test]
    fn parses_and_merges_per_region() {
        assert!(VectorSessionToken::create("").is_none());
        assert!(VectorSessionToken::create("1").is_none());
        assert!(VectorSessionToken::create("1#x").is_none());
        assert!(VectorSessionToken::create("1#5#2").is_none());
        assert_eq!(token("1#5").merge(&token("1#9")).unwrap().session_token, "1#9");
        let merged = token("1#5#1=10#2=3").merge(&token("1#4#1=8#2=7")).unwrap();
        assert_eq!(merged.session_token, "1#5#1=10#2=7");
        // Same version, different regions.
        assert!(token("1#5#1=10").merge(&token("1#5#2=10")).is_err());
        assert!(token("1#5#1=10").merge(&token("1#5")).is_err());
        // Across versions the higher version's regions and global LSN.
        let merged = token("2#3#1=4").merge(&token("1#9#1=6#2=1")).unwrap();
        assert_eq!(merged.session_token, "2#3#1=6");
    }

    #[test]
    fn parses_numbers_as_python_int() {
        let parsed = token(" 5#1_0#+2=\u{0663}");
        assert_eq!((parsed.version, parsed.global_lsn), (5, 10));
        assert_eq!(parsed.local_lsn_by_region, [(2, 3)]);
        assert_eq!(py_int("\u{1D7D9}"), Some(1));
        assert_eq!(py_int("-0_7"), Some(-7));
        for bad in ["", "_1", "1_", "1__0", "- 5", "0x1", "1.0", "\u{00B2}"] {
            assert_eq!(py_int(bad), None, "{bad:?}");
        }
    }
}
