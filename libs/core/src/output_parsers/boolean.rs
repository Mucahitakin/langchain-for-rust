//! Yes/no parser. Python's `langchain.output_parsers.boolean`.

use regex::RegexBuilder;

use super::BaseOutputParser;
use crate::{Error, Result};

/// Finds `YES` or `NO` (case-insensitive, as whole words) in a reply.
/// Python's `BooleanOutputParser`.
///
/// Both words present, or neither, is an [`Error::InvalidInput`], as Python
/// raises `ValueError`. The words are used as regex text, as in Python.
#[derive(Debug, Clone)]
pub struct BooleanOutputParser {
    true_val: String,
    false_val: String,
}

impl Default for BooleanOutputParser {
    fn default() -> Self {
        Self { true_val: "YES".into(), false_val: "NO".into() }
    }
}

impl BooleanOutputParser {
    /// Creates a parser for `YES` and `NO`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Uses other words. Python's `true_val` and `false_val`.
    #[must_use]
    pub fn with_values(true_val: impl Into<String>, false_val: impl Into<String>) -> Self {
        Self { true_val: true_val.into(), false_val: false_val.into() }
    }
}

impl BaseOutputParser for BooleanOutputParser {
    type Output = bool;

    fn parse(&self, text: &str) -> Result<bool> {
        let (yes, no) = (&self.true_val, &self.false_val);
        let pattern = RegexBuilder::new(&format!(r"\b({yes}|{no})\b"))
            .case_insensitive(true)
            .multi_line(true)
            .build()
            .map_err(|e| Error::InvalidInput(format!("invalid pattern: {e}")))?;
        let found: Vec<String> =
            pattern.find_iter(text).map(|m| m.as_str().to_uppercase()).collect();
        let has_yes = found.contains(&yes.to_uppercase());
        let has_no = found.contains(&no.to_uppercase());
        match (has_yes, has_no) {
            (true, true) => Err(Error::InvalidInput(format!(
                "Ambiguous response. Both {yes} and {no} in received: {text}."
            ))),
            (true, false) => Ok(true),
            (false, true) => Ok(false),
            (false, false) => Err(Error::InvalidInput(format!(
                "BooleanOutputParser expected output value to include either {yes} or {no}. Received {text}."
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_python() {
        let parser = BooleanOutputParser::new();
        assert!(parser.parse("YES").unwrap());
        assert!(parser.parse("Answer: yes.").unwrap());
        assert!(!parser.parse("no").unwrap());
        assert!(matches!(parser.parse("YES and NO"), Err(Error::InvalidInput(_))));
        assert!(matches!(parser.parse("YESNO"), Err(Error::InvalidInput(_))));
        assert!(BooleanOutputParser::with_values("Y", "N").parse("y").unwrap());
    }
}
