//! Regex parsers. Python's `langchain.output_parsers.regex` and
//! `langchain.output_parsers.regex_dict`.

use std::collections::BTreeMap;

use regex::Regex;

use super::BaseOutputParser;
use crate::{Error, Result};

fn compile(pattern: &str) -> Result<Regex> {
    Regex::new(pattern).map_err(|e| Error::InvalidInput(format!("invalid pattern: {e}")))
}

/// Takes the groups of the first regex match as named values. Python's
/// `RegexParser`.
///
/// Group `i + 1` becomes `output_keys[i]`; a group that did not take part in
/// the match is `None`, as in Python. Without a match the parser fails with
/// [`Error::InvalidInput`] (Python's `ValueError`), unless a default key is
/// set: then that key gets the whole text and the others are empty.
///
/// Patterns use the `regex` crate's syntax, which lacks look-around and
/// backreferences.
#[derive(Debug, Clone)]
pub struct RegexParser {
    regex: Regex,
    output_keys: Vec<String>,
    default_output_key: Option<String>,
}

impl RegexParser {
    /// Creates a parser. Python's `RegexParser(regex=..., output_keys=...)`.
    pub fn new<S: Into<String>>(
        regex: &str,
        output_keys: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        Ok(Self {
            regex: compile(regex)?,
            output_keys: output_keys.into_iter().map(Into::into).collect(),
            default_output_key: None,
        })
    }

    /// The key that gets the whole text when nothing matches.
    #[must_use]
    pub fn with_default_output_key(mut self, key: impl Into<String>) -> Self {
        self.default_output_key = Some(key.into());
        self
    }
}

impl BaseOutputParser for RegexParser {
    type Output = BTreeMap<String, Option<String>>;

    fn parse(&self, text: &str) -> Result<Self::Output> {
        if let Some(caps) = self.regex.captures(text) {
            return self
                .output_keys
                .iter()
                .enumerate()
                .map(|(i, key)| {
                    if i + 1 >= caps.len() {
                        return Err(Error::InvalidInput("no such group".into()));
                    }
                    Ok((key.clone(), caps.get(i + 1).map(|m| m.as_str().to_owned())))
                })
                .collect();
        }
        let Some(default) = &self.default_output_key else {
            return Err(Error::InvalidInput(format!("Could not parse output: {text}")));
        };
        Ok(self
            .output_keys
            .iter()
            .map(|key| {
                let value = if key == default { text.to_owned() } else { String::new() };
                (key.clone(), Some(value))
            })
            .collect())
    }
}

/// Finds `Label: value` lines, one per output key. Python's
/// `RegexDictParser`.
///
/// For each key the pattern `{}:\s?([^.'\n']*)\.?` is filled with the escaped
/// label and must match exactly once; otherwise the parser fails with
/// [`Error::InvalidInput`] (Python's `ValueError`). A value equal to the
/// no-update value is left out.
#[derive(Debug, Clone)]
pub struct RegexDictParser {
    regex_pattern: String,
    output_key_to_format: Vec<(String, String)>,
    no_update_value: Option<String>,
}

impl RegexDictParser {
    /// Python's default pattern.
    pub const DEFAULT_PATTERN: &str = r"{}:\s?([^.'\n']*)\.?";

    /// Creates a parser from `(output key, label)` pairs.
    pub fn new<K: Into<String>, V: Into<String>>(
        output_key_to_format: impl IntoIterator<Item = (K, V)>,
    ) -> Self {
        Self {
            regex_pattern: Self::DEFAULT_PATTERN.into(),
            output_key_to_format: output_key_to_format
                .into_iter()
                .map(|(k, v)| (k.into(), v.into()))
                .collect(),
            no_update_value: None,
        }
    }

    /// Uses another pattern; `{}` stands for the escaped label.
    #[must_use]
    pub fn with_pattern(mut self, pattern: impl Into<String>) -> Self {
        self.regex_pattern = pattern.into();
        self
    }

    /// Leaves out keys whose value is this text.
    #[must_use]
    pub fn with_no_update_value(mut self, value: impl Into<String>) -> Self {
        self.no_update_value = Some(value.into());
        self
    }
}

impl BaseOutputParser for RegexDictParser {
    type Output = BTreeMap<String, String>;

    fn parse(&self, text: &str) -> Result<Self::Output> {
        let mut result = BTreeMap::new();
        for (output_key, expected_format) in &self.output_key_to_format {
            let specific = self.regex_pattern.replacen("{}", &regex::escape(expected_format), 1);
            let regex = compile(&specific)?;
            let matches: Vec<String> = regex
                .captures_iter(text)
                .map(|caps| {
                    caps.get(1)
                        .or_else(|| caps.get(0))
                        .map_or_else(String::new, |m| m.as_str().to_owned())
                })
                .collect();
            match matches.as_slice() {
                [] => {
                    return Err(Error::InvalidInput(format!(
                        "No match found for output key: {output_key} with expected format {expected_format} on text {text}"
                    )));
                }
                [one] => {
                    if self.no_update_value.as_ref() != Some(one) {
                        result.insert(output_key.clone(), one.clone());
                    }
                }
                _ => {
                    return Err(Error::InvalidInput(format!(
                        "Multiple matches found for output key: {output_key} with expected format {expected_format} on text {text}"
                    )));
                }
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regex_parser_like_python() {
        let parser = RegexParser::new(r"Score: (\d+)(?: Note: (\w+))?", ["score", "note"]).unwrap();
        let out = parser.parse("Score: 7").unwrap();
        assert_eq!(out["score"].as_deref(), Some("7"));
        assert_eq!(out["note"], None);
        assert!(matches!(parser.parse("none"), Err(Error::InvalidInput(_))));
        let parser = parser.with_default_output_key("note");
        let out = parser.parse("none").unwrap();
        assert_eq!(out["note"].as_deref(), Some("none"));
        assert_eq!(out["score"].as_deref(), Some(""));
    }

    #[test]
    fn regex_dict_parser_like_python() {
        let parser = RegexDictParser::new([("action", "Action"), ("input", "Action Input")])
            .with_no_update_value("N/A");
        let out = parser.parse("Action: search.\nAction Input: N/A").unwrap();
        assert_eq!(out.get("action").map(String::as_str), Some("search"));
        assert!(!out.contains_key("input"));
        assert!(parser.parse("Action: a\nAction: b\nAction Input: x").is_err());
        assert!(parser.parse("nothing").is_err());
    }
}
