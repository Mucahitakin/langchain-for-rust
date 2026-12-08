//! Enum parser. Python's `langchain.output_parsers.enum`.

use super::BaseOutputParser;
use crate::utils::python::repr_str_list;
use crate::{Error, Result};

/// Maps a reply to one of a fixed set of values. Python's `EnumOutputParser`.
///
/// Python takes an `Enum` class; here each value is a string paired with the
/// Rust value it stands for. The reply is trimmed and must equal one string.
#[derive(Debug, Clone)]
pub struct EnumOutputParser<T = String> {
    variants: Vec<(String, T)>,
}

impl EnumOutputParser<String> {
    /// A parser whose values are the strings themselves.
    pub fn from_values<S: Into<String>>(values: impl IntoIterator<Item = S>) -> Self {
        Self::new(values.into_iter().map(|v| {
            let v = v.into();
            (v.clone(), v)
        }))
    }
}

impl<T> EnumOutputParser<T> {
    /// A parser from `(text, value)` pairs, in the order Python lists an
    /// enum's members.
    pub fn new<S: Into<String>>(variants: impl IntoIterator<Item = (S, T)>) -> Self {
        Self { variants: variants.into_iter().map(|(k, v)| (k.into(), v)).collect() }
    }

    fn valid_values(&self) -> Vec<&str> {
        self.variants.iter().map(|(text, _)| text.as_str()).collect()
    }
}

impl<T: Clone + Send + Sync> BaseOutputParser for EnumOutputParser<T> {
    type Output = T;

    fn parse(&self, text: &str) -> Result<T> {
        let wanted = text.trim();
        self.variants.iter().find(|(value, _)| value == wanted).map(|(_, v)| v.clone()).ok_or_else(
            || {
                Error::Parse(format!(
                    "Response '{text}' is not one of the expected values: {}",
                    repr_str_list(&self.valid_values())
                ))
            },
        )
    }

    fn format_instructions(&self) -> Result<String> {
        Ok(format!("Select one of the following options: {}", self.valid_values().join(", ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_like_python() {
        let parser = EnumOutputParser::from_values(["red", "green", "blue"]);
        assert_eq!(parser.parse(" red\n").unwrap(), "red");
        assert_eq!(
            parser.format_instructions().unwrap(),
            "Select one of the following options: red, green, blue"
        );
        let error = parser.parse("yellow").unwrap_err().to_string();
        assert!(error.ends_with(
            "Response 'yellow' is not one of the expected values: ['red', 'green', 'blue']"
        ));
    }
}
