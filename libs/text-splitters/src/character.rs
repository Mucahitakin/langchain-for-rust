//! Splitting on one separator.

use langchain_core::{Error, Result};

use crate::base::{Piece, SplitterConfig, TextSplitter, merge};

/// Splits on one separator and merges the parts up to the chunk size.
///
/// A part longer than the chunk size stays whole.
#[derive(Clone)]
pub struct CharacterTextSplitter {
    config: SplitterConfig,
    separator: String,
}

impl CharacterTextSplitter {
    /// Creates a splitter. The separator must not be empty.
    pub fn new(config: SplitterConfig, separator: impl Into<String>) -> Result<Self> {
        let separator = separator.into();
        if separator.is_empty() {
            return Err(Error::InvalidInput("separator must not be empty".into()));
        }
        Ok(Self { config, separator })
    }
}

impl TextSplitter for CharacterTextSplitter {
    fn split_text<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut pieces = Vec::new();
        let mut start = 0;
        for part in text.split(&self.separator) {
            let end = start + part.len();
            if !part.is_empty() {
                pieces.push(Piece { start, end, len: self.config.measure(part) });
            }
            start = end + self.separator.len();
        }
        let mut out = Vec::new();
        let separator_len = self.config.measure(&self.separator);
        merge(text, &pieces, separator_len, &self.config, &mut out);
        out
    }
}
