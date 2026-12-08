//! Splitting on one separator.

use fancy_regex::Regex;
use langchain_core::{Error, Result};

use crate::base::{KeepSeparator, SplitterConfig, TextSplitter};
use crate::pyregex;

/// A separator compiled as a Python `re` pattern. Invalid patterns are kept
/// as errors and reported when splitting, as Python compiles lazily.
#[derive(Debug, Clone)]
pub(crate) struct Pattern {
    compiled: std::result::Result<Regex, String>,
}

impl Pattern {
    /// Compiles `separator`, escaping it unless it is a regex.
    pub(crate) fn new(separator: &str, is_regex: bool) -> Self {
        let pattern = if is_regex { separator.to_owned() } else { pyregex::escape(separator) };
        Self { compiled: pyregex::compile(&pattern).map_err(|e| e.to_string()) }
    }

    /// Like [`Pattern::new`], wrapping the pattern in a capture group so the
    /// matched separators are returned by `re.split`.
    pub(crate) fn capturing(separator: &str, is_regex: bool) -> Self {
        let pattern = if is_regex { separator.to_owned() } else { pyregex::escape(separator) };
        Self { compiled: pyregex::compile(&format!("({pattern})")).map_err(|e| e.to_string()) }
    }

    pub(crate) fn regex(&self) -> Result<&Regex> {
        self.compiled.as_ref().map_err(|e| Error::InvalidInput(e.clone()))
    }
}

/// Python's `_split_text_with_regex`. `pattern` is the separator pattern
/// (already escaped if literal); an empty pattern splits into characters.
/// When separators are kept, `pattern` must be the capturing form.
pub(crate) fn split_text_with_regex(
    text: &str,
    separator_is_empty: bool,
    pattern: &Pattern,
    keep: KeepSeparator,
) -> Result<Vec<String>> {
    let splits: Vec<String> = if separator_is_empty {
        text.chars().map(String::from).collect()
    } else if keep.is_kept() {
        let raw = pyregex::split(pattern.regex()?, text)?;
        let parts: Vec<&str> = raw
            .into_iter()
            .map(|part| {
                part.ok_or_else(|| {
                    Error::InvalidInput(
                        "can only concatenate str (not \"NoneType\") to str: a separator \
                         group did not participate in the match"
                            .into(),
                    )
                })
            })
            .collect::<Result<_>>()?;
        let n = parts.len();
        let pair = |i: usize| format!("{}{}", parts[i], parts[i + 1]);
        let mut splits: Vec<String> = if keep == KeepSeparator::End {
            (0..n.saturating_sub(1)).step_by(2).map(pair).collect()
        } else {
            (1..n).step_by(2).filter(|i| i + 1 < n).map(pair).collect()
        };
        if n.is_multiple_of(2) {
            splits.extend(parts.last().map(|s| (*s).to_owned()));
        }
        if keep == KeepSeparator::End {
            splits.extend(parts.last().map(|s| (*s).to_owned()));
        } else if let Some(first) = parts.first() {
            splits.insert(0, (*first).to_owned());
        }
        splits
    } else {
        pyregex::split(pattern.regex()?, text)?.into_iter().flatten().map(str::to_owned).collect()
    };
    Ok(splits.into_iter().filter(|s| !s.is_empty()).collect())
}

/// Splits on one separator and merges the parts up to the chunk size
/// (Python's `CharacterTextSplitter`).
///
/// A part longer than the chunk size stays whole. The separator is a literal
/// unless [`with_separator_regex`](Self::with_separator_regex) is set;
/// separators are dropped unless the config's `keep_separator` says
/// otherwise.
#[derive(Debug, Clone)]
pub struct CharacterTextSplitter {
    config: SplitterConfig,
    separator: String,
    is_separator_regex: bool,
    pattern: Pattern,
}

impl Default for CharacterTextSplitter {
    /// Python's defaults: separator `"\n\n"`, 4000 characters, overlap 200.
    fn default() -> Self {
        Self::new(SplitterConfig::default(), "\n\n")
    }
}

impl CharacterTextSplitter {
    /// Creates a splitter with a literal separator. An empty separator
    /// splits between characters.
    pub fn new(config: SplitterConfig, separator: impl Into<String>) -> Self {
        let separator = separator.into();
        let keep = config.keep_separator_or(KeepSeparator::Discard);
        Self {
            pattern: Self::compile(&separator, false, keep),
            config,
            separator,
            is_separator_regex: false,
        }
    }

    /// Treats the separator as a Python regular expression
    /// (`is_separator_regex`). Lookaround separators are supported.
    #[must_use]
    pub fn with_separator_regex(mut self, is_separator_regex: bool) -> Self {
        self.is_separator_regex = is_separator_regex;
        self.pattern = Self::compile(&self.separator, is_separator_regex, self.keep());
        self
    }

    /// Uses tiktoken tokens to measure length (Python's
    /// `CharacterTextSplitter.from_tiktoken_encoder`).
    #[cfg(feature = "tiktoken")]
    pub fn from_tiktoken_encoder(
        config: SplitterConfig,
        options: &crate::TiktokenOptions,
        separator: impl Into<String>,
    ) -> Result<Self> {
        Ok(Self::new(config.with_tiktoken_length(options)?, separator))
    }

    /// Uses a Hugging Face style tokenizer to measure length (Python's
    /// `from_huggingface_tokenizer`).
    pub fn from_huggingface_tokenizer(
        config: SplitterConfig,
        tokenizer: impl crate::HuggingFaceTokenizer + 'static,
        separator: impl Into<String>,
    ) -> Self {
        Self::new(config.with_huggingface_tokenizer(tokenizer), separator)
    }

    /// The separator.
    pub fn separator(&self) -> &str {
        &self.separator
    }

    fn keep(&self) -> KeepSeparator {
        self.config.keep_separator_or(KeepSeparator::Discard)
    }

    fn compile(separator: &str, is_regex: bool, keep: KeepSeparator) -> Pattern {
        if keep.is_kept() {
            Pattern::capturing(separator, is_regex)
        } else {
            Pattern::new(separator, is_regex)
        }
    }
}

impl TextSplitter for CharacterTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let keep = self.keep();
        let splits = split_text_with_regex(text, self.separator.is_empty(), &self.pattern, keep)?;
        // A zero-width lookaround separator is never re-inserted.
        let is_lookaround = self.is_separator_regex
            && ["(?=", "(?<!", "(?<=", "(?!"].iter().any(|p| self.separator.starts_with(p));
        let merge_separator =
            if keep.is_kept() || is_lookaround { "" } else { self.separator.as_str() };
        self.config.merge_splits(&splits, merge_separator)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
