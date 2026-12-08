//! Splitting on progressively finer separators.

use langchain_core::Result;

use crate::Language;
use crate::base::{KeepSeparator, SplitterConfig, TextSplitter};
use crate::character::{Pattern, split_text_with_regex};

/// Python's default separators: paragraphs, lines, words, characters.
pub(crate) const DEFAULT_SEPARATORS: [&str; 4] = ["\n\n", "\n", " ", ""];

/// A separator with its compiled search and split patterns.
#[derive(Debug, Clone)]
pub(crate) struct Separator {
    raw: String,
    search: Pattern,
    split: Pattern,
}

impl Separator {
    pub(crate) fn compile(raw: &str, is_regex: bool, keep: KeepSeparator) -> Self {
        Self {
            raw: raw.to_owned(),
            search: Pattern::new(raw, is_regex),
            split: if keep.is_kept() {
                Pattern::capturing(raw, is_regex)
            } else {
                Pattern::new(raw, is_regex)
            },
        }
    }

    pub(crate) fn compile_all<S: AsRef<str>>(
        separators: &[S],
        is_regex: bool,
        keep: KeepSeparator,
    ) -> Vec<Self> {
        separators.iter().map(|s| Self::compile(s.as_ref(), is_regex, keep)).collect()
    }
}

/// Python's `RecursiveCharacterTextSplitter._split_text`.
pub(crate) fn split_recursive(
    config: &SplitterConfig,
    keep: KeepSeparator,
    text: &str,
    separators: &[Separator],
) -> Result<Vec<String>> {
    let mut final_chunks = Vec::new();
    let Some(last) = separators.last() else {
        // Python indexes `separators[-1]` and fails on an empty list.
        return Err(langchain_core::Error::InvalidInput("separators must not be empty".into()));
    };
    let mut separator = last;
    let mut new_separators: &[Separator] = &[];
    for (i, candidate) in separators.iter().enumerate() {
        if candidate.raw.is_empty() {
            separator = candidate;
            break;
        }
        if crate::pyregex::search(candidate.search.regex()?, text)? {
            separator = candidate;
            new_separators = &separators[i + 1..];
            break;
        }
    }

    let splits = split_text_with_regex(text, separator.raw.is_empty(), &separator.split, keep)?;
    let merge_separator = if keep.is_kept() { "" } else { separator.raw.as_str() };
    let mut good_splits: Vec<String> = Vec::new();
    for split in splits {
        if config.length(&split)? < config.chunk_size() {
            good_splits.push(split);
            continue;
        }
        if !good_splits.is_empty() {
            final_chunks.extend(config.merge_splits(&good_splits, merge_separator)?);
            good_splits.clear();
        }
        if new_separators.is_empty() {
            final_chunks.push(split);
        } else {
            final_chunks.extend(split_recursive(config, keep, &split, new_separators)?);
        }
    }
    if !good_splits.is_empty() {
        final_chunks.extend(config.merge_splits(&good_splits, merge_separator)?);
    }
    Ok(final_chunks)
}

/// Splits on the first separator that occurs, then splits oversized parts with
/// the remaining ones (Python's `RecursiveCharacterTextSplitter`). This is the
/// recommended default splitter.
///
/// Separators are kept at the start of the following part unless the config
/// sets `keep_separator`.
#[derive(Debug, Clone)]
pub struct RecursiveCharacterTextSplitter {
    config: SplitterConfig,
    separators: Vec<String>,
    is_separator_regex: bool,
    compiled: Vec<Separator>,
}

impl Default for RecursiveCharacterTextSplitter {
    /// Python's defaults: 4000 characters, overlap 200, default separators.
    fn default() -> Self {
        Self::new(SplitterConfig::default())
    }
}

impl RecursiveCharacterTextSplitter {
    /// Creates a splitter for prose: paragraphs, lines, words, then characters.
    pub fn new(config: SplitterConfig) -> Self {
        Self::with_separators(config, DEFAULT_SEPARATORS)
    }

    /// Creates a splitter with custom separators, coarsest first. An empty
    /// separator means "between characters". An empty list means the
    /// defaults, as in Python (`separators or [...]`).
    pub fn with_separators<S: Into<String>>(
        config: SplitterConfig,
        separators: impl IntoIterator<Item = S>,
    ) -> Self {
        let mut separators: Vec<String> = separators.into_iter().map(Into::into).collect();
        if separators.is_empty() {
            separators = DEFAULT_SEPARATORS.map(String::from).to_vec();
        }
        let keep = config.keep_separator_or(KeepSeparator::Start);
        let compiled = Separator::compile_all(&separators, false, keep);
        Self { config, separators, is_separator_regex: false, compiled }
    }

    /// Treats the separators as Python regular expressions
    /// (`is_separator_regex`).
    #[must_use]
    pub fn with_separator_regex(mut self, is_separator_regex: bool) -> Self {
        self.is_separator_regex = is_separator_regex;
        self.compiled = Separator::compile_all(&self.separators, is_separator_regex, self.keep());
        self
    }

    /// Creates a splitter with a language's separators, as regular
    /// expressions (Python's `from_language`). Fails for languages without
    /// separators, like Python.
    pub fn from_language(config: SplitterConfig, language: Language) -> Result<Self> {
        let separators = Self::get_separators_for_language(language)?;
        Ok(Self::with_separators(config, separators).with_separator_regex(true))
    }

    /// The separators for a language (Python's `get_separators_for_language`).
    pub fn get_separators_for_language(language: Language) -> Result<Vec<String>> {
        Ok(language.separators()?.iter().map(|s| (*s).to_owned()).collect())
    }

    /// Uses tiktoken tokens to measure length (Python's
    /// `RecursiveCharacterTextSplitter.from_tiktoken_encoder`).
    #[cfg(feature = "tiktoken")]
    pub fn from_tiktoken_encoder(
        config: SplitterConfig,
        options: &crate::TiktokenOptions,
    ) -> Result<Self> {
        Ok(Self::new(config.with_tiktoken_length(options)?))
    }

    /// Uses a Hugging Face style tokenizer to measure length (Python's
    /// `from_huggingface_tokenizer`).
    pub fn from_huggingface_tokenizer(
        config: SplitterConfig,
        tokenizer: impl crate::HuggingFaceTokenizer + 'static,
    ) -> Self {
        Self::new(config.with_huggingface_tokenizer(tokenizer))
    }

    /// The separators, coarsest first.
    pub fn separators(&self) -> &[String] {
        &self.separators
    }

    /// Whether the separators are regular expressions.
    pub const fn is_separator_regex(&self) -> bool {
        self.is_separator_regex
    }

    fn keep(&self) -> KeepSeparator {
        self.config.keep_separator_or(KeepSeparator::Start)
    }
}

impl TextSplitter for RecursiveCharacterTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        split_recursive(&self.config, self.keep(), text, &self.compiled)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
