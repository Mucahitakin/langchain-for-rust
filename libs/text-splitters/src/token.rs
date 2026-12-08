//! Token counting and splitting with OpenAI's tiktoken encodings.

use std::collections::HashSet;
use std::fmt;

use langchain_core::{Error, Result};
use tiktoken_rs::CoreBPE;
use tiktoken_rs::tokenizer::{Tokenizer as Encoding, get_tokenizer};

use crate::base::{SplitterConfig, TextSplitter, Tokenizer, split_text_on_tokens};

/// A set of special tokens, or all of an encoding's special tokens
/// (Python's `Literal["all"] | AbstractSet[str]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpecialTokens {
    /// Every special token of the encoding (`"all"`).
    All,
    /// Only these special tokens.
    Set(HashSet<String>),
}

impl SpecialTokens {
    /// No special tokens (`set()`).
    pub fn none() -> Self {
        Self::Set(HashSet::new())
    }
}

impl<S: Into<String>> FromIterator<S> for SpecialTokens {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        Self::Set(iter.into_iter().map(Into::into).collect())
    }
}

/// Which tiktoken encoding to use and how to treat special tokens.
///
/// Defaults match Python: `encoding_name="gpt2"`, no model,
/// `allowed_special=set()`, `disallowed_special="all"`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TiktokenOptions {
    /// Encoding name: `gpt2`, `r50k_base`, `p50k_base`, `p50k_edit`,
    /// `cl100k_base`, `o200k_base`, or `o200k_harmony`.
    pub encoding_name: String,
    /// A model name; overrides `encoding_name` with the model's encoding, as
    /// `tiktoken.encoding_for_model` does.
    pub model_name: Option<String>,
    /// Special tokens encoded as special tokens.
    pub allowed_special: SpecialTokens,
    /// Special tokens that make encoding fail when found in the text.
    pub disallowed_special: SpecialTokens,
}

impl Default for TiktokenOptions {
    fn default() -> Self {
        Self {
            encoding_name: "gpt2".into(),
            model_name: None,
            allowed_special: SpecialTokens::none(),
            disallowed_special: SpecialTokens::All,
        }
    }
}

impl TiktokenOptions {
    /// Uses the named encoding.
    #[must_use]
    pub fn with_encoding_name(mut self, encoding_name: impl Into<String>) -> Self {
        self.encoding_name = encoding_name.into();
        self
    }

    /// Uses the encoding of a model, for example `gpt-4o`.
    #[must_use]
    pub fn with_model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = Some(model_name.into());
        self
    }

    /// Sets the allowed special tokens.
    #[must_use]
    pub fn with_allowed_special(mut self, allowed: SpecialTokens) -> Self {
        self.allowed_special = allowed;
        self
    }

    /// Sets the disallowed special tokens.
    #[must_use]
    pub fn with_disallowed_special(mut self, disallowed: SpecialTokens) -> Self {
        self.disallowed_special = disallowed;
        self
    }
}

const fn encoding_name(encoding: Encoding) -> &'static str {
    match encoding {
        Encoding::O200kHarmony => "o200k_harmony",
        Encoding::O200kBase => "o200k_base",
        Encoding::Cl100kBase => "cl100k_base",
        Encoding::P50kBase => "p50k_base",
        Encoding::R50kBase => "r50k_base",
        Encoding::P50kEdit => "p50k_edit",
        Encoding::Gpt2 => "gpt2",
    }
}

fn encoding_by_name(name: &str) -> Result<Encoding> {
    Ok(match name {
        "gpt2" => Encoding::Gpt2,
        "r50k_base" => Encoding::R50kBase,
        "p50k_base" => Encoding::P50kBase,
        "p50k_edit" => Encoding::P50kEdit,
        "cl100k_base" => Encoding::Cl100kBase,
        "o200k_base" => Encoding::O200kBase,
        "o200k_harmony" => Encoding::O200kHarmony,
        _ => return Err(Error::InvalidInput(format!("Unknown encoding {name}."))),
    })
}

/// A tiktoken encoding with Python's special-token checks
/// (`tiktoken.Encoding.encode(text, allowed_special, disallowed_special)`).
#[derive(Clone)]
pub struct TiktokenEncoder {
    bpe: &'static CoreBPE,
    name: &'static str,
    allowed: HashSet<String>,
    disallowed: Vec<String>,
}

impl fmt::Debug for TiktokenEncoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TiktokenEncoder")
            .field("name", &self.name)
            .field("allowed", &self.allowed)
            .field("disallowed", &self.disallowed)
            .finish_non_exhaustive()
    }
}

impl TiktokenEncoder {
    /// Loads the encoding named by `options` (bundled, no download).
    pub fn new(options: &TiktokenOptions) -> Result<Self> {
        let encoding = match &options.model_name {
            Some(model) => get_tokenizer(model).ok_or_else(|| {
                Error::InvalidInput(format!(
                    "Could not automatically map {model} to a tokeniser. Please use \
                     `tiktoken.get_encoding` to explicitly get the tokeniser you expect."
                ))
            })?,
            None => encoding_by_name(&options.encoding_name)?,
        };
        let bpe = tiktoken_rs::bpe_for_tokenizer(encoding)
            .map_err(|e| Error::InvalidInput(format!("cannot load encoding: {e}")))?;
        let special: HashSet<String> =
            bpe.special_tokens().into_iter().map(str::to_owned).collect();
        let allowed = match &options.allowed_special {
            SpecialTokens::All => special.clone(),
            SpecialTokens::Set(set) => set.clone(),
        };
        let mut disallowed: Vec<String> = match &options.disallowed_special {
            SpecialTokens::All => special.difference(&allowed).cloned().collect(),
            SpecialTokens::Set(set) => set.iter().cloned().collect(),
        };
        disallowed.sort();
        Ok(Self { bpe, name: encoding_name(encoding), allowed, disallowed })
    }

    /// The encoding name, for example `o200k_base`.
    pub const fn name(&self) -> &'static str {
        self.name
    }

    /// Encodes text. Fails if the text contains a disallowed special token.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let first = self
            .disallowed
            .iter()
            .filter_map(|token| text.find(token.as_str()).map(|at| (at, token)))
            .min_by_key(|(at, token)| (*at, std::cmp::Reverse(token.len())));
        if let Some((_, token)) = first {
            return Err(Error::InvalidInput(format!(
                "Encountered text corresponding to disallowed special token '{token}'.\n\
                 If you want this text to be encoded as a special token, pass it to \
                 `allowed_special`, e.g. `allowed_special={{'{token}', ...}}`.\n\
                 If you want this text to be encoded as normal text, disable the check for \
                 this token by passing `disallowed_special=(enc.special_tokens_set - \
                 {{'{token}'}})`.\nTo disable this check for all special tokens, pass \
                 `disallowed_special=()`.\n"
            )));
        }
        let allowed: HashSet<&str> = self.allowed.iter().map(String::as_str).collect();
        self.bpe
            .encode(text, &allowed)
            .map(|(tokens, _)| tokens)
            .map_err(|e| Error::InvalidInput(format!("tiktoken encoding failed: {e}")))
    }

    /// Counts the tokens of `text` (the `from_tiktoken_encoder` length).
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text)?.len())
    }

    /// Decodes tokens, replacing invalid UTF-8 at token boundaries with
    /// U+FFFD (Python's `decode(errors="replace")`).
    pub fn decode(&self, tokens: &[u32]) -> Result<String> {
        let bytes = self
            .bpe
            .decode_bytes(tokens)
            .map_err(|e| Error::InvalidInput(format!("invalid token: {e:?}")))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

impl SplitterConfig {
    /// Measures length in tiktoken tokens (the length function of Python's
    /// `from_tiktoken_encoder`).
    pub fn with_tiktoken_length(self, options: &TiktokenOptions) -> Result<Self> {
        let encoder = TiktokenEncoder::new(options)?;
        Ok(self.with_fallible_length_function(move |text| encoder.count_tokens(text)))
    }
}

/// Splits text into windows of `chunk_size` tokens overlapping by
/// `chunk_overlap` tokens (Python's `TokenTextSplitter`).
#[derive(Debug, Clone)]
pub struct TokenTextSplitter {
    config: SplitterConfig,
    encoder: TiktokenEncoder,
}

impl TokenTextSplitter {
    /// Creates a splitter with the given encoding.
    pub fn new(config: SplitterConfig, options: &TiktokenOptions) -> Result<Self> {
        Ok(Self { config, encoder: TiktokenEncoder::new(options)? })
    }

    /// Like [`new`](Self::new), also measuring length in tokens (Python's
    /// `TokenTextSplitter.from_tiktoken_encoder`).
    pub fn from_tiktoken_encoder(
        config: SplitterConfig,
        options: &TiktokenOptions,
    ) -> Result<Self> {
        Self::new(config.with_tiktoken_length(options)?, options)
    }

    /// The encoder.
    pub const fn encoder(&self) -> &TiktokenEncoder {
        &self.encoder
    }

    /// The encoding name, for example `gpt2`.
    pub const fn encoding_name(&self) -> &'static str {
        self.encoder.name
    }
}

impl TextSplitter for TokenTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let encoder = self.encoder.clone();
        let decoder = self.encoder.clone();
        let tokenizer = Tokenizer::new(
            self.config.chunk_overlap(),
            self.config.chunk_size(),
            move |text| encoder.encode(text),
            move |ids| decoder.decode(ids),
        );
        split_text_on_tokens(text, &tokenizer)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
