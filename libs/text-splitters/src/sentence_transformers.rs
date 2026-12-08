//! Token windows for sentence-transformers models.

use std::sync::Arc;

use langchain_core::{Error, Result};

use crate::base::{SplitterConfig, TextSplitter, Tokenizer, split_text_on_tokens};

/// The tokenizer of a sentence-transformers model, for example a wrapper
/// around a `tokenizers::Tokenizer` loaded from the model's
/// `tokenizer.json`.
pub trait SentenceTransformersTokenizer: Send + Sync {
    /// Encodes text with the start and end special tokens and without
    /// truncation (`tokenizer.encode(text, truncation="do_not_truncate")`).
    fn encode(&self, text: &str) -> Result<Vec<u32>>;

    /// Decodes token ids into text (`tokenizer.decode(ids)`).
    fn decode(&self, ids: &[u32]) -> Result<String>;

    /// The model's maximum sequence length (`model.max_seq_length`), if any.
    fn max_seq_length(&self) -> Option<usize>;
}

/// Splits text into windows of model tokens (Python's
/// `SentenceTransformersTokenTextSplitter`).
///
/// The start and end tokens are stripped before windowing. Windows hold
/// `tokens_per_chunk` tokens (the model's maximum by default) and overlap by
/// the config's `chunk_overlap`.
#[derive(Clone)]
pub struct SentenceTransformersTokenTextSplitter {
    config: SplitterConfig,
    tokenizer: Arc<dyn SentenceTransformersTokenizer>,
    model_name: String,
    maximum_tokens_per_chunk: Option<usize>,
    tokens_per_chunk: usize,
}

impl std::fmt::Debug for SentenceTransformersTokenTextSplitter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SentenceTransformersTokenTextSplitter")
            .field("config", &self.config)
            .field("model_name", &self.model_name)
            .field("maximum_tokens_per_chunk", &self.maximum_tokens_per_chunk)
            .field("tokens_per_chunk", &self.tokens_per_chunk)
            .finish_non_exhaustive()
    }
}

impl SentenceTransformersTokenTextSplitter {
    /// Python's default model name.
    pub const DEFAULT_MODEL_NAME: &'static str = "sentence-transformers/all-mpnet-base-v2";

    /// Python's default configuration: `chunk_size=4000`, `chunk_overlap=50`.
    pub fn default_config() -> SplitterConfig {
        SplitterConfig::default().with_overlap(50)
    }

    /// Creates a splitter. `tokens_per_chunk` defaults to the model's maximum
    /// sequence length; it fails if neither is known or if it exceeds the
    /// maximum. `model_name` is only used in messages.
    pub fn new(
        config: SplitterConfig,
        tokenizer: impl SentenceTransformersTokenizer + 'static,
        model_name: impl Into<String>,
        tokens_per_chunk: Option<usize>,
    ) -> Result<Self> {
        let model_name = model_name.into();
        let maximum_tokens_per_chunk = tokenizer.max_seq_length();
        let tokens_per_chunk = match (tokens_per_chunk, maximum_tokens_per_chunk) {
            (Some(tokens), _) => tokens,
            (None, Some(maximum)) => maximum,
            (None, None) => {
                return Err(Error::InvalidInput(
                    "The model does not have a maximum token limit, and tokens_per_chunk was \
                     not provided. Please provide a value for tokens_per_chunk."
                        .into(),
                ));
            }
        };
        if let Some(maximum) = maximum_tokens_per_chunk.filter(|m| tokens_per_chunk > *m) {
            return Err(Error::InvalidInput(format!(
                "The token limit of the models '{model_name}' is: {maximum}. Argument \
                 tokens_per_chunk={tokens_per_chunk} > maximum token limit."
            )));
        }
        Ok(Self {
            config,
            tokenizer: Arc::new(tokenizer),
            model_name,
            maximum_tokens_per_chunk,
            tokens_per_chunk,
        })
    }

    /// The model name.
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    /// The model's maximum sequence length.
    pub const fn maximum_tokens_per_chunk(&self) -> Option<usize> {
        self.maximum_tokens_per_chunk
    }

    /// Tokens per window.
    pub const fn tokens_per_chunk(&self) -> usize {
        self.tokens_per_chunk
    }

    /// Counts tokens including the start and end tokens.
    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.tokenizer.encode(text)?.len())
    }
}

impl TextSplitter for SentenceTransformersTokenTextSplitter {
    fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let encoder = Arc::clone(&self.tokenizer);
        let decoder = Arc::clone(&self.tokenizer);
        let tokenizer = Tokenizer::new(
            self.config.chunk_overlap(),
            self.tokens_per_chunk,
            move |text| {
                // Python's `self._encode(text)[1:-1]`.
                let ids = encoder.encode(text)?;
                Ok(match ids.len() {
                    0..=2 => Vec::new(),
                    n => ids[1..n - 1].to_vec(),
                })
            },
            move |ids| decoder.decode(ids),
        );
        split_text_on_tokens(text, &tokenizer)
    }

    fn config(&self) -> &SplitterConfig {
        &self.config
    }
}
