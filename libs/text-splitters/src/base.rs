//! Shared configuration, merging, document handling, and token windows.

use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};

use crate::pyregex::py_strip;

type LengthFn = Arc<dyn Fn(&str) -> Result<usize> + Send + Sync>;

/// Whether and where a splitter keeps the separators it splits on.
///
/// Python's `keep_separator=True` is [`KeepSeparator::Start`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeepSeparator {
    /// Drop separators (`keep_separator=False`).
    #[default]
    Discard,
    /// Keep each separator at the start of the part after it
    /// (`keep_separator=True` or `"start"`).
    Start,
    /// Keep each separator at the end of the part before it
    /// (`keep_separator="end"`).
    End,
}

impl KeepSeparator {
    /// Whether separators are kept at all (Python truthiness).
    pub const fn is_kept(self) -> bool {
        !matches!(self, Self::Discard)
    }
}

impl From<bool> for KeepSeparator {
    fn from(keep: bool) -> Self {
        if keep { Self::Start } else { Self::Discard }
    }
}

/// Settings shared by every [`TextSplitter`]: chunk size, overlap, how length
/// is measured, and the Python `TextSplitter.__init__` flags.
#[derive(Clone)]
pub struct SplitterConfig {
    chunk_size: usize,
    chunk_overlap: usize,
    length: Option<LengthFn>,
    keep_separator: Option<KeepSeparator>,
    add_start_index: bool,
    strip_whitespace: bool,
}

impl fmt::Debug for SplitterConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SplitterConfig")
            .field("chunk_size", &self.chunk_size)
            .field("chunk_overlap", &self.chunk_overlap)
            .field("custom_length_function", &self.length.is_some())
            .field("keep_separator", &self.keep_separator)
            .field("add_start_index", &self.add_start_index)
            .field("strip_whitespace", &self.strip_whitespace)
            .finish()
    }
}

impl Default for SplitterConfig {
    /// Python's defaults: `chunk_size=4000`, `chunk_overlap=200`.
    fn default() -> Self {
        Self {
            chunk_size: 4000,
            chunk_overlap: 200,
            length: None,
            keep_separator: None,
            add_start_index: false,
            strip_whitespace: true,
        }
    }
}

impl SplitterConfig {
    /// Creates a configuration measured in characters (Unicode code points,
    /// like Python's `len`).
    ///
    /// Fails like Python when `chunk_size` is zero or `chunk_overlap` is
    /// larger than `chunk_size`. An overlap equal to the size is allowed.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Result<Self> {
        if chunk_size == 0 {
            return Err(Error::InvalidInput(format!("chunk_size must be > 0, got {chunk_size}")));
        }
        if chunk_overlap > chunk_size {
            return Err(Error::InvalidInput(format!(
                "Got a larger chunk overlap ({chunk_overlap}) than chunk size ({chunk_size}), \
                 should be smaller."
            )));
        }
        Ok(Self { chunk_size, chunk_overlap, ..Self::default() })
    }

    /// Measures length with a function, for example a token counter
    /// (Python's `length_function`).
    #[must_use]
    pub fn with_length_function(
        self,
        length: impl Fn(&str) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.with_fallible_length_function(move |text| Ok(length(text)))
    }

    /// Measures length with a function that can fail, for example a
    /// tokenizer that rejects special tokens. Errors surface from
    /// [`TextSplitter::split_text`].
    #[must_use]
    pub fn with_fallible_length_function(
        mut self,
        length: impl Fn(&str) -> Result<usize> + Send + Sync + 'static,
    ) -> Self {
        self.length = Some(Arc::new(length));
        self
    }

    /// Measures length as the number of tokens a Hugging Face style
    /// tokenizer produces (Python's `from_huggingface_tokenizer`).
    #[must_use]
    pub fn with_huggingface_tokenizer(
        self,
        tokenizer: impl HuggingFaceTokenizer + 'static,
    ) -> Self {
        self.with_fallible_length_function(move |text| Ok(tokenizer.tokenize(text)?.len()))
    }

    /// Keeps separators and chooses where (Python's `keep_separator`). Each
    /// splitter has its own default when this is not set.
    #[must_use]
    pub fn with_keep_separator(mut self, keep: impl Into<KeepSeparator>) -> Self {
        self.keep_separator = Some(keep.into());
        self
    }

    /// Records each chunk's character offset in the source under the
    /// `start_index` metadata key (Python's `add_start_index`).
    #[must_use]
    pub const fn with_add_start_index(mut self, add_start_index: bool) -> Self {
        self.add_start_index = add_start_index;
        self
    }

    /// Strips whitespace from the start and end of every chunk (Python's
    /// `strip_whitespace`, on by default).
    #[must_use]
    pub const fn with_strip_whitespace(mut self, strip_whitespace: bool) -> Self {
        self.strip_whitespace = strip_whitespace;
        self
    }

    pub(crate) const fn with_size(mut self, chunk_size: usize) -> Self {
        self.chunk_size = chunk_size;
        self
    }

    pub(crate) const fn with_overlap(mut self, chunk_overlap: usize) -> Self {
        self.chunk_overlap = chunk_overlap;
        self
    }

    /// The maximum chunk size.
    pub const fn chunk_size(&self) -> usize {
        self.chunk_size
    }

    /// The overlap between chunks.
    pub const fn chunk_overlap(&self) -> usize {
        self.chunk_overlap
    }

    /// Whether `start_index` metadata is added.
    pub const fn add_start_index(&self) -> bool {
        self.add_start_index
    }

    /// Whether chunks are stripped.
    pub const fn strip_whitespace(&self) -> bool {
        self.strip_whitespace
    }

    /// The configured separator handling, if set.
    pub const fn keep_separator(&self) -> Option<KeepSeparator> {
        self.keep_separator
    }

    pub(crate) fn keep_separator_or(&self, default: KeepSeparator) -> KeepSeparator {
        self.keep_separator.unwrap_or(default)
    }

    /// Measures `text` with the length function (characters by default).
    pub fn length(&self, text: &str) -> Result<usize> {
        match &self.length {
            Some(f) => f(text),
            None => Ok(text.chars().count()),
        }
    }

    fn join_docs(&self, docs: &VecDeque<(&str, usize)>, separator: &str) -> Option<String> {
        let mut text = String::new();
        for (i, (doc, _)) in docs.iter().enumerate() {
            if i > 0 {
                text.push_str(separator);
            }
            text.push_str(doc);
        }
        if self.strip_whitespace {
            let stripped = py_strip(&text);
            if stripped.len() != text.len() {
                text = stripped.to_owned();
            }
        }
        (!text.is_empty()).then_some(text)
    }

    /// Combines small splits into chunks of at most `chunk_size`, joined
    /// with `separator` and overlapping by up to `chunk_overlap` (Python's
    /// `TextSplitter._merge_splits`). A single split longer than the chunk
    /// size becomes its own chunk, with a warning.
    pub fn merge_splits<S: AsRef<str>>(
        &self,
        splits: &[S],
        separator: &str,
    ) -> Result<Vec<String>> {
        let separator_len = self.length(separator)?;
        let (size, overlap) = (self.chunk_size, self.chunk_overlap);
        let mut docs = Vec::new();
        let mut current: VecDeque<(&str, usize)> = VecDeque::new();
        let mut total = 0usize;
        for split in splits {
            let split = split.as_ref();
            let len = self.length(split)?;
            let joined = |current: &VecDeque<(&str, usize)>, total: usize| {
                total + len + if current.is_empty() { 0 } else { separator_len }
            };
            if joined(&current, total) > size {
                if total > size {
                    tracing::warn!(
                        "Created a chunk of size {total}, which is longer than the specified {size}"
                    );
                }
                if !current.is_empty() {
                    if let Some(doc) = self.join_docs(&current, separator) {
                        docs.push(doc);
                    }
                    while total > overlap || (joined(&current, total) > size && total > 0) {
                        let Some((_, first_len)) = current.pop_front() else { break };
                        let with_separator = if current.is_empty() { 0 } else { separator_len };
                        total = total.saturating_sub(first_len + with_separator);
                    }
                }
            }
            current.push_back((split, len));
            total += len + if current.len() > 1 { separator_len } else { 0 };
        }
        if let Some(doc) = self.join_docs(&current, separator) {
            docs.push(doc);
        }
        Ok(docs)
    }
}

/// A tokenizer used to measure length, like a Hugging Face
/// `PreTrainedTokenizerBase` (`len(tokenizer.tokenize(text))`).
///
/// Implement it for your tokenizer, for example a `tokenizers::Tokenizer`.
pub trait HuggingFaceTokenizer: Send + Sync {
    /// Splits text into tokens.
    fn tokenize(&self, text: &str) -> Result<Vec<String>>;
}

impl<F> HuggingFaceTokenizer for F
where
    F: Fn(&str) -> Vec<String> + Send + Sync,
{
    fn tokenize(&self, text: &str) -> Result<Vec<String>> {
        Ok(self(text))
    }
}

/// Moves between character and byte offsets of one text, remembering the
/// last position so that nearby lookups are cheap.
struct CharCursor<'a> {
    text: &'a str,
    byte: usize,
    char: usize,
}

impl<'a> CharCursor<'a> {
    const fn new(text: &'a str) -> Self {
        Self { text, byte: 0, char: 0 }
    }

    /// Byte offset of character `target`, or `None` past the end.
    fn seek(&mut self, target: usize) -> Option<usize> {
        while self.char < target {
            let c = self.text[self.byte..].chars().next()?;
            self.byte += c.len_utf8();
            self.char += 1;
        }
        while self.char > target {
            let c = self.text[..self.byte].chars().next_back()?;
            self.byte -= c.len_utf8();
            self.char -= 1;
        }
        Some(self.byte)
    }

    /// Python's `text.find(sub, start)` in characters, `-1` when absent.
    fn find(&mut self, sub: &str, start: usize) -> i64 {
        let Some(from) = self.seek(start) else { return -1 };
        match self.text[from..].find(sub) {
            Some(at) => {
                let index = start + self.text[from..from + at].chars().count();
                i64::try_from(index).unwrap_or(i64::MAX)
            }
            None => -1,
        }
    }
}

fn as_i64(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// Splits text and documents.
pub trait TextSplitter: Send + Sync {
    /// Splits text into chunks.
    fn split_text(&self, text: &str) -> Result<Vec<String>>;

    /// The splitter's shared settings.
    fn config(&self) -> &SplitterConfig;

    /// Splits each text into documents carrying a copy of the matching
    /// metadata (Python's `create_documents`). With `add_start_index`, each
    /// chunk records its character offset under `start_index`, found with
    /// Python's `text.find(chunk, previous_start + previous_len - overlap)`
    /// (`-1` if the chunk does not occur verbatim).
    fn create_documents(
        &self,
        texts: &[&str],
        metadatas: Option<&[Map<String, Value>]>,
    ) -> Result<Vec<Document>> {
        let metadatas = metadatas.filter(|m| !m.is_empty());
        let config = self.config();
        let mut documents = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let metadata = match metadatas {
                Some(all) => all.get(i).ok_or_else(|| {
                    Error::InvalidInput(format!(
                        "got {} metadatas for {} texts",
                        all.len(),
                        texts.len()
                    ))
                })?,
                None => &Map::new(),
            };
            let mut cursor = CharCursor::new(text);
            let (mut index, mut previous_chunk_len) = (0i64, 0i64);
            for chunk in self.split_text(text)? {
                let mut metadata = metadata.clone();
                if config.add_start_index {
                    let offset = index + previous_chunk_len - as_i64(config.chunk_overlap);
                    let start = usize::try_from(offset.max(0)).unwrap_or(0);
                    index = cursor.find(&chunk, start);
                    metadata.insert("start_index".to_owned(), Value::from(index));
                    previous_chunk_len = as_i64(chunk.chars().count());
                }
                let mut document = Document::new(chunk);
                document.metadata = metadata;
                documents.push(document);
            }
        }
        Ok(documents)
    }

    /// Splits documents, copying each one's metadata onto its chunks
    /// (Python's `split_documents`). Ids are not copied.
    fn split_documents(&self, documents: &[Document]) -> Result<Vec<Document>> {
        let texts: Vec<&str> = documents.iter().map(|d| d.page_content.as_str()).collect();
        let metadatas: Vec<Map<String, Value>> =
            documents.iter().map(|d| d.metadata.clone()).collect();
        self.create_documents(&texts, Some(&metadatas))
    }

    /// Same as [`split_documents`](TextSplitter::split_documents) (Python's
    /// `transform_documents`).
    fn transform_documents(&self, documents: &[Document]) -> Result<Vec<Document>> {
        self.split_documents(documents)
    }
}

type EncodeFn = Arc<dyn Fn(&str) -> Result<Vec<u32>> + Send + Sync>;
type DecodeFn = Arc<dyn Fn(&[u32]) -> Result<String> + Send + Sync>;

/// Token window settings and codec for [`split_text_on_tokens`] (Python's
/// `Tokenizer` dataclass).
#[derive(Clone)]
pub struct Tokenizer {
    /// Overlap in tokens between chunks.
    pub chunk_overlap: usize,
    /// Maximum number of tokens per chunk.
    pub tokens_per_chunk: usize,
    decode: DecodeFn,
    encode: EncodeFn,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("chunk_overlap", &self.chunk_overlap)
            .field("tokens_per_chunk", &self.tokens_per_chunk)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Creates a tokenizer from encode and decode functions.
    pub fn new(
        chunk_overlap: usize,
        tokens_per_chunk: usize,
        encode: impl Fn(&str) -> Result<Vec<u32>> + Send + Sync + 'static,
        decode: impl Fn(&[u32]) -> Result<String> + Send + Sync + 'static,
    ) -> Self {
        Self { chunk_overlap, tokens_per_chunk, decode: Arc::new(decode), encode: Arc::new(encode) }
    }

    /// Encodes text into token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        (self.encode)(text)
    }

    /// Decodes token ids into text.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        (self.decode)(ids)
    }
}

/// Encodes `text`, then decodes windows of `tokens_per_chunk` tokens that
/// start every `tokens_per_chunk - chunk_overlap` tokens. Empty decodes are
/// skipped (Python's `split_text_on_tokens`).
pub fn split_text_on_tokens(text: &str, tokenizer: &Tokenizer) -> Result<Vec<String>> {
    let input_ids = tokenizer.encode(text)?;
    if tokenizer.tokens_per_chunk <= tokenizer.chunk_overlap {
        return Err(Error::InvalidInput(
            "tokens_per_chunk must be greater than chunk_overlap".into(),
        ));
    }
    let step = tokenizer.tokens_per_chunk - tokenizer.chunk_overlap;
    let mut splits = Vec::new();
    let mut start = 0;
    while start < input_ids.len() {
        let end = (start + tokenizer.tokens_per_chunk).min(input_ids.len());
        let decoded = tokenizer.decode(&input_ids[start..end])?;
        if !decoded.is_empty() {
            splits.push(decoded);
        }
        if end == input_ids.len() {
            break;
        }
        start += step;
    }
    Ok(splits)
}
