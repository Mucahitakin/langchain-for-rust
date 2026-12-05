//! Shared configuration, merging, and document handling.

use std::sync::Arc;

use langchain_core::{Document, Error, Result};

type LengthFn = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// Chunk size, overlap, and how length is measured.
#[derive(Clone)]
pub struct SplitterConfig {
    pub(crate) chunk_size: usize,
    pub(crate) chunk_overlap: usize,
    length: Option<LengthFn>,
}

impl SplitterConfig {
    /// Creates a configuration measured in characters.
    pub fn new(chunk_size: usize, chunk_overlap: usize) -> Result<Self> {
        if chunk_size == 0 || chunk_overlap >= chunk_size {
            return Err(Error::InvalidInput(format!(
                "chunk_size ({chunk_size}) must be positive and larger than \
                 chunk_overlap ({chunk_overlap})"
            )));
        }
        Ok(Self { chunk_size, chunk_overlap, length: None })
    }

    /// Measures length with a function, for example a token counter.
    #[must_use]
    pub fn with_length_function(
        mut self,
        length: impl Fn(&str) -> usize + Send + Sync + 'static,
    ) -> Self {
        self.length = Some(Arc::new(length));
        self
    }

    pub(crate) fn measure(&self, text: &str) -> usize {
        self.length.as_ref().map_or_else(|| text.chars().count(), |f| f(text))
    }
}

/// A byte range of the source with its measured length.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Piece {
    pub start: usize,
    pub end: usize,
    pub len: usize,
}

/// Joins neighbouring pieces into chunks of at most `chunk_size`, carrying up to
/// `chunk_overlap` from one chunk into the next.
pub(crate) fn merge<'a>(
    text: &'a str,
    pieces: &[Piece],
    separator_len: usize,
    config: &SplitterConfig,
    out: &mut Vec<&'a str>,
) {
    let mut emit = |window: &[Piece]| {
        if let (Some(first), Some(last)) = (window.first(), window.last()) {
            push_trimmed(&text[first.start..last.end], out);
        }
    };
    let mut first = 0;
    let mut total = 0;
    for (i, piece) in pieces.iter().enumerate() {
        let joined = |first: usize, total: usize| {
            total + piece.len + if first < i { separator_len } else { 0 }
        };
        if joined(first, total) > config.chunk_size && first < i {
            emit(&pieces[first..i]);
            while first < i
                && (total > config.chunk_overlap
                    || (joined(first, total) > config.chunk_size && total > 0))
            {
                total -= pieces[first].len + if i - first > 1 { separator_len } else { 0 };
                first += 1;
            }
        }
        total = joined(first, total);
    }
    emit(&pieces[first..]);
}

pub(crate) fn push_trimmed<'a>(chunk: &'a str, out: &mut Vec<&'a str>) {
    let chunk = chunk.trim();
    if !chunk.is_empty() {
        out.push(chunk);
    }
}

/// Splits text and documents.
pub trait TextSplitter: Send + Sync {
    /// Splits text into trimmed, non-empty slices in source order.
    fn split_text<'a>(&self, text: &'a str) -> Vec<&'a str>;

    /// Splits documents. Each chunk copies its source's metadata and records the
    /// character offset where it begins under `start_index`.
    fn split_documents(&self, documents: &[Document]) -> Vec<Document> {
        let mut out = Vec::new();
        for document in documents {
            let text = document.page_content.as_str();
            let (mut byte, mut index) = (0, 0);
            for chunk in self.split_text(text) {
                // Chunks are slices of `text`, so the address gives the offset.
                let start = chunk.as_ptr().addr().saturating_sub(text.as_ptr().addr());
                if let Some(between) = text.get(byte..start) {
                    index += between.chars().count();
                    byte = start;
                }
                let mut part = Document::new(chunk);
                part.metadata = document.metadata.clone();
                out.push(part.with_metadata("start_index", index));
            }
        }
        out
    }
}
