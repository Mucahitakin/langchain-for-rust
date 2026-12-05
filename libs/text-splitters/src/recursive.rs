//! Splitting on progressively finer separators.

use crate::Language;
use crate::base::{Piece, SplitterConfig, TextSplitter, merge, push_trimmed};

/// Splits on the first separator that occurs, then splits oversized parts with
/// the remaining ones. This is the recommended default splitter.
#[derive(Clone)]
pub struct RecursiveCharacterTextSplitter {
    config: SplitterConfig,
    separators: Vec<String>,
}

impl RecursiveCharacterTextSplitter {
    /// Creates a splitter for prose: paragraphs, lines, words, then characters.
    pub fn new(config: SplitterConfig) -> Self {
        Self::with_separators(config, ["\n\n", "\n", " ", ""])
    }

    /// Creates a splitter for a markup or programming language.
    pub fn for_language(config: SplitterConfig, language: Language) -> Self {
        Self::with_separators(config, language.separators().iter().copied())
    }

    /// Creates a splitter with custom separators, coarsest first. An empty
    /// separator means "between characters".
    pub fn with_separators<S: Into<String>>(
        config: SplitterConfig,
        separators: impl IntoIterator<Item = S>,
    ) -> Self {
        Self { config, separators: separators.into_iter().map(Into::into).collect() }
    }

    fn split<'a>(
        &self,
        text: &'a str,
        range: Piece,
        separators: &[String],
        out: &mut Vec<&'a str>,
    ) {
        let source = &text[range.start..range.end];
        let Some(used) = separators.iter().position(|s| s.is_empty() || source.contains(s)) else {
            push_trimmed(source, out);
            return;
        };
        let (separator, finer) = (&separators[used], &separators[used + 1..]);

        let mut pending = Vec::new();
        let mut visit = |start: usize, end: usize| {
            if start == end {
                return;
            }
            let (start, end) = (range.start + start, range.start + end);
            let piece = Piece { start, end, len: self.config.measure(&text[start..end]) };
            if piece.len < self.config.chunk_size {
                pending.push(piece);
                return;
            }
            merge(text, &pending, 0, &self.config, out);
            pending.clear();
            self.split(text, piece, finer, out);
        };
        // A separator stays at the start of the part that follows it.
        let mut start = 0;
        if separator.is_empty() {
            for (at, c) in source.char_indices() {
                visit(at, at + c.len_utf8());
            }
        } else {
            for (at, _) in source.match_indices(separator.as_str()) {
                visit(start, at);
                start = at;
            }
            visit(start, source.len());
        }
        merge(text, &pending, 0, &self.config, out);
    }
}

impl TextSplitter for RecursiveCharacterTextSplitter {
    fn split_text<'a>(&self, text: &'a str) -> Vec<&'a str> {
        let mut out = Vec::new();
        self.split(text, Piece { start: 0, end: text.len(), len: 0 }, &self.separators, &mut out);
        out
    }
}
