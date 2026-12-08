//! Splitting where the meaning shifts, measured with embeddings.
//!
//! A port of `SemanticChunker` from `langchain_experimental`. The statistics
//! reproduce NumPy's `percentile` (linear interpolation), `mean` and `std`
//! (pairwise summation, population deviation) and `gradient`.

use std::sync::Arc;

use fancy_regex::Regex;
use langchain_core::{Document, Embeddings, Error, Result};
use serde_json::{Map, Value};

use crate::py_str;

/// How the distance threshold that starts a new chunk is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BreakpointThresholdType {
    /// The given percentile of the distances (default amount 95).
    Percentile,
    /// Mean plus the given number of standard deviations (default 3).
    StandardDeviation,
    /// Mean plus the given multiple of the interquartile range (default 1.5).
    Interquartile,
    /// The given percentile of the distances' gradient (default 95).
    Gradient,
}

impl BreakpointThresholdType {
    /// The amount used when none is configured.
    pub const fn default_amount(self) -> f64 {
        match self {
            Self::Percentile | Self::Gradient => 95.0,
            Self::StandardDeviation => 3.0,
            Self::Interquartile => 1.5,
        }
    }
}

/// The default sentence boundary: whitespace after `.`, `?` or `!`.
pub const DEFAULT_SENTENCE_SPLIT_REGEX: &str = r"(?<=[.?!])\s+";

/// Splits text into sentences, embeds each sentence together with its
/// neighbours, and starts a new chunk where the cosine distance between
/// neighbouring groups exceeds a threshold.
#[derive(Clone)]
pub struct SemanticChunker {
    embeddings: Arc<dyn Embeddings>,
    buffer_size: usize,
    add_start_index: bool,
    threshold_type: BreakpointThresholdType,
    threshold_amount: f64,
    number_of_chunks: Option<usize>,
    /// `None` is [`DEFAULT_SENTENCE_SPLIT_REGEX`], matched without a regex.
    sentence_split: Option<Regex>,
    min_chunk_size: Option<usize>,
}

impl SemanticChunker {
    /// Creates a chunker with a buffer of one sentence on each side and the
    /// 95th-percentile threshold.
    pub fn new(embeddings: Arc<dyn Embeddings>) -> Self {
        Self {
            embeddings,
            buffer_size: 1,
            add_start_index: false,
            threshold_type: BreakpointThresholdType::Percentile,
            threshold_amount: BreakpointThresholdType::Percentile.default_amount(),
            number_of_chunks: None,
            sentence_split: None,
            min_chunk_size: None,
        }
    }

    /// Sets how many sentences on each side are embedded with a sentence.
    #[must_use]
    pub fn with_buffer_size(mut self, buffer_size: usize) -> Self {
        self.buffer_size = buffer_size;
        self
    }

    /// Records each chunk's character offset under `start_index`, counted as
    /// the summed lengths of the preceding chunks.
    #[must_use]
    pub fn with_add_start_index(mut self, add_start_index: bool) -> Self {
        self.add_start_index = add_start_index;
        self
    }

    /// Sets the threshold type, with its default amount unless `amount` is
    /// given.
    #[must_use]
    pub fn with_breakpoint_threshold(
        mut self,
        threshold_type: BreakpointThresholdType,
        amount: Option<f64>,
    ) -> Self {
        self.threshold_type = threshold_type;
        self.threshold_amount = amount.unwrap_or_else(|| threshold_type.default_amount());
        self
    }

    /// Derives the threshold from a desired number of chunks instead.
    #[must_use]
    pub fn with_number_of_chunks(mut self, number_of_chunks: Option<usize>) -> Self {
        self.number_of_chunks = number_of_chunks;
        self
    }

    /// Sets the sentence boundary pattern. Lookaround is supported; capture
    /// groups are kept in the output as Python's `re.split` keeps them.
    pub fn with_sentence_split_regex(mut self, pattern: &str) -> Result<Self> {
        self.sentence_split = if pattern == DEFAULT_SENTENCE_SPLIT_REGEX {
            None
        } else {
            Some(Regex::new(pattern).map_err(|e| Error::InvalidInput(e.to_string()))?)
        };
        Ok(self)
    }

    /// The default pattern: every whitespace run (Python's `\s`) that follows
    /// `.`, `?` or `!`.
    fn split_default(text: &str) -> Vec<String> {
        let mut parts = Vec::new();
        let mut last = 0;
        let mut previous = None;
        let mut chars = text.char_indices().peekable();
        while let Some((at, c)) = chars.next() {
            if py_str::is_space(c) && matches!(previous, Some('.' | '?' | '!')) {
                let mut end = at + c.len_utf8();
                while let Some(&(next_at, next)) = chars.peek() {
                    if !py_str::is_space(next) {
                        break;
                    }
                    end = next_at + next.len_utf8();
                    chars.next();
                }
                parts.push(text[last..at].to_owned());
                last = end;
                previous = text[..end].chars().next_back();
                continue;
            }
            previous = Some(c);
        }
        parts.push(text[last..].to_owned());
        parts
    }

    /// Merges a chunk shorter than this many characters into the next one.
    #[must_use]
    pub fn with_min_chunk_size(mut self, min_chunk_size: Option<usize>) -> Self {
        self.min_chunk_size = min_chunk_size;
        self
    }

    /// `re.split(pattern, text)`.
    fn split_sentences(&self, text: &str) -> Result<Vec<String>> {
        let Some(regex) = &self.sentence_split else { return Ok(Self::split_default(text)) };
        let mut parts = Vec::new();
        let mut last = 0;
        for captures in regex.captures_iter(text) {
            let captures = captures.map_err(|e| Error::InvalidInput(e.to_string()))?;
            let Some(whole) = captures.get(0) else { continue };
            parts.push(text[last..whole.start()].to_owned());
            for group in captures.iter().skip(1) {
                parts.push(group.map(|g| g.as_str().to_owned()).unwrap_or_default());
            }
            last = whole.end();
        }
        parts.push(text[last..].to_owned());
        Ok(parts)
    }

    /// Splits text into semantically coherent chunks.
    pub async fn split_text(&self, text: &str) -> Result<Vec<String>> {
        let sentences = self.split_sentences(text)?;
        if sentences.len() == 1
            || (self.threshold_type == BreakpointThresholdType::Gradient && sentences.len() == 2)
        {
            return Ok(sentences);
        }
        let distances = self.sentence_distances(&sentences).await?;
        let (threshold, breakpoints) = match self.number_of_chunks {
            Some(n) => (self.threshold_from_clusters(&distances, n), distances.clone()),
            None => self.breakpoint_threshold(&distances)?,
        };

        let mut chunks = Vec::new();
        let mut start = 0;
        for (index, _) in breakpoints.iter().enumerate().filter(|(_, x)| **x > threshold) {
            let combined = sentences[start..=index].join(" ");
            if self.min_chunk_size.is_some_and(|min| combined.chars().count() < min) {
                continue;
            }
            chunks.push(combined);
            start = index + 1;
        }
        if start < sentences.len() {
            chunks.push(sentences[start..].join(" "));
        }
        Ok(chunks)
    }

    /// Splits each text and wraps the chunks in documents with a copy of the
    /// matching metadata.
    pub async fn create_documents(
        &self,
        texts: &[String],
        metadatas: Option<&[Map<String, Value>]>,
    ) -> Result<Vec<Document>> {
        let mut documents = Vec::new();
        for (i, text) in texts.iter().enumerate() {
            let mut start_index = 0;
            for chunk in self.split_text(text).await? {
                let mut metadata = metadatas.and_then(|m| m.get(i)).cloned().unwrap_or_default();
                if self.add_start_index {
                    metadata.insert("start_index".into(), start_index.into());
                }
                start_index += chunk.chars().count();
                let mut document = Document::new(chunk);
                document.metadata = metadata;
                documents.push(document);
            }
        }
        Ok(documents)
    }

    /// Splits documents, copying each one's metadata to its chunks.
    pub async fn split_documents(&self, documents: &[Document]) -> Result<Vec<Document>> {
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let metadatas: Vec<Map<String, Value>> =
            documents.iter().map(|d| d.metadata.clone()).collect();
        self.create_documents(&texts, Some(&metadatas)).await
    }

    /// Embeds each sentence with its neighbours and returns the cosine distance
    /// between each group and the next.
    async fn sentence_distances(&self, sentences: &[String]) -> Result<Vec<f64>> {
        let combined = combine_sentences(sentences, self.buffer_size);
        let embeddings = self.embeddings.embed_documents(&combined).await?;
        if embeddings.len() != combined.len() {
            return Err(Error::Parse(format!(
                "expected {} embeddings, got {}",
                combined.len(),
                embeddings.len()
            )));
        }
        embeddings
            .windows(2)
            .map(|pair| cosine_similarity(&pair[0], &pair[1]).map(|s| 1.0 - s))
            .collect()
    }

    fn breakpoint_threshold(&self, distances: &[f64]) -> Result<(f64, Vec<f64>)> {
        let amount = self.threshold_amount;
        Ok(match self.threshold_type {
            BreakpointThresholdType::Percentile => {
                (percentile(distances, amount), distances.to_vec())
            }
            BreakpointThresholdType::StandardDeviation => {
                (mean(distances) + amount * std(distances), distances.to_vec())
            }
            BreakpointThresholdType::Interquartile => {
                let iqr = percentile(distances, 75.0) - percentile(distances, 25.0);
                (mean(distances) + amount * iqr, distances.to_vec())
            }
            BreakpointThresholdType::Gradient => {
                let gradient = gradient(distances)?;
                (percentile(&gradient, amount), gradient)
            }
        })
    }

    /// The percentile that yields about `number_of_chunks` chunks.
    fn threshold_from_clusters(&self, distances: &[f64], number_of_chunks: usize) -> f64 {
        let (x1, y1) = (distances.len() as f64, 0.0);
        let (x2, y2) = (1.0, 100.0);
        let x = (number_of_chunks as f64).min(x1).max(x2);
        let y = if x2 == x1 { y2 } else { y1 + ((y2 - y1) / (x2 - x1)) * (x - x1) };
        percentile(distances, y.clamp(0.0, 100.0))
    }
}

/// Joins each sentence with up to `buffer_size` neighbours on each side.
fn combine_sentences(sentences: &[String], buffer_size: usize) -> Vec<String> {
    (0..sentences.len())
        .map(|i| {
            let mut combined = String::new();
            for sentence in &sentences[i.saturating_sub(buffer_size)..i] {
                combined.push_str(sentence);
                combined.push(' ');
            }
            combined.push_str(&sentences[i]);
            let end = (i + 1 + buffer_size).min(sentences.len());
            for sentence in &sentences[(i + 1).min(end)..end] {
                combined.push(' ');
                combined.push_str(sentence);
            }
            combined
        })
        .collect()
}

/// Cosine similarity, with `0` where it is undefined (a zero vector).
fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(Error::InvalidInput(format!(
            "Number of columns in X and Y must be the same. X has shape (1, {}) and Y has \
             shape (1, {})",
            a.len(),
            b.len()
        )));
    }
    let a: Vec<f64> = a.iter().map(|&v| f64::from(v)).collect();
    let b: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    let dot = pairwise_sum(&a.iter().zip(&b).map(|(x, y)| x * y).collect::<Vec<_>>());
    let norm_a = pairwise_sum(&a.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt();
    let norm_b = pairwise_sum(&b.iter().map(|x| x * x).collect::<Vec<_>>()).sqrt();
    let similarity = dot / (norm_a * norm_b);
    Ok(if similarity.is_finite() { similarity } else { 0.0 })
}

/// NumPy's pairwise summation for `float64` (`pairwise_sum_DOUBLE`).
fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().fold(0.0, |acc, v| acc + v);
    }
    if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, slot) in r.iter_mut().enumerate() {
                *slot += values[i + j];
            }
            i += 8;
        }
        let mut sum = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for value in &values[i..] {
            sum += value;
        }
        return sum;
    }
    let mut half = n / 2;
    half -= half % 8;
    pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
}

/// `np.mean`.
fn mean(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

/// `np.std` with `ddof=0`.
fn std(values: &[f64]) -> f64 {
    let mean = mean(values);
    let squares: Vec<f64> = values.iter().map(|v| (v - mean) * (v - mean)).collect();
    (pairwise_sum(&squares) / values.len() as f64).sqrt()
}

/// `np.percentile` with the default linear method.
fn percentile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    if sorted.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    let virtual_index = (n - 1) as f64 * (q / 100.0);
    let (previous, next) = if virtual_index >= (n - 1) as f64 {
        (n - 1, n - 1)
    } else if virtual_index < 0.0 {
        (0, 0)
    } else {
        let floor = virtual_index.floor();
        (floor as usize, floor as usize + 1)
    };
    let gamma = virtual_index - virtual_index.floor();
    lerp(sorted[previous], sorted[next], gamma)
}

/// NumPy's `_lerp`, which interpolates from the nearer end for accuracy.
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let diff = b - a;
    if t >= 0.5 { b - diff * (1.0 - t) } else { a + diff * t }
}

/// `np.gradient(values, range(len(values)))`: central differences inside,
/// one-sided differences at the ends.
fn gradient(values: &[f64]) -> Result<Vec<f64>> {
    let n = values.len();
    if n < 2 {
        return Err(Error::InvalidInput(
            "Shape of array too small to calculate a numerical gradient, at least (edge_order \
             + 1) elements are required."
                .into(),
        ));
    }
    let mut out = Vec::with_capacity(n);
    out.push((values[1] - values[0]) / 1.0);
    for i in 1..n - 1 {
        out.push((values[i + 1] - values[i - 1]) / 2.0);
    }
    out.push((values[n - 1] - values[n - 2]) / 1.0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp, clippy::unwrap_used)]

    use super::*;

    #[test]
    fn percentile_matches_numpy() {
        let values = [0.1, 0.5, 0.2, 0.9, 0.3];
        assert_eq!(percentile(&values, 50.0), 0.3);
        // np.percentile([0.1, 0.5, 0.2, 0.9, 0.3], 95) == 0.82
        assert!((percentile(&values, 95.0) - 0.82).abs() < 1e-15);
        assert_eq!(percentile(&values, 100.0), 0.9);
        assert_eq!(percentile(&values, 0.0), 0.1);
        assert_eq!(percentile(&[1.0, 2.0], 25.0), 1.25);
        assert_eq!(percentile(&[1.0, 2.0], 75.0), 1.75);
    }

    #[test]
    fn std_and_mean_match_numpy() {
        let values = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(mean(&values), 2.5);
        assert_eq!(std(&values), 1.118_033_988_749_895);
        let long: Vec<f64> = (0..300).map(|i| f64::from(i) * 0.1).collect();
        assert!((mean(&long) - 14.95).abs() < 1e-12);
    }

    #[test]
    fn gradient_matches_numpy() {
        assert_eq!(gradient(&[1.0, 2.0, 4.0, 7.0]).unwrap(), [1.0, 1.5, 2.5, 3.0]);
        assert_eq!(gradient(&[1.0, 3.0]).unwrap(), [2.0, 2.0]);
        assert!(gradient(&[1.0]).is_err());
    }

    #[test]
    fn combines_neighbours() {
        let s: Vec<String> = ["a", "b", "c"].iter().map(|s| (*s).to_owned()).collect();
        assert_eq!(combine_sentences(&s, 1), ["a b", "a b c", "b c"]);
        assert_eq!(combine_sentences(&s, 0), ["a", "b", "c"]);
        assert_eq!(combine_sentences(&s, 5), ["a b c", "a b c", "a b c"]);
    }

    #[test]
    fn cosine_of_zero_vector_is_zero() {
        assert_eq!(cosine_similarity(&[0.0, 0.0], &[1.0, 0.0]).unwrap(), 0.0);
        assert_eq!(cosine_similarity(&[1.0, 0.0], &[1.0, 0.0]).unwrap(), 1.0);
        assert!(cosine_similarity(&[1.0], &[1.0, 0.0]).is_err());
    }
}
