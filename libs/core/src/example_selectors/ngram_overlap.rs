//! Python's `NGramOverlapExampleSelector` (from `langchain_community`).

use std::collections::HashMap;
use std::sync::{Mutex, PoisonError};

use super::{BaseExampleSelector, Example};
use crate::prompts::PromptTemplate;
use crate::{Error, Result};

/// Counts of the `n`-grams of `words`.
fn ngram_counts<'s, 'a>(words: &'s [&'a str], n: usize) -> HashMap<&'s [&'a str], usize> {
    let mut counts = HashMap::new();
    if words.len() >= n {
        for gram in words.windows(n) {
            *counts.entry(gram).or_insert(0) += 1;
        }
    }
    counts
}

/// NLTK's `modified_precision` as `(numerator, denominator)`.
fn modified_precision(reference: &[&str], hypothesis: &[&str], n: usize) -> (usize, usize) {
    let counts = ngram_counts(hypothesis, n);
    let reference_counts = ngram_counts(reference, n);
    let clipped: usize = counts
        .iter()
        .map(|(gram, count)| (*count).min(reference_counts.get(gram).copied().unwrap_or(0)))
        .sum();
    let total: usize = counts.values().sum();
    (clipped, total.max(1))
}

/// The BLEU score of `source` against `example`, as LangChain computes it:
/// NLTK's `sentence_bleu` with smoothing method 1 and `auto_reweigh=True`,
/// words split on whitespace. Python's `ngram_overlap_score`, which scores
/// the first source text against the examples.
pub fn ngram_overlap_score(source: &str, example: &str) -> f64 {
    let hypothesis: Vec<&str> = source.split_whitespace().collect();
    let reference: Vec<&str> = example.split_whitespace().collect();
    let precisions: Vec<(usize, usize)> =
        (1..=4).map(|n| modified_precision(&reference, &hypothesis, n)).collect();
    if precisions[0].0 == 0 {
        return 0.0;
    }
    let (hyp_len, ref_len) = (hypothesis.len() as f64, reference.len() as f64);
    let brevity_penalty = if hyp_len > ref_len {
        1.0
    } else if hypothesis.is_empty() {
        0.0
    } else {
        (1.0 - ref_len / hyp_len).exp()
    };
    let weights: Vec<f64> =
        if hypothesis.len() < 4 { vec![1.0 / hyp_len; hypothesis.len()] } else { vec![0.25; 4] };
    let log_sum: f64 = weights
        .iter()
        .zip(&precisions)
        .map(|(weight, &(numerator, denominator))| {
            let precision = if numerator == 0 {
                0.1 / denominator as f64
            } else {
                numerator as f64 / denominator as f64
            };
            weight * precision.ln()
        })
        .sum();
    brevity_penalty * log_sum.exp()
}

/// The first index of the largest score, as `numpy.argmax`.
fn argmax(scores: &[f64]) -> Option<(usize, f64)> {
    scores.iter().copied().enumerate().fold(None, |best, (i, s)| match best {
        Some((_, top)) if top >= s => best,
        _ => Some((i, s)),
    })
}

/// Orders examples by n-gram overlap with the input and drops those at or
/// below a threshold. Python's `NGramOverlapExampleSelector`.
///
/// The input is the first input variable's value (in key order) and each
/// example is scored on its value for the prompt's first variable (in sorted
/// order, as Python's `input_variables`). The threshold is -1.0 by default,
/// which keeps every example; 0.0 drops those with no overlap; above 1.0
/// drops all.
pub struct NGramOverlapExampleSelector {
    examples: Mutex<Vec<Example>>,
    example_prompt: PromptTemplate,
    threshold: f64,
}

impl std::fmt::Debug for NGramOverlapExampleSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NGramOverlapExampleSelector")
            .field("example_prompt", &self.example_prompt)
            .field("threshold", &self.threshold)
            .finish_non_exhaustive()
    }
}

impl NGramOverlapExampleSelector {
    /// Creates a selector with threshold -1.0.
    pub fn new(examples: Vec<Example>, example_prompt: PromptTemplate) -> Self {
        Self { examples: Mutex::new(examples), example_prompt, threshold: -1.0 }
    }

    /// Sets the threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }
}

impl BaseExampleSelector for NGramOverlapExampleSelector {
    fn add_example(&self, example: Example) -> Result<Option<String>> {
        self.examples.lock().unwrap_or_else(PoisonError::into_inner).push(example);
        Ok(None)
    }

    fn select_examples(&self, input_variables: &Example) -> Result<Vec<Example>> {
        let source = input_variables
            .values()
            .next()
            .ok_or_else(|| Error::InvalidInput("list index out of range".into()))?;
        let key = self
            .example_prompt
            .input_variables()
            .into_iter()
            .next()
            .ok_or_else(|| Error::InvalidInput("list index out of range".into()))?;
        let examples = self.examples.lock().unwrap_or_else(PoisonError::into_inner);
        let mut scores = examples
            .iter()
            .map(|example| {
                example
                    .get(&key)
                    .map(|text| ngram_overlap_score(source, text))
                    .ok_or_else(|| Error::InvalidInput(format!("'{key}'")))
            })
            .collect::<Result<Vec<f64>>>()?;
        let mut selected = Vec::new();
        while let Some((best, score)) = argmax(&scores) {
            if score < self.threshold || (score - self.threshold).abs() < 1e-9 {
                break;
            }
            selected.push(examples[best].clone());
            scores[best] = self.threshold - 1.0;
        }
        Ok(selected)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scores_like_nltk() {
        assert!((ngram_overlap_score("the cat sat", "the cat sat") - 1.0).abs() < 1e-12);
        assert_eq!(ngram_overlap_score("dog", "the cat sat"), 0.0);
        // sentence_bleu([["the","cat","sat","on","the","mat"]], ["the","cat","sat"],
        //   smoothing_function=method1, auto_reweigh=True) == exp(1 - 6/3)
        let short = ngram_overlap_score("the cat sat", "the cat sat on the mat");
        assert!((short - (-1.0f64).exp()).abs() < 1e-12, "{short}");
    }
}
