//! Choosing few-shot examples for a prompt. Python's
//! `langchain_core.example_selectors`, plus the n-gram overlap selector of
//! `langchain_community`.

mod length_based;
mod ngram_overlap;
mod semantic_similarity;

use std::collections::BTreeMap;

use async_trait::async_trait;

pub use length_based::LengthBasedExampleSelector;
pub use ngram_overlap::{NGramOverlapExampleSelector, ngram_overlap_score};
pub use semantic_similarity::{
    MaxMarginalRelevanceExampleSelector, SemanticSimilarityExampleSelector,
};

use crate::Result;

/// One example: variable names and their values. Python uses a `dict`; keys
/// are kept sorted here.
pub type Example = BTreeMap<String, String>;

/// Chooses examples for a prompt. Python's `BaseExampleSelector`.
///
/// The synchronous methods are Python's `add_example` and
/// `select_examples`; the `a`-prefixed ones its async variants, which by
/// default call the synchronous ones. Selectors that need I/O, such as those
/// backed by a vector store, implement only the async methods and fail in the
/// synchronous ones.
#[async_trait]
pub trait BaseExampleSelector: Send + Sync {
    /// Adds an example; returns an identifier when the store assigns one.
    fn add_example(&self, example: Example) -> Result<Option<String>>;

    /// Chooses examples for these input variables.
    fn select_examples(&self, input_variables: &Example) -> Result<Vec<Example>>;

    /// Async [`add_example`](Self::add_example).
    async fn aadd_example(&self, example: Example) -> Result<Option<String>> {
        self.add_example(example)
    }

    /// Async [`select_examples`](Self::select_examples).
    async fn aselect_examples(&self, input_variables: &Example) -> Result<Vec<Example>> {
        self.select_examples(input_variables)
    }
}
