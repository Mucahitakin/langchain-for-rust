//! Python's `SemanticSimilarityExampleSelector` and
//! `MaxMarginalRelevanceExampleSelector`.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::{BaseExampleSelector, Example};
use crate::documents::Document;
use crate::vectorstores::VectorStore;
use crate::{Error, Result};

const NEEDS_ASYNC: &str =
    "this example selector searches a vector store; use aadd_example and aselect_examples";

/// The text embedded for an example: its values (or those of `input_keys`)
/// in key order, joined by spaces. Python's `_example_to_text`.
fn example_to_text(example: &Example, input_keys: Option<&[String]>) -> Result<String> {
    let values: Vec<&str> = match input_keys {
        Some(keys) => {
            let mut keys: Vec<&String> = keys.iter().collect();
            keys.sort();
            keys.into_iter()
                .map(|key| {
                    example
                        .get(key)
                        .map(String::as_str)
                        .ok_or_else(|| Error::InvalidInput(format!("'{key}'")))
                })
                .collect::<Result<_>>()?
        }
        None => example.values().map(String::as_str).collect(),
    };
    Ok(values.join(" "))
}

/// Python's `_documents_to_examples`.
fn documents_to_examples(
    documents: Vec<Document>,
    example_keys: Option<&[String]>,
) -> Result<Vec<Example>> {
    documents
        .into_iter()
        .map(|document| {
            let example: Example = document
                .metadata
                .into_iter()
                .map(|(key, value)| {
                    let text = match value {
                        Value::String(text) => text,
                        other => other.to_string(),
                    };
                    (key, text)
                })
                .collect();
            match example_keys {
                None => Ok(example),
                Some(keys) => keys
                    .iter()
                    .map(|key| {
                        example
                            .get(key)
                            .map(|value| (key.clone(), value.clone()))
                            .ok_or_else(|| Error::InvalidInput(format!("'{key}'")))
                    })
                    .collect(),
            }
        })
        .collect()
}

/// Stores examples in a vector store and picks those most similar to the
/// input. Python's `SemanticSimilarityExampleSelector`.
///
/// Each example is embedded as its values joined in key order (only
/// `input_keys` when set) and kept whole in the document's metadata. Python's
/// `vectorstore_kwargs` (such as a filter) are not supported.
#[derive(Clone)]
pub struct SemanticSimilarityExampleSelector {
    vectorstore: Arc<dyn VectorStore>,
    k: usize,
    example_keys: Option<Vec<String>>,
    input_keys: Option<Vec<String>>,
}

impl std::fmt::Debug for SemanticSimilarityExampleSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SemanticSimilarityExampleSelector")
            .field("k", &self.k)
            .field("example_keys", &self.example_keys)
            .field("input_keys", &self.input_keys)
            .finish_non_exhaustive()
    }
}

impl SemanticSimilarityExampleSelector {
    /// Uses examples already in `vectorstore`; picks 4 by default.
    pub fn new(vectorstore: Arc<dyn VectorStore>) -> Self {
        Self { vectorstore, k: 4, example_keys: None, input_keys: None }
    }

    /// Adds `examples` to `vectorstore` and selects from it. Python's
    /// `from_examples`, which builds the store itself.
    pub async fn from_examples(
        examples: Vec<Example>,
        vectorstore: Arc<dyn VectorStore>,
        k: usize,
        input_keys: Option<Vec<String>>,
    ) -> Result<Self> {
        let selector = Self { k, input_keys, ..Self::new(vectorstore) };
        selector.add_all(examples).await?;
        Ok(selector)
    }

    /// How many examples to pick.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    /// Embeds only these keys of examples and inputs.
    #[must_use]
    pub fn with_input_keys<S: Into<String>>(mut self, keys: impl IntoIterator<Item = S>) -> Self {
        self.input_keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }

    /// Returns only these keys of each example.
    #[must_use]
    pub fn with_example_keys<S: Into<String>>(mut self, keys: impl IntoIterator<Item = S>) -> Self {
        self.example_keys = Some(keys.into_iter().map(Into::into).collect());
        self
    }

    async fn add_all(&self, examples: Vec<Example>) -> Result<Vec<String>> {
        let documents = examples
            .into_iter()
            .map(|example| {
                let text = example_to_text(&example, self.input_keys.as_deref())?;
                Ok(example
                    .into_iter()
                    .fold(Document::new(text), |doc, (key, value)| doc.with_metadata(key, value)))
            })
            .collect::<Result<Vec<_>>>()?;
        self.vectorstore.add_documents(documents).await
    }

    fn query(&self, input_variables: &Example) -> Result<String> {
        example_to_text(input_variables, self.input_keys.as_deref())
    }
}

#[async_trait]
impl BaseExampleSelector for SemanticSimilarityExampleSelector {
    fn add_example(&self, _example: Example) -> Result<Option<String>> {
        Err(Error::Config(NEEDS_ASYNC.into()))
    }

    fn select_examples(&self, _input_variables: &Example) -> Result<Vec<Example>> {
        Err(Error::Config(NEEDS_ASYNC.into()))
    }

    async fn aadd_example(&self, example: Example) -> Result<Option<String>> {
        Ok(self.add_all(vec![example]).await?.into_iter().next())
    }

    async fn aselect_examples(&self, input_variables: &Example) -> Result<Vec<Example>> {
        let hits =
            self.vectorstore.similarity_search(&self.query(input_variables)?, self.k, None).await?;
        documents_to_examples(
            hits.into_iter().map(|hit| hit.document).collect(),
            self.example_keys.as_deref(),
        )
    }
}

/// Like [`SemanticSimilarityExampleSelector`], but picks by maximal marginal
/// relevance among the `fetch_k` (20) most similar, for diverse examples.
/// Python's `MaxMarginalRelevanceExampleSelector`; lambda is 0.5, Python's
/// default.
#[derive(Debug, Clone)]
pub struct MaxMarginalRelevanceExampleSelector {
    inner: SemanticSimilarityExampleSelector,
    fetch_k: usize,
}

impl MaxMarginalRelevanceExampleSelector {
    /// Uses examples already in `vectorstore`; picks 4 of 20 by default.
    pub fn new(vectorstore: Arc<dyn VectorStore>) -> Self {
        Self { inner: SemanticSimilarityExampleSelector::new(vectorstore), fetch_k: 20 }
    }

    /// Python's `from_examples`.
    pub async fn from_examples(
        examples: Vec<Example>,
        vectorstore: Arc<dyn VectorStore>,
        k: usize,
        input_keys: Option<Vec<String>>,
        fetch_k: usize,
    ) -> Result<Self> {
        let inner =
            SemanticSimilarityExampleSelector::from_examples(examples, vectorstore, k, input_keys)
                .await?;
        Ok(Self { inner, fetch_k })
    }

    /// How many examples to pick.
    #[must_use]
    pub fn with_k(mut self, k: usize) -> Self {
        self.inner = self.inner.with_k(k);
        self
    }

    /// How many similar examples to choose from.
    #[must_use]
    pub fn with_fetch_k(mut self, fetch_k: usize) -> Self {
        self.fetch_k = fetch_k;
        self
    }

    /// Embeds only these keys of examples and inputs.
    #[must_use]
    pub fn with_input_keys<S: Into<String>>(mut self, keys: impl IntoIterator<Item = S>) -> Self {
        self.inner = self.inner.with_input_keys(keys);
        self
    }

    /// Returns only these keys of each example.
    #[must_use]
    pub fn with_example_keys<S: Into<String>>(mut self, keys: impl IntoIterator<Item = S>) -> Self {
        self.inner = self.inner.with_example_keys(keys);
        self
    }
}

#[async_trait]
impl BaseExampleSelector for MaxMarginalRelevanceExampleSelector {
    fn add_example(&self, _example: Example) -> Result<Option<String>> {
        Err(Error::Config(NEEDS_ASYNC.into()))
    }

    fn select_examples(&self, _input_variables: &Example) -> Result<Vec<Example>> {
        Err(Error::Config(NEEDS_ASYNC.into()))
    }

    async fn aadd_example(&self, example: Example) -> Result<Option<String>> {
        self.inner.aadd_example(example).await
    }

    async fn aselect_examples(&self, input_variables: &Example) -> Result<Vec<Example>> {
        let query = self.inner.query(input_variables)?;
        let hits = self
            .inner
            .vectorstore
            .max_marginal_relevance_search(&query, self.inner.k, self.fetch_k, 0.5, None)
            .await?;
        documents_to_examples(
            hits.into_iter().map(|hit| hit.document).collect(),
            self.inner.example_keys.as_deref(),
        )
    }
}
