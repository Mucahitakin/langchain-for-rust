//! Hugging Face embeddings, from the `feature-extraction` task of the
//! `hf-inference` provider:
//! `POST https://router.huggingface.co/hf-inference/models/{model}/pipeline/feature-extraction`
//! with the token from `HF_TOKEN` (or `HUGGINGFACEHUB_API_TOKEN`,
//! `HUGGINGFACEHUB_API_KEY`).
//!
//! The body is `{"inputs": [...]}` and the reply one vector per input. Use a
//! sentence-embedding model (`BAAI/bge-base-en-v1.5`, the default of
//! LangChain.js, or `sentence-transformers/all-MiniLM-L6-v2`): models that
//! return a vector per token are rejected. A dedicated Inference Endpoint
//! that runs the same task works with
//! [`HuggingFaceInferenceEmbeddings::for_endpoint`].

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Serialize;

use crate::chat_models::huggingface::token_from_env;
use crate::native::{client, in_batches};

const PROVIDER: &str = "huggingface";
const BASE_URL: &str = "https://router.huggingface.co/hf-inference/models";
/// The model LangChain.js uses when none is named.
pub const DEFAULT_MODEL: &str = "BAAI/bge-base-en-v1.5";
const DEFAULT_BATCH_SIZE: usize = 32;
const MAX_MODEL_CHARS: usize = 256;

/// Hugging Face `feature-extraction` embeddings. Texts are sent 32 per
/// request by default, a few requests at a time.
#[derive(Clone)]
pub struct HuggingFaceInferenceEmbeddings {
    http: HttpClient,
    model: String,
    /// Path after the base URL; empty for a dedicated endpoint.
    path: String,
    normalize: Option<bool>,
    truncate: Option<bool>,
    prompt_name: Option<String>,
    batch_size: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    inputs: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    normalize: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    truncate: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_name: Option<&'a str>,
}

/// A Hub repository id, `name` or `owner/name`, which becomes part of the
/// URL path.
fn repo_id(model: &str) -> Result<String> {
    let model = model.trim();
    let part_ok = |part: &str| {
        !part.is_empty()
            && !part.starts_with('.')
            && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
    };
    let valid = model.len() <= MAX_MODEL_CHARS
        && !model.contains("..")
        && model.split('/').count() <= 2
        && model.split('/').all(part_ok);
    if valid {
        Ok(model.to_owned())
    } else {
        Err(Error::Config(
            "the model must be a Hub id such as `owner/name` of ASCII letters, digits, `.`, `-` \
             and `_`"
                .into(),
        ))
    }
}

impl HuggingFaceInferenceEmbeddings {
    /// Creates embeddings with default settings.
    pub fn new(model: impl Into<String>, token: &SecretString) -> Result<Self> {
        Self::with_config(model, token, HttpConfig::new(BASE_URL))
    }

    /// Creates embeddings with the token from `HF_TOKEN`,
    /// `HUGGINGFACEHUB_API_TOKEN` or `HUGGINGFACEHUB_API_KEY`.
    pub fn from_env(model: impl Into<String>) -> Result<Self> {
        Self::new(model, &token_from_env()?)
    }

    /// Creates embeddings with custom limits, or another provider's route.
    /// `config.base_url` is the prefix before `/{model}/pipeline/feature-extraction`,
    /// `https://router.huggingface.co/hf-inference/models` by default.
    pub fn with_config(
        model: impl Into<String>,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let model = repo_id(&model.into())?;
        let path = format!("/{model}/pipeline/feature-extraction");
        Ok(Self::build(client(PROVIDER, token, config)?, model, path))
    }

    /// Creates embeddings for a dedicated Inference Endpoint that runs the
    /// `feature-extraction` task: requests go to `config.base_url` itself.
    pub fn for_endpoint(token: &SecretString, config: HttpConfig) -> Result<Self> {
        Ok(Self::build(client(PROVIDER, token, config)?, String::new(), String::new()))
    }

    fn build(http: HttpClient, model: String, path: String) -> Self {
        Self {
            http,
            model,
            path,
            normalize: None,
            truncate: None,
            prompt_name: None,
            batch_size: DEFAULT_BATCH_SIZE,
        }
    }

    /// Whether vectors are scaled to length 1 (`normalize`).
    #[must_use]
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = Some(normalize);
        self
    }

    /// Whether texts over the model's limit are cut (`truncate`) or rejected.
    #[must_use]
    pub fn with_truncate(mut self, truncate: bool) -> Self {
        self.truncate = Some(truncate);
        self
    }

    /// Uses one of the model's sentence-transformers prompts, such as
    /// `query` (`prompt_name`), for documents and queries alike.
    #[must_use]
    pub fn with_prompt_name(mut self, prompt_name: impl Into<String>) -> Self {
        self.prompt_name = Some(prompt_name.into());
        self
    }

    /// Sends at most this many texts per request.
    #[must_use]
    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size.max(1);
        self
    }

    /// The model id; empty for a dedicated endpoint.
    pub fn model_name(&self) -> &str {
        &self.model
    }

    async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>> {
        let body = WireRequest {
            inputs,
            normalize: self.normalize,
            truncate: self.truncate,
            prompt_name: self.prompt_name.as_deref(),
        };
        let vectors: Vec<Vec<f32>> =
            self.http.post_json(&self.path, &body).await.map_err(|e| match e {
                Error::Parse(_) => Error::Parse(
                    "expected one vector per input; the model may return token embeddings, so \
                     use a sentence-embedding model"
                        .into(),
                ),
                other => other,
            })?;
        if vectors.len() != inputs.len() {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(vectors)
    }
}

#[async_trait]
impl Embeddings for HuggingFaceInferenceEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        in_batches(texts, self.batch_size, |batch| self.embed(batch)).await
    }

    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed(&[text.to_owned()])
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn model_ids_cannot_change_the_path() {
        assert!(repo_id("BAAI/bge-base-en-v1.5").is_ok());
        assert!(repo_id("gpt2").is_ok());
        for bad in ["", "a/b/c", "../x", "a/..", "/a", "a/", "a?x=1", "a#b", "a b", ".a/b"] {
            assert!(repo_id(bad).is_err(), "{bad}");
        }
    }
}
