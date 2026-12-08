//! Scripted text models for tests. Python's
//! `langchain_core.language_models.fake`.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;

use super::llms::{Generation, GenerationStream, Llm};
use crate::{Error, Result};

/// Returns its responses in order, starting over after the last. Python's
/// `FakeListLLM`.
#[derive(Debug, Default)]
pub struct FakeListLlm {
    responses: Vec<String>,
    sleep: Option<Duration>,
    state: Mutex<(usize, Vec<String>)>,
}

impl FakeListLlm {
    /// Creates a model with these responses.
    pub fn new<S: Into<String>>(responses: impl IntoIterator<Item = S>) -> Self {
        Self {
            responses: responses.into_iter().map(Into::into).collect(),
            sleep: None,
            state: Mutex::default(),
        }
    }

    /// Waits before each response. Python's `sleep`.
    #[must_use]
    pub fn with_sleep(mut self, sleep: Duration) -> Self {
        self.sleep = Some(sleep);
        self
    }

    /// The prompts received so far.
    pub fn prompts(&self) -> Vec<String> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).1.clone()
    }

    /// The index of the next response. Python's `i`.
    pub fn index(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).0
    }

    fn next_response(&self, prompt: &str) -> Result<String> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.1.push(prompt.to_owned());
        let response = self
            .responses
            .get(state.0)
            .cloned()
            .ok_or_else(|| Error::InvalidInput("list index out of range".into()))?;
        state.0 = if state.0 + 1 < self.responses.len() { state.0 + 1 } else { 0 };
        Ok(response)
    }
}

#[async_trait]
impl Llm for FakeListLlm {
    fn llm_type(&self) -> &str {
        "fake-list"
    }

    async fn call(&self, prompt: &str, _stop: Option<&[String]>) -> Result<String> {
        if let Some(sleep) = self.sleep {
            tokio::time::sleep(sleep).await;
        }
        self.next_response(prompt)
    }
}

/// Like [`FakeListLlm`], but streams each response one character at a time
/// and can fail at a chosen chunk. Python's `FakeStreamingListLLM`.
#[derive(Debug, Default)]
pub struct FakeStreamingListLlm {
    inner: FakeListLlm,
    error_on_chunk_number: Option<usize>,
}

impl FakeStreamingListLlm {
    /// Creates a model with these responses.
    pub fn new<S: Into<String>>(responses: impl IntoIterator<Item = S>) -> Self {
        Self { inner: FakeListLlm::new(responses), error_on_chunk_number: None }
    }

    /// Fails with an error instead of yielding this chunk (counting from 0).
    #[must_use]
    pub fn with_error_on_chunk_number(mut self, chunk: usize) -> Self {
        self.error_on_chunk_number = Some(chunk);
        self
    }

    /// Waits before each response and each chunk.
    #[must_use]
    pub fn with_sleep(mut self, sleep: Duration) -> Self {
        self.inner = self.inner.with_sleep(sleep);
        self
    }

    /// The prompts received so far.
    pub fn prompts(&self) -> Vec<String> {
        self.inner.prompts()
    }
}

#[async_trait]
impl Llm for FakeStreamingListLlm {
    fn llm_type(&self) -> &str {
        "fake-list"
    }

    async fn call(&self, prompt: &str, stop: Option<&[String]>) -> Result<String> {
        self.inner.call(prompt, stop).await
    }

    async fn stream_call(
        &self,
        prompt: &str,
        stop: Option<&[String]>,
    ) -> Result<Option<GenerationStream>> {
        let text = self.inner.call(prompt, stop).await?;
        let (fail_at, sleep) = (self.error_on_chunk_number, self.inner.sleep);
        let mut chunks: Vec<Result<Generation>> = Vec::new();
        for (index, c) in text.chars().enumerate() {
            if fail_at == Some(index) {
                chunks.push(Err(Error::InvalidInput("FakeListLLMError".into())));
                break;
            }
            chunks.push(Ok(Generation::new(c)));
        }
        let stream = stream::iter(chunks).then(move |chunk| async move {
            if let Some(sleep) = sleep {
                tokio::time::sleep(sleep).await;
            }
            chunk
        });
        Ok(Some(stream.boxed()))
    }
}
