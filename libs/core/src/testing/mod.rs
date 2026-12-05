//! Deterministic stand-ins for models, for tests and offline examples.

use std::collections::VecDeque;
use std::sync::{Mutex, PoisonError};

use async_trait::async_trait;

use crate::language_models::{ChatModel, ChatRequest};
use crate::messages::AiMessage;
use crate::{Embeddings, Error, Result};

/// A chat model that returns scripted replies and records requests.
#[derive(Default)]
pub struct FakeChatModel {
    replies: Mutex<VecDeque<Result<AiMessage>>>,
    requests: Mutex<Vec<ChatRequest>>,
}

impl FakeChatModel {
    /// Creates a model that gives these replies in order, then fails.
    pub fn new(replies: impl IntoIterator<Item = Result<AiMessage>>) -> Self {
        Self { replies: Mutex::new(replies.into_iter().collect()), requests: Mutex::default() }
    }

    /// Requests received so far.
    pub fn requests(&self) -> Vec<ChatRequest> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }
}

#[async_trait]
impl ChatModel for FakeChatModel {
    fn provider(&self) -> &str {
        "fake"
    }

    fn model_name(&self) -> &str {
        "fake"
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.requests.lock().unwrap_or_else(PoisonError::into_inner).push(request.clone());
        self.replies
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
            .unwrap_or_else(|| Err(Error::Config("the fake model has no replies left".into())))
    }
}

/// Bag-of-words embeddings by feature hashing. Texts sharing words are close;
/// meaning is not captured, so do not use it for real search.
#[derive(Debug, Clone, Copy)]
pub struct HashEmbeddings {
    dimension: usize,
}

impl HashEmbeddings {
    /// Creates embeddings of at least one dimension.
    pub fn new(dimension: usize) -> Self {
        Self { dimension: dimension.max(1) }
    }

    fn embed(&self, text: &str) -> Vec<f32> {
        let mut vector = vec![0.0; self.dimension];
        for word in text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            // FNV-1a: stable across platforms and releases, unlike std's hasher.
            let hash = word.to_lowercase().bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
                (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
            });
            vector[(hash % self.dimension as u64) as usize] += 1.0;
        }
        vector
    }
}

#[async_trait]
impl Embeddings for HashEmbeddings {
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Ok(texts.iter().map(|t| self.embed(t)).collect())
    }
}
