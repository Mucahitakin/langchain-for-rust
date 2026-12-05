//! Text embeddings.

use async_trait::async_trait;

use crate::{Error, Result};

/// Turns text into vectors.
#[async_trait]
pub trait Embeddings: Send + Sync {
    /// Embeds many texts; the output has the same order and length.
    async fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Embeds a search query.
    async fn embed_query(&self, text: &str) -> Result<Vec<f32>> {
        self.embed_documents(&[text.to_owned()])
            .await?
            .pop()
            .ok_or_else(|| Error::Parse("embedding provider returned no vector".into()))
    }
}
