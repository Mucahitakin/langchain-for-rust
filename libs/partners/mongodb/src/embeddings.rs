//! `AutoEmbeddings`: embeddings that MongoDB computes itself.

use async_trait::async_trait;
use langchain_core::{Embeddings, Error, Result};

/// langchain-mongodb's `AutoEmbeddings`: the vector search index embeds
/// the text with `model` (an `autoEmbed` field), so nothing is embedded on
/// the client. Give it to
/// [`MongoDBAtlasVectorSearch::with_auto_embeddings`](crate::MongoDBAtlasVectorSearch::with_auto_embeddings);
/// as plain [`Embeddings`] it refuses every call, as in Python.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoEmbeddings {
    model: String,
}

/// The message of Python's `NotImplementedError`.
const NOT_CLIENT_SIDE: &str =
    "With AutoEmbeddings, all embeddings and keys are handled in the vector search index.";

impl AutoEmbeddings {
    /// Embeddings by the server with this model, such as `voyage-3.5`.
    pub fn new(model: impl Into<String>) -> Self {
        Self { model: model.into() }
    }

    /// The model the index embeds with.
    pub fn model(&self) -> &str {
        &self.model
    }
}

#[async_trait]
impl Embeddings for AutoEmbeddings {
    async fn embed_documents(&self, _texts: &[String]) -> Result<Vec<Vec<f32>>> {
        Err(Error::InvalidInput(NOT_CLIENT_SIDE.into()))
    }

    async fn embed_query(&self, _text: &str) -> Result<Vec<f32>> {
        Err(Error::InvalidInput(NOT_CLIENT_SIDE.into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn refuses_to_embed_on_the_client() {
        let auto = AutoEmbeddings::new("voyage-3.5");
        assert_eq!(auto.model(), "voyage-3.5");
        assert!(auto.embed_query("q").await.is_err());
        assert!(auto.embed_documents(&["a".into()]).await.is_err());
    }
}
