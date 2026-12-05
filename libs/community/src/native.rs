//! Shared code of the integrations with their own small clients on
//! `langchain-http`, for providers whose APIs are not OpenAI's.

// Each helper is compiled only for the integrations that use it.
#![cfg_attr(
    not(all(feature = "huggingface", feature = "ibm", feature = "jina", feature = "voyageai")),
    allow(unused_imports, dead_code)
)]

use std::future::Future;

use futures::{StreamExt, TryStreamExt, stream};
use langchain_core::documents::RerankResult;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;

const MAX_CONCURRENCY: usize = 4;

/// A client that sends `api_key` as a bearer token.
pub(crate) fn client(
    provider: &'static str,
    api_key: &SecretString,
    config: HttpConfig,
) -> Result<HttpClient> {
    HttpClient::new(provider, config)?.with_secret("authorization", "Bearer ", api_key)
}

#[cfg(any(feature = "huggingface", feature = "ibm", feature = "jina", feature = "voyageai"))]
/// Embeds `texts` in batches of `size`, a few at a time, keeping their order.
pub(crate) async fn in_batches<'a, F, Fut>(
    texts: &'a [String],
    size: usize,
    embed: F,
) -> Result<Vec<Vec<f32>>>
where
    F: Fn(&'a [String]) -> Fut,
    Fut: Future<Output = Result<Vec<Vec<f32>>>>,
{
    let batches: Vec<_> = texts.chunks(size.max(1)).map(embed).collect();
    let vectors: Vec<_> = stream::iter(batches).buffered(MAX_CONCURRENCY).try_collect().await?;
    Ok(vectors.into_iter().flatten().collect())
}

/// An embeddings reply, `{"data": [{"index": 0, "embedding": [...]}]}`.
#[cfg(any(feature = "jina", feature = "voyageai"))]
#[derive(Deserialize)]
pub(crate) struct EmbeddingList {
    data: Vec<EmbeddingItem>,
}

#[cfg(any(feature = "jina", feature = "voyageai"))]
#[derive(Deserialize)]
struct EmbeddingItem {
    index: usize,
    embedding: Vec<f32>,
}

#[cfg(any(feature = "jina", feature = "voyageai"))]
impl EmbeddingList {
    /// The vectors in input order; `count` is the number of inputs sent.
    pub(crate) fn into_vectors(mut self, count: usize) -> Result<Vec<Vec<f32>>> {
        self.data.sort_by_key(|item| item.index);
        if !self.data.iter().map(|item| item.index).eq(0..count) {
            return Err(Error::Parse("the response does not cover every input".into()));
        }
        Ok(self.data.into_iter().map(|item| item.embedding).collect())
    }
}

/// One entry of a rerank reply.
#[cfg(any(feature = "jina", feature = "voyageai"))]
#[derive(Deserialize)]
pub(crate) struct Ranked {
    index: usize,
    relevance_score: f64,
}

#[cfg(any(feature = "jina", feature = "voyageai"))]
impl From<Ranked> for RerankResult {
    fn from(ranked: Ranked) -> Self {
        Self { index: ranked.index, relevance_score: ranked.relevance_score }
    }
}
