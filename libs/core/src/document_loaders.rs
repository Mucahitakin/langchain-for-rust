//! The interface of document loaders that do IO, such as web pages, cloud
//! buckets or SaaS APIs.
//!
//! Loaders of local files live in `langchain-document-loaders`, which are
//! synchronous; its `AsyncLoader` adapts them to [`BaseLoader`].

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};

use crate::{Document, Result};

/// Produces [`Document`]s from some source.
///
/// Implement [`load`](Self::load); loaders that can produce documents one at a
/// time, such as paginated APIs, also override [`lazy_load`](Self::lazy_load)
/// so callers need not hold them all in memory.
#[async_trait]
pub trait BaseLoader: Send + Sync {
    /// Loads every document.
    async fn load(&self) -> Result<Vec<Document>>;

    /// Loads documents one at a time. The default calls [`load`](Self::load).
    /// After the first error the stream ends.
    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::once(self.load())
            .map_ok(|documents| stream::iter(documents.into_iter().map(Ok)))
            .try_flatten()
            .boxed()
    }
}

#[async_trait]
impl<L: BaseLoader + ?Sized> BaseLoader for Box<L> {
    async fn load(&self) -> Result<Vec<Document>> {
        (**self).load().await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        (**self).lazy_load()
    }
}

#[async_trait]
impl<L: BaseLoader + ?Sized> BaseLoader for std::sync::Arc<L> {
    async fn load(&self) -> Result<Vec<Document>> {
        (**self).load().await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        (**self).lazy_load()
    }
}

/// Collects a [`BaseLoader::lazy_load`] stream, stopping at the first error;
/// for loaders that implement `load` on top of `lazy_load`.
pub async fn collect(stream: BoxStream<'_, Result<Document>>) -> Result<Vec<Document>> {
    stream.try_collect().await
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::Error;

    struct Two;

    #[async_trait]
    impl BaseLoader for Two {
        async fn load(&self) -> Result<Vec<Document>> {
            Ok(vec![Document::new("a"), Document::new("b")])
        }
    }

    struct Failing;

    #[async_trait]
    impl BaseLoader for Failing {
        async fn load(&self) -> Result<Vec<Document>> {
            Err(Error::InvalidInput("nope".into()))
        }
    }

    #[tokio::test]
    async fn lazy_load_defaults_to_load() {
        let docs = collect(Two.lazy_load()).await.unwrap();
        let texts: Vec<_> = docs.iter().map(|d| d.page_content.as_str()).collect();
        assert_eq!(texts, ["a", "b"]);
        let boxed: Box<dyn BaseLoader> = Box::new(Two);
        assert_eq!(boxed.load().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn lazy_load_reports_the_error() {
        let items: Vec<_> = Failing.lazy_load().collect().await;
        assert_eq!(items.len(), 1);
        assert!(items[0].is_err());
    }
}
