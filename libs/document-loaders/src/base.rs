//! The loader trait.

use langchain_core::Document;

use crate::{Error, Result};

/// A lazily evaluated sequence of documents.
pub type DocumentIter<'a> = Box<dyn Iterator<Item = Result<Document>> + Send + 'a>;

/// Produces [`Document`]s from some input.
pub trait DocumentLoader: Send + Sync {
    /// Loads every document.
    fn load(&self) -> Result<Vec<Document>>;

    /// Loads documents one at a time. Loaders that can stream (CSV, directories) override this
    /// to avoid holding every document in memory; the default calls [`load`](Self::load).
    /// After the first error the iterator ends.
    fn load_iter(&self) -> DocumentIter<'_> {
        match self.load() {
            Ok(documents) => Box::new(documents.into_iter().map(Ok)),
            Err(error) => Box::new(std::iter::once(Err(error))),
        }
    }
}

impl<L: DocumentLoader + ?Sized> DocumentLoader for Box<L> {
    fn load(&self) -> Result<Vec<Document>> {
        (**self).load()
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        (**self).load_iter()
    }
}

impl<L: DocumentLoader + ?Sized> DocumentLoader for std::sync::Arc<L> {
    fn load(&self) -> Result<Vec<Document>> {
        (**self).load()
    }

    fn load_iter(&self) -> DocumentIter<'_> {
        (**self).load_iter()
    }
}

/// Runs [`DocumentLoader::load`] on Tokio's blocking thread pool.
///
/// Must be called inside a Tokio runtime.
pub async fn load_async<L>(loader: L) -> Result<Vec<Document>>
where
    L: DocumentLoader + 'static,
{
    tokio::task::spawn_blocking(move || loader.load())
        .await
        .map_err(|error| Error::Task(error.to_string()))?
}

/// Collects an iterator into a vector, stopping at the first error.
pub(crate) fn collect(iter: DocumentIter<'_>) -> Result<Vec<Document>> {
    iter.collect()
}

/// Adapts a synchronous [`DocumentLoader`] to the async
/// [`BaseLoader`](langchain_core::BaseLoader) interface, running it on Tokio's
/// blocking thread pool.
pub struct AsyncLoader<L> {
    inner: std::sync::Arc<L>,
}

impl<L> AsyncLoader<L> {
    /// Wraps a loader.
    pub fn new(loader: L) -> Self {
        Self { inner: std::sync::Arc::new(loader) }
    }
}

impl<L> Clone for AsyncLoader<L> {
    fn clone(&self) -> Self {
        Self { inner: std::sync::Arc::clone(&self.inner) }
    }
}

impl<L> std::fmt::Debug for AsyncLoader<L> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncLoader").finish_non_exhaustive()
    }
}

#[async_trait::async_trait]
impl<L: DocumentLoader + 'static> langchain_core::BaseLoader for AsyncLoader<L> {
    async fn load(&self) -> langchain_core::Result<Vec<Document>> {
        let loader = std::sync::Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || loader.load())
            .await
            .map_err(|error| Error::Task(error.to_string()))?
            .map_err(Into::into)
    }
}
