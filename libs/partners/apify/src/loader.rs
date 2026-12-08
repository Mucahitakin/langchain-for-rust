//! Loading the items of an Apify dataset as documents.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use langchain_core::document_loaders::collect;
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_http::HttpConfig;
use serde_json::Value;

use crate::client::{ApifyClient, resource_id};
use crate::{API_URL, token_from_env};

/// Turns one dataset item (a JSON object, as the API returns it with
/// `clean=true`) into a document, like Python's `dataset_mapping_function`.
pub type DatasetMappingFunction = Arc<dyn Fn(&Value) -> Result<Document> + Send + Sync>;

/// Items read per request.
const DEFAULT_PAGE_SIZE: u64 = 1000;

/// Loads the items of an Apify dataset as documents, like Python's
/// `ApifyDatasetLoader`.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_apify::ApifyDatasetLoader;
/// use langchain_core::{BaseLoader, Document};
///
/// let loader = ApifyDatasetLoader::from_env("YOUR-DATASET-ID", |item| {
///     let text = item.get("text").and_then(|t| t.as_str()).unwrap_or_default();
///     let mut document = Document::new(text);
///     if let Some(url) = item.get("url") {
///         document.metadata.insert("source".into(), url.clone());
///     }
///     Ok(document)
/// })?;
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct ApifyDatasetLoader {
    client: ApifyClient,
    dataset_id: String,
    mapping: DatasetMappingFunction,
    page_size: u64,
    max_documents: Option<usize>,
}

impl fmt::Debug for ApifyDatasetLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApifyDatasetLoader")
            .field("dataset_id", &self.dataset_id)
            .field("page_size", &self.page_size)
            .field("max_documents", &self.max_documents)
            .finish_non_exhaustive()
    }
}

impl ApifyDatasetLoader {
    /// A loader of the dataset `dataset_id` with this token.
    pub fn new(
        dataset_id: impl Into<String>,
        mapping: impl Fn(&Value) -> Result<Document> + Send + Sync + 'static,
        token: &SecretString,
    ) -> Result<Self> {
        Self::with_config(dataset_id, mapping, token, HttpConfig::new(API_URL))
    }

    /// Reads the token from `APIFY_TOKEN` (or `APIFY_API_TOKEN`).
    pub fn from_env(
        dataset_id: impl Into<String>,
        mapping: impl Fn(&Value) -> Result<Document> + Send + Sync + 'static,
    ) -> Result<Self> {
        Self::new(dataset_id, mapping, &token_from_env()?)
    }

    /// Uses another endpoint or limits, for example a test server.
    pub fn with_config(
        dataset_id: impl Into<String>,
        mapping: impl Fn(&Value) -> Result<Document> + Send + Sync + 'static,
        token: &SecretString,
        config: HttpConfig,
    ) -> Result<Self> {
        let client = ApifyClient::new(token, config)?;
        Self::from_client(client, dataset_id.into(), Arc::new(mapping))
    }

    pub(crate) fn from_client(
        client: ApifyClient,
        dataset_id: String,
        mapping: DatasetMappingFunction,
    ) -> Result<Self> {
        resource_id("dataset", &dataset_id)?;
        Ok(Self { client, dataset_id, mapping, page_size: DEFAULT_PAGE_SIZE, max_documents: None })
    }

    /// The id of the dataset.
    pub fn dataset_id(&self) -> &str {
        &self.dataset_id
    }

    /// Items read per request (1000 by default, at least 1).
    #[must_use]
    pub fn with_page_size(mut self, page_size: u64) -> Self {
        self.page_size = page_size.max(1);
        self
    }

    /// Stops after `max` documents; unbounded by default, as in Python.
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = Some(max);
        self
    }
}

#[async_trait]
impl BaseLoader for ApifyDatasetLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        collect(self.lazy_load()).await
    }

    /// Reads the dataset page by page, mapping each item as it arrives.
    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let page_size = self.page_size;
        let pages = stream::try_unfold(Some(0u64), move |offset| async move {
            let Some(offset) = offset else { return Ok(None) };
            let (items, total) =
                self.client.dataset_page(&self.dataset_id, offset, page_size).await?;
            if items.is_empty() {
                return Ok(None);
            }
            let next = offset.saturating_add(page_size);
            let more = match total {
                Some(total) => next < total,
                None => items.len() as u64 >= page_size,
            };
            Ok::<_, Error>(Some((items, more.then_some(next))))
        });
        let documents = pages
            .map_ok(|items| stream::iter(items.into_iter().map(Ok)))
            .try_flatten()
            .and_then(move |item| futures::future::ready((self.mapping)(&item)));
        match self.max_documents {
            Some(max) => documents.take(max).boxed(),
            None => documents.boxed(),
        }
    }
}
