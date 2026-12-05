//! Google Cloud Storage objects, like the Google Cloud Storage loader of
//! LangChain, over the JSON API.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_document_loaders::Limits;
pub use langchain_google_vertexai::GoogleCredentials;
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use serde::Deserialize;

use super::common::{
    DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, ParseMode, concurrency, finish, flatten_documents,
    paginate, parse_file, path_segment, query_string,
};

const PROVIDER: &str = "gcs";
const ENDPOINT: &str = "https://storage.googleapis.com";
/// Most objects GCS returns in one page of a listing.
const MAX_PAGE_SIZE: usize = 1000;

/// One Google Cloud Storage bucket and how to reach it, shared by
/// [`GcsLoader`] and [`GcsDirectoryLoader`]. Requests carry an OAuth token
/// from [`GoogleCredentials`] (whose `cloud-platform` scope covers Cloud
/// Storage) or any [`TokenSource`]; tokens are removed from errors. Cloning
/// is cheap.
///
/// ```no_run
/// # fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::GcsBucket;
/// use langchain_community::document_loaders::gcs::GoogleCredentials;
///
/// let bucket = GcsBucket::new("my-bucket", &GoogleCredentials::application_default()?)?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct GcsBucket {
    http: HttpClient,
    bucket: Arc<str>,
}

impl fmt::Debug for GcsBucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GcsBucket").field("bucket", &self.bucket).finish_non_exhaustive()
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Listing {
    #[serde(default)]
    items: Vec<GcsObject>,
    next_page_token: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GcsObject {
    name: String,
    /// A decimal string in the JSON API.
    size: Option<String>,
    content_type: Option<String>,
    updated: Option<String>,
    generation: Option<String>,
}

impl GcsBucket {
    /// `bucket` on `storage.googleapis.com`, with tokens from `credentials`.
    pub fn new(bucket: &str, credentials: &GoogleCredentials) -> Result<Self> {
        Self::with_config(bucket, HttpConfig::new(ENDPOINT), Some(Arc::new(credentials.clone())))
    }

    /// `bucket` with Application Default Credentials (see
    /// [`GoogleCredentials::application_default`]).
    pub fn from_env(bucket: &str) -> Result<Self> {
        Self::new(bucket, &GoogleCredentials::application_default()?)
    }

    /// Uses another endpoint or limits (`config.base_url` is the host, such
    /// as `https://storage.googleapis.com` or an emulator) and tokens from
    /// `token`, or no authentication for public buckets when `None`.
    pub fn with_config(
        bucket: &str,
        config: HttpConfig,
        token: Option<Arc<dyn TokenSource>>,
    ) -> Result<Self> {
        let valid = (3..=222).contains(&bucket.len())
            && bucket.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
            });
        if !valid {
            return Err(Error::InvalidInput("the GCS bucket name is not valid".into()));
        }
        let mut http = HttpClient::new(PROVIDER, config)?;
        if let Some(token) = token {
            http = http.with_token_source("authorization", "Bearer ", token);
        }
        Ok(Self { http, bucket: bucket.into() })
    }

    /// The bucket name.
    pub fn name(&self) -> &str {
        &self.bucket
    }

    fn base(&self) -> String {
        format!("/storage/v1/b/{}/o", self.bucket)
    }

    async fn list(
        &self,
        prefix: &str,
        token: Option<&str>,
        page_size: usize,
    ) -> Result<(Vec<GcsObject>, Option<String>)> {
        let page_size = page_size.to_string();
        let mut pairs = vec![("maxResults", page_size.as_str())];
        if !prefix.is_empty() {
            pairs.push(("prefix", prefix));
        }
        if let Some(token) = token {
            pairs.push(("pageToken", token));
        }
        let path = format!("{}?{}", self.base(), query_string(&pairs));
        let listing: Listing = self.http.get_json(&path).await?;
        Ok((listing.items, listing.next_page_token))
    }

    async fn load_object(&self, object: GcsObject, limits: Limits) -> Result<Vec<Document>> {
        let path =
            format!("{}/{}?alt=media", self.base(), path_segment("object name", &object.name)?);
        let data = self.http.get_bytes(&path).await?.to_vec();
        let source = format!("gs://{}/{}", self.bucket, object.name);
        let documents =
            parse_file(source, object.name.clone(), data, limits, ParseMode::ByExtension).await?;
        Ok(documents
            .into_iter()
            .map(|mut document| {
                document = document
                    .with_metadata("bucket", self.bucket.to_string())
                    .with_metadata("name", object.name.clone());
                for (name, value) in [
                    ("content_type", &object.content_type),
                    ("updated", &object.updated),
                    ("generation", &object.generation),
                ] {
                    if let Some(value) = value {
                        document = document.with_metadata(name, value.clone());
                    }
                }
                document
            })
            .collect())
    }
}

/// Loads one Cloud Storage object (`GET …/o/{name}?alt=media`, the name
/// encoded as one path segment), parsed by the loader for its extension (see
/// the [module documentation](super)). Metadata: `source`
/// (`gs://{bucket}/{name}`), `bucket` and `name`.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{GcsBucket, GcsLoader};
/// use langchain_core::BaseLoader;
///
/// let loader = GcsLoader::new(GcsBucket::from_env("my-bucket")?, "notes/today.md");
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct GcsLoader {
    bucket: GcsBucket,
    name: String,
    limits: Limits,
}

impl GcsLoader {
    /// Loads the object `name` of `bucket`.
    pub fn new(bucket: GcsBucket, name: impl Into<String>) -> Self {
        Self { bucket, name: name.into(), limits: Limits::default() }
    }

    /// Limits of the file parsers.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[async_trait]
impl BaseLoader for GcsLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let object = GcsObject {
            name: self.name.clone(),
            size: None,
            content_type: None,
            updated: None,
            generation: None,
        };
        self.bucket.load_object(object, self.limits).await
    }
}

/// Loads every object under a prefix of a Cloud Storage bucket (listed page
/// by page with `pageToken`), each like [`GcsLoader`] does, with the metadata
/// `content_type`, `updated` and `generation` from the listing. Names ending
/// in `/` and objects larger than [`Limits::max_bytes`] are skipped. At most
/// 1000 objects are loaded ([`with_max_objects`](Self::with_max_objects)), 4
/// at a time.
#[derive(Debug, Clone)]
pub struct GcsDirectoryLoader {
    bucket: GcsBucket,
    prefix: String,
    max_objects: usize,
    page_size: usize,
    concurrency: usize,
    max_documents: usize,
    limits: Limits,
}

impl GcsDirectoryLoader {
    /// Loads the objects of `bucket` whose names start with `prefix` (empty
    /// for the whole bucket).
    pub fn new(bucket: GcsBucket, prefix: impl Into<String>) -> Self {
        Self {
            bucket,
            prefix: prefix.into(),
            max_objects: 1000,
            page_size: MAX_PAGE_SIZE,
            concurrency: DEFAULT_CONCURRENCY,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            limits: Limits::default(),
        }
    }

    /// Loads at most `max` objects (1000 by default).
    #[must_use]
    pub fn with_max_objects(mut self, max: usize) -> Self {
        self.max_objects = max;
        self
    }

    /// Lists `size` objects per request (1 to 1000, 1000 by default).
    #[must_use]
    pub fn with_page_size(mut self, size: usize) -> Self {
        self.page_size = size.clamp(1, MAX_PAGE_SIZE);
        self
    }

    /// Downloads up to `concurrency` objects at once (4 by default, at most
    /// 64).
    #[must_use]
    pub fn with_concurrency(mut self, concurrency: usize) -> Self {
        self.concurrency = super::common::concurrency(concurrency);
        self
    }

    /// Returns at most `max` documents (10 000 by default).
    #[must_use]
    pub fn with_max_documents(mut self, max: usize) -> Self {
        self.max_documents = max;
        self
    }

    /// Limits of the file parsers; objects larger than `max_bytes` are
    /// skipped.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[async_trait]
impl BaseLoader for GcsDirectoryLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let max_bytes = self.limits.max_bytes;
        let objects = paginate(move |token| async move {
            self.bucket.list(&self.prefix, token.as_deref(), self.page_size).await
        })
        .try_filter(move |object| {
            let size = object.size.as_deref().and_then(|size| size.parse::<u64>().ok());
            let keep = !object.name.ends_with('/') && size.is_none_or(|size| size <= max_bytes);
            std::future::ready(keep)
        })
        .take(self.max_objects);
        let loaded = objects
            .map(move |object| async move {
                match object {
                    Ok(object) => self.bucket.load_object(object, self.limits).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(concurrency(self.concurrency));
        finish(flatten_documents(loaded), self.max_documents)
    }
}
