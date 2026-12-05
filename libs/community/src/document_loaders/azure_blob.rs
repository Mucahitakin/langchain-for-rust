//! Azure Blob Storage blobs, like `AzureBlobStorageFileLoader` and
//! `AzureBlobStorageContainerLoader` of LangChain JS, over the Blob service
//! REST API.
//!
//! Authentication is a shared access signature (SAS) token, a bearer token
//! (Microsoft Entra ID, from any [`TokenSource`]) or none for public
//! containers. Shared Key signing with the account key is not implemented:
//! use a SAS token generated from the key instead. The SAS token travels in
//! the query string, so it is removed from errors and never appears in
//! `Debug` output or in the `source` metadata.

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use langchain_core::{BaseLoader, Document, Error, Result, SecretString};
use langchain_document_loaders::Limits;
use langchain_http::{HttpClient, HttpConfig, TokenSource};

use super::common::{
    DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, ParseMode, concurrency, finish, flatten_documents,
    object_path, paginate, parse_file, percent_encode, query_string,
};
use super::xml::parse_records;

const PROVIDER: &str = "azure-blob";
/// The REST API version sent with every request.
const API_VERSION: &str = "2021-08-06";
/// Most blobs Azure returns in one page of a listing.
const MAX_PAGE_SIZE: usize = 5000;

/// How requests to a container are authorized.
#[derive(Clone)]
pub enum AzureBlobAuth {
    /// A shared access signature: the query string of a SAS URL, with or
    /// without the leading `?`.
    Sas(SecretString),
    /// A Microsoft Entra ID access token for `https://storage.azure.com/`,
    /// sent as a bearer token.
    Bearer(Arc<dyn TokenSource>),
    /// No authorization, for containers with public read access.
    Anonymous,
}

impl fmt::Debug for AzureBlobAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sas(_) => "Sas([REDACTED])",
            Self::Bearer(_) => "Bearer(..)",
            Self::Anonymous => "Anonymous",
        })
    }
}

/// One Azure Blob Storage container and how to reach it, shared by
/// [`AzureBlobStorageFileLoader`] and [`AzureBlobStorageContainerLoader`].
/// Cloning is cheap.
///
/// ```no_run
/// # fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{AzureBlobAuth, AzureBlobContainer};
/// use langchain_core::SecretString;
///
/// let sas = SecretString::from_env("AZURE_STORAGE_SAS_TOKEN")?;
/// let container = AzureBlobContainer::new(
///     "https://myaccount.blob.core.windows.net",
///     "docs",
///     AzureBlobAuth::Sas(sas),
/// )?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct AzureBlobContainer {
    http: HttpClient,
    account_url: Arc<str>,
    container: Arc<str>,
    /// The SAS query string, without `?`.
    sas: Option<SecretString>,
    auth: &'static str,
}

impl fmt::Debug for AzureBlobContainer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AzureBlobContainer")
            .field("account_url", &self.account_url)
            .field("container", &self.container)
            .field("auth", &self.auth)
            .finish_non_exhaustive()
    }
}

/// A blob of a listing.
#[derive(Debug, Clone)]
struct Blob {
    name: String,
    size: Option<u64>,
    content_type: Option<String>,
    etag: Option<String>,
    last_modified: Option<String>,
}

impl AzureBlobContainer {
    /// `container` of the account at `account_url`, such as
    /// `https://myaccount.blob.core.windows.net`.
    pub fn new(account_url: &str, container: &str, auth: AzureBlobAuth) -> Result<Self> {
        Self::with_config(HttpConfig::new(account_url), container, auth)
    }

    /// Uses other limits; `config.base_url` is the account URL.
    pub fn with_config(config: HttpConfig, container: &str, auth: AzureBlobAuth) -> Result<Self> {
        let valid_name = container == "$root"
            || container == "$web"
            || ((3..=63).contains(&container.len())
                && container
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
                && !container.starts_with('-')
                && !container.ends_with('-')
                && !container.contains("--"));
        if !valid_name {
            return Err(Error::InvalidInput("the Azure container name is not valid".into()));
        }
        let account_url: Arc<str> = config.base_url.trim_end_matches('/').into();
        let mut http =
            HttpClient::new(PROVIDER, config)?.with_header("x-ms-version", API_VERSION)?;
        let mut sas = None;
        let kind = match auth {
            AzureBlobAuth::Sas(token) => {
                let token = token.expose().trim().trim_start_matches('?');
                if token.is_empty() || token.contains(['#', ' ', '\n', '\r']) {
                    return Err(Error::Config("the SAS token is not a valid query string".into()));
                }
                http = http.with_redacted(&SecretString::new(token));
                // The signature alone, as sent and decoded, in case a reply
                // quotes it.
                for pair in token.split('&') {
                    if let Some(signature) = pair.strip_prefix("sig=") {
                        http = http.with_redacted(&SecretString::new(signature));
                        http = http.with_redacted(&SecretString::new(percent_decode(signature)));
                    }
                }
                sas = Some(SecretString::new(token));
                "sas"
            }
            AzureBlobAuth::Bearer(source) => {
                http = http.with_token_source("authorization", "Bearer ", source);
                "bearer"
            }
            AzureBlobAuth::Anonymous => "anonymous",
        };
        Ok(Self { http, account_url, container: container.into(), sas, auth: kind })
    }

    /// Reads an Azure Storage connection string with a
    /// `SharedAccessSignature` (and `BlobEndpoint`, or `AccountName` with
    /// optional `DefaultEndpointsProtocol` and `EndpointSuffix`). Connection
    /// strings with only an `AccountKey` need Shared Key signing, which is
    /// not supported. Errors never quote the string.
    pub fn from_connection_string(connection: &SecretString, container: &str) -> Result<Self> {
        let mut fields = std::collections::HashMap::new();
        for part in connection.expose().split(';').map(str::trim).filter(|p| !p.is_empty()) {
            let (name, value) = part
                .split_once('=')
                .ok_or_else(|| Error::Config("the connection string is malformed".into()))?;
            fields.insert(name.trim().to_ascii_lowercase(), value.trim().to_owned());
        }
        let endpoint = match (fields.get("blobendpoint"), fields.get("accountname")) {
            (Some(endpoint), _) => endpoint.trim_end_matches('/').to_owned(),
            (None, Some(account)) => {
                let protocol =
                    fields.get("defaultendpointsprotocol").map_or("https", String::as_str);
                let suffix =
                    fields.get("endpointsuffix").map_or("core.windows.net", String::as_str);
                format!("{protocol}://{account}.blob.{suffix}")
            }
            (None, None) => {
                return Err(Error::Config(
                    "the connection string names neither BlobEndpoint nor AccountName".into(),
                ));
            }
        };
        let auth = match (fields.remove("sharedaccesssignature"), fields.contains_key("accountkey"))
        {
            (Some(sas), _) => AzureBlobAuth::Sas(SecretString::new(sas)),
            (None, true) => {
                return Err(Error::Config(
                    "Shared Key (AccountKey) authorization is not supported; use a SAS token or a \
                     bearer token"
                        .into(),
                ));
            }
            (None, false) => AzureBlobAuth::Anonymous,
        };
        Self::new(&endpoint, container, auth)
    }

    /// The container name.
    pub fn name(&self) -> &str {
        &self.container
    }

    /// `path` with the SAS token appended to its query string.
    fn signed(&self, path: String) -> String {
        match &self.sas {
            Some(sas) => {
                let separator = if path.contains('?') { '&' } else { '?' };
                format!("{path}{separator}{}", sas.expose())
            }
            None => path,
        }
    }

    /// The blob's URL, without the SAS token.
    fn source(&self, name: &str) -> String {
        format!("{}/{}/{}", self.account_url, self.container, percent_encode(name, true))
    }

    async fn list(
        &self,
        prefix: &str,
        marker: Option<&str>,
        page_size: usize,
    ) -> Result<(Vec<Blob>, Option<String>)> {
        let page_size = page_size.to_string();
        let mut pairs =
            vec![("restype", "container"), ("comp", "list"), ("maxresults", page_size.as_str())];
        if !prefix.is_empty() {
            pairs.push(("prefix", prefix));
        }
        if let Some(marker) = marker {
            pairs.push(("marker", marker));
        }
        let path = self.signed(format!("/{}?{}", self.container, query_string(&pairs)));
        let response = self.http.send_raw("GET", &path, None).await?;
        let parsed =
            parse_records(&response.body, &["Blob"], MAX_PAGE_SIZE * 2, "the Azure blob listing")?;
        if parsed.root != "EnumerationResults" {
            return Err(Error::Parse(format!("unexpected Azure blob listing <{}>", parsed.root)));
        }
        let blobs = parsed
            .records
            .into_iter()
            .filter_map(|mut record| {
                Some(Blob {
                    name: record.remove("Name")?,
                    size: record.get("Properties/Content-Length").and_then(|n| n.parse().ok()),
                    content_type: record.remove("Properties/Content-Type"),
                    etag: record.remove("Properties/Etag"),
                    last_modified: record.remove("Properties/Last-Modified"),
                })
            })
            .collect();
        Ok((blobs, parsed.fields.get("NextMarker").cloned()))
    }

    async fn load_blob(&self, blob: Blob, limits: Limits) -> Result<Vec<Document>> {
        let path =
            self.signed(format!("/{}/{}", self.container, object_path("blob name", &blob.name)?));
        let data = self.http.send_raw("GET", &path, None).await?.body.to_vec();
        let documents = parse_file(
            self.source(&blob.name),
            blob.name.clone(),
            data,
            limits,
            ParseMode::ByExtension,
        )
        .await?;
        Ok(documents
            .into_iter()
            .map(|mut document| {
                document = document
                    .with_metadata("container", self.container.to_string())
                    .with_metadata("name", blob.name.clone());
                for (name, value) in [
                    ("content_type", &blob.content_type),
                    ("etag", &blob.etag),
                    ("last_modified", &blob.last_modified),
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

/// Decodes `%XX` escapes, leaving malformed ones as they are.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Loads one blob, parsed by the loader for its extension (see the
/// [module documentation](super)). Metadata: `source` (the blob's URL
/// without the SAS token), `container` and `name`.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{
///     AzureBlobAuth, AzureBlobContainer, AzureBlobStorageFileLoader,
/// };
/// use langchain_core::{BaseLoader, SecretString};
///
/// let connection = SecretString::from_env("AZURE_STORAGE_CONNECTION_STRING")?;
/// let container = AzureBlobContainer::from_connection_string(&connection, "docs")?;
/// let documents = AzureBlobStorageFileLoader::new(container, "guide.md").load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct AzureBlobStorageFileLoader {
    container: AzureBlobContainer,
    name: String,
    limits: Limits,
}

impl AzureBlobStorageFileLoader {
    /// Loads the blob `name` of `container`.
    pub fn new(container: AzureBlobContainer, name: impl Into<String>) -> Self {
        Self { container, name: name.into(), limits: Limits::default() }
    }

    /// Limits of the file parsers.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[async_trait]
impl BaseLoader for AzureBlobStorageFileLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        let blob = Blob {
            name: self.name.clone(),
            size: None,
            content_type: None,
            etag: None,
            last_modified: None,
        };
        self.container.load_blob(blob, self.limits).await
    }
}

/// Loads every blob of a container, or under a prefix (List Blobs, page by
/// page with markers), each like [`AzureBlobStorageFileLoader`] does, with
/// the metadata `content_type`, `etag` and `last_modified` from the listing.
/// Names ending in `/` and blobs larger than [`Limits::max_bytes`] are
/// skipped. At most 1000 blobs are loaded
/// ([`with_max_objects`](Self::with_max_objects)), 4 at a time.
#[derive(Debug, Clone)]
pub struct AzureBlobStorageContainerLoader {
    container: AzureBlobContainer,
    prefix: String,
    max_objects: usize,
    page_size: usize,
    concurrency: usize,
    max_documents: usize,
    limits: Limits,
}

impl AzureBlobStorageContainerLoader {
    /// Loads every blob of `container`.
    pub fn new(container: AzureBlobContainer) -> Self {
        Self {
            container,
            prefix: String::new(),
            max_objects: 1000,
            page_size: MAX_PAGE_SIZE,
            concurrency: DEFAULT_CONCURRENCY,
            max_documents: DEFAULT_MAX_DOCUMENTS,
            limits: Limits::default(),
        }
    }

    /// Loads only blobs whose names start with `prefix`.
    #[must_use]
    pub fn with_prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = prefix.into();
        self
    }

    /// Loads at most `max` blobs (1000 by default).
    #[must_use]
    pub fn with_max_objects(mut self, max: usize) -> Self {
        self.max_objects = max;
        self
    }

    /// Lists `size` blobs per request (1 to 5000, 5000 by default).
    #[must_use]
    pub fn with_page_size(mut self, size: usize) -> Self {
        self.page_size = size.clamp(1, MAX_PAGE_SIZE);
        self
    }

    /// Downloads up to `concurrency` blobs at once (4 by default, at most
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

    /// Limits of the file parsers; blobs larger than `max_bytes` are
    /// skipped.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[async_trait]
impl BaseLoader for AzureBlobStorageContainerLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let max_bytes = self.limits.max_bytes;
        let blobs = paginate(move |marker| async move {
            self.container.list(&self.prefix, marker.as_deref(), self.page_size).await
        })
        .try_filter(move |blob| {
            let keep = !blob.name.ends_with('/') && blob.size.is_none_or(|size| size <= max_bytes);
            std::future::ready(keep)
        })
        .take(self.max_objects);
        let loaded = blobs
            .map(move |blob| async move {
                match blob {
                    Ok(blob) => self.container.load_blob(blob, self.limits).await,
                    Err(error) => Err(error),
                }
            })
            .buffered(concurrency(self.concurrency));
        finish(flatten_documents(loaded), self.max_documents)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    const SAS: &str = "sv=2022-11-02&ss=b&sp=rl&sig=abc%2Bdef%3D";

    #[test]
    fn builds_paths_and_hides_the_sas() {
        let container = AzureBlobContainer::new(
            "https://acct.blob.core.windows.net/",
            "docs",
            AzureBlobAuth::Sas(SecretString::new(format!("?{SAS}"))),
        )
        .unwrap();
        assert_eq!(container.signed("/docs/a".into()), format!("/docs/a?{SAS}"));
        assert_eq!(container.signed("/docs?x=1".into()), format!("/docs?x=1&{SAS}"));
        assert_eq!(
            container.source("dir/a b.txt"),
            "https://acct.blob.core.windows.net/docs/dir/a%20b.txt"
        );
        let debug = format!("{container:?} {:?}", AzureBlobAuth::Sas(SecretString::new(SAS)));
        assert!(!debug.contains("sig=") && !debug.contains("abc"), "{debug}");
        assert_eq!(percent_decode("abc%2Bdef%3D"), "abc+def=");
        for bad in ["ab", "Docs", "a--b", "-ab", "a_b"] {
            assert!(
                AzureBlobContainer::new(
                    "https://a.blob.core.windows.net",
                    bad,
                    AzureBlobAuth::Anonymous
                )
                .is_err()
            );
        }
    }

    #[test]
    fn reads_connection_strings() {
        let sas = SecretString::new(format!(
            "BlobEndpoint=https://acct.blob.core.windows.net/;SharedAccessSignature={SAS}"
        ));
        let container = AzureBlobContainer::from_connection_string(&sas, "docs").unwrap();
        assert_eq!(&*container.account_url, "https://acct.blob.core.windows.net");
        assert!(container.sas.is_some());
        let named = SecretString::new(format!(
            "DefaultEndpointsProtocol=https;AccountName=acct;EndpointSuffix=core.chinacloudapi.cn;SharedAccessSignature={SAS}"
        ));
        let container = AzureBlobContainer::from_connection_string(&named, "docs").unwrap();
        assert_eq!(&*container.account_url, "https://acct.blob.core.chinacloudapi.cn");
        let key = SecretString::new("AccountName=acct;AccountKey=c2VjcmV0a2V5");
        let error = AzureBlobContainer::from_connection_string(&key, "docs").unwrap_err();
        assert!(error.to_string().contains("Shared Key"), "{error}");
        assert!(!error.to_string().contains("c2VjcmV0a2V5"));
        assert!(
            AzureBlobContainer::from_connection_string(&SecretString::new("garbage"), "docs")
                .is_err()
        );
    }
}
