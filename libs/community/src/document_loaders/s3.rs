//! Amazon S3 objects, like `S3Loader` of LangChain JS, over the S3 REST API
//! signed with AWS Signature Version 4 (no AWS SDK).

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{BoxStream, StreamExt, TryStreamExt};
use langchain_core::{BaseLoader, Document, Error, Result};
use langchain_document_loaders::Limits;
use langchain_http::aws_sigv4::{AwsCredentials, S3Payload, SigV4Signer, region_from_env};
use langchain_http::{HttpClient, HttpConfig};
use url::{Host, Url};

use super::common::{
    DEFAULT_CONCURRENCY, DEFAULT_MAX_DOCUMENTS, ParseMode, concurrency, finish, flatten_documents,
    object_path, paginate, parse_file, query_string,
};
use super::xml::parse_records;

const PROVIDER: &str = "s3";
/// Most keys S3 returns in one page of a listing.
const MAX_PAGE_SIZE: usize = 1000;

/// How the bucket appears in request URLs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S3Addressing {
    /// `https://{bucket}.{endpoint host}/{key}`, as AWS prefers.
    VirtualHosted,
    /// `https://{endpoint host}/{bucket}/{key}`, as MinIO and many
    /// S3-compatible servers expect.
    Path,
}

/// One S3 bucket and how to reach it, shared by [`S3Loader`] and
/// [`S3DirectoryLoader`]. Every request is signed with Signature Version 4
/// for the service `s3`, with the `x-amz-content-sha256` header; credentials
/// are held as secrets and never printed. Cloning is cheap.
///
/// ```no_run
/// # fn demo() -> langchain_core::Result<()> {
/// use langchain_community::HttpConfig;
/// use langchain_community::document_loaders::{S3Addressing, S3Bucket};
/// use langchain_core::SecretString;
/// use langchain_http::aws_sigv4::AwsCredentials;
///
/// // AWS, credentials and region from the environment.
/// let bucket = S3Bucket::from_env("my-bucket")?;
/// // MinIO (or Cloudflare R2, with its account endpoint and region `auto`).
/// let credentials = AwsCredentials::new("minio", SecretString::new("minio-secret"));
/// let minio = S3Bucket::with_endpoint(
///     "docs",
///     "us-east-1",
///     credentials,
///     HttpConfig::new("https://minio.internal:9000"),
///     S3Addressing::Path,
/// )?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct S3Bucket {
    http: HttpClient,
    bucket: Arc<str>,
    /// Prepended to every request path: empty, or `/{bucket}`.
    path_prefix: Arc<str>,
    endpoint: Arc<str>,
}

impl fmt::Debug for S3Bucket {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3Bucket")
            .field("bucket", &self.bucket)
            .field("endpoint", &self.endpoint)
            .field("path_style", &!self.path_prefix.is_empty())
            .finish_non_exhaustive()
    }
}

/// An object of a listing.
#[derive(Debug, Clone)]
struct S3Object {
    key: String,
    size: Option<u64>,
    etag: Option<String>,
    last_modified: Option<String>,
}

impl S3Bucket {
    /// `bucket` on AWS in `region`, addressed virtual-hosted style
    /// (`https://{bucket}.s3.{region}.amazonaws.com`), or path style when
    /// the name contains a dot (which TLS certificates do not cover).
    pub fn new(bucket: &str, region: &str, credentials: AwsCredentials) -> Result<Self> {
        validate_bucket(bucket)?;
        if region.is_empty()
            || !region.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        {
            return Err(Error::Config("the AWS region is not valid".into()));
        }
        let endpoint = format!("https://s3.{region}.amazonaws.com");
        let addressing =
            if bucket.contains('.') { S3Addressing::Path } else { S3Addressing::VirtualHosted };
        Self::with_endpoint(bucket, region, credentials, HttpConfig::new(endpoint), addressing)
    }

    /// `bucket` on AWS, with credentials from `AWS_ACCESS_KEY_ID`,
    /// `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`, and the region from
    /// `AWS_REGION` or `AWS_DEFAULT_REGION`.
    pub fn from_env(bucket: &str) -> Result<Self> {
        Self::new(bucket, &region_from_env()?, AwsCredentials::from_env()?)
    }

    /// `bucket` on an S3-compatible endpoint, `config.base_url` (such as
    /// `https://s3.eu-west-1.amazonaws.com`, a MinIO server or
    /// `https://{account}.r2.cloudflarestorage.com`), with the given
    /// addressing. Virtual-hosted addressing needs a host name, not an IP
    /// address.
    pub fn with_endpoint(
        bucket: &str,
        region: &str,
        credentials: AwsCredentials,
        mut config: HttpConfig,
        addressing: S3Addressing,
    ) -> Result<Self> {
        validate_bucket(bucket)?;
        let mut url = Url::parse(&config.base_url).map_err(|error| {
            Error::Config(format!("the S3 endpoint is not a valid URL: {error}"))
        })?;
        let endpoint = format!("{}://{}", url.scheme(), url.host_str().unwrap_or_default());
        let path_prefix = match addressing {
            S3Addressing::Path => format!("/{bucket}"),
            S3Addressing::VirtualHosted => {
                let Some(Host::Domain(host)) = url.host() else {
                    return Err(Error::Config(
                        "virtual-hosted S3 addressing needs a host name; use S3Addressing::Path"
                            .into(),
                    ));
                };
                let host = format!("{bucket}.{host}");
                url.set_host(Some(&host))
                    .map_err(|error| Error::Config(format!("bad S3 endpoint: {error}")))?;
                config.base_url = url.as_str().trim_end_matches('/').to_owned();
                String::new()
            }
        };
        // A server that echoes the secrets cannot leak them into errors.
        let mut http =
            HttpClient::new(PROVIDER, config)?.with_redacted(credentials.secret_access_key());
        if let Some(token) = credentials.session_token() {
            http = http.with_redacted(token);
        }
        let signer = SigV4Signer::new(credentials, region, "s3")?.for_s3(S3Payload::Signed);
        let http = http.with_signer(Arc::new(signer));
        Ok(Self {
            http,
            bucket: bucket.into(),
            path_prefix: path_prefix.into(),
            endpoint: endpoint.into(),
        })
    }

    /// The bucket name.
    pub fn name(&self) -> &str {
        &self.bucket
    }

    fn source(&self, key: &str) -> String {
        format!("s3://{}/{key}", self.bucket)
    }

    async fn get_object(&self, key: &str) -> Result<Vec<u8>> {
        let path = format!("{}/{}", self.path_prefix, object_path("S3 key", key)?);
        Ok(self.http.send_raw("GET", &path, None).await?.body.to_vec())
    }

    /// One page of ListObjectsV2 and the token of the next.
    async fn list(
        &self,
        prefix: &str,
        token: Option<&str>,
        page_size: usize,
    ) -> Result<(Vec<S3Object>, Option<String>)> {
        let page_size = page_size.to_string();
        let mut pairs = vec![("list-type", "2"), ("max-keys", page_size.as_str())];
        if !prefix.is_empty() {
            pairs.push(("prefix", prefix));
        }
        if let Some(token) = token {
            pairs.push(("continuation-token", token));
        }
        let path = format!("{}/?{}", self.path_prefix, query_string(&pairs));
        let response = self.http.send_raw("GET", &path, None).await?;
        let parsed =
            parse_records(&response.body, &["Contents"], MAX_PAGE_SIZE * 10, "the S3 listing")?;
        if parsed.root != "ListBucketResult" {
            return Err(Error::Parse(format!("unexpected S3 listing <{}>", parsed.root)));
        }
        let objects = parsed
            .records
            .into_iter()
            .filter_map(|mut record| {
                Some(S3Object {
                    key: record.remove("Key")?,
                    size: record.get("Size").and_then(|size| size.parse().ok()),
                    etag: record.remove("ETag"),
                    last_modified: record.remove("LastModified"),
                })
            })
            .collect();
        let truncated = parsed.fields.get("IsTruncated").is_some_and(|value| value == "true");
        let next = parsed.fields.get("NextContinuationToken").cloned();
        if truncated && next.is_none() {
            return Err(Error::Parse(
                "the S3 listing is truncated without a continuation token".into(),
            ));
        }
        Ok((objects, if truncated { next } else { None }))
    }

    async fn load_object(&self, object: S3Object, limits: Limits) -> Result<Vec<Document>> {
        let data = self.get_object(&object.key).await?;
        let documents = parse_file(
            self.source(&object.key),
            object.key.clone(),
            data,
            limits,
            ParseMode::ByExtension,
        )
        .await?;
        Ok(documents
            .into_iter()
            .map(|mut document| {
                document = document
                    .with_metadata("bucket", self.bucket.to_string())
                    .with_metadata("key", object.key.clone());
                if let Some(etag) = &object.etag {
                    document = document.with_metadata("etag", etag.clone());
                }
                if let Some(modified) = &object.last_modified {
                    document = document.with_metadata("last_modified", modified.clone());
                }
                document
            })
            .collect())
    }
}

/// Bucket names as S3 allows them: 3 to 63 lowercase letters, digits, `.`
/// and `-` (and `_` of legacy buckets).
fn validate_bucket(bucket: &str) -> Result<()> {
    let valid = (3..=63).contains(&bucket.len())
        && bucket.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'_')
        })
        && !bucket.starts_with(['.', '-'])
        && !bucket.contains("..");
    if valid { Ok(()) } else { Err(Error::InvalidInput("the S3 bucket name is not valid".into())) }
}

/// Loads one S3 object, parsed by the loader for its extension (see the
/// [module documentation](super)); files with no parser are read as UTF-8
/// text, or yield nothing when they are binary. Metadata: `source`
/// (`s3://{bucket}/{key}`), `bucket` and `key`. The object must fit in the
/// client's `max_response_bytes` (64 MiB by default) and in
/// [`Limits::max_bytes`].
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use langchain_community::document_loaders::{S3Bucket, S3Loader};
/// use langchain_core::BaseLoader;
///
/// let loader = S3Loader::new(S3Bucket::from_env("my-bucket")?, "reports/q1.pdf");
/// let documents = loader.load().await?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct S3Loader {
    bucket: S3Bucket,
    key: String,
    limits: Limits,
}

impl S3Loader {
    /// Loads the object `key` of `bucket`.
    pub fn new(bucket: S3Bucket, key: impl Into<String>) -> Self {
        Self { bucket, key: key.into(), limits: Limits::default() }
    }

    /// Limits of the file parsers.
    #[must_use]
    pub fn with_limits(mut self, limits: Limits) -> Self {
        self.limits = limits;
        self
    }
}

#[async_trait]
impl BaseLoader for S3Loader {
    async fn load(&self) -> Result<Vec<Document>> {
        let object =
            S3Object { key: self.key.clone(), size: None, etag: None, last_modified: None };
        self.bucket.load_object(object, self.limits).await
    }
}

/// Loads every object under a prefix of an S3 bucket (ListObjectsV2, page by
/// page with continuation tokens), each like [`S3Loader`] does, with the
/// metadata `etag` and `last_modified` from the listing added. Keys ending in
/// `/` (folder markers) and objects larger than [`Limits::max_bytes`] are
/// skipped. At most 1000 objects are loaded
/// ([`with_max_objects`](Self::with_max_objects)), 4 at a time, and pages are
/// listed only as the stream is read.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use futures::TryStreamExt;
/// use langchain_community::document_loaders::{S3Bucket, S3DirectoryLoader};
/// use langchain_core::BaseLoader;
///
/// let loader = S3DirectoryLoader::new(S3Bucket::from_env("my-bucket")?, "docs/");
/// let mut documents = loader.lazy_load();
/// while let Some(document) = documents.try_next().await? {
///     println!("{}", document.metadata["source"]);
/// }
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct S3DirectoryLoader {
    bucket: S3Bucket,
    prefix: String,
    max_objects: usize,
    page_size: usize,
    concurrency: usize,
    max_documents: usize,
    limits: Limits,
}

impl S3DirectoryLoader {
    /// Loads the objects of `bucket` whose keys start with `prefix` (empty
    /// for the whole bucket).
    pub fn new(bucket: S3Bucket, prefix: impl Into<String>) -> Self {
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

    /// Lists `size` keys per request (1 to 1000, 1000 by default).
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
impl BaseLoader for S3DirectoryLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        langchain_core::document_loaders::collect(self.lazy_load()).await
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        let max_bytes = self.limits.max_bytes;
        let objects = paginate(move |token| async move {
            self.bucket.list(&self.prefix, token.as_deref(), self.page_size).await
        })
        .try_filter(move |object| {
            let keep =
                !object.key.ends_with('/') && object.size.is_none_or(|size| size <= max_bytes);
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

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::SecretString;

    use super::*;

    fn credentials() -> AwsCredentials {
        AwsCredentials::new("AKIDTEST", SecretString::new("secret"))
    }

    #[test]
    fn addresses_buckets() {
        let aws = S3Bucket::new("my-bucket", "eu-west-1", credentials()).unwrap();
        assert!(aws.path_prefix.is_empty());
        let dotted = S3Bucket::new("my.bucket", "eu-west-1", credentials()).unwrap();
        assert_eq!(&*dotted.path_prefix, "/my.bucket");
        for bad in ["ab", "Upper", "a/b", "-x-bucket", "a..b", "bucket with space"] {
            assert!(S3Bucket::new(bad, "us-east-1", credentials()).is_err(), "{bad}");
        }
        assert!(S3Bucket::new("bucket", "US", credentials()).is_err());
        let ip = HttpConfig::new("http://127.0.0.1:9000");
        let virtual_ip = S3Bucket::with_endpoint(
            "bucket",
            "us-east-1",
            credentials(),
            ip,
            S3Addressing::VirtualHosted,
        );
        assert!(virtual_ip.is_err());
        let debug = format!("{aws:?}");
        assert!(!debug.contains("secret"), "{debug}");
        assert_eq!(aws.source("a/b.txt"), "s3://my-bucket/a/b.txt");
    }
}
