//! The client.

use std::borrow::Cow;
use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use futures::stream::BoxStream;
use futures::{StreamExt, stream};
use langchain_core::{Error, Result, SecretString};
use reqwest::header::{CONTENT_TYPE, HeaderMap, HeaderName, HeaderValue};
use reqwest::{Client, Method, Response, redirect};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::HttpConfig;
use crate::error::{from_reqwest, from_response};
use crate::multipart::MultipartPart;
use crate::signer::{RequestSigner, SignableRequest};
use crate::token::TokenSource;

/// Raw body of a streaming response.
pub type ByteStream = BoxStream<'static, Result<Bytes>>;

const MAX_ERROR_BYTES: usize = 64 * 1024;

/// A connection pool bound to one provider endpoint. Cloning is cheap.
#[derive(Clone)]
pub struct HttpClient {
    provider: &'static str,
    client: Client,
    config: HttpConfig,
    headers: HeaderMap,
    secrets: Vec<SecretString>,
    token: Option<DynamicCredential>,
    signer: Option<Arc<dyn RequestSigner>>,
    /// A header naming the error code of failed replies, put before the
    /// message as `"{code}: "`; see [`HttpClient::with_error_code_header`].
    error_code_header: Option<&'static str>,
    /// Whether bodies write non-finite floats as `json.dumps` does; see
    /// [`HttpClient::with_allow_nan`].
    allow_nan: bool,
}

/// A successful reply of [`HttpClient::send_raw`], read whole.
#[derive(Debug, Clone)]
pub struct RawResponse {
    /// The status code, in the 2xx range.
    pub status: u16,
    /// The headers with lowercase names; values that are not text are left out.
    pub headers: Vec<(String, String)>,
    /// The body.
    pub body: Bytes,
    /// Attempts made before this one, as botocore's `RetryAttempts`.
    pub retry_attempts: u32,
}

impl RawResponse {
    /// The first value of the header `name` (in any case).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// A credential header whose value is fetched for every request.
#[derive(Clone)]
struct DynamicCredential {
    name: &'static str,
    prefix: &'static str,
    source: Arc<dyn TokenSource>,
}

/// A request body and its content type.
#[derive(Clone)]
struct Body {
    bytes: Bytes,
    content_type: Cow<'static, str>,
}

impl Body {
    fn json(body: &impl Serialize, allow_nan: bool) -> Result<Self> {
        Ok(Self {
            bytes: encode(body, allow_nan)?,
            content_type: Cow::Borrowed("application/json"),
        })
    }
}

impl HttpClient {
    /// Creates a client that can only talk to `config.base_url`.
    pub fn new(provider: &'static str, config: HttpConfig) -> Result<Self> {
        let loopback = config.validate()?;
        let mut builder = Client::builder()
            .redirect(redirect::Policy::none())
            .connect_timeout(config.connect_timeout)
            .user_agent(concat!("langchain-rust/", env!("CARGO_PKG_VERSION")));
        if loopback {
            builder = builder.no_proxy();
        }
        if config.accept_invalid_certs {
            builder = builder.tls_danger_accept_invalid_certs(true);
        }
        if let Some(pem) = &config.ca_bundle_pem {
            let certs = reqwest::Certificate::from_pem_bundle(pem).map_err(from_reqwest)?;
            builder = builder.tls_certs_only(certs);
        }
        let client = builder.build().map_err(from_reqwest)?;
        Ok(Self {
            provider,
            client,
            config,
            headers: HeaderMap::new(),
            secrets: Vec::new(),
            token: None,
            signer: None,
            error_code_header: None,
            allow_nan: false,
        })
    }

    /// Writes `NaN`, `Infinity` and `-Infinity` (values read from Python's
    /// JSON, see
    /// [`PYTHON_FLOAT_KEY`](langchain_core::utils::python::PYTHON_FLOAT_KEY))
    /// into request bodies as Python's `json.dumps` does, for clients whose
    /// Python SDK encodes bodies with `json.dumps`. Without it such a body
    /// fails as httpx's `json=` (`allow_nan=False`) makes it fail.
    #[must_use]
    pub fn with_allow_nan(mut self, allow_nan: bool) -> Self {
        self.allow_nan = allow_nan;
        self
    }

    /// Adds a header to every request.
    pub fn with_header(mut self, name: &'static str, value: &str) -> Result<Self> {
        self.headers.insert(HeaderName::from_static(name), header_value(name, value)?);
        Ok(self)
    }

    /// As [`with_header`](Self::with_header), for a name known only at run
    /// time, such as one of a user's `default_headers`. It replaces a header
    /// of the same name.
    pub fn with_named_header(mut self, name: &str, value: &str) -> Result<Self> {
        let header = HeaderName::from_bytes(name.as_bytes())
            .map_err(|_| Error::InvalidInput(format!("`{name}` is not a valid header name")))?;
        self.headers.insert(header, header_value(name, value)?);
        Ok(self)
    }

    /// Whether a header with this name (any case) is sent with every request.
    pub fn has_header(&self, name: &str) -> bool {
        self.headers.contains_key(name.to_ascii_lowercase().as_str())
    }

    /// Adds a credential header: `prefix` followed by the secret.
    pub fn with_secret(
        mut self,
        name: &'static str,
        prefix: &str,
        secret: &SecretString,
    ) -> Result<Self> {
        let mut value = header_value(name, &format!("{prefix}{}", secret.expose().trim()))?;
        value.set_sensitive(true);
        self.headers.insert(HeaderName::from_static(name), value);
        self.secrets.push(SecretString::new(secret.expose().trim()));
        Ok(self)
    }

    /// Adds a credential header whose value `source` supplies before every
    /// request (and every retry): `prefix` followed by the token. Use it for
    /// short-lived access tokens; the source decides when to refresh them.
    /// The token is removed from error text like other secrets.
    #[must_use]
    pub fn with_token_source(
        mut self,
        name: &'static str,
        prefix: &'static str,
        source: Arc<dyn TokenSource>,
    ) -> Self {
        self.headers.remove(name);
        self.token = Some(DynamicCredential { name, prefix, source });
        self
    }

    /// Signs every request (and every retry) with `signer`, which sees the
    /// final URL, headers and body and returns headers to add, such as AWS
    /// Signature Version 4's `authorization`. The added headers are marked
    /// sensitive.
    #[must_use]
    pub fn with_signer(mut self, signer: Arc<dyn RequestSigner>) -> Self {
        self.signer = Some(signer);
        self
    }

    /// Puts the value of this response header (lowercase name), such as
    /// AWS's `x-amzn-errortype`, before the message of HTTP errors as
    /// `"{code}: "`, the part before any `:` as botocore reads it.
    #[must_use]
    pub fn with_error_code_header(mut self, name: &'static str) -> Self {
        self.error_code_header = Some(name);
        self
    }

    /// Removes `secret` from the text of errors, without sending it as a
    /// header. Use it for credentials that travel in request bodies.
    #[must_use]
    pub fn with_redacted(mut self, secret: &SecretString) -> Self {
        let secret = secret.expose().trim();
        if !secret.is_empty() {
            self.secrets.push(SecretString::new(secret));
        }
        self
    }

    /// Sends JSON and reads a JSON reply, retrying transient failures.
    pub async fn post_json<R: DeserializeOwned>(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<R> {
        let body = Body::json(body, self.allow_nan)?;
        self.fetch_json(Method::POST, path, Some(body)).await
    }

    /// Sends `fields` as an `application/x-www-form-urlencoded` body and reads
    /// a JSON reply, as OAuth token endpoints expect. Field values are not
    /// redacted on their own: give credentials among them to
    /// [`with_redacted`](Self::with_redacted) as well, so a server that echoes
    /// them cannot leak them into errors.
    pub async fn post_form<R: DeserializeOwned>(
        &self,
        path: &str,
        fields: &[(&str, &str)],
    ) -> Result<R> {
        // The serializer is not `Send`, so it must be gone before any await.
        let encoded = {
            let mut form = url::form_urlencoded::Serializer::new(String::new());
            for (name, value) in fields {
                form.append_pair(name, value);
            }
            form.finish()
        };
        let body = Body {
            bytes: Bytes::from(encoded),
            content_type: Cow::Borrowed("application/x-www-form-urlencoded"),
        };
        self.fetch_json(Method::POST, path, Some(body)).await
    }

    /// Sends a body that is already encoded, with its content type, and reads
    /// a JSON reply; for example newline-delimited JSON
    /// (`application/x-ndjson`) for bulk APIs. Retries and limits are those of
    /// [`post_json`](Self::post_json).
    pub async fn post_bytes<R: DeserializeOwned>(
        &self,
        path: &str,
        content_type: &'static str,
        body: impl Into<Bytes>,
    ) -> Result<R> {
        let body = Body { bytes: body.into(), content_type: Cow::Borrowed(content_type) };
        self.fetch_json(Method::POST, path, Some(body)).await
    }

    /// Sends `parts` as a `multipart/form-data` body (with a random boundary)
    /// and reads a JSON reply, for file uploads such as audio transcription.
    /// The body is built in memory, so retries resend the same bytes; retries
    /// and limits are those of [`post_json`](Self::post_json).
    pub async fn post_multipart<R: DeserializeOwned>(
        &self,
        path: &str,
        parts: &[MultipartPart],
    ) -> Result<R> {
        let (bytes, content_type) = crate::multipart::encode(parts);
        let body = Body { bytes, content_type: Cow::Owned(content_type) };
        self.fetch_json(Method::POST, path, Some(body)).await
    }

    /// Sends a GET and reads a JSON reply, retrying transient failures. It
    /// has the same headers, limits and error handling as
    /// [`post_json`](Self::post_json).
    pub async fn get_json<R: DeserializeOwned>(&self, path: &str) -> Result<R> {
        self.fetch_json(Method::GET, path, None).await
    }

    /// Sends a GET and returns the raw body, for replies that are not JSON
    /// (XML feeds, for example). Retries and limits are those of
    /// [`post_json`](Self::post_json).
    pub async fn get_bytes(&self, path: &str) -> Result<Bytes> {
        self.fetch_bytes(Method::GET, path, None).await.map(BytesMut::freeze)
    }

    /// Sends JSON with PUT and reads a JSON reply, for REST APIs that create
    /// or replace resources with PUT. Retries and limits are those of
    /// [`post_json`](Self::post_json).
    pub async fn put_json<R: DeserializeOwned>(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<R> {
        let body = Body::json(body, self.allow_nan)?;
        self.fetch_json(Method::PUT, path, Some(body)).await
    }

    /// Sends a DELETE without a body and reads a JSON reply. Retries and
    /// limits are those of [`post_json`](Self::post_json).
    pub async fn delete_json<R: DeserializeOwned>(&self, path: &str) -> Result<R> {
        self.fetch_json(Method::DELETE, path, None).await
    }

    /// Sends a request with `method` (such as `POST`) and an optional body
    /// that is already encoded, with its content type, and returns the whole
    /// successful reply with its status and headers. Use it for replies that
    /// are not JSON or that carry results in headers. Failed replies become
    /// errors, and retries and limits are those of
    /// [`post_json`](Self::post_json).
    pub async fn send_raw(
        &self,
        method: &str,
        path: &str,
        body: Option<(&'static str, Bytes)>,
    ) -> Result<RawResponse> {
        let method = Method::from_bytes(method.as_bytes())
            .map_err(|_| Error::InvalidInput(format!("`{method}` is not an HTTP method")))?;
        let body = body
            .map(|(content_type, bytes)| Body { bytes, content_type: Cow::Borrowed(content_type) });
        let attempts = std::sync::atomic::AtomicU32::new(0);
        self.config
            .retry
            .run(|| async {
                let retry_attempts = attempts.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let attempt = async {
                    let response = self.send(method.clone(), path, body.clone()).await?;
                    let status = response.status().as_u16();
                    let headers = response
                        .headers()
                        .iter()
                        .filter_map(|(name, value)| {
                            Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
                        })
                        .collect();
                    let body = read_body(response, self.config.max_response_bytes).await?;
                    Ok(RawResponse { status, headers, body: body.freeze(), retry_attempts })
                };
                tokio::time::timeout(self.config.timeout, attempt)
                    .await
                    .unwrap_or(Err(Error::Timeout(self.config.timeout)))
            })
            .await
    }

    async fn fetch_json<R: DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<Body>,
    ) -> Result<R> {
        let bytes = self.fetch_bytes(method, path, body).await?;
        // An empty body (as some APIs send for writes) reads as `null`.
        let bytes: &[u8] = if bytes.iter().all(u8::is_ascii_whitespace) { b"null" } else { &bytes };
        serde_json::from_slice(bytes)
            .or_else(|e| {
                // `json.loads` also takes `NaN` and the infinities.
                std::str::from_utf8(bytes)
                    .ok()
                    .and_then(|text| langchain_core::output_parsers::loads_strict(text).ok())
                    .ok_or(e)
                    .and_then(langchain_core::utils::python::from_value)
            })
            .map_err(|e| Error::Parse(format!("unexpected {} response: {e}", self.provider)))
    }

    async fn fetch_bytes(
        &self,
        method: Method,
        path: &str,
        body: Option<Body>,
    ) -> Result<BytesMut> {
        self.config
            .retry
            .run(|| async {
                let attempt = async {
                    let response = self.send(method.clone(), path, body.clone()).await?;
                    read_body(response, self.config.max_response_bytes).await
                };
                tokio::time::timeout(self.config.timeout, attempt)
                    .await
                    .unwrap_or(Err(Error::Timeout(self.config.timeout)))
            })
            .await
    }

    /// Sends JSON and returns the body as it arrives. Only failures before the
    /// body begins are retried.
    pub async fn post_stream(&self, path: &str, body: &impl Serialize) -> Result<ByteStream> {
        let body = Body::json(body, self.allow_nan)?;
        self.open_stream(Method::POST, path, Some(body)).await
    }

    /// Sends a GET and returns the body as it arrives, for example a stream
    /// of server-sent events. Only failures before the body begins are retried.
    pub async fn get_stream(&self, path: &str) -> Result<ByteStream> {
        self.open_stream(Method::GET, path, None).await
    }

    /// As [`post_stream`](Self::post_stream), with the reply's headers
    /// (lowercase names; values that are not text are left out).
    pub async fn post_stream_with_headers(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<(Vec<(String, String)>, ByteStream)> {
        let (headers, _, stream) = self.post_stream_with_attempts(path, body).await?;
        Ok((headers, stream))
    }

    /// As [`post_stream_with_headers`](Self::post_stream_with_headers), with
    /// the attempts made before the one that opened the stream (botocore's
    /// `RetryAttempts`).
    pub async fn post_stream_with_attempts(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<(Vec<(String, String)>, u32, ByteStream)> {
        let body = Body::json(body, self.allow_nan)?;
        let (response, attempts) = self.open_counted(Method::POST, path, Some(body)).await?;
        let headers = response
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        Ok((headers, attempts, self.body_stream(response)))
    }

    async fn open_stream(
        &self,
        method: Method,
        path: &str,
        body: Option<Body>,
    ) -> Result<ByteStream> {
        let response = self.open_response(method, path, body).await?;
        Ok(self.body_stream(response))
    }

    async fn open_response(
        &self,
        method: Method,
        path: &str,
        body: Option<Body>,
    ) -> Result<Response> {
        Ok(self.open_counted(method, path, body).await?.0)
    }

    async fn open_counted(
        &self,
        method: Method,
        path: &str,
        body: Option<Body>,
    ) -> Result<(Response, u32)> {
        let attempts = std::sync::atomic::AtomicU32::new(0);
        self.config
            .retry
            .run(|| async {
                let before = attempts.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                tokio::time::timeout(
                    self.config.timeout,
                    self.send(method.clone(), path, body.clone()),
                )
                .await
                .unwrap_or(Err(Error::Timeout(self.config.timeout)))
                .map(|response| (response, before))
            })
            .await
    }

    fn body_stream(&self, response: Response) -> ByteStream {
        let idle = self.config.stream_idle_timeout;
        stream::unfold(Some(response), move |state| async move {
            let mut response = state?;
            match tokio::time::timeout(idle, response.chunk()).await {
                Ok(Ok(Some(bytes))) => Some((Ok(bytes), Some(response))),
                Ok(Ok(None)) => None,
                Ok(Err(e)) => Some((Err(from_reqwest(e)), None)),
                Err(_) => Some((Err(Error::Timeout(idle)), None)),
            }
        })
        .boxed()
    }

    /// The retries of failed requests.
    pub fn retry_policy(&self) -> langchain_core::utils::RetryPolicy {
        self.config.retry
    }

    /// Largest accepted body or stream event.
    pub fn max_response_bytes(&self) -> usize {
        self.config.max_response_bytes
    }

    async fn send(&self, method: Method, path: &str, body: Option<Body>) -> Result<Response> {
        let url = format!("{}{path}", self.config.base_url.trim_end_matches('/'));
        let mut headers = self.headers.clone();
        let mut token = None;
        if let Some(credential) = &self.token {
            let secret = credential.source.token().await?;
            let value = format!("{}{}", credential.prefix, secret.expose().trim());
            let mut value = header_value(credential.name, &value)?;
            value.set_sensitive(true);
            headers.insert(HeaderName::from_static(credential.name), value);
            token = Some(secret);
        }
        if let Some(signer) = &self.signer {
            let parsed = url::Url::parse(&url)
                .map_err(|e| Error::InvalidInput(format!("request URL is not valid: {e}")))?;
            let mut list: Vec<(String, String)> = headers
                .iter()
                .filter_map(|(name, value)| {
                    Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
                })
                .collect();
            if let Some(body) = &body {
                list.push((CONTENT_TYPE.as_str().to_owned(), body.content_type.to_string()));
            }
            let payload = body.as_ref().map(|b| &b.bytes[..]).unwrap_or_default();
            let signable = SignableRequest {
                method: method.as_str(),
                url: &parsed,
                headers: &list,
                body: payload,
            };
            for (name, value) in signer.sign(&signable).await? {
                let name = HeaderName::from_bytes(name.as_bytes()).map_err(|_| {
                    Error::Config(format!("signer returned a bad header name `{name}`"))
                })?;
                let mut value = header_value(name.as_str(), &value)?;
                value.set_sensitive(true);
                headers.insert(name, value);
            }
        }
        let mut request = self.client.request(method, url).headers(headers);
        if let Some(body) = body {
            let content_type = header_value("content-type", &body.content_type)?;
            request = request.header(CONTENT_TYPE, content_type).body(body.bytes);
        }
        // The only deadline reqwest itself enforces is the connect timeout,
        // so a timeout here is one: a timeout, as `httpx.ConnectTimeout` is
        // an `httpx.TimeoutException`.
        let connect_timeout = self.config.connect_timeout;
        let response = request.send().await.map_err(|e| {
            if e.is_timeout() { Error::Timeout(connect_timeout) } else { from_reqwest(e) }
        })?;
        if response.status().is_success() {
            return Ok(response);
        }
        let (status, headers) = (response.status().as_u16(), response.headers().clone());
        let body = read_prefix(response, MAX_ERROR_BYTES).await;
        let mut secrets = self.secrets.clone();
        secrets.extend(token);
        let mut error = from_response(self.provider, status, &headers, &body, &secrets);
        if let (Some(name), Error::Provider { message, .. }) = (self.error_code_header, &mut error)
            && let Some(code) = headers.get(name).and_then(|v| v.to_str().ok())
        {
            // botocore keeps the part before `:` (`ValidationException:http://...`).
            let code = code.split(':').next().unwrap_or(code);
            *message = format!("{code}: {message}");
        }
        Err(error)
    }
}

fn header_value(name: &str, value: &str) -> Result<HeaderValue> {
    HeaderValue::from_str(value)
        .map_err(|_| Error::Config(format!("the value for header `{name}` has invalid characters")))
}

fn encode(body: &impl Serialize, allow_nan: bool) -> Result<Bytes> {
    let bytes = serde_json::to_vec(body)
        .map_err(|e| Error::InvalidInput(format!("request cannot be encoded: {e}")))?;
    // A float JSON cannot hold (read from Python's `NaN` or `Infinity`):
    // httpx encodes request bodies with `allow_nan=False`, so Python's SDKs
    // fail the same way.
    let marker = format!("\"{}\"", langchain_core::utils::python::PYTHON_FLOAT_KEY);
    if bytes.windows(marker.len()).any(|w| w == marker.as_bytes())
        && let Ok(value) = serde_json::from_slice::<serde_json::Value>(&bytes)
        && let Some(float) = first_non_finite(&value)
    {
        if allow_nan {
            let mut out = String::with_capacity(bytes.len());
            write_compact(&mut out, &value);
            return Ok(Bytes::from(out));
        }
        return Err(Error::InvalidInput(format!(
            "Out of range float values are not JSON compliant: {}",
            langchain_core::utils::python::repr_float(float)
        )));
    }
    Ok(Bytes::from(bytes))
}

/// Compact JSON with non-finite floats as `json.dumps` writes them.
fn write_compact(out: &mut String, value: &serde_json::Value) {
    if let Some(float) = langchain_core::utils::python::non_finite_float(value) {
        out.push_str(if float.is_nan() {
            "NaN"
        } else if float > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        });
        return;
    }
    match value {
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_compact(out, item);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (key, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::Value::String(key.clone()).to_string());
                out.push(':');
                write_compact(out, item);
            }
            out.push('}');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The first non-finite float of `value`, in the order `json.dumps` meets it.
fn first_non_finite(value: &serde_json::Value) -> Option<f64> {
    if let Some(float) = langchain_core::utils::python::non_finite_float(value) {
        return Some(float);
    }
    match value {
        serde_json::Value::Array(items) => items.iter().find_map(first_non_finite),
        serde_json::Value::Object(map) => map.values().find_map(first_non_finite),
        _ => None,
    }
}

pub(crate) async fn read_body(mut response: Response, max: usize) -> Result<BytesMut> {
    let too_large = || Error::LimitExceeded(format!("response is larger than {max} bytes"));
    if response.content_length().is_some_and(|n| n > max as u64) {
        return Err(too_large());
    }
    let mut body = BytesMut::new();
    while let Some(chunk) = response.chunk().await.map_err(from_reqwest)? {
        if body.len() + chunk.len() > max {
            return Err(too_large());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// Reads an error body as far as possible; the status matters more than the text.
async fn read_prefix(mut response: Response, max: usize) -> BytesMut {
    let mut body = BytesMut::new();
    while body.len() < max {
        let Ok(Some(chunk)) = response.chunk().await else { break };
        body.extend_from_slice(&chunk[..chunk.len().min(max - body.len())]);
    }
    body
}

/// Fetches `url` with a plain GET, as Python's `requests.get(url)` followed
/// by `raise_for_status()`: redirects are followed (up to 30), nothing is
/// retried, and a status of 400 or more is an error such as
/// `404 Client Error: Not Found for url: …`. `config` gives the timeouts,
/// the size limit and the TLS settings; its `base_url` is not used, and
/// unencrypted `http://` URLs are fetched as `requests` fetches them.
pub async fn download(url: &str, config: &HttpConfig) -> Result<Bytes> {
    let parsed = reqwest::Url::parse(url)
        .map_err(|e| Error::InvalidInput(format!("Invalid URL '{url}': {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(Error::InvalidInput(format!("No connection adapters were found for '{url}'")));
    }
    let mut builder = Client::builder()
        .redirect(redirect::Policy::limited(30))
        .connect_timeout(config.connect_timeout)
        .timeout(config.timeout)
        .user_agent(concat!("langchain-rust/", env!("CARGO_PKG_VERSION")));
    if config.accept_invalid_certs {
        builder = builder.tls_danger_accept_invalid_certs(true);
    }
    if let Some(pem) = &config.ca_bundle_pem {
        let certs = reqwest::Certificate::from_pem_bundle(pem).map_err(from_reqwest)?;
        builder = builder.tls_certs_only(certs);
    }
    let client = builder.build().map_err(from_reqwest)?;
    let response = client.get(parsed).send().await.map_err(from_reqwest)?;
    let status = response.status();
    if status.as_u16() >= 400 {
        let kind = if status.is_client_error() { "Client" } else { "Server" };
        let reason = status.canonical_reason().unwrap_or_default();
        return Err(Error::Provider {
            provider: "http".into(),
            status: Some(status.as_u16()),
            message: format!(
                "{} {kind} Error: {reason} for url: {}",
                status.as_u16(),
                response.url()
            ),
            retryable: false,
            retry_after: None,
        });
    }
    read_body(response, config.max_response_bytes).await.map(BytesMut::freeze)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn bodies_with_python_s_non_finite_floats_fail_as_httpx_makes_them() {
        let nan = langchain_core::utils::python::float_value(f64::NAN);
        let error = encode(&serde_json::json!({"a": [1, nan.clone()]}), false).unwrap_err();
        assert_eq!(
            error.to_string(),
            Error::InvalidInput("Out of range float values are not JSON compliant: nan".into())
                .to_string()
        );
        assert!(encode(&serde_json::json!({"$python_float": "x"}), false).is_ok());
        let body = encode(&serde_json::json!({"a": [1, nan, "s"]}), true).unwrap();
        assert_eq!(&body[..], br#"{"a":[1,NaN,"s"]}"#);
    }
}
