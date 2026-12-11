//! The Streamable HTTP transport.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use futures::stream::BoxStream;
use langchain_core::{Error, Result, SecretString};
use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
use reqwest::redirect;
use rmcp::model::ClientJsonRpcMessage;
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::{
    SseError, StreamableHttpClient, StreamableHttpClientTransportConfig, StreamableHttpError,
    StreamableHttpPostResponse, StreamableHttpResponseLimits,
};
use url::{Host, Url};

use crate::config::{AuthChallenge, HttpClientFactory, HttpConnection, McpAuth, McpLimits};

/// Builds the transport. Nothing is sent yet. `auth` are the headers of
/// [`McpAuth`](crate::McpAuth) for this session.
pub(crate) fn transport(
    connection: &HttpConnection,
    auth: &BTreeMap<String, SecretString>,
    limits: &McpLimits,
    armed: Arc<AtomicBool>,
) -> Result<StreamableHttpClientTransport<AuthClient>> {
    let loopback = validate(&connection.url, connection.allow_insecure_http)?;
    let client =
        client(connection.connect_timeout, loopback, connection.http_client_factory.as_ref())?;
    // With a provider, its headers go with each request (below); without
    // one they are fixed.
    let fixed = if connection.auth.is_some() { &BTreeMap::new() } else { auth };
    let headers = header_map(&connection.headers, &connection.secret_headers, fixed)?;
    let headers: HashMap<HeaderName, HeaderValue> =
        headers.into_iter().filter_map(|(k, v)| Some((k?, v))).collect();
    let config = StreamableHttpClientTransportConfig::with_uri(connection.url.as_str())
        .custom_headers(headers)
        .max_sse_event_size(limits.max_message_bytes)
        .max_json_response_size(limits.max_message_bytes);
    let client = AuthClient {
        inner: client,
        auth: connection.auth.clone(),
        server_url: connection.url.clone(),
        armed,
    };
    Ok(StreamableHttpClientTransport::with_client(client, config))
}

/// The HTTP client of a Streamable HTTP session with an [`McpAuth`]: like
/// an `httpx.Auth` flow, it asks the provider for headers before every
/// request and, once the session is open, lets it react to a refusal (401,
/// or 403) and sends the request once more with the new credentials. While
/// the session is being opened a refusal is left to the session, which then
/// starts over.
#[derive(Clone)]
pub(crate) struct AuthClient {
    inner: reqwest::Client,
    auth: Option<Arc<dyn McpAuth>>,
    server_url: String,
    armed: Arc<AtomicBool>,
}

type HttpError = StreamableHttpError<reqwest::Error>;

impl AuthClient {
    /// The request's headers with the provider's credentials.
    async fn with_auth(
        &self,
        mut headers: HashMap<HeaderName, HeaderValue>,
    ) -> std::result::Result<HashMap<HeaderName, HeaderValue>, HttpError> {
        let Some(auth) = &self.auth else { return Ok(headers) };
        let version = headers
            .iter()
            .find(|(name, _)| name.as_str().eq_ignore_ascii_case("mcp-protocol-version"))
            .and_then(|(_, value)| value.to_str().ok())
            .map(str::to_owned);
        let credentials = auth
            .request_headers(version.as_deref())
            .await
            .map_err(|e| StreamableHttpError::UnexpectedServerResponse(e.to_string().into()))?;
        let map = header_map(&BTreeMap::new(), &BTreeMap::new(), &credentials)
            .map_err(|e| StreamableHttpError::UnexpectedServerResponse(e.to_string().into()))?;
        for (name, value) in map {
            if let Some(name) = name {
                headers.insert(name, value);
            }
        }
        Ok(headers)
    }

    /// The refusal of an open session in this result, if any.
    fn challenge<T>(&self, result: &std::result::Result<T, HttpError>) -> Option<AuthChallenge> {
        self.auth.as_ref()?;
        if !self.armed.load(Ordering::Acquire) {
            return None;
        }
        let Err(error) = result else { return None };
        let (status, www_authenticate) = match error {
            StreamableHttpError::AuthRequired(e) => (401, e.www_authenticate_header.clone()),
            StreamableHttpError::InsufficientScope(e) => (403, e.www_authenticate_header.clone()),
            // A refusal without a challenge.
            StreamableHttpError::UnexpectedServerResponse(text) if text.starts_with("HTTP 401") => {
                (401, String::new())
            }
            StreamableHttpError::UnexpectedServerResponse(text) if text.starts_with("HTTP 403") => {
                (403, String::new())
            }
            _ => return None,
        };
        Some(AuthChallenge { server_url: self.server_url.clone(), status, www_authenticate })
    }

    /// Whether the provider renewed its credentials after `challenge`; an
    /// error of its flow fails the request, as the SDK re-raises it.
    async fn renew(&self, challenge: AuthChallenge) -> std::result::Result<bool, HttpError> {
        let Some(auth) = &self.auth else { return Ok(false) };
        auth.on_unauthorized(&challenge).await.map_err(|e| {
            tracing::error!("OAuth flow error: {e}");
            StreamableHttpError::UnexpectedServerResponse(e.to_string().into())
        })
    }
}

impl StreamableHttpClient for AuthClient {
    type Error = reqwest::Error;

    fn post_message(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<Output = std::result::Result<StreamableHttpPostResponse, HttpError>> + Send + '_
    {
        self.post_message_with_response_limits(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            StreamableHttpResponseLimits::default(),
        )
    }

    fn post_message_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<Output = std::result::Result<StreamableHttpPostResponse, HttpError>> + Send + '_
    {
        self.post_message_with_response_limits(
            uri,
            message,
            session_id,
            auth_header,
            custom_headers,
            sse_limits(max_sse_event_size),
        )
    }

    // Spelled out so that the future is required to be `Send`.
    #[allow(clippy::manual_async_fn)]
    fn post_message_with_response_limits(
        &self,
        uri: Arc<str>,
        message: ClientJsonRpcMessage,
        session_id: Option<Arc<str>>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        limits: StreamableHttpResponseLimits,
    ) -> impl Future<Output = std::result::Result<StreamableHttpPostResponse, HttpError>> + Send + '_
    {
        async move {
            let headers = self.with_auth(custom_headers.clone()).await?;
            let first = self
                .inner
                .post_message_with_response_limits(
                    uri.clone(),
                    message.clone(),
                    session_id.clone(),
                    auth_header.clone(),
                    headers,
                    limits,
                )
                .await;
            let Some(challenge) = self.challenge(&first) else { return first };
            if !self.renew(challenge).await? {
                return first;
            }
            let headers = self.with_auth(custom_headers).await?;
            self.inner
                .post_message_with_response_limits(
                    uri,
                    message,
                    session_id,
                    auth_header,
                    headers,
                    limits,
                )
                .await
        }
    }

    // Spelled out so that the future is required to be `Send`.
    #[allow(clippy::manual_async_fn)]
    fn delete_session(
        &self,
        uri: Arc<str>,
        session_id: Arc<str>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<Output = std::result::Result<(), HttpError>> + Send + '_ {
        async move {
            let headers = self.with_auth(custom_headers.clone()).await?;
            let first = self
                .inner
                .delete_session(uri.clone(), session_id.clone(), auth_header.clone(), headers)
                .await;
            let Some(challenge) = self.challenge(&first) else { return first };
            if !self.renew(challenge).await? {
                return first;
            }
            let headers = self.with_auth(custom_headers).await?;
            self.inner.delete_session(uri, session_id, auth_header, headers).await
        }
    }

    fn get_stream(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
    ) -> impl Future<Output = std::result::Result<BoxStream<'static, SseItem>, HttpError>> + Send + '_
    {
        self.get_stream_with_max_sse_event_size(
            uri,
            session_id,
            last_event_id,
            auth_header,
            custom_headers,
            StreamableHttpResponseLimits::default().max_sse_event_size,
        )
    }

    // Spelled out so that the future is required to be `Send`.
    #[allow(clippy::manual_async_fn)]
    fn get_stream_with_max_sse_event_size(
        &self,
        uri: Arc<str>,
        session_id: Option<Arc<str>>,
        last_event_id: Option<String>,
        auth_header: Option<String>,
        custom_headers: HashMap<HeaderName, HeaderValue>,
        max_sse_event_size: usize,
    ) -> impl Future<Output = std::result::Result<BoxStream<'static, SseItem>, HttpError>> + Send + '_
    {
        async move {
            let headers = self.with_auth(custom_headers.clone()).await?;
            let first = self
                .inner
                .get_stream_with_max_sse_event_size(
                    uri.clone(),
                    session_id.clone(),
                    last_event_id.clone(),
                    auth_header.clone(),
                    headers,
                    max_sse_event_size,
                )
                .await;
            let Some(challenge) = self.challenge(&first) else { return first };
            if !self.renew(challenge).await? {
                return first;
            }
            let headers = self.with_auth(custom_headers).await?;
            self.inner
                .get_stream_with_max_sse_event_size(
                    uri,
                    session_id,
                    last_event_id,
                    auth_header,
                    headers,
                    max_sse_event_size,
                )
                .await
        }
    }
}

type SseItem = std::result::Result<sse_stream::Sse, SseError>;

fn sse_limits(max_sse_event_size: usize) -> StreamableHttpResponseLimits {
    let mut limits = StreamableHttpResponseLimits::default();
    limits.max_sse_event_size = max_sse_event_size;
    limits
}

/// The HTTP client of a connection: no redirects whatever the factory set,
/// no proxy for loopback addresses.
pub(crate) fn client(
    connect_timeout: Duration,
    loopback: bool,
    factory: Option<&HttpClientFactory>,
) -> Result<reqwest::Client> {
    let mut builder = reqwest::Client::builder()
        .connect_timeout(connect_timeout)
        .user_agent(concat!("langchain-rust/", env!("CARGO_PKG_VERSION")));
    if loopback {
        builder = builder.no_proxy();
    }
    if let Some(factory) = factory {
        builder = factory.apply(builder);
    }
    // Credentials must never reach another host.
    builder
        .redirect(redirect::Policy::none())
        .build()
        .map_err(|e| Error::Config(format!("the HTTP client could not be created: {e}")))
}

/// The headers of every request; secret values are marked sensitive, and
/// the headers of `auth` replace those of the same name.
pub(crate) fn header_map(
    headers: &BTreeMap<String, String>,
    secret_headers: &BTreeMap<String, SecretString>,
    auth: &BTreeMap<String, SecretString>,
) -> Result<HeaderMap> {
    let mut map = HeaderMap::new();
    for (name, value) in headers {
        map.insert(header_name(name)?, header_value(name, value)?);
    }
    for (name, secret) in secret_headers.iter().chain(auth) {
        let mut value = header_value(name, secret.expose().trim())?;
        value.set_sensitive(true);
        map.insert(header_name(name)?, value);
    }
    Ok(map)
}

/// The secret values, to remove them from error text.
pub(crate) fn secrets<'a>(
    secret_headers: impl IntoIterator<Item = &'a SecretString>,
) -> Vec<SecretString> {
    let mut secrets = Vec::new();
    for secret in secret_headers {
        let value = secret.expose().trim();
        secrets.push(SecretString::new(value));
        // Also the token alone, in case a server echoes it without the scheme.
        if let Some((_, token)) = value.split_once(' ') {
            secrets.push(SecretString::new(token.trim()));
        }
    }
    secrets.retain(|s| s.expose().len() >= 4);
    secrets
}

fn header_name(name: &str) -> Result<HeaderName> {
    HeaderName::from_bytes(name.as_bytes())
        .map_err(|_| Error::Config(format!("`{name}` is not a valid header name")))
}

fn header_value(name: &str, value: &str) -> Result<HeaderValue> {
    HeaderValue::from_str(value)
        .map_err(|_| Error::Config(format!("the value for header `{name}` has invalid characters")))
}

/// Checks an HTTP URL and reports whether it points at this machine.
pub(crate) fn validate(url: &str, allow_insecure: bool) -> Result<bool> {
    validate_url(url, allow_insecure, "https", "http")
}

/// Checks a URL: no credentials or fragment, `secure` as scheme, or
/// `insecure` for loopback addresses or when allowed. Reports whether it
/// points at this machine.
pub(crate) fn validate_url(
    url: &str,
    allow_insecure: bool,
    secure: &str,
    insecure: &str,
) -> Result<bool> {
    // The URL itself is left out of errors because it may contain credentials.
    let url = Url::parse(url)
        .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Config("the MCP server URL must not contain credentials".into()));
    }
    if url.fragment().is_some() {
        return Err(Error::Config("the MCP server URL must not contain a fragment".into()));
    }
    let loopback = is_loopback(&url)?;
    match url.scheme() {
        scheme if scheme == secure => Ok(loopback),
        scheme if scheme == insecure && (loopback || allow_insecure) => Ok(loopback),
        scheme if scheme == insecure => Err(Error::Config(format!(
            "the MCP server URL must use {secure}; allow insecure connections to accept the risk"
        ))),
        other => Err(Error::Config(format!("unsupported URL scheme `{other}`"))),
    }
}

/// Whether the host of `url` is this machine.
pub(crate) fn is_loopback(url: &Url) -> Result<bool> {
    match url.host() {
        Some(Host::Domain(name)) => Ok(name == "localhost"),
        Some(Host::Ipv4(ip)) => Ok(ip.is_loopback()),
        Some(Host::Ipv6(ip)) => Ok(ip.is_loopback()),
        None => Err(Error::Config("the MCP server URL has no host".into())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_tls_except_on_loopback() {
        let check = |url: &str| validate(url, false);
        for good in [
            "https://mcp.example.com/mcp",
            "http://localhost:1/mcp",
            "http://127.0.0.1",
            "http://[::1]:2",
        ] {
            assert!(check(good).is_ok(), "{good}");
        }
        for bad in [
            "http://mcp.example.com",
            "http://localhost.evil.com",
            "http://localhost@evil.com",
            "https://user:pw@example.com",
            "https://example.com/#x",
            "file:///etc/passwd",
            "nonsense",
        ] {
            assert!(check(bad).is_err(), "{bad}");
        }
        assert_eq!(validate("http://mcp.example.com", true).ok(), Some(false));
        assert!(validate_url("ws://localhost:1/ws", false, "wss", "ws").is_ok());
        assert!(validate_url("ws://example.com/ws", false, "wss", "ws").is_err());
        assert!(validate_url("https://example.com/ws", false, "wss", "ws").is_err());
    }

    #[test]
    fn secrets_include_the_bare_token() {
        let connection =
            HttpConnection::new("https://x").bearer_token(&SecretString::new("tok123"));
        let secrets: Vec<_> = secrets(connection.secret_headers.values())
            .iter()
            .map(|s| s.expose().to_owned())
            .collect();
        assert_eq!(secrets, ["Bearer tok123", "tok123"]);
        assert!(!format!("{connection:?}").contains("tok123"));
    }
}
