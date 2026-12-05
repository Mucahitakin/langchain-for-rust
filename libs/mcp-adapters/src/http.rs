//! The Streamable HTTP transport.

use std::collections::HashMap;

use langchain_core::{Error, Result, SecretString};
use reqwest::header::{HeaderName, HeaderValue};
use reqwest::redirect;
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig;
use url::{Host, Url};

use crate::config::{HttpConnection, McpLimits};

/// Builds the transport. Nothing is sent yet.
pub(crate) fn transport(
    connection: &HttpConnection,
    limits: &McpLimits,
) -> Result<StreamableHttpClientTransport<reqwest::Client>> {
    let loopback = validate(connection)?;
    let mut builder = reqwest::Client::builder()
        // Credentials must never reach another host.
        .redirect(redirect::Policy::none())
        .connect_timeout(connection.connect_timeout)
        .user_agent(concat!("langchain-rust/", env!("CARGO_PKG_VERSION")));
    if loopback {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .map_err(|e| Error::Config(format!("the HTTP client could not be created: {e}")))?;
    let mut headers = HashMap::new();
    for (name, value) in &connection.headers {
        headers.insert(header_name(name)?, header_value(name, value)?);
    }
    for (name, secret) in &connection.secret_headers {
        let mut value = header_value(name, secret.expose().trim())?;
        value.set_sensitive(true);
        headers.insert(header_name(name)?, value);
    }
    let config = StreamableHttpClientTransportConfig::with_uri(connection.url.as_str())
        .custom_headers(headers)
        .max_sse_event_size(limits.max_message_bytes)
        .max_json_response_size(limits.max_message_bytes);
    Ok(StreamableHttpClientTransport::with_client(client, config))
}

/// The secret values, to remove them from error text.
pub(crate) fn secrets(connection: &HttpConnection) -> Vec<SecretString> {
    let mut secrets = Vec::new();
    for secret in connection.secret_headers.values() {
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

/// Checks the URL and reports whether it points at this machine.
fn validate(connection: &HttpConnection) -> Result<bool> {
    // The URL itself is left out of errors because it may contain credentials.
    let url = Url::parse(&connection.url)
        .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::Config("the MCP server URL must not contain credentials".into()));
    }
    if url.fragment().is_some() {
        return Err(Error::Config("the MCP server URL must not contain a fragment".into()));
    }
    let loopback = match url.host() {
        Some(Host::Domain(name)) => name == "localhost",
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        None => return Err(Error::Config("the MCP server URL has no host".into())),
    };
    match url.scheme() {
        "https" => Ok(loopback),
        "http" if loopback || connection.allow_insecure_http => Ok(loopback),
        "http" => Err(Error::Config(
            "the MCP server URL must use https; set allow_insecure_http to accept the risk".into(),
        )),
        other => Err(Error::Config(format!("unsupported URL scheme `{other}`"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_tls_except_on_loopback() {
        let check = |url: &str| validate(&HttpConnection::new(url));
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
        let mut insecure = HttpConnection::new("http://mcp.example.com");
        insecure.allow_insecure_http = true;
        assert_eq!(validate(&insecure).ok(), Some(false));
    }

    #[test]
    fn secrets_include_the_bare_token() {
        let connection =
            HttpConnection::new("https://x").bearer_token(&SecretString::new("tok123"));
        let secrets: Vec<_> = secrets(&connection).iter().map(|s| s.expose().to_owned()).collect();
        assert_eq!(secrets, ["Bearer tok123", "tok123"]);
        assert!(!format!("{connection:?}").contains("tok123"));
    }
}
