//! Client settings.

use std::time::Duration;

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result};
use url::{Host, Url};

/// Limits and endpoint of an [`HttpClient`](crate::HttpClient).
#[derive(Debug, Clone)]
pub struct HttpConfig {
    /// Endpoint prefix, without a trailing path such as `/chat/completions`.
    pub base_url: String,
    /// Deadline for one complete attempt, or for the headers of a stream.
    pub timeout: Duration,
    /// Deadline for connecting.
    pub connect_timeout: Duration,
    /// Longest silence allowed inside a stream.
    pub stream_idle_timeout: Duration,
    /// Largest accepted response body, or single stream event, in bytes.
    pub max_response_bytes: usize,
    /// Retries for requests that failed before any output arrived.
    pub retry: RetryPolicy,
    /// Allows unencrypted HTTP to other machines. Keys and prompts are then
    /// readable on the network, so use it only on one you trust.
    pub allow_insecure_http: bool,
    /// Accepts any TLS certificate, as Python's `verify=False`: anyone on the
    /// network can then read and change the traffic.
    pub accept_invalid_certs: bool,
    /// The only trusted root certificates, as PEM, as Python's `verify=` with
    /// the path of a CA bundle. `None` uses the built-in roots.
    pub ca_bundle_pem: Option<Vec<u8>>,
}

impl HttpConfig {
    /// Creates a configuration with safe defaults.
    pub fn new(base_url: impl Into<String>) -> Self {
        Self {
            base_url: base_url.into(),
            timeout: Duration::from_secs(600),
            connect_timeout: Duration::from_secs(10),
            stream_idle_timeout: Duration::from_secs(300),
            max_response_bytes: 64 * 1024 * 1024,
            retry: RetryPolicy::default(),
            allow_insecure_http: false,
            accept_invalid_certs: false,
            ca_bundle_pem: None,
        }
    }

    /// Checks the URL and reports whether it points at this machine.
    pub(crate) fn validate(&self) -> Result<bool> {
        // The URL itself is left out of errors because it may contain credentials.
        let url = Url::parse(&self.base_url)
            .map_err(|e| Error::Config(format!("base_url is not a valid URL: {e}")))?;
        if !url.username().is_empty() || url.password().is_some() {
            return Err(Error::Config("base_url must not contain credentials".into()));
        }
        if url.query().is_some() || url.fragment().is_some() {
            return Err(Error::Config("base_url must not contain a query or fragment".into()));
        }
        let loopback = match url.host() {
            Some(Host::Domain(name)) => name == "localhost",
            Some(Host::Ipv4(ip)) => ip.is_loopback(),
            Some(Host::Ipv6(ip)) => ip.is_loopback(),
            None => return Err(Error::Config("base_url has no host".into())),
        };
        match url.scheme() {
            "https" => Ok(loopback),
            "http" if loopback || self.allow_insecure_http => Ok(loopback),
            "http" => Err(Error::Config(
                "base_url must use https; set allow_insecure_http to accept the risk".into(),
            )),
            other => Err(Error::Config(format!("unsupported URL scheme `{other}`"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_tls_except_on_loopback() {
        let check = |url: &str| HttpConfig::new(url).validate();
        for good in [
            "https://api.example.com/v1",
            "http://localhost:1",
            "http://127.0.0.1",
            "http://[::1]:2",
        ] {
            assert!(check(good).is_ok(), "{good}");
        }
        for bad in [
            "http://api.example.com",
            "http://localhost.evil.com",
            "http://127.0.0.1.evil.com",
            "http://localhost@evil.com",
            "https://user:pw@example.com",
            "https://example.com?x=1",
            "file:///etc/passwd",
            "nonsense",
        ] {
            assert!(check(bad).is_err(), "{bad}");
        }
    }
}
