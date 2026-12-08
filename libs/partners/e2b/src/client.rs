//! Sandbox lifecycle through the E2B API.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::sandbox::E2BRunner;
use crate::{DEFAULT_DOMAIN, DEFAULT_TEMPLATE, ENVD_PORT};

pub(crate) const PROVIDER: &str = "e2b";

/// Domains whose sandboxes are reached through `sandbox.<domain>` with
/// routing headers, as in the Python SDK.
const SUPPORTED_DOMAINS: [&str; 7] = [
    "e2b.app",
    "e2b.dev",
    "e2b.pro",
    "e2b-staging.dev",
    "e2b-tango.dev",
    "e2b-juliett.dev",
    "foxtrot-2.e2b.dev",
];

/// Credentials and endpoints of E2B, like `ConnectionConfig` of the Python
/// SDK.
#[derive(Clone)]
pub struct E2BConfig {
    /// API key, sent in `X-API-Key`.
    pub api_key: SecretString,
    /// Domain of the API and the sandboxes; [`DEFAULT_DOMAIN`] by default.
    pub domain: String,
    /// API endpoint; `https://api.<domain>` if `None`.
    pub api_url: Option<String>,
    /// Endpoint of `envd` for every sandbox, instead of the one derived from
    /// the domain. For tests and self-hosted setups.
    pub sandbox_url: Option<String>,
    /// Limits and retries of API requests (its `base_url` is replaced by the
    /// API endpoint). Retries are off by default, so that a creation is
    /// never sent twice.
    pub http: HttpConfig,
}

impl E2BConfig {
    /// Uses `api_key` with the default domain.
    pub fn new(api_key: SecretString) -> Self {
        let mut http = HttpConfig::new(format!("https://api.{DEFAULT_DOMAIN}"));
        http.retry = RetryPolicy::none();
        http.timeout = Duration::from_secs(60);
        Self { api_key, domain: DEFAULT_DOMAIN.into(), api_url: None, sandbox_url: None, http }
    }

    /// Reads `E2B_API_KEY`, `E2B_DOMAIN`, `E2B_API_URL` and `E2B_SANDBOX_URL`.
    pub fn from_env() -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let key = var("E2B_API_KEY")
            .ok_or_else(|| Error::Config("No E2B API key found. Set E2B_API_KEY.".into()))?;
        let mut config = Self::new(SecretString::new(key));
        if let Some(domain) = var("E2B_DOMAIN") {
            config.domain = domain;
        }
        config.api_url = var("E2B_API_URL");
        config.sandbox_url = var("E2B_SANDBOX_URL");
        Ok(config)
    }
}

/// Options of a new sandbox.
#[derive(Debug, Clone, Default)]
pub struct CreateSandbox {
    /// Template; [`DEFAULT_TEMPLATE`] if `None`.
    pub template: Option<String>,
    /// Time to live of the sandbox; E2B's default (300 seconds) if `None`.
    pub timeout: Option<Duration>,
    /// Metadata.
    pub metadata: BTreeMap<String, String>,
    /// Environment variables.
    pub env_vars: BTreeMap<String, String>,
    /// Whether the sandbox may reach the internet; E2B's default if `None`.
    pub allow_internet_access: Option<bool>,
}

/// A running sandbox as the API describes it.
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SandboxInfo {
    /// Id.
    #[serde(rename = "sandboxID")]
    pub sandbox_id: String,
    /// Template.
    #[serde(rename = "templateID", default)]
    pub template_id: Option<String>,
    /// Version of `envd` in the sandbox.
    #[serde(default)]
    pub envd_version: Option<String>,
    /// Domain of the sandbox, if not the configured one.
    #[serde(default)]
    pub domain: Option<String>,
    #[serde(default)]
    envd_access_token: Option<String>,
}

impl fmt::Debug for SandboxInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SandboxInfo")
            .field("sandbox_id", &self.sandbox_id)
            .field("template_id", &self.template_id)
            .field("envd_version", &self.envd_version)
            .field("domain", &self.domain)
            .finish_non_exhaustive()
    }
}

/// A client of the E2B API. Cloning is cheap.
#[derive(Clone)]
pub struct E2B {
    api: HttpClient,
    config: E2BConfig,
}

impl fmt::Debug for E2B {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("E2B").field("domain", &self.config.domain).finish_non_exhaustive()
    }
}

impl E2B {
    /// Creates a client.
    pub fn new(config: E2BConfig) -> Result<Self> {
        if config.api_key.expose().trim().is_empty() {
            return Err(Error::Config("No E2B API key found. Set E2B_API_KEY.".into()));
        }
        let mut http = config.http.clone();
        http.base_url =
            config.api_url.clone().unwrap_or_else(|| format!("https://api.{}", config.domain));
        let api = HttpClient::new(PROVIDER, http)?.with_secret("x-api-key", "", &config.api_key)?;
        Ok(Self { api, config })
    }

    /// Creates a client from the environment; see [`E2BConfig::from_env`].
    pub fn from_env() -> Result<Self> {
        Self::new(E2BConfig::from_env()?)
    }

    /// Creates a sandbox.
    pub async fn create(&self, params: &CreateSandbox) -> Result<SandboxInfo> {
        let mut body = Map::new();
        let template = params.template.as_deref().unwrap_or(DEFAULT_TEMPLATE);
        body.insert("templateID".into(), json!(template));
        if let Some(timeout) = params.timeout {
            body.insert("timeout".into(), json!(timeout.as_secs()));
        }
        body.insert("metadata".into(), json!(params.metadata));
        body.insert("envVars".into(), json!(params.env_vars));
        if let Some(allow) = params.allow_internet_access {
            body.insert("allow_internet_access".into(), json!(allow));
        }
        self.api.post_json("/v2/sandboxes", &Value::Object(body)).await
    }

    /// Connects to a running or paused sandbox, extending its time to live
    /// to `timeout` from now.
    pub async fn connect(&self, sandbox_id: &str, timeout: Duration) -> Result<SandboxInfo> {
        let path = format!("/sandboxes/{}/connect", encode(sandbox_id));
        self.api.post_json(&path, &json!({"timeout": timeout.as_secs()})).await
    }

    /// Kills a sandbox.
    pub async fn kill(&self, sandbox_id: &str) -> Result<()> {
        let path = format!("/sandboxes/{}", encode(sandbox_id));
        self.api.send_raw("DELETE", &path, None).await.map(drop)
    }

    /// A runner for a sandbox.
    pub fn runner(&self, info: &SandboxInfo) -> Result<E2BRunner> {
        let domain = info.domain.as_deref().unwrap_or(&self.config.domain);
        let id = &info.sandbox_id;
        let base = match &self.config.sandbox_url {
            Some(url) => url.clone(),
            None if SUPPORTED_DOMAINS.contains(&domain) => format!("https://sandbox.{domain}"),
            None => format!("https://{ENVD_PORT}-{id}.{domain}"),
        };
        let envd = |timeout: Duration| -> Result<HttpClient> {
            let mut config = self.config.http.clone();
            config.base_url = base.clone();
            config.timeout = timeout;
            config.retry = RetryPolicy::none();
            let mut client = HttpClient::new(PROVIDER, config)?
                .with_header("e2b-sandbox-id", id)?
                .with_header("e2b-sandbox-port", &ENVD_PORT.to_string())?;
            if let Some(token) = info.envd_access_token.as_deref().filter(|t| !t.is_empty()) {
                client = client.with_secret("x-access-token", "", &SecretString::new(token))?;
            }
            Ok(client)
        };
        // Envd before 0.4.0 has no default user, so the SDK names one.
        let user = info
            .envd_version
            .as_deref()
            .is_some_and(|version| older_than(version, (0, 4, 0)))
            .then(|| "user".to_owned());
        Ok(E2BRunner::new(
            id.clone(),
            // Commands are bounded by their own timeout.
            envd(Duration::from_secs(7 * 24 * 60 * 60))?,
            envd(Duration::from_secs(600))?,
            user,
        ))
    }
}

/// Whether a version such as `0.3.1` is older than `than`; unknown
/// versions count as new.
fn older_than(version: &str, than: (u64, u64, u64)) -> bool {
    let mut parts = version.trim_start_matches('v').split(['.', '-', '+']);
    let mut next = || parts.next().and_then(|part| part.parse::<u64>().ok());
    match (next(), next(), next()) {
        (Some(major), Some(minor), patch) => (major, minor, patch.unwrap_or(0)) < than,
        _ => false,
    }
}

/// Percent-encodes text for a URL path segment or query value.
pub(crate) fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions() {
        assert!(older_than("0.3.9", (0, 4, 0)));
        assert!(!older_than("0.4.0", (0, 4, 0)));
        assert!(!older_than("1.0", (0, 4, 0)));
        assert!(!older_than("dev", (0, 4, 0)));
        assert_eq!(encode("/a b"), "%2Fa%20b");
    }
}
