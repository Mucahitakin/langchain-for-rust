//! Authentication shared by the Confluence and Jira loaders.

use std::fmt;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};

/// How the Confluence and Jira loaders authenticate.
///
/// Atlassian Cloud takes an account's email address and an API token
/// ([`basic`](Self::basic)), sent as HTTP Basic credentials. Confluence
/// Data Center and Server take a personal access token, and Atlassian
/// Cloud an OAuth 2.0 access token, both as a bearer token
/// ([`bearer`](Self::bearer)). Secrets are removed from errors and left out
/// of `Debug`.
#[derive(Clone)]
pub struct AtlassianAuth(Inner);

#[derive(Clone)]
enum Inner {
    Basic { username: String, token: SecretString },
    Bearer(SecretString),
}

impl fmt::Debug for AtlassianAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Inner::Basic { username, .. } => {
                f.debug_struct("Basic").field("username", username).finish_non_exhaustive()
            }
            Inner::Bearer(_) => f.write_str("Bearer(..)"),
        }
    }
}

impl AtlassianAuth {
    /// Basic credentials: the account's email address (or user name) and
    /// an API token.
    pub fn basic(username: impl Into<String>, api_token: SecretString) -> Self {
        Self(Inner::Basic { username: username.into(), token: api_token })
    }

    /// A bearer token: a personal access token (Data Center and Server) or
    /// an OAuth 2.0 access token (Cloud).
    pub fn bearer(token: SecretString) -> Self {
        Self(Inner::Bearer(token))
    }

    /// A JSON client for `config` with these credentials.
    pub(crate) fn client(&self, provider: &'static str, config: HttpConfig) -> Result<HttpClient> {
        let client =
            HttpClient::new(provider, config)?.with_header("accept", "application/json")?;
        match &self.0 {
            Inner::Basic { username, token } => {
                if username.contains(':') {
                    return Err(Error::Config(
                        "the Atlassian user name must not contain `:`".into(),
                    ));
                }
                let encoded = STANDARD.encode(format!("{username}:{}", token.expose().trim()));
                client
                    .with_secret("authorization", "Basic ", &SecretString::new(encoded))
                    .map(|client| client.with_redacted(token))
            }
            Inner::Bearer(token) => client.with_secret("authorization", "Bearer ", token),
        }
    }
}
