//! Google Cloud credentials: OAuth access tokens for the Vertex AI API.

use std::fmt;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use base64::Engine as _;
use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, TokenCache, TokenSource};
use serde::Deserialize;
use serde_json::json;
use zeroize::Zeroizing;

/// The OAuth scope the tokens are requested for.
pub const CLOUD_PLATFORM_SCOPE: &str = "https://www.googleapis.com/auth/cloud-platform";

const AUTH_PROVIDER: &str = "google_auth";
const DEFAULT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
const CREDENTIALS_VARIABLE: &str = "GOOGLE_APPLICATION_CREDENTIALS";
const METADATA_HOST_VARIABLE: &str = "GCE_METADATA_HOST";
const DEFAULT_METADATA_HOST: &str = "metadata.google.internal";
const METADATA_TOKEN_PATH: &str = "/instance/service-accounts/default/token";
const JWT_BEARER_GRANT: &str = "urn:ietf:params:oauth:grant-type:jwt-bearer";
/// Tokens are renewed this long before they expire.
const REFRESH_MARGIN: Duration = Duration::from_secs(300);
/// Lifetime of signed assertions, the most Google accepts.
const ASSERTION_SECONDS: u64 = 3600;
/// Lifetime assumed when a token reply does not say.
const DEFAULT_LIFETIME: Duration = Duration::from_secs(3600);
const MAX_KEY_FILE_BYTES: u64 = 1024 * 1024;
const TOKEN_TIMEOUT: Duration = Duration::from_secs(30);

/// Where access tokens come from. Cloning is cheap and clones share the
/// cached token.
///
/// - [`from_access_token`](Self::from_access_token): a token you already
///   have, used as is and never refreshed.
/// - [`from_json`](Self::from_json) / [`from_file`](Self::from_file): a
///   service account key (`"type": "service_account"`), from which an RS256
///   assertion is signed and exchanged at the key's `token_uri`; or the
///   `authorized_user` file that `gcloud auth application-default login`
///   writes, whose refresh token is exchanged instead.
/// - [`metadata_server`](Self::metadata_server): the metadata server of
///   Compute Engine, Cloud Run, GKE and Cloud Functions.
/// - [`application_default`](Self::application_default): the first of these
///   that the environment provides.
///
/// Fetched tokens are cached until five minutes before they expire.
/// Tokens and keys are never logged and are removed from error text.
#[derive(Clone)]
pub struct GoogleCredentials {
    inner: Arc<Inner>,
}

struct Inner {
    kind: Kind,
    project_id: Option<String>,
    cache: TokenCache,
}

enum Kind {
    Static(SecretString),
    ServiceAccount(ServiceAccount),
    AuthorizedUser(AuthorizedUser),
    Metadata(HttpClient),
}

struct ServiceAccount {
    email: String,
    key_id: Option<String>,
    key: RsaKeyPair,
    /// Token endpoint, which is also the assertion's audience.
    token_uri: String,
    http: HttpClient,
    scope: String,
}

struct AuthorizedUser {
    client_id: String,
    client_secret: SecretString,
    refresh_token: SecretString,
    http: HttpClient,
}

/// The fields of the credential files this crate reads. Secrets move into
/// [`SecretString`]s right after parsing.
#[derive(Deserialize)]
struct CredentialFile {
    #[serde(rename = "type")]
    kind: Option<String>,
    project_id: Option<String>,
    quota_project_id: Option<String>,
    client_email: Option<String>,
    private_key_id: Option<String>,
    private_key: Option<String>,
    token_uri: Option<String>,
    client_id: Option<String>,
    client_secret: Option<String>,
    refresh_token: Option<String>,
}

#[derive(Deserialize)]
struct TokenReply {
    access_token: String,
    expires_in: Option<u64>,
}

impl TokenReply {
    fn into_token(self) -> Result<(SecretString, Duration)> {
        if self.access_token.trim().is_empty() {
            return Err(Error::Parse("the token endpoint returned no access token".into()));
        }
        let lifetime = self.expires_in.map_or(DEFAULT_LIFETIME, Duration::from_secs);
        Ok((SecretString::new(self.access_token), lifetime))
    }
}

impl GoogleCredentials {
    fn wrap(kind: Kind, project_id: Option<String>) -> Self {
        let inner = Inner { kind, project_id, cache: TokenCache::new(REFRESH_MARGIN) };
        Self { inner: Arc::new(inner) }
    }

    /// Requests tokens of a service account for `scopes` (joined by spaces,
    /// as `google.oauth2.service_account.Credentials.with_scopes`) instead
    /// of [`CLOUD_PLATFORM_SCOPE`]. Other kinds of credentials are returned
    /// unchanged: their scopes were fixed when they were granted. The
    /// credentials must not be shared yet (no clone of them may exist).
    pub fn with_scopes(self, scopes: &[&str]) -> Result<Self> {
        let Inner { kind, project_id, .. } = Arc::try_unwrap(self.inner).map_err(|_| {
            Error::Config("scopes can only be set on credentials that are not shared".into())
        })?;
        let kind = match kind {
            Kind::ServiceAccount(mut account) => {
                account.scope = scopes.join(" ");
                Kind::ServiceAccount(account)
            }
            other => other,
        };
        Ok(Self::wrap(kind, project_id))
    }

    /// Uses an access token you already have, for example from
    /// `gcloud auth print-access-token`. It is never refreshed, so requests
    /// fail once it expires.
    pub fn from_access_token(token: SecretString) -> Self {
        Self::wrap(Kind::Static(token), None)
    }

    /// Reads the contents of a service account key or an `authorized_user`
    /// credentials file. Parse errors never quote the input.
    pub fn from_json(json: &str) -> Result<Self> {
        let file: CredentialFile = serde_json::from_str(json).map_err(|_| {
            Error::Config("the Google credentials are not valid JSON of a known shape".into())
        })?;
        match file.kind.as_deref() {
            Some("service_account") => service_account(file),
            Some("authorized_user") => authorized_user(file),
            Some(other) => Err(Error::Config(format!(
                "Google credentials of type `{other}` are not supported; use a service account \
                 key or an authorized_user file"
            ))),
            None => Err(Error::Config("the Google credentials have no `type`".into())),
        }
    }

    /// Reads a service account key or `authorized_user` file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let unreadable = |e: std::io::Error| {
            Error::Config(format!("cannot read Google credentials file {}: {e}", path.display()))
        };
        let file = std::fs::File::open(path).map_err(unreadable)?;
        let mut contents = Zeroizing::new(String::new());
        file.take(MAX_KEY_FILE_BYTES + 1).read_to_string(&mut contents).map_err(unreadable)?;
        if contents.len() as u64 > MAX_KEY_FILE_BYTES {
            return Err(Error::Config("the Google credentials file is too large".into()));
        }
        Self::from_json(&contents)
    }

    /// Uses the metadata server at `GCE_METADATA_HOST`, or else
    /// `metadata.google.internal`. It answers only on Google Cloud.
    ///
    /// The metadata server is reached over plain HTTP on the instance's
    /// internal network, as Google's client libraries do.
    pub fn metadata_server() -> Result<Self> {
        let host = std::env::var(METADATA_HOST_VARIABLE)
            .ok()
            .map(|h| h.trim().to_owned())
            .filter(|h| !h.is_empty())
            .unwrap_or_else(|| DEFAULT_METADATA_HOST.to_owned());
        let valid = host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':' | '[' | ']'));
        if !valid {
            return Err(Error::Config(format!("{METADATA_HOST_VARIABLE} is not a host name")));
        }
        let mut config = HttpConfig::new(format!("http://{host}/computeMetadata/v1"));
        config.allow_insecure_http = true;
        Self::metadata_server_at(config)
    }

    /// Uses a metadata server at `config.base_url`, the root of its
    /// `computeMetadata/v1` API.
    pub fn metadata_server_at(mut config: HttpConfig) -> Result<Self> {
        config.timeout = config.timeout.min(TOKEN_TIMEOUT);
        let http =
            HttpClient::new(AUTH_PROVIDER, config)?.with_header("metadata-flavor", "Google")?;
        Ok(Self::wrap(Kind::Metadata(http), None))
    }

    /// Application Default Credentials: the file named by
    /// `GOOGLE_APPLICATION_CREDENTIALS`, else the file of
    /// `gcloud auth application-default login`, else the metadata server.
    pub fn application_default() -> Result<Self> {
        if let Ok(path) = std::env::var(CREDENTIALS_VARIABLE)
            && !path.trim().is_empty()
        {
            return Self::from_file(path.trim());
        }
        if let Some(path) = gcloud_file().filter(|p| p.is_file()) {
            return Self::from_file(path);
        }
        Self::metadata_server()
    }

    /// The project of a service account key (or the quota project of an
    /// `authorized_user` file), if it names one.
    pub fn project_id(&self) -> Option<&str> {
        self.inner.project_id.as_deref()
    }

    /// google-auth's `service_account_email`: the `client_email` of a
    /// service account key, the default account's email from the metadata
    /// server, `None` for other credentials.
    pub async fn service_account_email(&self) -> Result<Option<String>> {
        match &self.inner.kind {
            Kind::ServiceAccount(account) => Ok(Some(account.email.clone())),
            Kind::Metadata(http) => {
                let reply =
                    http.send_raw("GET", "/instance/service-accounts/default/email", None).await?;
                Ok(Some(String::from_utf8_lossy(&reply.body).trim().to_owned()))
            }
            _ => Ok(None),
        }
    }

    /// Returns a valid access token, fetching a new one when the cached
    /// token is about to expire.
    pub async fn access_token(&self) -> Result<SecretString> {
        match &self.inner.kind {
            Kind::Static(token) => Ok(token.clone()),
            _ => self.inner.cache.get_or_fetch(|| self.fetch()).await,
        }
    }

    async fn fetch(&self) -> Result<(SecretString, Duration)> {
        let reply: TokenReply = match &self.inner.kind {
            Kind::Static(token) => return Ok((token.clone(), DEFAULT_LIFETIME)),
            Kind::ServiceAccount(account) => {
                let assertion = account.assertion()?;
                let http = account.http.clone().with_redacted(&assertion);
                let fields = [("grant_type", JWT_BEARER_GRANT), ("assertion", assertion.expose())];
                http.post_form("", &fields).await?
            }
            Kind::AuthorizedUser(user) => {
                let fields = [
                    ("grant_type", "refresh_token"),
                    ("client_id", user.client_id.as_str()),
                    ("client_secret", user.client_secret.expose()),
                    ("refresh_token", user.refresh_token.expose()),
                ];
                user.http.post_form("", &fields).await?
            }
            Kind::Metadata(http) => http.get_json(METADATA_TOKEN_PATH).await?,
        };
        reply.into_token()
    }
}

#[async_trait]
impl TokenSource for GoogleCredentials {
    async fn token(&self) -> Result<SecretString> {
        self.access_token().await
    }
}

impl fmt::Debug for GoogleCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let kind = match &self.inner.kind {
            Kind::Static(_) => "access_token",
            Kind::ServiceAccount(_) => "service_account",
            Kind::AuthorizedUser(_) => "authorized_user",
            Kind::Metadata(_) => "metadata_server",
        };
        f.debug_struct("GoogleCredentials")
            .field("kind", &kind)
            .field("project_id", &self.inner.project_id)
            .finish_non_exhaustive()
    }
}

impl ServiceAccount {
    /// A signed JWT that asks for a token with [`CLOUD_PLATFORM_SCOPE`].
    fn assertion(&self) -> Result<SecretString> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|_| Error::Config("the system clock is before 1970".into()))?
            .as_secs();
        let header = match &self.key_id {
            Some(kid) => json!({"alg": "RS256", "typ": "JWT", "kid": kid}),
            None => json!({"alg": "RS256", "typ": "JWT"}),
        };
        let claims = json!({
            "iss": self.email,
            "scope": self.scope,
            "aud": self.token_uri,
            "iat": now,
            "exp": now + ASSERTION_SECONDS,
        });
        let input = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header.to_string()),
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let mut signature = vec![0; self.key.public_modulus_len()];
        self.key
            .sign(&RSA_PKCS1_SHA256, &SystemRandom::new(), input.as_bytes(), &mut signature)
            .map_err(|_| Error::Config("signing the service account assertion failed".into()))?;
        Ok(SecretString::new(format!("{input}.{}", URL_SAFE_NO_PAD.encode(signature))))
    }
}

fn required(value: Option<String>, field: &str) -> Result<String> {
    value
        .filter(|v| !v.trim().is_empty())
        .ok_or_else(|| Error::Config(format!("the Google credentials have no `{field}`")))
}

/// A client for a token endpoint, which must use TLS (or be on this machine).
fn token_client(token_uri: &str) -> Result<HttpClient> {
    let mut config = HttpConfig::new(token_uri);
    config.timeout = TOKEN_TIMEOUT;
    HttpClient::new(AUTH_PROVIDER, config)
}

fn service_account(file: CredentialFile) -> Result<GoogleCredentials> {
    let email = required(file.client_email, "client_email")?;
    let pem = Zeroizing::new(required(file.private_key, "private_key")?);
    let der = pkcs8_der(&pem)?;
    let key = RsaKeyPair::from_pkcs8(&der).map_err(|_| {
        Error::Config("the service account's private_key is not an RSA PKCS#8 key".into())
    })?;
    let token_uri = file
        .token_uri
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_TOKEN_URI.to_owned());
    let http = token_client(&token_uri)?;
    let account = ServiceAccount {
        email,
        key_id: file.private_key_id,
        key,
        token_uri,
        http,
        scope: CLOUD_PLATFORM_SCOPE.to_owned(),
    };
    Ok(GoogleCredentials::wrap(Kind::ServiceAccount(account), file.project_id))
}

fn authorized_user(file: CredentialFile) -> Result<GoogleCredentials> {
    let client_id = required(file.client_id, "client_id")?;
    let client_secret = SecretString::new(required(file.client_secret, "client_secret")?);
    let refresh_token = SecretString::new(required(file.refresh_token, "refresh_token")?);
    let token_uri = file
        .token_uri
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_TOKEN_URI.to_owned());
    let http =
        token_client(&token_uri)?.with_redacted(&client_secret).with_redacted(&refresh_token);
    let user = AuthorizedUser { client_id, client_secret, refresh_token, http };
    Ok(GoogleCredentials::wrap(Kind::AuthorizedUser(user), file.quota_project_id))
}

/// The DER bytes of a `-----BEGIN PRIVATE KEY-----` PEM block.
fn pkcs8_der(pem: &str) -> Result<Zeroizing<Vec<u8>>> {
    let not_pem = || Error::Config("the service account's private_key is not a PEM key".into());
    // Keys pasted into environment variables sometimes keep `\n` escapes.
    let pem = Zeroizing::new(pem.replace("\\n", "\n"));
    let body = pem
        .trim()
        .strip_prefix("-----BEGIN PRIVATE KEY-----")
        .and_then(|rest| rest.strip_suffix("-----END PRIVATE KEY-----"))
        .ok_or_else(not_pem)?;
    let compact: Zeroizing<String> =
        Zeroizing::new(body.chars().filter(|c| !c.is_ascii_whitespace()).collect());
    STANDARD.decode(compact.as_bytes()).map(Zeroizing::new).map_err(|_| not_pem())
}

/// Where `gcloud auth application-default login` writes its file.
fn gcloud_file() -> Option<PathBuf> {
    const FILE: &str = "application_default_credentials.json";
    if let Ok(dir) = std::env::var("CLOUDSDK_CONFIG")
        && !dir.trim().is_empty()
    {
        return Some(Path::new(dir.trim()).join(FILE));
    }
    if cfg!(windows) {
        let appdata = std::env::var_os("APPDATA")?;
        Some(Path::new(&appdata).join("gcloud").join(FILE))
    } else {
        let home = std::env::var_os("HOME")?;
        Some(Path::new(&home).join(".config").join("gcloud").join(FILE))
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn errors_never_quote_the_key() {
        let json = r#"{"type": "service_account", "client_email": "a@b", "private_key": "-----BEGIN PRIVATE KEY-----\nc2VjcmV0LWtleS1ieXRlcw==\n-----END PRIVATE KEY-----\n"}"#;
        let error = GoogleCredentials::from_json(json).unwrap_err().to_string();
        assert!(!error.contains("c2VjcmV0"), "{error}");
        let error = GoogleCredentials::from_json(r#"{"private_key": 5, "x": "c2VjcmV0"}"#)
            .unwrap_err()
            .to_string();
        assert!(!error.contains("c2VjcmV0"), "{error}");
        let debug = format!("{:?}", GoogleCredentials::from_access_token("ya29.secret".into()));
        assert!(!debug.contains("ya29"), "{debug}");
    }
}
