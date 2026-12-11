//! Bearer tokens for gateway calls, like the Python SDK's token providers:
//! a fixed token, the CLI's `oidc_token.json` (read-only, or refreshed with
//! the OAuth 2.0 refresh-token grant as `_OidcRefresher` does) and the
//! OAuth 2.0 client-credentials grant (`ClientCredentialsAuth`).

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use langchain_core::{Error, Result, SecretString};
use serde_json::Value;
use tokio::sync::Mutex;

use crate::client::sandbox_error;

/// The token is treated as expired this long before the issuer says.
pub(crate) const OIDC_TOKEN_EXPIRY_GRACE_SECONDS: u64 = 30;
/// Largest OAuth reply read by [`ClientCredentialsAuth`].
const OAUTH_MAX_RESPONSE_BYTES: usize = 1 << 20;

/// Supplies the bearer token of each call.
#[async_trait]
pub trait BearerSource: Send + Sync {
    /// The current token.
    async fn token(&self) -> Result<String>;
}

/// A shared [`BearerSource`].
pub type TokenProvider = Arc<dyn BearerSource>;

/// A fixed token.
pub struct StaticBearer(SecretString);

impl StaticBearer {
    /// Wraps `token`.
    pub fn new(token: impl Into<String>) -> Self {
        Self(SecretString::new(token.into()))
    }
}

impl fmt::Debug for StaticBearer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("StaticBearer(..)")
    }
}

#[async_trait]
impl BearerSource for StaticBearer {
    async fn token(&self) -> Result<String> {
        Ok(self.0.expose().to_owned())
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn now_f64() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// `_read_oidc_token_bundle`: the parsed `oidc_token.json`, if readable.
fn read_bundle(dir: &std::path::Path) -> Option<Value> {
    std::fs::read_to_string(dir.join("oidc_token.json"))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
}

/// `expires_at` when it is an integer, as Python's `isinstance(exp, int)`.
fn expires_at(bundle: &Value) -> Option<i64> {
    bundle.get("expires_at").filter(|v| v.is_i64() || v.is_u64()).and_then(Value::as_i64)
}

/// `_is_fresh`: a token without an expiry counts as fresh.
fn is_fresh(bundle: &Value) -> bool {
    if bundle.get("access_token").and_then(Value::as_str).is_none_or(str::is_empty) {
        return false;
    }
    match expires_at(bundle) {
        None => true,
        Some(exp) => ((now() + OIDC_TOKEN_EXPIRY_GRACE_SECONDS) as i64) < exp,
    }
}

/// `_expiry`: no expiry sorts after every expiry.
fn expiry(bundle: &Value) -> f64 {
    expires_at(bundle).map_or(f64::INFINITY, |e| e as f64)
}

fn normalize_issuer(bundle: &Value) -> Option<String> {
    bundle.get("issuer").and_then(Value::as_str).map(|i| i.trim_end_matches('/').to_owned())
}

fn reauthenticate(gateway: &str, what: &str) -> Error {
    sandbox_error(format!(
        "OIDC token for gateway '{gateway}' {what}. Re-authenticate with: openshell gateway login"
    ))
}

/// The fail-closed provider: re-reads `oidc_token.json` before every call
/// and never refreshes.
pub(crate) struct OidcFileBearer {
    pub(crate) dir: PathBuf,
    pub(crate) gateway: String,
}

#[async_trait]
impl BearerSource for OidcFileBearer {
    async fn token(&self) -> Result<String> {
        let bundle = read_bundle(&self.dir)
            .ok_or_else(|| reauthenticate(&self.gateway, "is missing or unreadable"))?;
        let token = bundle
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| reauthenticate(&self.gateway, "has no access token"))?;
        if let Some(exp) = expires_at(&bundle)
            && (now() + OIDC_TOKEN_EXPIRY_GRACE_SECONDS) as i64 >= exp
        {
            return Err(reauthenticate(&self.gateway, "has expired"));
        }
        Ok(token.to_owned())
    }
}

fn http_client(insecure: bool, timeout: Duration) -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .danger_accept_invalid_certs(insecure)
        .timeout(timeout)
        .build()
        .map_err(|e| Error::Config(format!("could not build an HTTP client: {e}")))
}

fn form(pairs: &[(&str, &str)]) -> String {
    let encode = |text: &str| {
        let mut out = String::new();
        for byte in text.bytes() {
            match byte {
                b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                    out.push(char::from(byte));
                }
                b' ' => out.push('+'),
                _ => out.push_str(&format!("%{byte:02X}")),
            }
        }
        out
    };
    pairs.iter().map(|(k, v)| format!("{}={}", encode(k), encode(v))).collect::<Vec<_>>().join("&")
}

/// Python's name of a transport error class, as httpx names them.
fn httpx_error_name(error: &reqwest::Error) -> &'static str {
    if error.is_timeout() {
        "ReadTimeout"
    } else if error.is_connect() {
        "ConnectError"
    } else {
        "HTTPError"
    }
}

/// The refreshing provider of the SDK's default `auto_refresh=True`: the
/// cached token is refreshed with the refresh-token grant shortly before it
/// expires, after re-reading `oidc_token.json` in case another process
/// rotated it, and written back when `write_back` is set.
pub(crate) struct OidcRefresher {
    dir: PathBuf,
    gateway: String,
    write_back: bool,
    http: reqwest::Client,
    state: Mutex<RefresherState>,
}

#[derive(Default)]
struct RefresherState {
    bundle: Option<Value>,
    token_endpoint: Option<String>,
}

/// Why a refresh failed: `invalid_grant` may be retried with a token
/// another process rotated; anything else may not.
enum RefreshError {
    InvalidGrant(Error),
    Other(Error),
}

impl RefreshError {
    fn into_error(self) -> Error {
        match self {
            Self::InvalidGrant(error) | Self::Other(error) => error,
        }
    }
}

impl OidcRefresher {
    pub(crate) fn new(
        dir: PathBuf,
        gateway: String,
        write_back: bool,
        insecure: bool,
    ) -> Result<Self> {
        Ok(Self {
            dir,
            gateway,
            write_back,
            http: http_client(insecure, Duration::from_secs(15))?,
            state: Mutex::new(RefresherState::default()),
        })
    }

    async fn discover(&self, state: &mut RefresherState, bundle: &Value) -> Result<String> {
        if let Some(endpoint) = &state.token_endpoint {
            return Ok(endpoint.clone());
        }
        let gateway = &self.gateway;
        let issuer =
            bundle.get("issuer").and_then(Value::as_str).filter(|i| !i.is_empty()).ok_or_else(
                || {
                    sandbox_error(format!(
                        "OIDC bundle for gateway '{gateway}' has no `issuer`; cannot refresh. \
                 Re-authenticate with: openshell gateway login"
                    ))
                },
            )?;
        let normalized = issuer.trim_end_matches('/');
        let url = format!("{normalized}/.well-known/openid-configuration");
        let response = self.http.get(&url).send().await.map_err(|e| {
            sandbox_error(format!(
                "OIDC discovery failed for gateway '{gateway}': {e}. Re-authenticate with: \
                 openshell gateway login"
            ))
        })?;
        let status = response.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(sandbox_error(format!(
                "OIDC discovery failed for gateway '{gateway}': HTTP {status} from {url}. \
                 Re-authenticate with: openshell gateway login"
            )));
        }
        let body = response.bytes().await.map_err(|e| sandbox_error(e.to_string()))?;
        let document: Value = serde_json::from_slice(&body).map_err(|e| {
            sandbox_error(format!(
                "OIDC discovery returned invalid JSON for gateway '{gateway}': {e}"
            ))
        })?;
        let discovered = document.get("issuer").and_then(Value::as_str).unwrap_or("");
        if discovered.trim_end_matches('/') != normalized {
            return Err(sandbox_error(format!(
                "OIDC discovery issuer mismatch for gateway '{gateway}': expected \
                 '{normalized}', got '{discovered}'."
            )));
        }
        let endpoint = document
            .get("token_endpoint")
            .and_then(Value::as_str)
            .filter(|e| !e.is_empty())
            .ok_or_else(|| {
                sandbox_error(format!(
                    "OIDC discovery for gateway '{gateway}' did not include a token_endpoint."
                ))
            })?
            .to_owned();
        state.token_endpoint = Some(endpoint.clone());
        Ok(endpoint)
    }

    async fn refresh(
        &self,
        state: &mut RefresherState,
        bundle: &Value,
    ) -> std::result::Result<Value, RefreshError> {
        let gateway = &self.gateway;
        let fail = RefreshError::Other;
        let refresh_token = bundle
            .get("refresh_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| fail(reauthenticate(gateway, "has no refresh token")))?;
        let endpoint = self.discover(state, bundle).await.map_err(fail)?;
        let client_id = bundle.get("client_id").and_then(Value::as_str).unwrap_or("openshell-cli");
        let body = form(&[
            ("grant_type", "refresh_token"),
            ("refresh_token", refresh_token),
            ("client_id", client_id),
        ]);
        let response = self
            .http
            .post(&endpoint)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(body)
            .send()
            .await
            .map_err(|e| {
                fail(sandbox_error(format!(
                    "OIDC token refresh failed for gateway '{gateway}': {}: {e}. Re-authenticate \
                     with: openshell gateway login",
                    httpx_error_name(&e)
                )))
            })?;
        let status = response.status().as_u16();
        let text = response.text().await.unwrap_or_default();
        if status != 200 {
            let code = serde_json::from_str::<Value>(&text)
                .ok()
                .and_then(|b| b.get("error").and_then(Value::as_str).map(str::to_owned));
            let detail: String = text.chars().take(200).collect();
            let error = sandbox_error(format!(
                "OIDC token refresh failed for gateway '{gateway}': HTTP {status}: {detail}. \
                 Re-authenticate with: openshell gateway login"
            ));
            // Only `invalid_grant` may be retried with a rotated token.
            return Err(if code.as_deref() == Some("invalid_grant") {
                RefreshError::InvalidGrant(error)
            } else {
                RefreshError::Other(error)
            });
        }
        let token: Value = serde_json::from_str(&text).map_err(|e| {
            fail(sandbox_error(format!(
                "OIDC refresh response for gateway '{gateway}' is not JSON: {e}"
            )))
        })?;
        let access = token
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| {
                fail(sandbox_error(format!(
                    "OIDC refresh response for gateway '{gateway}' is missing access_token."
                )))
            })?;
        let expires = match token.get("expires_at").and_then(Value::as_f64) {
            Some(at) => Some(at as i64),
            None => {
                token.get("expires_in").and_then(Value::as_f64).map(|i| now() as i64 + i as i64)
            }
        };
        let mut fresh = serde_json::Map::new();
        fresh.insert("access_token".into(), Value::from(access));
        fresh.insert(
            "refresh_token".into(),
            token.get("refresh_token").cloned().unwrap_or_else(|| Value::from(refresh_token)),
        );
        fresh.insert("expires_at".into(), expires.map_or(Value::Null, Value::from));
        fresh.insert(
            "issuer".into(),
            bundle.get("issuer").cloned().unwrap_or_else(|| Value::from("")),
        );
        fresh.insert("client_id".into(), Value::from(client_id));
        Ok(Value::Object(fresh))
    }

    /// `_write_to_disk`: an atomic replace, without `null` values, in the
    /// key order Python writes.
    fn write(&self, bundle: &Value) -> Result<()> {
        let order = ["access_token", "refresh_token", "expires_at", "issuer", "client_id"];
        let fields: Vec<String> = order
            .iter()
            .filter_map(|key| {
                bundle.get(*key).filter(|v| !v.is_null()).map(|v| format!("  {:?}: {}", key, v))
            })
            .collect();
        let text = format!("{{\n{}\n}}", fields.join(",\n"));
        let tmp =
            self.dir.join(format!(".oidc_token.{}.{}.tmp", std::process::id(), fastrand_suffix()));
        std::fs::write(&tmp, text).map_err(|e| sandbox_error(e.to_string()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, self.dir.join("oidc_token.json")).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            sandbox_error(e.to_string())
        })
    }
}

fn fastrand_suffix() -> String {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
    format!("{nanos:08x}")
}

#[async_trait]
impl BearerSource for OidcRefresher {
    async fn token(&self) -> Result<String> {
        let mut state = self.state.lock().await;
        let mut bundle = match state.bundle.take() {
            Some(bundle) => bundle,
            None => read_bundle(&self.dir)
                .ok_or_else(|| reauthenticate(&self.gateway, "is missing or unreadable"))?,
        };
        if is_fresh(&bundle) {
            let token = bundle["access_token"].as_str().unwrap_or_default().to_owned();
            state.bundle = Some(bundle);
            return Ok(token);
        }
        if let Some(disk) = read_bundle(&self.dir)
            && expiry(&disk) > expiry(&bundle)
        {
            if normalize_issuer(&disk) != normalize_issuer(&bundle) {
                state.token_endpoint = None;
            }
            bundle = disk;
            if is_fresh(&bundle) {
                let token = bundle["access_token"].as_str().unwrap_or_default().to_owned();
                state.bundle = Some(bundle);
                return Ok(token);
            }
        }
        let refreshed = match self.refresh(&mut state, &bundle).await {
            Ok(fresh) => fresh,
            Err(RefreshError::Other(error)) => {
                state.bundle = Some(bundle);
                return Err(error);
            }
            Err(RefreshError::InvalidGrant(error)) => {
                state.bundle = Some(bundle.clone());
                // A peer may have rotated the refresh token: retry once.
                let disk = read_bundle(&self.dir);
                let Some(disk) =
                    disk.filter(|d| d.get("refresh_token") != bundle.get("refresh_token"))
                else {
                    return Err(error);
                };
                if normalize_issuer(&disk) != normalize_issuer(&bundle) {
                    state.token_endpoint = None;
                }
                if is_fresh(&disk) {
                    disk
                } else {
                    self.refresh(&mut state, &disk).await.map_err(RefreshError::into_error)?
                }
            }
        };
        if self.write_back {
            self.write(&refreshed)?;
        }
        let token = refreshed["access_token"].as_str().unwrap_or_default().to_owned();
        state.bundle = Some(refreshed);
        Ok(token)
    }
}

/// `_validate_oauth_url`: HTTPS, or HTTP to a loopback host.
fn validate_oauth_url(name: &str, raw: &str) -> Result<String> {
    let parsed =
        reqwest::Url::parse(raw).map_err(|_| sandbox_error(format!("invalid OAuth {name} URL")))?;
    if parsed.host_str().is_none_or(str::is_empty)
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return Err(sandbox_error(format!("invalid OAuth {name} URL")));
    }
    if parsed.fragment().is_some() {
        return Err(sandbox_error(format!("OAuth {name} URL must not contain a fragment")));
    }
    let loopback = match parsed.host() {
        Some(url::Host::Domain(domain)) => domain.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    };
    match parsed.scheme() {
        "https" => Ok(raw.to_owned()),
        "http" if loopback => Ok(raw.to_owned()),
        _ => Err(sandbox_error(format!(
            "OAuth {name} URL must use HTTPS (HTTP is allowed only for loopback hosts)"
        ))),
    }
}

/// Supplies the client secret of [`ClientCredentialsAuth`].
pub type SecretSupplier = Arc<dyn Fn() -> Result<String> + Send + Sync>;

/// Renewable OAuth 2.0 client-credentials tokens, like the SDK's
/// `ClientCredentialsAuth`: discovery from the issuer, then the
/// `client_credentials` grant; the token is reused until 30 seconds before
/// it expires. Omitted settings are filled from the gateway's metadata by
/// [`OpenShellClient::from_config_home_with`](crate::OpenShellClient::from_config_home_with).
pub struct ClientCredentialsAuth {
    secret: SecretSupplier,
    pub(crate) issuer: Option<String>,
    pub(crate) client_id: Option<String>,
    pub(crate) scopes: Option<Vec<String>>,
    pub(crate) audience: Option<String>,
    pub(crate) insecure: bool,
    timeout: Duration,
    state: Mutex<(Option<String>, f64, Option<String>)>,
}

impl fmt::Debug for ClientCredentialsAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ClientCredentialsAuth(issuer={:?}, client_id={:?}, scopes={:?}, audience={:?})",
            self.issuer, self.client_id, self.scopes, self.audience
        )
    }
}

impl ClientCredentialsAuth {
    /// Uses a fixed secret, which must not be empty.
    pub fn new(client_secret: &str) -> Result<Self> {
        if client_secret.is_empty() {
            return Err(sandbox_error("OAuth client secret must not be empty"));
        }
        let secret = SecretString::new(client_secret.to_owned());
        Ok(Self::with_supplier(Arc::new(move || Ok(secret.expose().to_owned()))))
    }

    /// Asks `supplier` for the secret at every exchange.
    pub fn with_supplier(supplier: SecretSupplier) -> Self {
        Self {
            secret: supplier,
            issuer: None,
            client_id: None,
            scopes: None,
            audience: None,
            insecure: false,
            timeout: Duration::from_secs(30),
            state: Mutex::new((None, 0.0, None)),
        }
    }

    /// Sets the issuer.
    #[must_use]
    pub fn issuer(mut self, issuer: &str) -> Self {
        self.issuer = Some(issuer.to_owned());
        self
    }

    /// Sets the client id.
    #[must_use]
    pub fn client_id(mut self, client_id: &str) -> Self {
        self.client_id = Some(client_id.to_owned());
        self
    }

    /// Sets the scopes.
    #[must_use]
    pub fn scopes(mut self, scopes: &[&str]) -> Self {
        self.scopes = Some(scopes.iter().map(|s| (*s).to_owned()).collect());
        self
    }

    /// Sets the audience.
    #[must_use]
    pub fn audience(mut self, audience: &str) -> Self {
        self.audience = Some(audience.to_owned());
        self
    }

    /// Skips TLS certificate checks of the OAuth calls.
    #[must_use]
    pub fn insecure(mut self, insecure: bool) -> Self {
        self.insecure = insecure;
        self
    }

    /// `_apply_gateway_metadata`: fills omitted settings.
    pub(crate) fn apply_gateway_metadata(&mut self, metadata: &Value, insecure: bool) {
        let text = |key: &str| {
            metadata.get(key).and_then(Value::as_str).filter(|v| !v.is_empty()).map(str::to_owned)
        };
        if self.issuer.is_none() {
            self.issuer = text("oidc_issuer");
        }
        if self.client_id.is_none() {
            self.client_id = text("oidc_client_id");
        }
        if self.audience.is_none() {
            self.audience = text("oidc_audience");
        }
        if self.scopes.is_none()
            && let Some(scopes) = metadata.get("oidc_scopes").and_then(Value::as_str)
        {
            self.scopes = Some(scopes.split_whitespace().map(str::to_owned).collect());
        }
        self.insecure = self.insecure || insecure;
    }

    async fn json_request(
        &self,
        request: reqwest::RequestBuilder,
        kind: &str,
    ) -> Result<(u16, Value)> {
        let fail = |_: reqwest::Error| sandbox_error("OAuth client credentials request failed");
        let mut response =
            request.header("accept", "application/json").send().await.map_err(fail)?;
        let status = response.status().as_u16();
        if status != 200 {
            return Ok((status, Value::Null));
        }
        let mut content = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(fail)? {
            content.extend_from_slice(&chunk);
            if content.len() > OAUTH_MAX_RESPONSE_BYTES {
                return Err(sandbox_error(format!("OAuth {kind} response is too large")));
            }
        }
        let value: Value = serde_json::from_slice(&content)
            .ok()
            .filter(Value::is_object)
            .ok_or_else(|| sandbox_error(format!("OAuth {kind} returned invalid JSON")))?;
        Ok((200, value))
    }

    async fn exchange(&self, endpoint_cache: &mut Option<String>) -> Result<(String, f64)> {
        let (Some(issuer), Some(client_id)) = (&self.issuer, &self.client_id) else {
            return Err(sandbox_error("OAuth client credentials require issuer and client_id"));
        };
        let issuer = validate_oauth_url("issuer", issuer)?;
        let issuer = issuer.trim_end_matches('/');
        let http = http_client(self.insecure, self.timeout)?;
        if endpoint_cache.is_none() {
            let (status, discovery) = self
                .json_request(
                    http.get(format!("{issuer}/.well-known/openid-configuration")),
                    "discovery",
                )
                .await?;
            if status != 200 {
                return Err(sandbox_error(format!("OAuth discovery failed with HTTP {status}")));
            }
            let discovered = discovery.get("issuer").and_then(Value::as_str);
            if discovered.is_none_or(|d| d.trim_end_matches('/') != issuer) {
                return Err(sandbox_error("OAuth discovery issuer mismatch"));
            }
            let endpoint = discovery
                .get("token_endpoint")
                .and_then(Value::as_str)
                .filter(|e| !e.is_empty())
                .ok_or_else(|| {
                    sandbox_error("OAuth discovery document is missing token_endpoint")
                })?;
            *endpoint_cache = Some(validate_oauth_url("token endpoint", endpoint)?);
        }
        let secret =
            (self.secret)().map_err(|_| sandbox_error("OAuth client secret supplier failed"))?;
        if secret.is_empty() {
            return Err(sandbox_error("OAuth client secret supplier returned an empty secret"));
        }
        let scope = self.scopes.as_ref().filter(|s| !s.is_empty()).map(|s| s.join(" "));
        let mut pairs = vec![
            ("grant_type", "client_credentials"),
            ("client_id", client_id.as_str()),
            ("client_secret", secret.as_str()),
        ];
        if let Some(scope) = &scope {
            pairs.push(("scope", scope));
        }
        if let Some(audience) = self.audience.as_deref().filter(|a| !a.is_empty()) {
            pairs.push(("audience", audience));
        }
        let endpoint = endpoint_cache.clone().unwrap_or_default();
        let request = http
            .post(endpoint)
            .header("content-type", "application/x-www-form-urlencoded")
            .body(form(&pairs));
        let (status, payload) = self.json_request(request, "client credentials response").await?;
        if status != 200 {
            return Err(sandbox_error(format!(
                "OAuth client credentials exchange failed with HTTP {status}"
            )));
        }
        let token = payload
            .get("access_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .ok_or_else(|| {
            sandbox_error("OAuth client credentials response is missing access_token")
        })?;
        let expires_in = payload
            .get("expires_in")
            .filter(|v| v.is_number())
            .and_then(Value::as_f64)
            .filter(|e| e.is_finite() && *e > 0.0)
            .ok_or_else(|| {
                sandbox_error(
                    "OAuth client credentials response requires a positive finite expires_in",
                )
            })?;
        Ok((token.to_owned(), now_f64() + expires_in))
    }
}

#[async_trait]
impl BearerSource for ClientCredentialsAuth {
    async fn token(&self) -> Result<String> {
        let mut state = self.state.lock().await;
        if let Some(token) = &state.0
            && now_f64() + (OIDC_TOKEN_EXPIRY_GRACE_SECONDS as f64) < state.1
        {
            return Ok(token.clone());
        }
        let mut endpoint = state.2.take();
        let result = self.exchange(&mut endpoint).await;
        state.2 = endpoint;
        let (token, expires_at) = result?;
        *state = (Some(token.clone()), expires_at, state.2.take());
        Ok(token)
    }
}
