//! The control plane connection, like `modal.client._Client`: one gRPC
//! channel to `server_url` (racing its comma-separated fallbacks), the
//! client metadata on every call, transient-error retries, and the auth
//! token of V2 sandbox calls.

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use base64::Engine;
use percent_encoding::{AsciiSet, NON_ALPHANUMERIC, utf8_percent_encode};
use tokio::sync::{Notify, OnceCell};
use tonic::client::Grpc;
use tonic::codegen::http::uri::PathAndQuery;
use tonic::metadata::{MetadataKey, MetadataMap, MetadataValue};
use tonic::transport::{Channel, Endpoint};
use tonic::{Request, Status};
use tonic_prost::ProstCodec;

use crate::config::ModalConfig;
use crate::error::{ModalError, ModalResult, from_status, is_retryable, plain};
use crate::proto;
use crate::transport::{Connector, Tls};

/// Version of the Python client whose protocol is spoken, sent as
/// `x-modal-client-version`.
pub const CLIENT_VERSION: &str = "1.5.5";

/// Python version reported in `x-modal-python-version`; the Python client
/// sends its interpreter's. It is the version of the default image too
/// (see [`DEFAULT_PYTHON_VERSION`](crate::image::DEFAULT_PYTHON_VERSION)).
pub const PYTHON_VERSION: &str = "3.13.3";

/// `urllib.parse.quote`: everything but letters, digits, `_.-~` and `/`.
const QUOTE: &AsciiSet =
    &NON_ALPHANUMERIC.remove(b'_').remove(b'.').remove(b'-').remove(b'~').remove(b'/');

/// Retry policy of one control plane call (`modal._utils.grpc_utils.Retry`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Retry {
    pub base_delay: f64,
    pub max_delay: f64,
    pub delay_factor: f64,
    pub max_retries: Option<u32>,
    pub attempt_timeout: Option<f64>,
    pub total_timeout: Option<f64>,
    pub attempt_timeout_floor: f64,
}

impl Default for Retry {
    fn default() -> Self {
        Self {
            base_delay: 0.1,
            max_delay: 1.0,
            delay_factor: 2.0,
            max_retries: Some(3),
            attempt_timeout: None,
            total_timeout: None,
            attempt_timeout_floor: 2.0,
        }
    }
}

/// Seconds since the epoch, as `time.time()`.
pub(crate) fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

pub(crate) fn secs(value: f64) -> Duration {
    Duration::try_from_secs_f64(value.max(0.0)).unwrap_or(Duration::MAX)
}

/// The claims of a JWT, without checking its signature.
pub(crate) fn jwt_claims(token: &str) -> Option<serde_json::Value> {
    let parts: Vec<&str> = token.split('.').collect();
    if parts.len() < 2 {
        return None;
    }
    let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(parts[1].trim_end_matches('='))
        .ok()?;
    serde_json::from_slice(&payload).ok()
}

/// `exp` of a JWT, in seconds since the epoch.
pub(crate) fn jwt_exp(token: &str) -> Option<f64> {
    jwt_claims(token)?.get("exp")?.as_f64()
}

/// Host of a URL, as `urlparse(url).hostname`.
pub(crate) fn hostname(url: &str) -> Option<String> {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = netloc.rsplit_once('@').map_or(netloc, |(_, host)| host);
    let host = if let Some(inner) = host.strip_prefix('[') {
        inner.split(']').next().unwrap_or_default()
    } else {
        host.split(':').next().unwrap_or_default()
    };
    (!host.is_empty()).then(|| host.to_lowercase())
}

/// `platform.uname()` parts as Python reports them.
fn platform() -> (String, String) {
    let system = match std::env::consts::OS {
        "linux" => "Linux",
        "windows" => "Windows",
        "macos" => "macOS",
        other => other,
    };
    let machine = match (std::env::consts::OS, std::env::consts::ARCH) {
        ("windows", "x86_64") => "AMD64",
        ("windows", "aarch64") => "ARM64",
        ("macos", "aarch64") => "arm64",
        (_, arch) => arch,
    };
    (system.to_owned(), machine.to_owned())
}

/// The release of `platform.uname()` (`platform.mac_ver()[0]` on macOS),
/// read once.
fn os_release() -> &'static str {
    static RELEASE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    RELEASE.get_or_init(|| read_os_release().unwrap_or_default())
}

#[cfg(windows)]
fn read_os_release() -> Option<String> {
    use std::process::Command;
    // `platform.win32_ver()`: the version that `ver` prints (WMI gives the
    // same), named by the client or the server table.
    let output = Command::new("cmd").args(["/c", "ver"]).output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let inside = text.split('[').nth(1)?.split(']').next()?;
    let version: Vec<u32> = inside
        .split_whitespace()
        .last()?
        .split('.')
        .take(3)
        .map(|part| part.parse().ok())
        .collect::<Option<_>>()?;
    let version =
        (version.first().copied()?, version.get(1).copied()?, version.get(2).copied().unwrap_or(0));
    let installation = Command::new("reg")
        .args([
            "query",
            r"HKLM\SOFTWARE\Microsoft\Windows NT\CurrentVersion",
            "/v",
            "InstallationType",
        ])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default();
    let is_client = !installation.contains("Server");
    Some(windows_release(version, is_client).to_owned())
}

/// `_WIN32_CLIENT_RELEASES` and `_WIN32_SERVER_RELEASES` of `platform`.
#[cfg_attr(not(windows), allow(dead_code))]
fn windows_release(version: (u32, u32, u32), is_client: bool) -> &'static str {
    const CLIENT: &[((u32, u32, u32), &str)] = &[
        ((10, 1, 0), "post11"),
        ((10, 0, 22000), "11"),
        ((6, 4, 0), "10"),
        ((6, 3, 0), "8.1"),
        ((6, 2, 0), "8"),
        ((6, 1, 0), "7"),
        ((6, 0, 0), "Vista"),
        ((5, 2, 3790), "XP64"),
        ((5, 2, 0), "XPMedia"),
        ((5, 1, 0), "XP"),
        ((5, 0, 0), "2000"),
    ];
    const SERVER: &[((u32, u32, u32), &str)] = &[
        ((10, 1, 0), "post2025Server"),
        ((10, 0, 26100), "2025Server"),
        ((10, 0, 20348), "2022Server"),
        ((10, 0, 17763), "2019Server"),
        ((6, 4, 0), "2016Server"),
        ((6, 3, 0), "2012ServerR2"),
        ((6, 2, 0), "2012Server"),
        ((6, 1, 0), "2008ServerR2"),
        ((6, 0, 0), "2008Server"),
        ((5, 2, 0), "2003Server"),
        ((5, 0, 0), "2000Server"),
    ];
    let table = if is_client { CLIENT } else { SERVER };
    table.iter().find(|(v, _)| *v <= version).map_or("", |(_, release)| release)
}

#[cfg(target_os = "macos")]
fn read_os_release() -> Option<String> {
    // `platform.mac_ver()[0]`: `ProductVersion` of the system plist.
    let plist = std::fs::read_to_string("/System/Library/CoreServices/SystemVersion.plist").ok()?;
    let after = plist.split("<key>ProductVersion</key>").nth(1)?;
    let value = after.split("<string>").nth(1)?.split("</string>").next()?;
    Some(value.trim().to_owned())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn read_os_release() -> Option<String> {
    // `os.uname().release`.
    if let Ok(release) = std::fs::read_to_string("/proc/sys/kernel/osrelease") {
        return Some(release.trim().to_owned());
    }
    let output = std::process::Command::new("uname").arg("-r").output().ok()?;
    Some(String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(not(any(windows, unix)))]
fn read_os_release() -> Option<String> {
    None
}

/// `platform.node()`.
fn node_name(config: &ModalConfig) -> String {
    config
        .env("COMPUTERNAME")
        .or_else(|| config.env("HOSTNAME"))
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok().map(|s| s.trim().to_owned()))
        .unwrap_or_default()
}

/// Credentials of a client.
#[derive(Clone)]
pub(crate) enum Credentials {
    /// A token id and secret.
    Token(String, String),
    /// An OAuth refresh token with its client.
    OAuth { refresh_token: String, client_id: String, client_secret: String },
    /// None (inside a Modal container).
    None,
}

/// State of `_AuthTokenManager`.
#[derive(Default)]
struct AuthState {
    token: String,
    #[allow(dead_code)]
    expiry: f64,
    refresh_at: f64,
    retry_after: f64,
    backoff: f64,
}

const AUTH_REFRESH_FRACTION: f64 = 0.5;
const AUTH_REFRESH_JITTER: f64 = 0.1;
const AUTH_TOKEN_TIMEOUT: f64 = 5.0;
const AUTH_FAILURE_BACKOFF_BASE: f64 = 0.5;
const AUTH_FAILURE_BACKOFF_MAX: f64 = 60.0;
const AUTH_DEFAULT_EXPIRY_OFFSET: f64 = 20.0 * 60.0;

struct Inner {
    server_url: String,
    client_type: i32,
    config: ModalConfig,
    metadata: Vec<(String, String)>,
    channel: OnceCell<(Channel, Option<String>)>,
    auth: tokio::sync::Mutex<AuthState>,
    environments: Mutex<HashMap<String, String>>,
    pub(crate) default_image: tokio::sync::Mutex<Option<String>>,
}

/// A connection to the Modal API, like `modal.Client`.
#[derive(Clone)]
pub struct ModalClient {
    inner: Arc<Inner>,
}

impl fmt::Debug for ModalClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalClient")
            .field("server_url", &self.inner.server_url)
            .finish_non_exhaustive()
    }
}

impl ModalClient {
    pub(crate) fn new(
        config: ModalConfig,
        server_url: String,
        client_type: i32,
        credentials: &Credentials,
    ) -> ModalResult<Self> {
        let (system, machine) = platform();
        let platform: String = [system.as_str(), os_release(), machine.as_str()]
            .iter()
            .map(|s| s.replace('-', "_"))
            .collect::<Vec<_>>()
            .join("-");
        let mut metadata: Vec<(String, String)> = vec![
            ("x-modal-client-version".into(), CLIENT_VERSION.into()),
            ("x-modal-client-type".into(), client_type.to_string()),
            ("x-modal-python-version".into(), PYTHON_VERSION.into()),
            ("x-modal-node".into(), utf8_percent_encode(&node_name(&config), QUOTE).to_string()),
            ("x-modal-platform".into(), utf8_percent_encode(&platform, QUOTE).to_string()),
        ];
        if client_type == proto::CLIENT_TYPE_CLIENT {
            match credentials {
                Credentials::Token(id, secret) => {
                    metadata.push(("x-modal-token-id".into(), id.clone()));
                    metadata.push(("x-modal-token-secret".into(), secret.clone()));
                }
                Credentials::OAuth { refresh_token, client_id, client_secret } => {
                    metadata.push(("x-modal-refresh-token".into(), refresh_token.clone()));
                    metadata.push(("x-modal-oauth-client-id".into(), client_id.clone()));
                    metadata.push(("x-modal-oauth-client-secret".into(), client_secret.clone()));
                }
                Credentials::None => {}
            }
        }
        if let Some(agent) = config.agent_environment() {
            metadata.push((
                "x-modal-agent-harness".into(),
                utf8_percent_encode(&agent, QUOTE).to_string(),
            ));
        }
        for (header, value) in config.override_headers()? {
            let header = header.to_lowercase();
            metadata.retain(|(h, _)| *h != header);
            metadata.push((header, value));
        }
        for (header, value) in &metadata {
            if MetadataKey::<tonic::metadata::Ascii>::from_bytes(header.as_bytes()).is_err()
                || MetadataValue::<tonic::metadata::Ascii>::try_from(value.as_str()).is_err()
            {
                return Err(plain("ValueError", format!("invalid header {header}")));
            }
        }
        Ok(Self {
            inner: Arc::new(Inner {
                server_url,
                client_type,
                config,
                metadata,
                channel: OnceCell::new(),
                auth: tokio::sync::Mutex::new(AuthState {
                    backoff: AUTH_FAILURE_BACKOFF_BASE,
                    ..AuthState::default()
                }),
                environments: Mutex::new(HashMap::new()),
                default_image: tokio::sync::Mutex::new(None),
            }),
        })
    }

    /// `Client.from_credentials`: a client with a token id and secret.
    pub fn from_credentials(
        config: ModalConfig,
        token_id: &str,
        token_secret: &str,
    ) -> ModalResult<Self> {
        config.check()?;
        let server_url = config.server_url();
        let credentials = Credentials::Token(token_id.to_owned(), token_secret.to_owned());
        Self::new(config, server_url, proto::CLIENT_TYPE_CLIENT, &credentials)
    }

    /// `Client.from_env`: the credentials of the configuration (variables
    /// or the active profile of `~/.modal.toml`).
    pub fn from_env(config: ModalConfig) -> ModalResult<Self> {
        config.check()?;
        let get = |key: &str| config.get(key).filter(|v| !v.is_empty());
        let token_id = get("token_id");
        let token_secret = get("token_secret");
        let refresh_token = get("oauth_refresh_token");
        let client_id = get("oauth_client_id");
        let client_secret = get("oauth_client_secret");
        let (client_type, credentials) = if config.env("MODAL_IS_REMOTE").as_deref() == Some("1") {
            let ignored: Vec<&str> = [
                ("MODAL_TOKEN_ID", &token_id),
                ("MODAL_TOKEN_SECRET", &token_secret),
                ("MODAL_OAUTH_REFRESH_TOKEN", &refresh_token),
                ("MODAL_OAUTH_CLIENT_ID", &client_id),
                ("MODAL_OAUTH_CLIENT_SECRET", &client_secret),
            ]
            .iter()
            .filter(|(_, value)| value.is_some())
            .map(|(name, _)| *name)
            .collect();
            if !ignored.is_empty() {
                tracing::warn!(
                    "The following credential settings are ignored inside containers: {}",
                    ignored.join(", ")
                );
            }
            (3, Credentials::None)
        } else {
            let has_token = token_id.is_some() || token_secret.is_some();
            let has_oauth =
                refresh_token.is_some() || client_id.is_some() || client_secret.is_some();
            if has_token && has_oauth {
                return Err(ModalError::new(
                    "InvalidError",
                    "Modal token credentials and OAuth credentials cannot both be configured.",
                ));
            }
            if has_oauth {
                let (Some(refresh_token), Some(client_id), Some(client_secret)) =
                    (refresh_token, client_id, client_secret)
                else {
                    return Err(ModalError::new(
                        "InvalidError",
                        "OAuth refresh token, client ID, and client secret must all be configured.",
                    ));
                };
                (
                    proto::CLIENT_TYPE_CLIENT,
                    Credentials::OAuth { refresh_token, client_id, client_secret },
                )
            } else if let (Some(id), Some(secret)) = (token_id, token_secret) {
                (proto::CLIENT_TYPE_CLIENT, Credentials::Token(id, secret))
            } else {
                let profile = config.profile().to_owned();
                if config.env("MODAL_PROFILE").is_some_and(|p| !p.is_empty())
                    && !config.has_profile()
                {
                    return Err(ModalError::new(
                        "AuthError",
                        format!(
                            "Modal profile '{profile}' was not found in {}. Run `modal profile \
                             list` to see available profiles, or `modal token new --profile \
                             {profile}` to configure it.",
                            config.path().display()
                        ),
                    ));
                }
                return Err(ModalError::new(
                    "AuthError",
                    "Token missing. Could not authenticate client. If you have token \
                     credentials, see modal.com/docs/sdk/py/latest/config for setup help. If you \
                     are a new user, register an account at modal.com, then run `modal token new`.",
                ));
            }
        };
        let server_url = config.server_url();
        Self::new(config, server_url, client_type, &credentials)
    }

    /// The configuration.
    pub fn config(&self) -> &ModalConfig {
        &self.inner.config
    }

    /// The API URL (possibly a comma-separated list of fallbacks).
    pub fn server_url(&self) -> &str {
        &self.inner.server_url
    }

    /// `_Client._is_localhost`.
    pub(crate) fn is_localhost(&self) -> bool {
        hostname(&self.inner.server_url)
            .is_some_and(|h| ["localhost", "127.0.0.1", "::1", "172.21.0.1"].contains(&h.as_str()))
    }

    pub(crate) fn default_image(&self) -> &tokio::sync::Mutex<Option<String>> {
        &self.inner.default_image
    }

    /// The connected channel and the `x-modal-host` of the URL that won.
    async fn channel(&self) -> ModalResult<(Channel, Option<String>)> {
        self.inner
            .channel
            .get_or_try_init(|| {
                connect_with_fallbacks(self.inner.config.clone(), self.inner.server_url.clone())
            })
            .await
            .cloned()
    }

    fn request<T>(
        &self,
        message: T,
        host: Option<&String>,
        extra: &[(String, String)],
    ) -> Request<T> {
        let mut request = Request::new(message);
        let map = request.metadata_mut();
        for (key, value) in self.inner.metadata.iter().chain(extra) {
            insert(map, key, value);
        }
        if let Some(host) = host {
            insert(map, "x-modal-host", host);
        }
        request
    }

    /// One unary call with the retries of `_retry_transient_errors`, or
    /// none when `retry` is `None`.
    pub(crate) async fn unary<Req, Resp>(
        &self,
        method: &'static str,
        message: Req,
        retry: Option<Retry>,
        extra: Vec<(String, String)>,
    ) -> ModalResult<Resp>
    where
        Req: prost::Message + Clone + 'static,
        Resp: prost::Message + Default + 'static,
    {
        let (channel, host) = self.channel().await?;
        let call = |request: Request<Req>, timeout: Option<Duration>| {
            let channel = channel.clone();
            async move {
                let mut grpc = Grpc::new(channel);
                let future = async {
                    grpc.ready().await.map_err(|e| Status::unavailable(e.to_string()))?;
                    let path = PathAndQuery::from_static(method);
                    grpc.unary(request, path, ProstCodec::<Req, Resp>::default()).await
                };
                match timeout {
                    Some(limit) => match tokio::time::timeout(limit, future).await {
                        Ok(result) => result.map(tonic::Response::into_inner).map_err(Some),
                        Err(_) => Err(None),
                    },
                    None => future.await.map(tonic::Response::into_inner).map_err(Some),
                }
            }
        };
        let Some(retry) = retry else {
            return call(self.request(message, host.as_ref(), &extra), None).await.map_err(|e| {
                e.map_or_else(|| ModalError::new("ConnectionError", ""), |s| from_status(&s))
            });
        };
        let mut delay = retry.base_delay;
        let mut n_retries: u32 = 0;
        let mut n_throttled: u32 = 0;
        let key = uuid::Uuid::new_v4().to_string();
        let t0 = now();
        let total_deadline = retry.total_timeout.map(|t| t0 + t);
        let max_throttle_wait: Option<f64> =
            self.inner.config.get("max_throttle_wait").and_then(|v| v.parse::<f64>().ok());
        let mut base = extra;
        base.push(("x-modal-timestamp".into(), now().to_string()));
        loop {
            let mut metadata: Vec<(String, String)> = vec![
                ("x-idempotency-key".into(), key.clone()),
                ("x-retry-attempt".into(), n_retries.to_string()),
                ("x-throttle-retry-attempt".into(), n_throttled.to_string()),
            ];
            metadata.extend(base.iter().cloned());
            if n_retries > 0 {
                metadata.push(("x-retry-delay".into(), (now() - t0).to_string()));
            }
            if n_throttled > 0 {
                metadata.push(("x-throttle-retry-delay".into(), (now() - t0).to_string()));
            }
            let mut timeouts = Vec::new();
            if let Some(t) = retry.attempt_timeout {
                timeouts.push(t);
            }
            if let Some(deadline) = total_deadline {
                timeouts.push((deadline - now()).max(retry.attempt_timeout_floor));
            }
            let timeout = timeouts.into_iter().reduce(f64::min).map(secs);
            let request = self.request(message.clone(), host.as_ref(), &metadata);
            let error = match call(request, timeout).await {
                Ok(response) => return Ok(response),
                Err(error) => error,
            };
            if max_throttle_wait != Some(0.0)
                && let Some(policy) = error.as_ref().and_then(retry_policy)
            {
                let server_delay = f64::from(policy.retry_after_secs).max(0.1);
                let waited = now() + server_delay - t0;
                let final_attempt = retry.total_timeout.is_some_and(|t| waited >= t)
                    || max_throttle_wait.is_some_and(|t| waited >= t);
                if final_attempt {
                    return Err(final_error(error));
                }
                tracing::debug!(method, n_throttled, server_delay, "server-side retry");
                n_throttled += 1;
                tokio::time::sleep(secs(server_delay)).await;
                continue;
            }
            if let Some(status) = &error
                && !is_retryable(status.code())
            {
                return Err(from_status(status));
            }
            let final_attempt = retry.max_retries.is_some_and(|max| n_retries >= max)
                || total_deadline.is_some_and(|deadline| {
                    now() + delay + retry.attempt_timeout_floor >= deadline
                });
            if final_attempt {
                return Err(final_error(error));
            }
            tracing::debug!(method, n_retries, delay, "retryable failure");
            n_retries += 1;
            tokio::time::sleep(secs(delay)).await;
            delay = (delay * retry.delay_factor).min(retry.max_delay);
        }
    }

    /// One server-streaming call, without retries.
    pub(crate) async fn server_stream<Req, Resp>(
        &self,
        method: &'static str,
        message: Req,
    ) -> ModalResult<tonic::Streaming<Resp>>
    where
        Req: prost::Message + 'static,
        Resp: prost::Message + Default + 'static,
    {
        let (channel, host) = self.channel().await?;
        let mut grpc = Grpc::new(channel);
        grpc.ready().await.map_err(|e| from_status(&Status::unavailable(e.to_string())))?;
        let request = self.request(message, host.as_ref(), &[]);
        let path = PathAndQuery::from_static(method);
        grpc.server_streaming(request, path, ProstCodec::<Req, Resp>::default())
            .await
            .map(tonic::Response::into_inner)
            .map_err(|status| from_status(&status))
    }

    /// `ClientHello`: checks the credentials. The Python provider does not
    /// call it; it is here for callers that want to fail early.
    pub async fn hello(&self) -> ModalResult<()> {
        let response: proto::ClientHelloResponse = self
            .unary(
                "/modal.client.ModalClient/ClientHello",
                proto::Empty {},
                Some(Retry::default()),
                vec![],
            )
            .await?;
        for warning in response.server_warnings {
            tracing::warn!("{}", warning.message);
        }
        Ok(())
    }

    /// `_AuthTokenManager.get_token`: the `x-modal-auth-token` of V2 sandbox
    /// calls, fetched with `AuthTokenGet` and refreshed halfway through its
    /// life.
    pub(crate) async fn auth_token(&self) -> ModalResult<String> {
        let mut state = self.inner.auth.lock().await;
        let t = now();
        // An expired token is past its refresh time too; during the failure
        // backoff the cached token is returned as it is.
        let should_refresh = t >= state.refresh_at && t >= state.retry_after;
        if (state.token.is_empty() || should_refresh)
            && let Err(error) = self.fetch_token(&mut state).await
        {
            if error.is("AuthError") || error.is("PermissionDeniedError") || state.token.is_empty()
            {
                return Err(error);
            }
            tracing::warn!(
                "Auth token refresh failed; falling back to cached token: {}",
                error.message
            );
        }
        Ok(state.token.clone())
    }

    async fn fetch_token(&self, state: &mut AuthState) -> ModalResult<()> {
        let retry = Retry {
            attempt_timeout: Some(AUTH_TOKEN_TIMEOUT),
            total_timeout: Some(3.0 * AUTH_TOKEN_TIMEOUT),
            max_retries: Some(if state.token.is_empty() { 3 } else { 0 }),
            ..Retry::default()
        };
        let fetched: ModalResult<String> = async {
            let response: proto::AuthTokenGetResponse = self
                .unary(
                    "/modal.client.ModalClient/AuthTokenGet",
                    proto::AuthTokenGetRequest {},
                    Some(retry),
                    vec![],
                )
                .await?;
            if response.token.is_empty() {
                return Err(ModalError::new(
                    "ExecutionError",
                    "Internal error: Did not receive auth token from server. Please contact Modal \
                     support.",
                ));
            }
            Ok(response.token)
        }
        .await;
        let token = fetched.and_then(|token| {
            let claims = jwt_claims(&token).ok_or_else(|| {
                plain(
                    "ValueError",
                    "Internal error: Cannot parse auth token. Please contact Modal support.",
                )
            })?;
            Ok((token, claims))
        });
        match token {
            Ok((token, claims)) => {
                let t = now();
                let expiry = match claims.get("exp").and_then(serde_json::Value::as_f64) {
                    Some(exp) => exp,
                    None => {
                        tracing::warn!("x-modal-auth-token does not contain exp field");
                        t + AUTH_DEFAULT_EXPIRY_OFFSET
                    }
                };
                state.token = token;
                state.expiry = expiry;
                let fraction = AUTH_REFRESH_FRACTION + fastrand::f64() * AUTH_REFRESH_JITTER;
                state.refresh_at = t + (expiry - t).max(0.0) * fraction;
                state.retry_after = 0.0;
                state.backoff = AUTH_FAILURE_BACKOFF_BASE;
                Ok(())
            }
            Err(error) => {
                if !(error.is("AuthError") || error.is("PermissionDeniedError")) {
                    state.retry_after = now() + state.backoff;
                    state.backoff = (state.backoff * 2.0).min(AUTH_FAILURE_BACKOFF_MAX);
                }
                Err(error)
            }
        }
    }

    /// The `x-modal-auth-token` header of V2 sandbox calls.
    pub(crate) async fn auth_metadata(&self) -> ModalResult<Vec<(String, String)>> {
        Ok(vec![("x-modal-auth-token".into(), self.auth_token().await?)])
    }

    /// `App.lookup(name, create_if_missing=...)`: the id of the app.
    pub async fn lookup_app(
        &self,
        name: &str,
        environment_name: Option<&str>,
        create_if_missing: bool,
    ) -> ModalResult<String> {
        let environment_name = environment_name
            .filter(|n| !n.is_empty())
            .map_or_else(|| self.inner.config.environment(), str::to_owned);
        let request = proto::AppGetOrCreateRequest {
            app_name: name.to_owned(),
            environment_name,
            object_creation_type: if create_if_missing {
                proto::OBJECT_CREATION_TYPE_CREATE_IF_MISSING
            } else {
                proto::OBJECT_CREATION_TYPE_UNSPECIFIED
            },
        };
        let response: proto::AppGetOrCreateResponse = self
            .unary(
                "/modal.client.ModalClient/AppGetOrCreate",
                request,
                Some(Retry::default()),
                vec![],
            )
            .await?;
        Ok(response.app_id)
    }

    /// The image builder version of an environment
    /// (`_get_environment_cached(name).settings.image_builder_version`).
    pub(crate) async fn environment_builder_version(&self, name: &str) -> ModalResult<String> {
        if let Some(version) =
            self.inner.environments.lock().map_err(|_| poisoned())?.get(name).cloned()
        {
            return Ok(version);
        }
        let request = proto::EnvironmentGetOrCreateRequest {
            deployment_name: name.to_owned(),
            object_creation_type: proto::OBJECT_CREATION_TYPE_UNSPECIFIED,
        };
        let response: proto::EnvironmentGetOrCreateResponse = self
            .unary(
                "/modal.client.ModalClient/EnvironmentGetOrCreate",
                request,
                Some(Retry::default()),
                vec![],
            )
            .await?;
        let version = response
            .metadata
            .and_then(|m| m.settings)
            .map(|s| s.image_builder_version)
            .unwrap_or_default();
        self.inner
            .environments
            .lock()
            .map_err(|_| poisoned())?
            .insert(name.to_owned(), version.clone());
        Ok(version)
    }

    /// The client type sent (`CLIENT_TYPE_CLIENT` outside containers).
    pub fn client_type(&self) -> i32 {
        self.inner.client_type
    }
}

fn poisoned() -> ModalError {
    plain("RuntimeError", "lock poisoned")
}

fn insert(map: &mut MetadataMap, key: &str, value: &str) {
    if let (Ok(key), Ok(value)) =
        (MetadataKey::from_bytes(key.as_bytes()), MetadataValue::try_from(value))
    {
        map.insert(key, value);
    }
}

/// The error raised after the last attempt (`process_exception_before_retry`):
/// a timeout becomes `ConnectionError`.
fn final_error(error: Option<Status>) -> ModalError {
    match error {
        Some(status) => from_status(&status),
        None => ModalError::new("ConnectionError", ""),
    }
}

/// The `RPCRetryPolicy` in the status details, if the server sent one.
fn retry_policy(status: &Status) -> Option<proto::RpcRetryPolicy> {
    let details = status.details();
    if details.is_empty() {
        return None;
    }
    let rpc_status = <proto::RpcStatus as prost::Message>::decode(details).ok()?;
    rpc_status
        .details
        .iter()
        .find(|any| any.type_url.ends_with("/modal.client.RPCRetryPolicy"))
        .and_then(|any| {
            <proto::RpcRetryPolicy as prost::Message>::decode(any.value.as_slice()).ok()
        })
}

/// The `User-Agent` of grpclib in the Python client, lowercased.
fn user_agent() -> String {
    let (system, _) = platform();
    format!("modal-client/{CLIENT_VERSION} ({system}; cpython/{PYTHON_VERSION})").to_lowercase()
}

/// `create_channel`: an endpoint for one `http`/`https` URL and the
/// connector of its `ModalChannel`; `https` uses `tls`.
pub(crate) fn endpoint(
    config: &ModalConfig,
    url: &str,
    tls: Tls,
) -> ModalResult<(Endpoint, Connector, Option<String>)> {
    let (scheme, rest) = url.split_once("://").unwrap_or(("", url));
    if scheme != "http" && scheme != "https" {
        return Err(plain("Exception", format!("Unknown scheme: {scheme}")));
    }
    let netloc = rest.split('/').next().unwrap_or_default();
    let host = hostname(url).unwrap_or_default();
    let port_text = match netloc.rsplit_once(']') {
        Some((_, after)) => after.strip_prefix(':'),
        None => netloc.split_once(':').map(|(_, port)| port),
    };
    let port = match port_text {
        None | Some("") => {
            if scheme == "https" {
                443
            } else {
                80
            }
        }
        Some(port) => port.parse::<u16>().map_err(|_| {
            plain("ValueError", format!("invalid literal for int() with base 10: '{port}'"))
        })?,
    };
    let invalid = |e: tonic::transport::Error| plain("ValueError", e.to_string());
    // The connector runs TLS itself; the origin keeps the `https` scheme
    // of the requests.
    let mut endpoint = Endpoint::from_shared(format!("http://{netloc}"))
        .map_err(invalid)?
        .user_agent(user_agent())
        .map_err(invalid)?
        .http2_keep_alive_interval(Duration::from_secs(30))
        .keep_alive_timeout(Duration::from_secs(10))
        .keep_alive_while_idle(true)
        .initial_connection_window_size(64 * 1024 * 1024)
        .initial_stream_window_size(64 * 1024 * 1024);
    let tls = if scheme == "https" {
        let origin = format!("https://{netloc}")
            .parse::<tonic::transport::Uri>()
            .map_err(|e| plain("ValueError", e.to_string()))?;
        endpoint = endpoint.origin(origin);
        tls
    } else {
        Tls::None
    };
    let connector = Connector::new(config.clone(), host.clone(), port, tls)
        .map_err(|e| plain("OSError", e.to_string()))?;
    Ok((endpoint, connector, (!host.is_empty()).then_some(host)))
}

/// Seconds the candidate at index `i` waits for the earlier ones.
const STAGGER_DELAY: f64 = 3.0;

/// One round of `create_channel_with_fallbacks`: the URLs race, each later
/// one starting `STAGGER_DELAY` seconds after the previous one or as soon
/// as it fails; the first to connect wins.
async fn connect_once(
    config: &ModalConfig,
    server_url: &str,
) -> ModalResult<(Channel, Option<String>)> {
    let urls: Vec<String> = server_url.split(',').map(|u| u.trim().to_owned()).collect();
    let failed: Arc<Vec<Notify>> = Arc::new(urls.iter().map(|_| Notify::new()).collect());
    let mut tasks = tokio::task::JoinSet::new();
    for (index, url) in urls.into_iter().enumerate() {
        let failed = failed.clone();
        let config = config.clone();
        tasks.spawn(async move {
            if index > 0 {
                let wait = secs(index as f64 * STAGGER_DELAY);
                let _ = tokio::time::timeout(wait, failed[index - 1].notified()).await;
            }
            let result = async {
                let (endpoint, connector, host) = endpoint(&config, &url, Tls::Certifi)?;
                let channel = endpoint
                    .connect_with_connector(connector)
                    .await
                    .map_err(|e| ModalError::new("OSError", e.to_string()))?;
                Ok::<_, ModalError>((channel, host))
            }
            .await;
            if result.is_err() {
                failed[index].notify_one();
            }
            result
        });
    }
    let mut first_error = None;
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok(Ok(channel)) => return Ok(channel),
            Ok(Err(error)) => {
                first_error.get_or_insert(error);
            }
            Err(error) => {
                first_error.get_or_insert(plain("RuntimeError", error.to_string()));
            }
        }
    }
    let cause = first_error.map(|e| e.message).unwrap_or_default();
    tracing::debug!(%cause, "connecting to the Modal server failed");
    Err(ModalError::new("ConnectionError", "Could not connect to the Modal server."))
}

/// `@retry(n_attempts, base_delay, max_delay, attempt_timeout, total_timeout)`
/// of `modal._utils.async_utils`.
pub(crate) async fn with_retries<T, F, Fut>(
    n_attempts: u32,
    base_delay: f64,
    max_delay: f64,
    attempt_timeout: f64,
    total_timeout: f64,
    mut attempt: F,
) -> ModalResult<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = ModalResult<T>>,
{
    let start = Instant::now();
    let mut delay = base_delay;
    let mut n = 0;
    loop {
        n += 1;
        let result = match tokio::time::timeout(secs(attempt_timeout), attempt()).await {
            Ok(result) => result,
            Err(_) => Err(ModalError::new("TimeoutError", "")),
        };
        match result {
            Ok(value) => return Ok(value),
            Err(error) => {
                if n >= n_attempts || start.elapsed().as_secs_f64() + delay >= total_timeout {
                    return Err(error);
                }
            }
        }
        tokio::time::sleep(secs(delay)).await;
        delay = (delay * 2.0).min(max_delay);
    }
}

async fn connect_with_fallbacks(
    config: ModalConfig,
    server_url: String,
) -> ModalResult<(Channel, Option<String>)> {
    with_retries(18, 0.1, 5.0, 10.0, 63.0, || connect_once(&config, &server_url)).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_hosts_and_jwts() {
        assert_eq!(hostname("https://api.modal.com").as_deref(), Some("api.modal.com"));
        assert_eq!(hostname("http://127.0.0.1:8080/x").as_deref(), Some("127.0.0.1"));
        assert_eq!(hostname("http://[::1]:1").as_deref(), Some("::1"));
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(r#"{"exp":12}"#);
        assert_eq!(jwt_exp(&format!("h.{payload}.s")), Some(12.0));
        assert_eq!(jwt_exp("nope"), None);
    }

    #[test]
    fn names_windows_releases_like_platform() {
        assert_eq!(windows_release((10, 0, 19045), true), "10");
        assert_eq!(windows_release((10, 0, 22631), true), "11");
        assert_eq!(windows_release((10, 0, 20348), false), "2022Server");
        assert_eq!(windows_release((6, 1, 7601), true), "7");
        assert_eq!(windows_release((4, 0, 0), true), "");
        assert!(!os_release().is_empty());
    }
}
