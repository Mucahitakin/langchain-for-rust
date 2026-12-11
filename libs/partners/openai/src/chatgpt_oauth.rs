//! ChatGPT OAuth helpers for [`ChatOpenAiCodex`](crate::ChatOpenAiCodex),
//! LangChain's `langchain_openai.chatgpt_oauth`: the OAuth 2.0
//! Authorization Code Flow with PKCE against OpenAI's auth endpoints (a
//! loopback callback server on `localhost:1455`), the device-code flow, a
//! file-backed token store with refresh, and JWT claim extraction.
//!
//! These are not an official OpenAI API integration. Use them only where
//! your OpenAI account, workspace, plan and OpenAI's terms permit
//! ChatGPT-authenticated Codex access. The default store,
//! `~/.langchain/chatgpt-auth.json`, is distinct from `~/.codex/auth.json`
//! so refresh-token rotation here does not break Codex CLI sessions.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use chrono::{DateTime, NaiveDateTime, TimeDelta, Utc};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// The Codex/ChatGPT OAuth client id.
pub const CHATGPT_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
/// The authorize endpoint.
pub const CHATGPT_AUTHORIZE_URL: &str = "https://auth.openai.com/oauth/authorize";
/// The token endpoint.
pub const CHATGPT_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";
/// The device-code start endpoint.
pub const CHATGPT_DEVICE_CODE_URL: &str =
    "https://auth.openai.com/api/accounts/deviceauth/usercode";
/// The device-code poll endpoint.
pub const CHATGPT_DEVICE_TOKEN_URL: &str = "https://auth.openai.com/api/accounts/deviceauth/token";
/// The redirect URI of the device-code token exchange.
pub const CHATGPT_DEVICE_REDIRECT_URI: &str = "https://auth.openai.com/deviceauth/callback";
/// The ID-token claim holding the ChatGPT account details.
pub const CHATGPT_AUTH_CLAIMS_NAMESPACE: &str = "https://api.openai.com/auth";
/// The loopback callback host.
pub const DEFAULT_REDIRECT_HOST: &str = "localhost";
/// The loopback callback port.
pub const DEFAULT_REDIRECT_PORT: u16 = 1455;
/// The loopback callback path.
pub const DEFAULT_REDIRECT_PATH: &str = "/auth/callback";
/// The requested scopes.
pub const DEFAULT_SCOPE: &str = "openid profile email offline_access";
/// How long before expiry a token is refreshed: 5 minutes.
pub const DEFAULT_REFRESH_SKEW: TimeDelta = TimeDelta::minutes(5);

/// `DEFAULT_STORE_PATH`: `~/.langchain/chatgpt-auth.json`.
pub fn default_store_path() -> PathBuf {
    home_dir().join(".langchain").join("chatgpt-auth.json")
}

/// `Path.home()`.
fn home_dir() -> PathBuf {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var).map_or_else(|| PathBuf::from("."), PathBuf::from)
}

/// What the OAuth helpers fail with, by the Python exception they mirror.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OAuthError {
    /// `_ChatGPTOAuthRefreshError`: the refresh token was rejected or a
    /// token response was unusable; sign in again.
    Refresh(String),
    /// `FileNotFoundError`: no token is stored.
    NotFound(String),
    /// `TimeoutError`.
    Timeout(String),
    /// `ValueError`.
    Value(String),
    /// The sign-in was cancelled.
    Cancelled(String),
    /// `RuntimeError` and transport failures.
    Runtime(String),
}

impl OAuthError {
    /// The message.
    pub fn message(&self) -> &str {
        match self {
            Self::Refresh(m)
            | Self::NotFound(m)
            | Self::Timeout(m)
            | Self::Value(m)
            | Self::Cancelled(m)
            | Self::Runtime(m) => m,
        }
    }
}

impl fmt::Display for OAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for OAuthError {}

impl From<OAuthError> for langchain_core::Error {
    fn from(error: OAuthError) -> Self {
        Self::Config(error.to_string())
    }
}

type OAuthResult<T> = std::result::Result<T, OAuthError>;

/// A ChatGPT OAuth token bundle, `_ChatGPTToken`. The secrets are left out
/// of `Debug`.
#[derive(Clone, PartialEq, Eq)]
pub struct ChatGptToken {
    access_token: String,
    refresh_token: String,
    expires_at: DateTime<Utc>,
    /// `chatgpt_account_id` of the ID token.
    pub account_id: Option<String>,
    /// `chatgpt_plan_type` of the ID token.
    pub plan_type: Option<String>,
    /// `chatgpt_user_id` of the ID token.
    pub user_id: Option<String>,
    id_token: Option<String>,
}

impl fmt::Debug for ChatGptToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChatGptToken")
            .field("expires_at", &self.expires_at)
            .field("account_id", &self.account_id)
            .field("plan_type", &self.plan_type)
            .field("user_id", &self.user_id)
            .finish_non_exhaustive()
    }
}

impl ChatGptToken {
    /// A token; the secrets must not be empty.
    ///
    /// # Errors
    ///
    /// [`OAuthError::Value`] for an empty access or refresh token.
    pub fn new(
        access_token: impl Into<String>,
        refresh_token: impl Into<String>,
        expires_at: DateTime<Utc>,
    ) -> OAuthResult<Self> {
        let (access_token, refresh_token) = (access_token.into(), refresh_token.into());
        if access_token.is_empty() {
            return Err(OAuthError::Value("`access_token` must be a non-empty string.".into()));
        }
        if refresh_token.is_empty() {
            return Err(OAuthError::Value("`refresh_token` must be a non-empty string.".into()));
        }
        Ok(Self {
            access_token,
            refresh_token,
            expires_at,
            account_id: None,
            plan_type: None,
            user_id: None,
            id_token: None,
        })
    }

    /// The access token.
    pub fn access_token(&self) -> &str {
        &self.access_token
    }

    /// The refresh token.
    pub fn refresh_token(&self) -> &str {
        &self.refresh_token
    }

    /// The raw ID token.
    pub fn id_token(&self) -> Option<&str> {
        self.id_token.as_deref()
    }

    /// When the access token expires.
    pub fn expires_at(&self) -> DateTime<Utc> {
        self.expires_at
    }

    /// Whether the token is past, or within `skew` of, expiry.
    pub fn is_expired(&self, skew: TimeDelta) -> bool {
        Utc::now() >= self.expires_at - skew
    }
}

/// A refresh-aware token source, `_ChatGPTOAuthTokenProvider`.
#[async_trait]
pub trait ChatGptTokenProvider: Send + Sync {
    /// A current token, refreshed if needed.
    async fn get_token(&self) -> OAuthResult<ChatGptToken>;

    /// Only the access token.
    async fn get_access_token(&self) -> OAuthResult<String> {
        Ok(self.get_token().await?.access_token)
    }
}

/// `decode_jwt_claims`: a JWT's payload without signature verification,
/// for local claim extraction only; empty when malformed.
pub fn decode_jwt_claims(token: &str) -> Map<String, Value> {
    if token.matches('.').count() < 2 {
        return Map::new();
    }
    let payload = token.split('.').nth(1).unwrap_or_default();
    // `urlsafe_b64decode` with the missing padding added.
    let bytes = base64::engine::general_purpose::URL_SAFE
        .decode(format!("{payload}{}", "=".repeat((4 - payload.len() % 4) % 4)));
    match bytes.ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
        Some(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

/// `_extract_chatgpt_claims`.
fn extract_claims(id_token: Option<&str>) -> [Option<String>; 3] {
    let mut out = [None, None, None];
    let Some(id_token) = id_token.filter(|t| !t.is_empty()) else { return out };
    let claims = decode_jwt_claims(id_token);
    if let Some(Value::Object(auth)) = claims.get(CHATGPT_AUTH_CLAIMS_NAMESPACE) {
        let get = |k: &str| auth.get(k).and_then(Value::as_str).map(str::to_owned);
        out = [get("chatgpt_account_id"), get("chatgpt_plan_type"), get("chatgpt_user_id")];
    }
    if out[0].is_none() {
        tracing::debug!(
            "No `chatgpt_account_id` claim extracted from the ChatGPT id_token; the \
             `ChatGPT-Account-Id` header will be omitted."
        );
    }
    out
}

fn truthy_str(payload: &Map<String, Value>, key: &str) -> Option<String> {
    payload.get(key).and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
}

/// `_expires_at_from_response`.
fn expires_at_from_response(payload: &Map<String, Value>) -> OAuthResult<DateTime<Utc>> {
    let raw = payload.get("expires_in").unwrap_or(&Value::Null);
    let invalid = || {
        OAuthError::Refresh(format!(
            "OAuth token response had invalid `expires_in`: {}",
            langchain_core::utils::python::repr_value(raw)
        ))
    };
    let expires_in: i64 = match raw {
        Value::Null => 0,
        Value::Bool(b) => i64::from(*b),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i,
            // `int(3600.5)` truncates.
            None => n
                .as_f64()
                .filter(|f| f.is_finite())
                .map(|f| f.trunc() as i64)
                .ok_or_else(invalid)?,
        },
        Value::String(s) => s.trim().replace('_', "").parse().map_err(|_| invalid())?,
        _ => return Err(invalid()),
    };
    if expires_in <= 0 {
        return Err(OAuthError::Refresh(
            "OAuth token response had missing or non-positive `expires_in`; refusing to store an \
             immediately-expired token."
                .into(),
        ));
    }
    Ok(Utc::now() + TimeDelta::seconds(expires_in))
}

/// `_token_from_response`: a token from a token-endpoint response.
///
/// # Errors
///
/// [`OAuthError::Refresh`] without an access token, without any refresh
/// token, or with an unusable `expires_in`.
pub fn token_from_response(
    payload: &Map<String, Value>,
    fallback_refresh_token: Option<&str>,
) -> OAuthResult<ChatGptToken> {
    let Some(access_token) = truthy_str(payload, "access_token") else {
        return Err(OAuthError::Refresh(
            "OAuth token response did not include an `access_token`.".into(),
        ));
    };
    let id_token = payload.get("id_token").and_then(Value::as_str).map(str::to_owned);
    let [account_id, plan_type, user_id] = extract_claims(id_token.as_deref());
    let refresh_token = truthy_str(payload, "refresh_token")
        .or_else(|| fallback_refresh_token.filter(|t| !t.is_empty()).map(str::to_owned));
    let Some(refresh_token) = refresh_token else {
        return Err(OAuthError::Refresh(
            "OAuth token response did not include a `refresh_token` and no prior refresh token \
             was available; re-run `login_chatgpt()`."
                .into(),
        ));
    };
    let expires_at = expires_at_from_response(payload)?;
    let mut token = ChatGptToken::new(access_token, refresh_token, expires_at)?;
    token.account_id = account_id;
    token.plan_type = plan_type;
    token.user_id = user_id;
    token.id_token = id_token;
    Ok(token)
}

/// Python's `datetime.isoformat()` of a UTC time.
fn isoformat(at: DateTime<Utc>) -> String {
    if at.timestamp_subsec_micros() == 0 {
        at.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()
    } else {
        at.format("%Y-%m-%dT%H:%M:%S%.6f+00:00").to_string()
    }
}

/// `datetime.fromisoformat`, naive times taken as UTC.
fn parse_isoformat(text: &str) -> Option<DateTime<Utc>> {
    if let Ok(at) = DateTime::parse_from_rfc3339(text) {
        return Some(at.with_timezone(&Utc));
    }
    if let Ok(at) = DateTime::parse_from_str(text, "%Y-%m-%d %H:%M:%S%.f%:z") {
        return Some(at.with_timezone(&Utc));
    }
    for format in ["%Y-%m-%dT%H:%M:%S%.f", "%Y-%m-%d %H:%M:%S%.f", "%Y-%m-%dT%H:%M"] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(text, format) {
            return Some(naive.and_utc());
        }
    }
    chrono::NaiveDate::parse_from_str(text, "%Y-%m-%d")
        .ok()
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .map(|n| n.and_utc())
}

/// `_serialize_token`.
fn serialize_token(token: &ChatGptToken) -> Map<String, Value> {
    let opt = |v: &Option<String>| v.clone().map_or(Value::Null, Value::String);
    let mut map = Map::new();
    map.insert("access_token".into(), token.access_token.clone().into());
    map.insert("refresh_token".into(), token.refresh_token.clone().into());
    map.insert("expires_at".into(), isoformat(token.expires_at).into());
    map.insert("account_id".into(), opt(&token.account_id));
    map.insert("plan_type".into(), opt(&token.plan_type));
    map.insert("user_id".into(), opt(&token.user_id));
    map.insert("id_token".into(), opt(&token.id_token));
    map
}

/// `_deserialize_token`; the error is the `KeyError`/`ValueError` text.
fn deserialize_token(data: &Value) -> std::result::Result<ChatGptToken, String> {
    let Value::Object(data) = data else {
        return Err(format!("'{}' object has no attribute 'get'", python_type(data)));
    };
    let expires_at = match data.get("expires_at") {
        Some(Value::String(s)) => parse_isoformat(s).ok_or_else(|| {
            format!("Invalid isoformat string: {}", langchain_core::utils::python::repr_str(s))
        })?,
        Some(Value::Number(n)) => {
            let seconds = n.as_f64().unwrap_or_default();
            DateTime::from_timestamp_micros((seconds * 1e6).round() as i64)
                .ok_or_else(|| "year is out of range".to_owned())?
        }
        _ => return Err("Stored token is missing `expires_at`.".into()),
    };
    let required = |key: &str| {
        data.get(key).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| format!("'{key}'"))
    };
    let optional = |key: &str| data.get(key).and_then(Value::as_str).map(str::to_owned);
    let mut token =
        ChatGptToken::new(required("access_token")?, required("refresh_token")?, expires_at)
            .map_err(|e| e.to_string())?;
    token.account_id = optional("account_id");
    token.plan_type = optional("plan_type");
    token.user_id = optional("user_id");
    token.id_token = optional("id_token");
    Ok(token)
}

fn python_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// `_chmod_warn`: best-effort permissions, a warning on failure. A no-op
/// where POSIX permissions do not exist.
#[cfg_attr(not(unix), allow(clippy::unnecessary_wraps, unused_variables))]
fn chmod_warn(path: &Path, mode: u32) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Err(e) = std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)) {
            tracing::warn!(
                "Failed to set permissions {mode:o} on {}: {e} — token store may not have private \
                 permissions on this filesystem.",
                path.display()
            );
        }
    }
}

/// `path` with `suffix` added to its file name.
fn with_added_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.file_name().map(std::ffi::OsStr::to_os_string).unwrap_or_default();
    name.push(suffix);
    path.with_file_name(name)
}

/// `json.dumps(data, indent=2, sort_keys=True)`.
fn dumps_indented_sorted(data: &Map<String, Value>) -> String {
    fn sort(value: &Value) -> Value {
        match value {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                Value::Object(keys.into_iter().map(|k| (k.clone(), sort(&map[k]))).collect())
            }
            Value::Array(items) => Value::Array(items.iter().map(sort).collect()),
            other => other.clone(),
        }
    }
    let pretty =
        serde_json::to_string_pretty(&sort(&Value::Object(data.clone()))).unwrap_or_default();
    // `ensure_ascii=True`.
    let mut out = String::with_capacity(pretty.len());
    for c in pretty.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0_u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// `_atomic_write_private_json`: `data` written with private permissions
/// through a temporary file.
fn atomic_write_private_json(path: &Path, data: &Map<String, Value>) -> std::io::Result<()> {
    use std::io::Write as _;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
        chmod_warn(parent, 0o700);
    }
    let tmp = with_added_suffix(path, ".tmp");
    let payload = dumps_indented_sorted(data);
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let written = options.open(&tmp).and_then(|mut file| file.write_all(payload.as_bytes()));
    if let Err(e) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    std::fs::rename(&tmp, path)?;
    chmod_warn(path, 0o600);
    Ok(())
}

/// `_file_lock`: an exclusive lock on the sibling `.lock` file, held until
/// the returned file is dropped. Where Python has no `fcntl` (Windows) the
/// lock is skipped with its warning.
fn file_lock(path: &Path) -> OAuthResult<std::fs::File> {
    let lock_path = with_added_suffix(path, ".lock");
    if let Some(parent) = lock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| OAuthError::Runtime(e.to_string()))?;
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true).create(true).truncate(false);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(&lock_path).map_err(|e| OAuthError::Runtime(e.to_string()))?;
    #[cfg(unix)]
    if let Err(e) = file.lock() {
        tracing::warn!(
            "fcntl.flock failed on {}: {e} — token store is not protected against cross-process \
             races.",
            lock_path.display()
        );
    }
    #[cfg(not(unix))]
    tracing::warn!(
        "fcntl is unavailable on this platform; ChatGPT token store at {} is not protected \
         against cross-process races.",
        path.display()
    );
    Ok(file)
}

/// `_redact`.
fn redact(value: &str) -> String {
    if value.is_empty() {
        "<empty>".into()
    } else {
        format!("<redacted len={}>", value.chars().count())
    }
}

/// A form POST's status, JSON body (if any) and text.
struct FormResponse {
    status: u16,
    json: Option<Value>,
    text: String,
}

/// POSTs `data` as a form with `Accept: application/json`, as `httpx`
/// does (no redirects followed).
async fn send_form(
    url: &str,
    data: &[(&str, &str)],
    timeout: Duration,
) -> OAuthResult<FormResponse> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .build()
        .map_err(|e| OAuthError::Runtime(e.to_string()))?;
    let body = url::form_urlencoded::Serializer::new(String::new()).extend_pairs(data).finish();
    let response = client
        .post(url)
        .header("accept", "application/json")
        .header("content-type", "application/x-www-form-urlencoded")
        .body(body)
        .send()
        .await
        .map_err(|e| {
            if e.is_timeout() {
                OAuthError::Timeout(e.to_string())
            } else {
                OAuthError::Runtime(e.to_string())
            }
        })?;
    let status = response.status().as_u16();
    let text = response.text().await.map_err(|e| OAuthError::Runtime(e.to_string()))?;
    let json = serde_json::from_str(&text).ok();
    Ok(FormResponse { status, json, text })
}

/// `_parse_oauth_error`.
fn parse_oauth_error(response: &FormResponse) -> (Option<String>, String) {
    let head: String = response.text.chars().take(500).collect();
    match &response.json {
        Some(Value::Object(payload)) => {
            let error = payload.get("error").unwrap_or(&Value::Null);
            let error_text = match error {
                Value::String(s) => s.clone(),
                Value::Null => "None".into(),
                other => langchain_core::utils::python::repr_value(other),
            };
            let description = match payload.get("error_description") {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                None | Some(Value::Null | Value::String(_)) => String::new(),
                Some(Value::Bool(false)) => String::new(),
                Some(other) => langchain_core::utils::python::repr_value(other),
            };
            let excerpt = format!("{error_text}: {description}");
            let excerpt = excerpt.trim_matches([':', ' ']).to_owned();
            let excerpt = if excerpt.is_empty() { head } else { excerpt };
            (error.as_str().map(str::to_owned), excerpt)
        }
        _ => (None, head),
    }
}

/// `_raise_for_oauth_response`.
fn raise_for_oauth_response(url: &str, response: &FormResponse) -> OAuthResult<()> {
    if response.status < 400 {
        return Ok(());
    }
    let (code, excerpt) = parse_oauth_error(response);
    if code.as_deref() == Some("invalid_grant") {
        return Err(OAuthError::Refresh(
            "ChatGPT refresh token is no longer valid (`invalid_grant`). Re-run `login_chatgpt()` \
             to obtain a new token."
                .into(),
        ));
    }
    Err(OAuthError::Runtime(format!(
        "OAuth request to {url} failed with status {}: {excerpt}",
        response.status
    )))
}

fn json_object(response: FormResponse) -> OAuthResult<Map<String, Value>> {
    match response.json {
        Some(Value::Object(map)) => Ok(map),
        _ => Err(OAuthError::Runtime(format!(
            "OAuth response was not a JSON object: {}",
            response.text.chars().take(500).collect::<String>()
        ))),
    }
}

/// `_post_form`: a form POST whose JSON body is returned.
///
/// # Errors
///
/// [`OAuthError::Refresh`] for `invalid_grant`, [`OAuthError::Runtime`] for
/// other failures.
pub async fn post_form(
    url: &str,
    data: &[(&str, &str)],
    timeout: Duration,
) -> OAuthResult<Map<String, Value>> {
    let response = send_form(url, data, timeout).await?;
    raise_for_oauth_response(url, &response)?;
    json_object(response)
}

/// `_post_device_poll_form`: pending errors are returned as bodies.
async fn post_device_poll_form(
    url: &str,
    data: &[(&str, &str)],
    timeout: Duration,
) -> OAuthResult<Map<String, Value>> {
    let response = send_form(url, data, timeout).await?;
    if response.status >= 400 {
        let (code, _) = parse_oauth_error(&response);
        if !matches!(code.as_deref(), Some("authorization_pending" | "slow_down")) {
            raise_for_oauth_response(url, &response)?;
        }
    }
    json_object(response)
}

/// `_FileChatGPTOAuthTokenProvider`: tokens stored at `path` with private
/// permissions and refreshed on read within `refresh_skew` of expiry. A
/// refresh response without a refresh token keeps the previous one.
pub struct FileChatGptTokenProvider {
    path: PathBuf,
    client_id: String,
    token_url: String,
    refresh_skew: TimeDelta,
    timeout: Duration,
    cached: tokio::sync::Mutex<Option<ChatGptToken>>,
}

impl fmt::Debug for FileChatGptTokenProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileChatGptTokenProvider")
            .field("path", &self.path)
            .field("client_id", &self.client_id)
            .field("token_url", &self.token_url)
            .finish_non_exhaustive()
    }
}

impl Default for FileChatGptTokenProvider {
    fn default() -> Self {
        Self::new(default_store_path())
    }
}

impl FileChatGptTokenProvider {
    /// A provider of the store at `path`, with the default client id, token
    /// endpoint, refresh skew and 30-second timeout.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            client_id: CHATGPT_CLIENT_ID.into(),
            token_url: CHATGPT_TOKEN_URL.into(),
            refresh_skew: DEFAULT_REFRESH_SKEW,
            timeout: Duration::from_secs(30),
            cached: tokio::sync::Mutex::new(None),
        }
    }

    /// `from_default_store`: all defaults.
    pub fn from_default_store() -> Self {
        Self::default()
    }

    /// Sets the OAuth client id.
    #[must_use]
    pub fn with_client_id(mut self, client_id: impl Into<String>) -> Self {
        self.client_id = client_id.into();
        self
    }

    /// Sets the token endpoint used to refresh.
    #[must_use]
    pub fn with_token_url(mut self, token_url: impl Into<String>) -> Self {
        self.token_url = token_url.into();
        self
    }

    /// Sets how long before expiry a token is refreshed.
    #[must_use]
    pub fn with_refresh_skew(mut self, skew: TimeDelta) -> Self {
        self.refresh_skew = skew;
        self
    }

    /// Sets the refresh request timeout.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// The store path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `_read_from_disk`: the stored token without refreshing, `None` when
    /// no store exists.
    ///
    /// # Errors
    ///
    /// [`OAuthError::Runtime`] when the file exists but cannot be read or
    /// parsed.
    pub fn read_from_disk(&self) -> OAuthResult<Option<ChatGptToken>> {
        let path = self.path.display();
        if !self.path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&self.path).map_err(|e| {
            OAuthError::Runtime(format!(
                "Failed to read ChatGPT token store at {path}: {e}. Repair file \
                 permissions/encoding or delete the file and re-run `login_chatgpt()`."
            ))
        })?;
        let data: Value = serde_json::from_str(&text).map_err(|e| {
            OAuthError::Runtime(format!(
                "ChatGPT token store at {path} is not valid JSON: {e}. Delete the file and re-run \
                 `login_chatgpt()`."
            ))
        })?;
        deserialize_token(&data).map(Some).map_err(|e| {
            OAuthError::Runtime(format!(
                "ChatGPT token store at {path} is missing required fields ({e}). Delete the file \
                 and re-run `login_chatgpt()`."
            ))
        })
    }

    fn write_to_disk(&self, token: &ChatGptToken) -> OAuthResult<()> {
        atomic_write_private_json(&self.path, &serialize_token(token))
            .map_err(|e| OAuthError::Runtime(e.to_string()))
    }

    /// `save`: persists `token` and caches it.
    ///
    /// # Errors
    ///
    /// Write failures.
    pub async fn save(&self, token: &ChatGptToken) -> OAuthResult<()> {
        let mut cached = self.cached.lock().await;
        let _lock = file_lock(&self.path)?;
        self.write_to_disk(token)?;
        *cached = Some(token.clone());
        Ok(())
    }

    /// `_load_existing_before_refresh`.
    fn load_existing_before_refresh(
        &self,
        cached: Option<&ChatGptToken>,
    ) -> OAuthResult<ChatGptToken> {
        let existing = match cached {
            Some(token) => token.clone(),
            None => self.read_from_disk()?.ok_or_else(|| {
                OAuthError::NotFound(format!(
                    "No ChatGPT OAuth token found at {}. Run \
                     `langchain_openai.chatgpt_oauth.login_chatgpt()` first.",
                    self.path.display()
                ))
            })?,
        };
        if !existing.is_expired(self.refresh_skew) {
            return Ok(existing);
        }
        // Another process may have refreshed it already.
        Ok(self.read_from_disk()?.unwrap_or(existing))
    }
}

#[async_trait]
impl ChatGptTokenProvider for FileChatGptTokenProvider {
    /// `get_token`: the cached or stored token, refreshed through the token
    /// endpoint (and written back) when within the skew of expiry, under an
    /// in-process lock and the store's file lock.
    async fn get_token(&self) -> OAuthResult<ChatGptToken> {
        let mut cached = self.cached.lock().await;
        let _lock = file_lock(&self.path)?;
        let existing = self.load_existing_before_refresh(cached.as_ref())?;
        if !existing.is_expired(self.refresh_skew) {
            *cached = Some(existing.clone());
            return Ok(existing);
        }
        tracing::debug!(
            "Refreshing ChatGPT access token (refresh_token={}).",
            redact(&existing.refresh_token)
        );
        let form = [
            ("grant_type", "refresh_token"),
            ("refresh_token", existing.refresh_token.as_str()),
            ("client_id", self.client_id.as_str()),
        ];
        let response = post_form(&self.token_url, &form, self.timeout).await?;
        let token = token_from_response(&response, Some(&existing.refresh_token))?;
        self.write_to_disk(&token)?;
        *cached = Some(token.clone());
        Ok(token)
    }
}

fn random_bytes(n: usize) -> OAuthResult<Vec<u8>> {
    let mut bytes = vec![0_u8; n];
    getrandom::fill(&mut bytes).map_err(|e| OAuthError::Runtime(e.to_string()))?;
    Ok(bytes)
}

/// `secrets.token_urlsafe(n)`.
pub fn token_urlsafe(n: usize) -> OAuthResult<String> {
    Ok(URL_SAFE_NO_PAD.encode(random_bytes(n)?))
}

/// `_generate_pkce_pair`: `(code_verifier, code_challenge)` with S256.
///
/// # Errors
///
/// When the system has no randomness.
pub fn generate_pkce_pair() -> OAuthResult<(String, String)> {
    let verifier = URL_SAFE_NO_PAD.encode(random_bytes(64)?);
    let challenge = URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes()));
    Ok((verifier, challenge))
}

/// `_build_authorize_url`, against `authorize_url`.
pub fn build_authorize_url(
    authorize_url: &str,
    client_id: &str,
    redirect_uri: &str,
    state: &str,
    code_challenge: &str,
    scope: &str,
) -> String {
    // `urllib.parse.urlencode`: `quote_plus` of keys and values.
    let query = url::form_urlencoded::Serializer::new(String::new())
        .extend_pairs([
            ("client_id", client_id),
            ("response_type", "code"),
            ("redirect_uri", redirect_uri),
            ("scope", scope),
            ("code_challenge", code_challenge),
            ("code_challenge_method", "S256"),
            ("state", state),
        ])
        .finish();
    format!("{authorize_url}?{query}")
}

/// `_validate_loopback_host`.
///
/// # Errors
///
/// [`OAuthError::Value`] for a host other than `localhost` or a loopback
/// address.
pub fn validate_loopback_host(host: &str) -> OAuthResult<()> {
    if host == "localhost" || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback()) {
        return Ok(());
    }
    Err(OAuthError::Value(format!(
        "`host={}` is not a loopback address. The OAuth callback server receives the \
         authorization code in the request URL, so it must bind to a loopback interface \
         (`localhost`, `127.0.0.1`, or `::1`) to avoid exposing the code on the network.",
        langchain_core::utils::python::repr_str(host)
    )))
}

/// `html.escape`.
fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

/// `_oauth_result_html`.
fn oauth_result_html(title: &str, heading: &str, message: &str, success: bool) -> String {
    let accent = if success { "#137333" } else { "#b3261e" };
    let background = if success { "#eef7f0" } else { "#fceeee" };
    let mark = if success { "&check;" } else { "!" };
    format!(
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\
         <title>{title}</title>\
         <style>\
         body{{margin:0;min-height:100vh;display:grid;place-items:center;\
         font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;\
         background:#f8faf9;color:#1f2328}}\
         .panel{{width:min(480px,calc(100vw - 40px));box-sizing:border-box;\
         padding:32px;border:1px solid #d8dee4;border-radius:8px;\
         background:#fff;box-shadow:0 18px 45px rgba(31,35,40,.08)}}\
         .mark{{width:44px;height:44px;border-radius:50%;display:grid;\
         place-items:center;margin-bottom:20px;font-weight:700;font-size:22px}}\
         h1{{font-size:24px;line-height:1.2;margin:0 0 10px}}\
         p{{font-size:15px;line-height:1.5;margin:0;color:#57606a}}\
         @media (prefers-color-scheme: dark){{\
         body{{background:#0d1117;color:#e6edf3}}\
         .panel{{background:#161b22;border-color:#30363d;\
         box-shadow:0 18px 45px rgba(0,0,0,.4)}}\
         p{{color:#9da7b3}}}}\
         </style></head><body>\
         <main class=\"panel\">\
         <div class=\"mark\" style=\"background:{background};color:{accent}\">\
         {mark}</div>\
         <h1>{heading}</h1><p>{message}</p>\
         </main>\
         </body></html>",
        title = html_escape(title),
        heading = html_escape(heading),
        message = html_escape(message),
    )
}

/// A flag that cancels a callback wait, the `cancel_event` of Deep Agents'
/// `_wait_for_oauth_callback`.
#[derive(Debug, Clone, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    /// A flag that is not set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the flag.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    /// Whether the flag is set.
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// `_CallbackHandler.do_GET` for one connection: the request's query
/// values are added to `result`.
async fn handle_callback(
    mut stream: tokio::net::TcpStream,
    callback_path: &str,
    result: &mut HashMap<String, String>,
) {
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 4096];
    while !buffer.windows(4).any(|w| w == b"\r\n\r\n") && buffer.len() < 65536 {
        match tokio::time::timeout(Duration::from_secs(1), stream.read(&mut chunk)).await {
            Ok(Ok(n)) if n > 0 => buffer.extend_from_slice(&chunk[..n]),
            _ => break,
        }
    }
    let request = String::from_utf8_lossy(&buffer);
    let target = request.lines().next().and_then(|line| line.split(' ').nth(1)).unwrap_or("/");
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let path = path.split('#').next().unwrap_or_default();
    if path != callback_path {
        tracing::debug!(
            "Ignoring callback request for unexpected path {path:?} (expected {callback_path:?})."
        );
        let _ = stream.write_all(b"HTTP/1.0 404 Not Found\r\n\r\n").await;
        return;
    }
    let query = query.split('#').next().unwrap_or_default();
    for key in ["code", "state", "error", "error_description"] {
        // `parse_qs`: blank values dropped, the first one kept.
        if let Some((_, value)) =
            url::form_urlencoded::parse(query.as_bytes()).find(|(k, v)| k == key && !v.is_empty())
        {
            result.insert(key.to_owned(), value.into_owned());
        }
    }
    let body = match result.get("error") {
        Some(error) => {
            let description = result.get("error_description");
            tracing::error!(
                "ChatGPT OAuth callback returned error {error:?} ({})",
                description.map_or("no description", String::as_str)
            );
            let message = match description {
                Some(d) => format!("{d} (error: {error})"),
                None => format!(
                    "ChatGPT returned error '{error}'. Close this tab and try `login_chatgpt()` again."
                ),
            };
            oauth_result_html("ChatGPT sign-in failed", "Sign-in failed", &message, false)
        }
        None => oauth_result_html(
            "ChatGPT sign-in complete",
            "You're signed in",
            "ChatGPT sign-in complete. You can close this browser tab and return to your terminal.",
            true,
        ),
    };
    let head = "HTTP/1.0 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\r\n";
    let _ = stream.write_all(head.as_bytes()).await;
    let _ = stream.write_all(body.as_bytes()).await;
    let _ = stream.shutdown().await;
}

/// `_wait_for_callback` (with Deep Agents' cancel flag): serves the
/// loopback callback on `host:port` (IPv4, as `HTTPServer`) until a request
/// to `callback_path` carries a `code` or an `error`, checking `cancel`
/// every `poll_interval`. The server is closed on return.
///
/// # Errors
///
/// [`OAuthError::Runtime`] when the port cannot be bound,
/// [`OAuthError::Timeout`] after `timeout`, [`OAuthError::Cancelled`] when
/// cancelled. `bind_hint` ends the bind error message.
pub async fn wait_for_callback(
    host: &str,
    port: u16,
    callback_path: &str,
    timeout: Duration,
    cancel: Option<&CancelFlag>,
    bind_hint: &str,
) -> OAuthResult<HashMap<String, String>> {
    let bind_error = |e: &dyn fmt::Display| {
        OAuthError::Runtime(format!(
            "Could not bind ChatGPT OAuth callback server on http://{host}:{port}: {e}. {bind_hint}"
        ))
    };
    let addr = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| bind_error(&e))?
        .find(std::net::SocketAddr::is_ipv4)
        .ok_or_else(|| bind_error(&"[Errno -9] Address family for hostname not supported"))?;
    let listener = tokio::net::TcpListener::bind(addr).await.map_err(|e| bind_error(&e))?;
    let deadline = Instant::now() + timeout;
    let mut result = HashMap::new();
    while Instant::now() < deadline {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(OAuthError::Cancelled("Sign-in was cancelled.".into()));
        }
        let poll = Duration::from_secs(1).min(deadline.saturating_duration_since(Instant::now()));
        if let Ok(Ok((stream, _))) = tokio::time::timeout(poll, listener.accept()).await {
            handle_callback(stream, callback_path, &mut result).await;
            if result.contains_key("code") || result.contains_key("error") {
                return Ok(result);
            }
        }
    }
    Err(OAuthError::Timeout(format!(
        "Timed out waiting for ChatGPT OAuth callback on http://{host}:{port}"
    )))
}

/// `webbrowser.open(url)`: whether a browser was launched.
pub fn open_browser(url: &str) -> bool {
    use std::process::{Command, Stdio};
    let mut command = if cfg!(windows) {
        let mut c = Command::new("rundll32");
        c.args(["url.dll,FileProtocolHandler", url]);
        c
    } else if cfg!(target_os = "macos") {
        let mut c = Command::new("open");
        c.arg(url);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().is_ok()
}

/// The OAuth endpoints, OpenAI's by default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OAuthEndpoints {
    /// The authorize endpoint.
    pub authorize_url: String,
    /// The token endpoint.
    pub token_url: String,
    /// The device-code start endpoint.
    pub device_code_url: String,
    /// The device-code poll endpoint.
    pub device_token_url: String,
}

impl Default for OAuthEndpoints {
    fn default() -> Self {
        Self {
            authorize_url: CHATGPT_AUTHORIZE_URL.into(),
            token_url: CHATGPT_TOKEN_URL.into(),
            device_code_url: CHATGPT_DEVICE_CODE_URL.into(),
            device_token_url: CHATGPT_DEVICE_TOKEN_URL.into(),
        }
    }
}

/// The options of [`login_chatgpt`], its keyword arguments.
#[derive(Debug, Clone)]
pub struct LoginOptions {
    /// Where the token is stored; [`default_store_path`] by default.
    pub store_path: Option<PathBuf>,
    /// The OAuth client id.
    pub client_id: String,
    /// The loopback callback host; must be a loopback address.
    pub host: String,
    /// The loopback callback port.
    pub port: u16,
    /// The loopback callback path.
    pub callback_path: String,
    /// The scopes.
    pub scope: String,
    /// Whether the system browser is opened.
    pub open_browser: bool,
    /// How long to wait for the callback.
    pub timeout: Duration,
    /// The OAuth endpoints.
    pub endpoints: OAuthEndpoints,
}

impl Default for LoginOptions {
    fn default() -> Self {
        Self {
            store_path: None,
            client_id: CHATGPT_CLIENT_ID.into(),
            host: DEFAULT_REDIRECT_HOST.into(),
            port: DEFAULT_REDIRECT_PORT,
            callback_path: DEFAULT_REDIRECT_PATH.into(),
            scope: DEFAULT_SCOPE.into(),
            open_browser: true,
            timeout: Duration::from_secs(300),
            endpoints: OAuthEndpoints::default(),
        }
    }
}

/// Checks a callback result as `login_chatgpt` does: state first (CSRF),
/// then a reported error, then the code.
///
/// # Errors
///
/// [`OAuthError::Runtime`] for each failure.
pub fn check_callback(result: &HashMap<String, String>, state: &str) -> OAuthResult<String> {
    if result.get("state").map(String::as_str) != Some(state) {
        return Err(OAuthError::Runtime("ChatGPT OAuth callback state mismatch.".into()));
    }
    if let Some(error) = result.get("error") {
        let description = result.get("error_description").map_or("", String::as_str);
        return Err(OAuthError::Runtime(format!(
            "ChatGPT OAuth callback returned error: {error} {description}"
        )));
    }
    result.get("code").filter(|c| !c.is_empty()).cloned().ok_or_else(|| {
        OAuthError::Runtime("ChatGPT OAuth callback did not include an authorization code.".into())
    })
}

/// `login_chatgpt`: the Authorization Code Flow with PKCE. The authorize
/// URL is printed (and the browser opened when asked), the loopback
/// callback awaited, the code exchanged, and the token saved.
///
/// # Errors
///
/// [`OAuthError::Value`] for a non-loopback host; [`OAuthError::Runtime`]
/// for a bind failure, a state mismatch, an OAuth error or a missing code;
/// [`OAuthError::Timeout`] when no callback arrives in time.
pub async fn login_chatgpt(options: LoginOptions) -> OAuthResult<FileChatGptTokenProvider> {
    validate_loopback_host(&options.host)?;
    let redirect_uri = format!("http://{}:{}{}", options.host, options.port, options.callback_path);
    let state = token_urlsafe(32)?;
    let (verifier, challenge) = generate_pkce_pair()?;
    let authorize_url = build_authorize_url(
        &options.endpoints.authorize_url,
        &options.client_id,
        &redirect_uri,
        &state,
        &challenge,
        &options.scope,
    );
    println!("\nChatGPT sign-in: open the following URL in a browser:\n  {authorize_url}\n");
    tracing::info!("Opening ChatGPT sign-in flow at {}", options.endpoints.authorize_url);
    if options.open_browser && !open_browser(&authorize_url) {
        tracing::warn!("Could not launch a browser. Copy the URL above instead.");
    }
    let result = wait_for_callback(
        &options.host,
        options.port,
        &options.callback_path,
        options.timeout,
        None,
        "Free the port or pass `port=` to `login_chatgpt()` with an unused port.",
    )
    .await?;
    let code = check_callback(&result, &state)?;
    let response = post_form(
        &options.endpoints.token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", &code),
            ("redirect_uri", &redirect_uri),
            ("client_id", &options.client_id),
            ("code_verifier", &verifier),
        ],
        Duration::from_secs(30),
    )
    .await?;
    let token = token_from_response(&response, None)?;
    let provider =
        FileChatGptTokenProvider::new(options.store_path.unwrap_or_else(default_store_path))
            .with_client_id(options.client_id)
            .with_token_url(options.endpoints.token_url);
    provider.save(&token).await?;
    Ok(provider)
}

/// The options of [`login_chatgpt_device`].
#[derive(Debug, Clone)]
pub struct DeviceLoginOptions {
    /// Where the token is stored; [`default_store_path`] by default.
    pub store_path: Option<PathBuf>,
    /// The OAuth client id.
    pub client_id: String,
    /// Time between polls.
    pub poll_interval: Duration,
    /// How long to wait in total.
    pub timeout: Duration,
    /// The OAuth endpoints.
    pub endpoints: OAuthEndpoints,
}

impl Default for DeviceLoginOptions {
    fn default() -> Self {
        Self {
            store_path: None,
            client_id: CHATGPT_CLIENT_ID.into(),
            poll_interval: Duration::from_secs(5),
            timeout: Duration::from_secs(600),
            endpoints: OAuthEndpoints::default(),
        }
    }
}

/// `login_chatgpt_device`: the device-code flow for environments without
/// a browser. The verification URL and user code are logged at `info`,
/// the poll endpoint is polled (5 seconds slower after each `slow_down`),
/// and the resulting code is exchanged and saved.
///
/// # Errors
///
/// [`OAuthError::Runtime`] for a device-code response without its fields
/// or a terminal authorization error; [`OAuthError::Timeout`] when not
/// authorized in time.
pub async fn login_chatgpt_device(
    options: DeviceLoginOptions,
) -> OAuthResult<FileChatGptTokenProvider> {
    let (verifier, challenge) = generate_pkce_pair()?;
    let timeout = Duration::from_secs(30);
    let start = post_form(
        &options.endpoints.device_code_url,
        &[
            ("client_id", &options.client_id),
            ("scope", DEFAULT_SCOPE),
            ("code_challenge", &challenge),
            ("code_challenge_method", "S256"),
        ],
        timeout,
    )
    .await?;
    let device_code = truthy_str(&start, "device_code");
    let user_code = truthy_str(&start, "user_code");
    let verification_uri = truthy_str(&start, "verification_uri")
        .or_else(|| truthy_str(&start, "verification_uri_complete"));
    let (Some(device_code), Some(user_code), Some(verification_uri)) =
        (device_code, user_code, verification_uri)
    else {
        return Err(OAuthError::Runtime(
            "ChatGPT device-code response missing required fields.".into(),
        ));
    };
    tracing::info!("Open {verification_uri} in a browser and enter user code: {user_code}");
    let deadline = Instant::now() + options.timeout;
    let mut authorization_code = None;
    let mut interval = options.poll_interval;
    while Instant::now() < deadline {
        let poll = post_device_poll_form(
            &options.endpoints.device_token_url,
            &[("client_id", &options.client_id), ("device_code", &device_code)],
            timeout,
        )
        .await?;
        if let Some(code) = truthy_str(&poll, "authorization_code") {
            authorization_code = Some(code);
            break;
        }
        match poll.get("error").and_then(Value::as_str) {
            Some("slow_down") => interval += Duration::from_secs(5),
            Some(error) if error != "authorization_pending" && !error.is_empty() => {
                return Err(OAuthError::Runtime(format!("Device authorization failed: {error}")));
            }
            _ => {}
        }
        tokio::time::sleep(interval).await;
    }
    let Some(code) = authorization_code else {
        return Err(OAuthError::Timeout(
            "Timed out waiting for ChatGPT device authorization.".into(),
        ));
    };
    let response = post_form(
        &options.endpoints.token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", &code),
            ("redirect_uri", CHATGPT_DEVICE_REDIRECT_URI),
            ("client_id", &options.client_id),
            ("code_verifier", &verifier),
        ],
        timeout,
    )
    .await?;
    let token = token_from_response(&response, None)?;
    let provider =
        FileChatGptTokenProvider::new(options.store_path.unwrap_or_else(default_store_path))
            .with_client_id(options.client_id)
            .with_token_url(options.endpoints.token_url);
    provider.save(&token).await?;
    Ok(provider)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn jwt(claims: &Value) -> String {
        format!("h.{}.s", URL_SAFE_NO_PAD.encode(claims.to_string()))
    }

    #[test]
    fn claims_come_from_the_id_token() {
        let id = jwt(&serde_json::json!({CHATGPT_AUTH_CLAIMS_NAMESPACE: {
            "chatgpt_account_id": "acc", "chatgpt_plan_type": "plus", "chatgpt_user_id": "u"}}));
        let payload = serde_json::json!({"access_token": "a", "refresh_token": "r", "expires_in": 60, "id_token": id});
        let token = token_from_response(payload.as_object().unwrap(), None).unwrap();
        assert_eq!(token.account_id.as_deref(), Some("acc"));
        assert_eq!(token.plan_type.as_deref(), Some("plus"));
        assert!(!format!("{token:?}").contains("\"a\""));
        assert!(decode_jwt_claims("nope").is_empty());
        assert!(decode_jwt_claims("a.!!!.c").is_empty());
    }

    #[test]
    fn token_responses_are_checked() {
        let err =
            |v: Value| token_from_response(v.as_object().unwrap(), None).unwrap_err().to_string();
        assert!(err(serde_json::json!({})).contains("`access_token`"));
        assert!(
            err(serde_json::json!({"access_token": "a", "expires_in": 5}))
                .contains("`refresh_token`")
        );
        assert!(
            err(serde_json::json!({"access_token": "a", "refresh_token": "r"}))
                .contains("non-positive")
        );
        assert_eq!(
            err(serde_json::json!({"access_token": "a", "refresh_token": "r", "expires_in": "x"})),
            "OAuth token response had invalid `expires_in`: 'x'"
        );
        let kept = token_from_response(
            serde_json::json!({"access_token": "a", "expires_in": "60"}).as_object().unwrap(),
            Some("old"),
        )
        .unwrap();
        assert_eq!(kept.refresh_token(), "old");
    }

    #[test]
    fn tokens_round_trip_as_python_writes_them() {
        let at = DateTime::from_timestamp(1_800_000_000, 0).unwrap();
        let token = ChatGptToken::new("a", "r", at).unwrap();
        let text = dumps_indented_sorted(&serialize_token(&token));
        assert!(
            text.starts_with("{\n  \"access_token\": \"a\",\n  \"account_id\": null,"),
            "{text}"
        );
        assert!(text.contains("\"expires_at\": \"2027-01-15T08:00:00+00:00\""), "{text}");
        let back = deserialize_token(&serde_json::from_str(&text).unwrap()).unwrap();
        assert_eq!(back, token);
        let naive = serde_json::json!({"access_token": "a", "refresh_token": "r", "expires_at": "2027-01-15T08:00:00"});
        assert_eq!(deserialize_token(&naive).unwrap().expires_at(), at);
        let epoch = serde_json::json!({"access_token": "a", "refresh_token": "r", "expires_at": 1_800_000_000});
        assert_eq!(deserialize_token(&epoch).unwrap().expires_at(), at);
        assert_eq!(
            deserialize_token(&serde_json::json!({"expires_at": 1})).unwrap_err(),
            "'access_token'"
        );
    }

    #[test]
    fn authorize_urls_and_hosts_follow_langchain() {
        let url = build_authorize_url(
            CHATGPT_AUTHORIZE_URL,
            "cid",
            "http://localhost:1455/auth/callback",
            "st",
            "ch",
            DEFAULT_SCOPE,
        );
        assert_eq!(
            url,
            "https://auth.openai.com/oauth/authorize?client_id=cid&response_type=code&redirect_uri=\
             http%3A%2F%2Flocalhost%3A1455%2Fauth%2Fcallback&scope=openid+profile+email+offline_access\
             &code_challenge=ch&code_challenge_method=S256&state=st"
        );
        assert!(validate_loopback_host("127.0.0.1").is_ok());
        assert!(validate_loopback_host("::1").is_ok());
        assert!(
            validate_loopback_host("0.0.0.0")
                .unwrap_err()
                .to_string()
                .starts_with("`host='0.0.0.0'`")
        );
        let (verifier, challenge) = generate_pkce_pair().unwrap();
        assert_eq!(verifier.len(), 86);
        assert_eq!(challenge, URL_SAFE_NO_PAD.encode(Sha256::digest(verifier.as_bytes())));
        assert_eq!(token_urlsafe(32).unwrap().len(), 43);
    }

    #[test]
    fn oauth_errors_are_parsed_like_python() {
        let response = |status, text: &str| FormResponse {
            status,
            json: serde_json::from_str(text).ok(),
            text: text.into(),
        };
        let r = response(400, r#"{"error": "invalid_grant"}"#);
        assert!(matches!(raise_for_oauth_response("u", &r), Err(OAuthError::Refresh(_))));
        let r = response(500, r#"{"error": "server", "error_description": "boom"}"#);
        assert_eq!(
            raise_for_oauth_response("u", &r).unwrap_err().to_string(),
            "OAuth request to u failed with status 500: server: boom"
        );
        let r = response(502, "bad gateway");
        assert_eq!(parse_oauth_error(&r), (None, "bad gateway".into()));
        let r = response(400, r#"{"detail": 1}"#);
        assert_eq!(parse_oauth_error(&r), (None, "None".into()));
    }
}
