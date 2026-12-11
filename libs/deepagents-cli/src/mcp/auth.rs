//! MCP OAuth: the token store (Python's `FileTokenStorage`), the login flow
//! (`mcp_auth.login` with the MCP SDK's `OAuthClientProvider` semantics and
//! the Slack, GitHub and generic providers of `mcp_providers`), the loopback
//! callback server, the CLI prompts (`mcp_oauth_ui.CliOAuthInteraction`),
//! failure summaries (`format_login_failure`), and the credentials of
//! connections at run time (token refresh).

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use super::config::{is_safe_server_name, resolve_mcp_server_env, resolve_server_type};
use crate::env::Env;
use crate::paths::{Paths, py_repr};

const STORAGE_VERSION: i64 = 1;
const REFRESH_SAFETY_MARGIN_SECONDS: f64 = 30.0;
const LOOPBACK_BIND_HOST: &str = "127.0.0.1";
const LOOPBACK_URI_HOST: &str = "localhost";
const LOOPBACK_CALLBACK_PATH: &str = "/callback";
/// Seconds the loopback server waits for the browser, Python's
/// `_LOOPBACK_CALLBACK_TIMEOUT`.
pub const LOOPBACK_CALLBACK_TIMEOUT: f64 = 300.0;
const MCP_PROTOCOL_VERSION: &str = "2025-06-18";

const SLACK_MCP_CLIENT_ID: &str = "4518649543379.10944517634130";
const SLACK_LOOPBACK_PORT: u16 = 3118;
const GITHUB_MCP_CLIENT_ID: &str = "Iv23libxz8qOApH0WQL3";
const GITHUB_DEVICE_CODE_URL: &str = "https://github.com/login/device/code";
const GITHUB_TOKEN_URL: &str = "https://github.com/login/oauth/access_token";

// ---------------------------------------------------------------------------
// Failures
// ---------------------------------------------------------------------------

/// What went wrong, for Python's `format_login_failure`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FailureKind {
    /// `MCPReauthRequiredError` for this server.
    Reauth(String),
    /// Slack's disabled-app rejection, with the app id.
    SlackSetup(String),
    /// `MCPConfigError`: shown as it is.
    Config(String),
    /// `_LoopbackCallbackTimeoutError`.
    LoopbackTimeout,
    /// `_LoopbackCallbackUnavailableError` with its message.
    LoopbackUnavailable(String),
    /// `MCPLoginAbortedError`.
    Aborted,
    /// An `HTTPStatusError` with this status.
    HttpStatus(u16),
    /// A timeout.
    Timeout,
    /// A connection failure.
    Transport,
    /// Anything else.
    Other,
    /// `PermissionError` writing the token store.
    Permission(String),
}

/// A failed login or token operation: the kind and Python's chain of
/// exception class names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoginFailure {
    /// The kind.
    pub kind: FailureKind,
    /// Python's exception class chain, outermost first.
    pub chain: Vec<String>,
    /// The message, Python's `str(exc)`, for the kinds that show it.
    pub message: String,
}

impl LoginFailure {
    fn new(kind: FailureKind, chain: &[&str], message: impl Into<String>) -> Self {
        Self {
            kind,
            chain: chain.iter().map(|s| (*s).to_owned()).collect(),
            message: message.into(),
        }
    }

    /// A `ValueError` with a message.
    pub fn new_value_error(message: impl Into<String>) -> Self {
        Self::new(FailureKind::Other, &["ValueError"], message)
    }

    /// A `RuntimeError` with a message.
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(FailureKind::Other, &["RuntimeError"], message)
    }

    /// `MCPReauthRequiredError`.
    pub fn reauth(server_name: &str) -> Self {
        Self::new(
            FailureKind::Reauth(server_name.to_owned()),
            &["MCPReauthRequiredError"],
            reauth_message(server_name),
        )
    }

    fn from_reqwest(error: &reqwest::Error) -> Self {
        if error.is_timeout() {
            Self::new(FailureKind::Timeout, &["ReadTimeout"], error.to_string())
        } else if let Some(status) = error.status() {
            Self::new(
                FailureKind::HttpStatus(status.as_u16()),
                &["HTTPStatusError"],
                error.to_string(),
            )
        } else {
            Self::new(FailureKind::Transport, &["ConnectError"], error.to_string())
        }
    }
}

/// `MCPReauthRequiredError`'s message.
pub fn reauth_message(server_name: &str) -> String {
    format!(
        "MCP server {} needs re-authentication. Run `/mcp login {server_name}` in the TUI, or \
         `dcode mcp login {server_name}` from the shell.",
        py_repr(server_name)
    )
}

fn login_failure_hint(failure: &LoginFailure) -> String {
    match failure.kind {
        FailureKind::HttpStatus(401 | 403) => "Authorization was rejected. Check the MCP app's \
                                               credentials and access permissions, then retry \
                                               login."
            .into(),
        FailureKind::HttpStatus(status) => format!(
            "The MCP authorization service returned HTTP {status}. Check the server \
             configuration and retry login."
        ),
        FailureKind::Timeout | FailureKind::LoopbackTimeout => {
            "MCP login timed out. Check your connection and retry login.".into()
        }
        FailureKind::Transport => "Could not connect during MCP login. Check your connection and \
                                   MCP server URL, then retry login."
            .into(),
        _ => "MCP login failed. Retry login; if it keeps failing, check the MCP server's OAuth \
              configuration."
            .into(),
    }
}

/// Python's `format_login_failure`.
pub fn format_login_failure(failure: &LoginFailure, include_login_hint: bool) -> String {
    match &failure.kind {
        FailureKind::Reauth(name) => return reauth_message(name),
        FailureKind::SlackSetup(app) => {
            return format!(
                "Slack MCP access is disabled for this app. Ask an app owner to enable 'Slack \
                 Model Context Protocol (MCP) Server' under Agents at \
                 https://api.slack.com/apps/{app}/app-assistant, then retry login."
            );
        }
        FailureKind::Config(message) => return message.clone(),
        FailureKind::LoopbackTimeout => {
            return format!("_LoopbackCallbackTimeoutError: {}", failure.message);
        }
        FailureKind::LoopbackUnavailable(message) => {
            return format!("_LoopbackCallbackUnavailableError: {message}");
        }
        FailureKind::Aborted => return "MCP login aborted.".into(),
        _ => {}
    }
    let chain =
        if failure.chain.is_empty() { "Exception".to_owned() } else { failure.chain.join(" -> ") };
    if include_login_hint { format!("{} ({chain})", login_failure_hint(failure)) } else { chain }
}

// ---------------------------------------------------------------------------
// Token storage
// ---------------------------------------------------------------------------

/// `<state dir>/mcp-tokens`, Python's `token_store_dir`.
pub fn token_store_dir(paths: &Paths) -> PathBuf {
    paths.state_dir().join("mcp-tokens")
}

fn token_file_stem(server_name: &str, server_url: Option<&str>, client_id: Option<&str>) -> String {
    let key = match client_id {
        Some(id) => Some(format!(
            "[{}, {}]",
            server_url.map_or_else(|| "null".to_owned(), py_json_string),
            py_json_string(id)
        )),
        None => server_url.map(str::to_owned),
    };
    match key {
        None => server_name.to_owned(),
        Some(key) => {
            let digest = Sha256::digest(key.as_bytes());
            format!("{server_name}-{}", &super::trust::hex(&digest)[..16])
        }
    }
}

/// Python's `json.dumps(text)` (ASCII-escaped).
pub fn py_json_string(text: &str) -> String {
    use std::fmt::Write;
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    let _ = write!(out, "\\u{unit:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Stored OAuth tokens, the MCP SDK's `OAuthToken`.
#[derive(Debug, Clone, PartialEq)]
pub struct OAuthToken {
    /// The access token.
    pub access_token: String,
    /// Always `Bearer`.
    pub token_type: String,
    /// Lifetime in seconds.
    pub expires_in: Option<i64>,
    /// Granted scope.
    pub scope: Option<String>,
    /// The refresh token.
    pub refresh_token: Option<String>,
}

impl OAuthToken {
    /// Validates a token payload; `None` is pydantic's `ValidationError`.
    pub fn from_value(value: &Value) -> Option<Self> {
        let access_token = value.get("access_token")?.as_str()?.to_owned();
        let token_type = match value.get("token_type") {
            None => "Bearer".to_owned(),
            Some(Value::String(t)) if t.eq_ignore_ascii_case("bearer") => "Bearer".to_owned(),
            Some(_) => return None,
        };
        let expires_in = match value.get("expires_in") {
            None | Some(Value::Null) => None,
            Some(Value::Number(n)) => Some(
                n.as_i64().or_else(|| n.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))?,
            ),
            Some(Value::String(s)) => Some(s.trim().parse().ok()?),
            Some(_) => return None,
        };
        let text = |key: &str| -> Option<Option<String>> {
            match value.get(key) {
                None | Some(Value::Null) => Some(None),
                Some(Value::String(s)) => Some(Some(s.clone())),
                Some(_) => None,
            }
        };
        Some(Self {
            access_token,
            token_type,
            expires_in,
            scope: text("scope")?,
            refresh_token: text("refresh_token")?,
        })
    }

    /// `model_dump(exclude_none=True)`.
    pub fn to_value(&self) -> Value {
        let mut map = Map::new();
        map.insert("access_token".into(), json!(self.access_token));
        map.insert("token_type".into(), json!(self.token_type));
        if let Some(e) = self.expires_in {
            map.insert("expires_in".into(), json!(e));
        }
        if let Some(s) = &self.scope {
            map.insert("scope".into(), json!(s));
        }
        if let Some(r) = &self.refresh_token {
            map.insert("refresh_token".into(), json!(r));
        }
        Value::Object(map)
    }
}

/// Python's `FileTokenStorage`.
#[derive(Debug, Clone)]
pub struct TokenStorage {
    server_name: String,
    server_url: Option<String>,
    client_id: Option<String>,
    dir: PathBuf,
    display_dir: String,
    /// Hides stored tokens, Python's `_FreshLoginTokenStorage`.
    hide_tokens: bool,
}

static TOKEN_FILE_LOCK: Mutex<()> = Mutex::new(());

fn now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

impl TokenStorage {
    /// Binds storage to a server identity.
    ///
    /// # Errors
    ///
    /// Python's `ValueError` for a name that could escape the directory.
    pub fn new(
        paths: &Paths,
        server_name: &str,
        server_url: Option<&str>,
        client_id: Option<&str>,
    ) -> Result<Self, String> {
        let dir = token_store_dir(paths);
        let display_dir = paths.display(&dir);
        if !is_safe_server_name(server_name) {
            return Err(format!(
                "Invalid MCP server name {}: token storage names must match [A-Za-z0-9_-]+ to \
                 keep the on-disk path inside {display_dir}.",
                py_repr(server_name)
            ));
        }
        Ok(Self {
            server_name: server_name.to_owned(),
            server_url: server_url.map(str::to_owned),
            client_id: client_id.map(str::to_owned),
            dir,
            display_dir,
            hide_tokens: false,
        })
    }

    /// The token file.
    pub fn path(&self) -> PathBuf {
        self.dir.join(format!(
            "{}.json",
            token_file_stem(
                &self.server_name,
                self.server_url.as_deref(),
                self.client_id.as_deref()
            )
        ))
    }

    /// The display form of the store directory.
    pub fn display_dir(&self) -> &str {
        &self.display_dir
    }

    fn fresh_login(&self) -> Self {
        Self { hide_tokens: true, ..self.clone() }
    }

    /// Python's `_read`: the envelope, `None` when missing.
    ///
    /// # Errors
    ///
    /// Python's `RuntimeError` messages for unreadable files.
    pub fn read(&self) -> Result<Option<Map<String, Value>>, String> {
        let path = self.path();
        if !path.exists() {
            return Ok(None);
        }
        let name = &self.server_name;
        let fail = |detail: String| {
            format!(
                "Failed to read MCP token file {}: {detail}. Delete the file and run `/mcp login \
                 {name}` in the TUI (or `dcode mcp login {name}`).",
                path.display()
            )
        };
        let bytes = std::fs::read(&path)
            .map_err(|e| fail(super::config::os_error_message(&e, &path.display().to_string())))?;
        let text =
            std::str::from_utf8(&bytes).map_err(|e| fail(super::pyjson::utf8_error(&bytes, &e)))?;
        let data = super::pyjson::loads(text).map_err(|e| fail(e.to_string()))?;
        let Value::Object(data) = data else {
            return Err(format!(
                "MCP token file {} is not a JSON object (found {}). Delete it and run `/mcp \
                 login {name}` in the TUI (or `dcode mcp login {name}`).",
                path.display(),
                super::config::py_type_name(&data)
            ));
        };
        let version = data.get("version");
        if version.and_then(Value::as_i64) != Some(STORAGE_VERSION)
            || version.is_some_and(Value::is_boolean)
        {
            let type_name = version.map_or("NoneType", super::config::py_type_name);
            return Err(format!(
                "MCP token file {} has unsupported version ({type_name}; expected 1). Delete it \
                 and run `/mcp login {name}` in the TUI (or `dcode mcp login {name}`).",
                path.display()
            ));
        }
        Ok(Some(data))
    }

    /// Python's `_write`: atomic, owner-only.
    ///
    /// # Errors
    ///
    /// The I/O error.
    pub fn write(&self, data: &Map<String, Value>) -> std::io::Result<()> {
        let path = self.path();
        std::fs::create_dir_all(&self.dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Err(e) =
                std::fs::set_permissions(&self.dir, std::fs::Permissions::from_mode(0o700))
            {
                tracing::warn!(
                    "Could not lock down MCP tokens dir {} (mode 0700): {e}. Tokens may be \
                     readable by other local users.",
                    self.dir.display()
                );
            }
        }
        let mut tmp = path.clone().into_os_string();
        tmp.push(".tmp");
        let tmp = PathBuf::from(tmp);
        let payload = serde_json::to_string(&Value::Object(data.clone())).unwrap_or_default();
        let _ = std::fs::remove_file(&tmp);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let written = options.open(&tmp).and_then(|mut f| {
            use std::io::Write;
            f.write_all(payload.as_bytes())
        });
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        if let Err(e) = std::fs::rename(&tmp, &path) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        Ok(())
    }

    fn update(&self, f: impl FnOnce(&mut Map<String, Value>)) -> Result<(), LoginFailure> {
        let _guard = TOKEN_FILE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut data = self.read().map_err(LoginFailure::runtime)?.unwrap_or_default();
        data.insert("version".into(), json!(STORAGE_VERSION));
        f(&mut data);
        self.write(&data).map_err(|e| {
            if e.kind() == std::io::ErrorKind::PermissionDenied {
                LoginFailure::new(
                    FailureKind::Permission(e.to_string()),
                    &["PermissionError"],
                    super::config::os_error_message(&e, &self.path().display().to_string()),
                )
            } else {
                LoginFailure::new(FailureKind::Other, &["OSError"], e.to_string())
            }
        })
    }

    /// Python's `get_tokens`.
    ///
    /// # Errors
    ///
    /// An unreadable file (`RuntimeError`) or an invalid token payload
    /// (`ValidationError`).
    pub fn get_tokens(&self) -> Result<Option<OAuthToken>, LoginFailure> {
        if self.hide_tokens {
            return Ok(None);
        }
        let data = self.read().map_err(LoginFailure::runtime)?;
        match data.as_ref().and_then(|d| d.get("tokens")) {
            None | Some(Value::Null) => Ok(None),
            Some(raw) => OAuthToken::from_value(raw).map(Some).ok_or_else(|| {
                LoginFailure::new(FailureKind::Other, &["ValidationError"], "invalid token")
            }),
        }
    }

    /// Tokens and their absolute expiry from one read.
    fn get_tokens_with_expiry(&self) -> Result<(Option<OAuthToken>, Option<f64>), LoginFailure> {
        if self.hide_tokens {
            return Ok((None, None));
        }
        let tokens = self.get_tokens()?;
        let data = self.read().map_err(LoginFailure::runtime)?;
        let expires_at = data.as_ref().and_then(|d| d.get("expires_at")).and_then(|v| match v {
            Value::Number(n) => n.as_f64(),
            Value::String(s) => s.trim().parse().ok(),
            Value::Bool(b) => Some(f64::from(u8::from(*b))),
            _ => None,
        });
        Ok((tokens, expires_at))
    }

    fn set_tokens(&self, tokens: &OAuthToken) -> Result<(), LoginFailure> {
        let expires_at = tokens.expires_in.map(|e| now() + e as f64);
        self.update(|data| {
            data.insert("tokens".into(), tokens.to_value());
            match expires_at {
                Some(at) => {
                    data.insert("expires_at".into(), json!(at));
                }
                None => {
                    data.remove("expires_at");
                }
            }
        })
    }

    fn get_field(&self, key: &str) -> Result<Option<Value>, LoginFailure> {
        let data = self.read().map_err(LoginFailure::runtime)?;
        Ok(data.and_then(|d| d.get(key).cloned()).filter(|v| !v.is_null()))
    }

    fn set_field(&self, key: &str, value: Value) -> Result<(), LoginFailure> {
        self.update(|data| {
            data.insert(key.into(), value);
        })
    }

    /// Python's `stored_loopback_port`.
    pub fn stored_loopback_port(&self) -> Option<u16> {
        let data = match self.read() {
            Ok(data) => data?,
            Err(e) => {
                tracing::warn!(
                    "MCP token file for {} is unreadable during loopback port lookup; falling \
                     back to a fresh random port. Delete the file and log in again if OAuth \
                     authorization fails: {e}",
                    self.path().display()
                );
                return None;
            }
        };
        let uri = data
            .get("client_info")
            .and_then(|c| c.get("redirect_uris"))
            .and_then(Value::as_array)
            .and_then(|u| u.first())
            .map(super::config::py_str)?;
        loopback_callback_port(&uri)
    }

    /// Python's `discard_client_info_if_loopback_unusable`.
    pub fn discard_client_info_if_loopback_unusable(&self) -> bool {
        let _guard = TOKEN_FILE_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let Ok(Some(mut data)) = self.read() else { return false };
        if !data.contains_key("client_info") || data.get("tokens").is_some_and(|t| !t.is_null()) {
            return false;
        }
        let first = data
            .get("client_info")
            .and_then(|c| c.get("redirect_uris"))
            .and_then(Value::as_array)
            .and_then(|u| u.first())
            .map(super::config::py_str);
        if first.is_some_and(|u| loopback_callback_port(&u).is_some()) {
            return false;
        }
        data.remove("client_info");
        self.write(&data).is_ok()
    }
}

fn loopback_callback_port(uri: &str) -> Option<u16> {
    let parsed = url::Url::parse(uri).ok()?;
    if parsed.scheme() != "http"
        || parsed.host_str() != Some(LOOPBACK_URI_HOST)
        || parsed.path() != LOOPBACK_CALLBACK_PATH
    {
        return None;
    }
    // `Url::port` hides the scheme's default port; Python keeps an explicit
    // `:80`.
    let explicit = uri.split("://").nth(1).and_then(|rest| rest.split('/').next())?;
    explicit.rsplit_once(':').and_then(|(_, p)| p.parse().ok())
}

// ---------------------------------------------------------------------------
// Interaction
// ---------------------------------------------------------------------------

/// Python's `OAuthInteraction` (plus the CLI-only Slack team prompt).
#[async_trait]
pub trait OAuthInteraction: Send {
    /// Shows the authorize URL.
    async fn show_authorize_url(&mut self, url: &str, opened_in_browser: bool);
    /// Reads a pasted callback URL.
    async fn request_callback_url(&mut self) -> Result<String, LoginFailure>;
    /// Shows device-flow instructions.
    async fn show_device_code(&mut self, verification_uri: &str, user_code: &str, expires_in: i64);
    /// Reports success.
    async fn show_success(&mut self, message: &str);
    /// Shows a notice.
    async fn show_notice(&mut self, message: &str);
    /// `Some(answer)` when the surface can ask for a Slack team.
    async fn prompt_slack_team_id(&mut self) -> Option<Option<String>> {
        None
    }
    /// Waits for the browser while letting the user abort; the default just
    /// waits.
    fn supports_abort_prompt(&self) -> bool {
        false
    }
}

/// Lines of standard input: piped text or the terminal.
pub enum InputLines {
    /// Piped text, consumed line by line.
    Piped(std::collections::VecDeque<String>),
    /// The terminal.
    Terminal,
    /// Closed.
    Closed,
}

impl InputLines {
    /// From the CLI's standard input.
    pub fn from_stdin(stdin: &crate::cli::Stdin) -> Self {
        match stdin {
            crate::cli::Stdin::Terminal => Self::Terminal,
            crate::cli::Stdin::Piped(text) => {
                Self::Piped(text.lines().map(str::to_owned).collect())
            }
            _ => Self::Closed,
        }
    }

    /// Python's `input()`: `None` at end of input.
    pub async fn read_line(&mut self) -> Option<String> {
        match self {
            Self::Piped(lines) => lines.pop_front(),
            Self::Closed => None,
            Self::Terminal => tokio::task::spawn_blocking(|| {
                let mut line = String::new();
                match std::io::stdin().read_line(&mut line) {
                    Ok(0) | Err(_) => None,
                    Ok(_) => Some(line.trim_end_matches(['\n', '\r']).to_owned()),
                }
            })
            .await
            .ok()
            .flatten(),
        }
    }
}

/// Python's `CliOAuthInteraction`: prompts on standard output.
pub struct CliOAuthInteraction<'a> {
    /// Where prompts go.
    pub out: &'a mut (dyn std::io::Write + Send),
    /// Answers.
    pub input: InputLines,
}

#[async_trait]
impl OAuthInteraction for CliOAuthInteraction<'_> {
    async fn show_authorize_url(&mut self, url: &str, opened_in_browser: bool) {
        let text = if opened_in_browser {
            format!(
                "\nOpened your browser to approve MCP access. If it did not open, visit this \
                 URL:\n\n  {url}\n"
            )
        } else {
            format!(
                "\nOpen this URL in a browser, approve access, then paste the full callback URL \
                 back here:\n\n  {url}\n"
            )
        };
        let _ = writeln!(self.out, "{text}");
        let _ = self.out.flush();
    }

    async fn request_callback_url(&mut self) -> Result<String, LoginFailure> {
        let _ = write!(self.out, "Callback URL: ");
        let _ = self.out.flush();
        match self.input.read_line().await {
            Some(line) => Ok(line.trim().to_owned()),
            None => Err(LoginFailure::runtime(
                "No callback URL received (stdin closed). Re-run `dcode mcp login <server>` and \
                 paste the URL.",
            )),
        }
    }

    async fn show_device_code(&mut self, verification_uri: &str, user_code: &str, expires_in: i64) {
        let _ = writeln!(
            self.out,
            "\nVisit {verification_uri} and enter code: {user_code}\n(code expires in \
             {expires_in}s)\n"
        );
        let _ = self.out.flush();
    }

    async fn show_success(&mut self, message: &str) {
        let _ = writeln!(self.out, "{message}");
    }

    async fn show_notice(&mut self, message: &str) {
        let _ = writeln!(self.out, "{message}");
    }

    async fn prompt_slack_team_id(&mut self) -> Option<Option<String>> {
        let _ = write!(
            self.out,
            "Slack team ID to install the app into (e.g. T01234567 — leave blank to pick on \
             Slack's page): "
        );
        let _ = self.out.flush();
        Some(self.input.read_line().await.map(|l| l.trim().to_owned()).filter(|l| !l.is_empty()))
    }
}

// ---------------------------------------------------------------------------
// Providers
// ---------------------------------------------------------------------------

/// Python's provider policies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Provider {
    /// Slack's hosted MCP with an app.
    Slack {
        /// Client id.
        client_id: String,
        /// Client secret.
        client_secret: Option<String>,
    },
    /// GitHub's hosted MCP (device flow).
    GitHub,
    /// Spec-compliant servers.
    Generic,
}

/// Python's `resolve_provider`.
pub fn resolve_provider(server_url: &str, oauth: Option<&Map<String, Value>>) -> Provider {
    let host = super::config::url_hostname(server_url).unwrap_or_default();
    if host == "slack.com" || host.ends_with(".slack.com") {
        let client_id = oauth
            .and_then(|o| o.get("client_id"))
            .and_then(Value::as_str)
            .filter(|_| oauth.is_some_and(|o| !o.is_empty()))
            .unwrap_or(SLACK_MCP_CLIENT_ID);
        let client_secret =
            oauth.and_then(|o| o.get("client_secret")).and_then(Value::as_str).map(str::to_owned);
        return Provider::Slack { client_id: client_id.to_owned(), client_secret };
    }
    if host == "api.githubcopilot.com" {
        return Provider::GitHub;
    }
    Provider::Generic
}

impl Provider {
    fn loopback_port(&self) -> Option<u16> {
        matches!(self, Self::Slack { .. }).then_some(SLACK_LOOPBACK_PORT)
    }

    fn client_metadata(&self, redirect_uri: Option<&str>) -> Map<String, Value> {
        let (redirect, method) = match self {
            Self::Slack { client_secret, .. } => (
                format!("http://localhost:{SLACK_LOOPBACK_PORT}/callback"),
                if client_secret.is_some() { "client_secret_post" } else { "none" },
            ),
            _ => (
                redirect_uri.unwrap_or("http://localhost/callback").to_owned(),
                "client_secret_post",
            ),
        };
        let mut map = Map::new();
        map.insert("redirect_uris".into(), json!([redirect]));
        map.insert("token_endpoint_auth_method".into(), json!(method));
        map.insert("grant_types".into(), json!(["authorization_code", "refresh_token"]));
        map.insert("response_types".into(), json!(["code"]));
        map.insert("client_name".into(), json!("deepagents-code"));
        map
    }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

fn http_client() -> Result<reqwest::Client, LoginFailure> {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(10))
        .build()
        .map_err(|e| LoginFailure::from_reqwest(&e))
}

fn form_body(params: &[(&str, &str)]) -> String {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (k, v) in params {
        serializer.append_pair(k, v);
    }
    serializer.finish()
}

fn origin(url: &url::Url) -> String {
    let mut base = format!("{}://{}", url.scheme(), url.host_str().unwrap_or_default());
    if let Some(port) = url.port() {
        base.push_str(&format!(":{port}"));
    }
    base
}

/// Python's `_oauth_resource_challenge`: the `resource_metadata` URL and the
/// `scope` of a Bearer challenge.
pub fn bearer_challenge(values: &[String]) -> Option<(Option<String>, Option<String>)> {
    let bearer = regex::Regex::new(r"(?i)(?:^|,)\s*bearer\b").ok()?;
    let resource =
        regex::Regex::new(r#"(?i)(?:^|[\s,])resource_metadata\s*=\s*"?([^",\s]+)"#).ok()?;
    let scope = regex::Regex::new(r#"(?i)(?:^|[\s,])scope\s*=\s*"([^"]*)""#).ok()?;
    let mut found = None;
    for value in values {
        if bearer.find(value).is_none() {
            continue;
        }
        let r = resource.captures(value).and_then(|c| c.get(1)).map(|m| m.as_str().to_owned());
        let s = scope.captures(value).and_then(|c| c.get(1)).map(|m| m.as_str().to_owned());
        if r.is_some() {
            return Some((r, s));
        }
        found.get_or_insert((None, s));
    }
    found
}

fn header_values(response: &reqwest::Response, name: &str) -> Vec<String> {
    response
        .headers()
        .get_all(name)
        .iter()
        .filter_map(|v| v.to_str().ok().map(str::to_owned))
        .collect()
}

/// What a probe of the server found.
#[derive(Debug, Clone)]
pub enum Probe {
    /// HTTP 401 with these `WWW-Authenticate` values.
    Unauthorized(Vec<String>),
    /// Anything else.
    Open,
}

/// Sends the MCP `initialize` request without credentials, the request the
/// SDK's auth flow answers with discovery.
///
/// # Errors
///
/// The connection failure.
pub async fn probe_server(
    url: &str,
    transport: &str,
    headers: &BTreeMap<String, String>,
) -> Result<Probe, LoginFailure> {
    let client = http_client()?;
    let mut request = if transport == "sse" {
        client.get(url).header("Accept", "text/event-stream")
    } else {
        client
            .post(url)
            .header("Accept", "application/json, text/event-stream")
            .header("Content-Type", "application/json")
            .body(
                json!({
                    "jsonrpc": "2.0",
                    "id": 0,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": MCP_PROTOCOL_VERSION,
                        "capabilities": {},
                        "clientInfo": {"name": "deepagents-code", "version": env!("CARGO_PKG_VERSION")}
                    }
                })
                .to_string(),
            )
    };
    for (k, v) in headers {
        request = request.header(k.as_str(), v.as_str());
    }
    let response = request.send().await.map_err(|e| LoginFailure::from_reqwest(&e))?;
    if response.status().as_u16() == 401 {
        return Ok(Probe::Unauthorized(header_values(&response, "www-authenticate")));
    }
    Ok(Probe::Open)
}

async fn get_json(
    client: &reqwest::Client,
    url: &str,
) -> Result<(u16, Option<Value>), LoginFailure> {
    let response = client
        .get(url)
        .header("MCP-Protocol-Version", MCP_PROTOCOL_VERSION)
        .send()
        .await
        .map_err(|e| LoginFailure::from_reqwest(&e))?;
    let status = response.status().as_u16();
    let body = response.text().await.unwrap_or_default();
    Ok((status, serde_json::from_str(&body).ok()))
}

/// The authorization metadata of a server.
#[derive(Debug, Clone, Default)]
pub struct Discovery {
    /// The protected-resource metadata.
    pub resource_metadata: Option<Value>,
    /// The authorization-server metadata.
    pub oauth_metadata: Option<Value>,
    /// Scope from the challenge.
    pub challenge_scope: Option<String>,
}

fn prm_urls(www_url: Option<&str>, server_url: &url::Url) -> Vec<String> {
    let mut urls = Vec::new();
    if let Some(u) = www_url {
        urls.push(u.to_owned());
    }
    let base = origin(server_url);
    let path = server_url.path();
    if !path.is_empty() && path != "/" {
        urls.push(format!("{base}/.well-known/oauth-protected-resource{path}"));
    }
    urls.push(format!("{base}/.well-known/oauth-protected-resource"));
    urls
}

fn asm_urls(auth_server: Option<&str>, server_url: &url::Url) -> Vec<String> {
    let Some(parsed) = auth_server.and_then(|a| url::Url::parse(a).ok()) else {
        return vec![format!("{}/.well-known/oauth-authorization-server", origin(server_url))];
    };
    let base = origin(&parsed);
    let path = parsed.path().trim_end_matches('/');
    if path.is_empty() {
        vec![
            format!("{base}/.well-known/oauth-authorization-server"),
            format!("{base}/.well-known/openid-configuration"),
        ]
    } else {
        vec![
            format!("{base}/.well-known/oauth-authorization-server{path}"),
            format!("{base}/.well-known/openid-configuration{path}"),
            format!("{base}{path}/.well-known/openid-configuration"),
        ]
    }
}

/// The MCP SDK's metadata discovery.
///
/// # Errors
///
/// A connection failure.
pub async fn discover(
    client: &reqwest::Client,
    server_url: &str,
    www_url: Option<&str>,
) -> Result<Discovery, LoginFailure> {
    let parsed = url::Url::parse(server_url)
        .map_err(|e| LoginFailure::new(FailureKind::Other, &["ValueError"], e.to_string()))?;
    let mut found = Discovery::default();
    for url in prm_urls(www_url, &parsed) {
        let (status, body) = get_json(client, &url).await?;
        if status == 200
            && let Some(body) = body
            && body.get("resource").is_some_and(Value::is_string)
            && body
                .get("authorization_servers")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
        {
            found.resource_metadata = Some(body);
            break;
        }
        tracing::debug!("Protected resource metadata discovery failed: {url}");
    }
    let auth_server = found
        .resource_metadata
        .as_ref()
        .and_then(|m| m.get("authorization_servers"))
        .and_then(|a| a.get(0))
        .and_then(Value::as_str)
        .map(str::to_owned);
    for url in asm_urls(auth_server.as_deref(), &parsed) {
        let (status, body) = get_json(client, &url).await?;
        if status == 200 {
            if let Some(body) = body.filter(Value::is_object) {
                found.oauth_metadata = Some(body);
                break;
            }
            continue;
        }
        if !(400..500).contains(&status) {
            break;
        }
    }
    Ok(found)
}

fn auth_base_url(server_url: &str) -> String {
    url::Url::parse(server_url).map(|u| origin(&u)).unwrap_or_default()
}

fn endpoint(discovery: &Discovery, key: &str, server_url: &str, fallback: &str) -> String {
    discovery
        .oauth_metadata
        .as_ref()
        .and_then(|m| m.get(key))
        .and_then(Value::as_str)
        .map_or_else(|| format!("{}{fallback}", auth_base_url(server_url)), str::to_owned)
}

fn resource_param(discovery: &Discovery, server_url: &str) -> Option<String> {
    if let Some(resource) =
        discovery.resource_metadata.as_ref().and_then(|m| m.get("resource")).and_then(Value::as_str)
    {
        return Some(resource.to_owned());
    }
    let mut url = url::Url::parse(server_url).ok()?;
    url.set_fragment(None);
    Some(url.to_string())
}

fn token_auth(
    client_info: &Map<String, Value>,
    body: &mut Vec<(String, String)>,
) -> Option<String> {
    let method = client_info.get("token_endpoint_auth_method").and_then(Value::as_str);
    let secret = client_info.get("client_secret").and_then(Value::as_str)?;
    let id = client_info.get("client_id").and_then(Value::as_str).unwrap_or_default();
    match method {
        Some("client_secret_basic") => {
            let encode = |s: &str| {
                url::form_urlencoded::byte_serialize(s.as_bytes())
                    .collect::<String>()
                    .replace('+', "%20")
            };
            let raw = format!("{}:{}", encode(id), encode(secret));
            // Python strips the redundant body `client_id` under Basic auth.
            body.retain(|(k, _)| k != "client_id");
            Some(format!("Basic {}", base64::engine::general_purpose::STANDARD.encode(raw)))
        }
        Some("client_secret_post") => {
            body.push(("client_secret".into(), secret.to_owned()));
            None
        }
        _ => None,
    }
}

async fn token_request(
    client: &reqwest::Client,
    url: &str,
    mut body: Vec<(String, String)>,
    client_info: &Map<String, Value>,
) -> Result<reqwest::Response, LoginFailure> {
    let auth = token_auth(client_info, &mut body);
    let pairs: Vec<(&str, &str)> = body.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let mut request = client
        .post(url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body(form_body(&pairs));
    if let Some(auth) = auth {
        request = request.header("Authorization", auth);
    }
    request.send().await.map_err(|e| LoginFailure::from_reqwest(&e))
}

fn random_token(bytes: usize) -> String {
    let mut buf = vec![0u8; bytes];
    let _ = getrandom::fill(&mut buf);
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(buf)
}

fn pkce_verifier() -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~";
    let mut buf = [0u8; 128];
    let _ = getrandom::fill(&mut buf);
    buf.iter().map(|b| CHARS[usize::from(*b) % CHARS.len()] as char).collect()
}

fn random_port() -> u16 {
    let mut buf = [0u8; 2];
    let _ = getrandom::fill(&mut buf);
    49152 + (u16::from_le_bytes(buf) % (65535 - 49152 + 1))
}

/// Python's `_append_query_params`.
pub fn append_query_params(url: &str, params: &BTreeMap<String, String>) -> String {
    let Ok(mut parsed) = url::Url::parse(url) else { return url.to_owned() };
    let mut pairs: Vec<(String, String)> = parsed.query_pairs().into_owned().collect();
    for (key, value) in params {
        if let Some(existing) = pairs.iter_mut().find(|(k, _)| k == key) {
            existing.1 = value.clone();
            pairs.retain({
                let mut seen = false;
                move |(k, _)| {
                    if k != key {
                        return true;
                    }
                    let keep = !seen;
                    seen = true;
                    keep
                }
            });
        } else {
            pairs.push((key.clone(), value.clone()));
        }
    }
    parsed.query_pairs_mut().clear().extend_pairs(pairs);
    parsed.to_string()
}

/// A parsed callback, Python's `AuthorizationCodeResult`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuthorizationCode {
    /// The code.
    pub code: String,
    /// The state.
    pub state: Option<String>,
}

fn parse_callback_query(query: &str) -> Result<AuthorizationCode, String> {
    let mut params: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (k, v) in url::form_urlencoded::parse(query.as_bytes()) {
        if !v.is_empty() {
            params.entry(k.into_owned()).or_default().push(v.into_owned());
        }
    }
    if let Some(error) = params.get("error").and_then(|e| e.first()) {
        let desc =
            params.get("error_description").and_then(|d| d.first()).cloned().unwrap_or_default();
        let detail = if desc.is_empty() { String::new() } else { format!(": {desc}") };
        return Err(format!("Authorization denied by provider: {error}{detail}"));
    }
    let Some(code) = params.get("code").and_then(|c| c.first()) else {
        return Err("Callback URL is missing the 'code' parameter.".into());
    };
    Ok(AuthorizationCode {
        code: code.clone(),
        state: params.get("state").and_then(|s| s.first()).cloned(),
    })
}

/// Python's `_parse_callback_url`.
///
/// # Errors
///
/// An error in the callback, or no code.
pub fn parse_callback_url(url: &str) -> Result<AuthorizationCode, String> {
    let query = url.split_once('?').map_or("", |(_, q)| q);
    let query = query.split('#').next().unwrap_or_default();
    parse_callback_query(query)
}

// ---------------------------------------------------------------------------
// Loopback callback server
// ---------------------------------------------------------------------------

fn html_escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#x27;")
}

/// Python's `_oauth_result_html`.
pub fn oauth_result_html(title: &str, heading: &str, message: &str, success: bool) -> String {
    let accent = if success { "#137333" } else { "#b3261e" };
    let background = if success { "#eef7f0" } else { "#fceeee" };
    let mark = if success { "✓" } else { "!" };
    let auto_close =
        if success { "<script>setTimeout(function(){window.close();},1000);</script>" } else { "" };
    format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><meta name=\"viewport\" \
         content=\"width=device-width, initial-scale=1\"><title>{}</title><style>body{{margin:0;\
         min-height:100vh;display:grid;place-items:center;font-family:-apple-system,\
         BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f8faf9;color:#1f2328}}.panel{{width:\
         min(480px,calc(100vw - 40px));box-sizing:border-box;padding:32px;border:1px solid \
         #d8dee4;border-radius:8px;background:#fff;box-shadow:0 18px 45px rgba(31,35,40,.08)}}.\
         mark{{width:44px;height:44px;border-radius:50%;display:grid;place-items:center;\
         margin-bottom:20px;font-weight:700}}h1{{font-size:24px;line-height:1.2;margin:0 0 10px}}\
         p{{font-size:15px;line-height:1.5;margin:0;color:#57606a}}</style></head><body><main \
         class=\"panel\"><div class=\"mark\" style=\"background:{background};color:{accent}\">{mark}\
         </div><h1>{}</h1><p>{}</p></main>{auto_close}</body></html>",
        html_escape(title),
        html_escape(heading),
        html_escape(message)
    )
}

fn success_html() -> String {
    oauth_result_html(
        "Authorization complete",
        "You're signed in",
        "MCP authorization complete. You can close this tab and return to your terminal.",
        true,
    )
}

fn error_html(message: &str) -> String {
    oauth_result_html("Authorization failed", "Authorization failed", message, false)
}

type CallbackResult = Result<AuthorizationCode, LoginFailure>;

/// Python's `_LoopbackOAuthCallbackServer`.
pub struct LoopbackServer {
    port: u16,
    /// `http://localhost:<port>/callback`.
    pub redirect_uri: String,
    result: Arc<Mutex<Option<CallbackResult>>>,
    stop: Arc<std::sync::atomic::AtomicBool>,
    started: bool,
}

impl LoopbackServer {
    /// Prepares a server for `port`; nothing is bound yet.
    pub fn new(port: u16) -> Self {
        Self {
            port,
            redirect_uri: format!("http://{LOOPBACK_URI_HOST}:{port}{LOOPBACK_CALLBACK_PATH}"),
            result: Arc::new(Mutex::new(None)),
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            started: false,
        }
    }

    /// Binds and serves in a background thread.
    ///
    /// # Errors
    ///
    /// The bind failure.
    pub fn start(&mut self) -> std::io::Result<()> {
        if self.started {
            return Ok(());
        }
        let listener = std::net::TcpListener::bind((LOOPBACK_BIND_HOST, self.port))?;
        listener.set_nonblocking(true)?;
        self.started = true;
        let result = Arc::clone(&self.result);
        let stop = Arc::clone(&self.stop);
        std::thread::Builder::new().name("deepagents-mcp-oauth-callback".into()).spawn(
            move || {
                while !stop.load(std::sync::atomic::Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => handle_callback_connection(stream, &result),
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => break,
                    }
                }
            },
        )?;
        Ok(())
    }

    /// Poisons the result so `wait` fails at once.
    pub fn fail(&self, failure: LoginFailure) {
        let mut slot = self.result.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(Err(failure));
        }
    }

    /// Waits for the callback.
    ///
    /// # Errors
    ///
    /// A timeout, an unavailable server, or an error callback.
    pub async fn wait(&self, timeout: Duration) -> CallbackResult {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            if let Some(result) =
                self.result.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
            {
                return result;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(LoginFailure::new(
                    FailureKind::LoopbackTimeout,
                    &["_LoopbackCallbackTimeoutError"],
                    "Browser callback was not received before the timeout.",
                ));
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
    }

    /// Stops serving.
    pub fn close(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        self.close();
    }
}

fn handle_callback_connection(
    mut stream: std::net::TcpStream,
    result: &Arc<Mutex<Option<CallbackResult>>>,
) {
    use std::io::{BufRead, BufReader};
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).is_err() {
        return;
    }
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {}
        }
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let target = parts.next().unwrap_or_default().to_owned();
    let (status, body) = if method != "GET" {
        (501, String::new())
    } else {
        let mut slot = result.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot.as_ref() {
            Some(Ok(_)) => (200, success_html()),
            Some(Err(_)) => (
                400,
                error_html("Authorization did not complete. Return to your terminal for details."),
            ),
            None => {
                let (path, query) = target.split_once('?').unwrap_or((target.as_str(), ""));
                if path != LOOPBACK_CALLBACK_PATH {
                    (404, error_html("Callback route not found."))
                } else {
                    match parse_callback_query(query) {
                        Ok(code) => {
                            *slot = Some(Ok(code));
                            (200, success_html())
                        }
                        Err(message) => {
                            *slot = Some(Err(LoginFailure::runtime(message.clone())));
                            (400, error_html(&message))
                        }
                    }
                }
            }
        }
    };
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Not Implemented",
    };
    let response = format!(
        "HTTP/1.0 {status} {reason}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: \
         {}\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

/// Python's `webbrowser.open`: `BROWSER` commands, else the platform's
/// opener. True when a browser was started.
pub fn open_browser(url: &str, env: &Env) -> bool {
    use std::process::{Command, Stdio};
    let spawn = |mut command: Command| {
        command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
        command.spawn().is_ok()
    };
    if let Some(browsers) = env.get("BROWSER").filter(|b| !b.is_empty()) {
        let separator = if cfg!(windows) { ';' } else { ':' };
        for entry in browsers.split(separator).filter(|e| !e.is_empty()) {
            let mut words = entry.split_whitespace();
            let Some(program) = words.next() else { continue };
            let mut command = Command::new(program);
            let mut substituted = false;
            for word in words {
                if word.contains("%s") {
                    substituted = true;
                    command.arg(word.replace("%s", url));
                } else {
                    command.arg(word);
                }
            }
            if !substituted {
                command.arg(url);
            }
            if spawn(command) {
                return true;
            }
        }
        return false;
    }
    if cfg!(windows) {
        let mut command = Command::new("rundll32");
        command.args(["url.dll,FileProtocolHandler", url]);
        spawn(command)
    } else if cfg!(target_os = "macos") {
        let mut command = Command::new("open");
        command.arg(url);
        spawn(command)
    } else {
        let graphical = env.get("DISPLAY").is_some() || env.get("WAYLAND_DISPLAY").is_some();
        if !graphical || super::config::which("xdg-open", env).is_none() {
            return false;
        }
        let mut command = Command::new("xdg-open");
        command.arg(url);
        spawn(command)
    }
}

// ---------------------------------------------------------------------------
// Authorization-code flow
// ---------------------------------------------------------------------------

struct Flow<'a> {
    server_name: &'a str,
    server_url: &'a str,
    storage: &'a TokenStorage,
    provider: &'a Provider,
    extra_auth_params: BTreeMap<String, String>,
    env: &'a Env,
}

impl Flow<'_> {
    async fn run(
        &self,
        ui: &mut dyn OAuthInteraction,
        www_authenticate: &[String],
    ) -> Result<(), LoginFailure> {
        let client = http_client()?;
        let challenge = bearer_challenge(www_authenticate);
        let www_url = challenge.as_ref().and_then(|c| c.0.clone());
        let mut discovery = discover(&client, self.server_url, www_url.as_deref()).await?;
        discovery.challenge_scope = challenge.and_then(|c| c.1);

        // Redirect handling, Python's `build_oauth_provider`.
        let port = match self.provider.loopback_port() {
            Some(port) => port,
            None => {
                let stored = self.storage.stored_loopback_port();
                if stored.is_none() && self.storage.discard_client_info_if_loopback_unusable() {
                    tracing::info!(
                        "Discarded a stale MCP client registration for {} whose redirect URI \
                         can't serve loopback login; the handshake will register a fresh client.",
                        self.server_name
                    );
                }
                stored.unwrap_or_else(random_port)
            }
        };
        let mut server = LoopbackServer::new(port);
        let mut metadata = self.provider.client_metadata(Some(&server.redirect_uri));

        let scope = discovery.challenge_scope.clone().or_else(|| {
            for source in [&discovery.resource_metadata, &discovery.oauth_metadata] {
                if let Some(scopes) = source
                    .as_ref()
                    .and_then(|m| m.get("scopes_supported"))
                    .and_then(Value::as_array)
                {
                    return Some(
                        scopes.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(" "),
                    );
                }
            }
            None
        });
        if let Some(scope) = &scope {
            metadata.insert("scope".into(), json!(scope));
        }

        // Client registration.
        let client_info = match self.storage.get_field("client_info")? {
            Some(Value::Object(info)) => info,
            _ => {
                let url =
                    endpoint(&discovery, "registration_endpoint", self.server_url, "/register");
                let response = client
                    .post(&url)
                    .header("Content-Type", "application/json")
                    .body(Value::Object(metadata.clone()).to_string())
                    .send()
                    .await
                    .map_err(|e| LoginFailure::from_reqwest(&e))?;
                let status = response.status().as_u16();
                let text = response.text().await.unwrap_or_default();
                if status != 200 && status != 201 {
                    return Err(LoginFailure::new(
                        FailureKind::Other,
                        &["OAuthRegistrationError"],
                        format!("Registration failed: {status} {text}"),
                    ));
                }
                let Ok(Value::Object(registered)) = serde_json::from_str::<Value>(&text) else {
                    return Err(LoginFailure::new(
                        FailureKind::Other,
                        &["OAuthRegistrationError", "ValidationError"],
                        "Invalid registration response",
                    ));
                };
                if !registered.get("client_id").is_some_and(Value::is_string) {
                    return Err(LoginFailure::new(
                        FailureKind::Other,
                        &["OAuthRegistrationError", "ValidationError"],
                        "Invalid registration response",
                    ));
                }
                let mut info = metadata.clone();
                for (k, v) in registered {
                    info.insert(k, v);
                }
                self.storage.set_field("client_info", Value::Object(info.clone()))?;
                info
            }
        };
        let client_id =
            client_info.get("client_id").and_then(Value::as_str).unwrap_or_default().to_owned();
        let redirect_uri = client_info
            .get("redirect_uris")
            .and_then(Value::as_array)
            .and_then(|u| u.first())
            .and_then(Value::as_str)
            .map_or_else(
                || metadata["redirect_uris"][0].as_str().unwrap_or_default().to_owned(),
                str::to_owned,
            );

        // Authorization request.
        let verifier = pkce_verifier();
        let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(Sha256::digest(verifier.as_bytes()));
        let state = random_token(32);
        let resource = resource_param(&discovery, self.server_url);
        let mut params: Vec<(&str, String)> = vec![
            ("response_type", "code".into()),
            ("client_id", client_id.clone()),
            ("redirect_uri", redirect_uri.clone()),
            ("state", state.clone()),
            ("code_challenge", challenge),
            ("code_challenge_method", "S256".into()),
        ];
        if let Some(resource) = &resource {
            params.push(("resource", resource.clone()));
        }
        if let Some(scope) = client_info.get("scope").and_then(Value::as_str).or(scope.as_deref()) {
            params.push(("scope", scope.to_owned()));
        }
        let pairs: Vec<(&str, &str)> = params.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let authorize =
            endpoint(&discovery, "authorization_endpoint", self.server_url, "/authorize");
        let mut auth_url = format!("{authorize}?{}", form_body(&pairs));
        if !self.extra_auth_params.is_empty() {
            auth_url = append_query_params(&auth_url, &self.extra_auth_params);
        }

        let code = self.authorize(ui, &mut server, &auth_url).await?;
        if code.state.as_deref() != Some(state.as_str()) {
            return Err(LoginFailure::new(
                FailureKind::Other,
                &["OAuthFlowError"],
                "State parameter mismatch",
            ));
        }

        // Token exchange.
        let token_url = endpoint(&discovery, "token_endpoint", self.server_url, "/token");
        let mut body = vec![
            ("grant_type".to_owned(), "authorization_code".to_owned()),
            ("code".to_owned(), code.code),
            ("redirect_uri".to_owned(), redirect_uri),
            ("client_id".to_owned(), client_id),
            ("code_verifier".to_owned(), verifier),
        ];
        if let Some(resource) = resource {
            body.push(("resource".into(), resource));
        }
        let response = token_request(&client, &token_url, body, &client_info).await?;
        let status = response.status().as_u16();
        let text = response.text().await.unwrap_or_default();
        if status != 200 {
            return Err(LoginFailure::new(
                FailureKind::Other,
                &["OAuthTokenError"],
                format!("Token exchange failed ({status}): {text}"),
            ));
        }
        let tokens = serde_json::from_str::<Value>(&text)
            .ok()
            .as_ref()
            .and_then(OAuthToken::from_value)
            .ok_or_else(|| {
                LoginFailure::new(
                    FailureKind::Other,
                    &["OAuthTokenError", "ValidationError"],
                    "Invalid token response",
                )
            })?;
        self.storage.set_tokens(&tokens)?;
        if let Some(meta) = discovery.oauth_metadata {
            self.storage.set_field("oauth_metadata", meta)?;
        }
        Ok(())
    }

    async fn authorize(
        &self,
        ui: &mut dyn OAuthInteraction,
        server: &mut LoopbackServer,
        auth_url: &str,
    ) -> Result<AuthorizationCode, LoginFailure> {
        let mut browser_opened = false;
        if open_browser(auth_url, self.env) {
            match server.start() {
                Ok(()) => {
                    browser_opened = true;
                    ui.show_authorize_url(auth_url, true).await;
                }
                Err(e) => {
                    tracing::warn!(
                        "Could not start loopback OAuth callback server on port {}: {e}",
                        server.port
                    );
                    server.fail(LoginFailure::new(
                        FailureKind::LoopbackUnavailable(
                            "Local OAuth callback server could not be started.".into(),
                        ),
                        &["_LoopbackCallbackUnavailableError"],
                        "Local OAuth callback server could not be started.",
                    ));
                    ui.show_notice("Could not start the local OAuth callback server.").await;
                    ui.show_authorize_url(auth_url, false).await;
                }
            }
        } else {
            server.fail(LoginFailure::new(
                FailureKind::LoopbackUnavailable(
                    "No browser is available to complete the OAuth flow.".into(),
                ),
                &["_LoopbackCallbackUnavailableError"],
                "No browser is available to complete the OAuth flow.",
            ));
            ui.show_authorize_url(auth_url, false).await;
        }
        let waited = server.wait(Duration::from_secs_f64(LOOPBACK_CALLBACK_TIMEOUT)).await;
        server.close();
        match waited {
            Ok(code) => Ok(code),
            Err(failure)
                if matches!(
                    failure.kind,
                    FailureKind::LoopbackTimeout | FailureKind::LoopbackUnavailable(_)
                ) =>
            {
                if browser_opened {
                    ui.show_authorize_url(auth_url, false).await;
                }
                let message = match &failure.kind {
                    FailureKind::LoopbackUnavailable(m) => m.clone(),
                    _ => failure.message.clone(),
                };
                if browser_opened || matches!(failure.kind, FailureKind::LoopbackTimeout) {
                    ui.show_notice(&format!("{message}\nPaste the full callback URL instead."))
                        .await;
                } else {
                    // Python re-shows the URL it already showed before the notice.
                    ui.show_authorize_url(auth_url, false).await;
                    ui.show_notice(&format!("{message}\nPaste the full callback URL instead."))
                        .await;
                }
                let url = ui.request_callback_url().await?;
                parse_callback_url(&url).map_err(LoginFailure::runtime)
            }
            Err(failure) => Err(failure),
        }
    }
}

// ---------------------------------------------------------------------------
// Device flow (GitHub)
// ---------------------------------------------------------------------------

/// Python's `_run_device_flow`.
///
/// # Errors
///
/// Python's `RuntimeError` messages.
pub async fn run_device_flow(
    device_code_url: &str,
    token_url: &str,
    client_id: &str,
    ui: &mut dyn OAuthInteraction,
) -> Result<OAuthToken, LoginFailure> {
    let client = http_client()?;
    let response = client
        .post(device_code_url)
        .header("Accept", "application/json")
        .header("Content-Type", "application/x-www-form-urlencoded")
        .body(form_body(&[("client_id", client_id)]))
        .send()
        .await
        .map_err(|e| LoginFailure::from_reqwest(&e))?;
    let status = response.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(LoginFailure::new(
            FailureKind::Other,
            &["RuntimeError", "HTTPStatusError"],
            format!("Device code request failed: HTTP {status} from {device_code_url}."),
        ));
    }
    let body: Value = response.json().await.unwrap_or(Value::Null);
    let text = |k: &str| body.get(k).and_then(Value::as_str).map(str::to_owned);
    let (Some(device_code), Some(user_code), Some(verification_uri)) =
        (text("device_code"), text("user_code"), text("verification_uri"))
    else {
        return Err(LoginFailure::runtime(format!(
            "Device code response from {device_code_url} is missing required fields"
        )));
    };
    let expires_in = body.get("expires_in").and_then(Value::as_i64).unwrap_or(900);
    let mut interval = body.get("interval").and_then(Value::as_i64).unwrap_or(5).max(1);
    ui.show_device_code(&verification_uri, &user_code, expires_in).await;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(expires_in.max(0) as u64);
    while tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_secs(interval as u64)).await;
        let response = client
            .post(token_url)
            .header("Accept", "application/json")
            .header("Content-Type", "application/x-www-form-urlencoded")
            .body(form_body(&[
                ("client_id", client_id),
                ("device_code", &device_code),
                ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
            ]))
            .send()
            .await
            .map_err(|e| LoginFailure::from_reqwest(&e))?;
        let status = response.status().as_u16();
        let body: Value = response.json().await.unwrap_or_else(|_| json!({}));
        match body.get("error").and_then(Value::as_str) {
            Some("authorization_pending") => continue,
            Some("slow_down") => {
                interval += 5;
                continue;
            }
            Some(err) => {
                let desc =
                    body.get("error_description").and_then(Value::as_str).unwrap_or_default();
                return Err(LoginFailure::runtime(format!("Device flow failed: {err}: {desc}")));
            }
            None => {}
        }
        if !(200..300).contains(&status) {
            return Err(LoginFailure::runtime(format!(
                "Token request failed: HTTP {status} from {token_url}."
            )));
        }
        return OAuthToken::from_value(&body).ok_or_else(|| {
            LoginFailure::runtime(format!(
                "Token response from {token_url} is not a valid OAuth token payload"
            ))
        });
    }
    Err(LoginFailure::runtime("Device flow timed out. Try logging in again."))
}

// ---------------------------------------------------------------------------
// Login
// ---------------------------------------------------------------------------

/// Python's `mcp_auth.login`: runs the provider's login and the OAuth
/// handshake, then reports success through `ui`.
///
/// # Errors
///
/// A [`LoginFailure`] to show with [`format_login_failure`].
pub async fn login(
    paths: &Paths,
    env: &Env,
    server_name: &str,
    server_config: &Map<String, Value>,
    ui: &mut dyn OAuthInteraction,
) -> Result<(), LoginFailure> {
    let transport = resolve_server_type(server_config);
    if transport != "http" && transport != "sse" {
        return Err(LoginFailure::new(
            FailureKind::Other,
            &["ValueError"],
            format!(
                "Server '{server_name}' uses {} transport; OAuth login is only valid for http/sse.",
                py_repr(&transport)
            ),
        ));
    }
    let resolved = resolve_mcp_server_env(server_name, server_config, env).map_err(|e| {
        LoginFailure::new(
            FailureKind::Config(e.message().to_owned()),
            &["MCPConfigError"],
            e.message(),
        )
    })?;
    let url = resolved.get("url").and_then(Value::as_str).unwrap_or_default().to_owned();
    let oauth = resolved.get("oauth").and_then(Value::as_object).cloned();
    let client_id = oauth.as_ref().and_then(|o| o.get("client_id")).and_then(Value::as_str);
    let storage = TokenStorage::new(paths, server_name, Some(&url), client_id)
        .map_err(|m| LoginFailure::new(FailureKind::Other, &["ValueError"], m))?;
    let provider = resolve_provider(&url, oauth.as_ref());
    let mut success = format!("Logged in to MCP server '{server_name}'.");
    if env_truthy(env, "DEEPAGENTS_CODE_DEBUG") {
        success.push_str(&format!(" Tokens saved to {}.", storage.path().display()));
    }
    let mut extra_auth_params = BTreeMap::new();
    match &provider {
        Provider::GitHub => {
            let token =
                run_device_flow(GITHUB_DEVICE_CODE_URL, GITHUB_TOKEN_URL, GITHUB_MCP_CLIENT_ID, ui)
                    .await?;
            let expires_at = token.expires_in.map(|e| now() + e as f64);
            storage.update(|data| {
                data.insert("tokens".into(), token.to_value());
                data.insert(
                    "client_info".into(),
                    json!({
                        "redirect_uris": ["http://localhost/callback"],
                        "token_endpoint_auth_method": "none",
                        "grant_types": ["urn:ietf:params:oauth:grant-type:device_code"],
                        "response_types": ["code"],
                        "client_id": GITHUB_MCP_CLIENT_ID,
                    }),
                );
                match expires_at {
                    Some(at) => {
                        data.insert("expires_at".into(), json!(at));
                    }
                    None => {
                        data.remove("expires_at");
                    }
                }
            })?;
            ui.show_success(&success).await;
            return Ok(());
        }
        Provider::Slack { client_id, client_secret } => {
            let mut info = provider.client_metadata(None);
            info.remove("client_name");
            info.insert("client_id".into(), json!(client_id));
            if let Some(secret) = client_secret {
                info.insert("client_secret".into(), json!(secret));
            }
            if storage.get_field("client_info")? != Some(Value::Object(info.clone())) {
                storage.set_field("client_info", Value::Object(info))?;
            }
            if let Some(Some(team)) = ui.prompt_slack_team_id().await {
                extra_auth_params.insert("team".into(), team);
            }
        }
        Provider::Generic => {}
    }
    let headers: BTreeMap<String, String> = resolved
        .get("headers")
        .and_then(Value::as_object)
        .map(|h| h.iter().map(|(k, v)| (k.clone(), super::config::py_str(v))).collect())
        .unwrap_or_default();
    let fresh = storage.fresh_login();
    match probe_server(&url, &transport, &headers).await? {
        Probe::Unauthorized(www) => {
            let flow = Flow {
                server_name,
                server_url: &url,
                storage: &fresh,
                provider: &provider,
                extra_auth_params,
                env,
            };
            flow.run(ui, &www).await?;
        }
        Probe::Open => {}
    }
    ui.show_success(&success).await;
    Ok(())
}

// ---------------------------------------------------------------------------
// Run-time credentials
// ---------------------------------------------------------------------------

/// Credentials of a connection from stored tokens, refreshed when they are
/// about to expire, Python's non-interactive `_ExpiryAwareOAuthClientProvider`.
/// A token that cannot be used or refreshed is Python's
/// `MCPReauthRequiredError`, recorded in [`reauth_required`](Self::reauth_required).
pub struct StoredOAuth {
    server_name: String,
    server_url: String,
    storage: TokenStorage,
    reauth: Arc<Mutex<bool>>,
}

impl StoredOAuth {
    /// Credentials for a server.
    pub fn new(server_name: &str, server_url: &str, storage: TokenStorage) -> Self {
        Self {
            server_name: server_name.to_owned(),
            server_url: server_url.to_owned(),
            storage,
            reauth: Arc::new(Mutex::new(false)),
        }
    }

    /// Whether the last request found the server needing a new login.
    pub fn reauth_required(&self) -> bool {
        *self.reauth.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn fail(&self) -> langchain_core::Error {
        *self.reauth.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        langchain_core::Error::Config(reauth_message(&self.server_name))
    }

    async fn refresh(&self, tokens: &OAuthToken) -> Result<OAuthToken, langchain_core::Error> {
        let Some(refresh_token) = &tokens.refresh_token else { return Err(self.fail()) };
        let client = http_client().map_err(|f| langchain_core::Error::Config(f.message))?;
        let metadata = match self.storage.get_field("oauth_metadata") {
            Ok(Some(meta)) => Some(meta),
            _ => {
                let found = discover(&client, &self.server_url, None).await.ok();
                let meta = found.and_then(|d| d.oauth_metadata);
                if let Some(meta) = &meta {
                    let _ = self.storage.set_field("oauth_metadata", meta.clone());
                }
                meta
            }
        };
        let discovery = Discovery { oauth_metadata: metadata, ..Discovery::default() };
        let token_url = endpoint(&discovery, "token_endpoint", &self.server_url, "/token");
        let client_info = match self.storage.get_field("client_info") {
            Ok(Some(Value::Object(info))) => info,
            _ => Map::new(),
        };
        let mut body = vec![
            ("grant_type".to_owned(), "refresh_token".to_owned()),
            ("refresh_token".to_owned(), refresh_token.clone()),
        ];
        if let Some(id) = client_info.get("client_id").and_then(Value::as_str) {
            body.push(("client_id".into(), id.to_owned()));
        }
        let response = token_request(&client, &token_url, body, &client_info)
            .await
            .map_err(|f| langchain_core::Error::Config(f.message))?;
        let status = response.status().as_u16();
        if status != 200 {
            tracing::warn!("Token refresh failed: {status}");
            return Err(self.fail());
        }
        let value: Value = response.json().await.unwrap_or(Value::Null);
        let mut fresh = OAuthToken::from_value(&value).ok_or_else(|| self.fail())?;
        if fresh.refresh_token.is_none() {
            fresh.refresh_token = tokens.refresh_token.clone();
        }
        self.storage.set_tokens(&fresh).map_err(|f| langchain_core::Error::Config(f.message))?;
        Ok(fresh)
    }
}

static REFRESH_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[async_trait]
impl langchain_mcp_adapters::McpAuth for StoredOAuth {
    async fn headers(
        &self,
    ) -> langchain_core::Result<BTreeMap<String, langchain_core::SecretString>> {
        let _guard = REFRESH_LOCK.lock().await;
        let (tokens, expires_at) = self
            .storage
            .get_tokens_with_expiry()
            .map_err(|f| langchain_core::Error::Config(f.message))?;
        let Some(mut tokens) = tokens else { return Err(self.fail()) };
        let expired = match expires_at {
            Some(at) => at - REFRESH_SAFETY_MARGIN_SECONDS <= now(),
            None => tokens.refresh_token.is_some(),
        };
        if expired {
            tokens = self.refresh(&tokens).await?;
        }
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".to_owned(),
            langchain_core::SecretString::new(format!("Bearer {}", tokens.access_token)),
        );
        Ok(headers)
    }
}

/// Python's `is_env_truthy`: `1`/`true`/`yes`/`on`, case-insensitive.
pub fn env_truthy(env: &Env, name: &str) -> bool {
    env.get(name).is_some_and(|raw| {
        matches!(raw.trim().to_lowercase().as_str(), "1" | "true" | "yes" | "on")
    })
}

/// Where the token file of a server lives, for messages.
pub fn token_file_for(
    paths: &Paths,
    server_name: &str,
    url: &str,
    client_id: Option<&str>,
) -> Option<PathBuf> {
    TokenStorage::new(paths, server_name, Some(url), client_id).ok().map(|s| s.path())
}

/// The path of a store directory relative to `paths`, for messages.
pub fn display(paths: &Paths, path: &Path) -> String {
    paths.display(path)
}
