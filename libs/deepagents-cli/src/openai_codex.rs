//! ChatGPT OAuth for the `openai_codex` provider, Python's
//! `deepagents_code.integrations.openai_codex`: sign-in status, sign-out,
//! the browser sign-in with the authorize URL shown before the callback
//! wait (and a cancel that frees the port), and the model.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use langchain_openai::ChatOpenAiCodex;
use langchain_openai::chatgpt_oauth::{
    self as oauth, CHATGPT_CLIENT_ID, CancelFlag, ChatGptTokenProvider, DEFAULT_REDIRECT_HOST,
    DEFAULT_REDIRECT_PATH, DEFAULT_REDIRECT_PORT, DEFAULT_REFRESH_SKEW, FileChatGptTokenProvider,
    OAuthEndpoints, OAuthError,
};

use crate::paths::Paths;

/// The message of a missing token, Python's `MissingCredentialsError`.
pub const NOT_SIGNED_IN: &str = "Not signed in to ChatGPT. Run `/auth` and select openai_codex to sign in with your ChatGPT account.";
/// The message of a token that could not be refreshed.
pub const SESSION_EXPIRED: &str =
    "ChatGPT session expired. Run `/auth` and select openai_codex to sign in again.";
/// The message of a cancelled sign-in.
pub const CANCELLED: &str = "Sign-in was cancelled.";
/// Seconds to wait for the browser callback, `_LOOPBACK_TIMEOUT_SECONDS`.
pub const LOOPBACK_TIMEOUT: Duration = Duration::from_secs(300);

/// A snapshot of the sign-in state, Python's `CodexAuthStatus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodexAuthStatus {
    /// A usable token bundle is stored.
    pub logged_in: bool,
    /// The token store.
    pub store_path: PathBuf,
    /// The ChatGPT account id.
    pub account_id: Option<String>,
    /// The ChatGPT plan (`plus`, `pro`, ...).
    pub plan_type: Option<String>,
    /// When the access token expires.
    pub expires_at: Option<DateTime<Utc>>,
    /// Past expiry or within the 5-minute refresh skew, when the snapshot
    /// was taken.
    pub is_expired: bool,
    /// Why an existing store could not be read.
    pub unreadable_reason: Option<String>,
}

impl CodexAuthStatus {
    fn logged_out(store_path: PathBuf, unreadable_reason: Option<String>) -> Self {
        Self {
            logged_in: false,
            store_path,
            account_id: None,
            plan_type: None,
            expires_at: None,
            is_expired: false,
            unreadable_reason,
        }
    }
}

/// `default_store_path`: `~/.deepagents/.state/chatgpt-auth.json`.
pub fn default_store_path(paths: &Paths) -> PathBuf {
    paths.state_dir().join("chatgpt-auth.json")
}

/// `get_status`: the stored token's state, read without refreshing.
pub fn get_status(store_path: &Path) -> CodexAuthStatus {
    let provider = FileChatGptTokenProvider::new(store_path);
    match provider.read_from_disk() {
        Err(error) => CodexAuthStatus::logged_out(store_path.to_owned(), Some(error.to_string())),
        Ok(None) => CodexAuthStatus::logged_out(store_path.to_owned(), None),
        Ok(Some(token)) => CodexAuthStatus {
            logged_in: true,
            store_path: store_path.to_owned(),
            account_id: token.account_id.clone(),
            plan_type: token.plan_type.clone(),
            expires_at: Some(token.expires_at()),
            is_expired: token.is_expired(DEFAULT_REFRESH_SKEW),
            unreadable_reason: None,
        },
    }
}

/// `is_logged_in`.
pub fn is_logged_in(store_path: &Path) -> bool {
    get_status(store_path).logged_in
}

/// `logout`: whether a token file was removed.
///
/// # Errors
///
/// When the file exists but cannot be removed.
pub fn logout(store_path: &Path) -> std::io::Result<bool> {
    if !store_path.exists() {
        return Ok(false);
    }
    std::fs::remove_file(store_path)?;
    Ok(true)
}

/// `_get_codex_auth_status`: the status detail and whether it counts as
/// configured. An expired access token is still configured: the refresh
/// token renews it when the model is built.
pub fn auth_detail(store_path: &Path) -> (bool, String) {
    let status = get_status(store_path);
    if let Some(reason) = status.unreadable_reason {
        return (false, format!("token store unreadable: {reason}"));
    }
    if !status.logged_in {
        return (false, "not signed in to ChatGPT".into());
    }
    let mut detail = match &status.plan_type {
        Some(plan) => format!("signed in to ChatGPT ({plan})"),
        None => "signed in to ChatGPT".into(),
    };
    if status.is_expired {
        detail.push_str("; access token will refresh on use");
    }
    (true, detail)
}

/// `_codex_plan_from_detail`: the plan in the detail's parentheses.
pub fn plan_from_detail(detail: &str) -> Option<&str> {
    let (_, tail) = detail.split_once('(')?;
    let (plan, _) = tail.split_once(')')?;
    (!plan.is_empty()).then_some(plan)
}

/// The UI hooks of the browser sign-in, Python's `CodexLoginInteraction`.
#[async_trait::async_trait]
pub trait CodexLoginInteraction: Send {
    /// Shows the authorize URL, once, before the callback wait.
    async fn show_authorize_url(&mut self, url: &str, opened_in_browser: bool) {
        let prefix =
            if opened_in_browser { "Browser opened to: " } else { "Open this URL in a browser: " };
        println!("\n{prefix}{url}\n");
    }
}

/// The stdout interaction, Python's default `CodexLoginInteraction()`.
pub struct StdoutInteraction;

impl CodexLoginInteraction for StdoutInteraction {}

/// Opens a URL, returning whether a browser started.
pub type BrowserOpener = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// How [`run_browser_login`] reaches the network, for tests.
#[derive(Clone)]
pub struct BrowserLoginOptions {
    /// The token store.
    pub store_path: PathBuf,
    /// Opens the authorize URL, returning whether a browser started;
    /// `None` opens none.
    pub open_browser: Option<BrowserOpener>,
    /// The callback port.
    pub port: u16,
    /// How long to wait for the callback.
    pub timeout: Duration,
    /// The OAuth endpoints.
    pub endpoints: OAuthEndpoints,
}

impl BrowserLoginOptions {
    /// OpenAI's endpoints, port 1455, 300 seconds and the system browser.
    pub fn new(store_path: PathBuf) -> Self {
        Self {
            store_path,
            open_browser: Some(Arc::new(oauth::open_browser)),
            port: DEFAULT_REDIRECT_PORT,
            timeout: LOOPBACK_TIMEOUT,
            endpoints: OAuthEndpoints::default(),
        }
    }
}

/// `run_browser_login`: the Authorization Code Flow with PKCE, the
/// authorize URL shown through `interaction`, the callback awaited (a set
/// `cancel` stops it within a second and frees the port), the code
/// exchanged and the token saved. A cancel during the exchange saves
/// nothing.
///
/// # Errors
///
/// [`OAuthError::Cancelled`], a state mismatch, a missing code, a bind
/// failure, a token endpoint error, or [`OAuthError::Timeout`].
pub async fn run_browser_login(
    interaction: &mut dyn CodexLoginInteraction,
    options: BrowserLoginOptions,
    cancel: Option<&CancelFlag>,
) -> Result<CodexAuthStatus, OAuthError> {
    let redirect_uri =
        format!("http://{DEFAULT_REDIRECT_HOST}:{}{DEFAULT_REDIRECT_PATH}", options.port);
    let state = oauth::token_urlsafe(32)?;
    let (verifier, challenge) = oauth::generate_pkce_pair()?;
    let authorize_url = oauth::build_authorize_url(
        &options.endpoints.authorize_url,
        CHATGPT_CLIENT_ID,
        &redirect_uri,
        &state,
        &challenge,
        oauth::DEFAULT_SCOPE,
    );
    tracing::info!("Starting ChatGPT OAuth sign-in flow at {}", options.endpoints.authorize_url);
    let opened = match options.open_browser {
        Some(open) => {
            let url = authorize_url.clone();
            let open = Arc::clone(&open);
            let opened = tokio::task::spawn_blocking(move || open(&url)).await.unwrap_or(false);
            if !opened {
                tracing::warn!("Could not launch a browser for ChatGPT sign-in");
            }
            opened
        }
        None => false,
    };
    interaction.show_authorize_url(&authorize_url, opened).await;
    let result = oauth::wait_for_callback(
        DEFAULT_REDIRECT_HOST,
        options.port,
        DEFAULT_REDIRECT_PATH,
        options.timeout,
        cancel,
        "Free the port and try again.",
    )
    .await?;
    let cancelled = || cancel.is_some_and(CancelFlag::is_cancelled);
    if cancelled() {
        return Err(OAuthError::Cancelled(CANCELLED.into()));
    }
    let code = oauth::check_callback(&result, &state).map_err(|e| match e {
        // `.rstrip()` of the message without a description.
        OAuthError::Runtime(m) => OAuthError::Runtime(m.trim_end().to_owned()),
        other => other,
    })?;
    let response = oauth::post_form(
        &options.endpoints.token_url,
        &[
            ("grant_type", "authorization_code"),
            ("code", &code),
            ("redirect_uri", &redirect_uri),
            ("client_id", CHATGPT_CLIENT_ID),
            ("code_verifier", &verifier),
        ],
        Duration::from_secs(30),
    )
    .await?;
    if cancelled() {
        return Err(OAuthError::Cancelled(CANCELLED.into()));
    }
    let token = oauth::token_from_response(&response, None)?;
    FileChatGptTokenProvider::new(&options.store_path).save(&token).await?;
    Ok(get_status(&options.store_path))
}

/// `build_chat_model`: a Codex model on the token store. A missing token is
/// [`NOT_SIGNED_IN`]; an expired one is refreshed now (when a multi-thread
/// runtime is running), a failed refresh being [`SESSION_EXPIRED`].
///
/// # Errors
///
/// Those messages, or `Failed to initialize Codex model '...': ...`.
pub fn build_chat_model(model_name: &str, store_path: &Path) -> Result<ChatOpenAiCodex, String> {
    let provider = Arc::new(FileChatGptTokenProvider::new(store_path));
    let token = match provider.read_from_disk() {
        Ok(Some(token)) => token,
        Ok(None) => return Err(NOT_SIGNED_IN.into()),
        Err(e) => {
            return Err(format!(
                "Failed to initialize Codex model 'openai_codex:{model_name}': {e}"
            ));
        }
    };
    let multi_thread = tokio::runtime::Handle::try_current()
        .is_ok_and(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread);
    if token.is_expired(DEFAULT_REFRESH_SKEW) && multi_thread {
        let refreshed = tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(provider.get_token())
        });
        match refreshed {
            Ok(_) => {}
            Err(OAuthError::Refresh(_)) => return Err(SESSION_EXPIRED.into()),
            Err(OAuthError::NotFound(_)) => return Err(NOT_SIGNED_IN.into()),
            Err(e) => {
                return Err(format!(
                    "Failed to initialize Codex model 'openai_codex:{model_name}': {e}"
                ));
            }
        }
    }
    let provider: Arc<dyn ChatGptTokenProvider> = provider;
    ChatOpenAiCodex::with_token_provider(model_name, provider)
        .map_err(|e| format!("Failed to initialize Codex model 'openai_codex:{model_name}': {e}"))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    fn temp_store() -> PathBuf {
        std::env::temp_dir()
            .join(format!(
                "dcode-codex-{}",
                oauth::token_urlsafe(9).unwrap().replace(['-', '_'], "x")
            ))
            .join("chatgpt-auth.json")
    }

    fn store_token(path: &Path, expires_at: &str, plan: Option<&str>) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let data = serde_json::json!({"access_token": "a", "refresh_token": "r",
            "expires_at": expires_at, "plan_type": plan, "account_id": "acc"});
        std::fs::write(path, data.to_string()).unwrap();
    }

    #[test]
    fn status_detail_and_logout_follow_python() {
        let store = temp_store();
        assert_eq!(auth_detail(&store), (false, "not signed in to ChatGPT".into()));
        store_token(&store, "2000-01-01T00:00:00+00:00", Some("pro"));
        let status = get_status(&store);
        assert!(status.logged_in && status.is_expired);
        assert_eq!(
            auth_detail(&store),
            (true, "signed in to ChatGPT (pro); access token will refresh on use".into())
        );
        assert_eq!(plan_from_detail("signed in to ChatGPT (pro); x"), Some("pro"));
        assert_eq!(plan_from_detail("signed in to ChatGPT"), None);
        std::fs::write(&store, "{").unwrap();
        let (configured, detail) = auth_detail(&store);
        assert!(!configured && detail.starts_with("token store unreadable: "), "{detail}");
        assert!(logout(&store).unwrap());
        assert!(!logout(&store).unwrap());
        assert_eq!(build_chat_model("gpt-6-luna", &store).err().as_deref(), Some(NOT_SIGNED_IN));
        let _ = std::fs::remove_dir_all(store.parent().unwrap());
    }

    struct Recorder(tokio::sync::mpsc::UnboundedSender<String>);

    #[async_trait::async_trait]
    impl CodexLoginInteraction for Recorder {
        async fn show_authorize_url(&mut self, url: &str, opened: bool) {
            assert!(!opened);
            let _ = self.0.send(url.to_owned());
        }
    }

    async fn get(port: u16, target: &str) -> Option<u16> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(("127.0.0.1", port)).await.ok()?;
        let request = format!("GET {target} HTTP/1.1\r\nHost: localhost\r\n\r\n");
        stream.write_all(request.as_bytes()).await.ok()?;
        let mut response = String::new();
        stream.read_to_string(&mut response).await.ok()?;
        response.split(' ').nth(1)?.parse().ok()
    }

    async fn serve_token() -> (tokio::task::JoinHandle<String>, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/token", listener.local_addr().unwrap());
        let task = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = vec![0_u8; 8192];
            let mut request = String::new();
            while !request.contains("code_verifier") {
                let n = stream.read(&mut buffer).await.unwrap();
                if n == 0 {
                    break;
                }
                request.push_str(&String::from_utf8_lossy(&buffer[..n]));
            }
            let body = r#"{"access_token":"new","refresh_token":"r","expires_in":3600}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            request
        });
        (task, url)
    }

    #[tokio::test]
    async fn browser_login_saves_the_exchanged_token() {
        let store = temp_store();
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let (token_server, token_url) = serve_token().await;
        let mut options = BrowserLoginOptions::new(store.clone());
        options.open_browser = None;
        options.port = port;
        options.timeout = Duration::from_secs(10);
        options.endpoints.token_url = token_url;
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let login =
            tokio::spawn(async move { run_browser_login(&mut Recorder(tx), options, None).await });
        let url = rx.recv().await.unwrap();
        let state = url::Url::parse(&url)
            .unwrap()
            .query_pairs()
            .find(|(k, _)| k == "state")
            .map(|(_, v)| v.into_owned())
            .unwrap();
        let mut status = None;
        for _ in 0..50 {
            status = get(port, &format!("/auth/callback?code=the-code&state={state}")).await;
            if status.is_some() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(status, Some(200));
        let result = login.await.unwrap().unwrap();
        assert!(result.logged_in);
        let request = token_server.await.unwrap();
        assert!(request.contains("code=the-code"), "{request}");
        assert!(request.contains("grant_type=authorization_code"));
        let _ = std::fs::remove_dir_all(store.parent().unwrap());
    }

    #[tokio::test]
    async fn a_cancelled_login_frees_the_port() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let mut options = BrowserLoginOptions::new(temp_store());
        options.open_browser = None;
        options.port = port;
        let cancel = CancelFlag::new();
        let flag = cancel.clone();
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let login = tokio::spawn(async move {
            run_browser_login(&mut Recorder(tx), options, Some(&flag)).await
        });
        rx.recv().await.unwrap();
        cancel.cancel();
        let error = login.await.unwrap().unwrap_err();
        assert_eq!(error, OAuthError::Cancelled(CANCELLED.into()));
        assert!(std::net::TcpListener::bind(("127.0.0.1", port)).is_ok());
    }
}
