//! Sandbox lifecycle through the Daytona REST API.

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::sandbox::DaytonaRunner;
use crate::util::encode;
use crate::{DEFAULT_API_URL, LANGUAGE_LABEL, SDK_VERSION};

const PROVIDER: &str = "daytona";

/// Languages the code toolbox of a sandbox supports.
const LANGUAGES: [&str; 3] = ["python", "typescript", "javascript"];

/// Credentials and endpoint of the Daytona API, like `DaytonaConfig` of the
/// Python SDK.
#[derive(Clone)]
pub struct DaytonaConfig {
    /// API key, sent as a bearer token.
    pub api_key: Option<SecretString>,
    /// JWT token, used when there is no API key; needs `organization_id`.
    pub jwt_token: Option<SecretString>,
    /// Organization of the JWT token, sent in `X-Daytona-Organization-ID`.
    pub organization_id: Option<String>,
    /// Region where new sandboxes are created; the organization's default if
    /// `None`.
    pub target: Option<String>,
    /// Endpoint (`base_url`, by default [`DEFAULT_API_URL`]), limits and
    /// retries of the API requests. Retries are off by default, so that a
    /// failed creation is never sent twice.
    pub http: HttpConfig,
}

impl DaytonaConfig {
    /// Uses `api_key` with the default endpoint.
    pub fn new(api_key: SecretString) -> Self {
        let mut http = HttpConfig::new(DEFAULT_API_URL);
        http.retry = RetryPolicy::none();
        http.timeout = Duration::from_secs(60);
        Self { api_key: Some(api_key), jwt_token: None, organization_id: None, target: None, http }
    }

    /// Reads `DAYTONA_API_KEY`, or `DAYTONA_JWT_TOKEN` with
    /// `DAYTONA_ORGANIZATION_ID`, and `DAYTONA_API_URL` (or the deprecated
    /// `DAYTONA_SERVER_URL`) and `DAYTONA_TARGET`, like the Python SDK.
    pub fn from_env() -> Result<Self> {
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        let mut config = Self::new(SecretString::new(""));
        config.jwt_token = var("DAYTONA_JWT_TOKEN").map(SecretString::new);
        config.api_key = match (var("DAYTONA_API_KEY"), &config.jwt_token) {
            (Some(key), None) => Some(SecretString::new(key)),
            _ => None,
        };
        config.organization_id = var("DAYTONA_ORGANIZATION_ID");
        if let Some(url) = var("DAYTONA_API_URL").or_else(|| var("DAYTONA_SERVER_URL")) {
            config.http.base_url = url;
        }
        config.target = var("DAYTONA_TARGET");
        Ok(config)
    }
}

/// Options of a new sandbox, like `CreateSandboxFromSnapshotParams` of the
/// Python SDK. Building from a Docker image is not supported here; build a
/// snapshot from it and use [`snapshot`](Self::snapshot).
#[derive(Debug, Clone, Default)]
pub struct CreateSandboxParams {
    /// Name of the sandbox; its id if `None`.
    pub name: Option<String>,
    /// Snapshot (id or name) to start from; Daytona's default if `None`.
    pub snapshot: Option<String>,
    /// Language of the code toolbox: `python` (the default), `typescript` or
    /// `javascript`.
    pub language: Option<String>,
    /// Operating system user.
    pub os_user: Option<String>,
    /// Environment variables.
    pub env_vars: BTreeMap<String, String>,
    /// Labels.
    pub labels: BTreeMap<String, String>,
    /// Whether the HTTP preview is public.
    pub public: Option<bool>,
    /// Minutes without activity before the sandbox stops; 0 disables it.
    pub auto_stop_interval: Option<u32>,
    /// Minutes after stopping before the sandbox is archived.
    pub auto_archive_interval: Option<u32>,
    /// Minutes after stopping before the sandbox is deleted; negative
    /// disables it, 0 deletes it right away.
    pub auto_delete_interval: Option<i32>,
    /// Blocks all network access.
    pub network_block_all: Option<bool>,
    /// Comma-separated CIDR networks the sandbox may reach.
    pub network_allow_list: Option<String>,
    /// How long to wait for the sandbox to start; 60 seconds if `None`, no
    /// limit if zero.
    pub timeout: Option<Duration>,
}

/// A sandbox as the API describes it.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SandboxInfo {
    /// Id.
    pub id: String,
    /// Name.
    #[serde(default)]
    pub name: Option<String>,
    /// State, such as `started` or `stopped`.
    #[serde(default)]
    pub state: Option<String>,
    /// Why the sandbox is in an error state.
    #[serde(default)]
    pub error_reason: Option<String>,
    /// Base URL of the toolbox API of the sandbox.
    #[serde(default)]
    pub toolbox_proxy_url: Option<String>,
    /// Operating system user.
    #[serde(default)]
    pub user: Option<String>,
    /// Region.
    #[serde(default)]
    pub target: Option<String>,
    /// Labels.
    #[serde(default)]
    pub labels: BTreeMap<String, String>,
}

/// A snapshot as the API describes it, like `Snapshot` of the Python SDK.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct SnapshotInfo {
    /// Id.
    pub id: String,
    /// Name, by which sandboxes are created from the snapshot.
    pub name: String,
    /// Docker image the snapshot was built from.
    #[serde(default)]
    pub image_name: Option<String>,
    /// State: `active` when sandboxes can start from it, also `pending`,
    /// `building`, `pulling`, `inactive`, `error`, `build_failed` or
    /// `removing`.
    #[serde(default)]
    pub state: Option<String>,
    /// Why the snapshot is in an error state.
    #[serde(default)]
    pub error_reason: Option<String>,
}

/// States in which a snapshot no longer changes on its own.
const SNAPSHOT_TERMINAL_STATES: [&str; 3] = ["active", "error", "build_failed"];

/// A client of the Daytona API. Cloning is cheap.
#[derive(Clone)]
pub struct Daytona {
    api: HttpClient,
    config: DaytonaConfig,
    credential: SecretString,
    check_interval: Duration,
    snapshot_poll_interval: Duration,
}

impl Daytona {
    /// Creates a client. Fails without credentials, or with a JWT token but
    /// no organization.
    pub fn new(config: DaytonaConfig) -> Result<Self> {
        let key = config.api_key.as_ref().filter(|key| !key.expose().trim().is_empty());
        let credential = match (key, &config.jwt_token) {
            (Some(key), _) => key.clone(),
            (None, Some(token)) if config.organization_id.is_some() => token.clone(),
            (None, Some(_)) => {
                return Err(Error::Config(
                    "DAYTONA_ORGANIZATION_ID is required when authenticating with \
                     DAYTONA_JWT_TOKEN."
                        .into(),
                ));
            }
            (None, None) => {
                return Err(Error::Config(
                    "API key or JWT token is required. Set DAYTONA_API_KEY, or both \
                     DAYTONA_JWT_TOKEN and DAYTONA_ORGANIZATION_ID."
                        .into(),
                ));
            }
        };
        let api = authorized(&credential, &config, config.http.clone())?;
        Ok(Self {
            api,
            config,
            credential,
            check_interval: Duration::from_millis(100),
            snapshot_poll_interval: Duration::from_secs(1),
        })
    }

    /// Creates a client from the environment; see [`DaytonaConfig::from_env`].
    pub fn from_env() -> Result<Self> {
        Self::new(DaytonaConfig::from_env()?)
    }

    /// Sets how often the state of a sandbox is checked while waiting for it;
    /// 100 ms by default.
    #[must_use]
    pub fn with_check_interval(mut self, interval: Duration) -> Self {
        self.check_interval = interval;
        self
    }

    /// Sets how often the state of a snapshot is checked while
    /// [`create_snapshot`](Self::create_snapshot) waits for its build; 1
    /// second by default, like the Python SDK.
    #[must_use]
    pub fn with_snapshot_poll_interval(mut self, interval: Duration) -> Self {
        self.snapshot_poll_interval = interval;
        self
    }

    /// Creates a sandbox and waits until it has started.
    pub async fn create(&self, params: &CreateSandboxParams) -> Result<SandboxInfo> {
        let language = params.language.as_deref().unwrap_or("python");
        if !LANGUAGES.contains(&language) {
            return Err(Error::InvalidInput(format!(
                "Invalid code-toolbox-language: {language}. Supported languages: {}",
                LANGUAGES.join(", ")
            )));
        }
        let timeout = params.timeout.unwrap_or(Duration::from_secs(60));
        let mut labels = params.labels.clone();
        labels.insert(LANGUAGE_LABEL.into(), language.into());
        let mut body = Map::new();
        let mut put = |key: &str, value: Value| {
            if !value.is_null() {
                body.insert(key.into(), value);
            }
        };
        put("name", json!(params.name));
        put("user", json!(params.os_user));
        put("env", json!(params.env_vars));
        put("labels", json!(labels));
        put("public", json!(params.public));
        put("target", json!(self.config.target));
        put("autoStopInterval", json!(params.auto_stop_interval));
        put("autoArchiveInterval", json!(params.auto_archive_interval));
        put("autoDeleteInterval", json!(params.auto_delete_interval));
        put("volumes", json!([]));
        put("networkBlockAll", json!(params.network_block_all));
        put("networkAllowList", json!(params.network_allow_list));
        put("snapshot", json!(params.snapshot));

        let started = Instant::now();
        let info: SandboxInfo =
            bounded(timeout, self.api.post_json("/sandbox", &Value::Object(body))).await?;
        if info.state.as_deref() == Some("started") {
            return Ok(info);
        }
        self.wait(&info.id, &["started"], "start", deadline(started, timeout), timeout).await
    }

    /// Finds a sandbox by id or name.
    pub async fn get(&self, id_or_name: &str) -> Result<SandboxInfo> {
        if id_or_name.is_empty() {
            return Err(Error::InvalidInput("sandbox_id_or_name is required".into()));
        }
        self.api.get_json(&format!("/sandbox/{}", encode(id_or_name))).await
    }

    /// Starts a stopped sandbox and waits until it runs; `timeout` is 60
    /// seconds if `None`, no limit if zero.
    pub async fn start(&self, id: &str, timeout: Option<Duration>) -> Result<SandboxInfo> {
        let timeout = timeout.unwrap_or(Duration::from_secs(60));
        let started = Instant::now();
        let path = format!("/sandbox/{}/start", encode(id));
        bounded(timeout, self.api.send_raw("POST", &path, None)).await?;
        self.wait(id, &["started"], "start", deadline(started, timeout), timeout).await
    }

    /// Stops a sandbox (with `SIGKILL` if `force`) and waits until it has
    /// stopped; `timeout` is 60 seconds if `None`, no limit if zero.
    pub async fn stop(&self, id: &str, force: bool, timeout: Option<Duration>) -> Result<()> {
        let timeout = timeout.unwrap_or(Duration::from_secs(60));
        let started = Instant::now();
        let path = format!("/sandbox/{}/stop?force={force}", encode(id));
        bounded(timeout, self.api.send_raw("POST", &path, None)).await?;
        let deadline = deadline(started, timeout);
        self.wait(id, &["stopped", "destroyed"], "stop", deadline, timeout).await.map(drop)
    }

    /// Deletes a sandbox.
    pub async fn delete(&self, id: &str) -> Result<()> {
        let path = format!("/sandbox/{}", encode(id));
        self.api.send_raw("DELETE", &path, None).await.map(drop)
    }

    /// Finds a snapshot by name (or id), like `snapshot.get` of the Python
    /// SDK; `None` if there is no such snapshot. Other API errors get the
    /// message prefix of the Python SDK, `Failed to get snapshot: `.
    pub async fn get_snapshot(&self, name: &str) -> Result<Option<SnapshotInfo>> {
        if name.is_empty() {
            return Err(Error::InvalidInput("snapshot name is required".into()));
        }
        match self.api.get_json(&format!("/snapshots/{}", encode(name))).await {
            Ok(info) => Ok(Some(info)),
            Err(Error::Provider { status: Some(404), .. }) => Ok(None),
            Err(error) => Err(prefixed("Failed to get snapshot: ", error)),
        }
    }

    /// Builds a snapshot named `name` from the Docker image `image` and waits,
    /// without a time limit, until the build has ended, like `snapshot.create`
    /// of the Python SDK with `CreateSnapshotParams(name=name, image=image)`.
    /// A build that ends in `error` or `build_failed` is an error. API errors
    /// get the message prefix of the Python SDK, `Failed to create snapshot: `.
    pub async fn create_snapshot(&self, name: &str, image: &str) -> Result<SnapshotInfo> {
        if name.is_empty() {
            return Err(Error::InvalidInput("snapshot name is required".into()));
        }
        let mut body = Map::new();
        body.insert("name".into(), json!(name));
        body.insert("imageName".into(), json!(image));
        if let Some(target) = &self.config.target {
            body.insert("regionId".into(), json!(target));
        }
        let build = async {
            let mut info: SnapshotInfo =
                self.api.post_json("/snapshots", &Value::Object(body)).await?;
            while !SNAPSHOT_TERMINAL_STATES.contains(&info.state.as_deref().unwrap_or_default()) {
                tokio::time::sleep(self.snapshot_poll_interval).await;
                let path = format!("/snapshots/{}", encode(&info.id));
                info = self.api.get_json(&path).await?;
            }
            if info.state.as_deref() != Some("active") {
                let reason = info.error_reason.as_deref().unwrap_or("None");
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: None,
                    message: format!("Failed to create snapshot {}, reason: {reason}", info.name),
                    retryable: false,
                    retry_after: None,
                });
            }
            Ok(info)
        };
        build.await.map_err(|error| prefixed("Failed to create snapshot: ", error))
    }

    /// A runner for the toolbox of a sandbox.
    pub async fn runner(&self, info: &SandboxInfo) -> Result<DaytonaRunner> {
        let base = match info.toolbox_proxy_url.as_deref().filter(|url| !url.is_empty()) {
            Some(url) => url.to_owned(),
            None => {
                #[derive(Deserialize)]
                struct Url {
                    url: String,
                }
                let path = format!("/sandbox/{}/toolbox-proxy-url", encode(&info.id));
                self.api.get_json::<Url>(&path).await?.url
            }
        };
        let mut config = self.config.http.clone();
        config.base_url = format!("{}/{}", base.trim_end_matches('/'), encode(&info.id));
        config.timeout = Duration::from_secs(30 * 60);
        config.retry = RetryPolicy::none();
        Ok(DaytonaRunner::new(info.id.clone(), authorized(&self.credential, &self.config, config)?))
    }

    /// Waits until the state of a sandbox is one of `wanted`, at most until
    /// `deadline`.
    async fn wait(
        &self,
        id: &str,
        wanted: &[&str],
        verb: &str,
        deadline: Option<Instant>,
        timeout: Duration,
    ) -> Result<SandboxInfo> {
        loop {
            let info = match self.get(id).await {
                Ok(info) => info,
                // A sandbox that no longer exists has stopped.
                Err(Error::Provider { status: Some(404), .. }) if wanted.contains(&"destroyed") => {
                    return Ok(SandboxInfo {
                        id: id.into(),
                        name: None,
                        state: Some("destroyed".into()),
                        error_reason: None,
                        toolbox_proxy_url: None,
                        user: None,
                        target: None,
                        labels: BTreeMap::new(),
                    });
                }
                Err(error) => return Err(error),
            };
            let state = info.state.as_deref().unwrap_or_default();
            if wanted.contains(&state) {
                return Ok(info);
            }
            if matches!(state, "error" | "build_failed") {
                let reason = info.error_reason.as_deref().unwrap_or("None");
                return Err(Error::Provider {
                    provider: PROVIDER.into(),
                    status: None,
                    message: format!(
                        "Sandbox {id} failed to {verb} with state: {state}, error reason: {reason}"
                    ),
                    retryable: false,
                    retry_after: None,
                });
            }
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Err(Error::Timeout(timeout));
            }
            tokio::time::sleep(self.check_interval).await;
        }
    }
}

/// A client for `http` with the credentials and headers of `config`.
fn authorized(
    credential: &SecretString,
    config: &DaytonaConfig,
    http: HttpConfig,
) -> Result<HttpClient> {
    let mut client = HttpClient::new(PROVIDER, http)?
        .with_secret("authorization", "Bearer ", credential)?
        .with_header("x-daytona-source", "langchain-rust")?
        .with_header("x-daytona-sdk-version", SDK_VERSION)?;
    let uses_key = config.api_key.as_ref().is_some_and(|key| !key.expose().trim().is_empty());
    if let (false, Some(organization)) = (uses_key, &config.organization_id) {
        client = client.with_header("x-daytona-organization-id", organization)?;
    }
    Ok(client)
}

/// `error` with `prefix` before its message if it is a provider error, like
/// `intercept_errors(message_prefix=...)` of the Python SDK, which also takes
/// the message of a JSON error body from its `message` field.
fn prefixed(prefix: &str, error: Error) -> Error {
    match error {
        Error::Provider { provider, status, message, retryable, retry_after } => {
            let message = serde_json::from_str::<Value>(&message)
                .ok()
                .and_then(|body| body.get("message").and_then(Value::as_str).map(str::to_owned))
                .unwrap_or(message);
            Error::Provider {
                provider,
                status,
                message: format!("{prefix}{message}"),
                retryable,
                retry_after,
            }
        }
        other => other,
    }
}

/// Runs `request` for at most `timeout`; zero means no limit.
async fn bounded<T>(timeout: Duration, request: impl Future<Output = Result<T>>) -> Result<T> {
    if timeout.is_zero() {
        return request.await;
    }
    tokio::time::timeout(timeout, request).await.unwrap_or(Err(Error::Timeout(timeout)))
}

/// The end of `timeout` from `started`; `None` (no limit) if it is zero.
fn deadline(started: Instant, timeout: Duration) -> Option<Instant> {
    (!timeout.is_zero()).then(|| started + timeout)
}
