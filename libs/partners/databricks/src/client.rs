//! The sandbox API of a Databricks workspace, as `WorkspaceClient.sandbox` of
//! the Python `databricks-sdk` calls it.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, TokenCache, TokenSource};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) const PROVIDER: &str = "databricks";

/// How requests prove who sends them.
#[derive(Clone)]
#[non_exhaustive]
pub enum DatabricksAuth {
    /// A personal access token, sent as a bearer token (`DATABRICKS_TOKEN`).
    Token(SecretString),
    /// OAuth machine-to-machine: a service principal's client id and secret
    /// (`DATABRICKS_CLIENT_ID`, `DATABRICKS_CLIENT_SECRET`), exchanged at the
    /// workspace's `/oidc/v1/token` endpoint for short-lived tokens.
    OAuthM2m {
        /// Client id of the service principal.
        client_id: String,
        /// Its secret.
        client_secret: SecretString,
    },
}

impl fmt::Debug for DatabricksAuth {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Token(_) => f.write_str("Token([REDACTED])"),
            Self::OAuthM2m { client_id, .. } => {
                f.debug_struct("OAuthM2m").field("client_id", client_id).finish_non_exhaustive()
            }
        }
    }
}

/// Where and how to reach a workspace.
#[derive(Debug, Clone)]
pub struct DatabricksConfig {
    /// Credentials.
    pub auth: DatabricksAuth,
    /// Sent as `X-Databricks-Workspace-Id` when set, as the SDK does with
    /// `Config.workspace_id`.
    pub workspace_id: Option<String>,
    /// Endpoint (the workspace URL) and limits. Commands run synchronously,
    /// so the timeout must cover the longest command.
    pub http: HttpConfig,
}

impl DatabricksConfig {
    /// Uses `host` (with or without `https://`) and `auth`, waiting up to an
    /// hour per request and never retrying, since commands are not
    /// idempotent.
    pub fn new(host: &str, auth: DatabricksAuth) -> Self {
        let host = host.trim().trim_end_matches('/');
        let url = if host.contains("://") { host.to_owned() } else { format!("https://{host}") };
        let mut http = HttpConfig::new(url);
        http.timeout = Duration::from_secs(60 * 60);
        http.retry = RetryPolicy::none();
        Self { auth, workspace_id: None, http }
    }

    /// Reads `DATABRICKS_HOST`, then `DATABRICKS_TOKEN` or else
    /// `DATABRICKS_CLIENT_ID` with `DATABRICKS_CLIENT_SECRET`, and
    /// `DATABRICKS_WORKSPACE_ID`.
    pub fn from_env() -> Result<Self> {
        let read = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let host = read("DATABRICKS_HOST")
            .ok_or_else(|| Error::Config("DATABRICKS_HOST is not set".into()))?;
        let auth = if let Some(token) = read("DATABRICKS_TOKEN") {
            DatabricksAuth::Token(SecretString::new(token))
        } else if let (Some(client_id), Some(secret)) =
            (read("DATABRICKS_CLIENT_ID"), read("DATABRICKS_CLIENT_SECRET"))
        {
            DatabricksAuth::OAuthM2m { client_id, client_secret: SecretString::new(secret) }
        } else {
            return Err(Error::Config(
                "no Databricks credentials: set DATABRICKS_TOKEN, or DATABRICKS_CLIENT_ID and \
                 DATABRICKS_CLIENT_SECRET"
                    .into(),
            ));
        };
        let mut config = Self::new(&host, auth);
        config.workspace_id = read("DATABRICKS_WORKSPACE_ID");
        Ok(config)
    }
}

/// Lifecycle state of a sandbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub enum SandboxState {
    /// Being provisioned.
    #[serde(rename = "SANDBOX_STATE_PENDING")]
    Pending,
    /// Ready for commands.
    #[serde(rename = "SANDBOX_STATE_RUNNING")]
    Running,
    /// Stopped.
    #[serde(rename = "SANDBOX_STATE_STOPPED")]
    Stopped,
    /// Stopping.
    #[serde(rename = "SANDBOX_STATE_STOPPING")]
    Stopping,
}

impl fmt::Display for SandboxState {
    /// As Python prints the enum member, such as
    /// `SandboxState.SANDBOX_STATE_RUNNING`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Pending => "SANDBOX_STATE_PENDING",
            Self::Running => "SANDBOX_STATE_RUNNING",
            Self::Stopped => "SANDBOX_STATE_STOPPED",
            Self::Stopping => "SANDBOX_STATE_STOPPING",
        };
        write!(f, "SandboxState.{name}")
    }
}

/// Observed state of a sandbox.
#[derive(Debug, Clone, Default, Deserialize)]
#[non_exhaustive]
pub struct SandboxStatus {
    /// Lifecycle state.
    #[serde(default)]
    pub state: Option<SandboxState>,
}

/// A sandbox as the API describes it.
#[derive(Debug, Clone, Default, Deserialize)]
#[non_exhaustive]
pub struct Sandbox {
    /// Resource name, `sandboxes/{sandbox_id}`.
    #[serde(default)]
    pub name: Option<String>,
    /// Observed state.
    #[serde(default)]
    pub status: Option<SandboxStatus>,
    /// Everything else the API sent.
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl Sandbox {
    /// The lifecycle state, if reported.
    pub fn state(&self) -> Option<SandboxState> {
        self.status.as_ref().and_then(|status| status.state)
    }
}

/// Terminal status of a synchronous command.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[non_exhaustive]
pub enum ExecuteCommandStatus {
    /// The process exited.
    #[serde(rename = "EXECUTE_COMMAND_STATUS_COMPLETED")]
    Completed,
    /// The process could not run.
    #[serde(rename = "EXECUTE_COMMAND_STATUS_FAILED")]
    Failed,
    /// The execution timeout passed.
    #[serde(rename = "EXECUTE_COMMAND_STATUS_TIMED_OUT")]
    TimedOut,
}

impl fmt::Display for ExecuteCommandStatus {
    /// As Python prints the enum member.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Completed => "EXECUTE_COMMAND_STATUS_COMPLETED",
            Self::Failed => "EXECUTE_COMMAND_STATUS_FAILED",
            Self::TimedOut => "EXECUTE_COMMAND_STATUS_TIMED_OUT",
        };
        write!(f, "ExecuteCommandStatus.{name}")
    }
}

/// Result of `exec-sync`: captured output (first 512 KiB of each stream),
/// exit code and status.
#[derive(Debug, Clone, Default, Deserialize)]
#[non_exhaustive]
pub struct ExecuteCommandSyncResponse {
    /// Id of the execution.
    #[serde(default)]
    pub command_id: Option<String>,
    /// Exit code; unset when a signal ended the process or it never started.
    #[serde(default)]
    pub exit_code: Option<i32>,
    /// Terminal status.
    #[serde(default)]
    pub status: Option<ExecuteCommandStatus>,
    /// Standard error.
    #[serde(default)]
    pub stderr: Option<String>,
    /// Standard output.
    #[serde(default)]
    pub stdout: Option<String>,
    /// Whether a stream exceeded its capture cap.
    #[serde(default)]
    pub truncated: Option<bool>,
}

/// A protobuf `Duration` in its JSON form, such as `900s` or `1.500s`.
pub(crate) fn duration_json(duration: Duration) -> String {
    let nanos = duration.subsec_nanos();
    let secs = duration.as_secs();
    if nanos == 0 {
        format!("{secs}s")
    } else if nanos.is_multiple_of(1_000_000) {
        format!("{secs}.{:03}s", nanos / 1_000_000)
    } else if nanos.is_multiple_of(1_000) {
        format!("{secs}.{:06}s", nanos / 1_000)
    } else {
        format!("{secs}.{nanos:09}s")
    }
}

/// Exchanges client credentials for workspace tokens.
struct M2mTokens {
    http: HttpClient,
    cache: TokenCache,
}

#[derive(Deserialize)]
struct TokenResponse {
    access_token: String,
    #[serde(default)]
    expires_in: Option<u64>,
}

#[async_trait]
impl TokenSource for M2mTokens {
    async fn token(&self) -> Result<SecretString> {
        self.cache
            .get_or_fetch(|| async {
                let response: TokenResponse = self
                    .http
                    .post_form(
                        "/oidc/v1/token",
                        &[("grant_type", "client_credentials"), ("scope", "all-apis")],
                    )
                    .await?;
                let lifetime = Duration::from_secs(response.expires_in.unwrap_or(3600));
                Ok((SecretString::new(response.access_token), lifetime))
            })
            .await
    }
}

/// A client of the sandbox API of one workspace. Cloning is cheap.
#[derive(Clone)]
pub struct WorkspaceClient {
    pub(crate) http: HttpClient,
}

impl fmt::Debug for WorkspaceClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkspaceClient").finish_non_exhaustive()
    }
}

impl WorkspaceClient {
    /// Connects with `config`.
    pub fn new(config: DatabricksConfig) -> Result<Self> {
        let mut http = HttpClient::new(PROVIDER, config.http.clone())?
            .with_header("accept", "application/json")?;
        if let Some(id) = &config.workspace_id {
            http = http.with_header("x-databricks-workspace-id", id)?;
        }
        let http = match config.auth {
            DatabricksAuth::Token(token) => {
                if token.expose().trim().is_empty() {
                    return Err(Error::Config("the Databricks token is empty".into()));
                }
                http.with_secret("authorization", "Bearer ", &token)?
            }
            DatabricksAuth::OAuthM2m { client_id, client_secret } => {
                let basic = base64::engine::general_purpose::STANDARD
                    .encode(format!("{client_id}:{}", client_secret.expose()));
                let token_http = HttpClient::new(PROVIDER, config.http)?
                    .with_secret("authorization", "Basic ", &SecretString::new(basic))?
                    .with_redacted(&client_secret);
                let source =
                    M2mTokens { http: token_http, cache: TokenCache::new(Duration::from_secs(40)) };
                http.with_token_source("authorization", "Bearer ", Arc::new(source))
            }
        };
        Ok(Self { http })
    }

    /// Connects with [`DatabricksConfig::from_env`].
    pub fn from_env() -> Result<Self> {
        Self::new(DatabricksConfig::from_env()?)
    }

    /// Finds a sandbox by resource name (`sandboxes/{id}`).
    pub async fn get_sandbox(&self, name: &str) -> Result<Sandbox> {
        self.http.get_json(&format!("/api/2.0/{name}")).await
    }

    /// Creates a sandbox with the id `sandbox_id`; `body` is the `Sandbox`
    /// message to send, `{}` for the defaults.
    pub async fn create_sandbox(&self, body: &Value, sandbox_id: &str) -> Result<Sandbox> {
        let path = format!("/api/2.0/sandboxes?sandbox_id={}", crate::util::encode(sandbox_id));
        self.http.post_json(&path, body).await
    }

    /// Starts a stopped sandbox.
    pub async fn start_sandbox(&self, name: &str) -> Result<Sandbox> {
        self.http.post_json(&format!("/api/2.0/{name}/start"), &json!({})).await
    }

    /// Stops a sandbox.
    pub async fn stop_sandbox(&self, name: &str) -> Result<Sandbox> {
        self.http.post_json(&format!("/api/2.0/{name}/stop"), &json!({})).await
    }

    /// Deletes a sandbox.
    pub async fn delete_sandbox(&self, name: &str) -> Result<()> {
        self.http.send_raw("DELETE", &format!("/api/2.0/{name}"), None).await.map(drop)
    }

    /// Runs `cmd` with `args` (no shell) and waits for it.
    pub async fn execute_command_sync(
        &self,
        name: &str,
        cmd: &str,
        args: &[String],
        envs: Option<&BTreeMap<String, String>>,
        execution_timeout: Option<Duration>,
    ) -> Result<ExecuteCommandSyncResponse> {
        let mut body = serde_json::Map::new();
        body.insert("args".into(), json!(args));
        body.insert("cmd".into(), json!(cmd));
        if let Some(envs) = envs {
            body.insert("envs".into(), json!(envs));
        }
        if let Some(timeout) = execution_timeout {
            body.insert("execution_timeout".into(), json!(duration_json(timeout)));
        }
        self.http
            .post_json(&format!("/api/2.0/sandbox-exec/{name}/exec-sync"), &Value::Object(body))
            .await
    }
}

/// Whether an error is the API's `NOT_FOUND`.
pub(crate) fn is_not_found(error: &Error) -> bool {
    matches!(error, Error::Provider { status: Some(404), .. })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn durations_print_like_protobuf() {
        assert_eq!(duration_json(Duration::from_secs(900)), "900s");
        assert_eq!(duration_json(Duration::from_millis(1500)), "1.500s");
        assert_eq!(SandboxState::Running.to_string(), "SandboxState.SANDBOX_STATE_RUNNING");
    }
}
