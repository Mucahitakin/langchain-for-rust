//! Sandbox lifecycle, like `_VercelProvider` of Python's Deep Agents Code
//! (`deepagents_code.integrations.sandbox_factory`).

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpConfig;

use crate::client::{CreateSandbox, PROVIDER, SandboxInfo, Vercel, VercelCredentials};
use crate::sandbox::{VercelRunner, VercelSandbox};
use crate::{DEFAULT_BASE_URL, DEFAULT_RUNTIME};

/// Reads one environment variable by its exact name.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Statuses from which a sandbox cannot become ready.
const TERMINAL_STATUSES: [&str; 3] = ["aborted", "failed", "stopped"];

/// Lifetime of new sandboxes: 30 minutes.
pub const SANDBOX_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The credential variables, in Python's order.
const CREDENTIAL_ENV_NAMES: [&str; 3] = ["VERCEL_TOKEN", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID"];

fn provider_error(message: String) -> Error {
    Error::Provider {
        provider: PROVIDER.into(),
        status: None,
        message,
        retryable: false,
        retry_after: None,
    }
}

/// Creates, attaches to and stops sandboxes.
#[derive(Clone)]
pub struct VercelProvider {
    /// Explicit credentials of the workspace, or `None` to let the SDK
    /// resolve them from the server's environment.
    explicit: Option<VercelCredentials>,
    server_env: EnvLookup,
    config: HttpConfig,
    poll_interval: Duration,
}

impl fmt::Debug for VercelProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelProvider")
            .field("explicit", &self.explicit.is_some())
            .finish_non_exhaustive()
    }
}

/// `resolve_env_var` of Deep Agents Code: the `DEEPAGENTS_CODE_` prefixed
/// variable wins when it is set; empty values count as unset. Returns the
/// value and the name it came from.
fn resolve_env_var(env: &dyn Fn(&str) -> Option<String>, name: &str) -> (Option<String>, String) {
    let prefixed = format!("DEEPAGENTS_CODE_{name}");
    if let Some(value) = env(&prefixed) {
        return (Some(value).filter(|v| !v.is_empty()), prefixed);
    }
    (env(name).filter(|v| !v.is_empty()), name.to_owned())
}

impl VercelProvider {
    /// Resolves credentials from the process environment, like the Python
    /// provider's constructor.
    pub fn new() -> Result<Self> {
        let env: EnvLookup = Arc::new(|name: &str| std::env::var(name).ok());
        Self::with_env(env.clone(), env)
    }

    /// Resolves credentials with `workspace_env` (the variables a workspace
    /// sets, falling back to the server's) and `server_env` (the server's
    /// own). Credentials stay with the SDK when every value matches the
    /// server's; otherwise the workspace must set all three, and must not
    /// mix its own with inherited ones.
    pub fn with_env(workspace_env: EnvLookup, server_env: EnvLookup) -> Result<Self> {
        let resolved: Vec<(Option<String>, String)> = CREDENTIAL_ENV_NAMES
            .iter()
            .map(|name| resolve_env_var(&*workspace_env, name))
            .collect();
        let same_as_server = CREDENTIAL_ENV_NAMES
            .iter()
            .zip(&resolved)
            .all(|(name, (value, _))| *value == server_env(name).filter(|v| !v.is_empty()));
        let explicit = if same_as_server {
            None
        } else {
            let missing: Vec<&str> = CREDENTIAL_ENV_NAMES
                .iter()
                .zip(&resolved)
                .filter(|(_, (value, _))| value.is_none())
                .map(|(name, _)| *name)
                .collect();
            if !missing.is_empty() {
                let mut missing = missing;
                missing.sort_unstable();
                return Err(Error::Config(format!(
                    "The workspace Vercel configuration is incomplete: {} not set. Set \
                     VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID together, or unset all \
                     three to fall back to default Vercel authentication.",
                    missing.join(", ")
                )));
            }
            let inherited: Vec<&str> = CREDENTIAL_ENV_NAMES
                .iter()
                .zip(&resolved)
                .filter(|(_, (value, source))| *value == server_env(source))
                .map(|(name, _)| *name)
                .collect();
            if !inherited.is_empty() && inherited.len() != CREDENTIAL_ENV_NAMES.len() {
                return Err(Error::Config(format!(
                    "The Vercel configuration mixes workspace and server credentials: {} \
                     inherited from the server. Set VERCEL_TOKEN, VERCEL_PROJECT_ID, and \
                     VERCEL_TEAM_ID together using workspace overrides, or remove the workspace \
                     overrides to use default Vercel authentication.",
                    inherited.join(", ")
                )));
            }
            let value = |i: usize| resolved[i].0.clone().unwrap_or_default();
            Some(VercelCredentials {
                token: SecretString::new(value(0)),
                project_id: value(1),
                team_id: value(2),
            })
        };
        Ok(Self {
            explicit,
            server_env,
            config: Vercel::default_config(DEFAULT_BASE_URL),
            poll_interval: Duration::from_millis(500),
        })
    }

    /// Uses another endpoint and limits.
    #[must_use]
    pub fn with_config(mut self, config: HttpConfig) -> Self {
        self.config = config;
        self
    }

    /// Sets how often a starting sandbox is checked; every 500 ms by default.
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// The API client, with the workspace's credentials or the SDK's.
    pub fn client(&self) -> Result<Vercel> {
        let credentials = match &self.explicit {
            Some(credentials) => credentials.clone(),
            None => VercelCredentials::resolve(None, None, None, &*self.server_env)?,
        };
        Vercel::with_config(credentials, self.config.clone())
    }

    /// Attaches to `sandbox_id`, or creates a `python3.13` sandbox that lives
    /// 30 minutes, and waits up to `timeout` (180 seconds in Python) for it
    /// to run. A sandbox created here is stopped if it fails to start.
    pub async fn get_or_create(
        &self,
        sandbox_id: Option<&str>,
        timeout: Duration,
    ) -> Result<VercelSandbox> {
        let fetched = async {
            let client = self.client()?;
            let info = match sandbox_id {
                Some(id) => client.get_sandbox(id).await?,
                None => {
                    let params = CreateSandbox {
                        runtime: Some(DEFAULT_RUNTIME.into()),
                        timeout: Some(SANDBOX_TIMEOUT),
                        ..CreateSandbox::default()
                    };
                    client.create_sandbox(&params).await?
                }
            };
            Ok::<_, Error>((client, info))
        }
        .await;
        let (client, info) = fetched.map_err(|error| {
            tracing::debug!(%error, "Vercel sandbox request failed");
            let action = if sandbox_id.is_some() { "connect to existing" } else { "create" };
            provider_error(format!("Failed to {action} Vercel sandbox."))
        })?;
        let id = info.id.clone();
        if let Err(error) = self.wait_until_running(&client, info, timeout).await {
            if sandbox_id.is_none() {
                // Best effort; the startup failure is what matters.
                let _ = client.stop_sandbox(&id).await;
            }
            return Err(error);
        }
        VercelRunner::new(client, id).into_backend()
    }

    /// Stops a sandbox by id.
    pub async fn delete(&self, sandbox_id: &str) -> Result<()> {
        let stopped = async {
            let client = self.client()?;
            client.get_sandbox(sandbox_id).await?;
            client.stop_sandbox(sandbox_id).await
        }
        .await;
        stopped.map(drop).map_err(|error| {
            tracing::debug!(%error, "stopping a Vercel sandbox failed");
            provider_error("Failed to stop Vercel sandbox.".into())
        })
    }

    async fn wait_until_running(
        &self,
        client: &Vercel,
        mut info: SandboxInfo,
        timeout: Duration,
    ) -> Result<()> {
        if info.status == "running" {
            return Ok(());
        }
        if TERMINAL_STATUSES.contains(&info.status.as_str()) {
            return Err(provider_error(format!(
                "Vercel sandbox {} is in terminal state '{}'",
                info.id, info.status
            )));
        }
        // `Sandbox.wait_for_status("running", timeout=...)` of the SDK.
        let start = Instant::now();
        while start.elapsed() < timeout {
            if info.status == "running" {
                return Ok(());
            }
            tokio::time::sleep(self.poll_interval).await;
            info = client.get_sandbox(&info.id).await.map_err(|error| {
                tracing::debug!(%error, "refreshing a Vercel sandbox failed");
                provider_error("Failed while waiting for Vercel sandbox startup.".into())
            })?;
        }
        if info.status == "running" {
            return Ok(());
        }
        Err(provider_error(format!(
            "Vercel sandbox {} failed to start within {} seconds; current status is '{}'",
            info.id,
            crate::util::seconds(timeout),
            info.status
        )))
    }
}
