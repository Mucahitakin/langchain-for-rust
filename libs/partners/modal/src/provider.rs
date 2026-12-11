//! Sandbox lifecycle, like `_ModalProvider` of Python's Deep Agents Code
//! (`deepagents_code.integrations.sandbox_factory`).

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result};

use crate::client::ModalClient;
use crate::config::{EnvLookup, ModalConfig};
use crate::error::{ModalError, PROVIDER};
use crate::sandbox::{CreateOptions, ModalBackend, ModalRunner, ModalSandbox};

/// Name of the app sandboxes belong to.
pub const APP_NAME: &str = "deepagents-sandbox";

/// Working directory of new sandboxes.
pub const WORKDIR: &str = "/workspace";

fn runtime_error(message: String) -> Error {
    Error::Provider {
        provider: PROVIDER.into(),
        status: None,
        message,
        retryable: false,
        retry_after: None,
    }
}

/// `resolve_env_var` of Deep Agents Code: the `DEEPAGENTS_CODE_` prefixed
/// variable wins when it is set; empty values count as unset.
fn resolve_env_var(
    env: &(dyn Fn(&str) -> Option<String> + Send + Sync),
    name: &str,
) -> Option<String> {
    if let Some(value) = env(&format!("DEEPAGENTS_CODE_{name}")) {
        return Some(value).filter(|v| !v.is_empty());
    }
    env(name).filter(|v| !v.is_empty())
}

/// Creates, attaches to and terminates Modal sandboxes.
#[derive(Clone)]
pub struct ModalProvider {
    client: ModalClient,
    app_id: String,
    poll_interval: Duration,
}

impl fmt::Debug for ModalProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModalProvider").field("app_id", &self.app_id).finish_non_exhaustive()
    }
}

impl ModalProvider {
    /// Resolves credentials from the process environment and looks up (or
    /// creates) the `deepagents-sandbox` app.
    pub async fn new() -> Result<Self> {
        let env: EnvLookup = Arc::new(|name: &str| std::env::var(name).ok());
        Self::with_env(env.clone(), env).await
    }

    /// `workspace_env` gives `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` of
    /// the workspace (or their `DEEPAGENTS_CODE_` forms); both or neither
    /// must be set. With neither, the client is configured from
    /// `server_env` and `~/.modal.toml`, like `Client.from_env`.
    pub async fn with_env(workspace_env: EnvLookup, server_env: EnvLookup) -> Result<Self> {
        let token_id = resolve_env_var(&*workspace_env, "MODAL_TOKEN_ID");
        let token_secret = resolve_env_var(&*workspace_env, "MODAL_TOKEN_SECRET");
        let config = ModalConfig::from_env(server_env)?;
        let client = match (&token_id, &token_secret) {
            (Some(id), Some(secret)) => {
                ModalClient::from_credentials(config, id, secret).map_err(|error| {
                    tracing::debug!(%error, "Modal client creation failed");
                    Error::Config(
                    "Failed to authenticate with Modal using MODAL_TOKEN_ID / MODAL_TOKEN_SECRET \
                     (or the DEEPAGENTS_CODE_-prefixed equivalents). Verify your credentials are \
                     valid."
                        .into(),
                )
                })?
            }
            (Some(_), None) | (None, Some(_)) => {
                let missing =
                    if token_id.is_some() { "MODAL_TOKEN_SECRET" } else { "MODAL_TOKEN_ID" };
                return Err(Error::Config(format!(
                    "The workspace Modal configuration is incomplete: {missing} is not set. Set \
                     MODAL_TOKEN_ID and MODAL_TOKEN_SECRET together, or unset both to fall back \
                     to default Modal authentication."
                )));
            }
            (None, None) => ModalClient::from_env(config)?,
        };
        Self::with_client(client).await
    }

    /// Uses `client` for everything; looks up (or creates) the app.
    pub async fn with_client(client: ModalClient) -> Result<Self> {
        let app_id = client.lookup_app(APP_NAME, None, true).await?;
        Ok(Self { client, app_id, poll_interval: Duration::from_secs(2) })
    }

    /// Waits `interval` between readiness checks instead of 2 seconds.
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// The client.
    pub fn client(&self) -> &ModalClient {
        &self.client
    }

    /// Id of the `deepagents-sandbox` app.
    pub fn app_id(&self) -> &str {
        &self.app_id
    }

    /// Attaches to `sandbox_id`, or creates a sandbox in `/workspace` and
    /// checks every 2 seconds, `timeout / 2s` times (`timeout` is 180
    /// seconds in Python), that `echo ready` succeeds in it. A sandbox that
    /// does not start is terminated.
    ///
    /// Python passes `app=` to `Sandbox.from_id`, which the `modal` 1.5.5
    /// signature does not accept; attaching works here.
    pub async fn get_or_create(
        &self,
        sandbox_id: Option<&str>,
        timeout: Duration,
    ) -> Result<ModalBackend> {
        if let Some(id) = sandbox_id.filter(|id| !id.is_empty()) {
            let sandbox = ModalSandbox::from_id(&self.client, id).await?;
            return ModalRunner::new(sandbox).into_backend();
        }
        let options = CreateOptions { workdir: Some(WORKDIR.into()), ..CreateOptions::default() };
        let sandbox = ModalSandbox::create(&self.client, &self.app_id, options).await?;
        let mut last_error: Option<ModalError> = None;
        for _ in 0..timeout.as_secs() / 2 {
            if sandbox.poll().await?.is_some() {
                return Err(runtime_error(
                    "Modal sandbox terminated unexpectedly during startup".into(),
                ));
            }
            let ready = async {
                let mut process = sandbox.exec(&["echo", "ready"], Some(5)).await?;
                process.wait().await
            }
            .await;
            match ready {
                Ok(0) => return ModalRunner::new(sandbox).into_backend(),
                Ok(_) => {}
                Err(error) => last_error = Some(error),
            }
            tokio::time::sleep(self.poll_interval).await;
        }
        sandbox.terminate().await?;
        let detail = last_error.map(|e| format!(" Last error: {}", e.message)).unwrap_or_default();
        Err(runtime_error(format!(
            "Modal sandbox failed to start within {} seconds.{detail}",
            timeout.as_secs()
        )))
    }

    /// Terminates a sandbox by id.
    pub async fn delete(&self, sandbox_id: &str) -> Result<()> {
        let sandbox = ModalSandbox::from_id(&self.client, sandbox_id).await?;
        sandbox.terminate().await?;
        Ok(())
    }
}
