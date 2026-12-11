//! Sandbox lifecycle, like `_OpenShellProvider` of Python's Deep Agents Code
//! (`deepagents_code.integrations.sandbox_factory`).

use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use langchain_core::{Error, Result};

use crate::DEFAULT_WORKSPACE;
use crate::client::{OpenShellClient, PROVIDER, SandboxRef, is_not_found};
use crate::sandbox::{OpenShellRunner, OpenShellSandbox};

/// Reads one environment variable by its exact name.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// `resolve_env_var` of Deep Agents Code: a `DEEPAGENTS_CODE_` prefixed
/// variable wins when set; empty values count as unset.
fn resolve(env: &dyn Fn(&str) -> Option<String>, name: &str) -> Option<String> {
    match env(&format!("DEEPAGENTS_CODE_{name}")) {
        Some(value) => Some(value),
        None => env(name),
    }
    .filter(|v| !v.is_empty())
}

fn provider_error(status: Option<u16>, message: String) -> Error {
    Error::Provider {
        provider: PROVIDER.into(),
        status,
        message,
        retryable: false,
        retry_after: None,
    }
}

/// Creates, attaches to and deletes sandboxes of one gateway workspace.
#[derive(Clone)]
pub struct OpenShellProvider {
    client: OpenShellClient,
    workspace: String,
    poll_interval: Duration,
    /// Sandbox name by id: the gateway deletes by name, callers by id.
    names: Arc<Mutex<HashMap<String, String>>>,
}

impl fmt::Debug for OpenShellProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenShellProvider")
            .field("workspace", &self.workspace)
            .finish_non_exhaustive()
    }
}

impl OpenShellProvider {
    /// Connects to the active gateway (`OPENSHELL_GATEWAY` picks another)
    /// and uses the workspace `OPENSHELL_WORKSPACE`, else `default`.
    pub fn new() -> Result<Self> {
        Self::with_env(Arc::new(|name: &str| std::env::var(name).ok()))
    }

    /// Like [`new`](Self::new), reading the two variables through `env`.
    pub fn with_env(env: EnvLookup) -> Result<Self> {
        let gateway = resolve(&*env, "OPENSHELL_GATEWAY");
        let client =
            OpenShellClient::from_active_cluster(gateway.as_deref(), Duration::from_secs(30))
                .map_err(|error| {
                    tracing::debug!(%error, "connecting to the OpenShell gateway failed");
                    provider_error(
                    None,
                    "Failed to connect to the active OpenShell gateway. Run `openshell gateway \
                     select` or set OPENSHELL_GATEWAY."
                        .into(),
                )
                })?;
        let workspace =
            resolve(&*env, "OPENSHELL_WORKSPACE").unwrap_or_else(|| DEFAULT_WORKSPACE.into());
        Ok(Self::with_client(client, &workspace))
    }

    /// Uses `client` and `workspace`.
    pub fn with_client(client: OpenShellClient, workspace: &str) -> Self {
        Self {
            client,
            workspace: workspace.to_owned(),
            poll_interval: Duration::from_secs(1),
            names: Arc::default(),
        }
    }

    /// Sets how often a starting sandbox is checked; every second by default.
    #[must_use]
    pub fn with_poll_interval(mut self, interval: Duration) -> Self {
        self.poll_interval = interval;
        self
    }

    /// The workspace.
    pub fn workspace(&self) -> &str {
        &self.workspace
    }

    fn names(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.names.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Attaches to the sandbox named `sandbox_id`, or creates one and waits
    /// up to `timeout` (180 seconds in Python) for it to be ready; one that
    /// does not get ready is deleted.
    pub async fn get_or_create(
        &self,
        sandbox_id: Option<&str>,
        timeout: Duration,
    ) -> Result<OpenShellSandbox> {
        let sandbox = match sandbox_id.filter(|id| !id.is_empty()) {
            Some(name) => self.attach(name).await?,
            None => self.create(timeout).await?,
        };
        self.names().insert(sandbox.id.clone(), sandbox.name.clone());
        OpenShellRunner::new(self.client.clone(), sandbox).into_backend()
    }

    async fn attach(&self, name: &str) -> Result<SandboxRef> {
        self.client.get(name, &self.workspace).await.map_err(|error| {
            if is_not_found(&error) {
                provider_error(Some(404), format!("sandbox not found: {name}"))
            } else {
                error
            }
        })
    }

    async fn create(&self, timeout: Duration) -> Result<SandboxRef> {
        let sandbox = self.client.create(&self.workspace, None).await?;
        let name = sandbox.name.clone();
        if let Err(error) =
            self.client.wait_ready(&name, &self.workspace, timeout, self.poll_interval).await
        {
            tracing::debug!(%error, "OpenShell sandbox {name} did not get ready");
            if let Err(error) = self.client.delete(&name, &self.workspace, true).await {
                tracing::warn!(%error, "Could not delete OpenShell sandbox {name}");
            }
            let seconds = timeout.as_secs_f64();
            let seconds =
                if seconds.fract() == 0.0 { format!("{seconds:.0}") } else { seconds.to_string() };
            return Err(provider_error(
                None,
                format!("OpenShell sandbox {name} did not become ready within {seconds} seconds."),
            ));
        }
        Ok(sandbox)
    }

    /// Deletes a sandbox by id, or by name if it was not created here. A
    /// sandbox that is already gone counts as deleted.
    pub async fn delete(&self, sandbox_id: &str) -> Result<()> {
        let name = self.names().remove(sandbox_id).unwrap_or_else(|| sandbox_id.to_owned());
        self.client.delete(&name, &self.workspace, true).await.map(drop)
    }
}
