//! Sandbox lifecycle, like `DatabricksSandboxSession` of Python's
//! `databricks-langchain`.

use std::time::{Duration, Instant};

use langchain_core::{Error, Result};
use serde_json::json;

use crate::client::{
    PROVIDER, Sandbox, SandboxState, WorkspaceClient, duration_json, is_not_found,
};
use crate::sandbox::{DatabricksRunner, DatabricksSandbox};
use crate::tool::DatabricksSandboxTool;
use crate::util::hex_id;

/// Options of [`DatabricksSandboxSession`], with Python's defaults.
#[derive(Debug, Clone)]
pub struct SessionOptions {
    /// Sandbox to reuse or create; `lc-` and 12 random hex digits by default.
    pub sandbox_id: Option<String>,
    /// Idle time after which a new sandbox stops itself; 900 seconds.
    pub inactivity_timeout: Duration,
    /// Time limit of each command of the tool; none by default.
    pub command_timeout: Option<Duration>,
    /// Whether to create the sandbox when it does not exist; true.
    pub create_if_missing: bool,
    /// Whether [`close`](DatabricksSandboxSession::close) deletes the
    /// sandbox; by default only one this session created.
    pub delete_on_exit: Option<bool>,
    /// How long to wait for the sandbox to run; 180 seconds.
    pub ready_timeout: Duration,
    /// How often to check its state; every 3 seconds.
    pub poll_interval: Duration,
}

impl Default for SessionOptions {
    fn default() -> Self {
        Self {
            sandbox_id: None,
            inactivity_timeout: Duration::from_secs(900),
            command_timeout: None,
            create_if_missing: true,
            delete_on_exit: None,
            ready_timeout: Duration::from_secs(180),
            poll_interval: Duration::from_secs(3),
        }
    }
}

/// Creates or reuses a sandbox, waits until it runs, and deletes it on
/// [`close`](Self::close) when it owns it. Agents only get the tool or the
/// backend, so the lifecycle stays with the application.
#[derive(Debug)]
pub struct DatabricksSandboxSession {
    client: WorkspaceClient,
    sandbox_id: String,
    name: String,
    options: SessionOptions,
    created: bool,
}

impl DatabricksSandboxSession {
    /// A session with `options`; nothing is sent until [`start`](Self::start).
    pub fn new(client: WorkspaceClient, options: SessionOptions) -> Self {
        let sandbox_id = options.sandbox_id.clone().unwrap_or_else(|| format!("lc-{}", hex_id(12)));
        let name = format!("sandboxes/{sandbox_id}");
        Self { client, sandbox_id, name, options, created: false }
    }

    /// Resource name of the sandbox, `sandboxes/{id}`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Creates or reuses the sandbox, waits until it runs, and returns the
    /// tool of Python's `start()`.
    pub async fn start(&mut self) -> Result<DatabricksSandboxTool> {
        self.bring_up().await?;
        DatabricksSandboxTool::new(
            self.client.clone(),
            self.name.clone(),
            self.options.command_timeout,
        )
    }

    /// Like [`start`](Self::start), but returns a Deep Agents backend.
    pub async fn start_backend(&mut self) -> Result<DatabricksSandbox> {
        self.bring_up().await?;
        DatabricksRunner::new(self.client.clone(), self.name.clone()).into_backend()
    }

    async fn bring_up(&mut self) -> Result<()> {
        let sandbox = match self.client.get_sandbox(&self.name).await {
            Ok(sandbox) => sandbox,
            Err(error) if is_not_found(&error) && self.options.create_if_missing => {
                let body = json!({"spec": {"compute": {
                    "inactivity_timeout": duration_json(self.options.inactivity_timeout),
                }}});
                let sandbox = self.client.create_sandbox(&body, &self.sandbox_id).await?;
                self.created = true;
                sandbox
            }
            Err(error) => return Err(error),
        };
        if let Err(error) = self.ensure_running(&sandbox).await {
            // Never leak a sandbox this session just created.
            if self.created {
                self.safe_delete().await?;
            }
            return Err(error);
        }
        Ok(())
    }

    /// Deletes the sandbox when this session owns its lifecycle.
    pub async fn close(&mut self) -> Result<()> {
        if self.options.delete_on_exit.unwrap_or(self.created) {
            self.safe_delete().await?;
        }
        Ok(())
    }

    async fn ensure_running(&self, sandbox: &Sandbox) -> Result<()> {
        let mut state = sandbox.state();
        // Starting is only valid from STOPPED; wait out a stop in progress.
        if state == Some(SandboxState::Stopping) {
            self.wait_for_state(SandboxState::Stopped).await?;
            state = Some(SandboxState::Stopped);
        }
        if state == Some(SandboxState::Stopped) {
            self.client.start_sandbox(&self.name).await?;
        }
        self.wait_for_state(SandboxState::Running).await
    }

    async fn wait_for_state(&self, target: SandboxState) -> Result<()> {
        let deadline = Instant::now() + self.options.ready_timeout;
        while Instant::now() < deadline {
            if self.client.get_sandbox(&self.name).await?.state() == Some(target) {
                return Ok(());
            }
            tokio::time::sleep(self.options.poll_interval).await;
        }
        Err(Error::Provider {
            provider: PROVIDER.into(),
            status: None,
            message: format!(
                "sandbox {} did not reach {target} within {}s",
                self.name,
                self.options.ready_timeout.as_secs()
            ),
            retryable: false,
            retry_after: None,
        })
    }

    async fn safe_delete(&self) -> Result<()> {
        match self.client.delete_sandbox(&self.name).await {
            Err(error) if !is_not_found(&error) => Err(error),
            _ => Ok(()),
        }
    }
}
