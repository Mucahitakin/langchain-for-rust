//! Creating and attaching to sandboxes the way `E2BProvider` of Python does.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result, SecretString};

use crate::client::{CreateSandbox, E2B, E2BConfig, PROVIDER};
use crate::sandbox::E2BSandbox;

/// Default time to live of sandboxes and time limit of commands.
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Looks up settings such as `E2B_API_KEY` for [`E2BProvider`].
pub type EnvResolver = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Reads an environment variable, preferring `DEEPAGENTS_CODE_<name>`;
/// empty values count as unset.
fn resolve_env(name: &str) -> Option<String> {
    if !name.starts_with("DEEPAGENTS_CODE_")
        && let Ok(value) = std::env::var(format!("DEEPAGENTS_CODE_{name}"))
    {
        return Some(value).filter(|value| !value.is_empty());
    }
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// Arguments of [`E2BProvider::get_or_create`].
#[derive(Debug, Clone, Default)]
pub struct GetOrCreate {
    /// Existing sandbox to connect to, or `None` to create one.
    pub sandbox_id: Option<String>,
    /// Time to live of the sandbox; `E2B_SANDBOX_TIMEOUT` seconds or 30
    /// minutes if `None`.
    pub timeout: Option<Duration>,
    /// Template of a new sandbox; `E2B_TEMPLATE` or E2B's default if `None`.
    pub template: Option<String>,
    /// Directory commands run in; [`DEFAULT_WORKDIR`](crate::DEFAULT_WORKDIR)
    /// if `None`.
    pub workdir: Option<String>,
    /// Time limit of commands that name none; 30 minutes if `None`, no limit
    /// if zero.
    pub command_timeout: Option<Duration>,
}

/// Creates, connects to and kills sandboxes, reading credentials only when
/// needed, like `E2BProvider` of Python's `langchain-e2b`.
#[derive(Clone)]
pub struct E2BProvider {
    resolve_env: EnvResolver,
    config: Option<E2BConfig>,
}

impl fmt::Debug for E2BProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("E2BProvider").finish_non_exhaustive()
    }
}

impl Default for E2BProvider {
    fn default() -> Self {
        Self::new()
    }
}

/// The error for a sandbox that does not exist.
fn not_found(sandbox_id: &str, error: Error) -> Error {
    match error {
        Error::Provider { status: Some(404), .. } => Error::Provider {
            provider: PROVIDER.into(),
            status: Some(404),
            message: format!("sandbox not found: {sandbox_id}"),
            retryable: false,
            retry_after: None,
        },
        error => error,
    }
}

impl E2BProvider {
    /// A provider that reads `E2B_API_KEY` and `E2B_API_URL` (or their
    /// `DEEPAGENTS_CODE_` variants) when it needs them, and `E2B_DOMAIN` and
    /// `E2B_SANDBOX_URL` as the E2B SDK does.
    pub fn new() -> Self {
        Self { resolve_env: Arc::new(resolve_env), config: None }
    }

    /// A provider with fixed credentials and endpoints.
    pub fn with_config(config: E2BConfig) -> Self {
        Self { resolve_env: Arc::new(resolve_env), config: Some(config) }
    }

    /// Replaces how settings are read.
    #[must_use]
    pub fn with_env_resolver(mut self, resolve: EnvResolver) -> Self {
        self.resolve_env = resolve;
        self
    }

    fn client(&self) -> Result<E2B> {
        if let Some(config) = &self.config {
            return E2B::new(config.clone());
        }
        let key = (self.resolve_env)("E2B_API_KEY").ok_or_else(|| {
            Error::Config(
                "No E2B API key found. Set E2B_API_KEY or DEEPAGENTS_CODE_E2B_API_KEY.".into(),
            )
        })?;
        let mut config = E2BConfig::new(SecretString::new(key));
        config.api_url = (self.resolve_env)("E2B_API_URL");
        let var = |name: &str| std::env::var(name).ok().filter(|value| !value.is_empty());
        if let Some(domain) = var("E2B_DOMAIN") {
            config.domain = domain;
        }
        config.sandbox_url = var("E2B_SANDBOX_URL");
        E2B::new(config)
    }

    fn sandbox_timeout(&self, timeout: Option<Duration>) -> Result<Duration> {
        if let Some(timeout) = timeout {
            if timeout.is_zero() {
                return Err(Error::InvalidInput("timeout must be positive".into()));
            }
            return Ok(timeout);
        }
        let Some(text) = (self.resolve_env)("E2B_SANDBOX_TIMEOUT") else {
            return Ok(DEFAULT_TIMEOUT);
        };
        let seconds: i64 = text.trim().parse().map_err(|_| {
            Error::InvalidInput("timeout must be an integer number of seconds".into())
        })?;
        u64::try_from(seconds)
            .ok()
            .filter(|seconds| *seconds > 0)
            .map(Duration::from_secs)
            .ok_or_else(|| Error::InvalidInput("timeout must be positive".into()))
    }

    /// Connects to `sandbox_id`, or creates a sandbox, and returns its
    /// backend.
    pub async fn get_or_create(&self, args: GetOrCreate) -> Result<E2BSandbox> {
        let client = self.client()?;
        let timeout = self.sandbox_timeout(args.timeout)?;
        let info = match &args.sandbox_id {
            Some(id) => client.connect(id, timeout).await.map_err(|e| not_found(id, e))?,
            None => {
                let template = args.template.clone().or_else(|| (self.resolve_env)("E2B_TEMPLATE"));
                let params =
                    CreateSandbox { template, timeout: Some(timeout), ..Default::default() };
                client.create(&params).await?
            }
        };
        let mut runner =
            client.runner(&info)?.with_timeout(args.command_timeout.unwrap_or(DEFAULT_TIMEOUT));
        if let Some(workdir) = args.workdir {
            runner = runner.with_workdir(workdir);
        }
        runner.into_backend()
    }

    /// Kills a sandbox.
    pub async fn delete(&self, sandbox_id: &str) -> Result<()> {
        self.client()?.kill(sandbox_id).await.map_err(|e| not_found(sandbox_id, e))
    }
}
