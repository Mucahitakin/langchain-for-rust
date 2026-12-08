//! Devbox and blueprint lifecycle through the Runloop REST API.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::sandbox::{RunloopRunner, RunloopSandbox};
use crate::util::encode;
use crate::{DEFAULT_BASE_URL, DEFAULT_BLUEPRINT_DOCKERFILE};

pub(crate) const PROVIDER: &str = "runloop";

/// Longest wait the API holds a `wait_for_status` request, in seconds.
pub(crate) const LONG_POLL_SECONDS: u64 = 25;

/// A devbox as the API describes it.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct Devbox {
    /// Id.
    pub id: String,
    /// Name.
    #[serde(default)]
    pub name: Option<String>,
    /// Status, such as `provisioning`, `running` or `shutdown`.
    #[serde(default)]
    pub status: Option<String>,
}

/// Options of a new devbox.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CreateDevbox {
    /// Name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Blueprint to boot from, by id.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blueprint_id: Option<String>,
    /// Blueprint to boot from, by name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blueprint_name: Option<String>,
    /// Environment variables.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub environment_variables: Option<BTreeMap<String, String>>,
}

#[derive(Deserialize)]
struct Blueprint {
    id: String,
    #[serde(default)]
    name: String,
    #[serde(default)]
    status: String,
}

#[derive(Deserialize)]
struct BlueprintPage {
    #[serde(default)]
    blueprints: Vec<Blueprint>,
    #[serde(default)]
    has_more: bool,
}

/// A client of the Runloop API. Cloning is cheap.
#[derive(Clone)]
pub struct Runloop {
    pub(crate) http: HttpClient,
    check_interval: Duration,
    wait_timeout: Duration,
}

impl fmt::Debug for Runloop {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runloop").finish_non_exhaustive()
    }
}

impl Runloop {
    /// Uses `api_key` with the default endpoint.
    pub fn new(api_key: SecretString) -> Result<Self> {
        let mut config = HttpConfig::new(DEFAULT_BASE_URL);
        // Commands are not idempotent; a retried request could run one twice.
        config.retry = RetryPolicy::none();
        Self::with_config(api_key, config)
    }

    /// Uses `api_key` with the endpoint and limits of `config`. Requests must
    /// be allowed to take longer than the 25 seconds of a long poll.
    pub fn with_config(api_key: SecretString, config: HttpConfig) -> Result<Self> {
        if api_key.expose().trim().is_empty() {
            return Err(Error::Config("the Runloop API key is empty".into()));
        }
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", &api_key)?;
        Ok(Self {
            http,
            check_interval: Duration::from_secs(1),
            wait_timeout: Duration::from_secs(30 * 60),
        })
    }

    /// Sets how often a building blueprint is checked; once a second by
    /// default.
    #[must_use]
    pub fn with_check_interval(mut self, interval: Duration) -> Self {
        self.check_interval = interval;
        self
    }

    /// Sets how long to wait for a devbox to run or a blueprint to build; 30
    /// minutes by default.
    #[must_use]
    pub fn with_wait_timeout(mut self, timeout: Duration) -> Self {
        self.wait_timeout = timeout;
        self
    }

    /// Creates a devbox and waits until it runs.
    pub async fn create_devbox(&self, params: &CreateDevbox) -> Result<Devbox> {
        let devbox: Devbox = self.http.post_json("/v1/devboxes", params).await?;
        self.await_running(&devbox.id).await
    }

    /// Finds a devbox.
    pub async fn get_devbox(&self, id: &str) -> Result<Devbox> {
        self.http.get_json(&format!("/v1/devboxes/{}", encode(id))).await
    }

    /// Waits until a devbox runs; fails if it ends in another state.
    pub async fn await_running(&self, id: &str) -> Result<Devbox> {
        let path = format!("/v1/devboxes/{}/wait_for_status", encode(id));
        let body = json!({
            "statuses": ["running", "failure", "shutdown"],
            "timeout_seconds": LONG_POLL_SECONDS,
        });
        let deadline = Instant::now() + self.wait_timeout;
        loop {
            match self.http.post_json::<Devbox>(&path, &body).await {
                Ok(devbox) if devbox.status.as_deref() == Some("running") => return Ok(devbox),
                Ok(devbox) if matches!(devbox.status.as_deref(), Some("failure" | "shutdown")) => {
                    return Err(provider_error(
                        None,
                        format!(
                            "Devbox entered non-running terminal state: {}",
                            devbox.status.unwrap_or_default()
                        ),
                    ));
                }
                Ok(_) | Err(Error::Provider { status: Some(408), .. }) => {}
                Err(error) => return Err(error),
            }
            if Instant::now() >= deadline {
                return Err(Error::Timeout(self.wait_timeout));
            }
        }
    }

    /// Shuts a devbox down.
    pub async fn shutdown(&self, id: &str) -> Result<()> {
        let path = format!("/v1/devboxes/{}/shutdown", encode(id));
        self.http.post_json::<serde_json::Value>(&path, &json!({})).await.map(drop)
    }

    /// A runner for a devbox.
    pub fn runner(&self, id: &str) -> RunloopRunner {
        RunloopRunner::new(id.to_owned(), self.http.clone())
    }

    /// Makes sure a blueprint named `name` has finished building, building it
    /// from `dockerfile` if there is none, like `_ensure_blueprint` of Python.
    pub async fn ensure_blueprint(&self, name: &str, dockerfile: &str) -> Result<()> {
        let mut not_ready: Option<String> = None;
        let mut after: Option<String> = None;
        loop {
            let mut path = format!("/v1/blueprints?name={}&limit=100", encode(name));
            if let Some(after) = &after {
                path.push_str(&format!("&starting_after={}", encode(after)));
            }
            let page: BlueprintPage = self
                .http
                .get_json(&path)
                .await
                .map_err(|e| provider_error(None, format!("Failed to list blueprints: {e}")))?;
            for blueprint in &page.blueprints {
                if blueprint.name != name {
                    continue;
                }
                if blueprint.status == "build_complete" {
                    return Ok(());
                }
                not_ready = Some(blueprint.status.clone());
            }
            match page.blueprints.last() {
                Some(last) if page.has_more => after = Some(last.id.clone()),
                _ => break,
            }
        }
        if let Some(status) = not_ready {
            let message = if status == "failed" {
                format!(
                    "Blueprint '{name}' exists but its last build failed. Delete it and retry, \
                     or fix the Dockerfile."
                )
            } else {
                format!(
                    "Blueprint '{name}' exists but is still building (state '{status}'). Wait \
                     for it to finish, or delete it to rebuild."
                )
            };
            return Err(provider_error(None, message));
        }
        self.build_blueprint(name, dockerfile)
            .await
            .map_err(|e| provider_error(None, format!("Failed to build blueprint '{name}': {e}")))
    }

    async fn build_blueprint(&self, name: &str, dockerfile: &str) -> Result<()> {
        let body = json!({"name": name, "dockerfile": dockerfile});
        let blueprint: Blueprint = self.http.post_json("/v1/blueprints", &body).await?;
        let path = format!("/v1/blueprints/{}", encode(&blueprint.id));
        let deadline = Instant::now() + self.wait_timeout;
        let mut status = blueprint.status;
        loop {
            match status.as_str() {
                "build_complete" => return Ok(()),
                "failed" => {
                    return Err(provider_error(None, format!("blueprint {} failed", blueprint.id)));
                }
                _ if Instant::now() >= deadline => return Err(Error::Timeout(self.wait_timeout)),
                _ => {}
            }
            tokio::time::sleep(self.check_interval).await;
            status = self.http.get_json::<Blueprint>(&path).await?.status;
        }
    }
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

/// Reads an environment variable, preferring `DEEPAGENTS_CODE_<name>`;
/// empty values count as unset. The default of [`RunloopProvider`].
fn resolve_env(name: &str) -> Option<String> {
    if !name.starts_with("DEEPAGENTS_CODE_")
        && let Ok(value) = std::env::var(format!("DEEPAGENTS_CODE_{name}"))
    {
        return Some(value).filter(|value| !value.is_empty());
    }
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

/// Arguments of [`RunloopProvider::get_or_create`].
#[derive(Debug, Clone, Default)]
pub struct GetOrCreate {
    /// Existing devbox to attach to, or `None` to create one.
    pub sandbox_id: Option<String>,
    /// Blueprint name to boot from, built if missing.
    pub snapshot: Option<String>,
    /// Dockerfile for a blueprint that has to be built; by default
    /// [`DEFAULT_BLUEPRINT_DOCKERFILE`].
    pub blueprint_dockerfile: Option<String>,
}

/// Looks up environment variables for [`RunloopProvider`].
pub type EnvResolver = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// Creates or attaches to devboxes, optionally from named blueprints, like
/// `RunloopProvider` of Python's `langchain-runloop`.
#[derive(Clone)]
pub struct RunloopProvider {
    client: Runloop,
    resolve_env: EnvResolver,
}

impl fmt::Debug for RunloopProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RunloopProvider").finish_non_exhaustive()
    }
}

impl RunloopProvider {
    /// Uses `api_key` with the default endpoint.
    pub fn new(api_key: SecretString) -> Result<Self> {
        Ok(Self::from_client(Runloop::new(api_key)?))
    }

    /// Uses a configured client.
    pub fn from_client(client: Runloop) -> Self {
        Self { client, resolve_env: Arc::new(resolve_env) }
    }

    /// Replaces how settings such as `RUNLOOP_SANDBOX_BLUEPRINT_NAME` are
    /// read; by default from the environment, preferring a
    /// `DEEPAGENTS_CODE_` prefixed variable.
    #[must_use]
    pub fn with_env_resolver(mut self, resolve: EnvResolver) -> Self {
        self.resolve_env = resolve;
        self
    }

    /// The client.
    pub fn client(&self) -> &Runloop {
        &self.client
    }

    /// Returns a backend for an existing or a new devbox.
    ///
    /// A blueprint is used only when `snapshot`,
    /// `RUNLOOP_SANDBOX_BLUEPRINT_ID` or `RUNLOOP_SANDBOX_BLUEPRINT_NAME` is
    /// set, in this order: the id boots directly; a name is built first if no
    /// blueprint of that name exists. Without any, an empty devbox is created.
    /// A missing `sandbox_id` fails with the API's 404 error.
    pub async fn get_or_create(&self, args: GetOrCreate) -> Result<RunloopSandbox> {
        if let Some(id) = &args.sandbox_id {
            let devbox = self.client.await_running(id).await?;
            return self.client.runner(&devbox.id).into_backend();
        }
        let dockerfile =
            args.blueprint_dockerfile.as_deref().unwrap_or(DEFAULT_BLUEPRINT_DOCKERFILE);
        let env_id = (self.resolve_env)("RUNLOOP_SANDBOX_BLUEPRINT_ID");
        let name =
            args.snapshot.clone().or_else(|| (self.resolve_env)("RUNLOOP_SANDBOX_BLUEPRINT_NAME"));
        let target = name.clone().or_else(|| env_id.clone()).unwrap_or_else(|| "devbox".into());
        let created = async {
            let params = match (&env_id, &name) {
                (Some(id), _) => {
                    CreateDevbox { blueprint_id: Some(id.clone()), ..Default::default() }
                }
                (None, Some(name)) => {
                    self.client.ensure_blueprint(name, dockerfile).await?;
                    CreateDevbox { blueprint_name: Some(name.clone()), ..Default::default() }
                }
                (None, None) => CreateDevbox::default(),
            };
            self.client.create_devbox(&params).await
        }
        .await;
        let devbox = created.map_err(|error| match error {
            Error::Provider { status: Some(status @ (401 | 403)), .. } => provider_error(
                Some(status),
                format!(
                    "Runloop rejected the credentials; check RUNLOOP_API_KEY (or \
                     DEEPAGENTS_CODE_RUNLOOP_API_KEY): {error}"
                ),
            ),
            Error::Transport { .. } | Error::Timeout(_) => Error::Transport {
                message: format!("Runloop API unreachable (transient — safe to retry): {error}"),
                retryable: true,
            },
            error => provider_error(
                None,
                format!("Failed to create Runloop devbox from '{target}': {error}"),
            ),
        })?;
        self.client.runner(&devbox.id).into_backend()
    }

    /// Shuts a devbox down.
    pub async fn delete(&self, sandbox_id: &str) -> Result<()> {
        self.client.shutdown(sandbox_id).await
    }
}
