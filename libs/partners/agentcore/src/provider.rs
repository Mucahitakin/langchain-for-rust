//! Session lifecycle, like `_AgentCoreProvider` of Python's Deep Agents Code
//! (`deepagents_code.integrations.sandbox_factory`).

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::{Arc, Mutex};

use langchain_core::{Error, Result, SecretString};
use langchain_http::aws_sigv4::AwsCredentials;
use langchain_http::{HttpConfig, RequestSigner};

use crate::client::CodeInterpreter;
use crate::credentials::{ChainSigner, CredentialChain, ResolvedCredentials, not_found};
use crate::sandbox::{AgentCoreRunner, AgentCoreSandbox};
use crate::{DEFAULT_REGION, PROVIDER_INTEGRATION_SOURCE};

/// Signing name of the data plane.
const SIGNING_NAME: &str = "bedrock-agentcore";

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

/// The boto3 session arguments of the workspace, validated as
/// `_aws_session_kwargs` does: `aws_access_key_id`, `aws_secret_access_key`,
/// `aws_session_token` and `profile_name` (from `AWS_PROFILE`).
fn session_kwargs(env: &dyn Fn(&str) -> Option<String>) -> Result<BTreeMap<&'static str, String>> {
    let mut kwargs = BTreeMap::new();
    for (key, name) in [
        ("aws_access_key_id", "AWS_ACCESS_KEY_ID"),
        ("aws_secret_access_key", "AWS_SECRET_ACCESS_KEY"),
        ("aws_session_token", "AWS_SESSION_TOKEN"),
        ("profile_name", "AWS_PROFILE"),
    ] {
        if let Some(value) = resolve(env, name) {
            kwargs.insert(key, value);
        }
    }
    let key_id = kwargs.contains_key("aws_access_key_id");
    if key_id != kwargs.contains_key("aws_secret_access_key") {
        let missing = if key_id { "AWS_SECRET_ACCESS_KEY" } else { "AWS_ACCESS_KEY_ID" };
        return Err(Error::Config(format!(
            "The workspace AWS configuration is incomplete: {missing} is not set. Set both \
             AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY in this workspace's .env, or unset \
             both to use AWS_PROFILE or the server's default credentials."
        )));
    }
    if kwargs.contains_key("aws_session_token") && !key_id {
        return Err(Error::Config(
            "The workspace AWS configuration is incomplete: AWS_SESSION_TOKEN is set without \
             AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY. Set all three together, or unset \
             AWS_SESSION_TOKEN to use AWS_PROFILE or the server's default credentials."
                .into(),
        ));
    }
    Ok(kwargs)
}

/// The text of an error without its kind, as Python's `str(exc)`.
fn message_of(error: &Error) -> String {
    match error {
        Error::Config(message) | Error::InvalidInput(message) | Error::Parse(message) => {
            message.clone()
        }
        Error::Provider { message, .. } => message.clone(),
        other => other.to_string(),
    }
}

/// Starts and stops Code Interpreter sessions. Sessions cannot be attached
/// to again, so [`get_or_create`](Self::get_or_create) always starts one.
#[derive(Clone)]
pub struct AgentCoreProvider {
    region: String,
    signer: Arc<dyn RequestSigner>,
    config: HttpConfig,
    active: Arc<Mutex<HashMap<String, AgentCoreRunner>>>,
}

impl fmt::Debug for AgentCoreProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentCoreProvider").field("region", &self.region).finish_non_exhaustive()
    }
}

impl AgentCoreProvider {
    /// Reads region and credentials from the process environment.
    pub async fn new(region: Option<&str>) -> Result<Self> {
        let env: EnvLookup = Arc::new(|name: &str| std::env::var(name).ok());
        Self::with_env(region, env.clone(), env).await
    }

    /// Resolves the region (`AWS_REGION`, `AWS_DEFAULT_REGION`, else
    /// `us-west-2`) and credentials as the Python provider does, through
    /// `workspace_env` (each variable overridable with a `DEEPAGENTS_CODE_`
    /// prefix). Explicit keys are used as they are; otherwise botocore's
    /// default chain runs, for the profile `AWS_PROFILE` names if set. A
    /// chain that fails falls back to the server's own credentials
    /// (`server_env`) only when the workspace scoped nothing different.
    pub async fn with_env(
        region: Option<&str>,
        workspace_env: EnvLookup,
        server_env: EnvLookup,
    ) -> Result<Self> {
        let region = region
            .map(str::to_owned)
            .or_else(|| resolve(&*workspace_env, "AWS_REGION"))
            .or_else(|| resolve(&*workspace_env, "AWS_DEFAULT_REGION"))
            .unwrap_or_else(|| DEFAULT_REGION.to_owned());
        let kwargs = session_kwargs(&*workspace_env)?;
        let chain = CredentialChain::new(
            workspace_env.clone(),
            kwargs.get("profile_name").cloned(),
            &region,
        );
        let resolved = match (kwargs.get("aws_access_key_id"), kwargs.get("aws_secret_access_key"))
        {
            (Some(key), Some(secret)) => {
                let mut credentials =
                    AwsCredentials::new(key.clone(), SecretString::new(secret.clone()));
                if let Some(token) = kwargs.get("aws_session_token") {
                    credentials = credentials.with_session_token(SecretString::new(token.clone()));
                }
                Ok(Some(ResolvedCredentials { credentials, expiry: None, method: "explicit" }))
            }
            _ => chain.resolve().await,
        };
        let signer = match resolved {
            Ok(Some(credentials)) => {
                ChainSigner::new(chain, &region, SIGNING_NAME).with_credentials(credentials)
            }
            Ok(None) => return Err(not_found()),
            Err(error) => {
                let server = session_kwargs(&*server_env).unwrap_or_default();
                if !kwargs.is_empty() && kwargs != server {
                    let names: Vec<&str> = kwargs.keys().copied().collect();
                    return Err(Error::Config(format!(
                        "The workspace AWS configuration is invalid: {}. This workspace \
                         scoped its sandbox to specific AWS credentials ({}), so the server's \
                         own credentials are not substituted. Fix AWS_PROFILE / \
                         AWS_ACCESS_KEY_ID in this workspace's .env, or unset them to use the \
                         server's default credentials.",
                        message_of(&error),
                        names.join(", ")
                    )));
                }
                tracing::warn!(
                    %error,
                    "Could not build an AWS session from the workspace environment \
                     (region={region}). The sandbox will NOT use workspace AWS credentials and \
                     may fail to start. Check your AWS configuration."
                );
                ChainSigner::new(
                    CredentialChain::new(server_env, None, &region),
                    &region,
                    SIGNING_NAME,
                )
            }
        };
        let config = CodeInterpreter::default_config(&region);
        Ok(Self { region, signer: Arc::new(signer), config, active: Arc::default() })
    }

    /// Uses another endpoint and limits.
    #[must_use]
    pub fn with_config(mut self, config: HttpConfig) -> Self {
        self.config = config;
        self
    }

    /// The region.
    pub fn region(&self) -> &str {
        &self.region
    }

    fn active(&self) -> std::sync::MutexGuard<'_, HashMap<String, AgentCoreRunner>> {
        self.active.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Starts a session and returns its backend. A `sandbox_id` is refused,
    /// as AgentCore sessions cannot be reconnected.
    pub async fn get_or_create(&self, sandbox_id: Option<&str>) -> Result<AgentCoreSandbox> {
        if sandbox_id.is_some_and(|id| !id.is_empty()) {
            return Err(Error::InvalidInput(
                "AgentCore does not support reconnecting to existing sessions. Remove the \
                 --sandbox-id option."
                    .into(),
            ));
        }
        let interpreter = CodeInterpreter::with_signer(
            &self.region,
            self.signer.clone(),
            Some(PROVIDER_INTEGRATION_SOURCE),
            self.config.clone(),
        )?;
        if let Err(error) = interpreter.start(None, None, None).await {
            let _ = interpreter.stop().await;
            return Err(error);
        }
        let runner = AgentCoreRunner::new(interpreter, None);
        let backend = runner.clone().into_backend().await?;
        self.active().insert(runner.interpreter().session_id().unwrap_or_default(), runner);
        Ok(backend)
    }

    /// Stops a session this provider started; unknown ids are ignored, and a
    /// failure to stop is only logged, as in Python.
    pub async fn delete(&self, sandbox_id: &str) {
        let runner = self.active().remove(sandbox_id);
        match runner {
            Some(runner) => match runner.interpreter().stop().await {
                Ok(()) => tracing::info!("AgentCore session {sandbox_id} stopped"),
                Err(error) => tracing::warn!(
                    %error,
                    "Failed to stop AgentCore session {sandbox_id} — the session may still be \
                     running and incurring costs. Check the AWS console to verify."
                ),
            },
            None => tracing::info!("No active AgentCore session {sandbox_id} to stop"),
        }
    }
}
