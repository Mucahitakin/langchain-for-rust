//! The Vercel Sandbox REST API (`/v1/sandboxes`), as version 0.5.9 of the
//! Python `vercel` SDK calls it.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use base64::Engine;
use futures::StreamExt;
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, decode_lines};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tar::{Entry, relative_to_root, tar_gz};
use crate::util::encode;
use crate::{DEFAULT_BASE_URL, USER_AGENT};

pub(crate) const PROVIDER: &str = "vercel";

/// Token, project and team of the Sandbox API.
#[derive(Clone)]
pub struct VercelCredentials {
    /// Access token or OIDC token.
    pub token: SecretString,
    /// Project the sandboxes belong to.
    pub project_id: String,
    /// Team, sent as `teamId` with every request.
    pub team_id: String,
}

impl fmt::Debug for VercelCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VercelCredentials")
            .field("project_id", &self.project_id)
            .field("team_id", &self.team_id)
            .finish_non_exhaustive()
    }
}

/// The claims of an OIDC token, read without verifying it, as
/// `decode_oidc_payload` does.
fn oidc_claims(token: &str) -> Option<Value> {
    let payload = token.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

impl VercelCredentials {
    /// Resolves credentials like `get_credentials` of the Python SDK: all
    /// three given values win; else an OIDC token (`VERCEL_OIDC_TOKEN`) with
    /// `VERCEL_PROJECT_ID`/`VERCEL_TEAM_ID` or its `project_id`/`owner_id`
    /// claims; else `VERCEL_TOKEN`, `VERCEL_PROJECT_ID` and `VERCEL_TEAM_ID`.
    pub fn resolve(
        token: Option<String>,
        project_id: Option<String>,
        team_id: Option<String>,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> Result<Self> {
        let given = |v: &Option<String>| v.clone().filter(|v| !v.is_empty());
        if let (Some(token), Some(project_id), Some(team_id)) =
            (given(&token), given(&project_id), given(&team_id))
        {
            return Ok(Self { token: SecretString::new(token), project_id, team_id });
        }
        let env = |name: &str| env(name).filter(|v| !v.is_empty());
        if let Some(oidc) = env("VERCEL_OIDC_TOKEN") {
            let mut project = env("VERCEL_PROJECT_ID");
            let mut team = env("VERCEL_TEAM_ID");
            if project.is_none() || team.is_none() {
                let claims = oidc_claims(&oidc);
                let claim = |key: &str| {
                    claims.as_ref().and_then(|c| c.get(key)?.as_str().map(str::to_owned))
                };
                project = claim("project_id");
                team = claim("owner_id");
            }
            return match (project.filter(|p| !p.is_empty()), team.filter(|t| !t.is_empty())) {
                (Some(project_id), Some(team_id)) => {
                    Ok(Self { token: SecretString::new(oidc), project_id, team_id })
                }
                _ => Err(Error::Config(
                    "OIDC token present but could not determine VERCEL_PROJECT_ID and \
                     VERCEL_TEAM_ID"
                        .into(),
                )),
            };
        }
        let token = given(&token).or_else(|| env("VERCEL_TOKEN"));
        let project_id = given(&project_id).or_else(|| env("VERCEL_PROJECT_ID"));
        let team_id = given(&team_id).or_else(|| env("VERCEL_TEAM_ID"));
        match (token, project_id, team_id) {
            (Some(token), Some(project_id), Some(team_id)) => {
                Ok(Self { token: SecretString::new(token), project_id, team_id })
            }
            _ => Err(Error::Config(
                "Missing credentials. For local development, run 'vercel link && vercel env \
                 pull'. Otherwise, set VERCEL_TOKEN, VERCEL_PROJECT_ID, and VERCEL_TEAM_ID."
                    .into(),
            )),
        }
    }

    /// [`resolve`](Self::resolve) with nothing given, from the environment.
    pub fn from_env() -> Result<Self> {
        Self::resolve(None, None, None, &|name| std::env::var(name).ok())
    }
}

/// A sandbox as the API describes it.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct SandboxInfo {
    /// Id.
    pub id: String,
    /// `pending`, `running`, `stopping`, `stopped`, `failed`, `aborted` or
    /// `snapshotting`.
    pub status: String,
    /// Working directory of commands.
    #[serde(default)]
    pub cwd: String,
    /// Runtime, such as `python3.13`.
    #[serde(default)]
    pub runtime: Option<String>,
    /// Lifetime in milliseconds.
    #[serde(default)]
    pub timeout: Option<u64>,
}

#[derive(Deserialize)]
struct SandboxEnvelope {
    sandbox: SandboxInfo,
}

/// A command as the API describes it.
#[derive(Debug, Clone, Deserialize)]
#[non_exhaustive]
pub struct CommandInfo {
    /// Id.
    pub id: String,
    /// Exit code, once finished.
    #[serde(default, rename = "exitCode")]
    pub exit_code: Option<i32>,
}

#[derive(Deserialize)]
struct CommandEnvelope {
    command: CommandInfo,
}

#[derive(Deserialize)]
struct LogLine {
    stream: String,
    data: String,
}

/// Options of a new sandbox.
#[derive(Debug, Clone, Default)]
pub struct CreateSandbox {
    /// Runtime image, such as `python3.13` or `node22`.
    pub runtime: Option<String>,
    /// Lifetime.
    pub timeout: Option<Duration>,
    /// Ports to expose.
    pub ports: Vec<u16>,
    /// Default environment of commands.
    pub env: BTreeMap<String, String>,
}

/// A client of the Sandbox API. Cloning is cheap.
#[derive(Clone)]
pub struct Vercel {
    pub(crate) http: HttpClient,
    team_id: String,
    project_id: String,
}

impl fmt::Debug for Vercel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vercel")
            .field("team_id", &self.team_id)
            .field("project_id", &self.project_id)
            .finish_non_exhaustive()
    }
}

impl Vercel {
    /// Uses `credentials` with the default endpoint and the SDK's 180 second
    /// request timeout.
    pub fn new(credentials: VercelCredentials) -> Result<Self> {
        Self::with_config(credentials, Self::default_config(DEFAULT_BASE_URL))
    }

    /// The configuration [`new`](Self::new) uses, for another endpoint: 180
    /// seconds per request and no retries, since commands are not idempotent.
    pub fn default_config(base_url: &str) -> HttpConfig {
        let mut config = HttpConfig::new(base_url);
        config.timeout = Duration::from_secs(180);
        config.retry = RetryPolicy::none();
        config
    }

    /// Uses `credentials` with the endpoint and limits of `config`.
    pub fn with_config(credentials: VercelCredentials, config: HttpConfig) -> Result<Self> {
        if credentials.token.expose().trim().is_empty() {
            return Err(Error::Config("the Vercel token is empty".into()));
        }
        let http = HttpClient::new(PROVIDER, config)?
            .with_header("user-agent", USER_AGENT)?
            .with_secret("authorization", "Bearer ", &credentials.token)?;
        Ok(Self { http, team_id: credentials.team_id, project_id: credentials.project_id })
    }

    /// The project.
    pub fn project_id(&self) -> &str {
        &self.project_id
    }

    fn path(&self, path: &str) -> String {
        format!("{path}?teamId={}", encode(&self.team_id))
    }

    /// Creates a sandbox in the project.
    pub async fn create_sandbox(&self, params: &CreateSandbox) -> Result<SandboxInfo> {
        let mut body = serde_json::Map::new();
        body.insert("projectId".into(), json!(self.project_id));
        if !params.ports.is_empty() {
            body.insert("ports".into(), json!(params.ports));
        }
        if let Some(timeout) = params.timeout {
            body.insert("timeout".into(), json!(timeout.as_millis() as u64));
        }
        if let Some(runtime) = &params.runtime {
            body.insert("runtime".into(), json!(runtime));
        }
        if !params.env.is_empty() {
            body.insert("env".into(), json!(params.env));
        }
        let envelope: SandboxEnvelope =
            self.http.post_json(&self.path("/v1/sandboxes"), &Value::Object(body)).await?;
        Ok(envelope.sandbox)
    }

    /// Finds a sandbox.
    pub async fn get_sandbox(&self, id: &str) -> Result<SandboxInfo> {
        let path = self.path(&format!("/v1/sandboxes/{}", encode(id)));
        Ok(self.http.get_json::<SandboxEnvelope>(&path).await?.sandbox)
    }

    /// Stops a sandbox.
    pub async fn stop_sandbox(&self, id: &str) -> Result<SandboxInfo> {
        let path = self.path(&format!("/v1/sandboxes/{}/stop", encode(id)));
        // Python sends no body here.
        let response = self.http.send_raw("POST", &path, None).await?;
        let envelope: SandboxEnvelope = serde_json::from_slice(&response.body)
            .map_err(|e| Error::Parse(format!("unexpected vercel response: {e}")))?;
        Ok(envelope.sandbox)
    }

    /// Starts a command without waiting for it.
    pub async fn run_command(
        &self,
        sandbox: &str,
        command: &str,
        args: &[&str],
        cwd: Option<&str>,
    ) -> Result<CommandInfo> {
        let mut body = json!({"command": command, "args": args, "env": {}, "sudo": false});
        if let Some(cwd) = cwd {
            body["cwd"] = json!(cwd);
        }
        let path = self.path(&format!("/v1/sandboxes/{}/cmd", encode(sandbox)));
        Ok(self.http.post_json::<CommandEnvelope>(&path, &body).await?.command)
    }

    /// Waits for a command to finish (`?wait=true`).
    pub async fn wait_command(&self, sandbox: &str, command: &str) -> Result<CommandInfo> {
        let path = format!(
            "{}&wait=true",
            self.path(&format!("/v1/sandboxes/{}/cmd/{}", encode(sandbox), encode(command)))
        );
        Ok(self.http.get_json::<CommandEnvelope>(&path).await?.command)
    }

    /// Sends `signal` to a command; a command that is gone is not an error.
    pub async fn kill_command(&self, sandbox: &str, command: &str, signal: i32) -> Result<()> {
        let path =
            self.path(&format!("/v1/sandboxes/{}/cmd/{}/kill", encode(sandbox), encode(command)));
        match self.http.post_json::<Value>(&path, &json!({"signal": signal})).await {
            Err(Error::Provider { status: Some(404), .. }) | Ok(_) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// The output of one stream (`stdout` or `stderr`) of a command, read
    /// from its log, as `Command.stdout()`/`stderr()` do. Lines that are not
    /// log entries are skipped; a connection that breaks ends the log.
    pub async fn command_output(
        &self,
        sandbox: &str,
        command: &str,
        stream: &str,
    ) -> Result<String> {
        let client = self.http.clone().with_header("accept", "text/event-stream")?;
        let path =
            self.path(&format!("/v1/sandboxes/{}/cmd/{}/logs", encode(sandbox), encode(command)));
        let mut lines = decode_lines(client.get_stream(&path).await?, client.max_response_bytes());
        let mut output = String::new();
        while let Some(line) = lines.next().await {
            let Ok(line) = line else { break };
            if line.is_empty() {
                continue;
            }
            if let Ok(entry) = serde_json::from_slice::<LogLine>(&line)
                && entry.stream == stream
            {
                output.push_str(&entry.data);
            }
        }
        Ok(output)
    }

    /// Reads a file; `None` when the API answers 404.
    pub async fn read_file(&self, sandbox: &str, path: &str) -> Result<Option<Vec<u8>>> {
        let route = self.path(&format!("/v1/sandboxes/{}/fs/read", encode(sandbox)));
        let body = serde_json::to_vec(&json!({"path": path}))
            .map_err(|e| Error::InvalidInput(e.to_string()))?;
        match self.http.send_raw("POST", &route, Some(("application/json", body.into()))).await {
            Ok(response) => Ok(Some(response.body.to_vec())),
            Err(Error::Provider { status: Some(404), .. }) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Writes absolute paths as one gzipped tar archive extracted at `/`.
    pub async fn write_files(&self, sandbox: &str, files: &[(&str, &[u8])]) -> Result<()> {
        let entries: Vec<Entry<'_>> = files
            .iter()
            .map(|(path, data)| Entry { name: relative_to_root(path), data, mode: 0o644 })
            .collect();
        let archive = tar_gz(&entries)?;
        let client = self.http.clone().with_header("x-cwd", "/")?;
        let route = self.path(&format!("/v1/sandboxes/{}/fs/write", encode(sandbox)));
        client.send_raw("POST", &route, Some(("application/gzip", archive.into()))).await.map(drop)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name| pairs.iter().find(|(k, _)| *k == name).map(|(_, v)| (*v).to_owned())
    }

    #[test]
    fn resolves_credentials_like_the_sdk() {
        let creds = VercelCredentials::resolve(
            None,
            None,
            None,
            &env(&[("VERCEL_TOKEN", "t"), ("VERCEL_PROJECT_ID", "p"), ("VERCEL_TEAM_ID", "team")]),
        )
        .unwrap();
        assert_eq!((creds.project_id.as_str(), creds.team_id.as_str()), ("p", "team"));
        // {"project_id":"prj","owner_id":"own"}
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(br#"{"project_id":"prj","owner_id":"own"}"#);
        let token: &'static str = Box::leak(format!("h.{payload}.s").into_boxed_str());
        let pairs: &'static [(&'static str, &'static str)] =
            Box::leak(vec![("VERCEL_OIDC_TOKEN", token)].into_boxed_slice());
        let creds = VercelCredentials::resolve(None, None, None, &env(pairs)).unwrap();
        assert_eq!((creds.project_id.as_str(), creds.team_id.as_str()), ("prj", "own"));
        assert_eq!(creds.token.expose(), token);
        let error =
            VercelCredentials::resolve(None, None, None, &env(&[("VERCEL_OIDC_TOKEN", "x")]))
                .unwrap_err();
        assert!(error.to_string().contains("OIDC token present but could not determine"));
        let error = VercelCredentials::resolve(None, None, None, &env(&[])).unwrap_err();
        assert!(error.to_string().contains("Missing credentials."));
        let creds = VercelCredentials::resolve(
            Some("a".into()),
            Some("b".into()),
            Some("c".into()),
            &env(&[("VERCEL_OIDC_TOKEN", "x")]),
        )
        .unwrap();
        assert_eq!(creds.team_id, "c");
    }
}
