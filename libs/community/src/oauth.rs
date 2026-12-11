//! Token plumbing shared by the Databricks SDK port and the `azure-identity`
//! port: OAuth 2.0 token requests (`oauth.ClientCredentials` and
//! `retrieve_token` of the Databricks SDK, the token requests of
//! `azure-identity`), a refreshing token cache, and the command line tools
//! (`databricks auth token`, `az account get-access-token`, ...) that hand
//! out tokens.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, TokenCache};
use serde_json::Value;

/// A future of a token and its lifetime.
#[cfg(feature = "databricks")]
pub(crate) type TokenFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(SecretString, Duration)>> + Send + 'a>>;

/// Form fields computed before every token request, such as an ID token
/// read again from a file (`subject_token`).
pub(crate) type DynamicFields = Arc<
    dyn Fn() -> Pin<Box<dyn Future<Output = Result<Vec<(String, String)>>> + Send>> + Send + Sync,
>;

/// A token endpoint and the form fields of a grant, as the Databricks
/// SDK's `oauth.ClientCredentials.refresh` builds them: `grant_type`
/// (`client_credentials`), then the extra fields in order (a field named
/// as an earlier one replaces its value in place, as a Python dict
/// update does), then `client_id` and `client_secret` when they travel in
/// the body (`use_params`) and are not empty.
pub(crate) struct ClientCredentials {
    http: HttpClient,
    path: String,
    fields: Vec<(String, String)>,
    dynamic: Option<DynamicFields>,
    client: Vec<(String, String)>,
    cache: TokenCache,
}

impl std::fmt::Debug for ClientCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientCredentials").field("path", &self.path).finish_non_exhaustive()
    }
}

/// Splits a URL into its origin and its path with query.
pub(crate) fn split_url(url: &str) -> Result<(String, String)> {
    let parsed =
        url::Url::parse(url).map_err(|e| Error::Config(format!("invalid URL {url:?}: {e}")))?;
    let origin = parsed.origin().ascii_serialization();
    let mut path = parsed.path().to_owned();
    if let Some(query) = parsed.query() {
        path.push('?');
        path.push_str(query);
    }
    Ok((origin, path))
}

/// A client for the origin of `url` and the path of `url`.
pub(crate) fn client_for(provider: &'static str, url: &str) -> Result<(HttpClient, String)> {
    let (origin, path) = split_url(url)?;
    let mut config = HttpConfig::new(origin);
    config.allow_insecure_http = url.starts_with("http://");
    Ok((HttpClient::new(provider, config)?, path))
}

/// Inserts `(name, value)`, replacing the value of an earlier field of the
/// same name in place.
fn upsert(fields: &mut Vec<(String, String)>, name: &str, value: &str) {
    match fields.iter_mut().find(|(k, _)| k == name) {
        Some(slot) => value.clone_into(&mut slot.1),
        None => fields.push((name.to_owned(), value.to_owned())),
    }
}

impl ClientCredentials {
    /// A grant at `token_url`. With `basic`, the client id and secret go in
    /// an `Authorization: Basic` header (`use_header=True`); otherwise they
    /// are the last form fields (`use_params=True`), each only when it is
    /// not empty. `extra` are the fields after `grant_type`: `scope`, then
    /// the endpoint parameters, such as `resource`.
    pub(crate) fn new(
        provider: &'static str,
        token_url: &str,
        client_id: &str,
        client_secret: &SecretString,
        basic: bool,
        extra: &[(&str, &str)],
    ) -> Result<Self> {
        let (mut http, path) = client_for(provider, token_url)?;
        let mut fields = vec![("grant_type".to_owned(), "client_credentials".to_owned())];
        for (name, value) in extra {
            upsert(&mut fields, name, value);
        }
        let mut client = Vec::new();
        if basic {
            use base64::Engine as _;
            let encoded = base64::engine::general_purpose::STANDARD
                .encode(format!("{client_id}:{}", client_secret.expose()));
            http = http.with_secret("authorization", "Basic ", &SecretString::new(encoded))?;
        } else {
            if !client_id.is_empty() {
                client.push(("client_id".into(), client_id.to_owned()));
            }
            if !client_secret.expose().is_empty() {
                http = http.with_redacted(client_secret);
                client.push(("client_secret".into(), client_secret.expose().to_owned()));
            }
        }
        Ok(Self {
            http,
            path,
            fields,
            dynamic: None,
            client,
            cache: TokenCache::new(Duration::from_secs(40)),
        })
    }

    /// Fields computed again before every request, placed after the fixed
    /// extra fields (each replacing an earlier field of its name in place).
    #[cfg(feature = "databricks")]
    #[must_use]
    pub(crate) fn with_dynamic(mut self, dynamic: DynamicFields) -> Self {
        self.dynamic = Some(dynamic);
        self
    }

    /// The form of one request.
    async fn form(&self) -> Result<Vec<(String, String)>> {
        let mut fields = self.fields.clone();
        if let Some(dynamic) = &self.dynamic {
            for (name, value) in dynamic().await? {
                upsert(&mut fields, &name, &value);
            }
        }
        for (name, value) in &self.client {
            upsert(&mut fields, name, value);
        }
        Ok(fields)
    }

    /// The token: `(token_type, access_token)`, cached until 40 seconds
    /// before it expires (`Token.expired`).
    pub(crate) async fn token(&self) -> Result<(String, SecretString)> {
        let joined = self
            .cache
            .get_or_fetch(|| async {
                let form = self.form().await?;
                let fields: Vec<(&str, &str)> =
                    form.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                let reply: Value = self.http.post_form(&self.path, &fields).await?;
                let (kind, token, lifetime) = parse_token_reply(&reply)?;
                Ok((SecretString::new(format!("{kind} {}", token.expose())), lifetime))
            })
            .await?;
        let (kind, token) = joined.expose().split_once(' ').unwrap_or(("Bearer", joined.expose()));
        Ok((kind.to_owned(), SecretString::new(token)))
    }

    /// The `Authorization` value: `"{token_type} {access_token}"`.
    pub(crate) async fn authorization(&self) -> Result<SecretString> {
        let (kind, token) = self.token().await?;
        Ok(SecretString::new(format!("{kind} {}", token.expose())))
    }
}

/// `retrieve_token`'s reading of a token reply: `access_token`,
/// `token_type` and `expires_in` (one hour when absent, as Microsoft's
/// endpoints may omit it).
pub(crate) fn parse_token_reply(reply: &Value) -> Result<(String, SecretString, Duration)> {
    let token = reply
        .get("access_token")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Parse("Not supported yet: 'access_token'".into()))?;
    let kind = reply.get("token_type").and_then(Value::as_str).unwrap_or("Bearer");
    let lifetime = match reply.get("expires_in") {
        Some(Value::Number(n)) => n.as_f64().map(|f| f.max(0.0) as u64),
        Some(Value::String(s)) => s.trim().parse().ok(),
        _ => None,
    }
    .unwrap_or(3600);
    Ok((kind.to_owned(), SecretString::new(token), Duration::from_secs(lifetime)))
}

/// Seconds from now until a Unix time (zero when it has passed).
pub(crate) fn until_unix(expires_on: f64) -> Duration {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    Duration::from_secs_f64((expires_on - now).max(0.0))
}

/// A token refreshed by a function and cached until 40 seconds before it
/// expires, the SDKs' `Refreshable`.
#[cfg(feature = "databricks")]
pub(crate) struct Refreshing {
    cache: TokenCache,
    fetch: Box<dyn Fn() -> TokenFuture<'static> + Send + Sync>,
}

#[cfg(feature = "databricks")]
impl std::fmt::Debug for Refreshing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Refreshing").finish_non_exhaustive()
    }
}

#[cfg(feature = "databricks")]
impl Refreshing {
    /// A cache in front of `fetch`.
    pub(crate) fn new(fetch: impl Fn() -> TokenFuture<'static> + Send + Sync + 'static) -> Self {
        Self { cache: TokenCache::new(Duration::from_secs(40)), fetch: Box::new(fetch) }
    }

    /// The current token, fetched when the cached one is about to expire.
    pub(crate) async fn get(&self) -> Result<SecretString> {
        self.cache.get_or_fetch(|| (self.fetch)()).await
    }
}

/// What a command line tool printed.
#[derive(Debug)]
pub(crate) struct CliOutput {
    /// The exit code; `None` when a signal ended the process.
    pub(crate) code: Option<i32>,
    /// Standard output, as text.
    pub(crate) stdout: String,
    /// Standard error, as text.
    pub(crate) stderr: String,
}

/// Why a command could not be run.
#[derive(Debug)]
pub(crate) enum CliError {
    /// The program could not be started (`OSError`).
    #[cfg_attr(not(feature = "databricks"), allow(dead_code))]
    Start(std::io::Error),
    /// It ran longer than the timeout.
    Timeout,
}

/// Runs `program` with `args` (standard input closed), in `cwd` when given,
/// with `env` added to the environment, killed after `timeout`.
pub(crate) async fn run_cli(
    program: &std::path::Path,
    args: &[String],
    cwd: Option<&std::path::Path>,
    env: &[(&str, &str)],
    timeout: Option<Duration>,
) -> std::result::Result<CliOutput, CliError> {
    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    if let Some(cwd) = cwd {
        command.current_dir(cwd);
    }
    for (name, value) in env {
        command.env(name, value);
    }
    let child = command.spawn().map_err(CliError::Start)?;
    let output = match timeout {
        Some(limit) => match tokio::time::timeout(limit, child.wait_with_output()).await {
            Ok(output) => output.map_err(CliError::Start)?,
            Err(_) => return Err(CliError::Timeout),
        },
        None => child.wait_with_output().await.map_err(CliError::Start)?,
    };
    Ok(CliOutput {
        code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    })
}

/// `shutil.which`: the first file named `name` in a `PATH` directory; on
/// Windows also with each extension of `PATHEXT` when `name` has none.
pub(crate) fn which(name: &str) -> Option<std::path::PathBuf> {
    let path = std::env::var_os("PATH")?;
    let extensions: Vec<String> =
        if cfg!(windows) && std::path::Path::new(name).extension().is_none() {
            std::env::var("PATHEXT")
                .unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into())
                .split(';')
                .filter(|e| !e.is_empty())
                .map(str::to_owned)
                .collect()
        } else {
            Vec::new()
        };
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
        for extension in &extensions {
            let candidate = dir.join(format!("{name}{extension}"));
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

/// Headers added to every request, with names known only at run time.
#[derive(Debug)]
pub(crate) struct StaticHeaders(pub(crate) Vec<(String, String)>);

#[async_trait::async_trait]
impl langchain_http::RequestSigner for StaticHeaders {
    async fn sign(
        &self,
        _request: &langchain_http::SignableRequest<'_>,
    ) -> Result<Vec<(String, String)>> {
        Ok(self.0.clone())
    }
}
