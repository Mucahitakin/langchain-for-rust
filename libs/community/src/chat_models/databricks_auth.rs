//! The Databricks SDK's configuration and default authentication
//! (`databricks.sdk.config.Config` and `credentials_provider.DefaultCredentials`).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, RequestSigner, SignableRequest};
use serde_json::{Value, json};

use crate::oauth::{
    CliError, ClientCredentials, Refreshing, TokenFuture, client_for, parse_token_reply, run_cli,
    until_unix, which,
};

const PROVIDER: &str = "databricks";
/// `ARM_DATABRICKS_RESOURCE_ID`, the Azure Databricks application of the
/// production DNS zones (`azuredatabricks.net`, `databricks.azure.us`,
/// `databricks.azure.cn`).
pub const AZURE_LOGIN_APP_ID: &str = "2ff814a6-3304-4ab8-85cb-cd0e6f879c1d";
/// `GcpScopes`.
const GCP_SCOPES: &str =
    "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/compute";
/// `_GOOGLE_OAUTH2_TOKEN_ENDPOINT`, the audience of service account
/// assertions.
const GOOGLE_TOKEN_ENDPOINT: &str = "https://oauth2.googleapis.com/token";
/// `external_browser`'s redirect URL.
const REDIRECT_URL: &str = "http://localhost:8020";
/// `ModelServingAuthProvider._MODEL_DEPENDENCY_OAUTH_TOKEN_FILE_PATH`.
const MODEL_SERVING_TOKEN_PATH: &str = "/var/credentials-secret/model-dependencies-oauth-token";

/// The settings of a workspace, as the SDK's `Config` reads them from the
/// environment and `~/.databrickscfg`.
#[derive(Debug, Clone, Default)]
pub struct DatabricksConfig {
    /// `host`.
    pub host: Option<String>,
    /// `token` (personal access token).
    pub token: Option<String>,
    /// `username`.
    pub username: Option<String>,
    /// `password`.
    pub password: Option<String>,
    /// `client_id` of an OAuth service principal.
    pub client_id: Option<String>,
    /// `client_secret` of an OAuth service principal.
    pub client_secret: Option<String>,
    /// `azure_client_id`.
    pub azure_client_id: Option<String>,
    /// `azure_client_secret`.
    pub azure_client_secret: Option<String>,
    /// `azure_tenant_id`.
    pub azure_tenant_id: Option<String>,
    /// `azure_workspace_resource_id`.
    pub azure_workspace_resource_id: Option<String>,
    /// `auth_type`: only this method is tried.
    pub auth_type: Option<String>,
    /// The Azure environment's `active_directory_endpoint`; when `None`, the
    /// one of the host's cloud (`login.microsoftonline.com` for the public
    /// cloud).
    pub azure_aad_endpoint: Option<String>,
    /// `account_id`.
    pub account_id: Option<String>,
    /// `discovery_url`: the OIDC discovery document.
    pub discovery_url: Option<String>,
    /// `token_audience`.
    pub token_audience: Option<String>,
    /// `oidc_token_env`: the variable holding an OIDC ID token
    /// (`DATABRICKS_OIDC_TOKEN` when `None`).
    pub oidc_token_env: Option<String>,
    /// `oidc_token_filepath`.
    pub oidc_token_filepath: Option<String>,
    /// `profile`.
    pub profile: Option<String>,
    /// `google_service_account`.
    pub google_service_account: Option<String>,
    /// `google_credentials`: a service account key, as a path or JSON text.
    pub google_credentials: Option<String>,
    /// `databricks_cli_path`.
    pub databricks_cli_path: Option<String>,
    /// `metadata_service_url`.
    pub metadata_service_url: Option<String>,
    /// `scopes`, deduplicated and sorted (`_parse_scopes`).
    pub scopes: Option<Vec<String>>,
    /// `disable_oauth_refresh_token`.
    pub disable_oauth_refresh_token: bool,
}

/// Config keys and their environment variables.
const ATTRIBUTES: &[(&str, &str)] = &[
    ("host", "DATABRICKS_HOST"),
    ("account_id", "DATABRICKS_ACCOUNT_ID"),
    ("discovery_url", "DATABRICKS_DISCOVERY_URL"),
    ("token", "DATABRICKS_TOKEN"),
    ("token_audience", "DATABRICKS_TOKEN_AUDIENCE"),
    ("oidc_token_env", "DATABRICKS_OIDC_TOKEN_ENV"),
    ("oidc_token_filepath", "DATABRICKS_OIDC_TOKEN_FILEPATH"),
    ("username", "DATABRICKS_USERNAME"),
    ("password", "DATABRICKS_PASSWORD"),
    ("client_id", "DATABRICKS_CLIENT_ID"),
    ("client_secret", "DATABRICKS_CLIENT_SECRET"),
    ("profile", "DATABRICKS_CONFIG_PROFILE"),
    ("google_service_account", "DATABRICKS_GOOGLE_SERVICE_ACCOUNT"),
    ("google_credentials", "GOOGLE_CREDENTIALS"),
    ("azure_workspace_resource_id", "DATABRICKS_AZURE_RESOURCE_ID"),
    ("azure_client_secret", "ARM_CLIENT_SECRET"),
    ("azure_client_id", "ARM_CLIENT_ID"),
    ("azure_tenant_id", "ARM_TENANT_ID"),
    ("databricks_cli_path", "DATABRICKS_CLI_PATH"),
    ("auth_type", "DATABRICKS_AUTH_TYPE"),
    ("metadata_service_url", "DATABRICKS_METADATA_SERVICE_URL"),
    ("disable_oauth_refresh_token", "DATABRICKS_DISABLE_OAUTH_REFRESH_TOKEN"),
];

/// `_parse_scopes` of a string: split on commas and spaces, deduplicated
/// and sorted.
fn parse_scopes(value: &str) -> Option<Vec<String>> {
    let mut scopes: Vec<String> =
        value.split([',', ' ']).filter(|s| !s.is_empty()).map(str::to_owned).collect();
    scopes.sort();
    scopes.dedup();
    (!scopes.is_empty()).then_some(scopes)
}

/// Python's truthiness of a boolean config value.
fn parse_bool(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
}

impl DatabricksConfig {
    fn slot(&mut self, key: &str) -> Option<&mut Option<String>> {
        Some(match key {
            "host" => &mut self.host,
            "token" => &mut self.token,
            "username" => &mut self.username,
            "password" => &mut self.password,
            "client_id" => &mut self.client_id,
            "client_secret" => &mut self.client_secret,
            "azure_client_id" => &mut self.azure_client_id,
            "azure_client_secret" => &mut self.azure_client_secret,
            "azure_tenant_id" => &mut self.azure_tenant_id,
            "azure_workspace_resource_id" => &mut self.azure_workspace_resource_id,
            "auth_type" => &mut self.auth_type,
            "account_id" => &mut self.account_id,
            "discovery_url" => &mut self.discovery_url,
            "token_audience" => &mut self.token_audience,
            "oidc_token_env" => &mut self.oidc_token_env,
            "oidc_token_filepath" => &mut self.oidc_token_filepath,
            "profile" => &mut self.profile,
            "google_service_account" => &mut self.google_service_account,
            "google_credentials" => &mut self.google_credentials,
            "databricks_cli_path" => &mut self.databricks_cli_path,
            "metadata_service_url" => &mut self.metadata_service_url,
            _ => return None,
        })
    }

    fn set(&mut self, key: &str, value: String, overwrite: bool) {
        match key {
            "scopes" => {
                if overwrite || self.scopes.is_none() {
                    self.scopes = parse_scopes(&value);
                }
            }
            "disable_oauth_refresh_token" => {
                if overwrite || !self.disable_oauth_refresh_token {
                    self.disable_oauth_refresh_token = parse_bool(&value);
                }
            }
            _ => {
                if let Some(slot) = self.slot(key)
                    && (overwrite || slot.is_none())
                {
                    *slot = Some(value);
                }
            }
        }
    }

    /// The environment, then the profile (`DATABRICKS_CONFIG_PROFILE`,
    /// default `DEFAULT`) of `~/.databrickscfg` (`DATABRICKS_CONFIG_FILE`)
    /// for what the environment does not set.
    pub fn from_env() -> Self {
        let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        let mut config = Self::default();
        for (key, env) in ATTRIBUTES {
            if let Some(value) = var(env) {
                config.set(key, value, true);
            }
        }
        // `DATABRICKS_OIDC_TOKEN_FILE` is an alias of the file path.
        if config.oidc_token_filepath.is_none() {
            config.oidc_token_filepath = var("DATABRICKS_OIDC_TOKEN_FILE");
        }
        let path = var("DATABRICKS_CONFIG_FILE").map(PathBuf::from).or_else(|| {
            var("HOME").or_else(|| var("USERPROFILE")).map(|h| Path::new(&h).join(".databrickscfg"))
        });
        let profile = config.profile.clone().unwrap_or_else(|| "DEFAULT".into());
        if let Some(text) = path.and_then(|p| std::fs::read_to_string(p).ok()) {
            for (key, value) in read_profile(&text, &profile) {
                config.set(&key, value, false);
            }
        }
        if let Some(host) = &config.host {
            config.host = Some(normalize_host(host));
        }
        config
    }

    /// `get_scopes`: the configured scopes, else `["all-apis"]`.
    fn scopes(&self) -> Vec<String> {
        self.scopes.clone().unwrap_or_else(|| vec!["all-apis".into()])
    }

    /// `get_scopes_as_string`.
    fn scopes_string(&self) -> String {
        self.scopes().join(" ")
    }
}

/// The keys of `[profile]` in a `.databrickscfg`.
pub(crate) fn read_profile(text: &str, profile: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut inside = false;
    for line in text.lines().map(str::trim) {
        if line.starts_with('[') && line.ends_with(']') {
            inside = line[1..line.len() - 1].trim() == profile;
        } else if inside
            && !line.starts_with('#')
            && !line.starts_with(';')
            && let Some((key, value)) = line.split_once('=')
        {
            out.push((key.trim().to_owned(), value.trim().to_owned()));
        }
    }
    out
}

/// The SDK's host: `https://` added when no scheme is given, no trailing `/`.
pub(crate) fn normalize_host(host: &str) -> String {
    let host = host.trim().trim_end_matches('/');
    if host.contains("://") { host.to_owned() } else { format!("https://{host}") }
}

/// The Azure cloud of a host (`get_environment_for_hostname`):
/// `(azure_application_id, active_directory_endpoint,
/// service_management_endpoint)`, or `None` for hosts of no Azure DNS zone
/// (their environment has no Azure application id).
fn azure_environment(host: &str) -> Option<(&'static str, &'static str, &'static str)> {
    const PUBLIC: (&str, &str) =
        ("https://login.microsoftonline.com/", "https://management.core.windows.net/");
    let hostname = url::Url::parse(host)
        .ok()
        .and_then(|u| u.host_str().map(str::to_owned))
        .unwrap_or_default();
    if hostname.ends_with(".dev.azuredatabricks.net") {
        Some(("62a912ac-b58e-4c1d-89ea-b2dbfc7358fc", PUBLIC.0, PUBLIC.1))
    } else if hostname.ends_with(".staging.azuredatabricks.net") {
        Some(("4a67d088-db5c-48f1-9ff2-0aace800ae68", PUBLIC.0, PUBLIC.1))
    } else if hostname.ends_with(".azuredatabricks.net") {
        Some((AZURE_LOGIN_APP_ID, PUBLIC.0, PUBLIC.1))
    } else if hostname.ends_with(".databricks.azure.us") {
        Some((
            AZURE_LOGIN_APP_ID,
            "https://login.microsoftonline.us/",
            "https://management.core.usgovcloudapi.net/",
        ))
    } else if hostname.ends_with(".databricks.azure.cn") {
        Some((
            AZURE_LOGIN_APP_ID,
            "https://login.chinacloudapi.cn/",
            "https://management.core.chinacloudapi.cn/",
        ))
    } else {
        None
    }
}

/// `Config.load_azure_tenant_id`: the tenant of the `Location` the
/// workspace's `/aad/auth` redirects to (its first path segment); the
/// configured tenant when set; `None` when there is no redirect.
async fn load_azure_tenant_id(
    config: &DatabricksConfig,
    host: Option<&str>,
) -> Result<Option<String>> {
    if config.azure_tenant_id.is_some() {
        return Ok(config.azure_tenant_id.clone());
    }
    let Some(host) = host else { return Ok(None) };
    let login_url = format!("{host}/aad/auth");
    let Some(location) = redirect_location(&login_url).await? else {
        tracing::debug!("No Location header in response from {login_url}");
        return Ok(None);
    };
    let path = url::Url::parse(&location).map(|u| u.path().to_owned()).unwrap_or_default();
    let segments: Vec<&str> = path.split('/').collect();
    if segments.len() < 2 {
        tracing::debug!("Invalid path in Location header: {path}");
        return Ok(None);
    }
    Ok(segments.get(1).map(|s| (*s).to_owned()))
}

/// `GET url` without following redirects: the `Location` of a 3xx reply.
async fn redirect_location(url: &str) -> Result<Option<String>> {
    let client = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| Error::Config(format!("HTTP client: {e}")))?;
    let reply = client
        .get(url)
        .send()
        .await
        .map_err(|e| Error::Transport { message: format!("GET {url}: {e}"), retryable: true })?;
    if reply.status().as_u16() / 100 != 3 {
        tracing::debug!(
            "Failed to get tenant ID from {url}: expected status code 3xx, got {}",
            reply.status().as_u16()
        );
        return Ok(None);
    }
    Ok(reply.headers().get("location").and_then(|v| v.to_str().ok()).map(str::to_owned))
}

/// `OidcEndpoints`.
#[derive(Debug, Clone)]
struct OidcEndpoints {
    authorization_endpoint: String,
    token_endpoint: String,
}

/// What `Config._resolve_host_metadata` reads from the host's
/// `/.well-known/databricks-config` (a failure is only logged).
#[derive(Debug, Default)]
struct HostMetadata {
    discovery_url: Option<String>,
    token_audience: Option<String>,
}

async fn host_metadata(config: &DatabricksConfig, host: &str) -> Result<HostMetadata> {
    let url = format!("{host}/.well-known/databricks-config");
    let meta: Option<Value> = async {
        let (http, path) = client_for(PROVIDER, &url).ok()?;
        match http.get_json::<Value>(&path).await {
            Ok(v) => Some(v),
            Err(e) => {
                tracing::warn!(
                    "Failed to automatically resolve config from host metadata: Failed to fetch \
                     host metadata from {url}: {e}. Falling back to explicit user provided \
                     configuration."
                );
                None
            }
        }
    }
    .await;
    let Some(meta) = meta else { return Ok(HostMetadata::default()) };
    let text = |k: &str| meta.get(k).and_then(Value::as_str).filter(|v| !v.is_empty());
    let account_id = config.account_id.clone().or_else(|| text("account_id").map(str::to_owned));
    let mut out = HostMetadata::default();
    if let Some(endpoint) = text("oidc_endpoint") {
        if endpoint.contains("{account_id}") && account_id.is_none() {
            return Err(Error::Config(
                "account_id is required to resolve discovery_url from host metadata".into(),
            ));
        }
        let base = endpoint.replace("{account_id}", account_id.as_deref().unwrap_or(""));
        out.discovery_url =
            Some(format!("{}/.well-known/oauth-authorization-server", base.trim_end_matches('/')));
    }
    out.token_audience = meta
        .get("token_federation_default_oidc_audiences")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(str::to_owned);
    if out.token_audience.is_none() && text("workspace_id").is_none() {
        out.token_audience = account_id;
    }
    Ok(out)
}

/// `databricks_oidc_endpoints`: `get_endpoints_from_url(discovery_url)`,
/// with the `discovery_url` configured or resolved from host metadata. As
/// in the SDK there is no other fallback: without a discovery URL the
/// method fails.
async fn oidc_endpoints(config: &DatabricksConfig, host: &str) -> Result<OidcEndpoints> {
    let url = match &config.discovery_url {
        Some(url) => url.clone(),
        None => host_metadata(config, host).await?.discovery_url.ok_or_else(|| {
            Error::Config(
                "no OIDC discovery URL: set discovery_url (DATABRICKS_DISCOVERY_URL); the \
                 host metadata names none"
                    .into(),
            )
        })?,
    };
    let (http, path) = client_for(PROVIDER, &url)?;
    let reply: Value = http.get_json(&path).await?;
    let field = |name: &str| {
        reply
            .get(name)
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| Error::Parse(format!("the OIDC discovery document has no {name}")))
    };
    Ok(OidcEndpoints {
        authorization_endpoint: field("authorization_endpoint").unwrap_or_default(),
        token_endpoint: field("token_endpoint")?,
    })
}

/// How requests are authenticated: the SDK's `config.authenticate`.
#[derive(Debug)]
#[non_exhaustive]
pub enum DatabricksAuth {
    /// `pat`: `Authorization: Bearer {token}`.
    Pat(SecretString),
    /// `basic`: `Authorization: Basic base64(user:password)`.
    Basic(String, SecretString),
    /// `oauth-m2m`, `env-oidc`, `file-oidc`: an OAuth token of the workspace's
    /// token endpoint (client credentials, or an exchanged ID token).
    OAuth(Box<OAuthToken>),
    /// `azure-client-secret`: an Azure service principal's AAD token.
    AzureServicePrincipal(Box<AzureServicePrincipal>),
    /// `azure-cli`: Azure CLI tokens, with the service management token of
    /// service principals.
    AzureCli(Box<AzureCliAuth>),
    /// `metadata-service`, `databricks-cli`, `model-serving`: a token from a
    /// local source.
    Local(Box<LocalToken>),
    /// `external-browser`: a user's token from the browser login.
    ExternalBrowser(Box<SessionCredentials>),
    /// `google-credentials`, `google-id`: a Google ID token, with a GCP
    /// access token in `X-Databricks-GCP-SA-Access-Token` when one can be
    /// minted.
    Google(Box<GoogleAuth>),
}

/// An OAuth token of the workspace (`oauth-m2m`, `env-oidc`, `file-oidc`).
#[derive(Debug)]
pub struct OAuthToken {
    name: &'static str,
    grant: ClientCredentials,
}

/// The tokens of an Azure service principal (`azure_service_principal`).
#[derive(Debug)]
pub struct AzureServicePrincipal {
    workspace: ClientCredentials,
    management: ClientCredentials,
    resource_id: Option<String>,
}

/// A token refreshed from a local source.
#[derive(Debug)]
pub struct LocalToken {
    name: &'static str,
    token: Refreshing,
    host: Option<String>,
}

/// The token of `external-browser`, refreshed with its refresh token.
pub struct SessionCredentials {
    http: HttpClient,
    path: String,
    client_id: String,
    client_secret: Option<SecretString>,
    microsoft: bool,
    state: tokio::sync::Mutex<SessionToken>,
    cache_file: PathBuf,
}

impl std::fmt::Debug for SessionCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionCredentials")
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

/// `oauth.Token` as the token cache stores it.
#[derive(Clone)]
struct SessionToken {
    access_token: SecretString,
    token_type: String,
    refresh_token: Option<SecretString>,
    /// Naive local time, as Python's `datetime.now() + expires_in`.
    expiry: Option<chrono::NaiveDateTime>,
}

/// The Google tokens of `google-credentials` and `google-id`.
pub struct GoogleAuth {
    id_token: Box<dyn Fn() -> TokenFuture<'static> + Send + Sync>,
    access_token: Box<dyn Fn() -> TokenFuture<'static> + Send + Sync>,
}

impl std::fmt::Debug for GoogleAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GoogleAuth").finish_non_exhaustive()
    }
}

/// The chain's error for a method that failed: `"{auth_type}: {e}"`.
fn failed(name: &str, error: &Error) -> Error {
    Error::Config(format!("default auth: {name}: {error}"))
}

impl DatabricksAuth {
    /// `DefaultCredentials` of `config`, in the SDK's order: `pat`, `basic`,
    /// `metadata-service`, `oauth-m2m`, `env-oidc`, `file-oidc`,
    /// `azure-client-secret`, `external-browser`, `databricks-cli`,
    /// `google-credentials`, `google-id`, `model-serving`; the first whose
    /// settings are present and that configures (only `auth_type` when it is
    /// set). As in Python, methods fetch or read their first token here.
    /// Also `github-oidc`, `github-oidc-azure`, `azure-cli` and
    /// `azure-devops-oidc` in their places. The notebook runtime methods
    /// (`runtime-oauth`, `runtime`) need the Python notebook's
    /// `databricks.sdk.runtime` and are not ported.
    pub async fn from_config(config: &DatabricksConfig) -> Result<Self> {
        let wanted = |name: &str| config.auth_type.as_deref().is_none_or(|t| t == name);
        let host = config.host.clone().filter(|h| !h.is_empty());
        if wanted("pat")
            && let (Some(_), Some(token)) = (&host, &config.token)
        {
            return Ok(Self::Pat(SecretString::new(token.clone())));
        }
        if wanted("basic")
            && let (Some(_), Some(user), Some(password)) =
                (&host, &config.username, &config.password)
        {
            return Ok(Self::Basic(user.clone(), SecretString::new(password.clone())));
        }
        if wanted("metadata-service")
            && let (Some(host), Some(url)) = (&host, &config.metadata_service_url)
        {
            let auth = metadata_service(host, url).map_err(|e| failed("metadata-service", &e))?;
            auth.token.get().await.map_err(|e| failed("metadata-service", &e))?;
            return Ok(Self::Local(Box::new(auth)));
        }
        if wanted("oauth-m2m")
            && let (Some(host), Some(id), Some(secret)) =
                (&host, &config.client_id, &config.client_secret)
        {
            let endpoints =
                oidc_endpoints(config, host).await.map_err(|e| failed("oauth-m2m", &e))?;
            let scopes = config.scopes_string();
            let grant = ClientCredentials::new(
                PROVIDER,
                &endpoints.token_endpoint,
                id,
                &SecretString::new(secret.clone()),
                true,
                &[("scope", &scopes)],
            )
            .map_err(|e| failed("oauth-m2m", &e))?;
            return Ok(Self::OAuth(Box::new(OAuthToken { name: "oauth-m2m", grant })));
        }
        if wanted("env-oidc")
            && let Some(host) = &host
        {
            let var =
                config.oidc_token_env.clone().unwrap_or_else(|| "DATABRICKS_OIDC_TOKEN".into());
            let source: Arc<dyn Fn() -> Result<String> + Send + Sync> = Arc::new(move || {
                std::env::var(&var)
                    .ok()
                    .filter(|t| !t.is_empty())
                    .ok_or_else(|| Error::Config(format!("Missing env var '{var}'")))
            });
            // The ID token is read before anything else; without it the
            // method is skipped.
            let readable = match source() {
                Ok(_) => true,
                Err(e) => {
                    tracing::debug!("Failed to get OIDC token: {e}");
                    false
                }
            };
            if readable
                && let Some(auth) = oidc(config, host, "env-oidc", sync_supplier(source)).await?
            {
                return Ok(auth);
            }
        }
        if wanted("file-oidc")
            && let (Some(host), Some(path)) = (&host, &config.oidc_token_filepath)
        {
            let path = path.clone();
            let source: Arc<dyn Fn() -> Result<String> + Send + Sync> =
                Arc::new(move || read_id_token_file(&path));
            let readable = match source() {
                Ok(_) => true,
                Err(e) => {
                    tracing::debug!("Failed to get OIDC token: {e}");
                    false
                }
            };
            if readable
                && let Some(auth) = oidc(config, host, "file-oidc", sync_supplier(source)).await?
            {
                return Ok(auth);
            }
        }
        if wanted("github-oidc")
            && std::env::var_os("ACTIONS_ID_TOKEN_REQUEST_TOKEN").is_some()
            && std::env::var_os("ACTIONS_ID_TOKEN_REQUEST_URL").is_some()
            && let (Some(host), Some(_)) = (&host, &config.client_id)
            && let Some(auth) = oidc(config, host, "github-oidc", github_supplier()).await?
        {
            return Ok(auth);
        }
        // `azure-client-secret` requires only the client id and secret (no
        // `is_azure`): on a host outside the Azure DNS zones Python's
        // `cfg.arm_environment` is `None` and the strategy fails.
        if wanted("azure-client-secret")
            && let (Some(id), Some(secret)) = (&config.azure_client_id, &config.azure_client_secret)
        {
            let tenant = load_azure_tenant_id(config, host.as_deref())
                .await
                .map_err(|e| failed("azure-client-secret", &e))?;
            let auth = azure_service_principal(config, host.as_deref(), tenant, id, secret)
                .map_err(|e| failed("azure-client-secret", &e))?;
            return Ok(auth);
        }
        if wanted("github-oidc-azure")
            && let (Some(host), Some(id)) = (&host, &config.azure_client_id)
            && let Some(auth) = github_oidc_azure(config, host, id)
                .await
                .map_err(|e| failed("github-oidc-azure", &e))?
        {
            return Ok(auth);
        }
        if wanted("azure-cli")
            && let Some(auth) = azure_cli_auth(config, host.as_deref())
                .await
                .map_err(|e| failed("azure-cli", &e))?
        {
            return Ok(auth);
        }
        if wanted("azure-devops-oidc")
            && let (Some(host), Some(_)) = (&host, &config.client_id)
            && let Some(supplier) = azure_devops_supplier()
            && let Some(auth) = oidc(config, host, "azure-devops-oidc", supplier).await?
        {
            return Ok(auth);
        }
        if config.auth_type.as_deref() == Some("external-browser")
            && let Some(host) = &host
            && let Some(auth) =
                external_browser(config, host).await.map_err(|e| failed("external-browser", &e))?
        {
            return Ok(Self::ExternalBrowser(Box::new(auth)));
        }
        if wanted("databricks-cli")
            && let Some(host) = &host
            && let Some(auth) =
                databricks_cli(config, host).await.map_err(|e| failed("databricks-cli", &e))?
        {
            return Ok(Self::Local(Box::new(auth)));
        }
        if wanted("google-credentials")
            && let (Some(host), Some(credentials)) = (&host, &config.google_credentials)
        {
            let auth = google_credentials(host, credentials)
                .map_err(|e| failed("google-credentials", &e))?;
            return Ok(Self::Google(Box::new(auth)));
        }
        if wanted("google-id")
            && let (Some(host), Some(account)) = (&host, &config.google_service_account)
        {
            let auth = google_id(host, account).map_err(|e| failed("google-id", &e))?;
            return Ok(Self::Google(Box::new(auth)));
        }
        if wanted("model-serving")
            && let Some(auth) = model_serving(host.as_deref()).await
        {
            return Ok(Self::Local(Box::new(auth)));
        }
        Err(Error::Config(
            "default auth: cannot configure default credentials, please check \
             https://docs.databricks.com/en/dev-tools/auth.html#databricks-client-unified-authentication \
             to configure credentials for your preferred authentication method."
                .into(),
        ))
    }

    /// The host the method found, when the configuration has none
    /// (`model-serving` reads `DATABRICKS_MODEL_SERVING_HOST_URL`).
    pub fn discovered_host(&self) -> Option<&str> {
        match self {
            Self::Local(local) => local.host.as_deref(),
            _ => None,
        }
    }

    /// The name of the method (`auth_type`).
    pub fn auth_type(&self) -> &'static str {
        match self {
            Self::Pat(_) => "pat",
            Self::Basic(..) => "basic",
            Self::OAuth(oauth) => oauth.name,
            Self::AzureServicePrincipal(_) => "azure-client-secret",
            Self::AzureCli(_) => "azure-cli",
            Self::Local(local) => local.name,
            Self::ExternalBrowser(_) => "external-browser",
            Self::Google(_) => "google",
        }
    }

    pub(crate) async fn headers(&self) -> Result<Vec<(String, String)>> {
        Ok(match self {
            Self::Pat(token) => {
                vec![("authorization".into(), format!("Bearer {}", token.expose()))]
            }
            Self::Basic(user, password) => {
                use base64::Engine as _;
                let encoded = base64::engine::general_purpose::STANDARD
                    .encode(format!("{user}:{}", password.expose()));
                vec![("authorization".into(), format!("Basic {encoded}"))]
            }
            Self::OAuth(oauth) => {
                vec![(
                    "authorization".into(),
                    oauth.grant.authorization().await?.expose().to_owned(),
                )]
            }
            Self::AzureServicePrincipal(sp) => {
                let (_, token) = sp.workspace.token().await?;
                let mut headers =
                    vec![("authorization".to_owned(), format!("Bearer {}", token.expose()))];
                if let Some(id) = &sp.resource_id {
                    headers.push(("x-databricks-azure-workspace-resource-id".into(), id.clone()));
                }
                let (_, management) = sp.management.token().await?;
                headers.push((
                    "x-databricks-azure-sp-management-token".into(),
                    management.expose().to_owned(),
                ));
                headers
            }
            Self::Local(local) => {
                vec![("authorization".into(), local.token.get().await?.expose().to_owned())]
            }
            Self::AzureCli(cli) => {
                let mut headers = vec![(
                    "authorization".to_owned(),
                    cli.workspace.get().await?.expose().to_owned(),
                )];
                if let Some(id) = &cli.resource_id {
                    headers.push(("x-databricks-azure-workspace-resource-id".into(), id.clone()));
                }
                if let Some(management) = &cli.management {
                    let token = management.get().await?;
                    let token = token.expose().split_once(' ').map_or(token.expose(), |(_, t)| t);
                    headers
                        .push(("x-databricks-azure-sp-management-token".into(), token.to_owned()));
                }
                headers
            }
            Self::ExternalBrowser(session) => {
                let token = session.token().await?;
                vec![("authorization".into(), format!("Bearer {}", token.access_token.expose()))]
            }
            Self::Google(google) => {
                let (id_token, _) = (google.id_token)().await?;
                let mut headers =
                    vec![("authorization".to_owned(), format!("Bearer {}", id_token.expose()))];
                // Not being able to mint the GCP token is only logged.
                match (google.access_token)().await {
                    Ok((token, _)) => headers.push((
                        "x-databricks-gcp-sa-access-token".into(),
                        token.expose().to_owned(),
                    )),
                    Err(e) => tracing::warn!("Failed to refresh GCP credentials: {e}"),
                }
                headers
            }
        })
    }
}

#[async_trait]
impl RequestSigner for DatabricksAuth {
    async fn sign(&self, _request: &SignableRequest<'_>) -> Result<Vec<(String, String)>> {
        self.headers().await
    }
}

/// `azure_service_principal`: tokens of `{aad}{tenant}/oauth2/token` for the
/// workspace (`effective_azure_login_app_id`) and for the service
/// management endpoint, each requested with `scope` (the configured scopes,
/// `all-apis` by default) and `resource`.
fn azure_service_principal(
    config: &DatabricksConfig,
    host: Option<&str>,
    tenant: Option<String>,
    id: &str,
    secret: &str,
) -> Result<DatabricksAuth> {
    // `Config.environment`: without a host, `azure_workspace_resource_id`
    // picks the public Azure cloud; otherwise the host's DNS zone decides and
    // a non-Azure environment (AWS by default) has no `azure_environment`, so
    // Python's `cfg.arm_environment.active_directory_endpoint` raises.
    let host = host.filter(|h| !h.is_empty());
    let environment = match host {
        None if config.azure_workspace_resource_id.as_deref().is_some_and(|r| !r.is_empty()) => {
            Some((
                AZURE_LOGIN_APP_ID,
                "https://login.microsoftonline.com/",
                "https://management.core.windows.net/",
            ))
        }
        _ => azure_environment(host.unwrap_or_default()),
    };
    let Some((app_id, aad, management_endpoint)) = environment else {
        return Err(Error::Config(
            "'NoneType' object has no attribute 'active_directory_endpoint'".into(),
        ));
    };
    let tenant = tenant.ok_or_else(|| {
        Error::Config("azure-client-secret auth needs azure_tenant_id (ARM_TENANT_ID)".into())
    })?;
    let aad = config.azure_aad_endpoint.as_deref().unwrap_or(aad);
    let token_url = format!("{aad}{tenant}/oauth2/token");
    let secret = SecretString::new(secret);
    let scopes = config.scopes_string();
    let grant = |resource: &str| {
        ClientCredentials::new(
            PROVIDER,
            &token_url,
            id,
            &secret,
            false,
            &[("scope", &scopes), ("resource", resource)],
        )
    };
    Ok(DatabricksAuth::AzureServicePrincipal(Box::new(AzureServicePrincipal {
        workspace: grant(app_id)?,
        management: grant(management_endpoint)?,
        resource_id: config.azure_workspace_resource_id.clone().filter(|r| !r.is_empty()),
    })))
}

/// `MetadataServiceTokenSource`: `GET {url}` with the metadata version and
/// host headers, 10 seconds at most.
fn metadata_service(host: &str, url: &str) -> Result<LocalToken> {
    let (origin, path) = crate::oauth::split_url(url)?;
    let mut config = HttpConfig::new(origin);
    config.allow_insecure_http = url.starts_with("http://");
    config.timeout = Duration::from_secs(10);
    let http = Arc::new(
        HttpClient::new(PROVIDER, config)?
            .with_header("x-databricks-metadata-version", "1")?
            .with_signer(Arc::new(crate::oauth::StaticHeaders(vec![(
                "x-databricks-host".into(),
                host.to_owned(),
            )]))),
    );
    let token = Refreshing::new(move || {
        let http = Arc::clone(&http);
        let path = path.clone();
        Box::pin(async move {
            let reply: Value = http.get_json(&path).await?;
            let token = reply
                .get("access_token")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Parse("Metadata Service returned empty token".into()))?;
            let kind = reply
                .get("token_type")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Parse("Metadata Service returned empty token type".into()))?;
            let expires_on = match reply.get("expires_on") {
                Some(Value::Number(n)) => n.as_f64(),
                _ => None,
            }
            .ok_or_else(|| Error::Parse("Metadata Service returned invalid expiry".into()))?;
            Ok((SecretString::new(format!("{kind} {token}")), until_unix(expires_on)))
        }) as TokenFuture<'static>
    });
    Ok(LocalToken { name: "metadata-service", token, host: None })
}

/// `FileIdTokenSource.id_token`.
fn read_id_token_file(path: &str) -> Result<String> {
    if path.is_empty() {
        return Err(Error::Config("Missing path".into()));
    }
    let token = match std::fs::read_to_string(path) {
        Ok(text) => text.trim().to_owned(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(Error::Config(format!("File '{path}' does not exist")));
        }
        Err(e) => return Err(Error::Config(format!("Error reading token file: {e}"))),
    };
    if token.is_empty() {
        return Err(Error::Config(format!("File '{path}' is empty")));
    }
    Ok(token)
}

/// An ID token supplier: the token for an audience, `None` when there is
/// none (`get_oidc_token`).
type IdTokenSupplier = Arc<
    dyn Fn(
            String,
        )
            -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<Option<String>>> + Send>>
        + Send
        + Sync,
>;

/// A supplier of a token that is read synchronously (env-oidc, file-oidc).
fn sync_supplier(source: Arc<dyn Fn() -> Result<String> + Send + Sync>) -> IdTokenSupplier {
    Arc::new(move |_audience| {
        let token = source();
        Box::pin(async move {
            match token {
                Ok(t) => Ok(Some(t)),
                Err(e) => {
                    tracing::debug!("Failed to get OIDC token: {e}");
                    Ok(None)
                }
            }
        })
    })
}

/// `GitHubOIDCTokenSupplier`: `GET {ACTIONS_ID_TOKEN_REQUEST_URL}&audience=...`
/// with the request token; the `value` of the reply, `None` when the
/// variables are missing or the request fails.
fn github_supplier() -> IdTokenSupplier {
    Arc::new(|audience| {
        Box::pin(async move {
            let (Ok(token), Ok(url)) = (
                std::env::var("ACTIONS_ID_TOKEN_REQUEST_TOKEN"),
                std::env::var("ACTIONS_ID_TOKEN_REQUEST_URL"),
            ) else {
                return Ok(None);
            };
            let url = format!("{url}&audience={audience}");
            let client = reqwest::Client::new();
            let reply =
                client.get(&url).bearer_auth(token).timeout(Duration::from_secs(10)).send().await;
            let Ok(reply) = reply else { return Ok(None) };
            if !reply.status().is_success() {
                return Ok(None);
            }
            let bytes = reply.bytes().await.unwrap_or_default();
            let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            Ok(body.get("value").and_then(Value::as_str).map(str::to_owned))
        })
    })
}

/// `AzureDevOpsOIDCTokenSupplier`: `POST {collection}{project}/_apis/
/// distributedtask/hubs/{hub}/plans/{plan}/jobs/{job}/oidctoken` with the
/// pipeline's access token; the `oidcToken` of the reply. `None` (the
/// provider is skipped) when a `SYSTEM_*` variable is missing.
fn azure_devops_supplier() -> Option<IdTokenSupplier> {
    let var = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let access = var("SYSTEM_ACCESSTOKEN")?;
    let collection = var("SYSTEM_TEAMFOUNDATIONCOLLECTIONURI")?;
    let project = var("SYSTEM_TEAMPROJECTID")?;
    let plan = var("SYSTEM_PLANID")?;
    let job = var("SYSTEM_JOBID")?;
    let hub = var("SYSTEM_HOSTTYPE")?;
    let url = format!(
        "{collection}{project}/_apis/distributedtask/hubs/{hub}/plans/{plan}/jobs/{job}/oidctoken?api-version=7.2-preview.1"
    );
    Some(Arc::new(move |_audience| {
        let (url, access) = (url.clone(), access.clone());
        Box::pin(async move {
            let reply = reqwest::Client::new()
                .post(&url)
                .bearer_auth(access)
                .header("content-type", "application/json")
                .header("content-length", "0")
                .timeout(Duration::from_secs(10))
                .send()
                .await;
            let reply = match reply {
                Ok(r) => r,
                Err(e) if e.is_timeout() => {
                    return Err(Error::Timeout(Duration::from_secs(10)));
                }
                Err(e) => {
                    tracing::debug!("Azure DevOps OIDC token request failed: {e}");
                    return Ok(None);
                }
            };
            if !reply.status().is_success() {
                return Ok(None);
            }
            let bytes = reply.bytes().await.unwrap_or_default();
            let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            Ok(body.get("oidcToken").and_then(Value::as_str).map(str::to_owned))
        })
    }))
}

/// `_oidc_credentials_provider`: the ID token for the audience
/// (`token_audience`, else the host metadata's, else the token endpoint);
/// skipped when there is none; otherwise the token exchange of
/// `DatabricksOidcTokenSource` (RFC 8693), asking for the ID token again on
/// every refresh.
async fn oidc(
    config: &DatabricksConfig,
    host: &str,
    name: &'static str,
    supplier: IdTokenSupplier,
) -> Result<Option<DatabricksAuth>> {
    let endpoints = oidc_endpoints(config, host).await.map_err(|e| failed(name, &e))?;
    let audience = match &config.token_audience {
        Some(audience) => audience.clone(),
        None => host_metadata(config, host)
            .await
            .map_err(|e| failed(name, &e))?
            .token_audience
            .unwrap_or_else(|| endpoints.token_endpoint.clone()),
    };
    if supplier(audience.clone()).await.map_err(|e| failed(name, &e))?.is_none() {
        return Ok(None);
    }
    let scopes = config.scopes_string();
    let grant = ClientCredentials::new(
        PROVIDER,
        &endpoints.token_endpoint,
        config.client_id.as_deref().unwrap_or(""),
        &SecretString::new(""),
        false,
        &[("scope", &scopes)],
    )
    .map_err(|e| failed(name, &e))?
    .with_dynamic(Arc::new(move || {
        let (supplier, audience) = (Arc::clone(&supplier), audience.clone());
        Box::pin(async move {
            let token = supplier(audience)
                .await?
                .ok_or_else(|| Error::Config("the OIDC token supplier returned no token".into()))?;
            Ok(vec![
                ("subject_token_type".into(), "urn:ietf:params:oauth:token-type:jwt".into()),
                ("subject_token".into(), token),
                ("grant_type".into(), "urn:ietf:params:oauth:grant-type:token-exchange".into()),
            ])
        })
    }));
    Ok(Some(DatabricksAuth::OAuth(Box::new(OAuthToken { name, grant }))))
}

/// `github_oidc_azure`: a GitHub Actions ID token for
/// `api://AzureADTokenExchange` used as the client assertion of the Azure
/// app `azure_client_id` at `{aad}{tenant}/oauth2/token` (the tenant found
/// from the workspace's Entra ID endpoint when not configured).
async fn github_oidc_azure(
    config: &DatabricksConfig,
    host: &str,
    client_id: &str,
) -> Result<Option<DatabricksAuth>> {
    if std::env::var_os("ACTIONS_ID_TOKEN_REQUEST_TOKEN").is_none() {
        return Ok(None);
    }
    let Some((app_id, aad, _)) = azure_environment(host) else { return Ok(None) };
    let aad = config.azure_aad_endpoint.clone().unwrap_or_else(|| aad.to_owned());
    let tenant = match &config.azure_tenant_id {
        Some(tenant) => tenant.clone(),
        None => match azure_entra_endpoints(host).await? {
            Some(endpoints) => endpoints
                .token_endpoint
                .replace(&aad, "")
                .split('/')
                .next()
                .unwrap_or_default()
                .to_owned(),
            None => return Ok(None),
        },
    };
    let Some(id_token) = github_supplier()("api://AzureADTokenExchange".into()).await? else {
        return Ok(None);
    };
    let scopes = config.scopes_string();
    let grant = ClientCredentials::new(
        PROVIDER,
        &format!("{aad}{tenant}/oauth2/token"),
        client_id,
        &SecretString::new(""),
        true,
        &[
            ("scope", &scopes),
            ("client_assertion_type", "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"),
            ("resource", app_id),
            ("client_assertion", &id_token),
        ],
    )?;
    Ok(Some(DatabricksAuth::OAuth(Box::new(OAuthToken { name: "github-oidc-azure", grant }))))
}

/// `AzureCliTokenSource`: `az account get-access-token --resource R
/// --output json` (`--subscription`, `--tenant` unless the CLI is logged in
/// with a managed identity), refreshed when it expires.
struct AzureCli {
    az: PathBuf,
    args: Vec<String>,
}

impl AzureCli {
    async fn new(
        az: &Path,
        resource: &str,
        subscription: Option<&str>,
        tenant: Option<&str>,
    ) -> Self {
        let mut args: Vec<String> =
            ["account", "get-access-token", "--resource", resource, "--output", "json"]
                .iter()
                .map(|s| (*s).to_owned())
                .collect();
        if let Some(subscription) = subscription {
            args.extend(["--subscription".into(), subscription.to_owned()]);
        }
        if let Some(tenant) = tenant.filter(|t| !t.is_empty())
            && !azure_cli_managed_identity(az).await
        {
            args.extend(["--tenant".into(), tenant.to_owned()]);
        }
        Self { az: az.to_path_buf(), args }
    }

    /// `(token_type, access_token, lifetime)`; `Err(None)` when `az` could
    /// not be started (`OSError`).
    async fn fetch(&self) -> std::result::Result<(String, SecretString, Duration), Option<Error>> {
        let out = run_cli(&self.az, &self.args, None, &[], None).await.map_err(|_| None)?;
        if out.code != Some(0) {
            let stdout = out.stdout.trim();
            let message = if stdout.is_empty() { out.stderr.trim() } else { stdout };
            return Err(Some(Error::Config(format!("cannot get access token: {message}"))));
        }
        let it: Value = serde_json::from_str(&out.stdout)
            .map_err(|e| Some(Error::Parse(format!("cannot unmarshal CLI result: {e}"))))?;
        let field = |k: &str| {
            it.get(k)
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| Some(Error::Parse(format!("cannot unmarshal CLI result: '{k}'"))))
        };
        let expiry = parse_cli_expiry(&field("expiresOn")?).map_err(Some)?;
        Ok((field("tokenType")?, SecretString::new(field("accessToken")?), until_naive(expiry)))
    }

    fn refreshing(self: Arc<Self>) -> Refreshing {
        Refreshing::new(move || {
            let cli = Arc::clone(&self);
            Box::pin(async move {
                let (kind, token, lifetime) = cli.fetch().await.map_err(|e| {
                    e.unwrap_or_else(|| Error::Config("cannot run the Azure CLI".into()))
                })?;
                Ok((SecretString::new(format!("{kind} {}", token.expose())), lifetime))
            })
        })
    }
}

/// `__is_cli_using_managed_identity`: `az account show` reports a managed
/// identity.
async fn azure_cli_managed_identity(az: &Path) -> bool {
    let args: Vec<String> =
        ["account", "show", "--output", "json"].iter().map(|s| (*s).to_owned()).collect();
    let Ok(out) = run_cli(az, &args, None, &[], None).await else { return false };
    if out.code != Some(0) {
        return false;
    }
    let Ok(v) = serde_json::from_str::<Value>(&out.stdout) else { return false };
    let user = v.get("user");
    user.and_then(|u| u.get("type")).and_then(Value::as_str) == Some("servicePrincipal")
        && matches!(
            user.and_then(|u| u.get("name")).and_then(Value::as_str),
            Some("systemAssignedIdentity" | "userAssignedIdentity")
        )
}

/// `AzureCliTokenSource.for_resource`: with the subscription of
/// `azure_workspace_resource_id` first, then without.
async fn azure_cli_for_resource(
    config: &DatabricksConfig,
    az: &Path,
    resource: &str,
    tenant: Option<&str>,
) -> std::result::Result<(AzureCli, (String, SecretString, Duration)), Option<Error>> {
    let subscription = config
        .azure_workspace_resource_id
        .as_deref()
        .filter(|r| !r.is_empty())
        .and_then(|r| r.split('/').nth(2).map(str::to_owned));
    if let Some(subscription) = subscription {
        let cli = AzureCli::new(az, resource, Some(&subscription), tenant).await;
        match cli.fetch().await {
            Ok(token) => return Ok((cli, token)),
            Err(None) => {
                tracing::warn!("Failed to get token for subscription. Using resource only token.");
            }
            Err(Some(e)) => return Err(Some(e)),
        }
    }
    let cli = AzureCli::new(az, resource, None, tenant).await;
    let token = cli.fetch().await?;
    Ok((cli, token))
}

/// The claims of a JWT.
fn jwt_claims(token: &str) -> Option<Value> {
    use base64::Engine as _;
    let payload = token.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// `azure_cli`: Azure CLI tokens for the workspace, and for service
/// principals (tokens without `upn`) a service management token.
async fn azure_cli_auth(
    config: &DatabricksConfig,
    host: Option<&str>,
) -> Result<Option<DatabricksAuth>> {
    let Some((app_id, _, management_endpoint)) = azure_environment(host.unwrap_or_default()) else {
        return Ok(None);
    };
    let tenant = load_azure_tenant_id(config, host).await?;
    let Some(az) = which("az").or_else(|| which("az.cmd")) else {
        tracing::debug!(
            "Most likely Azure CLI is not installed. See \
             https://docs.microsoft.com/en-us/cli/azure/?view=azure-cli-latest for details"
        );
        return Ok(None);
    };
    let (cli, (_, token, _)) =
        match azure_cli_for_resource(config, &az, app_id, tenant.as_deref()).await {
            Ok(found) => found,
            Err(e) => {
                tracing::debug!("skipping Azure CLI auth: {e:?}");
                return Ok(None);
            }
        };
    let human = jwt_claims(token.expose()).is_some_and(|c| c.get("upn").is_some());
    let management = if human {
        None
    } else {
        match azure_cli_for_resource(config, &az, management_endpoint, tenant.as_deref()).await {
            Ok((cli, _)) => Some(Arc::new(cli).refreshing()),
            Err(e) => {
                tracing::debug!("Not including service management token in headers: {e:?}");
                None
            }
        }
    };
    Ok(Some(DatabricksAuth::AzureCli(Box::new(AzureCliAuth {
        workspace: Arc::new(cli).refreshing(),
        management,
        resource_id: config.azure_workspace_resource_id.clone().filter(|r| !r.is_empty()),
    }))))
}

/// The tokens of `azure-cli`.
#[derive(Debug)]
pub struct AzureCliAuth {
    workspace: Refreshing,
    management: Option<Refreshing>,
    resource_id: Option<String>,
}

/// `CliVersion`: `(-1, -1, -1)` when unknown.
type CliVersion = (i64, i64, i64);

/// `_find_executable`: the first file of that name in `PATH` that is not
/// the legacy Python CLI (files under 1 MiB holding its entry point).
fn find_executable(name: &str) -> std::result::Result<PathBuf, String> {
    let mut error = "Most likely the Databricks CLI is not installed".to_owned();
    let path = std::env::var_os("PATH").unwrap_or_default();
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(name);
        let candidate = std::fs::canonicalize(&candidate).unwrap_or(candidate);
        let Ok(meta) = std::fs::metadata(&candidate) else { continue };
        if !meta.is_file() {
            continue;
        }
        if meta.len() < 1024 * 1024 {
            let Ok(content) = std::fs::read(&candidate) else { continue };
            let marker = b"from databricks_cli.cli import ";
            if content.windows(marker.len()).any(|w| w == marker) {
                error = "Databricks CLI version <0.100.0 detected".into();
                continue;
            }
        }
        return Ok(candidate);
    }
    Err(error)
}

/// `CliTokenSource._parse_expiry`: the fraction and `Z` dropped, read as a
/// naive time.
fn parse_cli_expiry(expiry: &str) -> Result<chrono::NaiveDateTime> {
    let trimmed = expiry.trim_end_matches('Z');
    let trimmed = trimmed.split('.').next().unwrap_or(trimmed);
    chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S")
        .or_else(|_| chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M:%S"))
        .map_err(|e| Error::Parse(format!("cannot unmarshal CLI result: {e}")))
}

/// Seconds from local now until a naive local time.
fn until_naive(expiry: chrono::NaiveDateTime) -> Duration {
    let now = chrono::Local::now().naive_local();
    (expiry - now).to_std().unwrap_or(Duration::ZERO)
}

/// The scopes of a JWT's `scope` claim, or `None` when it is not a JWT or
/// has no such claim.
fn jwt_scopes(token: &str) -> Option<std::collections::BTreeSet<String>> {
    use base64::Engine as _;
    let payload = token.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .ok()?;
    let claims: Value = serde_json::from_slice(&bytes).ok()?;
    match claims.get("scope")? {
        Value::String(s) => Some(s.split_whitespace().map(str::to_owned).collect()),
        Value::Array(items) => Some(
            items.iter().map(|i| i.as_str().map_or_else(|| i.to_string(), str::to_owned)).collect(),
        ),
        _ => None,
    }
}

/// `databricks_cli`: `databricks auth token --profile P` (CLI 0.207.1 and
/// later) or `--host H`, with `--force-refresh` from CLI 0.296.0.
async fn databricks_cli(config: &DatabricksConfig, host: &str) -> Result<Option<LocalToken>> {
    let cli = match config.databricks_cli_path.as_deref() {
        None => match find_executable("databricks") {
            Ok(path) => path,
            Err(e) if cfg!(windows) => match find_executable("databricks.exe") {
                Ok(path) => path,
                Err(_) => {
                    tracing::debug!("{e}");
                    return Ok(None);
                }
            },
            Err(e) => {
                tracing::debug!("{e}");
                return Ok(None);
            }
        },
        Some(path) if !path.contains('/') => match find_executable(path) {
            Ok(path) => path,
            Err(e) => {
                tracing::debug!("{e}");
                return Ok(None);
            }
        },
        Some(path) => PathBuf::from(path),
    };
    let version: CliVersion = match run_cli(
        &cli,
        &["version".into(), "--output".into(), "json".into()],
        None,
        &[],
        Some(Duration::from_secs(5)),
    )
    .await
    {
        Ok(out) if out.code == Some(0) => serde_json::from_str::<Value>(&out.stdout)
            .ok()
            .and_then(|v| {
                let n = |k: &str| {
                    v.get(k).and_then(|x| x.as_i64().or_else(|| x.as_str()?.parse().ok()))
                };
                Some((n("Major")?, n("Minor")?, n("Patch")?))
            })
            .unwrap_or((-1, -1, -1)),
        _ => (-1, -1, -1),
    };
    let mut args: Vec<String> = vec!["auth".into(), "token".into()];
    match &config.profile {
        Some(profile) if version >= (0, 207, 1) => {
            args.extend(["--profile".into(), profile.clone()]);
        }
        _ => args.extend(["--host".into(), host.to_owned()]),
    }
    if version >= (0, 296, 0) {
        args.push("--force-refresh".into());
    }
    let requested = config.scopes.clone();
    let explicit = config.auth_type.as_deref() == Some("databricks-cli");
    let fetch = move || {
        let cli = cli.clone();
        let args = args.clone();
        let requested = requested.clone();
        Box::pin(async move {
            let out = run_cli(&cli, &args, None, &[], None).await.map_err(|e| match e {
                CliError::Start(e) => Error::Config(format!("cannot get access token: {e}")),
                CliError::Timeout => Error::Config("cannot get access token: timeout".into()),
            })?;
            if out.code != Some(0) {
                let message: Vec<&str> = [out.stdout.trim(), out.stderr.trim()]
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect();
                return Err(Error::Config(format!(
                    "cannot get access token: {}",
                    message.join("\n")
                )));
            }
            let reply: Value = serde_json::from_str(&out.stdout)
                .map_err(|e| Error::Parse(format!("cannot unmarshal CLI result: {e}")))?;
            let field = |k: &str| {
                reply
                    .get(k)
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Parse(format!("cannot unmarshal CLI result: '{k}'")))
            };
            let token = field("access_token")?;
            let kind = field("token_type")?;
            let expiry = parse_cli_expiry(field("expiry")?)?;
            if let Some(requested) = &requested
                && let Some(mut scopes) = jwt_scopes(token)
            {
                scopes.remove("offline_access");
                let wanted: std::collections::BTreeSet<String> =
                    requested.iter().filter(|s| *s != "offline_access").cloned().collect();
                if scopes != wanted {
                    return Err(Error::InvalidInput(format!(
                        "Token issued by Databricks CLI has scopes {} which do not match the \
                         configured scopes {}. Please re-authenticate with the desired scopes by \
                         running `databricks auth login` with the --scopes flag.Scopes default \
                         to all-apis.",
                        py_list(&scopes),
                        py_list(&wanted)
                    )));
                }
            }
            Ok((SecretString::new(format!("{kind} {token}")), until_naive(expiry)))
        }) as TokenFuture<'static>
    };
    let token = Refreshing::new(fetch);
    match token.get().await {
        Ok(_) => Ok(Some(LocalToken { name: "databricks-cli", token, host: None })),
        Err(Error::Config(message)) if message.contains("databricks OAuth is not") => Ok(None),
        Err(e @ Error::InvalidInput(_)) => {
            if explicit {
                Err(e)
            } else {
                tracing::warn!("Databricks CLI token scope mismatch, skipping: {e}");
                Ok(None)
            }
        }
        Err(e) => Err(e),
    }
}

/// Python's `str(sorted(list_of_str))`.
fn py_list(items: &std::collections::BTreeSet<String>) -> String {
    let quoted: Vec<String> = items.iter().map(|s| format!("'{s}'")).collect();
    format!("[{}]", quoted.join(", "))
}

/// `ModelServingAuthProvider`: in a model serving container
/// (`IS_IN_DB_MODEL_SERVING_ENV` or `IS_IN_DATABRICKS_MODEL_SERVING_ENV` is
/// `"true"` and the token file exists), the file's
/// `OAUTH_TOKEN[0].oauthTokenValue`, read again every 300 seconds.
async fn model_serving(host: Option<&str>) -> Option<LocalToken> {
    let flag = std::env::var("IS_IN_DB_MODEL_SERVING_ENV")
        .ok()
        .filter(|v| !v.is_empty())
        .or_else(|| {
            std::env::var("IS_IN_DATABRICKS_MODEL_SERVING_ENV").ok().filter(|v| !v.is_empty())
        })
        .unwrap_or_else(|| "false".into());
    let path = match std::env::var("SERVING_CREDENTIALS_DIR").map(|d| d.trim().to_owned()) {
        Ok(dir) if !dir.is_empty() => Path::new(&dir).join("model-dependencies-oauth-token"),
        _ => PathBuf::from(MODEL_SERVING_TOKEN_PATH),
    };
    if flag != "true" || !path.is_file() {
        return None;
    }
    let read = |path: &Path| -> Result<String> {
        let text = std::fs::read_to_string(path).map_err(|e| Error::Config(e.to_string()))?;
        let value: Value = serde_json::from_str(&text).map_err(|e| Error::Parse(e.to_string()))?;
        value
            .pointer("/OAUTH_TOKEN/0/oauthTokenValue")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| Error::Parse("no OAUTH_TOKEN[0].oauthTokenValue".into()))
    };
    let fetch = move || {
        let path = path.clone();
        Box::pin(async move {
            let token = match read(&path) {
                Ok(token) => token,
                Err(e) => {
                    tracing::warn!(
                        "Unable to read oauth token on first attmept in Model Serving Environment: {e}"
                    );
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    read(&path).map_err(|_| {
                        Error::Config(
                            "Unable to read OAuth credentials from the file mounted in Databricks \
                             Model Serving"
                                .into(),
                        )
                    })?
                }
            };
            // `refresh_duration`, plus the cache's 40 s margin.
            Ok((SecretString::new(format!("Bearer {token}")), Duration::from_secs(340)))
        }) as TokenFuture<'static>
    };
    let token = Refreshing::new(fetch);
    if let Err(e) = token.get().await {
        tracing::warn!("Unable to get auth from Databricks Model Serving Environment: {e}");
        return None;
    }
    let found = std::env::var("DATABRICKS_MODEL_SERVING_HOST_URL")
        .ok()
        .filter(|h| !h.is_empty())
        .or_else(|| std::env::var("DB_MODEL_SERVING_HOST_URL").ok().filter(|h| !h.is_empty()));
    let host = match host {
        Some(_) => None,
        None => found,
    };
    Some(LocalToken { name: "model-serving", token, host })
}

/// The fields of a service account key that are used.
struct ServiceAccountKey {
    email: String,
    key_id: Option<String>,
    key: aws_lc_rs::signature::RsaKeyPair,
    token_uri: String,
}

impl ServiceAccountKey {
    fn parse(info: &Value) -> Result<Self> {
        let field = |k: &str| {
            info.get(k).and_then(Value::as_str).map(str::to_owned).ok_or_else(|| {
                Error::Config(format!(
                    "Service account info was not in the expected format, missing fields {k}."
                ))
            })
        };
        let pem = field("private_key")?;
        let body: String =
            pem.lines().filter(|l| !l.starts_with("-----")).collect::<Vec<_>>().concat();
        use base64::Engine as _;
        let der = base64::engine::general_purpose::STANDARD
            .decode(body.trim())
            .map_err(|_| Error::Config("the service account's private_key is not PEM".into()))?;
        let key = aws_lc_rs::signature::RsaKeyPair::from_pkcs8(&der).map_err(|_| {
            Error::Config("the service account's private_key is not an RSA PKCS#8 key".into())
        })?;
        Ok(Self {
            email: field("client_email")?,
            key_id: info.get("private_key_id").and_then(Value::as_str).map(str::to_owned),
            key,
            token_uri: field("token_uri")?,
        })
    }

    /// An RS256 JWT of `claims` (`google.auth.jwt.encode`).
    fn sign(&self, claims: &Value) -> Result<String> {
        use base64::Engine as _;
        use base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let header = match &self.key_id {
            Some(kid) => json!({"typ": "JWT", "alg": "RS256", "kid": kid}),
            None => json!({"typ": "JWT", "alg": "RS256"}),
        };
        let input = format!(
            "{}.{}",
            URL_SAFE_NO_PAD.encode(header.to_string()),
            URL_SAFE_NO_PAD.encode(claims.to_string())
        );
        let mut signature = vec![0; self.key.public_modulus_len()];
        self.key
            .sign(
                &aws_lc_rs::signature::RSA_PKCS1_SHA256,
                &aws_lc_rs::rand::SystemRandom::new(),
                input.as_bytes(),
                &mut signature,
            )
            .map_err(|_| Error::Config("signing the service account assertion failed".into()))?;
        Ok(format!("{input}.{}", URL_SAFE_NO_PAD.encode(signature)))
    }

    /// The claims of an assertion that expires in an hour.
    fn claims(&self, extra: (&str, &str)) -> Result<Value> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(|_| Error::Config("the system clock is before 1970".into()))?
            .as_secs();
        let mut claims = json!({
            "iat": now, "exp": now + 3600, "iss": self.email, "aud": GOOGLE_TOKEN_ENDPOINT,
        });
        claims[extra.0] = Value::String(extra.1.to_owned());
        Ok(claims)
    }
}

/// `google_credentials`: an ID token for the host from the service account
/// key (`IDTokenCredentials`, `id_token_jwt_grant`) on every request, and a
/// GCP access token (`cloud-platform` and `compute` scopes).
fn google_credentials(host: &str, credentials: &str) -> Result<GoogleAuth> {
    let text = if Path::new(credentials).is_file() {
        std::fs::read_to_string(credentials).map_err(|e| Error::Config(e.to_string()))?
    } else {
        credentials.to_owned()
    };
    let info: Value = serde_json::from_str(&text)
        .map_err(|_| Error::Config("the Google credentials are not valid JSON".into()))?;
    let key = Arc::new(ServiceAccountKey::parse(&info)?);
    let (http, path) = client_for(PROVIDER, &key.token_uri)?;
    let http = Arc::new(http);
    let grant = move |claim: (&'static str, String), field: &'static str| {
        let key = Arc::clone(&key);
        let http = Arc::clone(&http);
        let path = path.clone();
        Box::new(move || {
            let key = Arc::clone(&key);
            let http = Arc::clone(&http);
            let path = path.clone();
            let claim = claim.clone();
            Box::pin(async move {
                let assertion = key.sign(&key.claims((claim.0, &claim.1))?)?;
                let reply: Value = http
                    .post_form(
                        &path,
                        &[
                            ("assertion", assertion.as_str()),
                            ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
                        ],
                    )
                    .await?;
                let token = reply
                    .get(field)
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Parse(format!("No {field} in response.")))?;
                Ok((SecretString::new(token), Duration::from_secs(3600)))
            }) as TokenFuture<'static>
        }) as Box<dyn Fn() -> TokenFuture<'static> + Send + Sync>
    };
    Ok(GoogleAuth {
        id_token: grant(("target_audience", host.to_owned()), "id_token"),
        access_token: grant(("scope", GCP_SCOPES.to_owned()), "access_token"),
    })
}

/// `google_id`: Application Default Credentials impersonate the service
/// account through the IAM Credentials API (`generateIdToken` for the host
/// with the email included, `generateAccessToken` for the GCP scopes).
fn google_id(host: &str, account: &str) -> Result<GoogleAuth> {
    let source: Arc<dyn langchain_http::TokenSource> =
        Arc::new(langchain_google_vertexai::GoogleCredentials::application_default()?);
    let http = Arc::new(
        HttpClient::new(PROVIDER, HttpConfig::new("https://iamcredentials.googleapis.com"))?
            .with_token_source("authorization", "Bearer ", source),
    );
    let base = format!("/v1/projects/-/serviceAccounts/{account}");
    let call = move |suffix: &'static str, body: Value, field: &'static str| {
        let http = Arc::clone(&http);
        let path = format!("{base}{suffix}");
        Box::new(move || {
            let http = Arc::clone(&http);
            let path = path.clone();
            let body = body.clone();
            Box::pin(async move {
                let reply: Value = http.post_json(&path, &body).await?;
                let token = reply
                    .get(field)
                    .and_then(Value::as_str)
                    .ok_or_else(|| Error::Parse(format!("No {field} in the IAM response")))?;
                Ok((SecretString::new(token), Duration::from_secs(3600)))
            }) as TokenFuture<'static>
        }) as Box<dyn Fn() -> TokenFuture<'static> + Send + Sync>
    };
    Ok(GoogleAuth {
        id_token: call(
            ":generateIdToken",
            json!({"audience": host, "delegates": null, "includeEmail": true}),
            "token",
        ),
        access_token: call(
            ":generateAccessToken",
            json!({
                "delegates": null,
                "scope": GCP_SCOPES.split(' ').collect::<Vec<_>>(),
                "lifetime": "3600s",
            }),
            "accessToken",
        ),
    })
}

impl SessionCredentials {
    /// The token, refreshed with the refresh token when it expires within
    /// 40 seconds (`SessionCredentials.refresh`).
    async fn token(&self) -> Result<SessionToken> {
        let mut state = self.state.lock().await;
        let expired = state.expiry.is_some_and(|e| {
            e - chrono::TimeDelta::seconds(40) < chrono::Local::now().naive_local()
        });
        if !expired {
            return Ok(state.clone());
        }
        let refresh = state.refresh_token.clone().ok_or_else(|| {
            Error::Config("oauth2: token expired and refresh token is not set".into())
        })?;
        let mut fields = vec![
            ("grant_type".to_owned(), "refresh_token".to_owned()),
            ("refresh_token".to_owned(), refresh.expose().to_owned()),
        ];
        self.client_fields(&mut fields);
        let token = self.retrieve(&fields, self.microsoft).await?;
        *state = token;
        Ok(state.clone())
    }

    fn client_fields(&self, fields: &mut Vec<(String, String)>) {
        if !self.client_id.is_empty() {
            fields.push(("client_id".into(), self.client_id.clone()));
        }
        if let Some(secret) = self.client_secret.as_ref().filter(|s| !s.expose().is_empty()) {
            fields.push(("client_secret".into(), secret.expose().to_owned()));
        }
    }

    /// `retrieve_token` with `Origin: {redirect_url}` when `origin`.
    async fn retrieve(&self, fields: &[(String, String)], origin: bool) -> Result<SessionToken> {
        let http = if origin {
            self.http.clone().with_header("origin", REDIRECT_URL)?
        } else {
            self.http.clone()
        };
        let form: Vec<(&str, &str)> =
            fields.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let reply: Value = http.post_form(&self.path, &form).await?;
        let (kind, token, lifetime) = parse_token_reply(&reply)?;
        let expiry = chrono::Local::now().naive_local()
            + chrono::TimeDelta::from_std(lifetime).unwrap_or_default();
        Ok(SessionToken {
            access_token: token,
            token_type: kind,
            refresh_token: reply
                .get("refresh_token")
                .and_then(Value::as_str)
                .map(SecretString::new),
            expiry: Some(expiry),
        })
    }

    /// `TokenCache.save`: `{"token": {...}}` with mode 0600 on Unix.
    fn save(&self, token: &SessionToken) {
        let mut raw = serde_json::Map::new();
        raw.insert("access_token".into(), token.access_token.expose().into());
        raw.insert("token_type".into(), token.token_type.clone().into());
        if let Some(expiry) = token.expiry {
            raw.insert("expiry".into(), expiry.format("%Y-%m-%dT%H:%M:%S%.6f").to_string().into());
        }
        if let Some(refresh) = &token.refresh_token {
            raw.insert("refresh_token".into(), refresh.expose().into());
        }
        let text = json!({"token": raw}).to_string();
        if let Some(dir) = self.cache_file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        if std::fs::write(&self.cache_file, text).is_ok() {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = std::fs::set_permissions(
                    &self.cache_file,
                    std::fs::Permissions::from_mode(0o600),
                );
            }
        }
    }
}

/// `TokenCache.filename`: `~/.config/databricks-sdk-py/oauth/{sha256}.json`
/// of the sorted JSON of host, client id, scopes and profile.
fn token_cache_file(host: &str, client_id: &str, scopes: &[String], profile: &str) -> PathBuf {
    // `json.dumps(key, sort_keys=True)` with Python's separators.
    let scopes: Vec<String> = scopes.iter().map(|s| py_json_str(s)).collect();
    let key = format!(
        "{{\"client_id\": {}, \"host\": {}, \"profile\": {}, \"scopes\": [{}]}}",
        py_json_str(client_id),
        py_json_str(host),
        py_json_str(profile),
        scopes.join(", ")
    );
    let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, key.as_bytes());
    let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_default();
    home.join(".config/databricks-sdk-py/oauth").join(format!("{hex}.json"))
}

/// A string as `json.dumps` writes it (`ensure_ascii=True`).
fn py_json_str(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || (c as u32) > 0x7e => {
                let mut buf = [0u16; 2];
                for unit in c.encode_utf16(&mut buf) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Random URL-safe text of `n` bytes (`secrets.token_urlsafe`).
fn token_urlsafe(n: usize) -> Result<String> {
    use aws_lc_rs::rand::SecureRandom as _;
    use base64::Engine as _;
    let mut bytes = vec![0u8; n];
    aws_lc_rs::rand::SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| Error::Config("no randomness available".into()))?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes))
}

/// `external_browser`: the cached token when it still works, else the
/// authorization code flow with PKCE through the browser and a server on
/// `localhost:8020`.
async fn external_browser(
    config: &DatabricksConfig,
    host: &str,
) -> Result<Option<SessionCredentials>> {
    let (client_id, client_secret, endpoints) = if let Some(id) = &config.client_id {
        (id.clone(), config.client_secret.clone(), Some(oidc_endpoints(config, host).await?))
    } else if let Some(id) = &config.azure_client_id {
        (id.clone(), config.azure_client_secret.clone(), azure_entra_endpoints(host).await?)
    } else {
        ("databricks-cli".to_owned(), None, Some(oidc_endpoints(config, host).await?))
    };
    let Some(endpoints) = endpoints else { return Ok(None) };
    let mut scopes = config.scopes();
    if !config.disable_oauth_refresh_token && !scopes.iter().any(|s| s == "offline_access") {
        scopes.push("offline_access".into());
    }
    let cache_file =
        token_cache_file(host, &client_id, &scopes, config.profile.as_deref().unwrap_or(""));
    let (http, path) = client_for(PROVIDER, &endpoints.token_endpoint)?;
    let session = |token: SessionToken| SessionCredentials {
        http: http.clone(),
        path: path.clone(),
        client_id: client_id.clone(),
        client_secret: client_secret.clone().map(SecretString::new),
        microsoft: endpoints.token_endpoint.contains("microsoft"),
        state: tokio::sync::Mutex::new(token),
        cache_file: cache_file.clone(),
    };
    if let Some(token) = load_cached(&cache_file) {
        let credentials = session(token);
        match credentials.token().await {
            Ok(_) => return Ok(Some(credentials)),
            Err(Error::Timeout(e)) => return Err(Error::Timeout(e)),
            Err(e) => tracing::warn!(
                "Failed to refresh cached token: {e}. Initiating new OAuth login flow"
            ),
        }
    }
    let state = token_urlsafe(16)?;
    let verifier = token_urlsafe(32)?;
    let challenge = {
        use base64::Engine as _;
        let digest = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA256, verifier.as_bytes());
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(digest.as_ref())
    };
    let query = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("response_type", "code")
        .append_pair("client_id", &client_id)
        .append_pair("redirect_uri", REDIRECT_URL)
        .append_pair("scope", &scopes.join(" "))
        .append_pair("state", &state)
        .append_pair("code_challenge", &challenge)
        .append_pair("code_challenge_method", "S256")
        .finish();
    let authorization_url = format!("{}?{query}", endpoints.authorization_endpoint);
    let listener = tokio::net::TcpListener::bind(("localhost", 8020))
        .await
        .map_err(|e| Error::Config(format!("cannot listen on localhost:8020: {e}")))?;
    tracing::info!("Opening {authorization_url} in a browser");
    open_browser(&authorization_url);
    let callback = accept_callback(&listener).await?;
    if let Some(error) = callback.get("error") {
        let description = callback.get("error_description").map_or("", String::as_str);
        return Err(Error::Config(format!("{error}: {description}")));
    }
    let (Some(code), Some(returned_state)) = (callback.get("code"), callback.get("state")) else {
        return Err(Error::Config("No code returned in callback".into()));
    };
    if *returned_state != state {
        return Err(Error::Config("state mismatch".into()));
    }
    let credentials = session(SessionToken {
        access_token: SecretString::new(""),
        token_type: "Bearer".into(),
        refresh_token: None,
        expiry: None,
    });
    let mut fields = vec![
        ("redirect_uri".to_owned(), REDIRECT_URL.to_owned()),
        ("grant_type".to_owned(), "authorization_code".to_owned()),
        ("code_verifier".to_owned(), verifier),
        ("code".to_owned(), code.clone()),
    ];
    credentials.client_fields(&mut fields);
    let token = match credentials.retrieve(&fields, false).await {
        Ok(token) => token,
        Err(e) if e.to_string().contains("AADSTS9002327") => {
            credentials.retrieve(&fields, true).await?
        }
        Err(e) => return Err(e),
    };
    credentials.save(&token);
    *credentials.state.lock().await = token;
    Ok(Some(credentials))
}

/// `get_azure_entra_id_workspace_endpoints`: the `location` of
/// `{host}/oidc/oauth2/v2.0/authorize`.
async fn azure_entra_endpoints(host: &str) -> Result<Option<OidcEndpoints>> {
    let (http, path) = client_for(PROVIDER, &format!("{host}/oidc/oauth2/v2.0/authorize"))?;
    let response = http.send_raw("GET", &path, None).await?;
    let location = response
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("location"))
        .map(|(_, v)| v.clone());
    Ok(location.map(|real| OidcEndpoints {
        token_endpoint: real.replace("/authorize", "/token"),
        authorization_endpoint: real,
    }))
}

/// `TokenCache.load`: the cached token, or `None` when the file is missing
/// or not valid.
fn load_cached(path: &Path) -> Option<SessionToken> {
    let raw: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    let token = raw.get("token")?;
    let expiry = token.get("expiry")?.as_str()?;
    let expiry = chrono::NaiveDateTime::parse_from_str(expiry, "%Y-%m-%dT%H:%M:%S%.f").ok()?;
    Some(SessionToken {
        access_token: SecretString::new(token.get("access_token")?.as_str()?),
        token_type: token.get("token_type")?.as_str()?.to_owned(),
        refresh_token: token.get("refresh_token").and_then(Value::as_str).map(SecretString::new),
        expiry: Some(expiry),
    })
}

/// `webbrowser.open_new`.
fn open_browser(url: &str) {
    let result = if cfg!(windows) {
        std::process::Command::new("rundll32").args(["url.dll,FileProtocolHandler", url]).spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(url).spawn()
    } else {
        std::process::Command::new("xdg-open").arg(url).spawn()
    };
    if let Err(e) = result {
        tracing::warn!("cannot open a browser: {e}");
    }
}

/// `_OAuthCallback.do_GET` for one request: the query parameters.
async fn accept_callback(
    listener: &tokio::net::TcpListener,
) -> Result<std::collections::HashMap<String, String>> {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
    let (mut stream, _) =
        listener.accept().await.map_err(|e| Error::Config(format!("callback: {e}")))?;
    let mut buffer = vec![0u8; 16 * 1024];
    let mut read = 0;
    while read < buffer.len() {
        let n = stream
            .read(&mut buffer[read..])
            .await
            .map_err(|e| Error::Config(format!("callback: {e}")))?;
        read += n;
        if n == 0 || buffer[..read].windows(4).any(|w| w == b"\r\n\r\n") {
            break;
        }
    }
    let request = String::from_utf8_lossy(&buffer[..read]);
    let target = request.lines().next().and_then(|l| l.split_whitespace().nth(1)).unwrap_or("");
    let parts: Vec<&str> = target.split('?').collect();
    if parts.len() != 2 {
        let _ = stream.write_all(b"HTTP/1.0 400 Missing Query\r\nContent-Length: 0\r\n\r\n").await;
        return Err(Error::Config("No data received in callback".into()));
    }
    let query: std::collections::HashMap<String, String> =
        url::form_urlencoded::parse(parts[1].as_bytes()).into_owned().collect();
    let reply: &[u8] = if query.contains_key("error") {
        b"HTTP/1.0 400 Bad Request\r\nContent-Length: 0\r\n\r\n"
    } else {
        b"HTTP/1.0 200 OK\r\nContent-type: text/html\r\n\r\nYou can close this tab."
    };
    let _ = stream.write_all(reply).await;
    Ok(query)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn reads_profiles_and_hosts() {
        let text = "[DEFAULT]\nhost = adb-1.azuredatabricks.net/\ntoken = dapi1\n[other]\nhost=h\n";
        let keys = read_profile(text, "DEFAULT");
        assert_eq!(normalize_host(&keys[0].1), "https://adb-1.azuredatabricks.net");
        assert_eq!(keys[1], ("token".to_owned(), "dapi1".to_owned()));
        assert_eq!(read_profile(text, "other")[0].1, "h");
    }
}
