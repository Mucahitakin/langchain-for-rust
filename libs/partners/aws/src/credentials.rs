//! AWS credentials resolved like botocore's default credential chain, which
//! `boto3.Session` uses: environment variables, assume-role profiles, web
//! identity, IAM Identity Center (SSO), the shared credentials file,
//! `credential_process`, the config file, ECS/EKS container credentials and
//! the EC2 instance metadata service (IMDSv2, with the IMDSv1 fallback).
//!
//! Temporary credentials are refreshed by the provider that produced them,
//! 15 minutes before they expire (10 minutes at the latest), as botocore's
//! `RefreshableCredentials` does.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::{DateTime, SecondsFormat, Utc};
use langchain_core::utils::RetryPolicy;
use langchain_core::{Error, Result, SecretString};
use langchain_http::aws_sigv4::{AwsCredentials, SigV4Signer};
use langchain_http::{HttpClient, HttpConfig, RequestSigner, SignableRequest};
use serde_json::{Value, json};
use sha1::{Digest, Sha1};
use tokio::sync::Mutex;

/// Reads an environment variable (or a stand-in for one, such as a
/// workspace's `.env`).
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// The process environment as an [`EnvLookup`].
pub fn process_env() -> EnvLookup {
    Arc::new(|name: &str| std::env::var(name).ok())
}

/// RFC 3986 percent-encoding of everything but unreserved characters.
fn encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Refresh this long before expiry when possible.
const ADVISORY_REFRESH: Duration = Duration::from_secs(15 * 60);
/// Refresh this long before expiry no matter what.
const MANDATORY_REFRESH: Duration = Duration::from_secs(10 * 60);
/// SSO access tokens are refreshed this long before they expire.
const SSO_TOKEN_REFRESH_WINDOW: Duration = Duration::from_secs(15 * 60);
const ECS_HOST: &str = "http://169.254.170.2";
const IMDS_ENDPOINT: &str = "http://169.254.169.254/";
const IMDS_TOKEN_TTL: &str = "21600";

const PROVIDER: &str = "aws-credentials";

type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

/// Credentials with the time they expire, if they do.
#[derive(Clone)]
pub struct ResolvedCredentials {
    /// The credentials.
    pub credentials: AwsCredentials,
    /// When they expire; `None` for long-term credentials.
    pub expiry: Option<SystemTime>,
    /// The provider that found them, by botocore's method name, such as
    /// `env` or `assume-role`.
    pub method: &'static str,
}

impl fmt::Debug for ResolvedCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedCredentials")
            .field("access_key_id", &self.credentials.access_key_id())
            .field("expiry", &self.expiry)
            .field("method", &self.method)
            .finish()
    }
}

fn credential_error(message: impl Into<String>) -> Error {
    Error::Config(message.into())
}

/// Parses ISO 8601 times as botocore's `_parse_timestamp` reads them.
pub(crate) fn parse_time(text: &str) -> Option<SystemTime> {
    let text = text.trim();
    let normalized = if let Some(rest) = text.strip_suffix("UTC") {
        format!("{rest}Z")
    } else {
        text.to_owned()
    };
    if let Ok(time) = DateTime::parse_from_rfc3339(&normalized) {
        return Some(time.with_timezone(&Utc).into());
    }
    // Without a zone: UTC.
    chrono::NaiveDateTime::parse_from_str(&normalized, "%Y-%m-%dT%H:%M:%S%.f")
        .ok()
        .map(|t| t.and_utc().into())
}

fn format_time(time: SystemTime) -> String {
    DateTime::<Utc>::from(time).to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn now_secs() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Sections of an AWS INI file, as botocore's `raw_config_parse` reads
/// them: `#` and `;` start comments, and indented lines (nested values)
/// are skipped.
pub(crate) fn parse_ini(text: &str) -> HashMap<String, HashMap<String, String>> {
    let mut sections: HashMap<String, HashMap<String, String>> = HashMap::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        if line.starts_with([' ', '\t']) {
            continue;
        }
        let line = line.trim();
        if line.is_empty() || line.starts_with(['#', ';']) {
            continue;
        }
        if let Some(name) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            let name = name.trim().to_owned();
            sections.entry(name.clone()).or_default();
            current = Some(name);
            continue;
        }
        let Some(section) = &current else { continue };
        let Some((key, value)) = line.split_once(['=', ':']) else { continue };
        let value = value.trim();
        // Inline comments need whitespace before them, as in ConfigParser.
        let value = [" #", " ;", "\t#", "\t;"]
            .iter()
            .filter_map(|marker| value.find(marker))
            .min()
            .map_or(value, |at| value[..at].trim_end());
        if let Some(values) = sections.get_mut(section) {
            values.insert(key.trim().to_owned(), value.to_owned());
        }
    }
    sections
}

/// The profiles of the config and credentials files.
#[derive(Debug, Default, Clone)]
struct Profiles {
    /// `[profile x]` and `[default]` sections of the config file.
    config: HashMap<String, HashMap<String, String>>,
    /// `[sso-session x]` sections of the config file.
    sso_sessions: HashMap<String, HashMap<String, String>>,
    /// Sections of the credentials file.
    credentials: HashMap<String, HashMap<String, String>>,
}

impl Profiles {
    fn load(config: Option<&str>, credentials: Option<&str>) -> Self {
        let mut profiles = Self::default();
        if let Some(text) = config {
            for (name, values) in parse_ini(text) {
                if let Some(profile) = name.strip_prefix("profile ") {
                    profiles.config.insert(profile.trim().to_owned(), values);
                } else if let Some(session) = name.strip_prefix("sso-session ") {
                    profiles.sso_sessions.insert(session.trim().to_owned(), values);
                } else if name == "default" {
                    // `[profile default]` wins over `[default]`.
                    profiles.config.entry(name).or_insert(values);
                }
            }
        }
        if let Some(text) = credentials {
            profiles.credentials = parse_ini(text);
        }
        profiles
    }

    /// The profile as botocore's `full_config` has it: the config file's
    /// values, updated with the credentials file's.
    fn full(&self, name: &str) -> Option<HashMap<String, String>> {
        let config = self.config.get(name);
        let credentials = self.credentials.get(name);
        if config.is_none() && credentials.is_none() {
            return None;
        }
        let mut merged = config.cloned().unwrap_or_default();
        merged.extend(credentials.cloned().unwrap_or_default());
        Some(merged)
    }
}

/// Static keys of a profile section, or a partial-credentials error.
fn static_keys(
    values: &HashMap<String, String>,
    method: &'static str,
) -> Result<Option<ResolvedCredentials>> {
    let key = values.get("aws_access_key_id").filter(|v| !v.is_empty());
    let secret = values.get("aws_secret_access_key").filter(|v| !v.is_empty());
    match (key, secret) {
        (None, None) => Ok(None),
        (Some(_), None) => Err(credential_error(format!(
            "Partial credentials found in {method}, missing: aws_secret_access_key"
        ))),
        (None, Some(_)) => Err(credential_error(format!(
            "Partial credentials found in {method}, missing: aws_access_key_id"
        ))),
        (Some(key), Some(secret)) => {
            let mut credentials =
                AwsCredentials::new(key.clone(), SecretString::new(secret.clone()));
            if let Some(token) = values
                .get("aws_session_token")
                .or_else(|| values.get("aws_security_token"))
                .filter(|v| !v.is_empty())
            {
                credentials = credentials.with_session_token(SecretString::new(token.clone()));
            }
            Ok(Some(ResolvedCredentials { credentials, expiry: None, method }))
        }
    }
}

/// Credentials from a JSON document with `AccessKeyId`-style keys.
fn from_json(value: &Value, names: [&str; 4], method: &'static str) -> Result<ResolvedCredentials> {
    let field = |name: &str| value.get(name).and_then(Value::as_str).filter(|v| !v.is_empty());
    let (Some(key), Some(secret)) = (field(names[0]), field(names[1])) else {
        return Err(credential_error(format!("Invalid credentials returned by {method}")));
    };
    let mut credentials = AwsCredentials::new(key, SecretString::new(secret));
    if let Some(token) = field(names[2]) {
        credentials = credentials.with_session_token(SecretString::new(token));
    }
    let expiry = match value.get(names[3]) {
        Some(Value::String(text)) => parse_time(text),
        // GetRoleCredentials gives milliseconds since the epoch.
        Some(Value::Number(ms)) => ms.as_u64().map(|ms| UNIX_EPOCH + Duration::from_millis(ms)),
        _ => None,
    };
    Ok(ResolvedCredentials { credentials, expiry, method })
}

/// Splits a command line as botocore's `compat_shell_split`: POSIX rules,
/// or Windows rules on Windows.
pub(crate) fn shell_split(command: &str, windows: bool) -> Result<Vec<String>> {
    if !windows {
        return shlex::split(command)
            .ok_or_else(|| credential_error(format!("No closing quotation in {command:?}")));
    }
    // botocore's `_windows_shell_split`.
    let mut parts = Vec::new();
    let mut buffer = String::new();
    let (mut quoted, mut backslashes) = (false, 0usize);
    for c in command.chars() {
        match c {
            '\\' => backslashes += 1,
            '"' => {
                if backslashes > 0 {
                    buffer.push_str(&"\\".repeat(backslashes / 2));
                    if backslashes % 2 == 1 {
                        buffer.push('"');
                        backslashes = 0;
                        continue;
                    }
                    backslashes = 0;
                }
                quoted = !quoted;
            }
            ' ' | '\t' if !quoted => {
                buffer.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                if !buffer.is_empty() {
                    parts.push(std::mem::take(&mut buffer));
                }
            }
            c => {
                buffer.push_str(&"\\".repeat(backslashes));
                backslashes = 0;
                buffer.push(c);
            }
        }
    }
    if quoted {
        return Err(credential_error(format!("No closing quotation in string: {command}")));
    }
    buffer.push_str(&"\\".repeat(backslashes));
    if !buffer.is_empty() {
        parts.push(buffer);
    }
    Ok(parts)
}

/// One HTTP exchange of the credential providers.
struct Exchange<'a> {
    method: &'a str,
    url: &'a str,
    headers: Vec<(&'static str, String)>,
    body: Option<(&'static str, Vec<u8>)>,
    timeout: Duration,
    signer: Option<Arc<dyn RequestSigner>>,
}

async fn send(exchange: Exchange<'_>) -> Result<(Vec<u8>, HashMap<String, String>)> {
    let (scheme, rest) = exchange
        .url
        .split_once("://")
        .ok_or_else(|| credential_error(format!("invalid URL {}", exchange.url)))?;
    let (authority, path) = match rest.find('/') {
        Some(at) => (&rest[..at], &rest[at..]),
        None => (rest, "/"),
    };
    let mut config = HttpConfig::new(format!("{scheme}://{authority}"));
    config.timeout = exchange.timeout;
    config.connect_timeout = exchange.timeout;
    config.retry = RetryPolicy::none();
    // The metadata services are plain HTTP on link-local addresses.
    config.allow_insecure_http = true;
    let mut client = HttpClient::new(PROVIDER, config)?;
    for (name, value) in &exchange.headers {
        client = client.with_header(name, value)?;
    }
    if let Some(signer) = exchange.signer {
        client = client.with_signer(signer);
    }
    let body = exchange.body.map(|(kind, bytes)| (kind, Bytes::from(bytes)));
    let response = client.send_raw(exchange.method, path, body).await?;
    Ok((response.body.to_vec(), response.headers.into_iter().collect()))
}

fn status_of(error: &Error) -> Option<u16> {
    match error {
        Error::Provider { status, .. } => *status,
        _ => None,
    }
}

/// Text of the first `<tag>` element of an XML document, unescaped.
fn xml_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = start + xml[start..].find(&format!("</{tag}>"))?;
    Some(
        xml[start..end]
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&amp;", "&"),
    )
}

fn form(pairs: &[(&str, &str)]) -> Vec<u8> {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", encode(k), encode(v)))
        .collect::<Vec<_>>()
        .join("&")
        .into_bytes()
}

/// Which provider produced credentials, so that they can be refreshed by
/// the same one.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Source {
    Env,
    AssumeRole(String),
    WebIdentity(Option<String>),
    Sso(String),
    SharedFile(String),
    Process(String),
    ConfigFile(String),
    Container,
    Imds,
}

/// Resolves credentials like botocore's default chain.
#[derive(Clone)]
pub struct CredentialChain {
    env: EnvLookup,
    profile: Option<String>,
    region: String,
    windows: bool,
}

impl fmt::Debug for CredentialChain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CredentialChain")
            .field("profile", &self.profile)
            .field("region", &self.region)
            .finish_non_exhaustive()
    }
}

impl CredentialChain {
    /// A chain reading variables and files through `env` (`HOME` or
    /// `USERPROFILE` locate `~/.aws`). An explicit `profile`, as
    /// `boto3.Session(profile_name=...)` takes it, skips the environment
    /// variables; otherwise `AWS_PROFILE` (or `AWS_DEFAULT_PROFILE`, else
    /// `default`) names the profile. STS calls go to `region`.
    pub fn new(env: EnvLookup, profile: Option<String>, region: &str) -> Self {
        Self { env, profile, region: region.to_owned(), windows: cfg!(windows) }
    }

    fn var(&self, name: &str) -> Option<String> {
        (self.env)(name).filter(|v| !v.is_empty())
    }

    fn home(&self) -> Option<PathBuf> {
        self.var("HOME").or_else(|| self.var("USERPROFILE")).map(PathBuf::from)
    }

    fn expand(&self, path: &str) -> PathBuf {
        match (path.strip_prefix("~/").or_else(|| path.strip_prefix("~\\")), self.home()) {
            (Some(rest), Some(home)) => home.join(rest),
            _ => PathBuf::from(path),
        }
    }

    fn aws_file(&self, variable: &str, default: &str) -> Option<PathBuf> {
        match self.var(variable) {
            Some(path) => Some(self.expand(&path)),
            None => self.home().map(|home| home.join(".aws").join(default)),
        }
    }

    fn profiles(&self) -> Profiles {
        let read = |path: Option<PathBuf>| path.and_then(|p| std::fs::read_to_string(p).ok());
        Profiles::load(
            read(self.aws_file("AWS_CONFIG_FILE", "config")).as_deref(),
            read(self.aws_file("AWS_SHARED_CREDENTIALS_FILE", "credentials")).as_deref(),
        )
    }

    fn profile_name(&self) -> String {
        self.profile
            .clone()
            .or_else(|| self.var("AWS_PROFILE"))
            .or_else(|| self.var("AWS_DEFAULT_PROFILE"))
            .unwrap_or_else(|| "default".into())
    }

    /// The `region` of the profile in the shared files, as botocore's
    /// scoped config gives it.
    pub fn profile_region(&self) -> Option<String> {
        self.profiles()
            .full(&self.profile_name())
            .and_then(|profile| profile.get("region").cloned())
            .filter(|region| !region.trim().is_empty())
    }

    /// Runs the chain; `Ok(None)` when no provider has credentials.
    pub async fn resolve(&self) -> Result<Option<ResolvedCredentials>> {
        let profiles = self.profiles();
        let name = self.profile_name();
        if self.profile.is_some() && profiles.full(&name).is_none() {
            return Err(credential_error(format!(
                "The config profile ({name}) could not be found"
            )));
        }
        let full = profiles.full(&name).unwrap_or_default();
        let mut sources = Vec::new();
        if self.profile.is_none() {
            sources.push(Source::Env);
        }
        if full.contains_key("role_arn")
            && (full.contains_key("source_profile") || full.contains_key("credential_source"))
            && !full.contains_key("web_identity_token_file")
        {
            sources.push(Source::AssumeRole(name.clone()));
        }
        sources.push(Source::WebIdentity(Some(name.clone())));
        if full.contains_key("sso_start_url") || full.contains_key("sso_session") {
            sources.push(Source::Sso(name.clone()));
        }
        sources.push(Source::SharedFile(name.clone()));
        sources.push(Source::Process(name.clone()));
        sources.push(Source::ConfigFile(name.clone()));
        sources.push(Source::Container);
        sources.push(Source::Imds);
        for source in sources {
            if let Some(found) = self.load(&source, &profiles).await? {
                return Ok(Some(found));
            }
        }
        Ok(None)
    }

    async fn load(
        &self,
        source: &Source,
        profiles: &Profiles,
    ) -> Result<Option<ResolvedCredentials>> {
        match source {
            Source::Env => self.env_credentials(),
            Source::AssumeRole(name) => {
                let mut visited = HashSet::new();
                self.assume_role(name, profiles, &mut visited).await.map(Some)
            }
            Source::WebIdentity(name) => {
                let full = name.as_deref().and_then(|n| profiles.full(n)).unwrap_or_default();
                self.web_identity(&full).await
            }
            Source::Sso(name) => {
                let full = profiles.full(name).unwrap_or_default();
                self.sso(&full, profiles).await.map(Some)
            }
            Source::SharedFile(name) => match profiles.credentials.get(name) {
                Some(values) => static_keys(values, "shared-credentials-file"),
                None => Ok(None),
            },
            Source::Process(name) => {
                let full = profiles.full(name).unwrap_or_default();
                match full.get("credential_process") {
                    Some(command) => self.process(command).await.map(Some),
                    None => Ok(None),
                }
            }
            Source::ConfigFile(name) => match profiles.config.get(name) {
                Some(values) => static_keys(values, "config-file"),
                None => Ok(None),
            },
            Source::Container => self.container().await,
            Source::Imds => self.imds(profiles).await,
        }
    }

    fn env_credentials(&self) -> Result<Option<ResolvedCredentials>> {
        let key = self.var("AWS_ACCESS_KEY_ID");
        let secret = self.var("AWS_SECRET_ACCESS_KEY");
        let (key, secret) = match (key, secret) {
            (None, None) => return Ok(None),
            (Some(_), None) => {
                return Err(credential_error(
                    "Partial credentials found in env, missing: AWS_SECRET_ACCESS_KEY",
                ));
            }
            (None, Some(_)) => {
                return Err(credential_error(
                    "Partial credentials found in env, missing: AWS_ACCESS_KEY_ID",
                ));
            }
            (Some(key), Some(secret)) => (key, secret),
        };
        let mut credentials = AwsCredentials::new(key, SecretString::new(secret));
        if let Some(token) =
            self.var("AWS_SESSION_TOKEN").or_else(|| self.var("AWS_SECURITY_TOKEN"))
        {
            credentials = credentials.with_session_token(SecretString::new(token));
        }
        let expiry = self.var("AWS_CREDENTIAL_EXPIRATION").and_then(|t| parse_time(&t));
        Ok(Some(ResolvedCredentials { credentials, expiry, method: "env" }))
    }

    fn endpoint(&self, service: &str, default: String) -> String {
        self.var(&format!("AWS_ENDPOINT_URL_{service}"))
            .or_else(|| self.var("AWS_ENDPOINT_URL"))
            .unwrap_or(default)
    }

    fn sts_endpoint(&self) -> String {
        let suffix =
            if self.region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
        self.endpoint("STS", format!("https://sts.{}.{suffix}", self.region))
    }

    async fn sts_call(
        &self,
        params: &[(&str, &str)],
        signer: Option<Arc<dyn RequestSigner>>,
        method: &'static str,
    ) -> Result<ResolvedCredentials> {
        let endpoint = self.sts_endpoint();
        let url = format!("{}/", endpoint.trim_end_matches('/'));
        let (body, _) = send(Exchange {
            method: "POST",
            url: &url,
            headers: Vec::new(),
            body: Some(("application/x-www-form-urlencoded; charset=utf-8", form(params))),
            timeout: Duration::from_secs(60),
            signer,
        })
        .await?;
        let xml = String::from_utf8_lossy(&body);
        let field = |tag: &str| xml_text(&xml, tag);
        let (Some(key), Some(secret), Some(token)) =
            (field("AccessKeyId"), field("SecretAccessKey"), field("SessionToken"))
        else {
            return Err(Error::Parse(format!("unexpected STS response for {method}")));
        };
        let credentials = AwsCredentials::new(key, SecretString::new(secret))
            .with_session_token(SecretString::new(token));
        let expiry = field("Expiration").and_then(|t| parse_time(&t));
        Ok(ResolvedCredentials { credentials, expiry, method })
    }

    fn session_name(&self, configured: Option<&String>) -> String {
        configured.cloned().unwrap_or_else(|| format!("botocore-session-{}", now_secs()))
    }

    /// `AssumeRoleProvider`: `role_arn` with `source_profile` (chained
    /// roles included) or `credential_source`.
    fn assume_role<'a>(
        &'a self,
        name: &'a str,
        profiles: &'a Profiles,
        visited: &'a mut HashSet<String>,
    ) -> BoxFuture<'a, Result<ResolvedCredentials>> {
        Box::pin(async move {
            let full = profiles.full(name).ok_or_else(|| {
                credential_error(format!("The config profile ({name}) could not be found"))
            })?;
            visited.insert(name.to_owned());
            let source = match (full.get("source_profile"), full.get("credential_source")) {
                (Some(_), Some(_)) => {
                    return Err(credential_error(format!(
                        "The profile \"{name}\" contains both source_profile and \
                         credential_source."
                    )));
                }
                (Some(source), None) => {
                    self.source_profile(name, source, profiles, visited).await?
                }
                (None, Some(kind)) => self.credential_source(name, kind, profiles).await?,
                (None, None) => {
                    return Err(credential_error(format!(
                        "The profile \"{name}\" must have either source_profile or \
                         credential_source."
                    )));
                }
            };
            if full.contains_key("mfa_serial") {
                return Err(credential_error(format!(
                    "The profile \"{name}\" requires an MFA token, which cannot be prompted for \
                     here."
                )));
            }
            let role_arn = full.get("role_arn").cloned().unwrap_or_default();
            let session_name = self.session_name(full.get("role_session_name"));
            let mut params = vec![
                ("Action", "AssumeRole"),
                ("Version", "2011-06-15"),
                ("RoleArn", role_arn.as_str()),
                ("RoleSessionName", session_name.as_str()),
            ];
            if let Some(external) = full.get("external_id") {
                params.push(("ExternalId", external.as_str()));
            }
            if let Some(duration) = full.get("duration_seconds") {
                params.push(("DurationSeconds", duration.as_str()));
            }
            let signer: Arc<dyn RequestSigner> =
                Arc::new(SigV4Signer::new(source.credentials, &self.region, "sts")?);
            self.sts_call(&params, Some(signer), "assume-role").await
        })
    }

    async fn source_profile(
        &self,
        parent: &str,
        source: &str,
        profiles: &Profiles,
        visited: &mut HashSet<String>,
    ) -> Result<ResolvedCredentials> {
        let Some(full) = profiles.full(source) else {
            return Err(credential_error(format!(
                "The source_profile \"{source}\" referenced in the profile \"{parent}\" does not \
                 exist."
            )));
        };
        let has_role = full.contains_key("role_arn");
        if has_role && visited.contains(source) && source != parent {
            return Err(credential_error(format!(
                "Infinite loop in profile configuration: {source}"
            )));
        }
        if has_role && source != parent {
            return self.assume_role(source, profiles, visited).await;
        }
        if full.contains_key("web_identity_token_file")
            && let Some(found) = self.web_identity(&full).await?
        {
            return Ok(found);
        }
        if full.contains_key("sso_start_url") || full.contains_key("sso_session") {
            return self.sso(&full, profiles).await;
        }
        if let Some(found) = static_keys(&full, "assume-role")? {
            return Ok(found);
        }
        if let Some(command) = full.get("credential_process") {
            return self.process(command).await;
        }
        Err(credential_error(format!(
            "The source_profile \"{source}\" must specify either static credentials or an assume \
             role configuration"
        )))
    }

    async fn credential_source(
        &self,
        name: &str,
        kind: &str,
        _profiles: &Profiles,
    ) -> Result<ResolvedCredentials> {
        let found = match kind {
            "Environment" => self.env_credentials()?,
            "Ec2InstanceMetadata" => self.imds(&Profiles::default()).await?,
            "EcsContainer" => self.container().await?,
            other => {
                return Err(credential_error(format!(
                    "Unsupported credential source: {other} (profile \"{name}\")"
                )));
            }
        };
        found.ok_or_else(|| {
            credential_error(format!(
                "No credentials found in credential_source referenced in profile {name}"
            ))
        })
    }

    /// `AssumeRoleWithWebIdentityProvider`; each setting comes from its
    /// variable first, then from the profile.
    async fn web_identity(
        &self,
        full: &HashMap<String, String>,
    ) -> Result<Option<ResolvedCredentials>> {
        let setting = |env: &str, key: &str| self.var(env).or_else(|| full.get(key).cloned());
        let Some(token_file) = setting("AWS_WEB_IDENTITY_TOKEN_FILE", "web_identity_token_file")
        else {
            return Ok(None);
        };
        let Some(role_arn) = setting("AWS_ROLE_ARN", "role_arn") else {
            return Err(credential_error(
                "The provided profile or the current environment is configured to assume role \
                 with web identity but has no role ARN configured. Ensure that the profile has \
                 the role_arn configuration set or the AWS_ROLE_ARN env var is set.",
            ));
        };
        let token = std::fs::read_to_string(self.expand(&token_file)).map_err(|e| {
            credential_error(format!("Unable to read web identity token file {token_file}: {e}"))
        })?;
        let session_name =
            self.session_name(setting("AWS_ROLE_SESSION_NAME", "role_session_name").as_ref());
        let params = [
            ("Action", "AssumeRoleWithWebIdentity"),
            ("Version", "2011-06-15"),
            ("RoleArn", role_arn.as_str()),
            ("RoleSessionName", session_name.as_str()),
            ("WebIdentityToken", token.trim()),
        ];
        self.sts_call(&params, None, "assume-role-with-web-identity").await.map(Some)
    }

    fn sso_cache_file(&self, key: &str) -> Option<PathBuf> {
        let digest = Sha1::digest(key.as_bytes());
        let name: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        self.home()
            .map(|home| home.join(".aws").join("sso").join("cache").join(format!("{name}.json")))
    }

    /// `SSOProvider`: role credentials for the cached access token of
    /// `aws sso login`; tokens of an `sso-session` are refreshed with
    /// SSO OIDC when they are about to expire.
    async fn sso(
        &self,
        full: &HashMap<String, String>,
        profiles: &Profiles,
    ) -> Result<ResolvedCredentials> {
        let session = full.get("sso_session");
        let session_values = match session {
            Some(name) => Some(profiles.sso_sessions.get(name).cloned().ok_or_else(|| {
                credential_error(format!("The specified sso-session does not exist: \"{name}\""))
            })?),
            None => None,
        };
        let get = |key: &str| {
            session_values.as_ref().and_then(|s| s.get(key)).or_else(|| full.get(key)).cloned()
        };
        let missing: Vec<&str> = ["sso_start_url", "sso_region", "sso_account_id", "sso_role_name"]
            .into_iter()
            .filter(|key| get(key).is_none())
            .collect();
        if !missing.is_empty() {
            return Err(credential_error(format!(
                "The profile is configured to use SSO but is missing required configuration: {}",
                missing.join(", ")
            )));
        }
        let (start_url, region) =
            (get("sso_start_url").unwrap_or_default(), get("sso_region").unwrap_or_default());
        let cache_key = session.cloned().unwrap_or_else(|| start_url.clone());
        let token = self.sso_token(&cache_key, &region, session.is_some()).await?;
        let suffix = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
        let endpoint = self.endpoint("SSO", format!("https://portal.sso.{region}.{suffix}"));
        let url = format!(
            "{}/federation/credentials?role_name={}&account_id={}",
            endpoint.trim_end_matches('/'),
            encode(&get("sso_role_name").unwrap_or_default()),
            encode(&get("sso_account_id").unwrap_or_default()),
        );
        let (body, _) = send(Exchange {
            method: "GET",
            url: &url,
            headers: vec![("x-amz-sso_bearer_token", token)],
            body: None,
            timeout: Duration::from_secs(60),
            signer: None,
        })
        .await
        .map_err(|error| {
            if matches!(status_of(&error), Some(401 | 403)) {
                credential_error(
                    "The SSO session associated with this profile has expired or is otherwise \
                     invalid. To refresh this SSO session run aws sso login with the \
                     corresponding profile.",
                )
            } else {
                error
            }
        })?;
        let value: Value = serde_json::from_slice(&body)
            .map_err(|e| Error::Parse(format!("unexpected SSO response: {e}")))?;
        from_json(
            value.get("roleCredentials").unwrap_or(&Value::Null),
            ["accessKeyId", "secretAccessKey", "sessionToken", "expiration"],
            "sso",
        )
    }

    async fn sso_token(&self, cache_key: &str, region: &str, refreshable: bool) -> Result<String> {
        let expired = || {
            credential_error(
                "The SSO session associated with this profile has expired or is otherwise \
                 invalid. To refresh this SSO session run aws sso login with the corresponding \
                 profile.",
            )
        };
        let path = self.sso_cache_file(cache_key).ok_or_else(expired)?;
        let mut token: Value = std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .ok_or_else(expired)?;
        let expires_at = token.get("expiresAt").and_then(Value::as_str).and_then(parse_time);
        let now = SystemTime::now();
        let needs_refresh = expires_at.is_none_or(|at| at <= now + SSO_TOKEN_REFRESH_WINDOW);
        if refreshable && needs_refresh {
            match self.refresh_sso_token(&token, region).await {
                Ok(Some(fresh)) => {
                    if let Ok(text) = serde_json::to_string(&fresh) {
                        // Best effort, as botocore's cache write.
                        let _ = std::fs::write(&path, text);
                    }
                    token = fresh;
                }
                Ok(None) => {}
                Err(error) => tracing::warn!(%error, "Refreshing SSO token failed"),
            }
        }
        let expires_at = token.get("expiresAt").and_then(Value::as_str).and_then(parse_time);
        match (token.get("accessToken").and_then(Value::as_str), expires_at) {
            (Some(access), Some(at)) if at > now => Ok(access.to_owned()),
            _ => Err(expired()),
        }
    }

    async fn refresh_sso_token(&self, token: &Value, region: &str) -> Result<Option<Value>> {
        let field = |key: &str| token.get(key).and_then(Value::as_str);
        let (Some(client_id), Some(secret), Some(refresh)) =
            (field("clientId"), field("clientSecret"), field("refreshToken"))
        else {
            return Ok(None);
        };
        if field("registrationExpiresAt")
            .and_then(parse_time)
            .is_some_and(|at| at <= SystemTime::now())
        {
            return Ok(None);
        }
        let suffix = if region.starts_with("cn-") { "amazonaws.com.cn" } else { "amazonaws.com" };
        let endpoint = self.endpoint("SSO_OIDC", format!("https://oidc.{region}.{suffix}"));
        let url = format!("{}/token", endpoint.trim_end_matches('/'));
        let request = json!({
            "grantType": "refresh_token",
            "clientId": client_id,
            "clientSecret": secret,
            "refreshToken": refresh,
        });
        let (body, _) = send(Exchange {
            method: "POST",
            url: &url,
            headers: Vec::new(),
            body: Some(("application/json", request.to_string().into_bytes())),
            timeout: Duration::from_secs(60),
            signer: None,
        })
        .await?;
        let response: Value = serde_json::from_slice(&body)
            .map_err(|e| Error::Parse(format!("unexpected SSO OIDC response: {e}")))?;
        let expires_in = response.get("expiresIn").and_then(Value::as_u64).unwrap_or(0);
        let mut fresh = token.clone();
        fresh["accessToken"] = response.get("accessToken").cloned().unwrap_or(Value::Null);
        fresh["expiresAt"] =
            json!(format_time(SystemTime::now() + Duration::from_secs(expires_in)));
        if let Some(refresh) = response.get("refreshToken") {
            fresh["refreshToken"] = refresh.clone();
        }
        Ok(Some(fresh))
    }

    /// `ProcessProvider`: runs `credential_process` and reads its JSON.
    async fn process(&self, command: &str) -> Result<ResolvedCredentials> {
        let argv = shell_split(command, self.windows)?;
        let Some((program, args)) = argv.split_first() else {
            return Err(credential_error("credential_process is empty"));
        };
        let output =
            tokio::process::Command::new(program).args(args).output().await.map_err(|e| {
                credential_error(format!(
                    "Error when retrieving credentials from custom-process: {e}"
                ))
            })?;
        if !output.status.success() {
            return Err(credential_error(format!(
                "Error when retrieving credentials from custom-process: {}",
                String::from_utf8_lossy(&output.stderr)
            )));
        }
        let value: Value = serde_json::from_slice(&output.stdout).map_err(|e| {
            credential_error(format!("Error when retrieving credentials from custom-process: {e}"))
        })?;
        let version = value.get("Version").cloned().unwrap_or(Value::Null);
        if version != json!(1) {
            return Err(credential_error(format!(
                "Unsupported version '{}' for credential process provider, supported versions: 1",
                match &version {
                    Value::Null => "None".to_owned(),
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                }
            )));
        }
        from_json(
            &value,
            ["AccessKeyId", "SecretAccessKey", "SessionToken", "Expiration"],
            "custom-process",
        )
    }

    /// `ContainerProvider`: the ECS or EKS Pod Identity endpoint.
    async fn container(&self) -> Result<Option<ResolvedCredentials>> {
        let url = if let Some(relative) = self.var("AWS_CONTAINER_CREDENTIALS_RELATIVE_URI") {
            format!("{ECS_HOST}{relative}")
        } else if let Some(full) = self.var("AWS_CONTAINER_CREDENTIALS_FULL_URI") {
            if !container_uri_allowed(&full) {
                return Err(credential_error(format!(
                    "Unsupported host '{full}'.  Can only retrieve metadata from a loopback \
                     address or one of these hosts: 169.254.170.2, 169.254.170.23, fd00:ec2::23, \
                     localhost"
                )));
            }
            full
        } else {
            return Ok(None);
        };
        let mut headers = Vec::new();
        let token = match self.var("AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE") {
            Some(file) => Some(
                std::fs::read_to_string(&file)
                    .map_err(|e| credential_error(format!("Unable to read {file}: {e}")))?
                    .trim()
                    .to_owned(),
            ),
            None => self.var("AWS_CONTAINER_AUTHORIZATION_TOKEN"),
        };
        if let Some(token) = token {
            if token.contains(['\r', '\n']) {
                return Err(credential_error("Auth token value is not a legal header value"));
            }
            headers.push(("authorization", token));
        }
        let mut last = None;
        for _ in 0..3 {
            match send(Exchange {
                method: "GET",
                url: &url,
                headers: headers.clone(),
                body: None,
                timeout: Duration::from_secs(2),
                signer: None,
            })
            .await
            {
                Ok((body, _)) => {
                    let value: Value = serde_json::from_slice(&body).map_err(|e| {
                        Error::Parse(format!("unexpected container credentials: {e}"))
                    })?;
                    return from_json(
                        &value,
                        ["AccessKeyId", "SecretAccessKey", "Token", "Expiration"],
                        "container-role",
                    )
                    .map(Some);
                }
                Err(error) => last = Some(error),
            }
        }
        Err(credential_error(format!(
            "Error retrieving metadata: {}",
            last.map(|e| e.to_string()).unwrap_or_default()
        )))
    }

    /// `InstanceMetadataProvider`: the role of the EC2 instance, with an
    /// IMDSv2 session token and the IMDSv1 fallback.
    async fn imds(&self, profiles: &Profiles) -> Result<Option<ResolvedCredentials>> {
        if self.var("AWS_EC2_METADATA_DISABLED").is_some_and(|v| v.eq_ignore_ascii_case("true")) {
            return Ok(None);
        }
        let full = profiles.full(&self.profile_name()).unwrap_or_default();
        let base = self
            .var("AWS_EC2_METADATA_SERVICE_ENDPOINT")
            .or_else(|| full.get("ec2_metadata_service_endpoint").cloned())
            .unwrap_or_else(|| IMDS_ENDPOINT.to_owned());
        let base = base.trim_end_matches('/').to_owned();
        let timeout = self
            .var("AWS_METADATA_SERVICE_TIMEOUT")
            .and_then(|v| v.parse::<f64>().ok())
            .map_or(Duration::from_secs(1), Duration::from_secs_f64);
        let attempts = self
            .var("AWS_METADATA_SERVICE_NUM_ATTEMPTS")
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        let v1_disabled = self
            .var("AWS_EC2_METADATA_V1_DISABLED")
            .or_else(|| full.get("ec2_metadata_v1_disabled").cloned())
            .is_some_and(|v| v.eq_ignore_ascii_case("true"));
        let fetch = |method: &'static str, path: String, headers: Vec<(&'static str, String)>| {
            let url = format!("{base}{path}");
            async move {
                let mut last = None;
                for _ in 0..attempts {
                    match send(Exchange {
                        method,
                        url: &url,
                        headers: headers.clone(),
                        body: None,
                        timeout,
                        signer: None,
                    })
                    .await
                    {
                        Ok((body, _)) => return Ok(body),
                        Err(error) if matches!(status_of(&error), Some(400..=499)) => {
                            return Err(error);
                        }
                        Err(error) => last = Some(error),
                    }
                }
                Err(last.unwrap_or_else(|| credential_error("no attempts")))
            }
        };
        let token = match fetch(
            "PUT",
            "/latest/api/token".into(),
            vec![("x-aws-ec2-metadata-token-ttl-seconds", IMDS_TOKEN_TTL.into())],
        )
        .await
        {
            Ok(body) => Some(String::from_utf8_lossy(&body).into_owned()),
            Err(error) if matches!(status_of(&error), Some(403..=405)) && !v1_disabled => None,
            Err(error) if status_of(&error).is_none() => {
                tracing::debug!(%error, "Max number of attempts exceeded (1) when attempting to retrieve data from metadata service.");
                return Ok(None);
            }
            Err(error) => {
                tracing::debug!(%error, "IMDS token request failed");
                return Ok(None);
            }
        };
        let headers: Vec<(&'static str, String)> =
            token.map(|t| vec![("x-aws-ec2-metadata-token", t)]).unwrap_or_default();
        let role = match fetch(
            "GET",
            "/latest/meta-data/iam/security-credentials/".into(),
            headers.clone(),
        )
        .await
        {
            Ok(body) => {
                String::from_utf8_lossy(&body).lines().next().unwrap_or("").trim().to_owned()
            }
            Err(error) => {
                tracing::debug!(%error, "No role found in the instance metadata");
                return Ok(None);
            }
        };
        if role.is_empty() {
            return Ok(None);
        }
        let body = match fetch(
            "GET",
            format!("/latest/meta-data/iam/security-credentials/{role}"),
            headers,
        )
        .await
        {
            Ok(body) => body,
            Err(error) => {
                tracing::debug!(%error, "Reading the instance role credentials failed");
                return Ok(None);
            }
        };
        let value: Value = match serde_json::from_slice(&body) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        from_json(&value, ["AccessKeyId", "SecretAccessKey", "Token", "Expiration"], "iam-role")
            .map(Some)
    }

    async fn refresh(&self, previous: &Source) -> Result<Option<ResolvedCredentials>> {
        let profiles = self.profiles();
        self.load(previous, &profiles).await
    }
}

fn container_uri_allowed(uri: &str) -> bool {
    if uri.starts_with("https://") {
        return true;
    }
    let Some(rest) = uri.strip_prefix("http://") else { return false };
    let authority = rest.split('/').next().unwrap_or("");
    let host = if let Some(v6) = authority.strip_prefix('[') {
        v6.split(']').next().unwrap_or("")
    } else {
        authority.rsplit_once(':').map_or(authority, |(h, _)| h)
    };
    if matches!(host, "localhost" | "169.254.170.2" | "169.254.170.23" | "fd00:ec2::23") {
        return true;
    }
    host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

/// Signs requests with credentials from a [`CredentialChain`], refreshing
/// temporary ones before they expire.
pub struct ChainSigner {
    chain: CredentialChain,
    region: String,
    service: String,
    state: Mutex<Option<(Source, ResolvedCredentials)>>,
}

impl fmt::Debug for ChainSigner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ChainSigner")
            .field("region", &self.region)
            .field("service", &self.service)
            .finish_non_exhaustive()
    }
}

impl ChainSigner {
    /// Signs for `service` in `region` with credentials of `chain`.
    pub fn new(chain: CredentialChain, region: &str, service: &str) -> Self {
        Self {
            chain,
            region: region.to_owned(),
            service: service.to_owned(),
            state: Mutex::new(None),
        }
    }

    /// Signs with credentials already resolved, refreshing them through the
    /// chain once they near expiry.
    pub fn with_credentials(self, credentials: ResolvedCredentials) -> Self {
        let source = source_of(credentials.method, &self.chain);
        Self { state: Mutex::new(Some((source, credentials))), ..self }
    }

    /// The current credentials, resolved or refreshed as needed.
    pub async fn credentials(&self) -> Result<ResolvedCredentials> {
        let mut state = self.state.lock().await;
        let now = SystemTime::now();
        let current = match state.as_ref() {
            Some((source, current)) => {
                let Some(expiry) = current.expiry else { return Ok(current.clone()) };
                if expiry > now + ADVISORY_REFRESH {
                    return Ok(current.clone());
                }
                match self.chain.refresh(source).await {
                    Ok(Some(fresh)) => fresh,
                    Ok(None) | Err(_) if expiry > now + MANDATORY_REFRESH => {
                        return Ok(current.clone());
                    }
                    Ok(None) => return Err(credential_error("Credential refresh failed")),
                    Err(error) => return Err(error),
                }
            }
            None => self.chain.resolve().await?.ok_or_else(not_found)?,
        };
        *state = Some((source_of(current.method, &self.chain), current.clone()));
        Ok(current)
    }
}

/// The source to refresh credentials of `method` with.
fn source_of(method: &str, chain: &CredentialChain) -> Source {
    let name = chain.profile_name();
    match method {
        "env" => Source::Env,
        "assume-role" => Source::AssumeRole(name),
        "assume-role-with-web-identity" => Source::WebIdentity(Some(name)),
        "sso" => Source::Sso(name),
        "shared-credentials-file" => Source::SharedFile(name),
        "custom-process" => Source::Process(name),
        "config-file" => Source::ConfigFile(name),
        "container-role" => Source::Container,
        _ => Source::Imds,
    }
}

/// The error when no provider has credentials.
pub fn not_found() -> Error {
    credential_error(
        "AWS credentials not found. Configure via \
         AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY/AWS_SESSION_TOKEN, ~/.aws/credentials, or an \
         IAM role.",
    )
}

#[async_trait]
impl RequestSigner for ChainSigner {
    async fn sign(&self, request: &SignableRequest<'_>) -> Result<Vec<(String, String)>> {
        let credentials = self.credentials().await?.credentials;
        SigV4Signer::new(credentials, &self.region, &self.service)?.sign(request).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ini_like_botocore() {
        let sections = parse_ini(
            "# c\n[default]\naws_access_key_id = A ; note\nregion=us-east-1\ns3 =\n  max = 1\n[profile x]\nkey: v\n",
        );
        assert_eq!(sections["default"]["aws_access_key_id"], "A");
        assert_eq!(sections["default"]["region"], "us-east-1");
        assert!(!sections["default"].contains_key("max"));
        assert_eq!(sections["profile x"]["key"], "v");
    }

    #[test]
    fn splits_commands() {
        assert_eq!(shell_split("a 'b c' \"d\"", false).unwrap(), ["a", "b c", "d"]);
        assert_eq!(
            shell_split(r#"C:\bin\x.exe "a b" c\\"#, true).unwrap(),
            [r"C:\bin\x.exe", "a b", r"c\\"]
        );
        assert_eq!(shell_split(r#"a \"q\""#, true).unwrap(), ["a", "\"q\""]);
    }

    #[test]
    fn reads_times_and_xml() {
        assert_eq!(parse_time("1970-01-01T00:01:00Z"), Some(UNIX_EPOCH + Duration::from_secs(60)));
        assert_eq!(
            parse_time("1970-01-01T00:01:00UTC"),
            Some(UNIX_EPOCH + Duration::from_secs(60))
        );
        assert_eq!(
            parse_time("1970-01-01T01:01:00+01:00"),
            Some(UNIX_EPOCH + Duration::from_secs(60))
        );
        assert_eq!(xml_text("<a><B>x&amp;y</B></a>", "B").as_deref(), Some("x&y"));
        assert!(container_uri_allowed("http://127.0.0.1:9/x"));
        assert!(container_uri_allowed("http://169.254.170.23/v1"));
        assert!(!container_uri_allowed("http://example.com/"));
    }
}
