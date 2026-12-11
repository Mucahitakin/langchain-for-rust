//! `azure-identity`'s `DefaultAzureCredential`: a chain of credentials,
//! tried in order until one hands out a token.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig, TokenCache, TokenSource};
use serde_json::Value;

use crate::oauth::{
    CliError, StaticHeaders, parse_token_reply, run_cli, split_url, until_unix, which,
};

const PROVIDER: &str = "azure_ai";
const TROUBLESHOOT: &str = "\nTo mitigate this issue, please refer to the troubleshooting guidelines \
                            here at https://aka.ms/azsdk/python/identity/defaultazurecredential/troubleshoot.";

/// Why a credential gave no token.
#[derive(Debug)]
enum Failure {
    /// `CredentialUnavailableError`: the chain goes on.
    Unavailable(String),
    /// Any other error: the chain stops.
    Failed(String),
}

type Attempt = std::result::Result<(SecretString, Duration), Failure>;

fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// `_scopes_to_resource`: the scope without `/.default`.
fn scope_to_resource(scope: &str) -> &str {
    scope.strip_suffix("/.default").unwrap_or(scope)
}

/// The authority host (`AZURE_AUTHORITY_HOST`, else Microsoft's public
/// cloud).
fn authority() -> String {
    env("AZURE_AUTHORITY_HOST")
        .unwrap_or_else(|| "https://login.microsoftonline.com".into())
        .trim_end_matches('/')
        .to_owned()
}

/// A form post to `{authority}/{tenant}/oauth2/v2.0/token`.
async fn entra_token(
    tenant: &str,
    fields: &[(&str, &str)],
    secret: Option<&SecretString>,
) -> Attempt {
    let url = format!("{}/{tenant}/oauth2/v2.0/token", authority());
    let run = async {
        let (origin, path) = split_url(&url)?;
        let mut http = HttpClient::new(PROVIDER, HttpConfig::new(origin))?;
        if let Some(secret) = secret {
            http = http.with_redacted(secret);
        }
        let reply: Value = http.post_form(&path, fields).await?;
        let (_, token, lifetime) = parse_token_reply(&reply)?;
        Ok::<_, Error>((token, lifetime))
    };
    run.await.map_err(|e| Failure::Failed(e.to_string()))
}

/// One link of the chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Link {
    Environment,
    WorkloadIdentity,
    ManagedIdentity,
    SharedTokenCache,
    VisualStudioCode,
    AzureCli,
    AzurePowerShell,
    AzureDeveloperCli,
    Broker,
}

impl Link {
    fn name(self) -> &'static str {
        match self {
            Self::Environment => "EnvironmentCredential",
            Self::WorkloadIdentity => "WorkloadIdentityCredential",
            Self::ManagedIdentity => "ManagedIdentityCredential",
            Self::SharedTokenCache => "SharedTokenCacheCredential",
            Self::VisualStudioCode => "VisualStudioCodeCredential",
            Self::AzureCli => "AzureCliCredential",
            Self::AzurePowerShell => "AzurePowerShellCredential",
            Self::AzureDeveloperCli => "AzureDeveloperCliCredential",
            Self::Broker => "BrokerCredential",
        }
    }

    /// The `AZURE_TOKEN_CREDENTIALS` name, and whether the link is a `dev`
    /// or a `prod` one.
    fn env_name(self) -> Option<&'static str> {
        match self {
            Self::Environment => Some("environmentcredential"),
            Self::WorkloadIdentity => Some("workloadidentitycredential"),
            Self::ManagedIdentity => Some("managedidentitycredential"),
            Self::VisualStudioCode => Some("visualstudiocodecredential"),
            Self::AzureCli => Some("azureclicredential"),
            Self::AzureDeveloperCli => Some("azuredeveloperclicredential"),
            Self::AzurePowerShell => Some("azurepowershellcredential"),
            Self::SharedTokenCache | Self::Broker => None,
        }
    }

    fn is_prod(self) -> bool {
        matches!(self, Self::Environment | Self::WorkloadIdentity | Self::ManagedIdentity)
    }
}

/// The order of `DefaultAzureCredential.__init__` (the interactive browser,
/// excluded by default, is left out).
const ORDER: [Link; 9] = [
    Link::Environment,
    Link::WorkloadIdentity,
    Link::ManagedIdentity,
    Link::SharedTokenCache,
    Link::VisualStudioCode,
    Link::AzureCli,
    Link::AzurePowerShell,
    Link::AzureDeveloperCli,
    Link::Broker,
];

/// `azure-identity`'s `DefaultAzureCredential` for one scope: environment
/// (client secret or user name and password), workload identity, managed
/// identity (App Service, else IMDS), Azure CLI, Azure PowerShell and Azure
/// Developer CLI, in this order, narrowed by `AZURE_TOKEN_CREDENTIALS`
/// (`dev`, `prod` or one credential's name). The first credential that
/// gives a token is kept for later tokens.
///
/// Client certificates of the environment (PEM or PKCS#12, RSA keys) and
/// the Service Fabric, Azure Arc, Azure ML and Cloud Shell managed
/// identities are supported. Always unavailable: the shared MSAL token
/// cache, Visual Studio Code and the WAM broker, whose tokens live in
/// OS-encrypted stores this port cannot read.
pub struct DefaultAzureCredential {
    scope: String,
    links: Vec<Link>,
    successful: std::sync::Mutex<Option<Link>>,
    cache: TokenCache,
    imds: Option<String>,
}

impl std::fmt::Debug for DefaultAzureCredential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DefaultAzureCredential").field("scope", &self.scope).finish_non_exhaustive()
    }
}

impl DefaultAzureCredential {
    /// The chain for `scope`, such as `https://ai.azure.com/.default`.
    pub fn new(scope: &str) -> Result<Self> {
        let selected =
            env("AZURE_TOKEN_CREDENTIALS").map(|v| v.trim().to_lowercase()).unwrap_or_default();
        let links: Vec<Link> = match selected.as_str() {
            "" => ORDER.to_vec(),
            "dev" => ORDER.iter().copied().filter(|l| !l.is_prod()).collect(),
            "prod" => ORDER.iter().copied().filter(|l| l.is_prod()).collect(),
            name => {
                let chosen: Vec<Link> =
                    ORDER.iter().copied().filter(|l| l.env_name() == Some(name)).collect();
                if chosen.is_empty() {
                    let mut valid: Vec<&str> = ORDER.iter().filter_map(|l| l.env_name()).collect();
                    valid.push("interactivebrowsercredential");
                    valid.sort_unstable();
                    let mut values = vec!["dev", "prod"];
                    values.extend(valid);
                    return Err(Error::Config(format!(
                        "Invalid value for AZURE_TOKEN_CREDENTIALS: {name}. Valid values are: {}.",
                        values.join(", ")
                    )));
                }
                chosen
            }
        };
        Ok(Self {
            scope: scope.to_owned(),
            links,
            successful: std::sync::Mutex::new(None),
            cache: TokenCache::new(Duration::from_secs(300)),
            imds: None,
        })
    }

    /// The IMDS authority to use instead of `http://169.254.169.254` (or
    /// `AZURE_POD_IDENTITY_AUTHORITY_HOST`), for tests.
    #[must_use]
    pub fn with_imds_authority(mut self, authority: impl Into<String>) -> Self {
        self.imds = Some(authority.into());
        self
    }

    async fn attempt(&self, link: Link) -> Attempt {
        match link {
            Link::Environment => environment(&self.scope).await,
            Link::WorkloadIdentity => workload_identity(&self.scope).await,
            Link::ManagedIdentity => managed_identity(&self.scope, self.imds.as_deref()).await,
            Link::AzureCli => azure_cli(&self.scope).await,
            Link::AzurePowerShell => azure_powershell(&self.scope).await,
            Link::AzureDeveloperCli => azd(&self.scope).await,
            // These read tokens kept by MSAL's encrypted persistence (DPAPI
            // on Windows, the Keychain on macOS, libsecret on Linux) or by
            // the WAM broker (VS Code signs in through it); none is
            // reachable here, so they are unavailable as on machines
            // without those stores.
            Link::SharedTokenCache | Link::VisualStudioCode | Link::Broker => {
                Err(Failure::Unavailable(format!(
                    "{} authentication unavailable: the MSAL token cache and the broker are not \
                     readable by this port.",
                    link.name()
                )))
            }
        }
    }

    async fn fetch(&self) -> Result<(SecretString, Duration)> {
        let remembered = self.successful.lock().ok().and_then(|s| *s);
        if let Some(link) = remembered {
            return match self.attempt(link).await {
                Ok(token) => Ok(token),
                Err(Failure::Unavailable(e) | Failure::Failed(e)) => Err(Error::Config(e)),
            };
        }
        let mut history = Vec::new();
        for link in &self.links {
            match self.attempt(*link).await {
                Ok(token) => {
                    if let Ok(mut slot) = self.successful.lock() {
                        *slot = Some(*link);
                    }
                    return Ok(token);
                }
                Err(Failure::Unavailable(e)) => history.push(format!("{}: {e}", link.name())),
                Err(Failure::Failed(e)) => {
                    history.push(format!("{}: {e}", link.name()));
                    break;
                }
            }
        }
        Err(Error::Config(format!(
            "DefaultAzureCredential failed to retrieve a token from the included credentials.\n\
             Attempted credentials:\n\t{}{TROUBLESHOOT}",
            history.join("\n\t")
        )))
    }
}

#[async_trait]
impl TokenSource for DefaultAzureCredential {
    async fn token(&self) -> Result<SecretString> {
        self.cache.get_or_fetch(|| self.fetch()).await
    }
}

/// `EnvironmentCredential`: a client secret (`AZURE_TENANT_ID`,
/// `AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`), else a user name and password.
async fn environment(scope: &str) -> Attempt {
    let set = |name: &str| std::env::var(name).ok();
    if let (Some(id), Some(secret), Some(tenant)) =
        (set("AZURE_CLIENT_ID"), set("AZURE_CLIENT_SECRET"), set("AZURE_TENANT_ID"))
    {
        let secret = SecretString::new(secret);
        return entra_token(
            &tenant,
            &[
                ("client_id", &id),
                ("grant_type", "client_credentials"),
                ("scope", scope),
                ("client_secret", secret.expose()),
            ],
            Some(&secret),
        )
        .await;
    }
    if let (Some(id), Some(tenant), Some(path)) =
        (set("AZURE_CLIENT_ID"), set("AZURE_TENANT_ID"), set("AZURE_CLIENT_CERTIFICATE_PATH"))
    {
        let send_chain = set("AZURE_CLIENT_SEND_CERTIFICATE_CHAIN")
            .is_some_and(|v| matches!(v.to_lowercase().as_str(), "1" | "true"));
        return certificate(
            &tenant,
            &id,
            &path,
            set("AZURE_CLIENT_CERTIFICATE_PASSWORD"),
            send_chain,
            scope,
        )
        .await;
    }
    if let (Some(id), Some(user), Some(password)) =
        (set("AZURE_CLIENT_ID"), set("AZURE_USERNAME"), set("AZURE_PASSWORD"))
    {
        let tenant = set("AZURE_TENANT_ID").unwrap_or_else(|| "organizations".into());
        let password = SecretString::new(password);
        return entra_token(
            &tenant,
            &[
                ("client_id", &id),
                ("grant_type", "password"),
                ("username", &user),
                ("password", password.expose()),
                ("scope", scope),
            ],
            Some(&password),
        )
        .await;
    }
    Err(Failure::Unavailable(
        "EnvironmentCredential authentication unavailable. Environment variables are not fully \
         configured.\nVisit https://aka.ms/azsdk/python/identity/environmentcredential/troubleshoot \
         to troubleshoot this issue."
            .into(),
    ))
}

/// `WorkloadIdentityCredential`: the federated token file as a client
/// assertion, read again for every token.
async fn workload_identity(scope: &str) -> Attempt {
    let tenant = env("AZURE_TENANT_ID");
    let client = env("AZURE_CLIENT_ID");
    let file = env("AZURE_FEDERATED_TOKEN_FILE");
    let missing: Vec<&str> =
        [("'tenant_id'", &tenant), ("'client_id'", &client), ("'token_file_path'", &file)]
            .iter()
            .filter(|(_, v)| v.is_none())
            .map(|(n, _)| *n)
            .collect();
    let (Some(tenant), Some(client), Some(file)) = (tenant, client, file) else {
        return Err(Failure::Unavailable(format!(
            "WorkloadIdentityCredential authentication unavailable. The workload options are not \
             fully configured. See the troubleshooting guide for more information: \
             https://aka.ms/azsdk/python/identity/workloadidentitycredential/troubleshoot. Missing \
             required arguments: {}.",
            missing.join(", ")
        )));
    };
    let assertion = std::fs::read_to_string(&file)
        .map_err(|e| Failure::Failed(format!("cannot read {file}: {e}")))?;
    let assertion = SecretString::new(assertion.trim());
    entra_token(
        &tenant,
        &[
            ("client_id", &client),
            ("grant_type", "client_credentials"),
            ("scope", scope),
            ("client_assertion", assertion.expose()),
            ("client_assertion_type", "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"),
        ],
        Some(&assertion),
    )
    .await
}

/// A managed identity token reply: `expires_in` (IMDS) or `expires_on`
/// (App Service).
fn managed_token(reply: &Value) -> Option<(SecretString, Duration)> {
    let token = reply.get("access_token")?.as_str()?;
    let number = |k: &str| match reply.get(k)? {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.parse().ok(),
        _ => None,
    };
    let lifetime = number("expires_in")
        .map(|s| Duration::from_secs_f64(s.max(0.0)))
        .or_else(|| number("expires_on").map(until_unix))?;
    Some((SecretString::new(token), lifetime))
}

/// `ManagedIdentityCredential`: App Service (`IDENTITY_ENDPOINT` and
/// `IDENTITY_HEADER`), else workload identity, else IMDS, as MSAL asks them.
async fn managed_identity(scope: &str, imds: Option<&str>) -> Attempt {
    let resource = scope_to_resource(scope);
    let client_id = env("AZURE_CLIENT_ID");
    if let Some(endpoint) = env("IDENTITY_ENDPOINT") {
        let Some(header) = env("IDENTITY_HEADER") else {
            if env("IMDS_ENDPOINT").is_some() {
                return azure_arc(&endpoint, resource, client_id.as_deref()).await;
            }
            return Err(Failure::Unavailable(
                "ManagedIdentityCredential authentication unavailable, no managed identity \
                 endpoint found."
                    .into(),
            ));
        };
        if let Some(thumbprint) = env("IDENTITY_SERVER_THUMBPRINT") {
            return service_fabric(&endpoint, &header, &thumbprint, resource).await;
        }
        let query = {
            let mut query = url::form_urlencoded::Serializer::new(String::new());
            query.append_pair("api-version", "2019-08-01").append_pair("resource", resource);
            if let Some(id) = &client_id {
                query.append_pair("client_id", id);
            }
            query.finish()
        };
        let url = format!("{endpoint}?{query}");
        let run = async {
            let (origin, path) = split_url(&url)?;
            let mut config = HttpConfig::new(origin);
            config.allow_insecure_http = true;
            let http = HttpClient::new(PROVIDER, config)?
                .with_header("metadata", "true")?
                .with_signer(Arc::new(StaticHeaders(vec![("x-identity-header".into(), header)])));
            let reply: Value = http.get_json(&path).await?;
            Ok::<_, Error>(reply)
        };
        let reply = run.await.map_err(|e| Failure::Failed(e.to_string()))?;
        return managed_token(&reply).ok_or_else(|| {
            Failure::Failed(format!(
                "App Service managed identity configuration not found in environment. {}, {}",
                reply.get("statusCode").unwrap_or(&Value::Null),
                reply.get("message").unwrap_or(&Value::Null)
            ))
        });
    }
    if let Some(endpoint) = env("MSI_ENDPOINT") {
        return match env("MSI_SECRET") {
            Some(secret) => azure_ml(&endpoint, &secret, resource, client_id.as_deref()).await,
            None => cloud_shell(&endpoint, resource, client_id.as_deref()).await,
        };
    }
    if env("AZURE_AUTHORITY_HOST").is_some()
        && env("AZURE_TENANT_ID").is_some()
        && env("AZURE_FEDERATED_TOKEN_FILE").is_some()
    {
        return workload_identity(scope).await;
    }
    let pod_identity = env("AZURE_POD_IDENTITY_AUTHORITY_HOST");
    let authority = imds
        .map(str::to_owned)
        .or_else(|| pod_identity.clone())
        .unwrap_or_else(|| "http://169.254.169.254".into());
    let query = {
        let mut query = url::form_urlencoded::Serializer::new(String::new());
        query.append_pair("api-version", "2018-02-01").append_pair("resource", resource);
        if let Some(id) = &client_id {
            query.append_pair("client_id", id);
        }
        query.finish()
    };
    let path = format!("/metadata/identity/oauth2/token?{query}");
    let client = |timeout: Duration| -> Result<HttpClient> {
        let mut config = HttpConfig::new(authority.trim_matches('/'));
        config.allow_insecure_http = true;
        config.timeout = timeout;
        HttpClient::new(PROVIDER, config)?.with_header("metadata", "true")
    };
    let unavailable = || {
        Failure::Unavailable(
            "ManagedIdentityCredential authentication unavailable, no response from the IMDS \
             endpoint."
                .into(),
        )
    };
    // The probe of a credential chain: one try with a short timeout.
    if pod_identity.is_none() {
        let probe = client(Duration::from_secs(1)).map_err(|_| unavailable())?;
        match probe.send_raw("GET", &path, None).await {
            Ok(response) if response.status == 403 => {
                let body = String::from_utf8_lossy(&response.body).into_owned();
                if body.contains("unreachable") {
                    return Err(Failure::Unavailable(format!(
                        "ManagedIdentityCredential authentication unavailable. Error: {body}"
                    )));
                }
            }
            Ok(_) => {}
            Err(_) => return Err(unavailable()),
        }
    }
    let http = client(Duration::from_secs(30)).map_err(|e| Failure::Failed(e.to_string()))?;
    let response = http.send_raw("GET", &path, None).await.map_err(|_| unavailable())?;
    let body = String::from_utf8_lossy(&response.body).into_owned();
    if response.status == 400 {
        return Err(Failure::Unavailable(format!(
            "ManagedIdentityCredential authentication unavailable. No identity has been assigned \
             to this resource. Error: {body}"
        )));
    }
    let reply: Value = serde_json::from_str(&body).map_err(|_| {
        Failure::Unavailable("ManagedIdentityCredential authentication unavailable.".into())
    })?;
    if !(200..300).contains(&response.status) {
        return Err(Failure::Failed(body));
    }
    managed_token(&reply).ok_or(Failure::Failed(body))
}

/// `endpoint` with `params` added to its query.
fn with_query(endpoint: &str, params: &[(&str, &str)]) -> std::result::Result<String, Failure> {
    let mut url = url::Url::parse(endpoint).map_err(failed)?;
    url.query_pairs_mut().extend_pairs(params);
    Ok(url.into())
}

fn failed(e: impl std::fmt::Display) -> Failure {
    Failure::Failed(e.to_string())
}

/// A token of a managed identity reply with `expires_on` (Service Fabric,
/// Azure ML, Cloud Shell) or `expires_in` (Azure Arc).
fn mi_reply(name: &str, status: u16, body: &str) -> Attempt {
    let reply: Value = serde_json::from_str(body)
        .map_err(|_| Failure::Failed(format!("{name}: unexpected response: {body}")))?;
    if !(200..300).contains(&status) {
        return Err(Failure::Failed(format!("{name}: {body}")));
    }
    managed_token(&reply).ok_or_else(|| Failure::Failed(format!("{name}: {body}")))
}

/// `_obtain_token_on_service_fabric`: `GET {endpoint}?api-version=
/// 2019-07-01-preview&resource=` with the `Secret` header, over HTTPS whose
/// server certificate must have the SHA-1 thumbprint
/// `IDENTITY_SERVER_THUMBPRINT` (no other check, as MSAL).
async fn service_fabric(endpoint: &str, header: &str, thumbprint: &str, resource: &str) -> Attempt {
    let normalized: String =
        thumbprint.chars().filter(|c| !matches!(c, ' ' | '\t' | '\r' | '\n' | ':')).collect();
    if normalized.len() != 40 || !normalized.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(failed("IDENTITY_SERVER_THUMBPRINT must be a SHA-1 certificate thumbprint."));
    }
    let parsed = url::Url::parse(endpoint).map_err(failed)?;
    if parsed.scheme() != "https" || parsed.host_str().is_none() {
        return Err(failed("Service Fabric managed identity endpoint must use HTTPS."));
    }
    let tls = pinned_tls(normalized.to_lowercase()).map_err(failed)?;
    let client = reqwest::Client::builder()
        .use_preconfigured_tls(tls)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(failed)?;
    let reply = client
        .get(with_query(
            endpoint,
            &[("api-version", "2019-07-01-preview"), ("resource", resource)],
        )?)
        .header("Secret", header)
        .send()
        .await
        .map_err(failed)?;
    let status = reply.status().as_u16();
    if (300..400).contains(&status) {
        return Err(failed(format!("Service Fabric returned a redirect (HTTP {status}).")));
    }
    let body = reply.text().await.map_err(failed)?;
    mi_reply("Service Fabric managed identity", status, &body)
}

/// Accepts exactly the server certificate with this SHA-1 thumbprint.
#[derive(Debug)]
struct PinnedThumbprint {
    thumbprint: String,
    provider: Arc<rustls::crypto::CryptoProvider>,
}

impl rustls::client::danger::ServerCertVerifier for PinnedThumbprint {
    fn verify_server_cert(
        &self,
        end_entity: &rustls::pki_types::CertificateDer<'_>,
        _intermediates: &[rustls::pki_types::CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> std::result::Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        let digest = aws_lc_rs::digest::digest(
            &aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY,
            end_entity.as_ref(),
        );
        let hex: String = digest.as_ref().iter().map(|b| format!("{b:02x}")).collect();
        if hex == self.thumbprint {
            Ok(rustls::client::danger::ServerCertVerified::assertion())
        } else {
            Err(rustls::Error::General("the server certificate thumbprint does not match".into()))
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &rustls::pki_types::CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.provider.signature_verification_algorithms.supported_schemes()
    }
}

fn pinned_tls(thumbprint: String) -> Result<rustls::ClientConfig> {
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::Config(format!("TLS: {e}")))?
        .dangerous()
        .with_custom_certificate_verifier(Arc::new(PinnedThumbprint { thumbprint, provider }))
        .with_no_client_auth();
    Ok(config)
}

/// `_obtain_token_on_arc`: a first `GET` is answered 401 with
/// `WWW-Authenticate: Basic realm=<file>`; the key file of that name (in
/// the agent's token directory, at most 4 KiB) is the Basic credential of
/// the second request.
async fn azure_arc(endpoint: &str, resource: &str, client_id: Option<&str>) -> Attempt {
    let mut params = vec![("api-version", "2020-06-01"), ("resource", resource)];
    if let Some(id) = client_id {
        params.push(("client_id", id));
    }
    let client = reqwest::Client::new();
    let first = client
        .get(with_query(endpoint, &params)?)
        .header("Metadata", "true")
        .send()
        .await
        .map_err(failed)?;
    if first.status().as_u16() != 401 {
        let body = first.text().await.unwrap_or_default();
        return Err(failed(format!("Azure Arc managed identity: {body}")));
    }
    let challenge = first
        .headers()
        .get("www-authenticate")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let parts: Vec<&str> = challenge.split('=').collect();
    if parts.len() != 2 || !parts[0].eq_ignore_ascii_case("basic realm") {
        return Err(failed(format!("Unrecognizable WWW-Authenticate header: {challenge}")));
    }
    let directory = if cfg!(windows) {
        let data = std::env::var("ProgramData").unwrap_or_else(|_| "C:\\ProgramData".into());
        PathBuf::from(data).join("AzureConnectedMachineAgent").join("Tokens")
    } else if cfg!(target_os = "linux") {
        PathBuf::from("/var/opt/azcmagent/tokens")
    } else {
        return Err(failed("Platform was undefined and unsupported"));
    };
    let stem = std::path::Path::new(parts[1])
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let file = directory.join(format!("{stem}.key"));
    let size = std::fs::metadata(&file).map_err(failed)?.len();
    if size > 4096 {
        return Err(failed("Local key file shall not be larger than 4KB"));
    }
    let secret = std::fs::read_to_string(&file).map_err(failed)?;
    let second = client
        .get(with_query(endpoint, &params)?)
        .header("Metadata", "true")
        .header("Authorization", format!("Basic {secret}"))
        .send()
        .await
        .map_err(failed)?;
    let status = second.status().as_u16();
    let body = second.text().await.map_err(failed)?;
    mi_reply("Azure Arc managed identity", status, &body)
}

/// `AzureMLCredential`: `GET {MSI_ENDPOINT}?api-version=2017-09-01&
/// resource=&clientid=` with the `secret` header.
async fn azure_ml(
    endpoint: &str,
    secret: &str,
    resource: &str,
    client_id: Option<&str>,
) -> Attempt {
    let client_id = client_id.map(str::to_owned).or_else(|| env("DEFAULT_IDENTITY_CLIENT_ID"));
    let mut params = vec![("api-version", "2017-09-01"), ("resource", resource)];
    if let Some(id) = &client_id {
        params.push(("clientid", id));
    }
    let reply = reqwest::Client::new()
        .get(with_query(endpoint, &params)?)
        .header("secret", secret)
        .send()
        .await
        .map_err(failed)?;
    let status = reply.status().as_u16();
    let body = reply.text().await.map_err(failed)?;
    mi_reply("Azure ML managed identity", status, &body)
}

/// `CloudShellCredential`: `POST {MSI_ENDPOINT}` with the form
/// `resource=` and `Metadata: true`; user-assigned identities are not
/// supported in Cloud Shell.
async fn cloud_shell(endpoint: &str, resource: &str, client_id: Option<&str>) -> Attempt {
    if client_id.is_some() {
        return Err(failed("Cloud Shell does not support user-assigned identities."));
    }
    let form = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("resource", resource)
        .finish();
    let reply = reqwest::Client::new()
        .post(endpoint)
        .header("Metadata", "true")
        .header("content-type", "application/x-www-form-urlencoded")
        .body(form)
        .send()
        .await
        .map_err(failed)?;
    let status = reply.status().as_u16();
    let body = reply.text().await.map_err(failed)?;
    mi_reply("Cloud Shell managed identity", status, &body)
}

/// The DER blocks of a PEM file, by label.
fn pem_blocks(text: &str) -> Vec<(String, Vec<u8>)> {
    use base64::Engine as _;
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("-----BEGIN ") {
        let after = &rest[start + 11..];
        let Some(label_end) = after.find("-----") else { break };
        let label = after[..label_end].to_owned();
        let body_start = &after[label_end + 5..];
        let end_marker = format!("-----END {label}-----");
        let Some(end) = body_start.find(&end_marker) else { break };
        let b64: String = body_start[..end].chars().filter(|c| !c.is_whitespace()).collect();
        if let Ok(der) = base64::engine::general_purpose::STANDARD.decode(b64) {
            out.push((label, der));
        }
        rest = &body_start[end + end_marker.len()..];
    }
    out
}

/// `CertificateCredential` of `EnvironmentCredential`: a client assertion
/// (RS256, `x5t` = SHA-1 thumbprint of the certificate, `x5c` with
/// `AZURE_CLIENT_SEND_CERTIFICATE_CHAIN`) as MSAL signs it, for the token
/// endpoint of the tenant. PEM files (keys encrypted with
/// `AZURE_CLIENT_CERTIFICATE_PASSWORD` too) and PKCS#12 files.
async fn certificate(
    tenant: &str,
    client_id: &str,
    path: &str,
    password: Option<String>,
    send_chain: bool,
    scope: &str,
) -> Attempt {
    let data = std::fs::read(path).map_err(failed)?;
    let token_endpoint = format!("{}/{tenant}/oauth2/v2.0/token", authority());
    let assertion =
        certificate_assertion(&data, password.as_deref(), client_id, &token_endpoint, send_chain)?;
    entra_token(
        tenant,
        &[
            ("grant_type", "client_credentials"),
            ("scope", scope),
            ("client_id", client_id),
            ("client_assertion_type", "urn:ietf:params:oauth:client-assertion-type:jwt-bearer"),
            ("client_assertion", assertion.expose()),
        ],
        Some(&assertion),
    )
    .await
}

/// `load_pem_certificate` / `load_pkcs12_certificate`: the RSA key and
/// the certificates (the signing one first). PEM keys may be PKCS#8
/// (encrypted with `password`) or PKCS#1; PKCS#12 files are opened with
/// `password` (empty when `None`).
fn load_certificate(
    data: &[u8],
    password: Option<&str>,
) -> std::result::Result<(aws_lc_rs::signature::RsaKeyPair, Vec<Vec<u8>>), Failure> {
    let rsa_error = || {
        failed(
            "CertificateCredential: The certificate must have an RSA private key because RS256 is \
             used for signing",
        )
    };
    let text = String::from_utf8_lossy(data);
    if !text.contains("-----BEGIN") {
        let store = p12_keystore::KeyStore::from_pkcs12(data, password.unwrap_or_default())
            .map_err(|e| failed(format!("CertificateCredential: cannot load PKCS#12: {e}")))?;
        let Some((_, chain)) = store.private_key_chain() else {
            return Err(failed(
                "CertificateCredential: The certificate must include its private key",
            ));
        };
        let key =
            aws_lc_rs::signature::RsaKeyPair::from_pkcs8(chain.key()).map_err(|_| rsa_error())?;
        let mut certs: Vec<Vec<u8>> = chain.chain().iter().map(|c| c.as_der().to_vec()).collect();
        for (_, entry) in store.entries() {
            if let p12_keystore::KeyStoreEntry::Certificate(cert) = entry
                && !certs.iter().any(|c| c.as_slice() == cert.as_der())
            {
                certs.push(cert.as_der().to_vec());
            }
        }
        return Ok((key, certs));
    }
    let blocks = pem_blocks(&text);
    let mut key = None;
    for (label, der) in &blocks {
        key = match label.as_str() {
            "PRIVATE KEY" => {
                Some(aws_lc_rs::signature::RsaKeyPair::from_pkcs8(der).map_err(|_| rsa_error())?)
            }
            "RSA PRIVATE KEY" => {
                Some(aws_lc_rs::signature::RsaKeyPair::from_der(der).map_err(|_| rsa_error())?)
            }
            "ENCRYPTED PRIVATE KEY" => {
                let Some(password) = password.filter(|p| !p.is_empty()) else {
                    return Err(failed(
                        "CertificateCredential: Password was not given but private key is encrypted",
                    ));
                };
                let info = pkcs8::EncryptedPrivateKeyInfo::try_from(der.as_slice())
                    .map_err(|e| failed(format!("CertificateCredential: {e}")))?;
                let document = info.decrypt(password).map_err(|_| {
                    failed("CertificateCredential: Bad decrypt. Incorrect password?")
                })?;
                Some(
                    aws_lc_rs::signature::RsaKeyPair::from_pkcs8(document.as_bytes())
                        .map_err(|_| rsa_error())?,
                )
            }
            _ => continue,
        };
        break;
    }
    let Some(key) = key else { return Err(rsa_error()) };
    let certs = blocks.into_iter().filter(|(l, _)| l == "CERTIFICATE").map(|(_, d)| d).collect();
    Ok((key, certs))
}

/// The signed client assertion of a PEM certificate file for
/// `token_endpoint`.
fn certificate_assertion(
    data: &[u8],
    password: Option<&str>,
    client_id: &str,
    token_endpoint: &str,
    send_chain: bool,
) -> std::result::Result<SecretString, Failure> {
    use base64::Engine as _;
    let (key, certs) = load_certificate(data, password)?;
    let Some(cert) = certs.first() else {
        return Err(failed("CertificateCredential: the certificate file has no certificate"));
    };
    let thumbprint = aws_lc_rs::digest::digest(&aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY, cert);
    let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let mut header =
        serde_json::json!({"alg": "RS256", "typ": "JWT", "x5t": b64.encode(thumbprint.as_ref())});
    if send_chain {
        let chain: Vec<String> =
            certs.iter().map(|c| base64::engine::general_purpose::STANDARD.encode(c)).collect();
        header["x5c"] = Value::from(chain);
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(failed)?
        .as_secs();
    let mut jti = [0u8; 16];
    aws_lc_rs::rand::fill(&mut jti).map_err(|_| failed("random"))?;
    let jti: String = jti.iter().map(|b| format!("{b:02x}")).collect();
    let claims = serde_json::json!({
        "aud": token_endpoint, "iss": client_id, "sub": client_id,
        "exp": now + 600, "iat": now, "jti": jti,
    });
    let input = format!("{}.{}", b64.encode(header.to_string()), b64.encode(claims.to_string()));
    let mut signature = vec![0; key.public_modulus_len()];
    key.sign(
        &aws_lc_rs::signature::RSA_PKCS1_SHA256,
        &aws_lc_rs::rand::SystemRandom::new(),
        input.as_bytes(),
        &mut signature,
    )
    .map_err(|_| failed("CertificateCredential: signing failed"))?;
    Ok(SecretString::new(format!("{input}.{}", b64.encode(&signature))))
}

/// `get_safe_working_dir`: `%SYSTEMROOT%` on Windows, else `/bin`.
fn safe_dir(tool: &str) -> std::result::Result<PathBuf, Failure> {
    if cfg!(windows) {
        env("SYSTEMROOT").map(PathBuf::from).ok_or_else(|| {
            Failure::Unavailable(format!("{tool} expects a 'SystemRoot' environment variable"))
        })
    } else {
        Ok(PathBuf::from("/bin"))
    }
}

/// `sanitize_output`: access tokens of CLI output replaced.
fn sanitize(output: &str) -> String {
    let mut out = String::new();
    let mut rest = output;
    while let Some(start) = rest.find("\"accessToken\": \"") {
        out.push_str(&rest[..start]);
        out.push_str("****");
        let after = &rest[start + "\"accessToken\": \"".len()..];
        rest = match after.find('"') {
            Some(end) => &after[end + 1..],
            None => "",
        };
    }
    out.push_str(rest);
    out
}

/// `AzureCliCredential`: `az account get-access-token --output json
/// --resource R` (with `--tenant` from `AZURE_TENANT_ID` unset, as the
/// chain passes no tenant).
async fn azure_cli(scope: &str) -> Attempt {
    const NOT_FOUND: &str = "Azure CLI not found on path";
    let az = if cfg!(windows) { which("az.cmd").or_else(|| which("az")) } else { which("az") };
    let az = az.ok_or_else(|| Failure::Unavailable(NOT_FOUND.into()))?;
    let cwd = safe_dir("Azure CLI")?;
    let args: Vec<String> = ["account", "get-access-token", "--output", "json", "--resource"]
        .iter()
        .map(|s| (*s).to_owned())
        .chain([scope_to_resource(scope).to_owned()])
        .collect();
    let out = match run_cli(
        &az,
        &args,
        Some(&cwd),
        &[("AZURE_CORE_NO_COLOR", "true")],
        Some(Duration::from_secs(10)),
    )
    .await
    {
        Ok(out) => out,
        Err(CliError::Start(_)) => {
            return Err(Failure::Unavailable(format!("Failed to execute '{}'", az.display())));
        }
        Err(CliError::Timeout) => {
            return Err(Failure::Unavailable("Failed to invoke the Azure CLI".into()));
        }
    };
    if out.code != Some(0) {
        if out.code == Some(127) || out.stderr.starts_with("'az' is not recognized") {
            return Err(Failure::Unavailable(NOT_FOUND.into()));
        }
        if (out.stderr.contains("az login") || out.stderr.contains("az account set"))
            && !out.stderr.contains("AADSTS")
        {
            return Err(Failure::Unavailable("Please run 'az login' to set up an account".into()));
        }
        let message = if out.stderr.is_empty() {
            "Failed to invoke Azure CLI".to_owned()
        } else {
            sanitize(&out.stderr)
        };
        return Err(Failure::Unavailable(message));
    }
    let parsed = serde_json::from_str::<Value>(&out.stdout).ok().and_then(|token| {
        let access = token.get("accessToken")?.as_str()?.to_owned();
        let lifetime = match token.get("expires_on") {
            Some(v) => until_unix(v.as_f64().or_else(|| v.as_str()?.parse().ok())?),
            None => {
                let at = chrono::NaiveDateTime::parse_from_str(
                    token.get("expiresOn")?.as_str()?,
                    "%Y-%m-%d %H:%M:%S%.f",
                )
                .ok()?;
                (at - chrono::Local::now().naive_local()).to_std().unwrap_or(Duration::ZERO)
            }
        };
        Some((SecretString::new(access), lifetime))
    });
    parsed.ok_or_else(|| {
        Failure::Failed(format!(
            "Unexpected output from Azure CLI: '{}'. \nTo mitigate this issue, please refer to the \
             troubleshooting guidelines here at \
             https://aka.ms/azsdk/python/identity/azclicredential/troubleshoot.",
            sanitize(&out.stdout)
        ))
    })
}

/// The script of `AzurePowerShellCredential` (`SCRIPT`).
fn powershell_script(resource: &str) -> String {
    format!(
        "$ErrorActionPreference = 'Stop'\n[version]$minimumVersion = '2.2.0'\n\n$m = Import-Module \
         Az.Accounts -MinimumVersion $minimumVersion -PassThru -ErrorAction SilentlyContinue\n\nif \
         (! $m) {{\n    Write-Output NO_AZ_ACCOUNT_MODULE\n    exit\n}}\n\n$params = @{{ \
         'ResourceUrl' = '{resource}'; 'WarningAction' = 'Ignore' }}\n\n$tenantId = ''\nif \
         ($tenantId.Length -gt 0) {{\n    $params['TenantId'] = $tenantId\n}}\n\nif ($m.Version \
         -ge [version]'2.17.0' -and $m.Version -lt [version]'5.0.0') {{\n    \
         $params['AsSecureString'] = $true\n}}\n\n$token = Get-AzAccessToken @params\n$tokenValue \
         = $token.Token\nif ($tokenValue -is [System.Security.SecureString]) {{\n    if \
         ($PSVersionTable.PSVersion.Major -lt 7) {{\n        $ssPtr = \
         [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($tokenValue)\n        try \
         {{\n            $tokenValue = \
         [System.Runtime.InteropServices.Marshal]::PtrToStringBSTR($ssPtr)\n        }}\n        \
         finally {{\n            \
         [System.Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ssPtr)\n        }}\n    }}\n    \
         else {{\n        $tokenValue = $tokenValue | ConvertFrom-SecureString -AsPlainText\n    \
         }}\n}}\nWrite-Output \"`nazsdk%$($tokenValue)%$($token.ExpiresOn.ToUnixTimeSeconds())`n\"\n"
    )
}

/// `AzurePowerShellCredential`: `pwsh -NoProfile -NonInteractive
/// -EncodedCommand ...` through `cmd /c` (Windows, retried with
/// `powershell` when `pwsh` is missing) or `/bin/sh -c`.
async fn azure_powershell(scope: &str) -> Attempt {
    use base64::Engine as _;
    let script = powershell_script(scope_to_resource(scope));
    let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let encoded = base64::engine::general_purpose::STANDARD.encode(utf16);
    let cwd = safe_dir("Azure PowerShell")?;
    let command = format!("pwsh -NoProfile -NonInteractive -EncodedCommand {encoded}");
    let invoke = |command: String| {
        let cwd = cwd.clone();
        async move {
            if cfg!(windows) {
                run_cli(
                    std::path::Path::new("cmd"),
                    &["/c".into(), format!("{command} & exit")],
                    Some(&cwd),
                    &[],
                    Some(Duration::from_secs(10)),
                )
                .await
            } else {
                run_cli(
                    std::path::Path::new("/bin/sh"),
                    &["-c".into(), command],
                    Some(&cwd),
                    &[],
                    Some(Duration::from_secs(10)),
                )
                .await
            }
        }
    };
    let failed = || {
        Failure::Unavailable(
            "Failed to invoke PowerShell.\nTo mitigate this issue, please refer to the \
             troubleshooting guidelines here at \
             https://aka.ms/azsdk/python/identity/powershellcredential/troubleshoot."
                .into(),
        )
    };
    let mut out = invoke(command.clone()).await.map_err(|_| failed())?;
    if cfg!(windows) && (out.stderr.contains("' is not recognized") || out.code == Some(9009)) {
        out = invoke(command.replacen("pwsh", "powershell", 1)).await.map_err(|_| failed())?;
    }
    if out.code == Some(0) {
        if out.stdout.contains("NO_AZ_ACCOUNT_MODULE") {
            return Err(Failure::Unavailable("Az.Account module >= 2.2.0 is not installed".into()));
        }
    } else if out.code == Some(127) || out.stderr.contains("' is not recognized") {
        return Err(Failure::Unavailable("PowerShell is not installed".into()));
    } else if out.stderr.contains("Run Connect-AzAccount to login") {
        return Err(Failure::Unavailable(
            "Please run \"Connect-AzAccount\" to set up account".into(),
        ));
    } else if out.stderr.contains("AuthorizationManager check failed") {
        return Err(Failure::Unavailable(
            "Execution policy prevented invoking Azure PowerShell".into(),
        ));
    } else {
        return Err(Failure::Unavailable(
            "Failed to invoke PowerShell. Enable debug logging for additional information.".into(),
        ));
    }
    for line in out.stdout.split_whitespace() {
        if let Some(rest) = line.strip_prefix("azsdk%")
            && let Some((token, expires)) = rest.split_once('%')
            && let Ok(expires) = expires.parse::<f64>()
        {
            return Ok((SecretString::new(token), until_unix(expires)));
        }
    }
    Err(Failure::Unavailable(format!(
        "Unexpected output from Get-AzAccessToken: \"{}\"",
        out.stdout
    )))
}

/// `AzureDeveloperCliCredential`: `azd auth token --output json
/// --no-prompt --scope S`.
async fn azd(scope: &str) -> Attempt {
    const NOT_FOUND: &str = "Azure Developer CLI could not be found. Please visit \
                             https://aka.ms/azure-dev for installation instructions and then,once \
                             installed, authenticate to your Azure account using 'azd auth login'.";
    let program = which("azd").ok_or_else(|| Failure::Unavailable(NOT_FOUND.into()))?;
    let cwd = safe_dir("Azure Developer CLI credential")?;
    let args: Vec<String> = ["auth", "token", "--output", "json", "--no-prompt", "--scope", scope]
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let out = match run_cli(
        &program,
        &args,
        Some(&cwd),
        &[("NO_COLOR", "true")],
        Some(Duration::from_secs(10)),
    )
    .await
    {
        Ok(out) => out,
        Err(CliError::Start(_)) => {
            return Err(Failure::Unavailable(format!("Failed to execute '{}'", program.display())));
        }
        Err(CliError::Timeout) => {
            return Err(Failure::Unavailable("Failed to invoke the Azure Developer CLI".into()));
        }
    };
    if out.code != Some(0) {
        if out.code == Some(127) || out.stderr.starts_with("'azd' is not recognized") {
            return Err(Failure::Unavailable(NOT_FOUND.into()));
        }
        let combined = format!("{}\n{}", out.stdout, out.stderr);
        if combined.contains("not logged in, run `azd auth login` to login")
            && !combined.contains("AADSTS")
        {
            return Err(Failure::Unavailable(
                "Please run 'azd auth login' from a command prompt to authenticate before using \
                 this credential."
                    .into(),
            ));
        }
        let message = if out.stderr.is_empty() {
            "Failed to invoke Azure Developer CLI".to_owned()
        } else {
            sanitize(&out.stderr)
        };
        return Err(Failure::Unavailable(message));
    }
    let parsed = serde_json::from_str::<Value>(&out.stdout).ok().and_then(|token| {
        let at = chrono::NaiveDateTime::parse_from_str(
            token.get("expiresOn")?.as_str()?,
            "%Y-%m-%dT%H:%M:%SZ",
        )
        .ok()?;
        let lifetime = until_unix(at.and_utc().timestamp() as f64);
        Some((SecretString::new(token.get("token")?.as_str()?), lifetime))
    });
    parsed.ok_or_else(|| {
        Failure::Failed(format!(
            "Unexpected output from Azure Developer CLI: '{}'.",
            sanitize(&out.stdout)
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn certificate_assertions() {
        use aws_lc_rs::encoding::AsDer as _;
        use base64::Engine as _;
        let key = aws_lc_rs::rsa::KeyPair::generate(aws_lc_rs::rsa::KeySize::Rsa2048).unwrap();
        let der = key.as_der().unwrap();
        let std = base64::engine::general_purpose::STANDARD;
        let pem = format!(
            "-----BEGIN PRIVATE KEY-----\n{}\n-----END PRIVATE KEY-----\n-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            std.encode(der.as_ref()),
            std.encode(b"certificate bytes"),
        );
        let assertion =
            certificate_assertion(pem.as_bytes(), None, "cid", "https://login/t/token", true)
                .unwrap();
        let parts: Vec<&str> = assertion.expose().split('.').collect();
        assert_eq!(parts.len(), 3);
        let b64 = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        let header: Value = serde_json::from_slice(&b64.decode(parts[0]).unwrap()).unwrap();
        let thumb = aws_lc_rs::digest::digest(
            &aws_lc_rs::digest::SHA1_FOR_LEGACY_USE_ONLY,
            b"certificate bytes",
        );
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["x5t"], b64.encode(thumb.as_ref()));
        assert_eq!(header["x5c"][0], std.encode(b"certificate bytes"));
        let claims: Value = serde_json::from_slice(&b64.decode(parts[1]).unwrap()).unwrap();
        assert_eq!(claims["aud"], "https://login/t/token");
        assert_eq!(claims["iss"], "cid");
        assert_eq!(claims["sub"], "cid");
        // An encrypted PKCS#8 key opens with its password only.
        let info = pkcs8::PrivateKeyInfo::try_from(der.as_ref()).unwrap();
        let params =
            pkcs8::pkcs5::pbes2::Parameters::pbkdf2_sha256_aes256cbc(2048, &[7; 16], &[9; 16])
                .unwrap();
        let encrypted = info.encrypt_with_params(params, "pw").unwrap();
        let pem = format!(
            "-----BEGIN ENCRYPTED PRIVATE KEY-----\n{}\n-----END ENCRYPTED PRIVATE KEY-----\n-----BEGIN CERTIFICATE-----\n{}\n-----END CERTIFICATE-----\n",
            std.encode(encrypted.as_bytes()),
            std.encode(b"certificate bytes"),
        );
        assert!(certificate_assertion(pem.as_bytes(), Some("pw"), "c", "a", false).is_ok());
        assert!(certificate_assertion(pem.as_bytes(), Some("bad"), "c", "a", false).is_err());
        assert!(certificate_assertion(pem.as_bytes(), None, "c", "a", false).is_err());
        assert!(certificate_assertion(b"not pkcs12", None, "c", "a", false).is_err());
        assert!(
            certificate_assertion(
                b"-----BEGIN ENCRYPTED PRIVATE KEY-----\nAA==\n-----END ENCRYPTED PRIVATE KEY-----",
                None,
                "c",
                "a",
                false
            )
            .is_err()
        );
    }

    #[tokio::test]
    async fn azure_ml_and_cloud_shell_managed_identities() {
        use wiremock::matchers::{body_string, header, method, query_param};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        let expires =
            (std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs()
                + 3600)
                .to_string();
        Mock::given(method("GET"))
            .and(query_param("api-version", "2017-09-01"))
            .and(query_param("resource", "https://res"))
            .and(query_param("clientid", "abc"))
            .and(header("secret", "s3"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    serde_json::json!({"access_token": "ml", "expires_on": expires}),
                ),
            )
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(header("metadata", "true"))
            .and(body_string("resource=https%3A%2F%2Fres"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(
                    serde_json::json!({"access_token": "cs", "expires_on": expires}),
                ),
            )
            .mount(&server)
            .await;
        let (token, lifetime) =
            azure_ml(&format!("{}/msi/token", server.uri()), "s3", "https://res", Some("abc"))
                .await
                .unwrap();
        assert_eq!(token.expose(), "ml");
        assert!(lifetime.as_secs() > 3000);
        let (token, _) =
            cloud_shell(&format!("{}/cs", server.uri()), "https://res", None).await.unwrap();
        assert_eq!(token.expose(), "cs");
        assert!(cloud_shell(&server.uri(), "r", Some("id")).await.is_err());
        // Service Fabric needs HTTPS and a SHA-1 thumbprint.
        assert!(service_fabric("http://x", "h", &"a".repeat(40), "r").await.is_err());
        assert!(service_fabric("https://x", "h", "zz", "r").await.is_err());
    }

    #[test]
    fn scopes_and_sanitizing() {
        assert_eq!(scope_to_resource("https://ai.azure.com/.default"), "https://ai.azure.com");
        assert_eq!(sanitize(r#"{"accessToken": "abc", "x": 1}"#), r#"{****, "x": 1}"#);
        assert!(powershell_script("https://r").contains("'ResourceUrl' = 'https://r'"));
    }
}
