//! The AlloyDB Python Connector's `AsyncConnector` (lazy refresh) as
//! `AlloyDBEngine.from_instance` uses it with asyncpg: the instance's
//! addresses from the Admin API (`v1beta` `connectionInfo`), an ephemeral
//! client certificate for a fresh RSA 2048 key
//! (`generateClientCertificate`, one hour), direct TLS 1.3 to port 5433
//! verified against the cluster's CA, and, for IAM database
//! authentication, an `alloydb.login` access token as the password.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use deadpool_postgres::{Connect, Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use langchain_core::{Error, Result, SecretString};
use langchain_google_vertexai::GoogleCredentials;
use langchain_http::{HttpClient, HttpConfig, TokenSource};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite, ReadBuf};

use super::pgvector::ConnectOptions;

/// The Admin API of `AlloyDBClient`.
pub const ALLOYDB_API_ENDPOINT: &str = "https://alloydb.googleapis.com";
/// `SERVER_PROXY_PORT`.
const SERVER_PROXY_PORT: u16 = 5433;
/// The lazy refresh renews the certificate this long before it expires.
const REFRESH_BUFFER: Duration = Duration::from_secs(4 * 60);
const ALLOYDB_LOGIN_SCOPE: &str = "https://www.googleapis.com/auth/alloydb.login";
const USERINFO_EMAIL_SCOPE: &str = "https://www.googleapis.com/auth/userinfo.email";

/// `IPTypes`: which address of the instance to connect to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IPTypes {
    /// `PUBLIC` (`publicIpAddress`), the default of `from_instance`.
    #[default]
    Public,
    /// `PRIVATE` (`ipAddress`).
    Private,
    /// `PSC` (`pscDnsName`).
    Psc,
}

impl IPTypes {
    /// Python's `IPTypes(ip_type.upper())`.
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_uppercase().as_str() {
            "PUBLIC" => Ok(Self::Public),
            "PRIVATE" => Ok(Self::Private),
            "PSC" => Ok(Self::Psc),
            _ => Err(Error::InvalidInput(format!(
                "Incorrect value for ip_type, got '{name}'. Want one of: 'PUBLIC', 'PRIVATE', \
                 'PSC'."
            ))),
        }
    }

    fn value(self) -> &'static str {
        match self {
            Self::Public => "PUBLIC",
            Self::Private => "PRIVATE",
            Self::Psc => "PSC",
        }
    }
}

/// An AlloyDB instance and how to reach its Admin API.
#[derive(Clone)]
pub struct AlloyDBInstance {
    /// `project_id`.
    pub project_id: String,
    /// `region`.
    pub region: String,
    /// `cluster`.
    pub cluster: String,
    /// `instance`.
    pub instance: String,
    /// `ip_type` (public by default).
    pub ip_type: IPTypes,
    /// The Admin API endpoint ([`ALLOYDB_API_ENDPOINT`]).
    pub admin_api: HttpConfig,
    /// The token info endpoint (`https://oauth2.googleapis.com`) used to
    /// learn the IAM principal of user credentials.
    pub token_info: HttpConfig,
    /// The credentials of the Admin API (application default ones when
    /// `None`).
    pub credentials: Option<Arc<dyn TokenSource>>,
    /// The credentials whose token is the IAM database password
    /// (application default ones with the `alloydb.login` scope when
    /// `None`).
    pub db_credentials: Option<Arc<dyn TokenSource>>,
}

impl std::fmt::Debug for AlloyDBInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AlloyDBInstance")
            .field("project_id", &self.project_id)
            .field("region", &self.region)
            .field("cluster", &self.cluster)
            .field("instance", &self.instance)
            .field("ip_type", &self.ip_type)
            .finish_non_exhaustive()
    }
}

impl AlloyDBInstance {
    /// The instance, reached at its public address through the Admin API.
    pub fn new(
        project_id: impl Into<String>,
        region: impl Into<String>,
        cluster: impl Into<String>,
        instance: impl Into<String>,
    ) -> Self {
        Self {
            project_id: project_id.into(),
            region: region.into(),
            cluster: cluster.into(),
            instance: instance.into(),
            ip_type: IPTypes::Public,
            admin_api: HttpConfig::new(ALLOYDB_API_ENDPOINT),
            token_info: HttpConfig::new("https://oauth2.googleapis.com"),
            credentials: None,
            db_credentials: None,
        }
    }

    fn admin(&self) -> Result<HttpClient> {
        let token: Arc<dyn TokenSource> = match &self.credentials {
            Some(token) => token.clone(),
            None => Arc::new(GoogleCredentials::application_default()?),
        };
        Ok(HttpClient::new("alloydb", self.admin_api.clone())?
            .with_header("user-agent", super::alloydb::USER_AGENT)?
            .with_token_source("authorization", "Bearer ", token))
    }

    fn cluster_path(&self) -> String {
        let q = |s: &str| url::form_urlencoded::byte_serialize(s.as_bytes()).collect::<String>();
        format!(
            "/v1beta/projects/{}/locations/{}/clusters/{}",
            q(&self.project_id),
            q(&self.region),
            q(&self.cluster)
        )
    }
}

/// What a refresh yields: the addresses, the CA, and the client
/// certificate chain with its key.
#[derive(Clone)]
pub(crate) struct ConnectionInfo {
    pub(crate) ip_addrs: HashMap<&'static str, String>,
    ca: CertificateDer<'static>,
    chain: Vec<CertificateDer<'static>>,
    key: Arc<PrivatePkcs8KeyDer<'static>>,
    expires: Instant,
}

/// `generate_keys`: an RSA 2048 key (exponent 65537) and its public key
/// as PEM `SubjectPublicKeyInfo`.
pub(crate) fn generate_keys() -> Result<(PrivatePkcs8KeyDer<'static>, String)> {
    use aws_lc_rs::encoding::AsDer as _;
    use aws_lc_rs::signature::KeyPair as _;
    use base64::Engine as _;
    let key = aws_lc_rs::rsa::KeyPair::generate(aws_lc_rs::rsa::KeySize::Rsa2048)
        .map_err(|_| Error::Config("cannot generate an RSA key".into()))?;
    let private = key.as_der().map_err(|_| Error::Config("cannot encode the RSA key".into()))?;
    let public = key
        .public_key()
        .as_der()
        .map_err(|_| Error::Config("cannot encode the RSA public key".into()))?;
    let b64 = base64::engine::general_purpose::STANDARD.encode(public.as_ref());
    let mut pem = String::from("-----BEGIN PUBLIC KEY-----\n");
    for line in b64.as_bytes().chunks(64) {
        pem.push_str(&String::from_utf8_lossy(line));
        pem.push('\n');
    }
    pem.push_str("-----END PUBLIC KEY-----\n");
    Ok((PrivatePkcs8KeyDer::from(private.as_ref().to_vec()), pem))
}

fn pem_certificates(pem: &str) -> Result<Vec<CertificateDer<'static>>> {
    use rustls::pki_types::pem::PemObject;
    CertificateDer::pem_slice_iter(pem.as_bytes())
        .map(|c| c.map_err(|e| Error::Parse(format!("bad PEM certificate: {e}"))))
        .collect()
}

/// `RefreshAheadCache`/`LazyRefreshCache` refresh: `_get_metadata` and
/// `_get_client_certificate`.
pub(crate) async fn refresh(instance: &AlloyDBInstance) -> Result<ConnectionInfo> {
    let admin = instance.admin()?;
    let cluster = instance.cluster_path();
    let q = |s: &str| url::form_urlencoded::byte_serialize(s.as_bytes()).collect::<String>();
    let info: Value = admin
        .get_json(&format!("{cluster}/instances/{}/connectionInfo", q(&instance.instance)))
        .await?;
    let mut ip_addrs = HashMap::new();
    let text = |key: &str| info.get(key).and_then(Value::as_str).filter(|s| !s.is_empty());
    if let Some(ip) = text("ipAddress") {
        ip_addrs.insert("PRIVATE", ip.to_owned());
    }
    if let Some(ip) = text("publicIpAddress") {
        ip_addrs.insert("PUBLIC", ip.to_owned());
    }
    if let Some(dns) = text("pscDnsName") {
        ip_addrs.insert("PSC", dns.trim_end_matches('.').to_owned());
    }
    let (key, public_key) = generate_keys()?;
    let started = Instant::now();
    let reply: Value = admin
        .post_json(
            &format!("{cluster}:generateClientCertificate"),
            &json!({"publicKey": public_key, "certDuration": "3600s", "useMetadataExchange": false}),
        )
        .await?;
    let ca = reply.get("caCert").and_then(Value::as_str).unwrap_or_default();
    let ca = pem_certificates(ca)?
        .into_iter()
        .next()
        .ok_or_else(|| Error::Parse("the AlloyDB reply has no CA certificate".into()))?;
    let mut chain = Vec::new();
    for pem in reply.get("pemCertificateChain").and_then(Value::as_array).into_iter().flatten() {
        chain.extend(pem_certificates(pem.as_str().unwrap_or_default())?);
    }
    Ok(ConnectionInfo {
        ip_addrs,
        ca,
        chain,
        key: Arc::new(key),
        expires: started + Duration::from_secs(3600),
    })
}

/// How a connection signs in.
#[derive(Clone)]
enum Auth {
    Basic(SecretString),
    Iam(Arc<dyn TokenSource>),
}

/// The deadpool connector of one instance.
struct Connector {
    instance: AlloyDBInstance,
    user: String,
    database: String,
    auth: Auth,
    cache: tokio::sync::Mutex<Option<ConnectionInfo>>,
}

impl Connector {
    async fn info(&self) -> Result<ConnectionInfo> {
        let mut cache = self.cache.lock().await;
        if let Some(info) = cache.as_ref()
            && Instant::now() + REFRESH_BUFFER < info.expires
        {
            return Ok(info.clone());
        }
        let info = refresh(&self.instance).await?;
        *cache = Some(info.clone());
        Ok(info)
    }

    async fn prepare(&self) -> Result<(tokio_postgres::Config, rustls::ClientConfig)> {
        let info = self.info().await?;
        let ip_type = self.instance.ip_type.value();
        let host = info.ip_addrs.get(ip_type).ok_or_else(|| {
            Error::InvalidInput(format!(
                "AlloyDB instance does not have an IP addresses matching type: '{ip_type}'"
            ))
        })?;
        let mut roots = rustls::RootCertStore::empty();
        roots.add(info.ca.clone()).map_err(|e| Error::Config(format!("bad AlloyDB CA: {e}")))?;
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let tls = rustls::ClientConfig::builder_with_provider(provider)
            .with_protocol_versions(&[&rustls::version::TLS13])
            .map_err(|e| Error::Config(format!("TLS: {e}")))?
            .with_root_certificates(roots)
            .with_client_auth_cert(info.chain.clone(), PrivateKeyDer::Pkcs8(info.key.clone_key()))
            .map_err(|e| Error::Config(format!("TLS client certificate: {e}")))?;
        let password = match &self.auth {
            Auth::Basic(password) => password.clone(),
            Auth::Iam(token) => token.token().await?,
        };
        let mut config = tokio_postgres::Config::new();
        config
            .host(host)
            .port(SERVER_PROXY_PORT)
            .user(&self.user)
            .dbname(&self.database)
            .password(password.expose())
            .ssl_mode(tokio_postgres::config::SslMode::Require)
            .ssl_negotiation(tokio_postgres::config::SslNegotiation::Direct);
        Ok((config, tls))
    }
}

impl Connect for Connector {
    fn connect(
        &self,
        _pg_config: &tokio_postgres::Config,
    ) -> futures::future::BoxFuture<
        '_,
        std::result::Result<
            (tokio_postgres::Client, tokio::task::JoinHandle<()>),
            tokio_postgres::Error,
        >,
    > {
        Box::pin(async move {
            let (client, connection) = match self.prepare().await {
                Ok((config, tls)) => {
                    config.connect(tokio_postgres_rustls::MakeRustlsConnect::new(tls)).await?
                }
                // tokio-postgres errors cannot be built: a stream failing
                // with the cause makes one.
                Err(e) => {
                    let stream = FailStream(e.to_string());
                    let (client, connection) = tokio_postgres::Config::new()
                        .connect_raw(stream, tokio_postgres::NoTls)
                        .await?;
                    drop(connection);
                    return Ok((client, tokio::spawn(async {})));
                }
            };
            let handle = tokio::spawn(async move {
                let _ = connection.await;
            });
            Ok((client, handle))
        })
    }
}

/// A stream whose every read and write fails with a message.
struct FailStream(String);

impl AsyncRead for FailStream {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
        _buf: &mut ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Err(std::io::Error::other(self.0.clone())))
    }
}

impl AsyncWrite for FailStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
        _buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        std::task::Poll::Ready(Err(std::io::Error::other(self.0.clone())))
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        std::task::Poll::Ready(Ok(()))
    }
}

/// `_get_iam_principal_email`: a service account's email without
/// `.gserviceaccount.com`, else the `email` of the token info.
pub(crate) async fn iam_principal_email(
    credentials: &GoogleCredentials,
    token_info: &HttpConfig,
) -> Result<String> {
    if let Some(email) = credentials.service_account_email().await? {
        return Ok(email.replace(".gserviceaccount.com", ""));
    }
    let token = credentials.access_token().await?;
    let http = HttpClient::new("oauth2", token_info.clone())?.with_redacted(&token);
    let path = format!(
        "/tokeninfo?access_token={}",
        url::form_urlencoded::byte_serialize(token.expose().as_bytes()).collect::<String>()
    );
    let info: Value = http.get_json(&path).await?;
    info.get("email").and_then(Value::as_str).map(str::to_owned).ok_or_else(|| {
        Error::InvalidInput(
            "Failed to automatically obtain authenticated IAM principal's email address using \
             environment's ADC credentials!"
                .into(),
        )
    })
}

/// `AlloyDBEngine._create`: basic authentication with both `user` and
/// `password`, IAM database authentication with neither.
pub(crate) async fn connect(
    instance: AlloyDBInstance,
    database: &str,
    user: Option<&str>,
    password: Option<&str>,
    iam_account_email: Option<&str>,
    options: &ConnectOptions,
) -> Result<Pool> {
    let (user, auth) = match (user.filter(|u| !u.is_empty()), password.filter(|p| !p.is_empty())) {
        (Some(user), Some(password)) => {
            (user.to_owned(), Auth::Basic(SecretString::new(password.to_owned())))
        }
        (None, None) => {
            let user = match iam_account_email {
                Some(email) => email.to_owned(),
                None => {
                    let credentials = GoogleCredentials::application_default()?
                        .with_scopes(&[USERINFO_EMAIL_SCOPE])?;
                    iam_principal_email(&credentials, &instance.token_info).await?
                }
            };
            let token: Arc<dyn TokenSource> = match &instance.db_credentials {
                Some(token) => token.clone(),
                None => Arc::new(
                    GoogleCredentials::application_default()?
                        .with_scopes(&[ALLOYDB_LOGIN_SCOPE])?,
                ),
            };
            (user, Auth::Iam(token))
        }
        _ => {
            return Err(Error::InvalidInput(
                "Only one of 'user' or 'password' were specified. Either both should be \
                 specified to use basic user/password authentication or neither for IAM DB \
                 authentication."
                    .into(),
            ));
        }
    };
    let connector = Connector {
        instance,
        user,
        database: database.to_owned(),
        auth,
        cache: tokio::sync::Mutex::new(None),
    };
    let manager = Manager::from_connect(
        tokio_postgres::Config::new(),
        connector,
        ManagerConfig { recycling_method: RecyclingMethod::Fast },
    );
    let pool = Pool::builder(manager)
        .max_size(options.max_connections.max(1))
        .runtime(Runtime::Tokio1)
        .wait_timeout(Some(options.timeout))
        .create_timeout(Some(options.timeout))
        .recycle_timeout(Some(options.timeout))
        .build()
        .map_err(|e| Error::InvalidInput(format!("cannot build connection pool: {e}")))?;
    drop(pool.get().await.map_err(crate::postgres::pool_error)?);
    Ok(pool)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn keys_and_ip_types() {
        let (_, pem) = generate_keys().unwrap();
        assert!(pem.starts_with("-----BEGIN PUBLIC KEY-----\nMIIBIjAN"));
        assert_eq!(IPTypes::parse("psc").unwrap(), IPTypes::Psc);
        assert!(IPTypes::parse("x").is_err());
    }

    #[tokio::test]
    async fn refreshes_through_the_admin_api() {
        use wiremock::matchers::{body_partial_json, header, method, path};
        use wiremock::{Mock, MockServer, ResponseTemplate};
        let server = MockServer::start().await;
        let base = "/v1beta/projects/p/locations/r/clusters/c";
        Mock::given(method("GET"))
            .and(path(format!("{base}/instances/i/connectionInfo")))
            .and(header("authorization", "Bearer t"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "ipAddress": "10.0.0.2", "publicIpAddress": "34.1.2.3", "pscDnsName": "x.y.",
            })))
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path(format!("{base}:generateClientCertificate")))
            .and(body_partial_json(json!({"certDuration": "3600s", "useMetadataExchange": false})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "caCert": "-----BEGIN CERTIFICATE-----\nAAEC\n-----END CERTIFICATE-----\n",
                "pemCertificateChain": ["-----BEGIN CERTIFICATE-----\nAwQF\n-----END CERTIFICATE-----\n"],
            })))
            .mount(&server)
            .await;
        let mut instance = AlloyDBInstance::new("p", "r", "c", "i");
        instance.admin_api = HttpConfig::new(server.uri());
        instance.credentials =
            Some(Arc::new(GoogleCredentials::from_access_token(SecretString::new("t"))));
        let info = refresh(&instance).await.unwrap();
        assert_eq!(info.ip_addrs["PUBLIC"], "34.1.2.3");
        assert_eq!(info.ip_addrs["PSC"], "x.y");
        assert_eq!(info.chain.len(), 1);
        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[1].body).unwrap();
        assert!(body["publicKey"].as_str().unwrap().starts_with("-----BEGIN PUBLIC KEY-----"));
    }

    #[tokio::test]
    async fn basic_and_iam_users_must_not_mix() {
        let instance = AlloyDBInstance::new("p", "r", "c", "i");
        let options = ConnectOptions::default();
        let error = connect(instance, "db", Some("u"), None, None, &options).await.unwrap_err();
        assert!(error.to_string().contains("Only one of 'user' or 'password'"));
    }
}
