//! Connection pools.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use langchain_core::{Error, Result};
use tokio_postgres::config::{Config, Host, SslMode};

use crate::pool_error;

/// How [`connect_pool`] connects.
///
/// TLS certificates are always verified against the operating system's
/// trusted roots (or the Mozilla roots if it has none) plus those added with
/// [`ConnectOptions::with_root_certificate_pem`], also for
/// `sslmode=require`, which libpq would accept unverified.
#[derive(Clone)]
pub struct ConnectOptions {
    /// Most connections open at once. Default 8.
    pub max_connections: usize,
    /// Connections opened when the pool is created and kept open, like
    /// `min_size` of Python's `PoolConfig`: every second the pool drops idle
    /// connections the server ended and opens new ones while it has fewer.
    /// Default 1.
    pub min_connections: usize,
    /// Further connection parameters, such as `application_name` or
    /// `options`, like `kwargs` of Python's `PoolConfig`. They override the
    /// same parameters of the connection string. Default none.
    pub params: BTreeMap<String, String>,
    /// Longest wait to open a connection or to get a free one. Default 30
    /// seconds.
    pub timeout: Duration,
    #[cfg(feature = "tls")]
    root_certificates: Vec<rustls::pki_types::CertificateDer<'static>>,
}

impl Default for ConnectOptions {
    fn default() -> Self {
        Self {
            max_connections: 8,
            min_connections: 1,
            params: BTreeMap::new(),
            timeout: Duration::from_secs(30),
            #[cfg(feature = "tls")]
            root_certificates: Vec::new(),
        }
    }
}

impl fmt::Debug for ConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("ConnectOptions");
        debug
            .field("max_connections", &self.max_connections)
            .field("min_connections", &self.min_connections)
            .field("params", &self.params.keys().collect::<Vec<_>>())
            .field("timeout", &self.timeout);
        #[cfg(feature = "tls")]
        debug.field("root_certificates", &self.root_certificates.len());
        debug.finish()
    }
}

impl ConnectOptions {
    /// Sets the most connections open at once; at least one.
    #[must_use]
    pub fn with_max_connections(mut self, max: usize) -> Self {
        self.max_connections = max.max(1);
        self
    }

    /// Sets how many connections are opened at once and kept open; see
    /// [`ConnectOptions::min_connections`].
    #[must_use]
    pub fn with_min_connections(mut self, min: usize) -> Self {
        self.min_connections = min;
        self
    }

    /// Sets a connection parameter; see [`ConnectOptions::params`].
    #[must_use]
    pub fn with_param(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.params.insert(name.into(), value.into());
        self
    }

    /// Sets the longest wait to open a connection or to get a free one.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Also trusts the certificates in this PEM text, for servers with a
    /// private certificate authority.
    #[cfg(feature = "tls")]
    pub fn with_root_certificate_pem(mut self, pem: &[u8]) -> Result<Self> {
        use rustls::pki_types::CertificateDer;
        use rustls::pki_types::pem::PemObject;

        let before = self.root_certificates.len();
        for certificate in CertificateDer::pem_slice_iter(pem) {
            let certificate = certificate
                .map_err(|e| Error::InvalidInput(format!("bad PEM certificate: {e}")))?;
            self.root_certificates.push(certificate);
        }
        if self.root_certificates.len() == before {
            return Err(Error::InvalidInput("no certificate found in PEM text".into()));
        }
        Ok(self)
    }
}

/// Connection pool settings, Python's `PoolConfig`; convert them into
/// [`ConnectOptions`] for [`connect_pool`] and the `connect_with`
/// constructors of the checkpointer and the store.
///
/// ```
/// use langgraph_checkpoint_postgres::{ConnectOptions, PoolConfig};
///
/// let options: ConnectOptions = PoolConfig {
///     min_size: 5,
///     max_size: Some(20),
///     ..PoolConfig::default()
/// }
/// .with_kwarg("application_name", "agent")
/// .into();
/// assert_eq!((options.min_connections, options.max_connections), (5, 20));
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolConfig {
    /// Connections kept open; Python's default 1.
    pub min_size: usize,
    /// Most connections open at once; `None` means `min_size`, as in
    /// `psycopg_pool`.
    pub max_size: Option<usize>,
    /// Further connection parameters, overriding those of the connection
    /// string. The psycopg-only `autocommit`, `prepare_threshold` and
    /// `row_factory` have no counterpart: statements here always run in
    /// autocommit mode and rows are always read by column name.
    pub kwargs: BTreeMap<String, String>,
}

impl Default for PoolConfig {
    fn default() -> Self {
        Self { min_size: 1, max_size: None, kwargs: BTreeMap::new() }
    }
}

impl PoolConfig {
    /// Adds a connection parameter.
    #[must_use]
    pub fn with_kwarg(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.kwargs.insert(name.into(), value.into());
        self
    }
}

impl From<PoolConfig> for ConnectOptions {
    fn from(config: PoolConfig) -> Self {
        let max = config.max_size.unwrap_or(config.min_size);
        Self {
            max_connections: max.max(1),
            min_connections: config.min_size,
            params: config.kwargs,
            ..Self::default()
        }
    }
}

/// How often a pool with [`ConnectOptions::min_connections`] checks that it
/// still has that many connections.
const REFILL_INTERVAL: Duration = Duration::from_secs(1);

/// Opens a pool from a `postgres://` URL or a `key=value` connection string
/// and checks that one connection works.
///
/// [`ConnectOptions::params`] override parameters of the connection string;
/// [`ConnectOptions::min_connections`] connections are opened before this
/// returns and kept open by a background task, which ends when the pool is
/// closed or dropped. More than [`ConnectOptions::max_connections`] is an
/// error.
///
/// `sslmode=disable` connects in plaintext, `prefer` (the default) uses TLS
/// when the server offers it, and `require` insists on it. Errors never
/// contain the password.
pub async fn connect_pool(url: &str, options: &ConnectOptions) -> Result<Pool> {
    let max = options.max_connections.max(1);
    if options.min_connections > max {
        return Err(Error::InvalidInput(format!(
            "min_connections ({}) is larger than max_connections ({max})",
            options.min_connections
        )));
    }
    let extra = params_conninfo(&options.params)?;
    let secrets = [url, extra.as_str()];
    let base = Config::from_str(url).map_err(|e| {
        Error::InvalidInput(redact_all(
            &format!("invalid PostgreSQL connection string: {e}"),
            &secrets,
        ))
    })?;
    let mut config = if options.params.is_empty() {
        base
    } else {
        let extra_config = Config::from_str(&extra).map_err(|e| {
            Error::InvalidInput(redact_all(&format!("invalid connection parameter: {e}"), &secrets))
        })?;
        merge(base, &extra_config, &options.params.keys().map(String::as_str).collect())
    };
    if config.get_connect_timeout().is_none() {
        config.connect_timeout(options.timeout);
    }
    let manager_config = ManagerConfig { recycling_method: RecyclingMethod::Fast };
    let manager = match config.get_ssl_mode() {
        SslMode::Disable => Manager::from_config(config, tokio_postgres::NoTls, manager_config),
        _ => with_tls(config, manager_config, options)?,
    };
    let pool = Pool::builder(manager)
        .max_size(max)
        .runtime(Runtime::Tokio1)
        .wait_timeout(Some(options.timeout))
        .create_timeout(Some(options.timeout))
        .recycle_timeout(Some(options.timeout))
        .build()
        .map_err(|e| Error::InvalidInput(format!("cannot build connection pool: {e}")))?;
    let opened = options.min_connections.max(1);
    let connections = take_connections(&pool, opened).await;
    drop(connections.map_err(|e| redact_error(pool_error(e), &secrets))?);
    if options.min_connections > 0
        && let Ok(runtime) = tokio::runtime::Handle::try_current()
    {
        runtime.spawn(keep_open(pool.weak(), options.min_connections));
    }
    Ok(pool)
}

/// Takes `count` connections at once, so that the pool opens that many.
async fn take_connections(
    pool: &Pool,
    count: usize,
) -> std::result::Result<Vec<deadpool_postgres::Object>, deadpool_postgres::PoolError> {
    futures::future::join_all((0..count).map(|_| pool.get())).await.into_iter().collect()
}

/// Keeps at least `min` connections in the pool, like `psycopg_pool`, which
/// replaces connections it had to drop. deadpool never closes idle
/// connections on its own and drops broken ones only when it hands them out;
/// this drops idle broken ones as well.
async fn keep_open(pool: deadpool_postgres::WeakPool, min: usize) {
    let mut ticks = tokio::time::interval(REFILL_INTERVAL);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        ticks.tick().await;
        let Some(pool) = pool.upgrade() else { return };
        if pool.is_closed() {
            return;
        }
        // Idle connections the server ended are dropped now rather than
        // when they are next handed out, so that they are replaced.
        drop(pool.retain(|client, _| !client.is_closed()));
        let status = pool.status();
        if status.size >= min {
            continue;
        }
        // Idle connections are handed out first, so taking these many at
        // once opens exactly the missing ones.
        let take = min - status.size + status.available;
        // Failures are retried on the next tick, as `psycopg_pool` does.
        let _ = take_connections(&pool, take).await;
    }
}

/// The parameters as a `key='value'` connection string.
fn params_conninfo(params: &BTreeMap<String, String>) -> Result<String> {
    let mut text = String::new();
    for (name, value) in params {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
            return Err(Error::InvalidInput(format!("invalid connection parameter name `{name}`")));
        }
        let escaped = value.replace('\\', "\\\\").replace('\'', "\\'");
        text.push_str(&format!("{name}='{escaped}' "));
    }
    Ok(text)
}

/// `base` with the parameters named in `given` taken from `extra`, as libpq
/// lets keyword arguments override the connection string.
fn merge(base: Config, extra: &Config, given: &BTreeSet<&str>) -> Config {
    const HOSTS: [&str; 3] = ["host", "hostaddr", "port"];
    if HOSTS.iter().any(|key| given.contains(key)) {
        // Hosts cannot be removed from a configuration, so start from the
        // parameters and add the rest of the connection string.
        let mut merged = extra.clone();
        for key in SCALARS.iter().chain(&HOSTS).filter(|key| !given.contains(*key)) {
            copy(&mut merged, &base, key);
        }
        merged
    } else {
        let mut merged = base;
        for key in given {
            copy(&mut merged, extra, key);
        }
        merged
    }
}

const SCALARS: [&str; 16] = [
    "user",
    "password",
    "dbname",
    "options",
    "application_name",
    "sslmode",
    "sslnegotiation",
    "connect_timeout",
    "tcp_user_timeout",
    "keepalives",
    "keepalives_idle",
    "keepalives_interval",
    "keepalives_retries",
    "target_session_attrs",
    "channel_binding",
    "load_balance_hosts",
];

/// Copies one parameter from `from` into `to`.
fn copy(to: &mut Config, from: &Config, key: &str) {
    match key {
        "user" => {
            if let Some(v) = from.get_user() {
                to.user(v);
            }
        }
        "password" => {
            if let Some(v) = from.get_password() {
                to.password(v);
            }
        }
        "dbname" => {
            if let Some(v) = from.get_dbname() {
                to.dbname(v);
            }
        }
        "options" => {
            if let Some(v) = from.get_options() {
                to.options(v);
            }
        }
        "application_name" => {
            if let Some(v) = from.get_application_name() {
                to.application_name(v);
            }
        }
        "sslmode" => {
            to.ssl_mode(from.get_ssl_mode());
        }
        "sslnegotiation" => {
            to.ssl_negotiation(from.get_ssl_negotiation());
        }
        "connect_timeout" => {
            if let Some(v) = from.get_connect_timeout() {
                to.connect_timeout(*v);
            }
        }
        "tcp_user_timeout" => {
            if let Some(v) = from.get_tcp_user_timeout() {
                to.tcp_user_timeout(*v);
            }
        }
        "keepalives" => {
            to.keepalives(from.get_keepalives());
        }
        "keepalives_idle" => {
            to.keepalives_idle(from.get_keepalives_idle());
        }
        "keepalives_interval" => {
            if let Some(v) = from.get_keepalives_interval() {
                to.keepalives_interval(v);
            }
        }
        "keepalives_retries" => {
            if let Some(v) = from.get_keepalives_retries() {
                to.keepalives_retries(v);
            }
        }
        "target_session_attrs" => {
            to.target_session_attrs(from.get_target_session_attrs());
        }
        "channel_binding" => {
            to.channel_binding(from.get_channel_binding());
        }
        "load_balance_hosts" => {
            to.load_balance_hosts(from.get_load_balance_hosts());
        }
        "host" => {
            for host in from.get_hosts() {
                match host {
                    Host::Tcp(name) => {
                        to.host(name);
                    }
                    #[cfg(unix)]
                    Host::Unix(path) => {
                        to.host_path(path);
                    }
                }
            }
        }
        "hostaddr" => {
            for address in from.get_hostaddrs() {
                to.hostaddr(*address);
            }
        }
        "port" => {
            for port in from.get_ports() {
                to.port(*port);
            }
        }
        _ => {}
    }
}

#[cfg(feature = "tls")]
fn with_tls(config: Config, manager: ManagerConfig, options: &ConnectOptions) -> Result<Manager> {
    use std::sync::Arc;

    let mut roots = rustls::RootCertStore::empty();
    let native = rustls_native_certs::load_native_certs();
    let _ = roots.add_parsable_certificates(native.certs);
    if roots.is_empty() {
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    }
    for certificate in &options.root_certificates {
        roots
            .add(certificate.clone())
            .map_err(|e| Error::InvalidInput(format!("unusable root certificate: {e}")))?;
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let tls = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::InvalidInput(format!("TLS setup failed: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    let tls = tokio_postgres_rustls::MakeRustlsConnect::new(tls);
    Ok(Manager::from_config(config, tls, manager))
}

#[cfg(not(feature = "tls"))]
fn with_tls(config: Config, manager: ManagerConfig, _: &ConnectOptions) -> Result<Manager> {
    if config.get_ssl_mode() == SslMode::Require {
        return Err(Error::InvalidInput(
            "sslmode=require needs the `tls` feature of langgraph-checkpoint-postgres".into(),
        ));
    }
    Ok(Manager::from_config(config, tokio_postgres::NoTls, manager))
}

fn redact_error(error: Error, secrets: &[&str]) -> Error {
    match error {
        Error::Transport { message, retryable } => {
            Error::Transport { message: redact_all(&message, secrets), retryable }
        }
        other => other,
    }
}

/// [`redact`] for each connection string.
fn redact_all(message: &str, conninfos: &[&str]) -> String {
    conninfos.iter().fold(message.to_owned(), |message, conninfo| redact(&message, conninfo))
}

/// Removes the connection string and any password in it from `message`.
fn redact(message: &str, url: &str) -> String {
    let mut secrets = vec![url.to_owned()];
    if let Ok(parsed) = url::Url::parse(url) {
        if let Some(password) = parsed.password() {
            secrets.push(password.to_owned());
            if let Ok(decoded) = percent_decode(password) {
                secrets.push(decoded);
            }
        }
        secrets
            .extend(parsed.query_pairs().filter(|(k, _)| k == "password").map(|(_, v)| v.into()));
    }
    secrets.extend(keyword_password(url));
    let mut message = message.to_owned();
    // Longest first, so a password inside the URL does not break the URL match.
    secrets.sort_by_key(|s| std::cmp::Reverse(s.len()));
    for secret in secrets.iter().filter(|s| !s.is_empty()) {
        message = message.replace(secret.as_str(), "***");
    }
    message
}

fn percent_decode(text: &str) -> std::result::Result<String, std::string::FromUtf8Error> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8(out)
}

/// The value of `password=` in a `key=value` connection string.
fn keyword_password(text: &str) -> Option<String> {
    let start = text.find("password")? + "password".len();
    let rest = text[start..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let mut value = String::new();
    if let Some(quoted) = rest.strip_prefix('\'') {
        let mut chars = quoted.chars();
        while let Some(c) = chars.next() {
            match c {
                '\\' => value.extend(chars.next()),
                '\'' => break,
                c => value.push(c),
            }
        }
    } else {
        value.extend(rest.chars().take_while(|c| !c.is_whitespace()));
    }
    Some(value)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn redacts_url_and_keyword_passwords() {
        let url = "postgres://user:s%40cret@db.example/app";
        let out =
            redact("failed: s@cret and s%40cret and postgres://user:s%40cret@db.example/app", url);
        assert!(!out.contains("cret"), "{out}");
        let kv = "host=db user=u password='a b\\'c' dbname=x";
        assert_eq!(keyword_password(kv).as_deref(), Some("a b'c"));
        assert!(!redact("bad a b'c", kv).contains("a b'c"));
        assert_eq!(keyword_password("password = hunter2 host=x").as_deref(), Some("hunter2"));
        let query = "postgres://db/app?password=topsecret";
        assert!(!redact("x topsecret", query).contains("topsecret"));
    }

    #[tokio::test]
    async fn bad_connection_strings_do_not_echo_secrets() {
        let error = connect_pool("postgres://u:hunter2@[::1", &ConnectOptions::default())
            .await
            .unwrap_err()
            .to_string();
        assert!(!error.contains("hunter2"), "{error}");
        let error =
            connect_pool("host=x password=hunter2 sslmode=bogus", &ConnectOptions::default())
                .await
                .unwrap_err()
                .to_string();
        assert!(!error.contains("hunter2"), "{error}");
    }

    #[tokio::test]
    async fn unreachable_server_fails_without_secrets() {
        // Port 1 on loopback refuses connections on any normal machine.
        let options = ConnectOptions::default().with_timeout(Duration::from_secs(5));
        let error =
            connect_pool("postgres://user:hunter2@127.0.0.1:1/db?sslmode=disable", &options)
                .await
                .unwrap_err();
        assert!(error.is_retryable(), "{error}");
        assert!(!error.to_string().contains("hunter2"), "{error}");
    }

    #[test]
    fn params_override_the_connection_string() {
        let params = BTreeMap::from([
            ("application_name".to_owned(), "it's \\ mine".to_owned()),
            ("options".to_owned(), "-c search_path=a".to_owned()),
        ]);
        let extra = params_conninfo(&params).unwrap();
        let extra = Config::from_str(&extra).unwrap();
        assert_eq!(extra.get_application_name(), Some("it's \\ mine"));
        let given = params.keys().map(String::as_str).collect();
        let base = Config::from_str("postgres://u:pw@db:6000/app?application_name=old").unwrap();
        let merged = merge(base.clone(), &extra, &given);
        assert_eq!(merged.get_application_name(), Some("it's \\ mine"));
        assert_eq!(merged.get_options(), Some("-c search_path=a"));
        assert_eq!(merged.get_dbname(), Some("app"));
        assert_eq!(merged.get_ports(), [6000]);

        // A host replaces the hosts of the string; the rest is kept.
        let extra = Config::from_str(
            &params_conninfo(&BTreeMap::from([("host".to_owned(), "other".to_owned())])).unwrap(),
        )
        .unwrap();
        let merged = merge(base, &extra, &BTreeSet::from(["host"]));
        assert_eq!(merged.get_hosts(), [Host::Tcp("other".into())]);
        assert_eq!(merged.get_ports(), [6000]);
        assert_eq!((merged.get_user(), merged.get_password()), (Some("u"), Some(&b"pw"[..])));
        assert_eq!(merged.get_application_name(), Some("old"));

        assert!(params_conninfo(&BTreeMap::from([("a b".to_owned(), String::new())])).is_err());
    }

    #[test]
    fn pool_config_converts_like_psycopg() {
        let options = ConnectOptions::from(PoolConfig::default());
        assert_eq!((options.min_connections, options.max_connections), (1, 1));
        let options = ConnectOptions::from(PoolConfig {
            min_size: 2,
            max_size: Some(10),
            ..PoolConfig::default()
        });
        assert_eq!((options.min_connections, options.max_connections), (2, 10));
    }

    #[tokio::test]
    async fn bad_pool_settings_are_refused() {
        let url = "postgres://u:hunter2@127.0.0.1:1/db?sslmode=disable";
        let options = ConnectOptions::default().with_max_connections(2).with_min_connections(3);
        assert!(matches!(connect_pool(url, &options).await, Err(Error::InvalidInput(_))));
        let options = ConnectOptions::default().with_param("bogus_key", "secretvalue");
        let error = connect_pool(url, &options).await.unwrap_err().to_string();
        assert!(error.contains("invalid connection parameter"), "{error}");
        let options = ConnectOptions::default().with_param("password", "kwsecret");
        let options = options.with_timeout(Duration::from_secs(5));
        let error = connect_pool(url, &options).await.unwrap_err().to_string();
        assert!(!error.contains("kwsecret") && !error.contains("hunter2"), "{error}");
    }

    #[cfg(feature = "tls")]
    #[test]
    fn pem_without_certificates_is_refused() {
        assert!(ConnectOptions::default().with_root_certificate_pem(b"nothing").is_err());
        let debug = format!("{:?}", ConnectOptions::default().with_max_connections(0));
        assert!(debug.contains("max_connections: 1"), "{debug}");
    }
}
