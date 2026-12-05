//! Connection pools.

use std::fmt;
use std::str::FromStr;
use std::time::Duration;

use deadpool_postgres::{Manager, ManagerConfig, Pool, RecyclingMethod, Runtime};
use langchain_core::{Error, Result};
use tokio_postgres::config::{Config, SslMode};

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
            timeout: Duration::from_secs(30),
            #[cfg(feature = "tls")]
            root_certificates: Vec::new(),
        }
    }
}

impl fmt::Debug for ConnectOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = f.debug_struct("ConnectOptions");
        debug.field("max_connections", &self.max_connections).field("timeout", &self.timeout);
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

/// Opens a pool from a `postgres://` URL or a `key=value` connection string
/// and checks that one connection works.
///
/// `sslmode=disable` connects in plaintext, `prefer` (the default) uses TLS
/// when the server offers it, and `require` insists on it. Errors never
/// contain the password.
pub async fn connect_pool(url: &str, options: &ConnectOptions) -> Result<Pool> {
    let mut config = Config::from_str(url).map_err(|e| {
        Error::InvalidInput(redact(&format!("invalid PostgreSQL connection string: {e}"), url))
    })?;
    if config.get_connect_timeout().is_none() {
        config.connect_timeout(options.timeout);
    }
    let manager_config = ManagerConfig { recycling_method: RecyclingMethod::Fast };
    let manager = match config.get_ssl_mode() {
        SslMode::Disable => Manager::from_config(config, tokio_postgres::NoTls, manager_config),
        _ => with_tls(config, manager_config, options)?,
    };
    let pool = Pool::builder(manager)
        .max_size(options.max_connections.max(1))
        .runtime(Runtime::Tokio1)
        .wait_timeout(Some(options.timeout))
        .create_timeout(Some(options.timeout))
        .recycle_timeout(Some(options.timeout))
        .build()
        .map_err(|e| Error::InvalidInput(format!("cannot build connection pool: {e}")))?;
    drop(pool.get().await.map_err(|e| redact_error(pool_error(e), url))?);
    Ok(pool)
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

fn redact_error(error: Error, url: &str) -> Error {
    match error {
        Error::Transport { message, retryable } => {
            Error::Transport { message: redact(&message, url), retryable }
        }
        other => other,
    }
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

    #[cfg(feature = "tls")]
    #[test]
    fn pem_without_certificates_is_refused() {
        assert!(ConnectOptions::default().with_root_certificate_pem(b"nothing").is_err());
        let debug = format!("{:?}", ConnectOptions::default().with_max_connections(0));
        assert!(debug.contains("max_connections: 1"), "{debug}");
    }
}
