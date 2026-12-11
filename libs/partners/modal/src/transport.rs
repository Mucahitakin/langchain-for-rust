//! Connections as the Python client's `ModalChannel` opens them: through the
//! proxy `modal._utils.proxy_support` picks, then with the TLS of grpclib
//! (`certifi` roots, ALPN `h2`) or of `ssl.create_default_context()`.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use hyper_util::rt::TokioIo;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{ClientConfig, DigitallySignedStruct, RootCertStore, SignatureScheme};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tonic::transport::Uri;

use crate::config::ModalConfig;

pub(crate) use crate::proxy::BoxError;
use crate::proxy::{connect_via, proxy_url};

/// The TLS of one channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tls {
    /// Plain `http`.
    None,
    /// grpclib's default context (`ssl=True`): the `certifi` roots.
    Certifi,
    /// `ssl.create_default_context()`: the roots of the system.
    System,
    /// `ssl.create_default_context()` with `check_hostname = False` and
    /// `verify_mode = CERT_NONE`.
    Insecure,
}

fn provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::aws_lc_rs::default_provider())
}

/// The client configuration of `tls`, `None` for plain `http`. Both Python
/// contexts take TLS 1.2 and later with ECDHE AES-GCM or ChaCha20 suites,
/// the rustls defaults. Only grpclib's own context offers ALPN `h2`;
/// `ssl.create_default_context()` sets no ALPN.
pub(crate) fn client_config(tls: Tls) -> Result<Option<Arc<ClientConfig>>, BoxError> {
    let builder =
        ClientConfig::builder_with_provider(provider()).with_safe_default_protocol_versions()?;
    let mut config = match tls {
        Tls::None => return Ok(None),
        Tls::Certifi => {
            let roots = RootCertStore { roots: webpki_roots::TLS_SERVER_ROOTS.to_vec() };
            builder.with_root_certificates(roots).with_no_client_auth()
        }
        Tls::System => {
            let mut roots = RootCertStore::empty();
            roots.add_parsable_certificates(rustls_native_certs::load_native_certs().certs);
            builder.with_root_certificates(roots).with_no_client_auth()
        }
        Tls::Insecure => builder
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(NoVerifier(provider())))
            .with_no_client_auth(),
    };
    if tls == Tls::Certifi {
        config.alpn_protocols = vec![b"h2".to_vec()];
    }
    Ok(Some(Arc::new(config)))
}

/// `CERT_NONE`: any certificate for any name; handshake signatures are
/// still checked, as OpenSSL does.
#[derive(Debug)]
struct NoVerifier(Arc<CryptoProvider>);

impl ServerCertVerifier for NoVerifier {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &ServerName<'_>,
        _ocsp_response: &[u8],
        _now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        Ok(ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.0.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

/// A stream of a channel.
pub(crate) trait Io: AsyncRead + AsyncWrite + Send + Unpin {}

impl<T: AsyncRead + AsyncWrite + Send + Unpin> Io for T {}

/// `ModalChannel._create_connection` for one host: the proxy is looked up
/// on each connection, then TLS runs over the stream.
#[derive(Clone)]
pub(crate) struct Connector {
    config: ModalConfig,
    host: String,
    port: u16,
    tls: Option<Arc<ClientConfig>>,
}

impl Connector {
    pub(crate) fn new(
        config: ModalConfig,
        host: String,
        port: u16,
        tls: Tls,
    ) -> Result<Self, BoxError> {
        Ok(Self { config, host, port, tls: client_config(tls)? })
    }

    pub(crate) async fn open(self) -> Result<Box<dyn Io>, BoxError> {
        let tcp = match proxy_url(&self.config, &self.host, self.tls.is_some()) {
            None => TcpStream::connect((self.host.as_str(), self.port)).await?,
            Some(url) => connect_via(&url, &self.host, self.port).await?,
        };
        // asyncio sets `TCP_NODELAY` on its TCP transports.
        tcp.set_nodelay(true)?;
        match self.tls {
            None => Ok(Box::new(tcp)),
            Some(config) => {
                let name = ServerName::try_from(self.host.clone())?;
                Ok(Box::new(TlsConnector::from(config).connect(name, tcp).await?))
            }
        }
    }
}

impl tower_service::Service<Uri> for Connector {
    type Response = TokioIo<Box<dyn Io>>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, BoxError>> + Send>>;

    fn poll_ready(&mut self, _cx: &mut Context<'_>) -> Poll<Result<(), BoxError>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _uri: Uri) -> Self::Future {
        let connector = self.clone();
        Box::pin(async move { connector.open().await.map(TokioIo::new) })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use rustls::pki_types::PrivateKeyDer;
    use rustls::pki_types::pem::PemObject;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    use super::*;

    const CERT: &str = "-----BEGIN CERTIFICATE-----
MIIBmzCCAUGgAwIBAgIUbD5/8xEJ8TtU/cBWda4ouhPNG9cwCgYIKoZIzj0EAwIw
FDESMBAGA1UEAwwJbG9jYWxob3N0MCAXDTI2MTIxMDExNTE1OVoYDzIxMjYxMTE2
MTE1MTU5WjAUMRIwEAYDVQQDDAlsb2NhbGhvc3QwWTATBgcqhkjOPQIBBggqhkjO
PQMBBwNCAASS6Sz7OPy8ZFykDlVqqM8VVp5iZnCbOIbXBJD4gTRBGx+0jEMqpV3W
OckwAUBO8k/pmIfLBG2aFXtjXyKbnd9lo28wbTAdBgNVHQ4EFgQU/uCfRpwe7HPP
fMwA+83ATpsnTiUwHwYDVR0jBBgwFoAU/uCfRpwe7HPPfMwA+83ATpsnTiUwDwYD
VR0TAQH/BAUwAwEB/zAaBgNVHREEEzARgglsb2NhbGhvc3SHBH8AAAEwCgYIKoZI
zj0EAwIDSAAwRQIgO2K+j1jrNqbY3hKPQa2emVBhK8iiJ88+2TaQBdMrcw8CIQCz
JHM4RWZ53crKgN29olcf4eMJWcnwTM2crGoqSgJb6g==
-----END CERTIFICATE-----
";
    const KEY: &str = "-----BEGIN PRIVATE KEY-----
MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgohnnjfFe3W75eW/J
wfE9goaNOk2ikYhhLdT82vaJtMihRANCAASS6Sz7OPy8ZFykDlVqqM8VVp5iZnCb
OIbXBJD4gTRBGx+0jEMqpV3WOckwAUBO8k/pmIfLBG2aFXtjXyKbnd9l
-----END PRIVATE KEY-----
";

    fn config(vars: &[(&str, &str)]) -> ModalConfig {
        let mut map: HashMap<String, String> =
            vars.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        map.insert("MODAL_CONFIG_PATH".into(), "/nonexistent/modal.toml".into());
        ModalConfig::from_env(Arc::new(move |key: &str| map.get(key).cloned())).unwrap()
    }

    /// A SOCKS5 proxy that serves one tunnel, reporting the request.
    async fn socks5_proxy() -> (u16, tokio::task::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = tokio::spawn(async move {
            let (mut client, _) = listener.accept().await.unwrap();
            let mut greeting = [0u8; 3];
            client.read_exact(&mut greeting).await.unwrap();
            client.write_all(&[5, 0]).await.unwrap();
            let mut head = [0u8; 5];
            client.read_exact(&mut head).await.unwrap();
            let mut rest = vec![0u8; usize::from(head[4]) + 2];
            client.read_exact(&mut rest).await.unwrap();
            let name = String::from_utf8(rest[..rest.len() - 2].to_vec()).unwrap();
            let target = u16::from_be_bytes([rest[rest.len() - 2], rest[rest.len() - 1]]);
            client.write_all(&[5, 0, 0, 1, 127, 0, 0, 1, 0, 0]).await.unwrap();
            let mut upstream = TcpStream::connect((name.as_str(), target)).await.unwrap();
            let _ = tokio::io::copy_bidirectional(&mut client, &mut upstream).await;
            [head.to_vec(), rest].concat()
        });
        (port, handle)
    }

    #[tokio::test]
    async fn tunnels_through_socks5_and_accepts_any_certificate_when_insecure() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let certs = vec![CertificateDer::from_pem_slice(CERT.as_bytes()).unwrap()];
        let key = PrivateKeyDer::from_pem_slice(KEY.as_bytes()).unwrap();
        let server = rustls::ServerConfig::builder_with_provider(provider())
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(Arc::new(server));
        tokio::spawn(async move {
            loop {
                let (tcp, _) = listener.accept().await.unwrap();
                let acceptor = acceptor.clone();
                tokio::spawn(async move {
                    if let Ok(mut tls) = acceptor.accept(tcp).await {
                        let mut buf = [0u8; 4];
                        if tls.read_exact(&mut buf).await.is_ok() {
                            let _ = tls.write_all(b"pong").await;
                            let _ = tls.flush().await;
                        }
                    }
                });
            }
        });

        let (proxy_port, seen) = socks5_proxy().await;
        let proxied = config(&[("HTTPS_PROXY", &format!("socks5h://127.0.0.1:{proxy_port}"))]);
        let connector = Connector::new(proxied, "localhost".into(), port, Tls::Insecure).unwrap();
        let mut stream = connector.open().await.unwrap();
        stream.write_all(b"ping").await.unwrap();
        let mut answer = [0u8; 4];
        stream.read_exact(&mut answer).await.unwrap();
        assert_eq!(&answer, b"pong");
        drop(stream);
        let request = seen.await.unwrap();
        assert_eq!(&request[..5], &[5, 1, 0, 3, 9]);
        assert_eq!(&request[5..14], b"localhost");

        // Verification against the system roots refuses the self-signed one.
        let verified = Connector::new(config(&[]), "localhost".into(), port, Tls::System).unwrap();
        assert!(verified.open().await.is_err());
    }
}
