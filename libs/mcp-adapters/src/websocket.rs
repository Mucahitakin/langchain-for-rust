//! The WebSocket transport, like `mcp.client.websocket.websocket_client`
//! in Python: the `mcp` subprotocol and one JSON-RPC message per frame.

use std::sync::Arc;

use futures::stream::{SplitSink, SplitStream};
use futures::{SinkExt, StreamExt};
use langchain_core::{Error, Result};
use rmcp::RoleClient;
use rmcp::service::{RxJsonRpcMessage, TxJsonRpcMessage};
use rmcp::transport::Transport;
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use url::{Host, Url};

use crate::config::{McpLimits, WebsocketConnection};
use crate::http;
use crate::transport::TransportError;

/// A plain or TLS connection.
trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}

type Socket = WebSocketStream<Box<dyn Io>>;

/// A connected WebSocket.
pub(crate) struct WebsocketTransport {
    sink: Arc<tokio::sync::Mutex<SplitSink<Socket, Message>>>,
    stream: SplitStream<Socket>,
}

/// Connects and completes the WebSocket handshake within the connection's
/// timeout.
pub(crate) async fn connect(
    connection: &WebsocketConnection,
    limits: &McpLimits,
) -> Result<WebsocketTransport> {
    http::validate_url(&connection.url, connection.allow_insecure, "wss", "ws")?;
    let url = Url::parse(&connection.url)
        .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
    let failed = |message: String| Error::Transport { message, retryable: true };
    let connecting = async {
        let port = url
            .port_or_known_default()
            .ok_or_else(|| Error::Config("the MCP server URL has no port".into()))?;
        let (tcp, host) = match url.host() {
            Some(Host::Domain(name)) => (TcpStream::connect((name, port)).await, name.to_owned()),
            Some(Host::Ipv4(ip)) => (TcpStream::connect((ip, port)).await, ip.to_string()),
            Some(Host::Ipv6(ip)) => (TcpStream::connect((ip, port)).await, ip.to_string()),
            None => return Err(Error::Config("the MCP server URL has no host".into())),
        };
        let tcp = tcp.map_err(|e| failed(format!("the server could not be reached: {e}")))?;
        let _ = tcp.set_nodelay(true);
        let io: Box<dyn Io> = if url.scheme() == "wss" {
            let name = tokio_rustls::rustls::pki_types::ServerName::try_from(host)
                .map_err(|e| Error::Config(format!("invalid server name: {e}")))?;
            let tls = tokio_rustls::TlsConnector::from(tls_config()?)
                .connect(name, tcp)
                .await
                .map_err(|e| failed(format!("the TLS handshake failed: {e}")))?;
            Box::new(tls)
        } else {
            Box::new(tcp)
        };
        let mut request = url
            .as_str()
            .into_client_request()
            .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
        request.headers_mut().insert("Sec-WebSocket-Protocol", HeaderValue::from_static("mcp"));
        let config = WebSocketConfig::default()
            .max_message_size(Some(limits.max_message_bytes))
            .max_frame_size(Some(limits.max_message_bytes));
        let (socket, _) = tokio_tungstenite::client_async_with_config(request, io, Some(config))
            .await
            .map_err(|e| failed(format!("the WebSocket handshake failed: {e}")))?;
        Ok(socket)
    };
    let socket = tokio::time::timeout(connection.connect_timeout, connecting)
        .await
        .map_err(|_| failed(format!("no connection within {:?}", connection.connect_timeout)))??;
    let (sink, stream) = socket.split();
    Ok(WebsocketTransport { sink: Arc::new(tokio::sync::Mutex::new(sink)), stream })
}

/// TLS with the system's certificate verifier, like `reqwest` here.
fn tls_config() -> Result<Arc<rustls::ClientConfig>> {
    use rustls_platform_verifier::BuilderVerifierExt;
    let failed = |e: rustls::Error| Error::Config(format!("TLS could not be set up: {e}"));
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(failed)?
        .with_platform_verifier()
        .map_err(failed)?
        .with_no_client_auth();
    Ok(Arc::new(config))
}

impl Transport<RoleClient> for WebsocketTransport {
    type Error = TransportError;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = std::result::Result<(), Self::Error>> + Send + 'static {
        let sink = Arc::clone(&self.sink);
        let text = serde_json::to_string(&item);
        async move {
            let text =
                text.map_err(|e| TransportError(format!("a message could not be encoded: {e}")))?;
            sink.lock()
                .await
                .send(Message::text(text))
                .await
                .map_err(|e| TransportError(format!("a message could not be sent: {e}")))
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        loop {
            let parsed = match self.stream.next().await?.ok()? {
                Message::Text(text) => serde_json::from_str(text.as_str()),
                Message::Binary(bytes) => serde_json::from_slice(&bytes),
                Message::Close(_) => return None,
                Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
            };
            // Messages that are not JSON-RPC are skipped, as in Python.
            if let Ok(message) = parsed {
                return Some(message);
            }
        }
    }

    async fn close(&mut self) -> std::result::Result<(), Self::Error> {
        let _ = self.sink.lock().await.close().await;
        Ok(())
    }
}
