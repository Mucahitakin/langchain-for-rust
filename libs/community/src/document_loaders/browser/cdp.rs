//! A Chrome DevTools Protocol connection over a WebSocket: commands with
//! their replies, and the events of every session.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, PoisonError};

use futures::stream::SplitSink;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::net::TcpStream;
use tokio::sync::{Mutex, mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use url::{Host, Url};

use super::BrowserError;

/// The largest message accepted, for the HTML of big pages.
const MAX_MESSAGE_BYTES: usize = 256 * 1024 * 1024;

/// A plain or TLS connection.
pub(crate) trait Io: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Io for T {}

type Socket = WebSocketStream<Box<dyn Io>>;
type Reply = Result<Value, String>;

/// An event of the browser or of one of its sessions.
#[derive(Debug, Clone)]
pub(crate) struct Event {
    /// The session it belongs to; `None` for the browser's own.
    pub session: Option<String>,
    pub method: String,
    pub params: Value,
}

/// Shared between the connection and its reader.
#[derive(Default)]
struct Shared {
    pending: HashMap<u64, (String, oneshot::Sender<Reply>)>,
    subscribers: Vec<(Option<String>, mpsc::UnboundedSender<Event>)>,
    closed: bool,
}

/// A connection to a browser's DevTools endpoint.
pub(crate) struct Connection {
    sink: Mutex<SplitSink<Socket, Message>>,
    shared: Arc<StdMutex<Shared>>,
    next_id: AtomicU64,
    reader: JoinHandle<()>,
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.reader.abort();
    }
}

impl Connection {
    /// Connects to `ws_url` (`ws://`, or `wss://` when `tls` gives the TLS
    /// connector).
    pub async fn connect(ws_url: &str, tls: Option<&Tls>) -> Result<Self, BrowserError> {
        let url = Url::parse(ws_url)
            .map_err(|e| BrowserError::new(format!("Invalid URL {ws_url}: {e}")))?;
        let port = url
            .port_or_known_default()
            .ok_or_else(|| BrowserError::new(format!("Invalid URL {ws_url}: no port")))?;
        let (tcp, host) = match url.host() {
            Some(Host::Domain(name)) => (TcpStream::connect((name, port)).await, name.to_owned()),
            Some(Host::Ipv4(ip)) => (TcpStream::connect((ip, port)).await, ip.to_string()),
            Some(Host::Ipv6(ip)) => (TcpStream::connect((ip, port)).await, ip.to_string()),
            None => return Err(BrowserError::new(format!("Invalid URL {ws_url}: no host"))),
        };
        let tcp = tcp.map_err(|e| BrowserError::new(format!("connect {e}")))?;
        let _ = tcp.set_nodelay(true);
        let io: Box<dyn Io> = match (url.scheme(), tls) {
            ("ws", _) => Box::new(tcp),
            ("wss", Some(tls)) => tls.wrap(host, tcp).await?,
            (scheme, _) => {
                return Err(BrowserError::new(format!("Unsupported protocol \"{scheme}:\"")));
            }
        };
        let request = url
            .as_str()
            .into_client_request()
            .map_err(|e| BrowserError::new(format!("Invalid URL {ws_url}: {e}")))?;
        let config = WebSocketConfig::default()
            .max_message_size(Some(MAX_MESSAGE_BYTES))
            .max_frame_size(Some(MAX_MESSAGE_BYTES));
        let (socket, _) = tokio_tungstenite::client_async_with_config(request, io, Some(config))
            .await
            .map_err(|e| BrowserError::new(format!("WebSocket error: {e}")))?;
        let (sink, mut stream) = socket.split();
        let shared = Arc::new(StdMutex::new(Shared::default()));
        let reader_shared = Arc::clone(&shared);
        let reader = tokio::spawn(async move {
            while let Some(Ok(message)) = stream.next().await {
                let parsed: Option<Value> = match message {
                    Message::Text(text) => serde_json::from_str(text.as_str()).ok(),
                    Message::Binary(bytes) => serde_json::from_slice(&bytes).ok(),
                    Message::Close(_) => break,
                    Message::Ping(_) | Message::Pong(_) | Message::Frame(_) => continue,
                };
                if let Some(message) = parsed {
                    dispatch(&reader_shared, message);
                }
            }
            close_all(&reader_shared);
        });
        Ok(Self { sink: Mutex::new(sink), shared, next_id: AtomicU64::new(1), reader })
    }

    /// Sends `method` to `session` (the browser's own when `None`) and waits
    /// for its result. A protocol error reads as Playwright's
    /// `Protocol error (method): message`.
    pub async fn call(
        &self,
        session: Option<&str>,
        method: &str,
        params: Value,
    ) -> Result<Value, BrowserError> {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let (sender, receiver) = oneshot::channel();
        {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if shared.closed {
                return Err(BrowserError::closed());
            }
            shared.pending.insert(id, (method.to_owned(), sender));
        }
        let mut message = json!({"id": id, "method": method, "params": params});
        if let Some(session) = session {
            message["sessionId"] = Value::from(session);
        }
        let sent = self.sink.lock().await.send(Message::text(message.to_string())).await;
        if sent.is_err() {
            self.shared.lock().unwrap_or_else(PoisonError::into_inner).pending.remove(&id);
            return Err(BrowserError::closed());
        }
        match receiver.await {
            Ok(Ok(result)) => Ok(result),
            Ok(Err(message)) => {
                Err(BrowserError::new(format!("Protocol error ({method}): {message}")))
            }
            Err(_) => Err(BrowserError::closed()),
        }
    }

    /// The events of `session` (of the browser itself when `None`) from now
    /// on, ending when the connection closes.
    pub fn subscribe(&self, session: Option<&str>) -> mpsc::UnboundedReceiver<Event> {
        let (sender, receiver) = mpsc::unbounded_channel();
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if !shared.closed {
            shared.subscribers.push((session.map(str::to_owned), sender));
        }
        receiver
    }

    /// Sends the events of `session` from now on to `sender`.
    pub fn subscribe_into(&self, session: Option<&str>, sender: mpsc::UnboundedSender<Event>) {
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if !shared.closed {
            shared.subscribers.push((session.map(str::to_owned), sender));
        }
    }

    /// Closes the WebSocket.
    pub async fn disconnect(&self) {
        let _ = self.sink.lock().await.close().await;
    }
}

fn dispatch(shared: &StdMutex<Shared>, message: Value) {
    let mut shared = shared.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(id) = message.get("id").and_then(Value::as_u64) {
        if let Some((_, sender)) = shared.pending.remove(&id) {
            let reply = match message.get("error") {
                Some(error) => Err(error
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown error")
                    .to_owned()),
                None => Ok(message.get("result").cloned().unwrap_or(Value::Null)),
            };
            let _ = sender.send(reply);
        }
        return;
    }
    let Some(method) = message.get("method").and_then(Value::as_str) else { return };
    let event = Event {
        session: message.get("sessionId").and_then(Value::as_str).map(str::to_owned),
        method: method.to_owned(),
        params: message.get("params").cloned().unwrap_or(Value::Null),
    };
    shared.subscribers.retain(|(session, sender)| {
        if *session != event.session {
            return !sender.is_closed();
        }
        sender.send(event.clone()).is_ok()
    });
}

fn close_all(shared: &StdMutex<Shared>) {
    let mut shared = shared.lock().unwrap_or_else(PoisonError::into_inner);
    shared.closed = true;
    shared.pending.clear();
    shared.subscribers.clear();
}

/// TLS for `wss://` endpoints, with the system's certificate verifier.
#[cfg(feature = "browserbase")]
pub(crate) struct Tls {
    connector: tokio_rustls::TlsConnector,
}

/// No TLS without the `browserbase` feature.
#[cfg(not(feature = "browserbase"))]
pub(crate) enum Tls {}

#[cfg(feature = "browserbase")]
impl Tls {
    /// The system's TLS setup.
    pub fn system() -> Result<Self, BrowserError> {
        use rustls_platform_verifier::BuilderVerifierExt;
        let failed = |e: rustls::Error| BrowserError::new(format!("TLS could not be set up: {e}"));
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let config = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(failed)?
            .with_platform_verifier()
            .map_err(failed)?
            .with_no_client_auth();
        Ok(Self { connector: tokio_rustls::TlsConnector::from(Arc::new(config)) })
    }

    async fn wrap(&self, host: String, tcp: TcpStream) -> Result<Box<dyn Io>, BrowserError> {
        let name = rustls::pki_types::ServerName::try_from(host)
            .map_err(|e| BrowserError::new(format!("invalid server name: {e}")))?;
        let tls = self
            .connector
            .connect(name, tcp)
            .await
            .map_err(|e| BrowserError::new(format!("the TLS handshake failed: {e}")))?;
        Ok(Box::new(tls))
    }
}

#[cfg(not(feature = "browserbase"))]
impl Tls {
    #[allow(clippy::unused_async)]
    async fn wrap(&self, _host: String, _tcp: TcpStream) -> Result<Box<dyn Io>, BrowserError> {
        match *self {}
    }
}
