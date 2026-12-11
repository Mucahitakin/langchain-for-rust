//! JSON-RPC 2.0 over newline-delimited JSON, as the Python `acp` SDK's
//! `Connection` speaks it: every request and notification is handled in its
//! own task, `$/cancel_request` cancels a request's task, and frames are
//! written compactly with non-ASCII characters escaped (`json.dumps` with
//! `separators=(",", ":")`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::sync::oneshot;
use tokio::task::{AbortHandle, JoinSet};

use crate::schema::RequestError;

/// Python's `PROTOCOL_METHODS["cancel_request"]`.
const CANCEL_REQUEST_METHOD: &str = "$/cancel_request";

/// Handles the requests and notifications a peer sends.
#[async_trait]
pub trait MethodHandler: Send + Sync + 'static {
    /// Handles one message. The result of a notification is ignored.
    async fn handle(
        &self,
        method: &str,
        params: Option<Value>,
        is_notification: bool,
    ) -> Result<Value, RequestError>;
}

type Writer = Box<dyn AsyncWrite + Send + Unpin>;

struct Shared {
    writer: tokio::sync::Mutex<Option<Writer>>,
    pending: Mutex<HashMap<i64, oneshot::Sender<Result<Value, RequestError>>>>,
    incoming: Mutex<HashMap<String, AbortHandle>>,
    next_id: AtomicI64,
    disconnected: std::sync::atomic::AtomicBool,
}

/// One end of a JSON-RPC connection. Cloning it is cheap.
#[derive(Clone)]
pub struct Connection {
    shared: Arc<Shared>,
}

/// `json.dumps(payload, separators=(",", ":"))`: compact, with every
/// non-ASCII character escaped as `\uXXXX`.
pub fn dumps(payload: &Value) -> String {
    let text = payload.to_string();
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for unit in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// Whether a value is a JSON-RPC request id: `null`, an integer, or a string.
fn is_request_id(value: &Value) -> bool {
    value.is_null() || value.is_string() || value.is_i64() || value.is_u64()
}

impl Connection {
    /// A connection that writes to `writer`. Call [`listen`](Self::listen)
    /// with the reader to receive.
    pub fn new(writer: impl AsyncWrite + Send + Unpin + 'static) -> Self {
        Self {
            shared: Arc::new(Shared {
                writer: tokio::sync::Mutex::new(Some(Box::new(writer))),
                pending: Mutex::new(HashMap::new()),
                incoming: Mutex::new(HashMap::new()),
                next_id: AtomicI64::new(0),
                disconnected: std::sync::atomic::AtomicBool::new(false),
            }),
        }
    }

    fn closed() -> RequestError {
        RequestError::internal_error(Some(json!({ "details": "Connection closed" })))
    }

    /// Writes one frame.
    async fn send(&self, payload: &Value) -> Result<(), RequestError> {
        let mut line = dumps(payload);
        line.push('\n');
        let mut writer = self.shared.writer.lock().await;
        let Some(stream) = writer.as_mut() else { return Err(Self::closed()) };
        let written = async {
            stream.write_all(line.as_bytes()).await?;
            stream.flush().await
        }
        .await;
        if written.is_err() {
            // The stream is unusable after a failed write.
            *writer = None;
            return Err(Self::closed());
        }
        Ok(())
    }

    fn unavailable(&self) -> bool {
        self.shared.disconnected.load(Ordering::SeqCst)
    }

    /// Sends a request and waits for the answer.
    ///
    /// # Errors
    ///
    /// The peer's error, or an internal error when the connection closed.
    pub async fn send_request(&self, method: &str, params: Value) -> Result<Value, RequestError> {
        if self.unavailable() {
            return Err(Self::closed());
        }
        let id = self.shared.next_id.fetch_add(1, Ordering::SeqCst);
        let (sender, receiver) = oneshot::channel();
        if let Ok(mut pending) = self.shared.pending.lock() {
            pending.insert(id, sender);
        }
        let payload = json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params });
        if let Err(error) = self.send(&payload).await {
            if let Ok(mut pending) = self.shared.pending.lock() {
                pending.remove(&id);
            }
            return Err(error);
        }
        receiver.await.unwrap_or_else(|_| Err(Self::closed()))
    }

    /// Sends a notification.
    ///
    /// # Errors
    ///
    /// An internal error when the connection closed.
    pub async fn send_notification(&self, method: &str, params: Value) -> Result<(), RequestError> {
        if self.unavailable() {
            return Err(Self::closed());
        }
        self.send(&json!({ "jsonrpc": "2.0", "method": method, "params": params })).await
    }

    /// Reads messages until the reader ends, handling each with `handler`.
    /// Handlers still running then are cancelled, as Python's `close`.
    pub async fn listen(
        &self,
        reader: impl AsyncRead + Send + Unpin + 'static,
        handler: Arc<dyn MethodHandler>,
    ) {
        let mut lines = BufReader::new(reader);
        let mut tasks = JoinSet::new();
        let mut buffer = Vec::new();
        loop {
            buffer.clear();
            match lines.read_until(b'\n', &mut buffer).await {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
            let text = String::from_utf8_lossy(&buffer);
            let text = text.trim();
            if text.is_empty() {
                continue;
            }
            let message = match serde_json::from_str::<Value>(text) {
                Ok(Value::Object(map)) if !map.is_empty() => map,
                // A non-empty batch is not supported and ignored.
                Ok(Value::Array(items)) if !items.is_empty() => continue,
                Ok(_) => {
                    self.send_error(RequestError::invalid_request()).await;
                    continue;
                }
                Err(_) => {
                    self.send_error(RequestError::parse_error()).await;
                    continue;
                }
            };
            self.process(message, &handler, &mut tasks);
            // Forget finished tasks.
            while tasks.try_join_next().is_some() {}
        }
        self.disconnect();
        tasks.shutdown().await;
    }

    async fn send_error(&self, error: RequestError) {
        let payload = json!({ "jsonrpc": "2.0", "id": null, "error": error.to_error_obj() });
        let _ = self.send(&payload).await;
    }

    fn process(
        &self,
        message: serde_json::Map<String, Value>,
        handler: &Arc<dyn MethodHandler>,
        tasks: &mut JoinSet<()>,
    ) {
        let method = message.get("method").and_then(Value::as_str).map(str::to_owned);
        let id = message.get("id").cloned();
        let params = message.get("params").cloned().filter(|params| !params.is_null());
        match (method, id) {
            (Some(method), None) if method == CANCEL_REQUEST_METHOD => {
                self.cancel_incoming(params.as_ref());
            }
            (Some(method), None) => {
                let handler = Arc::clone(handler);
                tasks.spawn(async move {
                    let _ = handler.handle(&method, params, true).await;
                });
            }
            (Some(method), Some(id)) => {
                let handler = Arc::clone(handler);
                let (done_sender, done) = oneshot::channel::<Result<Value, RequestError>>();
                let work = tokio::spawn(async move {
                    let result = handler.handle(&method, params, false).await;
                    let _ = done_sender.send(result);
                });
                let key = is_request_id(&id).then(|| id.to_string());
                if let (Some(key), Ok(mut incoming)) = (&key, self.shared.incoming.lock()) {
                    incoming.insert(key.clone(), work.abort_handle());
                }
                let connection = self.clone();
                tasks.spawn(async move {
                    let guard = AbortOnDrop(work.abort_handle());
                    let result =
                        done.await.unwrap_or_else(|_| Err(RequestError::request_cancelled()));
                    drop(guard);
                    if let (Some(key), Ok(mut incoming)) = (&key, connection.shared.incoming.lock())
                    {
                        incoming.remove(key);
                    }
                    let payload = match result {
                        Ok(value) => json!({ "jsonrpc": "2.0", "id": id, "result": value }),
                        Err(error) => {
                            json!({ "jsonrpc": "2.0", "id": id, "error": error.to_error_obj() })
                        }
                    };
                    let _ = connection.send(&payload).await;
                });
            }
            (None, Some(id)) => self.handle_response(&id, &message),
            (None, None) => {}
        }
    }

    fn cancel_incoming(&self, params: Option<&Value>) {
        let Some(request_id) = params.and_then(|params| params.get("requestId")) else { return };
        if !is_request_id(request_id) {
            return;
        }
        if let Ok(incoming) = self.shared.incoming.lock()
            && let Some(task) = incoming.get(&request_id.to_string())
        {
            task.abort();
        }
    }

    fn handle_response(&self, id: &Value, message: &serde_json::Map<String, Value>) {
        let Some(id) = id.as_i64() else { return };
        let Some(sender) =
            self.shared.pending.lock().ok().and_then(|mut pending| pending.remove(&id))
        else {
            return;
        };
        let result = if let Some(result) = message.get("result") {
            Ok(result.clone())
        } else if let Some(error) = message.get("error") {
            let code = error.get("code").and_then(Value::as_i64).unwrap_or(-32603);
            let text = error.get("message").and_then(Value::as_str).unwrap_or("Error");
            let data = error.get("data").cloned().filter(|data| !data.is_null());
            Err(RequestError::new(code, text, data))
        } else {
            Ok(Value::Null)
        };
        let _ = sender.send(result);
    }

    fn disconnect(&self) {
        self.shared.disconnected.store(true, Ordering::SeqCst);
        if let Ok(mut pending) = self.shared.pending.lock() {
            for (_, sender) in pending.drain() {
                let _ = sender.send(Err(Self::closed()));
            }
        }
        if let Ok(mut incoming) = self.shared.incoming.lock() {
            for (_, task) in incoming.drain() {
                task.abort();
            }
        }
    }
}

/// Cancels the handler when the response task is cancelled.
struct AbortOnDrop(AbortHandle);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}
