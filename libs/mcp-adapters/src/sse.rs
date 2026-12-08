//! The HTTP with Server-Sent Events transport of protocol revision
//! 2024-11-05, like `mcp.client.sse.sse_client` in Python.

use std::collections::BTreeMap;
use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use futures::{Stream, StreamExt};
use langchain_core::{Error, Result, SecretString};
use reqwest::header::{ACCEPT, CONTENT_TYPE, HeaderMap, HeaderValue};
use rmcp::RoleClient;
use rmcp::service::{RxJsonRpcMessage, TxJsonRpcMessage};
use rmcp::transport::Transport;
use url::Url;

use crate::config::{McpLimits, SseConnection};
use crate::http;
use crate::transport::TransportError;

type ByteStream = Pin<Box<dyn Stream<Item = reqwest::Result<Bytes>> + Send>>;

/// A connected SSE transport: the open event stream and the endpoint to
/// which messages are posted.
pub(crate) struct SseTransport {
    client: reqwest::Client,
    endpoint: Url,
    headers: HeaderMap,
    timeout: Duration,
    events: EventReader,
}

/// Opens the event stream and waits for the endpoint event, within the
/// connection's timeout. `auth` are the headers of
/// [`McpAuth`](crate::McpAuth) for this session.
pub(crate) async fn connect(
    connection: &SseConnection,
    auth: &BTreeMap<String, SecretString>,
    limits: &McpLimits,
) -> Result<SseTransport> {
    let loopback = http::validate(&connection.url, connection.allow_insecure_http)?;
    let url = Url::parse(&connection.url)
        .map_err(|e| Error::Config(format!("the MCP server URL is not valid: {e}")))?;
    let client =
        http::client(connection.timeout, loopback, connection.http_client_factory.as_ref())?;
    let headers = http::header_map(&connection.headers, &connection.secret_headers, auth)?;
    let failed = |message: String| Error::Transport { message, retryable: true };
    let opening = async {
        let response = client
            .get(url.clone())
            .headers(headers.clone())
            .header(ACCEPT, HeaderValue::from_static("text/event-stream"))
            .send()
            .await
            .map_err(|e| failed(format!("the event stream could not be opened: {e}")))?;
        let status = response.status();
        if !status.is_success() {
            return Err(failed(format!("the event stream could not be opened: HTTP {status}")));
        }
        let content_type = response.headers().get(CONTENT_TYPE).and_then(|v| v.to_str().ok());
        if !content_type.is_some_and(|t| t.trim_start().starts_with("text/event-stream")) {
            return Err(failed("the server did not answer with an event stream".into()));
        }
        let mut events = EventReader::new(
            Box::pin(response.bytes_stream()),
            connection.sse_read_timeout,
            limits.max_message_bytes,
        );
        loop {
            let event =
                events.next().await.map_err(failed)?.ok_or_else(|| {
                    failed("the event stream ended before the endpoint event".into())
                })?;
            if event.name == "endpoint" {
                return Ok((endpoint(&url, &event.data)?, events));
            }
        }
    };
    let (endpoint, events) = tokio::time::timeout(connection.timeout, opening)
        .await
        .map_err(|_| failed(format!("no endpoint event within {:?}", connection.timeout)))??;
    Ok(SseTransport { client, endpoint, headers, timeout: connection.timeout, events })
}

/// The endpoint named by the server, which must have the origin of the
/// event stream, as in Python.
fn endpoint(url: &Url, data: &str) -> Result<Url> {
    let endpoint = url.join(data.trim()).map_err(|e| Error::Transport {
        message: format!("the server sent an invalid endpoint: {e}"),
        retryable: false,
    })?;
    if endpoint.origin() != url.origin() {
        return Err(Error::Transport {
            message: "Endpoint origin does not match connection origin".into(),
            retryable: false,
        });
    }
    Ok(endpoint)
}

impl Transport<RoleClient> for SseTransport {
    type Error = TransportError;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = std::result::Result<(), Self::Error>> + Send + 'static {
        let body = serde_json::to_vec(&item);
        let request = self
            .client
            .post(self.endpoint.clone())
            .headers(self.headers.clone())
            .header(CONTENT_TYPE, HeaderValue::from_static("application/json"))
            .timeout(self.timeout);
        async move {
            let body =
                body.map_err(|e| TransportError(format!("a message could not be encoded: {e}")))?;
            let request = request.body(body);
            let response = request
                .send()
                .await
                .map_err(|e| TransportError(format!("a message could not be posted: {e}")))?;
            let status = response.status();
            if !status.is_success() {
                return Err(TransportError(format!("the server refused a message: HTTP {status}")));
            }
            Ok(())
        }
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        loop {
            let event = self.events.next().await.ok()??;
            // Later endpoint events and unknown events are ignored, and so
            // are messages that are not JSON-RPC, as in Python.
            if event.name == "message"
                && let Ok(message) = serde_json::from_str(&event.data)
            {
                return Some(message);
            }
        }
    }

    async fn close(&mut self) -> std::result::Result<(), Self::Error> {
        self.events.close();
        Ok(())
    }
}

/// One event of the stream.
#[derive(Debug, Default, PartialEq)]
struct Event {
    /// The `event` field; `message` when there is none.
    name: String,
    data: String,
}

/// Reads events from a byte stream, bounding the size of each event and the
/// time between chunks.
struct EventReader {
    stream: Option<ByteStream>,
    buffer: Vec<u8>,
    read_timeout: Duration,
    max_event_bytes: usize,
    name: Option<String>,
    data: Option<String>,
}

impl EventReader {
    fn new(stream: ByteStream, read_timeout: Duration, max_event_bytes: usize) -> Self {
        Self {
            stream: Some(stream),
            buffer: Vec::new(),
            read_timeout,
            max_event_bytes,
            name: None,
            data: None,
        }
    }

    fn close(&mut self) {
        self.stream = None;
    }

    /// The next event; `None` at the end of the stream.
    async fn next(&mut self) -> std::result::Result<Option<Event>, String> {
        loop {
            while let Some(line) = self.line() {
                if let Some(event) = self.field(&line) {
                    return Ok(Some(event));
                }
            }
            let pending = self.buffer.len() + self.data.as_ref().map_or(0, String::len);
            if pending > self.max_event_bytes {
                self.close();
                return Err(format!("an event is larger than {} bytes", self.max_event_bytes));
            }
            let Some(stream) = self.stream.as_mut() else { return Ok(None) };
            match tokio::time::timeout(self.read_timeout, stream.next()).await {
                Ok(Some(Ok(chunk))) => self.buffer.extend_from_slice(&chunk),
                Ok(Some(Err(e))) => {
                    self.close();
                    return Err(format!("the event stream failed: {e}"));
                }
                Ok(None) => {
                    self.close();
                    return Ok(None);
                }
                Err(_) => {
                    self.close();
                    return Err(format!(
                        "no data on the event stream within {:?}",
                        self.read_timeout
                    ));
                }
            }
        }
    }

    /// Takes one line from the buffer, ended by `\n`, `\r\n` or `\r`.
    fn line(&mut self) -> Option<String> {
        let end = self.buffer.iter().position(|&b| b == b'\n' || b == b'\r')?;
        // A `\r` at the end of the buffer may be followed by `\n`.
        if self.buffer[end] == b'\r' && end + 1 == self.buffer.len() && self.stream.is_some() {
            return None;
        }
        let skip = if self.buffer[end] == b'\r' && self.buffer.get(end + 1) == Some(&b'\n') {
            2
        } else {
            1
        };
        let line = String::from_utf8_lossy(&self.buffer[..end]).into_owned();
        self.buffer.drain(..end + skip);
        Some(line)
    }

    /// Applies one line; a blank line ends an event.
    fn field(&mut self, line: &str) -> Option<Event> {
        if line.is_empty() {
            let data = self.data.take();
            let name = self.name.take();
            return data.map(|data| Event { name: name.unwrap_or_else(|| "message".into()), data });
        }
        if line.starts_with(':') {
            return None;
        }
        let (field, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.strip_prefix(' ').unwrap_or(value);
        match field {
            "event" => self.name = Some(value.to_owned()),
            "data" => match &mut self.data {
                Some(data) => {
                    data.push('\n');
                    data.push_str(value);
                }
                None => self.data = Some(value.to_owned()),
            },
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(chunks: &[&'static str], max: usize) -> EventReader {
        let chunks: Vec<reqwest::Result<Bytes>> =
            chunks.iter().map(|c| Ok(Bytes::from_static(c.as_bytes()))).collect();
        EventReader::new(Box::pin(futures::stream::iter(chunks)), Duration::from_secs(1), max)
    }

    #[tokio::test]
    async fn parses_events_across_chunks() {
        let mut events = reader(
            &[": hi\r\nevent: endpoint\r", "\ndata: /m?s=1\n\n", "data: {\"a\"\ndata: :1}\n\n"],
            1000,
        );
        let first = events.next().await.unwrap().unwrap();
        assert_eq!(first, Event { name: "endpoint".into(), data: "/m?s=1".into() });
        let second = events.next().await.unwrap().unwrap();
        assert_eq!(second, Event { name: "message".into(), data: "{\"a\"\n:1}".into() });
        assert_eq!(events.next().await.unwrap(), None);
    }

    #[tokio::test]
    async fn bounds_the_size_of_an_event() {
        let mut events = reader(&["data: 0123456789", "0123456789", "0123456789"], 16);
        assert!(events.next().await.is_err());
    }

    #[test]
    fn the_endpoint_must_have_the_same_origin() {
        let url = Url::parse("https://example.com/sse").unwrap();
        assert_eq!(
            endpoint(&url, "/messages?session_id=1").unwrap().as_str(),
            "https://example.com/messages?session_id=1"
        );
        assert!(endpoint(&url, "https://evil.example/messages").is_err());
        assert!(endpoint(&url, "http://example.com/messages").is_err());
        assert!(endpoint(&url, "//example.com:8443/messages").is_err());
    }
}
