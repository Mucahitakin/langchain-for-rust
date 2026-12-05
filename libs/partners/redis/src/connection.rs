//! Connections shared by the vector store, the history, the byte store and
//! the cache.

use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use langchain_core::{Error, Result, SecretString};
use redis::aio::ConnectionManager;
use redis::{Cmd, FromRedisValue, Pipeline, RedisError};

/// Longest wait to connect.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest wait for a reply.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);
/// Keys asked for per `SCAN` step.
const SCAN_COUNT: usize = 500;

/// Connects to `url` (`redis://`, or `rediss://` for TLS), reconnecting
/// automatically. Returns the connection and the secrets to keep out of
/// errors. Errors never contain the URL or its password.
pub(crate) async fn open(url: &SecretString) -> Result<(ConnectionManager, Vec<String>)> {
    let secrets = secrets_of(url.expose());
    let client = redis::Client::open(url.expose()).map_err(|e| {
        Error::InvalidInput(format!("invalid Redis URL: {}", redact_text(&e.to_string(), &secrets)))
    })?;
    if client.get_connection_info().redis_settings().protocol() != redis::ProtocolVersion::RESP2 {
        return Err(Error::InvalidInput("the Redis connection must use RESP2".into()));
    }
    // rustls needs one crypto provider for the process; keep the one
    // installed already, if any.
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let options = redis::aio::ConnectionManagerConfig::new()
        .set_connection_timeout(Some(CONNECT_TIMEOUT))
        .set_response_timeout(Some(RESPONSE_TIMEOUT))
        .set_number_of_retries(2);
    let connection = client
        .get_connection_manager_with_config(options)
        .await
        .map_err(|e| from_redis(&e, &secrets))?;
    Ok((connection, secrets))
}

/// A connection plus the secrets removed from its errors. Cloning is cheap.
#[derive(Clone)]
pub(crate) struct Connection {
    manager: ConnectionManager,
    secrets: Arc<Vec<String>>,
}

impl Connection {
    /// Connects with [`open`].
    pub(crate) async fn connect(url: &SecretString) -> Result<Self> {
        let (manager, secrets) = open(url).await?;
        Ok(Self { manager, secrets: Arc::new(secrets) })
    }

    /// Uses a connection set up elsewhere.
    pub(crate) fn from_manager(manager: ConnectionManager) -> Self {
        Self { manager, secrets: Arc::default() }
    }

    /// Runs one command.
    pub(crate) async fn run<T: FromRedisValue>(&self, command: &Cmd) -> Result<T> {
        let mut connection = self.manager.clone();
        command.query_async(&mut connection).await.map_err(|e| from_redis(&e, &self.secrets))
    }

    /// Runs a pipeline.
    pub(crate) async fn run_pipe<T: FromRedisValue>(&self, pipe: &Pipeline) -> Result<T> {
        let mut connection = self.manager.clone();
        pipe.query_async(&mut connection).await.map_err(|e| from_redis(&e, &self.secrets))
    }

    /// The keys matching the glob `pattern`, found with `SCAN` a step at a
    /// time (never `KEYS`, which blocks the server). A key may appear more
    /// than once if the keyspace is resized meanwhile.
    pub(crate) fn scan(&self, pattern: String) -> BoxStream<'static, Result<String>> {
        struct State {
            connection: Connection,
            pattern: String,
            cursor: Option<u64>,
            buffer: std::vec::IntoIter<String>,
        }
        let state = State {
            connection: self.clone(),
            pattern,
            cursor: Some(0),
            buffer: Vec::new().into_iter(),
        };
        stream::unfold(Some(state), |state| async move {
            let mut state = state?;
            loop {
                if let Some(key) = state.buffer.next() {
                    return Some((Ok(key), Some(state)));
                }
                let cursor = state.cursor?;
                let mut command = redis::cmd("SCAN");
                command.arg(cursor).arg("MATCH").arg(&state.pattern).arg("COUNT").arg(SCAN_COUNT);
                match state.connection.run::<(u64, Vec<String>)>(&command).await {
                    Ok((next, keys)) => {
                        state.cursor = (next != 0).then_some(next);
                        state.buffer = keys.into_iter();
                    }
                    Err(error) => return Some((Err(error), None)),
                }
            }
        })
        .boxed()
    }
}

/// Escapes the glob characters of `text` for `SCAN MATCH`.
pub(crate) fn escape_glob(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '*' | '?' | '[' | ']' | '\\') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The URL and any password in it, longest first.
pub(crate) fn secrets_of(url: &str) -> Vec<String> {
    let mut secrets = vec![url.to_owned()];
    if let Ok(parsed) = url::Url::parse(url) {
        if let Some(password) = parsed.password() {
            secrets.push(password.to_owned());
            let decoded: Vec<u8> = url::form_urlencoded::parse(format!("p={password}").as_bytes())
                .next()
                .map(|(_, v)| v.into_owned().into_bytes())
                .unwrap_or_default();
            if let Ok(decoded) = String::from_utf8(decoded) {
                secrets.push(decoded);
            }
        }
        if !parsed.username().is_empty() && parsed.password().is_none() {
            // `redis://secret@host` sends the user part as the password.
            secrets.push(parsed.username().to_owned());
        }
    }
    secrets.retain(|s| !s.is_empty());
    secrets.sort_by_key(|s| std::cmp::Reverse(s.len()));
    secrets
}

pub(crate) fn redact_text(message: &str, secrets: &[String]) -> String {
    let mut message = message.to_owned();
    for secret in secrets {
        message = message.replace(secret.as_str(), "[REDACTED]");
    }
    message
}

pub(crate) fn from_redis(error: &RedisError, secrets: &[String]) -> Error {
    let message = redact_text(&error.to_string(), secrets);
    if error.is_io_error()
        || error.is_timeout()
        || error.is_connection_dropped()
        || error.is_connection_refusal()
    {
        return Error::Transport { message: format!("redis: {message}"), retryable: true };
    }
    Error::Provider {
        provider: "redis".into(),
        status: None,
        message,
        retryable: false,
        retry_after: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_glob_patterns() {
        assert_eq!(escape_glob("a*b?[c]"), r"a\*b\?\[c\]");
        assert_eq!(escape_glob(r"x\y"), r"x\\y");
    }
}
