//! The connection shared by the savers, the store and the cache.

use std::sync::Arc;
use std::time::Duration;

use langchain_core::{Error, Result, SecretString};
use redis::aio::ConnectionManager;
use redis::{Cmd, FromRedisValue, Pipeline, RedisError, ScriptInvocation};

/// Longest wait to connect.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Longest wait for a reply.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);
/// Keys asked for per `SCAN` step.
const SCAN_COUNT: usize = 500;

/// A connection plus the secrets removed from its errors. Cloning is cheap.
#[derive(Clone)]
pub(crate) struct Connection {
    manager: ConnectionManager,
    secrets: Arc<Vec<String>>,
}

impl Connection {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS), reconnecting
    /// automatically. Errors never contain the URL or its password.
    pub(crate) async fn connect(url: &SecretString) -> Result<Self> {
        let secrets = secrets_of(url.expose());
        let client = redis::Client::open(url.expose().trim()).map_err(|e| {
            Error::InvalidInput(format!(
                "invalid Redis URL: {}",
                redact_text(&e.to_string(), &secrets)
            ))
        })?;
        // rustls needs one crypto provider for the process; keep the one
        // installed already, if any.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let options = redis::aio::ConnectionManagerConfig::new()
            .set_connection_timeout(Some(CONNECT_TIMEOUT))
            .set_response_timeout(Some(RESPONSE_TIMEOUT))
            .set_number_of_retries(2);
        let manager = client
            .get_connection_manager_with_config(options)
            .await
            .map_err(|e| from_redis(&e, &secrets))?;
        Ok(Self { manager, secrets: Arc::new(secrets) })
    }

    /// Uses a connection set up elsewhere.
    pub(crate) fn from_manager(manager: ConnectionManager) -> Self {
        Self { manager, secrets: Arc::default() }
    }

    fn error(&self, error: &RedisError) -> Error {
        from_redis(error, &self.secrets)
    }

    /// Runs one command.
    pub(crate) async fn run<T: FromRedisValue>(&self, command: &Cmd) -> Result<T> {
        let mut connection = self.manager.clone();
        command.query_async(&mut connection).await.map_err(|e| self.error(&e))
    }

    /// Runs a pipeline.
    pub(crate) async fn run_pipe<T: FromRedisValue>(&self, pipe: &Pipeline) -> Result<T> {
        let mut connection = self.manager.clone();
        pipe.query_async(&mut connection).await.map_err(|e| self.error(&e))
    }

    /// Runs a Lua script, loading it first if the server lacks it.
    pub(crate) async fn run_script<T: FromRedisValue>(
        &self,
        script: &ScriptInvocation<'_>,
    ) -> Result<T> {
        let mut connection = self.manager.clone();
        script.invoke_async(&mut connection).await.map_err(|e| self.error(&e))
    }

    /// Every key matching the glob `pattern`, found with `SCAN` (never
    /// `KEYS`, which blocks the server). A key may appear more than once.
    pub(crate) async fn scan(&self, pattern: &str) -> Result<Vec<Vec<u8>>> {
        let mut found = Vec::new();
        let mut cursor = 0_u64;
        loop {
            let mut command = redis::cmd("SCAN");
            command.arg(cursor).arg("MATCH").arg(pattern).arg("COUNT").arg(SCAN_COUNT);
            let (next, keys): (u64, Vec<Vec<u8>>) = self.run(&command).await?;
            found.extend(keys);
            if next == 0 {
                return Ok(found);
            }
            cursor = next;
        }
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
fn secrets_of(url: &str) -> Vec<String> {
    let mut secrets = vec![url.to_owned(), url.trim().to_owned()];
    if let Ok(parsed) = url::Url::parse(url.trim()) {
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

fn redact_text(message: &str, secrets: &[String]) -> String {
    let mut message = message.to_owned();
    for secret in secrets {
        message = message.replace(secret.as_str(), "[REDACTED]");
    }
    message
}

fn from_redis(error: &RedisError, secrets: &[String]) -> Error {
    let message = redact_text(&error.to_string(), secrets);
    let retryable = error.is_io_error()
        || error.is_timeout()
        || error.is_connection_dropped()
        || error.is_connection_refusal();
    Error::Transport { message: format!("redis: {message}"), retryable }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_globs_and_finds_secrets() {
        assert_eq!(escape_glob("a*b?[c]"), r"a\*b\?\[c\]");
        let secrets = secrets_of("redis://user:p%40ss@host:6379/0");
        assert!(secrets.contains(&"p%40ss".to_owned()) && secrets.contains(&"p@ss".to_owned()));
        assert_eq!(redact_text("x p@ss y", &secrets), "x [REDACTED] y");
    }
}
