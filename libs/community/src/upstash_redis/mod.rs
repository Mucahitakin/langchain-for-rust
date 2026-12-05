//! Upstash Redis over its REST API: a chat message history, a byte store
//! and a model cache, like the `upstash_redis` integrations of
//! `@langchain/community`.
//!
//! Build one [`UpstashRedisClient`] from the database's REST URL and token
//! (`UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN` for
//! [`UpstashRedisClient::from_env`]) and share it:
//!
//! - [`UpstashRedisChatMessageHistory`]: the messages of a session in a list,
//!   with an optional TTL.
//! - [`UpstashRedisStore`]: a `ByteStore`; values are kept base64-encoded,
//!   since the REST API carries JSON text. Key listing uses `SCAN`.
//! - [`UpstashRedisCache`]: a `ChatCache` for `langchain_core::Cached`, with
//!   an optional TTL.
//!
//! Each command is one HTTPS request; writes of several values go through
//! the transaction endpoint, so they apply together. The token is sent as a
//! bearer token and removed from error text.
//!
//! ```no_run
//! # async fn demo() -> langchain_core::Result<()> {
//! use std::time::Duration;
//! use langchain_community::upstash_redis::{
//!     UpstashRedisChatMessageHistory, UpstashRedisClient,
//! };
//! use langchain_core::Message;
//! use langchain_core::chat_history::ChatMessageHistory;
//!
//! let client = UpstashRedisClient::from_env()?;
//! let history = UpstashRedisChatMessageHistory::new(client, "user-42")?
//!     .with_ttl(Duration::from_secs(3600));
//! history.add_message(Message::human("hello")).await?;
//! # Ok(())
//! # }
//! ```

mod cache;
mod history;
mod store;

pub use cache::UpstashRedisCache;
pub use history::UpstashRedisChatMessageHistory;
pub use store::UpstashRedisStore;

use std::fmt;
use std::time::Duration;

use futures::StreamExt;
use futures::stream::{self, BoxStream};
use langchain_core::{Error, Result, SecretString};
use langchain_http::{HttpClient, HttpConfig};
use serde::Deserialize;
use serde_json::Value;

const PROVIDER: &str = "upstash_redis";
/// Environment variable read by [`UpstashRedisClient::from_env`] for the URL.
pub const UPSTASH_REDIS_URL_VARIABLE: &str = "UPSTASH_REDIS_REST_URL";
/// Environment variable read by [`UpstashRedisClient::from_env`] for the
/// token.
pub const UPSTASH_REDIS_TOKEN_VARIABLE: &str = "UPSTASH_REDIS_REST_TOKEN";
/// Keys asked for per `SCAN` step.
const SCAN_COUNT: &str = "500";
/// Keys per `DEL` command.
pub(crate) const DELETE_BATCH: usize = 1000;

/// A client of one Upstash Redis database. Cloning is cheap.
#[derive(Clone)]
pub struct UpstashRedisClient {
    http: HttpClient,
    token: SecretString,
}

impl fmt::Debug for UpstashRedisClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstashRedisClient").finish_non_exhaustive()
    }
}

/// The reply to one command.
#[derive(Deserialize)]
struct Reply {
    #[serde(default)]
    result: Value,
    error: Option<String>,
}

impl Reply {
    /// The result, or the error with `token` removed from its text.
    fn into_result(self, token: &SecretString) -> Result<Value> {
        match self.error {
            Some(message) => Err(Error::Provider {
                provider: PROVIDER.into(),
                status: None,
                message: redact(&message, token),
                retryable: false,
                retry_after: None,
            }),
            None => Ok(self.result),
        }
    }
}

impl UpstashRedisClient {
    /// A client of the database at `url` (its REST URL, such as
    /// `https://example-12345.upstash.io`).
    pub fn new(url: &str, token: &SecretString) -> Result<Self> {
        Self::with_config(HttpConfig::new(url), token)
    }

    /// Reads `UPSTASH_REDIS_REST_URL` and `UPSTASH_REDIS_REST_TOKEN`.
    pub fn from_env() -> Result<Self> {
        let url = std::env::var(UPSTASH_REDIS_URL_VARIABLE)
            .map_err(|_| Error::Config(format!("{UPSTASH_REDIS_URL_VARIABLE} is not set")))?;
        Self::new(url.trim(), &SecretString::from_env(UPSTASH_REDIS_TOKEN_VARIABLE)?)
    }

    /// A client with custom limits or endpoint, for example a test server.
    pub fn with_config(config: HttpConfig, token: &SecretString) -> Result<Self> {
        let http =
            HttpClient::new(PROVIDER, config)?.with_secret("authorization", "Bearer ", token)?;
        Ok(Self { http, token: SecretString::new(token.expose().trim()) })
    }

    /// Runs one command, such as `["GET", "key"]`, and returns its result.
    pub async fn command(&self, command: &[Value]) -> Result<Value> {
        let reply: Reply = self.http.post_json("/", &command).await?;
        reply.into_result(&self.token)
    }

    /// Runs commands in one transaction (`MULTI`/`EXEC`), returning their
    /// results in order; the first failed command's error is returned.
    pub async fn transaction(&self, commands: &[Vec<Value>]) -> Result<Vec<Value>> {
        if commands.is_empty() {
            return Ok(Vec::new());
        }
        let replies: Vec<Reply> = self.http.post_json("/multi-exec", &commands).await?;
        if replies.len() != commands.len() {
            return Err(Error::Parse("Upstash returned the wrong number of results".into()));
        }
        replies.into_iter().map(|reply| reply.into_result(&self.token)).collect()
    }

    /// Keys matching the glob `pattern`, found with `SCAN` a step at a time.
    pub(crate) fn scan(&self, pattern: String) -> BoxStream<'static, Result<String>> {
        struct State {
            client: UpstashRedisClient,
            pattern: String,
            cursor: Option<String>,
            buffer: std::vec::IntoIter<String>,
        }
        let state = State {
            client: self.clone(),
            pattern,
            cursor: Some("0".into()),
            buffer: Vec::new().into_iter(),
        };
        stream::unfold(Some(state), |state| async move {
            let mut state = state?;
            loop {
                if let Some(key) = state.buffer.next() {
                    return Some((Ok(key), Some(state)));
                }
                let cursor = state.cursor.take()?;
                let command = [
                    Value::from("SCAN"),
                    Value::from(cursor),
                    Value::from("MATCH"),
                    Value::from(state.pattern.as_str()),
                    Value::from("COUNT"),
                    Value::from(SCAN_COUNT),
                ];
                match state.client.command(&command).await.and_then(parse_scan) {
                    Ok((next, keys)) => {
                        state.cursor = (next != "0").then_some(next);
                        state.buffer = keys.into_iter();
                    }
                    Err(error) => return Some((Err(error), None)),
                }
            }
        })
        .boxed()
    }

    /// Deletes `keys` in batches.
    pub(crate) async fn delete(&self, keys: &[String]) -> Result<()> {
        for batch in keys.chunks(DELETE_BATCH) {
            let mut command = vec![Value::from("DEL")];
            command.extend(batch.iter().map(|k| Value::from(k.as_str())));
            self.command(&command).await?;
        }
        Ok(())
    }
}

/// `["cursor", ["key", ...]]`; the cursor may arrive as a string or number.
fn parse_scan(result: Value) -> Result<(String, Vec<String>)> {
    let bad = || Error::Parse("unexpected SCAN reply from Upstash".to_owned());
    let Value::Array(mut parts) = result else { return Err(bad()) };
    if parts.len() != 2 {
        return Err(bad());
    }
    let keys = parts.pop().ok_or_else(bad)?;
    let cursor = match parts.pop().ok_or_else(bad)? {
        Value::String(cursor) => cursor,
        Value::Number(cursor) => cursor.to_string(),
        _ => return Err(bad()),
    };
    let keys = serde_json::from_value(keys).map_err(|_| bad())?;
    Ok((cursor, keys))
}

fn redact(text: &str, token: &SecretString) -> String {
    let token = token.expose();
    if token.is_empty() { text.to_owned() } else { text.replace(token, "[REDACTED]") }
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

/// A TTL in milliseconds, at least one, as a command argument.
pub(crate) fn millis(ttl: Duration) -> Value {
    Value::from(u64::try_from(ttl.as_millis()).unwrap_or(u64::MAX).max(1).to_string())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn parses_scan_replies_and_escapes_globs() {
        assert_eq!(
            parse_scan(json!(["12", ["a", "b"]])).unwrap(),
            ("12".into(), vec!["a".into(), "b".into()])
        );
        assert_eq!(parse_scan(json!([0, []])).unwrap().0, "0");
        assert!(parse_scan(json!(["0"])).is_err());
        assert_eq!(escape_glob(r"a*b?[c]\"), r"a\*b\?\[c\]\\");
        assert_eq!(millis(Duration::ZERO), json!("1"));
    }
}
