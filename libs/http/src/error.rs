//! Turning failed responses into errors.

use std::error::Error as _;
use std::fmt::Write as _;
use std::time::Duration;

use langchain_core::{Error, SecretString};
use reqwest::header::HeaderMap;
use serde_json::Value;

const MAX_MESSAGE_CHARS: usize = 2000;

pub(crate) fn from_reqwest(error: reqwest::Error) -> Error {
    let retryable = error.is_connect()
        || error.is_timeout()
        || error.is_request()
        || error.is_body()
        || error.is_decode();
    let error = error.without_url();
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let _ = write!(message, ": {cause}");
        source = cause.source();
    }
    Error::Transport { message, retryable }
}

pub(crate) fn from_response(
    provider: &str,
    status: u16,
    headers: &HeaderMap,
    body: &[u8],
    secrets: &[SecretString],
) -> Error {
    let retryable = match header(headers, "x-should-retry") {
        Some("true") => true,
        Some("false") => false,
        _ => matches!(status, 408 | 409 | 429 | 500..),
    };
    let mut message = serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|v| {
            let error = v.get("error")?;
            if let Some(kind) = error.as_str() {
                // `{"error": "Kind", "message": "detail"}`, as Chroma sends.
                return Some(match v.get("message").and_then(Value::as_str) {
                    Some(detail) => format!("{kind}: {detail}"),
                    None => kind.to_owned(),
                });
            }
            let message = error.get("message")?.as_str()?;
            // OpenAI's error code, which LangChain finds in `str(error)` (the
            // whole body) to raise `ContextOverflowError`.
            let code = error.get("code").and_then(Value::as_str);
            Some(match code {
                Some(code @ "context_length_exceeded") if !message.contains(code) => {
                    format!("{message} ({code})")
                }
                _ => message.to_owned(),
            })
        })
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned());
    for secret in secrets.iter().map(SecretString::expose).filter(|s| !s.is_empty()) {
        message = message.replace(secret, "[REDACTED]");
    }
    Error::Provider {
        provider: provider.to_owned(),
        status: Some(status),
        message: shorten(message),
        retryable,
        retry_after: retry_after(headers),
    }
}

/// Error for a failure reported inside an otherwise successful stream.
pub fn stream_error(provider: &str, message: String, retryable: bool) -> Error {
    Error::Provider {
        provider: provider.to_owned(),
        status: None,
        message: shorten(message),
        retryable,
        retry_after: None,
    }
}

fn shorten(mut message: String) -> String {
    if let Some((end, _)) = message.char_indices().nth(MAX_MESSAGE_CHARS) {
        message.truncate(end);
        message.push('…');
    }
    message
}

fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    if let Some(ms) = header(headers, "retry-after-ms").and_then(|v| v.parse().ok()) {
        return Some(Duration::from_millis(ms));
    }
    header(headers, "retry-after")?.parse().ok().map(Duration::from_secs)
}

fn header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name)?.to_str().ok().map(str::trim)
}
