//! Short-lived credentials: sources of access tokens and a cache for them.

use std::future::Future;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use langchain_core::{Result, SecretString};
use tokio::sync::Mutex;

/// Supplies the token of a credential header before each request; see
/// [`HttpClient::with_token_source`](crate::HttpClient::with_token_source).
///
/// Implementations should cache their token (for example with
/// [`TokenCache`]), because this is called for every request and retry.
#[async_trait]
pub trait TokenSource: Send + Sync {
    /// Returns a token that is valid now.
    async fn token(&self) -> Result<SecretString>;
}

/// A token that never changes, such as one given by the caller.
#[derive(Clone)]
pub struct StaticToken(SecretString);

impl StaticToken {
    /// Wraps a token.
    pub fn new(token: SecretString) -> Self {
        Self(token)
    }
}

#[async_trait]
impl TokenSource for StaticToken {
    async fn token(&self) -> Result<SecretString> {
        Ok(self.0.clone())
    }
}

/// Keeps one access token until shortly before it expires.
///
/// Concurrent callers wait for one fetch instead of each starting their own.
/// A failed fetch is not cached.
pub struct TokenCache {
    slot: Mutex<Option<Cached>>,
    margin: Duration,
}

struct Cached {
    token: SecretString,
    /// When the token stops being handed out.
    renew_at: Instant,
}

impl TokenCache {
    /// Creates an empty cache that renews tokens `margin` before they expire.
    pub fn new(margin: Duration) -> Self {
        Self { slot: Mutex::new(None), margin }
    }

    /// Returns the cached token, or calls `fetch` for a new one. `fetch`
    /// returns the token and how long it is valid.
    pub async fn get_or_fetch<F, Fut>(&self, fetch: F) -> Result<SecretString>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(SecretString, Duration)>>,
    {
        let mut slot = self.slot.lock().await;
        if let Some(cached) = slot.as_ref().filter(|c| Instant::now() < c.renew_at) {
            return Ok(cached.token.clone());
        }
        let (token, lifetime) = fetch().await?;
        // A token that lives shorter than the margin is still used once.
        let renew_at = Instant::now() + lifetime.saturating_sub(self.margin);
        *slot = Some(Cached { token: token.clone(), renew_at });
        Ok(token)
    }

    /// Forgets the cached token, so the next call fetches a new one.
    pub async fn clear(&self) {
        *self.slot.lock().await = None;
    }
}

impl std::fmt::Debug for TokenCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TokenCache").field("margin", &self.margin).finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[tokio::test]
    async fn caches_until_the_margin_and_skips_failures() {
        let cache = TokenCache::new(Duration::from_secs(60));
        let calls = AtomicUsize::new(0);
        let fetch = |lifetime: u64| {
            let n = calls.fetch_add(1, Ordering::SeqCst);
            async move { Ok((SecretString::new(format!("t{n}")), Duration::from_secs(lifetime))) }
        };
        assert_eq!(cache.get_or_fetch(|| fetch(3600)).await.unwrap().expose(), "t0");
        assert_eq!(cache.get_or_fetch(|| fetch(3600)).await.unwrap().expose(), "t0");
        cache.clear().await;
        // Shorter than the margin: used once, then renewed.
        assert_eq!(cache.get_or_fetch(|| fetch(10)).await.unwrap().expose(), "t1");
        assert_eq!(cache.get_or_fetch(|| fetch(3600)).await.unwrap().expose(), "t2");
        let failed = cache
            .get_or_fetch(|| async {
                Err::<(SecretString, Duration), _>(langchain_core::Error::Config("x".into()))
            })
            .await;
        // The good token is still cached, so the failing fetch never ran.
        assert_eq!(failed.unwrap().expose(), "t2");
    }
}
