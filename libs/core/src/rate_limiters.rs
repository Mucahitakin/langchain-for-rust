//! Client-side request rate limits.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use tokio::time::Instant;

use crate::language_models::{ChatModel, ChatRequest, ChunkStream};
use crate::messages::AiMessage;
use crate::{Error, Result};

/// Decides when the next request may start.
#[async_trait]
pub trait RateLimiter: Send + Sync {
    /// Takes a permit if one is available now.
    fn try_acquire(&self) -> bool;

    /// Waits until a permit is available and takes it.
    async fn acquire(&self);
}

/// A token bucket shared by everything that holds it.
///
/// The bucket starts empty and fills at `requests_per_second`, up to
/// `max_bucket_size` tokens; each request takes one. Waiting callers check
/// every `check_every`, so that interval bounds the added latency. Waiters are
/// not served in order.
///
/// It limits how often requests start, not how many run at once or how many
/// tokens they use. Each process has its own bucket.
#[derive(Debug)]
pub struct InMemoryRateLimiter {
    requests_per_second: f64,
    check_every: Duration,
    max_bucket_size: f64,
    state: Mutex<Bucket>,
}

#[derive(Debug, Default)]
struct Bucket {
    available: f64,
    last: Option<Instant>,
}

impl InMemoryRateLimiter {
    /// Creates a limiter.
    ///
    /// `requests_per_second` must be positive and finite, `check_every` not
    /// zero, and `max_bucket_size` at least one.
    pub fn new(
        requests_per_second: f64,
        check_every: Duration,
        max_bucket_size: f64,
    ) -> Result<Self> {
        if !(requests_per_second.is_finite() && requests_per_second > 0.0) {
            return Err(Error::InvalidInput(
                "requests_per_second must be positive and finite".into(),
            ));
        }
        if check_every.is_zero() {
            return Err(Error::InvalidInput("check_every must not be zero".into()));
        }
        if !(max_bucket_size.is_finite() && max_bucket_size >= 1.0) {
            return Err(Error::InvalidInput("max_bucket_size must be at least 1".into()));
        }
        Ok(Self { requests_per_second, check_every, max_bucket_size, state: Mutex::default() })
    }

    /// Creates a limiter that checks every 100 ms and allows no bursts.
    pub fn per_second(requests_per_second: f64) -> Result<Self> {
        Self::new(requests_per_second, Duration::from_millis(100), 1.0)
    }

    /// Requests allowed per second.
    pub fn requests_per_second(&self) -> f64 {
        self.requests_per_second
    }
}

#[async_trait]
impl RateLimiter for InMemoryRateLimiter {
    fn try_acquire(&self) -> bool {
        let mut bucket = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let now = Instant::now();
        if let Some(last) = bucket.last {
            let refill =
                now.saturating_duration_since(last).as_secs_f64() * self.requests_per_second;
            bucket.available = (bucket.available + refill).min(self.max_bucket_size);
        }
        bucket.last = Some(now);
        if bucket.available >= 1.0 {
            bucket.available -= 1.0;
            true
        } else {
            false
        }
    }

    async fn acquire(&self) {
        while !self.try_acquire() {
            tokio::time::sleep(self.check_every).await;
        }
    }
}

/// A chat model that waits for a [`RateLimiter`] before each request.
///
/// A streamed request waits before it starts; the stream itself is not limited.
pub struct RateLimited<M> {
    inner: M,
    limiter: Arc<dyn RateLimiter>,
}

impl<M: ChatModel> RateLimited<M> {
    /// Wraps `model`. Share one limiter between models to limit them together.
    pub fn new(model: M, limiter: Arc<dyn RateLimiter>) -> Self {
        Self { inner: model, limiter }
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// Returns the wrapped model.
    pub fn into_inner(self) -> M {
        self.inner
    }
}

#[async_trait]
impl<M: ChatModel> ChatModel for RateLimited<M> {
    fn provider(&self) -> &str {
        self.inner.provider()
    }

    fn model_name(&self) -> &str {
        self.inner.model_name()
    }

    fn profile(&self) -> Option<crate::language_models::ModelProfile> {
        self.inner.profile()
    }

    fn supports_native_structured_output(&self) -> bool {
        self.inner.supports_native_structured_output()
    }

    fn structured_output_style(
        &self,
        request: &crate::language_models::ChatRequest,
    ) -> crate::language_models::StructuredOutputStyle {
        self.inner.structured_output_style(request)
    }

    fn llm_string(
        &self,
        call: &crate::language_models::ChatRequest,
        settings: &crate::language_models::ChatRequest,
    ) -> Option<String> {
        self.inner.llm_string(call, settings)
    }

    fn supports_media(&self, media_type: &str) -> bool {
        self.inner.supports_media(media_type)
    }

    async fn generate(&self, request: &ChatRequest) -> Result<AiMessage> {
        self.limiter.acquire().await;
        self.inner.generate(request).await
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        self.limiter.acquire().await;
        self.inner.stream(request).await
    }

    async fn get_num_tokens_from_messages(
        &self,
        messages: &[crate::Message],
        tools: Option<&[crate::tools::ToolDefinition]>,
    ) -> Result<u64> {
        self.inner.get_num_tokens_from_messages(messages, tools).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::language_models::collect_stream;
    use crate::messages::Message;
    use crate::testing::FakeChatModel;

    #[test]
    fn invalid_settings_are_rejected() {
        assert!(InMemoryRateLimiter::per_second(0.0).is_err());
        assert!(InMemoryRateLimiter::per_second(f64::NAN).is_err());
        assert!(InMemoryRateLimiter::new(1.0, Duration::ZERO, 1.0).is_err());
        assert!(InMemoryRateLimiter::new(1.0, Duration::from_millis(1), 0.5).is_err());
    }

    #[tokio::test(start_paused = true)]
    async fn bucket_starts_empty_and_refills() {
        let limiter = InMemoryRateLimiter::new(10.0, Duration::from_millis(10), 2.0).unwrap();
        assert!(!limiter.try_acquire());
        tokio::time::advance(Duration::from_secs(1)).await;
        // Ten tokens accrued, but the bucket holds two.
        assert!(limiter.try_acquire());
        assert!(limiter.try_acquire());
        assert!(!limiter.try_acquire());
    }

    #[tokio::test(start_paused = true)]
    async fn acquire_spaces_requests() {
        let limiter = InMemoryRateLimiter::new(10.0, Duration::from_millis(10), 1.0).unwrap();
        let start = Instant::now();
        for _ in 0..3 {
            limiter.acquire().await;
        }
        let elapsed = start.elapsed();
        assert!(elapsed >= Duration::from_millis(290), "{elapsed:?}");
        assert!(elapsed < Duration::from_millis(400), "{elapsed:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn wrapped_model_waits_for_generate_and_stream() {
        let model = FakeChatModel::new([Ok(AiMessage::new("a")), Ok(AiMessage::new("b"))]);
        let limiter = Arc::new(InMemoryRateLimiter::per_second(2.0).unwrap());
        let model = RateLimited::new(model, limiter);
        assert_eq!(model.provider(), "fake");
        let start = Instant::now();
        let request = ChatRequest::new(vec![Message::human("hi")]);
        assert_eq!(model.generate(&request).await.unwrap().text(), "a");
        let streamed = collect_stream(model.stream(&request).await.unwrap()).await.unwrap();
        assert_eq!(streamed.text(), "b");
        assert!(start.elapsed() >= Duration::from_millis(990));
        assert_eq!(model.inner().requests().len(), 2);
    }
}
