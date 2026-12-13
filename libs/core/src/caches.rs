//! Caches for model replies.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream;
use serde_json::{Value, json};

use crate::Result;
use crate::language_models::{ChatModel, ChatRequest, ChunkStream, ToolChoice};
use crate::messages::{AiMessage, MessageAccumulator};

/// Identifies one request to one model.
///
/// Two keys are equal when the model identity and every request field are
/// equal. JSON object keys are sorted, so argument order does not matter.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    model: String,
    prompt: String,
}

impl CacheKey {
    /// Builds the key of `request` for a model. `model` should name everything
    /// that changes replies besides the request, such as provider and model
    /// name.
    pub fn new(model: impl Into<String>, request: &ChatRequest) -> Self {
        let mut prompt = String::new();
        write_canonical(&mut prompt, &request_value(request));
        Self { model: model.into(), prompt }
    }

    /// Builds the key of `request` for `model`, identified by its
    /// [`llm_string`](ChatModel::llm_string), or by provider and model name
    /// when it has none.
    pub fn for_model(model: &(impl ChatModel + ?Sized), request: &ChatRequest) -> Self {
        let llm_string = model.llm_string(request, &ChatRequest::default());
        Self::new(llm_string.unwrap_or_else(|| model_identity(model, None)), request)
    }

    /// Model identity.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The request as canonical JSON.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    /// A stable 128-bit FNV-1a hash in hex, for caches that need short keys.
    ///
    /// It is stable across platforms and releases but not collision resistant
    /// against chosen input: do not share such a cache between distrustful
    /// users.
    pub fn digest(&self) -> String {
        const OFFSET: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        const PRIME: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        let mut hash = OFFSET;
        let model_len = self.model.len().to_le_bytes();
        let parts = [&model_len[..], self.model.as_bytes(), self.prompt.as_bytes()];
        for byte in parts.into_iter().flatten() {
            hash = (hash ^ u128::from(*byte)).wrapping_mul(PRIME);
        }
        format!("{hash:032x}")
    }
}

fn model_identity(model: &(impl ChatModel + ?Sized), namespace: Option<&str>) -> String {
    let identity = json!([namespace, model.provider(), model.model_name()]);
    identity.to_string()
}

fn request_value(request: &ChatRequest) -> Value {
    let tool_choice = request.tool_choice.as_ref().map(|choice| match choice {
        ToolChoice::Auto => json!("auto"),
        ToolChoice::None => json!("none"),
        ToolChoice::Required => json!("required"),
        ToolChoice::Any => json!("any"),
        ToolChoice::Tool(name) => json!({ "tool": name }),
    });
    let output_schema = request
        .output_schema
        .as_ref()
        .map(|schema| json!({ "name": schema.name, "schema": schema.schema }));
    let mut value = json!({
        "messages": request.messages,
        "tools": request.tools,
        "tool_choice": tool_choice,
        "output_schema": output_schema,
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
        "stop": request.stop,
    });
    // Left out when empty, so that keys of requests without them stay the same.
    if !request.tool_extras.is_empty()
        && let Value::Object(fields) = &mut value
    {
        fields.insert("tool_extras".into(), json!(request.tool_extras));
    }
    value
}

/// Writes JSON with object keys sorted.
fn write_canonical(out: &mut String, value: &Value) {
    match value {
        Value::Object(map) => {
            let mut entries: Vec<_> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            out.push('{');
            for (i, (key, value)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{}", Value::String(key.clone()));
                out.push(':');
                write_canonical(out, value);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(out, item);
            }
            out.push(']');
        }
        scalar => {
            let _ = write!(out, "{scalar}");
        }
    }
}

/// Stores model replies by request.
#[async_trait]
pub trait ChatCache: Send + Sync {
    /// The stored reply, if any.
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>>;

    /// Stores a reply, replacing any earlier one.
    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()>;

    /// Removes every reply.
    async fn clear(&self) -> Result<()>;
}

/// An in-process cache that drops the least recently used reply when full.
#[derive(Debug)]
pub struct InMemoryCache {
    capacity: usize,
    state: Mutex<Lru>,
}

#[derive(Debug, Default)]
struct Lru {
    entries: HashMap<CacheKey, (AiMessage, u64)>,
    order: BTreeMap<u64, CacheKey>,
    clock: u64,
}

impl Lru {
    fn touch(&mut self, key: &CacheKey) -> Option<AiMessage> {
        self.clock += 1;
        let clock = self.clock;
        let (reply, used) = self.entries.get_mut(key)?;
        self.order.remove(used);
        *used = clock;
        self.order.insert(clock, key.clone());
        Some(reply.clone())
    }
}

impl InMemoryCache {
    /// Creates a cache holding at most `capacity` replies (at least one).
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(1), state: Mutex::default() }
    }

    /// Number of stored replies.
    pub fn len(&self) -> usize {
        self.state.lock().unwrap_or_else(PoisonError::into_inner).entries.len()
    }

    /// Whether nothing is stored.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for InMemoryCache {
    /// Holds up to 1,000 replies.
    fn default() -> Self {
        Self::new(1000)
    }
}

#[async_trait]
impl ChatCache for InMemoryCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        Ok(self.state.lock().unwrap_or_else(PoisonError::into_inner).touch(key))
    }

    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()> {
        let mut lru = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if lru.touch(key).is_some() {
            if let Some(entry) = lru.entries.get_mut(key) {
                entry.0 = reply.clone();
            }
            return Ok(());
        }
        while lru.entries.len() >= self.capacity {
            let Some((_, oldest)) = lru.order.pop_first() else { break };
            lru.entries.remove(&oldest);
        }
        lru.clock += 1;
        let clock = lru.clock;
        lru.order.insert(clock, key.clone());
        lru.entries.insert(key.clone(), (reply.clone(), clock));
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        let mut lru = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        lru.entries.clear();
        lru.order.clear();
        Ok(())
    }
}

/// A chat model that answers repeated requests from a [`ChatCache`].
///
/// Replies are cached whatever the temperature, including their usage, which
/// a cached answer did not really consume. Errors are not cached. Lookup
/// errors are returned; a failed store is ignored and the reply still
/// returned. Concurrent identical requests may all reach the model.
///
/// Streaming uses the cache too: a hit is replayed as a single chunk, and a
/// miss streams from the model and stores the joined reply once the stream
/// ends without error. A stream dropped early is not stored.
pub struct Cached<M> {
    inner: M,
    cache: Arc<dyn ChatCache>,
    namespace: Option<String>,
}

impl<M: ChatModel> Cached<M> {
    /// Wraps `model`.
    pub fn new(model: M, cache: Arc<dyn ChatCache>) -> Self {
        Self { inner: model, cache, namespace: None }
    }

    /// Adds `namespace` to the model identity, so that differently configured
    /// models with the same name can share a cache.
    #[must_use]
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.namespace = Some(namespace.into());
        self
    }

    /// The wrapped model.
    pub fn inner(&self) -> &M {
        &self.inner
    }

    /// Returns the wrapped model.
    pub fn into_inner(self) -> M {
        self.inner
    }

    /// The key used for `request`. Its model is the model's
    /// [`llm_string`](ChatModel::llm_string), which is what Python's caches
    /// store, or provider and model name when it has none or a namespace is
    /// set.
    pub fn key(&self, request: &ChatRequest) -> CacheKey {
        let llm_string = match self.namespace {
            Some(_) => None,
            None => self.inner.llm_string(request, &ChatRequest::default()),
        };
        let model =
            llm_string.unwrap_or_else(|| model_identity(&self.inner, self.namespace.as_deref()));
        CacheKey::new(model, request)
    }
}

struct Recording {
    inner: ChunkStream,
    accumulator: Option<MessageAccumulator>,
    seen: bool,
    cache: Arc<dyn ChatCache>,
    key: CacheKey,
}

#[async_trait]
impl<M: ChatModel> ChatModel for Cached<M> {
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
        let key = self.key(request);
        if let Some(reply) = self.cache.lookup(&key).await? {
            return Ok(reply);
        }
        let reply = self.inner.generate(request).await?;
        let _ = self.cache.update(&key, &reply).await;
        Ok(reply)
    }

    async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
        let key = self.key(request);
        if let Some(reply) = self.cache.lookup(&key).await? {
            return Ok(stream::iter([Ok(reply.into())]).boxed());
        }
        let recording = Recording {
            inner: self.inner.stream(request).await?,
            accumulator: Some(MessageAccumulator::default()),
            seen: false,
            cache: Arc::clone(&self.cache),
            key,
        };
        Ok(stream::unfold(Some(recording), |state| async move {
            let mut state = state?;
            match state.inner.next().await {
                Some(Ok(chunk)) => {
                    state.seen = true;
                    if let Some(accumulator) = &mut state.accumulator
                        && accumulator.push(chunk.clone()).is_err()
                    {
                        state.accumulator = None;
                    }
                    Some((Ok(chunk), Some(state)))
                }
                Some(Err(error)) => {
                    state.accumulator = None;
                    Some((Err(error), Some(state)))
                }
                None => {
                    if let Some(accumulator) = state.accumulator.take()
                        && state.seen
                    {
                        let _ = state.cache.update(&state.key, &accumulator.finish()).await;
                    }
                    None
                }
            }
        })
        .boxed())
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

    use futures::stream::BoxStream;
    use serde_json::json;

    use super::*;
    use crate::Error;
    use crate::language_models::collect_stream;
    use crate::messages::{AiMessageChunk, ContentDelta, Message};
    use crate::testing::FakeChatModel;
    use crate::tools::ToolDefinition;

    fn request(text: &str) -> ChatRequest {
        ChatRequest::new(vec![Message::human(text)])
    }

    #[test]
    fn keys_are_canonical_and_sensitive() {
        let tool = |params: Value| ToolDefinition {
            name: "t".into(),
            description: "d".into(),
            parameters: params,
        };
        let a = request("hi").with_tools(vec![tool(json!({"a": 1, "b": 2}))]);
        let b = request("hi").with_tools(vec![tool(json!({"b": 2, "a": 1}))]);
        assert_eq!(CacheKey::new("m", &a), CacheKey::new("m", &b));
        assert_eq!(CacheKey::new("m", &a).digest(), CacheKey::new("m", &b).digest());
        assert_eq!(CacheKey::new("m", &a).digest().len(), 32);
        assert_ne!(CacheKey::new("m", &a), CacheKey::new("n", &a));
        assert_ne!(CacheKey::new("m", &a), CacheKey::new("m", &a.clone().with_max_tokens(5)));
        assert_ne!(
            CacheKey::new("m", &request("x")).digest(),
            CacheKey::new("m", &request("y")).digest()
        );
    }

    #[tokio::test]
    async fn lru_evicts_the_least_recently_used() {
        let cache = InMemoryCache::new(2);
        let (a, b, c) = (
            CacheKey::new("m", &request("a")),
            CacheKey::new("m", &request("b")),
            CacheKey::new("m", &request("c")),
        );
        cache.update(&a, &AiMessage::new("A")).await.unwrap();
        cache.update(&b, &AiMessage::new("B")).await.unwrap();
        assert!(cache.lookup(&a).await.unwrap().is_some());
        cache.update(&c, &AiMessage::new("C")).await.unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cache.lookup(&b).await.unwrap().is_none());
        assert_eq!(cache.lookup(&a).await.unwrap().unwrap().text(), "A");
        cache.update(&a, &AiMessage::new("A2")).await.unwrap();
        assert_eq!(cache.lookup(&a).await.unwrap().unwrap().text(), "A2");
        assert_eq!(cache.len(), 2);
        cache.clear().await.unwrap();
        assert!(cache.is_empty());
    }

    #[tokio::test]
    async fn repeated_requests_hit_the_cache() {
        let fake = FakeChatModel::new([
            Ok(AiMessage::new("one")),
            Err(Error::Config("boom".into())),
            Ok(AiMessage::new("two")),
        ]);
        let cache = Arc::new(InMemoryCache::default());
        let model = Cached::new(fake, cache.clone());
        assert_eq!(model.generate(&request("a")).await.unwrap().text(), "one");
        assert_eq!(model.generate(&request("a")).await.unwrap().text(), "one");
        assert!(model.generate(&request("b")).await.is_err());
        assert_eq!(model.generate(&request("b")).await.unwrap().text(), "two");
        assert_eq!(model.inner().requests().len(), 3);
        // A hit is replayed when streaming.
        let streamed = collect_stream(model.stream(&request("a")).await.unwrap()).await.unwrap();
        assert_eq!(streamed.text(), "one");
        assert_eq!(model.inner().requests().len(), 3);
        // Another namespace misses.
        let other = Cached::new(FakeChatModel::new([Ok(AiMessage::new("x"))]), cache)
            .with_namespace("other");
        assert_eq!(other.generate(&request("a")).await.unwrap().text(), "x");
    }

    struct Streaming;

    #[async_trait]
    impl ChatModel for Streaming {
        fn provider(&self) -> &str {
            "s"
        }

        fn model_name(&self) -> &str {
            "s"
        }

        async fn generate(&self, _: &ChatRequest) -> Result<AiMessage> {
            Err(Error::Config("stream only".into()))
        }

        async fn stream(&self, request: &ChatRequest) -> Result<ChunkStream> {
            let chunk = |text: &str| {
                Ok(AiMessageChunk {
                    deltas: vec![ContentDelta::Text { index: 0, text: text.into() }],
                    ..AiMessageChunk::default()
                })
            };
            let fail = request.messages.first().is_some_and(|m| m.text() == "fail");
            let mut items = vec![chunk("Hel"), chunk("lo")];
            if fail {
                items.push(Err(Error::Config("cut".into())));
            }
            let stream: BoxStream<'static, _> = stream::iter(items).boxed();
            Ok(stream)
        }
    }

    #[tokio::test]
    async fn completed_streams_are_stored() {
        let cache = Arc::new(InMemoryCache::default());
        let model = Cached::new(Streaming, cache.clone());
        let chunks: Vec<_> = model.stream(&request("ok")).await.unwrap().collect().await;
        assert_eq!(chunks.len(), 2);
        assert_eq!(model.generate(&request("ok")).await.unwrap().text(), "Hello");

        let stream = model.stream(&request("fail")).await.unwrap();
        assert!(collect_stream(stream).await.is_err());
        assert!(model.generate(&request("fail")).await.is_err());
        assert_eq!(cache.len(), 1);
    }
}
