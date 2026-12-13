//! A semantic cache of model replies, langchain-redis's
//! `RedisSemanticCache` on RedisVL's `SemanticCache`.
//!
//! Entries are hashes under `{name}:{entry_id}` in a search index named
//! `name` (`FT.CREATE name ON HASH PREFIX 1 name`), with RedisVL's fields:
//! `entry_id`, `prompt`, `response`, `prompt_vector` (float32 bytes),
//! `inserted_at`, `updated_at`, `metadata` (`json.dumps({"llm_string":
//! …})`) and the tag `llm_string_hash`, the MD5 of the model string. The
//! entry id is RedisVL's `hashify(prompt, filters)`, so updating the same
//! prompt of the same model replaces its entry.
//!
//! The prompt is the request's messages as LangChain Python's chat models
//! give a cache (`dumps` of the messages without ids), and `response` is
//! `json.dumps([dumps(ChatGeneration)])`, Python's
//! `_serialize_generations`; Python's entries are read back. The model
//! string is [`CacheKey::model`] unless set with
//! [`with_llm_string`](RedisSemanticCache::with_llm_string). With
//! `langchain_core::Cached` that is the model's
//! [`llm_string`](langchain_core::ChatModel::llm_string), the text of
//! Python's `model._get_llm_string()`, so a Python process with the same
//! model shares the entries. Models without a Python class, and
//! configurations whose string cannot be built here, are named by provider
//! and model instead; to share their entries, pass Python's string.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::messages::{
    AiMessage, cache_prompt_of, dumps_generations, loads_generations, python_json_dumps,
};
use langchain_core::{Embeddings, Error, Result, SecretString};
use md5::Md5;
use redis::Value as Reply;
use redis::aio::ConnectionManager;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::connection::{Connection, escape_glob};
use crate::query::escape_tag;

/// The default cache name, `_DEFAULT_CACHE_NAME`.
pub const DEFAULT_SEMANTIC_CACHE_NAME: &str = "llmcache";
/// The default key prefix, `_DEFAULT_CACHE_PREFIX`.
pub const DEFAULT_SEMANTIC_CACHE_PREFIX: &str = "llmcache";
/// The default distance threshold of langchain-redis.
pub const DEFAULT_DISTANCE_THRESHOLD: f64 = 0.2;
/// The tag field scoping entries by model, `_LLM_STRING_HASH_FIELD_NAME`.
pub const LLM_STRING_HASH_FIELD: &str = "llm_string_hash";
const VECTOR_FIELD: &str = "prompt_vector";
const DISTANCE_FIELD: &str = "vector_distance";
const DELETE_BATCH: usize = 1000;

/// Gives the `llm_string` of a cache key; see the module documentation.
pub type LlmString = Arc<dyn Fn(&CacheKey) -> String + Send + Sync>;

/// `_hash_llm_string`: the MD5 hex digest of the model string.
fn hash_llm_string(llm_string: &str) -> String {
    Md5::digest(llm_string.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// RedisVL's `hashify(prompt, {"llm_string_hash": hash})`.
fn entry_id(prompt: &str, llm_hash: &str) -> String {
    let content = format!("{prompt}{LLM_STRING_HASH_FIELD}{llm_hash}");
    Sha256::digest(content.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

/// `_get_cache_name`: the RedisVL cache name for `name` and `prefix`.
fn cache_name(name: Option<&str>, prefix: Option<&str>) -> String {
    if let Some(prefix) = prefix.filter(|p| !p.is_empty() && *p != DEFAULT_SEMANTIC_CACHE_PREFIX) {
        if let Some(name) =
            name.filter(|n| !n.is_empty() && *n != DEFAULT_SEMANTIC_CACHE_NAME && n != &prefix)
        {
            return format!("{name}:{prefix}");
        }
        return prefix.to_owned();
    }
    name.unwrap_or(DEFAULT_SEMANTIC_CACHE_NAME).to_owned()
}

/// RedisVL's hash of an entry, without the vector and the timestamps.
fn entry_fields(
    prompt: String,
    llm_string: &str,
    reply: &AiMessage,
) -> [(&'static str, String); 5] {
    let llm_hash = hash_llm_string(llm_string);
    [
        ("entry_id", entry_id(&prompt, &llm_hash)),
        ("prompt", prompt),
        ("response", dumps_generations(reply)),
        ("metadata", python_json_dumps(&json!({"llm_string": llm_string}))),
        (LLM_STRING_HASH_FIELD, llm_hash),
    ]
}

fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or_default()
}

fn text(reply: &Reply) -> Option<String> {
    match reply {
        Reply::BulkString(bytes) => String::from_utf8(bytes.clone()).ok(),
        Reply::SimpleString(s) => Some(s.clone()),
        Reply::Int(n) => Some(n.to_string()),
        Reply::Double(x) => Some(x.to_string()),
        _ => None,
    }
}

/// Whether an `FT.INFO` error says the index does not exist. Servers answer
/// "Unknown index name" or "no such index"; the redis client reports the
/// first word as the error code, giving `"Unknown": index name`.
fn is_missing_index(message: &str) -> bool {
    let words = message
        .to_lowercase()
        .replace(['"', ':'], " ")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    words.contains("unknown index") || words.contains("no such index")
}

fn mentions(reply: &Reply, word: &str) -> bool {
    match reply {
        Reply::Array(items) | Reply::Set(items) => items.iter().any(|i| mentions(i, word)),
        other => text(other).is_some_and(|t| t == word),
    }
}

/// A semantic [`ChatCache`] on the Redis Query Engine, langchain-redis's
/// `RedisSemanticCache`: a prompt is embedded and the nearest stored prompt
/// of the same model answers if its cosine distance is at most the
/// threshold (0.2 by default).
///
/// It needs Redis 8, Redis Stack or another server with the search module.
#[derive(Clone)]
pub struct RedisSemanticCache {
    connection: Connection,
    embeddings: Arc<dyn Embeddings>,
    name: String,
    distance_threshold: f64,
    ttl: Option<Duration>,
    llm_string: Option<LlmString>,
}

impl fmt::Debug for RedisSemanticCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisSemanticCache")
            .field("name", &self.name)
            .field("distance_threshold", &self.distance_threshold)
            .field("ttl", &self.ttl)
            .finish_non_exhaustive()
    }
}

/// Options of [`RedisSemanticCache`], Python's keyword arguments.
#[derive(Debug, Clone)]
pub struct RedisSemanticCacheOptions {
    /// The largest distance that is a hit, `distance_threshold`, in cosine
    /// distance (0 to 2).
    pub distance_threshold: f64,
    /// How long entries live, `ttl`, in whole seconds as Python's `int`;
    /// forever when `None` or under a second.
    pub ttl: Option<Duration>,
    /// The cache name, `name`.
    pub name: Option<String>,
    /// The key prefix, `prefix`; see [`RedisSemanticCache::name`].
    pub prefix: Option<String>,
}

impl Default for RedisSemanticCacheOptions {
    fn default() -> Self {
        Self {
            distance_threshold: DEFAULT_DISTANCE_THRESHOLD,
            ttl: None,
            name: Some(DEFAULT_SEMANTIC_CACHE_NAME.into()),
            prefix: Some(DEFAULT_SEMANTIC_CACHE_PREFIX.into()),
        }
    }
}

impl RedisSemanticCache {
    /// Connects to `url` and creates the index unless it exists, as
    /// Python's constructor does (embedding `"test"` to learn the
    /// dimensions).
    ///
    /// # Errors
    ///
    /// A connection or server error; [`Error::InvalidInput`] for a threshold
    /// outside 0 to 2; [`Error::Config`] when the index was created by a
    /// langchain-redis version that did not scope entries by model.
    pub async fn connect(
        url: &SecretString,
        embeddings: Arc<dyn Embeddings>,
        options: RedisSemanticCacheOptions,
    ) -> Result<Self> {
        Self::open(Connection::connect(url).await?, embeddings, options).await
    }

    /// Uses a connection set up elsewhere (RESP2), Python's `redis_client`.
    ///
    /// # Errors
    ///
    /// As [`connect`](Self::connect).
    pub async fn from_connection(
        connection: ConnectionManager,
        embeddings: Arc<dyn Embeddings>,
        options: RedisSemanticCacheOptions,
    ) -> Result<Self> {
        Self::open(Connection::from_manager(connection), embeddings, options).await
    }

    async fn open(
        connection: Connection,
        embeddings: Arc<dyn Embeddings>,
        options: RedisSemanticCacheOptions,
    ) -> Result<Self> {
        let threshold = options.distance_threshold;
        if !threshold.is_finite() || !(0.0..=2.0).contains(&threshold) {
            return Err(Error::InvalidInput(format!(
                "distance_threshold must be between 0 and 2, got {threshold}"
            )));
        }
        let dims = embeddings.embed_query("test").await?.len();
        let cache = Self {
            connection,
            embeddings,
            name: cache_name(options.name.as_deref(), options.prefix.as_deref()),
            distance_threshold: threshold,
            ttl: options.ttl,
            llm_string: None,
        };
        cache.create_index(dims).await?;
        Ok(cache)
    }

    /// The arguments of `FT.CREATE`: RedisVL's semantic cache schema plus
    /// the `llm_string_hash` tag.
    pub fn create_args(&self, dims: usize) -> Vec<String> {
        let name = &self.name;
        [
            name.as_str(),
            "ON",
            "HASH",
            "PREFIX",
            "1",
            name.as_str(),
            "SCHEMA",
            "prompt",
            "TEXT",
            "WEIGHT",
            "1.0",
            "response",
            "TEXT",
            "WEIGHT",
            "1.0",
            "inserted_at",
            "NUMERIC",
            "updated_at",
            "NUMERIC",
            VECTOR_FIELD,
            "VECTOR",
            "FLAT",
            "6",
            "TYPE",
            "FLOAT32",
            "DIM",
            &dims.to_string(),
            "DISTANCE_METRIC",
            "COSINE",
            LLM_STRING_HASH_FIELD,
            "TAG",
            "SEPARATOR",
            ",",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect()
    }

    async fn create_index(&self, dims: usize) -> Result<()> {
        let mut info = redis::cmd("FT.INFO");
        info.arg(&self.name);
        match self.connection.run::<Reply>(&info).await {
            Ok(reply) if mentions(&reply, LLM_STRING_HASH_FIELD) => Ok(()),
            Ok(_) => Err(Error::Config(format!(
                "Semantic cache index '{}' was created by an earlier version of \
                 langchain-redis and cannot scope entries by llm_string. Upgrade it by \
                 calling RedisSemanticCache.migrate_index() with the same connection, name \
                 and prefix.",
                self.name
            ))),
            Err(Error::Provider { message, .. }) if is_missing_index(&message) => {
                let mut command = redis::cmd("FT.CREATE");
                command.arg(self.create_args(dims));
                self.connection.run::<()>(&command).await
            }
            Err(error) => Err(error),
        }
    }

    /// The name of the index, which is also the key prefix, `name()`: the
    /// `name` given, unless a non-default `prefix` was also given; then the
    /// prefix, or `{name}:{prefix}` when both differ from the defaults and
    /// from each other.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The `FT.SEARCH` query of a lookup: the nearest entry with the
    /// model's `llm_string_hash`.
    pub fn lookup_query(llm_string: &str) -> String {
        format!(
            "(@{LLM_STRING_HASH_FIELD}:{{{}}})=>[KNN 1 @{VECTOR_FIELD} $vector AS {DISTANCE_FIELD}]",
            escape_tag(&hash_llm_string(llm_string))
        )
    }

    /// Uses this `llm_string` for each key instead of [`CacheKey::model`],
    /// for models that have no
    /// [`llm_string`](langchain_core::ChatModel::llm_string) of their own.
    #[must_use]
    pub fn with_llm_string(mut self, llm_string: LlmString) -> Self {
        self.llm_string = Some(llm_string);
        self
    }

    fn llm_string(&self, key: &CacheKey) -> String {
        self.llm_string.as_ref().map_or_else(|| key.model().to_owned(), |f| f(key))
    }

    fn key(&self, id: &str) -> String {
        format!("{}:{id}", self.name)
    }
}

/// RedisVL's `expire(key, ttl)`: whole seconds; no TTL below one second,
/// as Python's `ttl=0` sets none.
fn expire_command(key: &str, ttl: Duration) -> Option<redis::Cmd> {
    let seconds = ttl.as_secs();
    (seconds > 0).then(|| {
        let mut command = redis::cmd("EXPIRE");
        command.arg(key).arg(seconds);
        command
    })
}

#[async_trait]
impl ChatCache for RedisSemanticCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        let prompt = cache_prompt_of(key)?;
        let llm = self.llm_string(key);
        let vector = self.embeddings.embed_query(&prompt).await?;
        let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut command = redis::cmd("FT.SEARCH");
        command.arg(&self.name).arg(Self::lookup_query(&llm));
        command.arg("PARAMS").arg(2).arg("vector").arg(bytes);
        command.arg("SORTBY").arg(DISTANCE_FIELD).arg("ASC");
        let fields = ["response", "metadata", DISTANCE_FIELD];
        command.arg("RETURN").arg(fields.len()).arg(&fields[..]);
        command.arg("LIMIT").arg(0).arg(1).arg("DIALECT").arg(2);
        let reply: Reply = self.connection.run(&command).await?;
        let Reply::Array(items) = reply else { return Ok(None) };
        let mut items = items.into_iter().skip(1);
        while let (Some(redis_key), Some(Reply::Array(pairs))) = (items.next(), items.next()) {
            let mut response = None;
            let mut metadata = None;
            let mut distance = None;
            for pair in pairs.chunks(2) {
                let [name, value] = pair else { continue };
                match text(name).as_deref() {
                    Some("response") => response = text(value),
                    Some("metadata") => metadata = text(value),
                    Some(DISTANCE_FIELD) => {
                        distance = text(value).and_then(|d| d.parse::<f64>().ok());
                    }
                    _ => {}
                }
            }
            // RedisVL's `_within_threshold`: inclusive.
            if distance.is_some_and(|d| d > self.distance_threshold) {
                continue;
            }
            // RedisVL refreshes the TTL of a hit.
            if let (Some(ttl), Some(redis_key)) = (self.ttl, text(&redis_key))
                && let Some(expire) = expire_command(&redis_key, ttl)
            {
                self.connection.run::<()>(&expire).await?;
            }
            let model = metadata
                .and_then(|m| serde_json::from_str::<Value>(&m).ok())
                .and_then(|m| m.get("llm_string").and_then(Value::as_str).map(str::to_owned));
            if model.as_deref() == Some(llm.as_str()) {
                return Ok(response.as_deref().and_then(loads_generations));
            }
        }
        Ok(None)
    }

    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()> {
        let prompt = cache_prompt_of(key)?;
        let llm = self.llm_string(key);
        let vector = self.embeddings.embed_query(&prompt).await?;
        let bytes: Vec<u8> = vector.iter().flat_map(|x| x.to_le_bytes()).collect();
        let fields = entry_fields(prompt, &llm, reply);
        let [(_, id), ..] = &fields;
        let redis_key = self.key(id);
        let timestamp = python_json_dumps(&json!(now()));
        let mut command = redis::cmd("HSET");
        command
            .arg(&redis_key)
            .arg(VECTOR_FIELD)
            .arg(bytes)
            .arg("inserted_at")
            .arg(&timestamp)
            .arg("updated_at")
            .arg(&timestamp);
        for (name, value) in &fields {
            command.arg(name).arg(value);
        }
        self.connection.run::<()>(&command).await?;
        if let Some(expire) = self.ttl.and_then(|ttl| expire_command(&redis_key, ttl)) {
            self.connection.run::<()>(&expire).await?;
        }
        Ok(())
    }

    /// Deletes every key under `{name}:`, keeping the index.
    async fn clear(&self) -> Result<()> {
        let pattern = format!("{}:*", escape_glob(&self.name));
        let keys: Vec<String> = self.connection.scan(pattern).try_collect().await?;
        for batch in keys.chunks(DELETE_BATCH) {
            let mut command = redis::cmd("DEL");
            command.arg(batch);
            self.connection.run::<()>(&command).await?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::caches::InMemoryCache;
    use langchain_core::language_models::{params_llm_string, python_float};
    use langchain_core::{Cached, ChatModel, ChatRequest, Message};

    use super::*;

    /// A model with the `llm_string` of a Python chat model.
    struct Python;

    #[async_trait]
    impl ChatModel for Python {
        fn provider(&self) -> &str {
            "fake"
        }

        fn model_name(&self) -> &str {
            "m"
        }

        fn llm_string(&self, call: &ChatRequest, _settings: &ChatRequest) -> Option<String> {
            let params = [("_type".to_owned(), "chat-ollama".into())].into_iter().collect();
            let mut kwargs = serde_json::Map::new();
            if let Some(temperature) = call.temperature {
                kwargs.insert("temperature".into(), python_float(temperature));
            }
            Some(params_llm_string(params, kwargs, &call.stop))
        }

        async fn generate(&self, _request: &ChatRequest) -> Result<AiMessage> {
            Ok(AiMessage::new("hello"))
        }
    }

    const LLM: &str = "[('_type', 'chat-ollama'), ('stop', None), ('temperature', 0.5)]";
    const PROMPT: &str = concat!(
        r#"[{"lc": 1, "type": "constructor", "id": ["langchain", "schema", "messages", "#,
        r#""HumanMessage"], "kwargs": {"content": "hi", "type": "human"}}]"#
    );

    #[test]
    fn entries_of_a_cached_model_are_python_s() {
        let model = Cached::new(Python, Arc::new(InMemoryCache::default()));
        let request = ChatRequest::new(vec![Message::human("hi")]).with_temperature(0.5);
        let key = model.key(&request);
        let reply = AiMessage::new("hello");
        let fields = entry_fields(cache_prompt_of(&key).unwrap(), key.model(), &reply);
        let hash = hash_llm_string(LLM);
        assert_eq!(
            fields,
            [
                ("entry_id", entry_id(PROMPT, &hash)),
                ("prompt", PROMPT.to_owned()),
                ("response", dumps_generations(&reply)),
                ("metadata", format!(r#"{{"llm_string": "{LLM}"}}"#)),
                ("llm_string_hash", hash),
            ]
        );
    }

    #[test]
    fn missing_index_errors_are_recognized() {
        assert!(is_missing_index("\"Unknown\": index name"));
        assert!(is_missing_index("Unknown Index name"));
        assert!(is_missing_index("no such index"));
        assert!(!is_missing_index("WRONGTYPE Operation"));
    }

    #[test]
    fn names_hashes_and_ids_are_python_s() {
        assert_eq!(cache_name(Some("llmcache"), Some("llmcache")), "llmcache");
        assert_eq!(cache_name(Some("mine"), Some("llmcache")), "mine");
        assert_eq!(cache_name(Some("llmcache"), Some("tenant")), "tenant");
        assert_eq!(cache_name(Some("mine"), Some("tenant")), "mine:tenant");
        assert_eq!(cache_name(Some("tenant"), Some("tenant")), "tenant");
        // hashlib.md5(b"m").hexdigest()
        assert_eq!(hash_llm_string("m"), "6f8f57715090da2632453988d9a1501b");
        // hashlib.sha256(b"pllm_string_hashh").hexdigest()
        assert_eq!(entry_id("p", "h").len(), 64);
        assert_eq!(
            RedisSemanticCache::lookup_query("m"),
            "(@llm_string_hash:{6f8f57715090da2632453988d9a1501b})=>[KNN 1 @prompt_vector \
             $vector AS vector_distance]"
        );
    }
}
