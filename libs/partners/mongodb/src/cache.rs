//! Model reply caches in MongoDB, langchain-mongodb's `MongoDBCache` and
//! `MongoDBAtlasSemanticCache`.
//!
//! Entries are what Python writes: `prompt`, `llm` and `return_val` for
//! the exact cache; `text` (the prompt), `embedding`, `llm_string` and
//! `return_val` for the semantic one. The prompt is the request's messages
//! as LangChain Python's chat models give a cache (`dumps` of the messages
//! without ids, [`cache_prompt`](langchain_core::messages::cache_prompt)); `return_val` is
//! `json.dumps([dumps(ChatGeneration)])` ([`dumps_generations`]), and
//! Python's entries (and legacy `Generation` dicts) are read back.
//!
//! The model string is [`CacheKey::model`] unless set with
//! `with_llm_string`. With `langchain_core::Cached` that is the model's
//! [`llm_string`](langchain_core::ChatModel::llm_string), the text of
//! Python's `model._get_llm_string()`, so a Python process with the same
//! model shares the entries. Models without a Python class, and
//! configurations whose string cannot be built here, are named by provider
//! and model instead; to share their entries, pass Python's string with
//! `with_llm_string`.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::caches::{CacheKey, ChatCache};
use langchain_core::messages::{AiMessage, cache_prompt_of, dumps_generations, loads_generations};
use langchain_core::{Embeddings, Error, Result, SecretString};
use mongodb::bson::{Bson, Document as BsonDocument, doc};
use mongodb::{Client, Collection, IndexModel, SearchIndexModel, SearchIndexType};

use crate::connect::connect;
use crate::store::convert_error;

/// Gives the `llm_string` of a cache key; see the module documentation.
pub type LlmString = Arc<dyn Fn(&CacheKey) -> String + Send + Sync>;

fn llm_string(custom: Option<&LlmString>, key: &CacheKey) -> String {
    custom.map_or_else(|| key.model().to_owned(), |f| f(key))
}

/// The reply in a `return_val`; an unreadable entry is a miss, as Python's
/// `_loads_generations` makes it.
fn loads(text: &str) -> Option<AiMessage> {
    loads_generations(text)
}

/// An exact cache of model replies in a MongoDB collection,
/// langchain-mongodb's `MongoDBCache`: one document per prompt and model,
/// with `prompt`, `llm` and `return_val`.
#[derive(Clone)]
pub struct MongoDBCache {
    collection: Collection<BsonDocument>,
    llm_string: Option<LlmString>,
    secrets: Vec<SecretString>,
}

impl fmt::Debug for MongoDBCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBCache")
            .field("collection", &self.collection.name())
            .finish_non_exhaustive()
    }
}

impl MongoDBCache {
    /// Field of the prompt, `PROMPT`.
    pub const PROMPT: &str = "prompt";
    /// Field of the model, `LLM`.
    pub const LLM: &str = "llm";
    /// Field of the reply, `RETURN_VAL`.
    pub const RETURN_VAL: &str = "return_val";

    /// Connects and uses `collection_name` of `database_name` (Python's
    /// defaults are both `default`), creating the collection and its index
    /// on `prompt` and `llm` when the collection does not exist.
    ///
    /// # Errors
    ///
    /// A connection or database error.
    pub async fn connect(
        connection_string: &SecretString,
        collection_name: &str,
        database_name: &str,
    ) -> Result<Self> {
        let (client, secrets) = connect(connection_string).await?;
        let mut cache = Self::with_client(&client, collection_name, database_name).await?;
        cache.secrets = secrets;
        Ok(cache)
    }

    /// Uses a client you configured yourself.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn with_client(
        client: &Client,
        collection_name: &str,
        database_name: &str,
    ) -> Result<Self> {
        let database = client.database(database_name);
        let cache = Self {
            collection: database.collection(collection_name),
            llm_string: None,
            secrets: Vec::new(),
        };
        let names = database
            .list_collection_names()
            .authorized_collections(true)
            .await
            .map_err(|e| cache.error(e))?;
        if !names.iter().any(|n| n == collection_name) {
            database.create_collection(collection_name).await.map_err(|e| cache.error(e))?;
            let index = IndexModel::builder().keys(doc! {Self::PROMPT: 1, Self::LLM: 1}).build();
            cache.collection.create_index(index).await.map_err(|e| cache.error(e))?;
        }
        Ok(cache)
    }

    /// The collection the cache uses.
    pub fn collection(&self) -> &Collection<BsonDocument> {
        &self.collection
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert_error(error, &self.secrets)
    }

    /// Uses this `llm_string` for each key instead of [`CacheKey::model`],
    /// for models that have no
    /// [`llm_string`](langchain_core::ChatModel::llm_string) of their own.
    #[must_use]
    pub fn with_llm_string(mut self, llm_string: LlmString) -> Self {
        self.llm_string = Some(llm_string);
        self
    }

    fn keys(&self, key: &CacheKey) -> Result<BsonDocument> {
        let prompt = cache_prompt_of(key)?;
        Ok(doc! {Self::PROMPT: prompt, Self::LLM: llm_string(self.llm_string.as_ref(), key)})
    }

    /// Deletes the entries that match `filter`, Python's `clear(**kwargs)`.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn clear_matching(&self, filter: BsonDocument) -> Result<()> {
        self.collection.delete_many(filter).await.map_err(|e| self.error(e))?;
        Ok(())
    }
}

#[async_trait]
impl ChatCache for MongoDBCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        let found = self.collection.find_one(self.keys(key)?).await.map_err(|e| self.error(e))?;
        Ok(found
            .as_ref()
            .and_then(|d| d.get_str(Self::RETURN_VAL).ok())
            .filter(|text| !text.is_empty())
            .and_then(loads))
    }

    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()> {
        let update = doc! {"$set": {Self::RETURN_VAL: dumps_generations(reply)}};
        self.collection
            .update_one(self.keys(key)?, update)
            .upsert(true)
            .await
            .map_err(|e| self.error(e))?;
        Ok(())
    }

    async fn clear(&self) -> Result<()> {
        self.clear_matching(BsonDocument::new()).await
    }
}

/// A semantic cache of model replies on Atlas Vector Search,
/// langchain-mongodb's `MongoDBAtlasSemanticCache`: a prompt is embedded
/// and the closest stored prompt of the same model answers, if its score
/// reaches the threshold.
///
/// It needs a vector search index on `embedding` with `llm_string` as a
/// filter path; [`create_vector_search_index`](Self::create_vector_search_index)
/// creates one.
#[derive(Clone)]
pub struct MongoDBAtlasSemanticCache {
    collection: Collection<BsonDocument>,
    embeddings: Arc<dyn Embeddings>,
    index_name: String,
    score_threshold: Option<f64>,
    wait_until_ready: Option<Duration>,
    llm_string: Option<LlmString>,
    secrets: Vec<SecretString>,
}

impl fmt::Debug for MongoDBAtlasSemanticCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBAtlasSemanticCache")
            .field("collection", &self.collection.name())
            .field("index_name", &self.index_name)
            .field("score_threshold", &self.score_threshold)
            .field("wait_until_ready", &self.wait_until_ready)
            .finish_non_exhaustive()
    }
}

impl MongoDBAtlasSemanticCache {
    /// Field of the model, `LLM`.
    pub const LLM: &str = "llm_string";
    /// Field of the reply, `RETURN_VAL`.
    pub const RETURN_VAL: &str = "return_val";
    /// Field of the prompt, the vector store's `text_key`.
    pub const TEXT_KEY: &str = "text";
    /// Field of the embedding, the vector store's `embedding_key`.
    pub const EMBEDDING_KEY: &str = "embedding";

    /// Connects and uses `collection_name` of `database_name` (both
    /// `default` in Python), searching the index `default`.
    ///
    /// # Errors
    ///
    /// A connection error.
    pub async fn connect(
        connection_string: &SecretString,
        embeddings: Arc<dyn Embeddings>,
        collection_name: &str,
        database_name: &str,
    ) -> Result<Self> {
        let (client, secrets) = connect(connection_string).await?;
        let mut cache =
            Self::new(client.database(database_name).collection(collection_name), embeddings);
        cache.secrets = secrets;
        Ok(cache)
    }

    /// Uses a collection from a client you configured yourself.
    pub fn new(collection: Collection<BsonDocument>, embeddings: Arc<dyn Embeddings>) -> Self {
        Self {
            collection,
            embeddings,
            index_name: "default".into(),
            score_threshold: None,
            wait_until_ready: None,
            llm_string: None,
            secrets: Vec::new(),
        }
    }

    /// Uses this `llm_string` for each key instead of [`CacheKey::model`],
    /// for models that have no
    /// [`llm_string`](langchain_core::ChatModel::llm_string) of their own.
    #[must_use]
    pub fn with_llm_string(mut self, llm_string: LlmString) -> Self {
        self.llm_string = Some(llm_string);
        self
    }

    /// Searches the vector search index of this name, `index_name`.
    #[must_use]
    pub fn with_index_name(mut self, index_name: impl Into<String>) -> Self {
        self.index_name = index_name.into();
        self
    }

    /// Answers only with entries scoring at least this, `score_threshold`
    /// (a threshold of 0 is no threshold, as in Python).
    #[must_use]
    pub fn with_score_threshold(mut self, score_threshold: f64) -> Self {
        self.score_threshold = Some(score_threshold);
        self
    }

    /// After an update, waits up to this long until the entry can be looked
    /// up, `wait_until_ready`.
    #[must_use]
    pub fn with_wait_until_ready(mut self, wait: Duration) -> Self {
        self.wait_until_ready = Some(wait);
        self
    }

    /// The collection the cache uses.
    pub fn collection(&self) -> &Collection<BsonDocument> {
        &self.collection
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert_error(error, &self.secrets)
    }

    /// Creates the vector search index the cache searches: `embedding` with
    /// `dimensions` and `similarity` (`cosine`, `euclidean` or
    /// `dotProduct`), and `llm_string` as a filter.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn create_vector_search_index(
        &self,
        dimensions: usize,
        similarity: &str,
    ) -> Result<String> {
        let dimensions = i64::try_from(dimensions)
            .map_err(|_| Error::InvalidInput("too many dimensions".into()))?;
        let definition = doc! {"fields": [
            {"type": "vector", "path": Self::EMBEDDING_KEY, "numDimensions": dimensions,
             "similarity": similarity},
            {"type": "filter", "path": Self::LLM},
        ]};
        let model = SearchIndexModel::builder()
            .definition(definition)
            .name(self.index_name.clone())
            .index_type(SearchIndexType::VectorSearch)
            .build();
        crate::store::ensure_collection(&self.collection).await.map_err(|e| self.error(e))?;
        self.collection.create_search_index(model).await.map_err(|e| self.error(e))
    }

    /// The `$vectorSearch` pipeline of a lookup, as the vector store's
    /// `similarity_search_with_score(prompt, 1, pre_filter, post_filter)`
    /// builds it.
    pub fn lookup_pipeline(&self, vector: &[f32], llm_string: &str) -> Vec<BsonDocument> {
        let vector: Vec<Bson> = vector.iter().map(|x| Bson::Double(f64::from(*x))).collect();
        let mut pipeline = vec![
            doc! {"$vectorSearch": {
                "index": &self.index_name,
                "path": Self::EMBEDDING_KEY,
                "queryVector": vector,
                "numCandidates": 10_i64,
                "limit": 1_i64,
                "filter": {Self::LLM: {"$eq": llm_string}},
            }},
            doc! {"$set": {"score": {"$meta": "vectorSearchScore"}}},
            doc! {"$project": {Self::EMBEDDING_KEY: 0}},
        ];
        if let Some(threshold) = self.score_threshold.filter(|t| *t != 0.0) {
            pipeline.push(doc! {"$match": {"score": {"$gte": threshold}}});
        }
        pipeline
    }

    /// The document of an entry.
    async fn record(&self, key: &CacheKey, reply: &AiMessage) -> Result<BsonDocument> {
        let prompt = cache_prompt_of(key)?;
        let vector = self.embeddings.embed_query(&prompt).await?;
        let vector: Vec<Bson> = vector.iter().map(|x| Bson::Double(f64::from(*x))).collect();
        Ok(doc! {
            Self::TEXT_KEY: prompt,
            Self::EMBEDDING_KEY: vector,
            Self::LLM: llm_string(self.llm_string.as_ref(), key),
            Self::RETURN_VAL: dumps_generations(reply),
        })
    }

    /// Deletes the entries that match `filter`, Python's `clear(**kwargs)`.
    ///
    /// # Errors
    ///
    /// A database error.
    pub async fn clear_matching(&self, filter: BsonDocument) -> Result<()> {
        self.collection.delete_many(filter).await.map_err(|e| self.error(e))?;
        Ok(())
    }
}

#[async_trait]
impl ChatCache for MongoDBAtlasSemanticCache {
    async fn lookup(&self, key: &CacheKey) -> Result<Option<AiMessage>> {
        let prompt = cache_prompt_of(key)?;
        let vector = self.embeddings.embed_query(&prompt).await?;
        let llm = llm_string(self.llm_string.as_ref(), key);
        let pipeline = self.lookup_pipeline(&vector, &llm);
        let mut cursor = self.collection.aggregate(pipeline).await.map_err(|e| self.error(e))?;
        let first = cursor.try_next().await.map_err(|e| self.error(e))?;
        Ok(first.as_ref().and_then(|d| d.get_str(Self::RETURN_VAL).ok()).and_then(loads))
    }

    async fn update(&self, key: &CacheKey, reply: &AiMessage) -> Result<()> {
        let record = self.record(key, reply).await?;
        self.collection.insert_one(record).await.map_err(|e| self.error(e))?;
        let Some(timeout) = self.wait_until_ready.filter(|w| !w.is_zero()) else { return Ok(()) };
        // Python's `_wait_until(is_indexed, ...)`.
        let interval = (timeout / 100).min(Duration::from_millis(100));
        let start = Instant::now();
        loop {
            if self.lookup(key).await?.as_ref() == Some(reply) {
                return Ok(());
            }
            if start.elapsed() > timeout {
                return Err(Error::Timeout(timeout));
            }
            tokio::time::sleep(interval).await;
        }
    }

    async fn clear(&self) -> Result<()> {
        self.clear_matching(BsonDocument::new()).await
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use langchain_core::language_models::{params_llm_string, python_float};
    use langchain_core::testing::HashEmbeddings;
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

    #[tokio::test]
    async fn entries_of_a_cached_model_are_python_s() {
        // Connects only when used.
        let client = Client::with_uri_str("mongodb://127.0.0.1:1").await.unwrap();
        let collection = client.database("d").collection("c");
        let exact =
            MongoDBCache { collection: collection.clone(), llm_string: None, secrets: Vec::new() };
        let model = Cached::new(Python, Arc::new(exact.clone()));
        let request = ChatRequest::new(vec![Message::human("hi")]).with_temperature(0.5);
        let key = model.key(&request);
        assert_eq!(exact.keys(&key).unwrap(), doc! {"prompt": PROMPT, "llm": LLM});

        let semantic = MongoDBAtlasSemanticCache::new(collection, Arc::new(HashEmbeddings::new(2)));
        let reply = AiMessage::new("hello");
        let mut record = semantic.record(&key, &reply).await.unwrap();
        assert!(record.remove("embedding").is_some());
        assert_eq!(
            record,
            doc! {"text": PROMPT, "llm_string": LLM, "return_val": dumps_generations(&reply)}
        );

        // The override still wins.
        let exact = exact.with_llm_string(Arc::new(|_| "mine".into()));
        assert_eq!(exact.keys(&key).unwrap(), doc! {"prompt": PROMPT, "llm": "mine"});
    }
}
