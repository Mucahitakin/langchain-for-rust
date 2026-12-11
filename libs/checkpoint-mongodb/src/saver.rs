//! Checkpoints in MongoDB. Python `langgraph.checkpoint.mongodb.MongoDBSaver`.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use futures::TryStreamExt;
use langchain_core::{Error, Result, SecretString};
use langgraph_checkpoint::checkpoint::legacy;
use langgraph_checkpoint::checkpoint::maintenance::{self, Stored};
use langgraph_checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, JsonPlusSerializer, ListOptions, PendingWrite, PruneStrategy, Serializer,
    TASKS, write_index,
};
use mongodb::bson::spec::BinarySubtype;
use mongodb::bson::{Binary, Bson, DateTime, Document, doc};
use mongodb::options::IndexOptions;
use mongodb::{Client, Collection, IndexModel};
use serde_json::{Map, Value};

use crate::{convert, corrupt, open};

/// Python's default database, `checkpointing_db`.
pub const DEFAULT_DB_NAME: &str = "checkpointing_db";
/// Python's default checkpoint collection, `checkpoints`.
pub const DEFAULT_CHECKPOINT_COLLECTION: &str = "checkpoints";
/// Python's default writes collection, `checkpoint_writes`.
pub const DEFAULT_WRITES_COLLECTION: &str = "checkpoint_writes";

/// Version of every channel of a converted old checkpoint: the first one
/// [`next_version`](langgraph_checkpoint::next_version) gives, with a fixed
/// fraction.
const LEGACY_VERSION: &str = "00000000000000000000000000000001.0000000000000000";

/// Checkpoints whose writes are read with one query.
const WRITES_BATCH: usize = 500;

/// Where and how long checkpoints are kept. Python's `MongoDBSaver`
/// arguments `db_name`, `checkpoint_collection_name`,
/// `writes_collection_name` and `ttl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MongoDBSaverOptions {
    /// Database. Default `checkpointing_db`.
    pub db_name: String,
    /// Collection of checkpoints. Default `checkpoints`.
    pub checkpoint_collection_name: String,
    /// Collection of pending writes. Default `checkpoint_writes`.
    pub writes_collection_name: String,
    /// Delete documents this long after they were written, through a TTL
    /// index on `created_at` (MongoDB removes them within about a minute of
    /// expiry). Python `ttl`, in seconds; `None` keeps them.
    pub ttl: Option<Duration>,
}

impl Default for MongoDBSaverOptions {
    fn default() -> Self {
        Self {
            db_name: DEFAULT_DB_NAME.into(),
            checkpoint_collection_name: DEFAULT_CHECKPOINT_COLLECTION.into(),
            writes_collection_name: DEFAULT_WRITES_COLLECTION.into(),
            ttl: None,
        }
    }
}

impl MongoDBSaverOptions {
    /// Uses this database.
    #[must_use]
    pub fn with_db_name(mut self, name: impl Into<String>) -> Self {
        self.db_name = name.into();
        self
    }

    /// Expires documents this long after they were written.
    #[must_use]
    pub fn with_ttl(mut self, ttl: Duration) -> Self {
        self.ttl = Some(ttl);
        self
    }
}

/// Stores checkpoints in MongoDB with the documents of Python's
/// `MongoDBSaver`, so that Python and Rust can share a database. Cloning
/// shares the client.
///
/// A checkpoint is a document of the checkpoint collection with
/// `thread_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`,
/// `type` and `checkpoint` (the checkpoint, channel values included, through
/// [`Serializer::dumps_typed`]), `metadata` (a document with each metadata
/// value stored as `[type, bytes]`, nested objects as documents, so that
/// [`ListOptions::filter`] becomes a query on `metadata.<key>`) and, with a
/// TTL, `created_at`. A pending write is a document of the writes collection
/// with `thread_id`, `checkpoint_ns`, `checkpoint_id`, `task_id`,
/// `task_path`, `idx`, `channel`, `type`, `value` and, with a TTL,
/// `created_at`. Both collections have Python's unique indexes.
///
/// Checkpoints are ordered by identifier, newest first, as in Python.
/// Checkpoints written by earlier versions of this crate are converted when
/// read; see the crate documentation.
#[derive(Clone)]
pub struct MongoDBSaver {
    checkpoints: Collection<Document>,
    writes: Collection<Document>,
    ttl: Option<Duration>,
    serde: Arc<dyn Serializer>,
    secrets: Vec<SecretString>,
}

impl fmt::Debug for MongoDBSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MongoDBSaver")
            .field("checkpoints", &self.checkpoints.namespace())
            .field("writes", &self.writes.namespace())
            .field("ttl", &self.ttl)
            .finish_non_exhaustive()
    }
}

impl MongoDBSaver {
    /// Connects with default options and creates the indexes. Python
    /// `MongoDBSaver.from_conn_string`.
    pub async fn connect(uri: &SecretString) -> Result<Self> {
        Self::connect_with(uri, MongoDBSaverOptions::default()).await
    }

    /// Connects with these options and creates the indexes.
    pub async fn connect_with(uri: &SecretString, options: MongoDBSaverOptions) -> Result<Self> {
        let (client, secrets) = open(uri).await?;
        let mut saver = Self::new(&client, options);
        saver.secrets = secrets;
        saver.setup().await?;
        Ok(saver)
    }

    /// Uses a client you configured yourself. Call [`MongoDBSaver::setup`]
    /// before first use.
    pub fn new(client: &Client, options: MongoDBSaverOptions) -> Self {
        let database = client.database(&options.db_name);
        Self {
            checkpoints: database.collection(&options.checkpoint_collection_name),
            writes: database.collection(&options.writes_collection_name),
            ttl: options.ttl,
            serde: Arc::new(JsonPlusSerializer),
            secrets: Vec::new(),
        }
    }

    /// Serializes with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.serde = serde;
        self
    }

    /// Creates the indexes, as Python's constructor does. Idempotent.
    pub async fn setup(&self) -> Result<()> {
        let unique = |keys: Document| {
            IndexModel::builder()
                .keys(keys)
                .options(IndexOptions::builder().unique(true).build())
                .build()
        };
        let checkpoint_keys = doc! {"thread_id": 1, "checkpoint_ns": 1, "checkpoint_id": -1};
        let write_keys = doc! {
            "thread_id": 1, "checkpoint_ns": 1, "checkpoint_id": -1, "task_id": 1, "idx": 1,
        };
        let mut models =
            vec![(&self.checkpoints, unique(checkpoint_keys)), (&self.writes, unique(write_keys))];
        if let Some(ttl) = self.ttl {
            for collection in [&self.checkpoints, &self.writes] {
                let expiring = IndexModel::builder()
                    .keys(doc! {"created_at": 1})
                    .options(IndexOptions::builder().expire_after(ttl).build())
                    .build();
                models.push((collection, expiring));
            }
        }
        for (collection, model) in models {
            collection.create_index(model).await.map_err(|e| self.error(e))?;
        }
        Ok(())
    }

    /// The checkpoint collection.
    pub fn checkpoint_collection(&self) -> &Collection<Document> {
        &self.checkpoints
    }

    /// The writes collection.
    pub fn writes_collection(&self) -> &Collection<Document> {
        &self.writes
    }

    fn error(&self, error: mongodb::error::Error) -> Error {
        convert(error, &self.secrets)
    }

    fn dump(&self, value: &Value) -> Result<Bson> {
        let (kind, bytes) = self.serde.dumps_typed(value)?;
        Ok(Bson::Array(vec![Bson::String(kind), binary(bytes)]))
    }

    /// Metadata as Python's `dumps_metadata` stores it: objects become
    /// documents, every other value `[type, bytes]`.
    fn dump_metadata(&self, map: &Map<String, Value>) -> Result<Document> {
        let mut document = Document::new();
        for (key, value) in map {
            check_key(key)?;
            let stored = match value {
                Value::Object(inner) => Bson::Document(self.dump_metadata(inner)?),
                other => self.dump(other)?,
            };
            document.insert(key.clone(), stored);
        }
        Ok(document)
    }

    /// Python's `loads_metadata`.
    fn load_metadata(&self, document: &Document) -> Result<Map<String, Value>> {
        let mut map = Map::new();
        for (key, value) in document {
            let loaded = match value {
                Bson::Document(inner) => Value::Object(self.load_metadata(inner)?),
                Bson::Array(pair) => match pair.as_slice() {
                    [Bson::String(kind), Bson::Binary(data)] => {
                        self.serde.loads_typed(kind, &data.bytes)?
                    }
                    _ => return Err(corrupt("metadata")),
                },
                _ => return Err(corrupt("metadata")),
            };
            map.insert(key.clone(), loaded);
        }
        Ok(map)
    }

    fn load_value(&self, document: &Document, field: &str) -> Result<Value> {
        let kind = document.get_str("type").map_err(|_| corrupt(field))?;
        let bytes = document.get_binary_generic(field).map_err(|_| corrupt(field))?;
        self.serde.loads_typed(kind, bytes)
    }

    /// Checkpoint documents matching `filter`, newest first. `check` is the
    /// metadata filter still to apply to checkpoints in the old format,
    /// which have no stored metadata to query.
    async fn find(
        &self,
        filter: Document,
        limit: Option<usize>,
        check: Option<&Map<String, Value>>,
    ) -> Result<Vec<CheckpointTuple>> {
        let mut find = self.checkpoints.find(filter).sort(doc! {"checkpoint_id": -1});
        if let (Some(limit), None) = (limit, check) {
            find = find.limit(i64::try_from(limit).unwrap_or(i64::MAX));
        }
        let mut cursor = find.await.map_err(|e| self.error(e))?;
        let mut found = Vec::new();
        while limit.is_none_or(|limit| found.len() < limit) {
            let Some(document) = cursor.try_next().await.map_err(|e| self.error(e))? else {
                break;
            };
            let read = self.read_checkpoint(&document)?;
            if let (Read::Legacy { .. }, Some(check)) = (&read, check) {
                let metadata = self.read_legacy_metadata(&read)?;
                if !metadata.matches(check) {
                    continue;
                }
            }
            found.push((document, read));
        }
        let mut tuples = Vec::with_capacity(found.len());
        let mut found = found.into_iter().peekable();
        while found.peek().is_some() {
            let chunk: Vec<(Document, Read)> = found.by_ref().take(WRITES_BATCH).collect();
            let mut writes = self.writes_of(chunk.iter().map(|(d, _)| d)).await?;
            for (document, read) in chunk {
                let key = location(&document)?;
                let stored = writes.remove(&key).unwrap_or_default();
                tuples.push(self.tuple(key, &document, read, stored)?);
            }
        }
        Ok(tuples)
    }

    fn read_checkpoint(&self, document: &Document) -> Result<Read> {
        let value = self.load_value(document, "checkpoint")?;
        if legacy::is_legacy(&value) {
            return Ok(Read::Legacy { old: value });
        }
        let checkpoint = serde_json::from_value(value)
            .map_err(|e| Error::Parse(format!("stored checkpoint is not readable: {e}")))?;
        let metadata = match document.get_document("metadata") {
            Ok(stored) => serde_json::from_value(Value::Object(self.load_metadata(stored)?))
                .map_err(|e| Error::Parse(format!("stored metadata is not readable: {e}")))?,
            Err(_) => CheckpointMetadata::default(),
        };
        Ok(Read::Current(Box::new((checkpoint, metadata))))
    }

    fn read_legacy_metadata(&self, read: &Read) -> Result<CheckpointMetadata> {
        match read {
            Read::Legacy { old } => {
                // The namespace changes task identifiers, not metadata.
                Ok(legacy::upgrade(old, &BTreeMap::new(), "")?.metadata)
            }
            Read::Current(current) => Ok(current.1.clone()),
        }
    }

    /// The write documents of these checkpoints, by checkpoint.
    async fn writes_of(
        &self,
        documents: impl Iterator<Item = &Document>,
    ) -> Result<BTreeMap<Location, Vec<Document>>> {
        let mut keys = Vec::new();
        for document in documents {
            let (thread_id, ns, id) = location(document)?;
            keys.push(doc! {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": id});
        }
        let mut grouped: BTreeMap<Location, Vec<Document>> = BTreeMap::new();
        if keys.is_empty() {
            return Ok(grouped);
        }
        let filter = if keys.len() == 1 {
            keys.remove(0)
        } else {
            doc! {"$or": keys}
        };
        let writes: Vec<Document> = self
            .writes
            .find(filter)
            .await
            .map_err(|e| self.error(e))?
            .try_collect()
            .await
            .map_err(|e| self.error(e))?;
        for write in writes {
            grouped.entry(location(&write)?).or_default().push(write);
        }
        Ok(grouped)
    }

    fn tuple(
        &self,
        (thread_id, ns, id): Location,
        document: &Document,
        read: Read,
        writes: Vec<Document>,
    ) -> Result<CheckpointTuple> {
        // (task_id, idx) to (task_path, channel, value).
        let mut pending: BTreeMap<(String, i64), (String, String, Value)> = BTreeMap::new();
        let mut old_progress = BTreeMap::new();
        let mut current = Vec::new();
        for write in &writes {
            let task_id = write.get_str("task_id").map_err(|_| corrupt("write"))?.to_owned();
            if write.get("channel").is_none() {
                // Written by an earlier version: the progress of a task.
                old_progress.insert(task_id, self.load_value(write, "value")?);
                continue;
            }
            let idx = match write.get("idx") {
                Some(Bson::Int32(i)) => i64::from(*i),
                Some(Bson::Int64(i)) => *i,
                _ => return Err(corrupt("write")),
            };
            let channel = write.get_str("channel").map_err(|_| corrupt("write"))?.to_owned();
            let path = write.get_str("task_path").unwrap_or("").to_owned();
            current.push(((task_id, idx), (path, channel, self.load_value(write, "value")?)));
        }
        let parent = document.get_str("parent_checkpoint_id").ok().map(str::to_owned);
        let (checkpoint, metadata, parent) = match read {
            Read::Current(current) => {
                let (checkpoint, metadata) = *current;
                (checkpoint, metadata, parent)
            }
            Read::Legacy { old } => {
                let up = legacy::upgrade(&old, &old_progress, &ns)?;
                for write in up.writes {
                    pending.insert(
                        (write.task_id, write.idx),
                        (write.task_path, write.channel, write.value),
                    );
                }
                let mut checkpoint = up.checkpoint;
                // The conversion draws versions at random; reading the same
                // checkpoint twice must give the same versions.
                for version in checkpoint.channel_versions.values_mut() {
                    *version = LEGACY_VERSION.to_owned();
                }
                (checkpoint, up.metadata, parent.or(up.parent_id))
            }
        };
        // Like the saver would have stored them: special writes replace,
        // others keep the first value.
        for (key, write) in current {
            if key.1 < 0 {
                pending.insert(key, write);
            } else {
                pending.entry(key).or_insert(write);
            }
        }
        let mut pending: Vec<_> = pending.into_iter().collect();
        pending
            .sort_by(|((ta, ia), (pa, ..)), ((tb, ib), (pb, ..))| (pa, ta, ia).cmp(&(pb, tb, ib)));
        let pending_writes: Vec<PendingWrite> = pending
            .into_iter()
            .map(|((task_id, _), (_, channel, value))| (task_id, channel, value))
            .collect();
        let config = |id: String| CheckpointConfig {
            thread_id: thread_id.clone(),
            checkpoint_ns: Some(ns.clone()),
            checkpoint_id: Some(id),
        };
        Ok(CheckpointTuple {
            config: config(id),
            checkpoint,
            metadata,
            parent_config: parent.map(config),
            pending_writes,
        })
    }
}

/// A checkpoint document read.
enum Read {
    Current(Box<(Checkpoint, CheckpointMetadata)>),
    /// Written by an earlier version of this crate.
    Legacy {
        old: Value,
    },
}

/// Thread, namespace and checkpoint of a document.
type Location = (String, String, String);

fn location(document: &Document) -> Result<Location> {
    let text = |field: &str| {
        document.get_str(field).map(str::to_owned).map_err(|_| corrupt("checkpoint location"))
    };
    Ok((text("thread_id")?, text("checkpoint_ns")?, text("checkpoint_id")?))
}

fn binary(bytes: Vec<u8>) -> Bson {
    Bson::Binary(Binary { subtype: BinarySubtype::Generic, bytes })
}

/// Python refuses filter keys starting with `$`; stored keys must not be
/// operators either.
fn check_key(key: &str) -> Result<()> {
    if key.starts_with('$') || key.contains('\0') || key.is_empty() {
        return Err(Error::InvalidInput(format!(
            "the metadata key {:?} cannot be used in MongoDB",
            key.chars().take(64).collect::<String>()
        )));
    }
    Ok(())
}

#[async_trait]
impl CheckpointSaver for MongoDBSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let mut filter = doc! {"thread_id": &config.thread_id, "checkpoint_ns": config.ns()};
        if let Some(id) = &config.checkpoint_id {
            filter.insert("checkpoint_id", id);
        }
        Ok(self.find(filter, Some(1), None).await?.pop())
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        if options.is_empty_page() {
            return Ok(Vec::new());
        }
        let mut filter = Document::new();
        let mut id = Document::new();
        if let Some(config) = config {
            filter.insert("thread_id", &config.thread_id);
            if let Some(ns) = &config.checkpoint_ns {
                filter.insert("checkpoint_ns", ns);
            }
            if let Some(wanted) = &config.checkpoint_id {
                id.insert("$eq", wanted);
            }
        }
        if let Some(before) = options.before.as_ref().and_then(|b| b.checkpoint_id.as_ref()) {
            id.insert("$lt", before);
        }
        if !id.is_empty() {
            filter.insert("checkpoint_id", id);
        }
        let check = options.filter.as_ref().filter(|f| !f.is_empty());
        if let Some(wanted) = check {
            // Python: `metadata.<key>` equals the stored form of the value.
            let mut current = Document::new();
            for (key, value) in self.dump_metadata(wanted)? {
                current.insert(format!("metadata.{key}"), value);
            }
            // Old checkpoints have no stored metadata; they are checked after
            // conversion.
            filter.insert("$or", vec![current, doc! {"metadata": {"$exists": false}}]);
        }
        self.find(filter, options.limit, check).await
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        _new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let ns = config.ns();
        let value = serde_json::to_value(checkpoint)
            .map_err(|e| Error::Parse(format!("cannot serialize checkpoint: {e}")))?;
        let (kind, bytes) = self.serde.dumps_typed(&value)?;
        let Value::Object(meta) = metadata.to_value() else {
            return Err(Error::Parse("metadata is not an object".into()));
        };
        let mut fields = doc! {
            "parent_checkpoint_id": config.checkpoint_id.as_deref().map_or(Bson::Null, Bson::from),
            "type": kind,
            "checkpoint": binary(bytes),
            "metadata": self.dump_metadata(&meta)?,
        };
        if self.ttl.is_some() {
            fields.insert("created_at", DateTime::now());
        }
        let filter = doc! {
            "thread_id": &config.thread_id, "checkpoint_ns": ns, "checkpoint_id": &checkpoint.id,
        };
        self.checkpoints
            .update_one(filter, doc! {"$set": fields})
            .upsert(true)
            .await
            .map_err(|e| self.error(e))?;
        Ok(CheckpointConfig {
            thread_id: config.thread_id.clone(),
            checkpoint_ns: Some(ns.to_owned()),
            checkpoint_id: Some(checkpoint.id.clone()),
        })
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        if writes.is_empty() {
            return Ok(());
        }
        let checkpoint_id = config.checkpoint_id.as_deref().ok_or_else(|| {
            Error::InvalidInput("put_writes needs the config of a checkpoint".into())
        })?;
        let now = DateTime::now();
        let mut updates = Vec::with_capacity(writes.len());
        for (i, (channel, value)) in writes.iter().enumerate() {
            let idx = write_index(channel, i);
            let (kind, bytes) = self.serde.dumps_typed(value)?;
            let mut fields = doc! {"channel": channel, "type": kind, "value": binary(bytes)};
            if self.ttl.is_some() {
                fields.insert("created_at", now);
            }
            // Special writes replace earlier ones; others keep the first.
            let operator = if idx < 0 { "$set" } else { "$setOnInsert" };
            updates.push(doc! {
                "q": {
                    "thread_id": &config.thread_id,
                    "checkpoint_ns": config.ns(),
                    "checkpoint_id": checkpoint_id,
                    "task_id": task_id,
                    "task_path": task_path,
                    "idx": idx,
                },
                "u": {operator: fields},
                "upsert": true,
            });
        }
        // One round trip, like Python's `bulk_write`; the driver's own bulk
        // write needs MongoDB 8.
        let reply = self
            .writes
            .client()
            .database(&self.writes.namespace().db)
            .run_command(doc! {
                "update": self.writes.name(),
                "updates": updates,
                "ordered": true,
            })
            .await
            .map_err(|e| self.error(e))?;
        for field in ["writeErrors", "writeConcernError"] {
            if let Some(problem) = reply.get(field) {
                return Err(Error::Transport {
                    message: format!("mongodb: storing writes failed: {problem}"),
                    retryable: false,
                });
            }
        }
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        for collection in [&self.checkpoints, &self.writes] {
            collection
                .delete_many(doc! {"thread_id": thread_id})
                .await
                .map_err(|e| self.error(e))?;
        }
        Ok(())
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        for run in run_ids {
            let filter = Map::from_iter([("run_id".to_owned(), Value::String(run.clone()))]);
            let options = ListOptions { filter: Some(filter), ..ListOptions::default() };
            for tuple in self.list(None, &options).await? {
                self.delete_checkpoint(&tuple.config).await?;
            }
        }
        Ok(())
    }

    /// Copies every checkpoint and write of a thread, in all namespaces, to
    /// another thread, replacing documents the target has with the same
    /// keys. A source without checkpoints copies nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        check_key(target_thread_id)?;
        let keys: [(&Collection<Document>, &[&str]); 2] = [
            (&self.checkpoints, &["checkpoint_ns", "checkpoint_id"]),
            (&self.writes, &["checkpoint_ns", "checkpoint_id", "task_id", "idx"]),
        ];
        for (collection, key) in keys {
            let mut cursor = collection
                .find(doc! {"thread_id": source_thread_id})
                .await
                .map_err(|e| self.error(e))?;
            while let Some(mut document) = cursor.try_next().await.map_err(|e| self.error(e))? {
                document.remove("_id");
                document.insert("thread_id", target_thread_id);
                let mut filter = doc! {"thread_id": target_thread_id};
                for field in key {
                    if let Some(value) = document.get(*field) {
                        filter.insert(*field, value.clone());
                    }
                }
                collection
                    .replace_one(filter, document)
                    .upsert(true)
                    .await
                    .map_err(|e| self.error(e))?;
            }
        }
        Ok(())
    }

    /// Python `PostgresSaver.prune`'s strategies: [`PruneStrategy::Delete`]
    /// deletes the threads; [`PruneStrategy::KeepLatest`] keeps the latest
    /// checkpoint of each namespace (see [`maintenance::keep_latest`]) with
    /// its writes, unsets the parent of a kept checkpoint whose parent goes,
    /// and refuses, pruning nothing, if a thread uses a `DeltaChannel`.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if thread_ids.is_empty() {
            return Ok(());
        }
        if strategy == PruneStrategy::Delete {
            for collection in [&self.checkpoints, &self.writes] {
                collection
                    .delete_many(doc! {"thread_id": {"$in": thread_ids}})
                    .await
                    .map_err(|e| self.error(e))?;
            }
            return Ok(());
        }
        let mut delta = Vec::new();
        let mut plans = Vec::new();
        for thread in thread_ids {
            let config = CheckpointConfig {
                thread_id: thread.clone(),
                checkpoint_ns: None,
                checkpoint_id: None,
            };
            let tuples = self.list(Some(&config), &ListOptions::default()).await?;
            let mut stored = Vec::with_capacity(tuples.len());
            let mut sends = std::collections::BTreeSet::new();
            for tuple in &tuples {
                let ns = tuple.config.ns().to_owned();
                if maintenance::uses_delta(&tuple.checkpoint, &tuple.metadata) {
                    delta.push(thread.clone());
                }
                if tuple.pending_writes.iter().any(|(_, channel, _)| channel == TASKS) {
                    sends.insert((ns.clone(), tuple.checkpoint.id.clone()));
                }
                let parent = tuple.parent_config.as_ref().and_then(|p| p.checkpoint_id.as_deref());
                stored.push(Stored::of(&ns, &tuple.checkpoint, &tuple.metadata, parent));
            }
            let plan = maintenance::keep_latest(&stored, |ns, id| {
                sends.contains(&(ns.to_owned(), id.to_owned()))
            });
            plans.push((thread.clone(), stored, plan));
        }
        maintenance::refuse_delta(delta)?;
        for (thread, stored, plan) in plans {
            for ns in &plan.calls {
                for collection in [&self.checkpoints, &self.writes] {
                    collection
                        .delete_many(doc! {"thread_id": &thread, "checkpoint_ns": ns})
                        .await
                        .map_err(|e| self.error(e))?;
                }
            }
            for checkpoint in &stored {
                if plan.calls.contains(&checkpoint.ns) || plan.keeps(&checkpoint.ns, &checkpoint.id)
                {
                    continue;
                }
                let config = CheckpointConfig {
                    thread_id: thread.clone(),
                    checkpoint_ns: Some(checkpoint.ns.clone()),
                    checkpoint_id: Some(checkpoint.id.clone()),
                };
                self.delete_checkpoint(&config).await?;
            }
            // Python `PRUNE_PARENTS_SQL`.
            for checkpoint in &stored {
                let Some(parent) = &checkpoint.parent else { continue };
                if plan.keeps(&checkpoint.ns, &checkpoint.id) && !plan.keeps(&checkpoint.ns, parent)
                {
                    self.checkpoints
                        .update_one(
                            doc! {
                                "thread_id": &thread,
                                "checkpoint_ns": &checkpoint.ns,
                                "checkpoint_id": &checkpoint.id,
                            },
                            doc! {"$set": {"parent_checkpoint_id": Bson::Null}},
                        )
                        .await
                        .map_err(|e| self.error(e))?;
                }
            }
        }
        Ok(())
    }
}

impl MongoDBSaver {
    /// Deletes one checkpoint with its writes.
    async fn delete_checkpoint(&self, config: &CheckpointConfig) -> Result<()> {
        let filter = doc! {
            "thread_id": &config.thread_id,
            "checkpoint_ns": config.ns(),
            "checkpoint_id": config.checkpoint_id.as_deref().unwrap_or_default(),
        };
        for collection in [&self.checkpoints, &self.writes] {
            collection.delete_many(filter.clone()).await.map_err(|e| self.error(e))?;
        }
        Ok(())
    }
}
