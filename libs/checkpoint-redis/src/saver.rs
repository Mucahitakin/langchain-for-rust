//! Checkpoints in Redis. Python `langgraph.checkpoint.redis.RedisSaver` and
//! `ShallowRedisSaver`.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use langchain_core::utils::python::non_finite_to_null;
use langchain_core::{Error, Result, SecretString};
use langgraph_checkpoint::checkpoint::{legacy, millis_from_iso};
use langgraph_checkpoint::{
    ChannelVersions, Checkpoint, CheckpointConfig, CheckpointMetadata, CheckpointSaver,
    CheckpointTuple, ERROR, INTERRUPT, JsonPlusSerializer, ListOptions, PendingWrite,
    PruneStrategy, RESUME, SCHEDULED, Serializer, TtlConfig, now_ms, write_index,
};
use redis::Script;
use redis::aio::ConnectionManager;
use serde_json::Value;

use crate::connection::Connection;
use crate::{safe, unsafe_id};

/// Lua: [`safe`] and deleting a write registry with its writes.
const LUA_HELPERS: &str = r"
local function safe(id)
  if id == '' then return '__empty__' end
  return (string.gsub(id, '[\\:]', '\\%0'))
end
local function drop_registry(registry)
  for _, write in ipairs(redis.call('ZRANGE', registry, 0, -1)) do redis.call('DEL', write) end
  redis.call('DEL', registry)
end
";

/// Stores a checkpoint and makes it the latest. KEYS: checkpoint, latest
/// pointer, index, namespaces of the thread, write registry of the
/// checkpoint. ARGV: checkpoint identifier, namespace member, TTL in
/// seconds (0: none), then field/value pairs.
const PUT: &str = r"
local writes = 'false'
if redis.call('EXISTS', KEYS[5]) == 1 then writes = 'true' end
redis.call('DEL', KEYS[1])
redis.call('HSET', KEYS[1], 'has_writes', writes, unpack(ARGV, 4))
redis.call('ZADD', KEYS[3], 0, ARGV[1])
redis.call('SET', KEYS[2], KEYS[1])
redis.call('SADD', KEYS[4], ARGV[2])
local ttl = tonumber(ARGV[3])
if ttl > 0 then
  for i = 1, 4 do redis.call('EXPIRE', KEYS[i], ttl) end
end
return 1
";

/// Replaces the only checkpoint of a thread and namespace, and deletes the
/// writes of checkpoints other than the new one and its parent. KEYS:
/// checkpoint, namespaces of the thread, write registry. ARGV: namespace
/// member, TTL in seconds, checkpoint identifier, parent identifier, `1` if
/// there is a parent, then field/value pairs.
const PUT_SHALLOW: &str = r"
local old_registry = redis.call('HGET', KEYS[1], 'write_registry')
local old_id = redis.call('HGET', KEYS[1], 'checkpoint_id')
local kept_registry = nil
if old_registry then
  if old_id == ARGV[3] then kept_registry = old_registry else drop_registry(old_registry) end
end
for _, write in ipairs(redis.call('ZRANGE', KEYS[3], 0, -1)) do
  local id = redis.call('HGET', write, 'checkpoint_id')
  if not id or (id ~= ARGV[3] and not (ARGV[5] == '1' and id == ARGV[4])) then
    redis.call('DEL', write)
    redis.call('ZREM', KEYS[3], write)
  end
end
redis.call('DEL', KEYS[1])
redis.call('HSET', KEYS[1], unpack(ARGV, 6))
if kept_registry then redis.call('HSET', KEYS[1], 'write_registry', kept_registry) end
redis.call('SADD', KEYS[2], ARGV[1])
local ttl = tonumber(ARGV[2])
if ttl > 0 then
  redis.call('EXPIRE', KEYS[1], ttl)
  redis.call('EXPIRE', KEYS[2], ttl)
end
return 1
";

/// Stores writes of a task. KEYS: write registry, checkpoint, namespaces of
/// the thread, index (full saver), then one key per write. ARGV: TTL in
/// seconds, `1` to replace stored writes, `1` for the full saver, namespace
/// member, thread, namespace, checkpoint identifier, task, task path, then
/// index, channel, type and value of each write.
const PUT_WRITES: &str = r"
local ttl = tonumber(ARGV[1])
for i = 5, #KEYS do
  local base = 10 + (i - 5) * 4
  local exists = redis.call('EXISTS', KEYS[i]) == 1
  if ARGV[2] == '1' and exists then
    redis.call('HSET', KEYS[i], 'channel', ARGV[base + 1], 'type', ARGV[base + 2],
      'blob', ARGV[base + 3])
  elseif not exists then
    redis.call('HSET', KEYS[i], 'thread_id', ARGV[5], 'checkpoint_ns', ARGV[6],
      'checkpoint_id', ARGV[7], 'task_id', ARGV[8], 'task_path', ARGV[9],
      'idx', ARGV[base], 'channel', ARGV[base + 1], 'type', ARGV[base + 2],
      'blob', ARGV[base + 3])
  end
  redis.call('ZADD', KEYS[1], i - 5, KEYS[i])
  if ttl > 0 then redis.call('EXPIRE', KEYS[i], ttl) end
end
redis.call('SADD', KEYS[3], ARGV[4])
if ARGV[3] == '1' then
  redis.call('ZADD', KEYS[4], 0, ARGV[7])
  if redis.call('EXISTS', KEYS[2]) == 1 then redis.call('HSET', KEYS[2], 'has_writes', 'true') end
end
if ttl > 0 then
  redis.call('EXPIRE', KEYS[1], ttl)
  redis.call('EXPIRE', KEYS[3], ttl)
  if ARGV[3] == '1' then redis.call('EXPIRE', KEYS[4], ttl) end
end
return 1
";

/// Deletes checkpoints of one namespace with their writes. KEYS: index,
/// legacy history, latest pointer. ARGV: thread and namespace as in keys,
/// the checkpoint kept (empty if none), `1` if one is kept, then the
/// identifiers to delete.
const PRUNE: &str = r"
local base = ARGV[1]
for i = 4, #ARGV do
  local id = safe(ARGV[i])
  drop_registry('write_keys_zset:' .. base .. ':' .. id)
  redis.call('DEL', 'checkpoint:' .. base .. ':' .. id)
  redis.call('ZREM', KEYS[1], ARGV[i])
  redis.call('ZREM', KEYS[2], id)
end
if ARGV[3] == '1' then
  redis.call('SET', KEYS[3], 'checkpoint:' .. base .. ':' .. safe(ARGV[2]), 'KEEPTTL')
else
  redis.call('DEL', KEYS[1], KEYS[2], KEYS[3])
end
return 1
";

/// Deletes the only checkpoint of a thread and namespace of the shallow
/// saver, with its writes. KEYS: checkpoint, write registry, namespaces of
/// the thread. ARGV: namespace member.
const DELETE_SHALLOW: &str = r"
local registry = redis.call('HGET', KEYS[1], 'write_registry')
if registry then drop_registry(registry) end
drop_registry(KEYS[2])
redis.call('DEL', KEYS[1])
redis.call('SREM', KEYS[3], ARGV[1])
return 1
";

/// Deletes every key of a thread, of both savers and of the layout of
/// earlier versions. KEYS: namespaces of the thread. ARGV: the thread as in
/// keys.
const DELETE_THREAD: &str = r"
for _, ns in ipairs(redis.call('SMEMBERS', KEYS[1])) do
  local base = ARGV[1] .. ':' .. ns
  local index = 'checkpoint_index:' .. base
  for _, id in ipairs(redis.call('ZRANGE', index, 0, -1)) do
    drop_registry('write_keys_zset:' .. base .. ':' .. safe(id))
    redis.call('DEL', 'checkpoint:' .. base .. ':' .. safe(id))
  end
  local history = 'checkpoint_history:' .. base
  for _, id in ipairs(redis.call('ZRANGE', history, 0, -1)) do
    drop_registry('write_keys_zset:' .. base .. ':' .. id)
    redis.call('DEL', 'checkpoint:' .. base .. ':' .. id)
  end
  redis.call('DEL', index, history, 'checkpoint_latest:' .. base)
  local shallow = 'checkpoint:' .. base
  if redis.call('TYPE', shallow).ok == 'hash' then
    local registry = redis.call('HGET', shallow, 'write_registry')
    if registry then drop_registry(registry) end
    redis.call('DEL', shallow)
  end
  drop_registry('write_registry:' .. base .. ':shallow')
end
redis.call('DEL', KEYS[1])
return 1
";

/// Checkpoints read per round trip while listing.
const PAGE: usize = 64;

/// A Redis hash with binary values.
type Hash = HashMap<String, Vec<u8>>;

/// Key names; identifiers are passed through [`safe`].
struct Keys {
    thread: String,
    ns: String,
}

impl Keys {
    fn new(thread_id: &str, ns: &str) -> Self {
        Self { thread: safe(thread_id), ns: safe(ns) }
    }

    /// Python `_make_redis_checkpoint_key`.
    fn checkpoint(&self, id: &str) -> String {
        format!("checkpoint:{}:{}:{}", self.thread, self.ns, safe(id))
    }

    /// Python `_make_shallow_redis_checkpoint_key`.
    fn shallow(&self) -> String {
        format!("checkpoint:{}:{}", self.thread, self.ns)
    }

    /// Python `_make_redis_checkpoint_latest_key`.
    fn latest(&self) -> String {
        format!("checkpoint_latest:{}:{}", self.thread, self.ns)
    }

    /// Identifiers of the checkpoints (score 0, ordered as text); stands in
    /// for Python's RediSearch index.
    fn index(&self) -> String {
        format!("checkpoint_index:{}:{}", self.thread, self.ns)
    }

    /// Order of checkpoints written by earlier versions of this crate.
    fn history(&self) -> String {
        format!("checkpoint_history:{}:{}", self.thread, self.ns)
    }

    /// Python `make_write_keys_zset_key`.
    fn registry(&self, id: &str) -> String {
        format!("write_keys_zset:{}:{}:{}", self.thread, self.ns, safe(id))
    }

    /// The registry of Python's `ShallowRedisSaver`.
    fn shallow_registry(&self) -> String {
        format!("write_registry:{}:{}:shallow", self.thread, self.ns)
    }

    /// Python `_make_redis_checkpoint_writes_key`.
    fn write(&self, id: &str, task: &str, idx: i64) -> String {
        format!("checkpoint_write:{}:{}:{}:{}:{idx}", self.thread, self.ns, safe(id), safe(task))
    }
}

fn namespaces_key(thread: &str) -> String {
    format!("checkpoint_namespaces:{}", safe(thread))
}

fn corrupt(error: impl fmt::Display) -> Error {
    Error::Parse(format!("stored checkpoint is not readable: {error}"))
}

fn text(hash: &Hash, field: &str) -> Option<String> {
    hash.get(field).and_then(|bytes| String::from_utf8(bytes.clone()).ok())
}

/// Milliseconds since 1970 encoded in a UUID version 6 or 1, as Python's
/// `checkpoint_id_timestamp` reads them.
fn uuid_millis(id: &str) -> Option<u64> {
    let hex: String = id.chars().filter(|c| *c != '-').collect();
    if hex.len() != 32 || !hex.is_ascii() {
        return None;
    }
    let number = |range: std::ops::Range<usize>| u64::from_str_radix(&hex[range], 16).ok();
    let ticks = match hex.as_bytes()[12] {
        b'6' => (number(0..8)? << 28) | (number(8..12)? << 12) | number(13..16)?,
        b'1' => (number(13..16)? << 48) | (number(8..12)? << 32) | number(0..8)?,
        _ => return None,
    };
    Some(ticks.checked_sub(0x01B2_1DD2_1381_4000)? / 10_000)
}

/// Python's `checkpoint_ts`: the time of the identifier, else of `ts`,
/// else now.
fn checkpoint_ts(checkpoint: &Checkpoint) -> u64 {
    uuid_millis(&checkpoint.id).or_else(|| millis_from_iso(&checkpoint.ts)).unwrap_or_else(now_ms)
}

/// Whether Python's `put_writes` replaces stored writes: every channel is in
/// `WRITES_IDX_MAP`.
fn all_special(writes: &[(String, Value)]) -> bool {
    writes
        .iter()
        .all(|(channel, _)| [ERROR, SCHEDULED, INTERRUPT, RESUME].contains(&channel.as_str()))
}

/// A stored checkpoint document.
enum Document {
    Current {
        checkpoint: Box<Checkpoint>,
        metadata: CheckpointMetadata,
        parent: Option<String>,
    },
    /// Written by an earlier version of this crate.
    Legacy(Value),
}

/// A checkpoint read from Redis, before its writes.
struct Loaded {
    thread_id: String,
    ns: String,
    id: String,
    key: String,
    document: Document,
    /// Write registry of an old shallow checkpoint.
    legacy_registry: Option<String>,
}

impl Loaded {
    fn metadata(&self) -> Result<CheckpointMetadata> {
        match &self.document {
            Document::Current { metadata, .. } => Ok(metadata.clone()),
            Document::Legacy(document) => {
                Ok(legacy::upgrade(document, &BTreeMap::new(), &self.ns)?.metadata)
            }
        }
    }
}

/// A write as stored.
enum RawWrite {
    Current {
        task_id: String,
        task_path: String,
        idx: i64,
        channel: String,
        value: Value,
    },
    /// The progress of a task, written by an earlier version of this crate.
    Progress {
        task_id: String,
        value: Value,
    },
}

/// What to read for one checkpoint.
struct Wanted {
    thread_id: String,
    ns: String,
    /// The identifier it must have, if any.
    id: Option<String>,
    key: String,
}

/// The default serializer: MessagePack with `null` for `NaN` and the
/// infinities, which is what the `orjson` of Python's
/// `JsonPlusRedisSerializer` writes.
struct RedisSerializer;

impl Serializer for RedisSerializer {
    fn dumps_typed(&self, value: &Value) -> Result<(String, Vec<u8>)> {
        JsonPlusSerializer.dumps_typed(&non_finite_to_null(value.clone()))
    }

    fn loads_typed(&self, encoding: &str, data: &[u8]) -> Result<Value> {
        JsonPlusSerializer.loads_typed(encoding, data)
    }
}

/// Both savers: the layout differs only in where checkpoints are kept.
#[derive(Clone)]
struct Core {
    connection: Connection,
    ttl: Option<TtlConfig>,
    serde: Arc<dyn Serializer>,
}

impl Core {
    fn new(connection: Connection) -> Self {
        Self { connection, ttl: None, serde: Arc::new(RedisSerializer) }
    }

    /// TTL in whole seconds, rounded up; 0 for none.
    fn ttl_seconds(&self) -> u64 {
        self.ttl
            .and_then(|ttl| ttl.default_ttl)
            .map_or(0, |ttl| ttl.as_millis().div_ceil(1000).try_into().unwrap_or(u64::MAX).max(1))
    }

    fn refresh_on_read(&self) -> bool {
        self.ttl_seconds() > 0 && self.ttl.is_some_and(|ttl| ttl.refresh_on_read)
    }

    async fn refresh(&self, keys: &[String]) -> Result<()> {
        if !self.refresh_on_read() || keys.is_empty() {
            return Ok(());
        }
        let ttl = self.ttl_seconds();
        let mut pipe = redis::pipe();
        for key in keys {
            pipe.cmd("EXPIRE").arg(key).arg(ttl).ignore();
        }
        self.connection.run_pipe::<()>(&pipe).await
    }

    /// Python's checkpoint document as hash fields. Whatever the serializer,
    /// `NaN` and the infinities are `null` in it, as in Python's RedisJSON
    /// document.
    fn fields(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        parent: Option<&str>,
    ) -> Result<Vec<(&'static str, Vec<u8>)>> {
        let value = non_finite_to_null(serde_json::to_value(checkpoint).map_err(corrupt)?);
        let (encoding, body) = self.serde.dumps_typed(&value)?;
        let meta = serde_json::to_value(metadata).map_err(corrupt)?;
        let meta = non_finite_to_null(meta).to_string().into_bytes();
        let mut fields = vec![
            ("thread_id", config.thread_id.clone().into_bytes()),
            ("run_id", metadata.run_id.clone().unwrap_or_default().into_bytes()),
            ("checkpoint_ns", config.ns().as_bytes().to_vec()),
            ("checkpoint_id", checkpoint.id.clone().into_bytes()),
        ];
        if let Some(parent) = parent {
            fields.push(("parent_checkpoint_id", parent.as_bytes().to_vec()));
        }
        fields.push(("checkpoint_ts", checkpoint_ts(checkpoint).to_string().into_bytes()));
        if let (Some(source), Some(step)) = (metadata.source, metadata.step) {
            fields.push(("source", source.as_str().as_bytes().to_vec()));
            fields.push(("step", step.to_string().into_bytes()));
        }
        fields.push(("type", encoding.into_bytes()));
        fields.push(("checkpoint", body));
        fields.push(("metadata", meta));
        Ok(fields)
    }

    fn decode(&self, wanted: &Wanted, hash: &Hash) -> Result<Option<Loaded>> {
        if hash.is_empty()
            || text(hash, "thread_id").as_deref() != Some(wanted.thread_id.as_str())
            || text(hash, "checkpoint_ns").as_deref() != Some(wanted.ns.as_str())
        {
            return Ok(None);
        }
        let Some(id) = text(hash, "checkpoint_id") else { return Ok(None) };
        if wanted.id.as_ref().is_some_and(|wanted| *wanted != id) {
            return Ok(None);
        }
        let encoding = text(hash, "type").unwrap_or_else(|| "json".into());
        let body = hash.get("checkpoint").ok_or_else(|| corrupt("no checkpoint"))?;
        let value = self.serde.loads_typed(&encoding, body)?;
        let document = if legacy::is_legacy(&value) {
            Document::Legacy(value)
        } else {
            let checkpoint: Box<Checkpoint> = serde_json::from_value(value).map_err(corrupt)?;
            let metadata = match hash.get("metadata") {
                Some(bytes) => serde_json::from_slice(bytes).map_err(corrupt)?,
                None => CheckpointMetadata::default(),
            };
            let parent = text(hash, "parent_checkpoint_id").filter(|p| !p.is_empty());
            Document::Current { checkpoint, metadata, parent }
        };
        Ok(Some(Loaded {
            thread_id: wanted.thread_id.clone(),
            ns: wanted.ns.clone(),
            id,
            key: wanted.key.clone(),
            document,
            legacy_registry: text(hash, "write_registry"),
        }))
    }

    /// Reads checkpoint hashes, skipping those that are gone or are not
    /// what was asked for.
    async fn fetch(&self, wanted: &[Wanted]) -> Result<Vec<Loaded>> {
        if wanted.is_empty() {
            return Ok(Vec::new());
        }
        let mut pipe = redis::pipe();
        for item in wanted {
            pipe.cmd("HGETALL").arg(&item.key);
        }
        let hashes: Vec<Hash> = self.connection.run_pipe(&pipe).await?;
        let mut found = Vec::new();
        for (item, hash) in wanted.iter().zip(hashes) {
            found.extend(self.decode(item, &hash)?);
        }
        Ok(found)
    }

    /// The writes of each checkpoint, read from its registries, and the
    /// keys read.
    async fn writes(
        &self,
        loaded: &[Loaded],
        shallow: bool,
    ) -> Result<(Vec<Vec<RawWrite>>, Vec<String>)> {
        let registries: Vec<Vec<String>> = loaded
            .iter()
            .map(|item| {
                let keys = Keys::new(&item.thread_id, &item.ns);
                let main = if shallow { keys.shallow_registry() } else { keys.registry(&item.id) };
                std::iter::once(main).chain(item.legacy_registry.clone()).collect()
            })
            .collect();
        let mut touched: Vec<String> = registries.iter().flatten().cloned().collect();
        if touched.is_empty() {
            return Ok((Vec::new(), touched));
        }
        let mut pipe = redis::pipe();
        for registry in &touched {
            pipe.cmd("ZRANGE").arg(registry).arg(0).arg(-1);
        }
        let members: Vec<Vec<String>> = self.connection.run_pipe(&pipe).await?;
        let mut members = members.into_iter();
        let per_checkpoint: Vec<Vec<String>> = registries
            .iter()
            .map(|regs| regs.iter().filter_map(|_| members.next()).flatten().collect())
            .collect();
        let all: Vec<&String> = per_checkpoint.iter().flatten().collect();
        let hashes: Vec<Hash> = if all.is_empty() {
            Vec::new()
        } else {
            let mut pipe = redis::pipe();
            for key in &all {
                pipe.cmd("HGETALL").arg(*key);
            }
            self.connection.run_pipe(&pipe).await?
        };
        touched.extend(all.iter().map(|key| (*key).clone()));
        let mut hashes = hashes.into_iter();
        let mut out = Vec::with_capacity(loaded.len());
        for (item, keys) in loaded.iter().zip(&per_checkpoint) {
            let mut writes = Vec::new();
            for hash in hashes.by_ref().take(keys.len()) {
                if text(&hash, "thread_id").as_deref() != Some(item.thread_id.as_str())
                    || text(&hash, "checkpoint_ns").as_deref() != Some(item.ns.as_str())
                    || text(&hash, "checkpoint_id").as_deref() != Some(item.id.as_str())
                {
                    continue;
                }
                let (Some(task_id), Some(blob)) = (text(&hash, "task_id"), hash.get("blob")) else {
                    continue;
                };
                let encoding = text(&hash, "type").unwrap_or_else(|| "json".into());
                match text(&hash, "channel") {
                    Some(channel) => writes.push(RawWrite::Current {
                        task_id,
                        task_path: text(&hash, "task_path").unwrap_or_default(),
                        idx: text(&hash, "idx").and_then(|i| i.parse().ok()).unwrap_or(0),
                        channel,
                        value: self.serde.loads_typed(&encoding, blob)?,
                    }),
                    None => writes.push(RawWrite::Progress {
                        task_id,
                        value: serde_json::from_slice(blob).map_err(corrupt)?,
                    }),
                }
            }
            out.push(writes);
        }
        Ok((out, touched))
    }

    /// Turns checkpoints read from Redis into tuples with their writes.
    /// Returns the keys read too.
    async fn finish(
        &self,
        loaded: Vec<Loaded>,
        shallow: bool,
    ) -> Result<(Vec<CheckpointTuple>, Vec<String>)> {
        let (writes, mut touched) = self.writes(&loaded, shallow).await?;
        let mut tuples = Vec::with_capacity(loaded.len());
        for (item, raw) in loaded.into_iter().zip(writes) {
            touched.push(item.key.clone());
            tuples.push(build(item, raw, shallow)?);
        }
        Ok((tuples, touched))
    }

    /// Every thread that has a checkpoint or writes.
    async fn threads(&self) -> Result<Vec<String>> {
        const PREFIX: &[u8] = b"checkpoint_namespaces:";
        let mut threads: Vec<String> = self
            .connection
            .scan("checkpoint_namespaces:*")
            .await?
            .into_iter()
            .filter_map(|key| {
                let rest = key.strip_prefix(PREFIX)?;
                Some(unsafe_id(std::str::from_utf8(rest).ok()?))
            })
            .collect();
        threads.sort();
        threads.dedup();
        Ok(threads)
    }

    /// The threads and namespaces `config` covers, sorted.
    async fn scopes(&self, config: Option<&CheckpointConfig>) -> Result<Vec<(String, String)>> {
        let threads = match config {
            Some(config) => vec![config.thread_id.clone()],
            None => self.threads().await?,
        };
        if let Some(ns) = config.and_then(|c| c.checkpoint_ns.clone()) {
            return Ok(threads.into_iter().map(|t| (t, ns.clone())).collect());
        }
        if threads.is_empty() {
            return Ok(Vec::new());
        }
        let mut pipe = redis::pipe();
        for thread in &threads {
            pipe.cmd("SMEMBERS").arg(namespaces_key(thread));
        }
        let namespaces: Vec<Vec<String>> = self.connection.run_pipe(&pipe).await?;
        let mut scopes: Vec<(String, String)> = threads
            .into_iter()
            .zip(namespaces)
            .flat_map(|(thread, names)| {
                names.into_iter().map(move |ns| (thread.clone(), unsafe_id(&ns)))
            })
            .collect();
        scopes.sort();
        scopes.dedup();
        Ok(scopes)
    }

    /// Identifiers of the checkpoints of each scope (current and old
    /// layout) older than `before`, newest first.
    async fn ids(
        &self,
        scopes: &[(String, String)],
        before: Option<&str>,
    ) -> Result<Vec<Vec<String>>> {
        if scopes.is_empty() {
            return Ok(Vec::new());
        }
        let mut pipe = redis::pipe();
        for (thread, ns) in scopes {
            let keys = Keys::new(thread, ns);
            let max = before.map_or_else(|| "+".to_owned(), |b| format!("({b}"));
            pipe.cmd("ZREVRANGEBYLEX").arg(keys.index()).arg(max).arg("-");
            pipe.cmd("ZRANGE").arg(keys.history()).arg(0).arg(-1);
        }
        let lists: Vec<Vec<String>> = self.connection.run_pipe(&pipe).await?;
        let mut lists = lists.into_iter();
        let mut out = Vec::with_capacity(scopes.len());
        while let (Some(current), Some(old)) = (lists.next(), lists.next()) {
            let mut ids = current;
            ids.extend(
                old.iter()
                    .map(|id| unsafe_id(id))
                    .filter(|id| before.is_none_or(|b| id.as_str() < b)),
            );
            ids.sort_by(|a, b| b.cmp(a));
            ids.dedup();
            out.push(ids);
        }
        Ok(out)
    }

    /// The task path of each task with writes to checkpoint `id` of
    /// `thread` and `ns`.
    async fn task_paths(
        &self,
        thread: &str,
        ns: &str,
        id: &str,
        shallow: bool,
    ) -> Result<HashMap<String, String>> {
        let keys = Keys::new(thread, ns);
        let wanted = Wanted {
            thread_id: thread.to_owned(),
            ns: ns.to_owned(),
            id: Some(id.to_owned()),
            key: if shallow { keys.shallow() } else { keys.checkpoint(id) },
        };
        let loaded = self.fetch(std::slice::from_ref(&wanted)).await?;
        let (writes, _) = self.writes(&loaded, shallow).await?;
        let mut paths = HashMap::new();
        for write in writes.into_iter().flatten() {
            if let RawWrite::Current { task_id, task_path, .. } = write {
                paths.insert(task_id, task_path);
            }
        }
        Ok(paths)
    }

    /// Puts `tuples`, oldest first, into thread `target` with their writes:
    /// `copy_thread` of both savers.
    async fn copy_tuples(
        &self,
        saver: &dyn CheckpointSaver,
        target: &str,
        tuples: Vec<CheckpointTuple>,
        shallow: bool,
    ) -> Result<()> {
        for tuple in tuples {
            let ns = tuple.config.ns().to_owned();
            let config = CheckpointConfig {
                thread_id: target.to_owned(),
                checkpoint_ns: Some(ns.clone()),
                checkpoint_id: tuple.parent_config.as_ref().and_then(|p| p.checkpoint_id.clone()),
            };
            let saved = saver
                .put(&config, &tuple.checkpoint, &tuple.metadata, &ChannelVersions::new())
                .await?;
            let paths = self
                .task_paths(&tuple.config.thread_id, &ns, &tuple.checkpoint.id, shallow)
                .await?;
            // The writes of each task, in order, put together as Python's
            // `put_writes` put them, so that they keep their indexes.
            let mut tasks: Vec<(String, Vec<(String, Value)>)> = Vec::new();
            for (task, channel, value) in tuple.pending_writes {
                match tasks.iter_mut().find(|(t, _)| *t == task) {
                    Some((_, writes)) => writes.push((channel, value)),
                    None => tasks.push((task, vec![(channel, value)])),
                }
            }
            for (task, writes) in tasks {
                let path = paths.get(&task).cloned().unwrap_or_default();
                self.put_writes(&saved, &writes, &task, &path, shallow).await?;
            }
        }
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        let script = Script::new(&format!("{LUA_HELPERS}{DELETE_THREAD}"));
        let mut invocation = script.key(namespaces_key(thread_id));
        invocation.arg(safe(thread_id));
        self.connection.run_script::<i64>(&invocation).await?;
        Ok(())
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
        shallow: bool,
    ) -> Result<()> {
        let id = config
            .checkpoint_id
            .as_deref()
            .ok_or_else(|| Error::InvalidInput("writes need a checkpoint id".into()))?;
        if writes.is_empty() {
            return Ok(());
        }
        let ns = config.ns();
        let keys = Keys::new(&config.thread_id, ns);
        let script = Script::new(PUT_WRITES);
        let registry = if shallow { keys.shallow_registry() } else { keys.registry(id) };
        let checkpoint = if shallow { keys.shallow() } else { keys.checkpoint(id) };
        let mut invocation = script.key(registry);
        invocation.key(checkpoint).key(namespaces_key(&config.thread_id)).key(keys.index());
        let mut args: Vec<Vec<u8>> = Vec::new();
        for (idx, (channel, value)) in writes.iter().enumerate() {
            let idx = write_index(channel, idx);
            invocation.key(keys.write(id, task_id, idx));
            let (encoding, blob) = self.serde.dumps_typed(value)?;
            args.extend([idx.to_string().into_bytes(), channel.clone().into_bytes()]);
            args.extend([encoding.into_bytes(), blob]);
        }
        invocation
            .arg(self.ttl_seconds())
            .arg(if all_special(writes) { "1" } else { "0" })
            .arg(if shallow { "0" } else { "1" })
            .arg(&keys.ns)
            .arg(&config.thread_id)
            .arg(ns)
            .arg(id)
            .arg(task_id)
            .arg(task_path);
        for arg in args {
            invocation.arg(arg);
        }
        self.connection.run_script::<i64>(&invocation).await?;
        Ok(())
    }
}

/// A tuple from a checkpoint and its writes. Old checkpoints are converted
/// with [`legacy::upgrade`]; writes stored since take precedence over those
/// converted from their old progress.
fn build(item: Loaded, raw: Vec<RawWrite>, shallow: bool) -> Result<CheckpointTuple> {
    let mut progress = BTreeMap::new();
    let mut writes: BTreeMap<(String, i64), (String, String, Value)> = BTreeMap::new();
    for write in raw {
        match write {
            RawWrite::Current { task_id, task_path, idx, channel, value } => {
                writes.insert((task_id, idx), (task_path, channel, value));
            }
            RawWrite::Progress { task_id, value } => {
                progress.insert(task_id, value);
            }
        }
    }
    let (checkpoint, metadata, parent) = match item.document {
        Document::Current { checkpoint, metadata, parent } => (*checkpoint, metadata, parent),
        Document::Legacy(document) => {
            let up = legacy::upgrade(&document, &progress, &item.ns)?;
            for write in up.writes {
                writes.entry((write.task_id, write.idx)).or_insert((
                    write.task_path,
                    write.channel,
                    write.value,
                ));
            }
            (up.checkpoint, up.metadata, up.parent_id)
        }
    };
    let mut ordered: Vec<_> = writes.into_iter().collect();
    ordered
        .sort_by(|((ta, ia), (pa, _, _)), ((tb, ib), (pb, _, _))| (pa, ta, ia).cmp(&(pb, tb, ib)));
    let pending_writes: Vec<PendingWrite> = ordered
        .into_iter()
        .map(|((task_id, _), (_, channel, value))| (task_id, channel, value))
        .collect();
    let config = |id: String| CheckpointConfig {
        thread_id: item.thread_id.clone(),
        checkpoint_ns: Some(item.ns.clone()),
        checkpoint_id: Some(id),
    };
    Ok(CheckpointTuple {
        config: config(item.id),
        checkpoint,
        metadata,
        parent_config: if shallow { None } else { parent.map(config) },
        pending_writes,
    })
}

fn result_config(config: &CheckpointConfig, id: &str) -> CheckpointConfig {
    CheckpointConfig {
        thread_id: config.thread_id.clone(),
        checkpoint_ns: Some(config.ns().to_owned()),
        checkpoint_id: Some(id.to_owned()),
    }
}

fn add_fields(invocation: &mut redis::ScriptInvocation<'_>, fields: Vec<(&str, Vec<u8>)>) {
    for (field, value) in fields {
        invocation.arg(field).arg(value);
    }
}

/// Stores every checkpoint in Redis with the keys and fields of Python's
/// `RedisSaver`. Cloning shares the connection.
///
/// | Key                                              | Type       | Holds |
/// |--------------------------------------------------|------------|-------|
/// | `checkpoint:{thread}:{ns}:{id}`                  | hash       | Python's checkpoint document: `thread_id`, `run_id`, `checkpoint_ns`, `checkpoint_id`, `parent_checkpoint_id`, `checkpoint_ts` (milliseconds), `source`, `step`, `type`, `checkpoint` (the checkpoint with its channel values, serialized), `metadata` (JSON), `has_writes` |
/// | `checkpoint_latest:{thread}:{ns}`                | string     | the key of the checkpoint put last |
/// | `checkpoint_write:{thread}:{ns}:{id}:{task}:{idx}` | hash     | a write: `thread_id`, `checkpoint_ns`, `checkpoint_id`, `task_id`, `task_path`, `idx`, `channel`, `type`, `blob` |
/// | `write_keys_zset:{thread}:{ns}:{id}`             | sorted set | the write keys of a checkpoint |
/// | `checkpoint_index:{thread}:{ns}`                 | sorted set | checkpoint identifiers, all with score 0 so that they sort as text |
/// | `checkpoint_namespaces:{thread}`                 | set        | the namespaces of a thread |
///
/// As in Python, channel values are stored inside the checkpoint, so there
/// are no separate blob keys, and checkpoints are ordered by identifier,
/// newest first. The last two keys replace Python's RediSearch indexes:
/// listing reads identifiers from `checkpoint_index`, every namespace of a
/// thread from `checkpoint_namespaces`, and every thread by scanning for
/// `checkpoint_namespaces:*` keys. Metadata filters are evaluated here
/// with [`CheckpointMetadata::matches`], so any key can be filtered on
/// (Python only offers `source`, `step`, `run_id` and `thread_id`).
///
/// `NaN` and the infinities are stored as `null`, as Python's
/// `JsonPlusRedisSerializer` stores them. Writes serialized with
/// [`RedisSaver::with_serde`] hold what that serializer writes.
///
/// Checkpoints written by earlier versions of this crate (whole JSON state,
/// task progress in `checkpoint_write:{thread}:{ns}:{id}:{task}`, order in
/// `checkpoint_history:{thread}:{ns}`) stay readable: they are converted
/// with [`legacy::upgrade`] whenever they are read, and deleted with the
/// thread.
#[derive(Clone)]
pub struct RedisSaver(Core);

impl fmt::Debug for RedisSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisSaver").field("ttl", &self.0.ttl).finish_non_exhaustive()
    }
}

impl RedisSaver {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS). Python
    /// `RedisSaver.from_conn_string`. Nothing needs to be set up.
    pub async fn connect(url: &SecretString) -> Result<Self> {
        Ok(Self(Core::new(Connection::connect(url).await?)))
    }

    /// Uses a connection set up elsewhere. Python `redis_client=`.
    pub fn from_connection(connection: ConnectionManager) -> Self {
        Self(Core::new(Connection::from_manager(connection)))
    }

    /// Expires every key [`TtlConfig::default_ttl`] after it was last
    /// written (rounded up to whole seconds), and, with
    /// [`TtlConfig::refresh_on_read`], after [`CheckpointSaver::get_tuple`]
    /// last read it. Python `ttl={"default_ttl": minutes,
    /// "refresh_on_read": ...}`.
    #[must_use]
    pub fn with_ttl(mut self, ttl: TtlConfig) -> Self {
        self.0.ttl = Some(ttl);
        self
    }

    /// Serializes checkpoints and writes with `serde` instead of
    /// MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.0.serde = serde;
        self
    }

    /// Lists checkpoints of `scopes` newest first, as
    /// [`CheckpointSaver::list`] does.
    async fn list_scopes(
        &self,
        scopes: &[(String, String)],
        id: Option<&str>,
        options: &ListOptions,
    ) -> Result<(Vec<CheckpointTuple>, Vec<String>)> {
        let before = options.before.as_ref().and_then(|b| b.checkpoint_id.as_deref());
        let mut candidates: Vec<(String, usize)> = match id {
            Some(id) if before.is_none_or(|b| id < b) => {
                (0..scopes.len()).map(|i| (id.to_owned(), i)).collect()
            }
            Some(_) => Vec::new(),
            None => self
                .0
                .ids(scopes, before)
                .await?
                .into_iter()
                .enumerate()
                .flat_map(|(i, ids)| ids.into_iter().map(move |id| (id, i)))
                .collect(),
        };
        candidates.sort_by(|(a, i), (b, j)| b.cmp(a).then(i.cmp(j)));
        let mut found = Vec::new();
        let mut touched = Vec::new();
        for page in candidates.chunks(PAGE) {
            let wanted: Vec<Wanted> = page
                .iter()
                .map(|(id, i)| {
                    let (thread_id, ns) = &scopes[*i];
                    Wanted {
                        thread_id: thread_id.clone(),
                        ns: ns.clone(),
                        id: Some(id.clone()),
                        key: Keys::new(thread_id, ns).checkpoint(id),
                    }
                })
                .collect();
            let mut loaded = Vec::new();
            for item in self.0.fetch(&wanted).await? {
                if let Some(filter) = &options.filter
                    && !item.metadata()?.matches(filter)
                {
                    continue;
                }
                loaded.push(item);
            }
            if let Some(limit) = options.limit {
                loaded.truncate(limit - found.len());
            }
            let (tuples, keys) = self.0.finish(loaded, false).await?;
            found.extend(tuples);
            touched.extend(keys);
            if options.limit.is_some_and(|limit| found.len() >= limit) {
                break;
            }
        }
        Ok((found, touched))
    }

    /// Identifiers of every checkpoint of `thread_id`, by namespace, with
    /// whether each still exists.
    async fn existing(&self, thread_id: &str) -> Result<Vec<(String, Vec<(String, bool)>)>> {
        let scopes = self
            .0
            .scopes(Some(&CheckpointConfig {
                thread_id: thread_id.to_owned(),
                checkpoint_ns: None,
                checkpoint_id: None,
            }))
            .await?;
        let ids = self.0.ids(&scopes, None).await?;
        let all: Vec<(usize, &String)> =
            ids.iter().enumerate().flat_map(|(i, ids)| ids.iter().map(move |id| (i, id))).collect();
        let exists: Vec<bool> = if all.is_empty() {
            Vec::new()
        } else {
            let mut pipe = redis::pipe();
            for (i, id) in &all {
                let (thread, ns) = &scopes[*i];
                pipe.cmd("EXISTS").arg(Keys::new(thread, ns).checkpoint(id));
            }
            self.0.connection.run_pipe(&pipe).await?
        };
        let mut out: Vec<(String, Vec<(String, bool)>)> =
            scopes.into_iter().map(|(_, ns)| (ns, Vec::new())).collect();
        for ((i, id), exists) in all.into_iter().zip(exists) {
            out[i].1.push((id.clone(), exists));
        }
        Ok(out)
    }
}

#[async_trait]
impl CheckpointSaver for RedisSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let ns = config.ns();
        let keys = Keys::new(&config.thread_id, ns);
        let pointer = match &config.checkpoint_id {
            Some(id) => Some(keys.checkpoint(id)),
            None => {
                let mut command = redis::cmd("GET");
                command.arg(keys.latest());
                self.0.connection.run::<Option<String>>(&command).await?
            }
        };
        let mut loaded = match pointer {
            Some(key) => {
                let wanted = Wanted {
                    thread_id: config.thread_id.clone(),
                    ns: ns.to_owned(),
                    id: config.checkpoint_id.clone(),
                    key,
                };
                self.0.fetch(std::slice::from_ref(&wanted)).await?
            }
            None => Vec::new(),
        };
        let (mut tuples, mut touched) = if loaded.is_empty() && config.checkpoint_id.is_none() {
            // No pointer, or it names a checkpoint that is gone.
            let scope = [(config.thread_id.clone(), ns.to_owned())];
            self.list_scopes(&scope, None, &ListOptions::limit(1)).await?
        } else {
            loaded.truncate(1);
            self.0.finish(loaded, false).await?
        };
        if !tuples.is_empty() {
            touched.extend([keys.latest(), keys.index(), namespaces_key(&config.thread_id)]);
            self.0.refresh(&touched).await?;
        }
        Ok(tuples.pop())
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        if options.is_empty_page() {
            return Ok(Vec::new());
        }
        let scopes = self.0.scopes(config).await?;
        let id = config.and_then(|c| c.checkpoint_id.as_deref());
        Ok(self.list_scopes(&scopes, id, options).await?.0)
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        _new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let ns = config.ns();
        let keys = Keys::new(&config.thread_id, ns);
        // Python: a checkpoint is never its own parent.
        let parent = config.checkpoint_id.as_deref().filter(|p| *p != checkpoint.id);
        let fields = self.0.fields(config, checkpoint, metadata, parent)?;
        let script = Script::new(PUT);
        let mut invocation = script.key(keys.checkpoint(&checkpoint.id));
        invocation.key(keys.latest()).key(keys.index());
        invocation.key(namespaces_key(&config.thread_id)).key(keys.registry(&checkpoint.id));
        invocation.arg(&checkpoint.id).arg(&keys.ns).arg(self.0.ttl_seconds());
        add_fields(&mut invocation, fields);
        self.0.connection.run_script::<i64>(&invocation).await?;
        Ok(result_config(config, &checkpoint.id))
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        self.0.put_writes(config, writes, task_id, task_path, false).await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        self.0.delete_thread(thread_id).await
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes; the
    /// latest checkpoint of a namespace becomes the newest one left.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        let mut doomed: BTreeMap<(String, String), Vec<String>> = BTreeMap::new();
        for run in run_ids {
            let filter =
                serde_json::Map::from_iter([("run_id".to_owned(), Value::String(run.clone()))]);
            let options = ListOptions { filter: Some(filter), ..ListOptions::default() };
            for tuple in self.list(None, &options).await? {
                let scope = (tuple.config.thread_id.clone(), tuple.config.ns().to_owned());
                doomed.entry(scope).or_default().push(tuple.checkpoint.id);
            }
        }
        for ((thread, ns), ids) in doomed {
            let existing = self.existing(&thread).await?;
            // Identifiers come newest first.
            let kept = existing
                .iter()
                .filter(|(n, _)| *n == ns)
                .flat_map(|(_, ids)| ids)
                .find(|(id, exists)| *exists && !ids.contains(id))
                .map(|(id, _)| id.clone());
            let keys = Keys::new(&thread, &ns);
            let script = Script::new(&format!("{LUA_HELPERS}{PRUNE}"));
            let mut invocation = script.key(keys.index());
            invocation.key(keys.history()).key(keys.latest());
            invocation.arg(format!("{}:{}", keys.thread, keys.ns));
            invocation.arg(kept.as_deref().unwrap_or_default());
            invocation.arg(if kept.is_some() { "1" } else { "0" });
            for id in &ids {
                invocation.arg(id);
            }
            self.0.connection.run_script::<i64>(&invocation).await?;
        }
        Ok(())
    }

    /// Copies every checkpoint and write of a thread, in all namespaces, to
    /// another thread. A source without checkpoints copies nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        let config = CheckpointConfig {
            thread_id: source_thread_id.to_owned(),
            checkpoint_ns: None,
            checkpoint_id: None,
        };
        let mut tuples = self.list(Some(&config), &ListOptions::default()).await?;
        tuples.sort_by(|a, b| a.checkpoint.id.cmp(&b.checkpoint.id));
        self.0.copy_tuples(self, target_thread_id, tuples, false).await
    }

    /// Python `RedisSaver.prune`: [`PruneStrategy::KeepLatest`] keeps the
    /// checkpoint with the largest identifier of each namespace with its
    /// writes, and deletes the others; [`PruneStrategy::Delete`] deletes
    /// the threads.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        for thread_id in thread_ids {
            if strategy == PruneStrategy::Delete {
                self.0.delete_thread(thread_id).await?;
                continue;
            }
            for (ns, ids) in self.existing(thread_id).await? {
                // Identifiers come newest first.
                let kept = ids.iter().find(|(_, exists)| *exists).map(|(id, _)| id.clone());
                let doomed: Vec<&String> =
                    ids.iter().map(|(id, _)| id).filter(|id| Some(*id) != kept.as_ref()).collect();
                if doomed.is_empty() {
                    continue;
                }
                let keys = Keys::new(thread_id, &ns);
                let script = Script::new(&format!("{LUA_HELPERS}{PRUNE}"));
                let mut invocation = script.key(keys.index());
                invocation.key(keys.history()).key(keys.latest());
                invocation.arg(format!("{}:{}", keys.thread, keys.ns));
                invocation.arg(kept.as_deref().unwrap_or_default());
                invocation.arg(if kept.is_some() { "1" } else { "0" });
                for id in doomed {
                    invocation.arg(id);
                }
                self.0.connection.run_script::<i64>(&invocation).await?;
            }
        }
        Ok(())
    }
}

/// Keeps only the latest checkpoint of each thread and namespace, with the
/// keys of Python's `ShallowRedisSaver`. Cloning shares the connection.
///
/// The checkpoint is the hash `checkpoint:{thread}:{ns}` with the fields of
/// [`RedisSaver`] except `parent_checkpoint_id`; writes are the hashes of
/// [`RedisSaver`], listed in the sorted set
/// `write_registry:{thread}:{ns}:shallow`, and only those of the current
/// checkpoint are returned. [`CheckpointSaver::list`] returns at most one
/// checkpoint per thread and namespace, without a parent. Use it when
/// history (time travel, forks) is not needed.
///
/// Putting a checkpoint deletes the writes of every checkpoint other than
/// the new one and its parent (Python keeps them until the thread is
/// deleted or expires, so that interrupt writes made to the parent survive;
/// keeping the parent's writes does the same without letting them pile up).
/// Checkpoints of earlier versions of this crate are read as by
/// [`RedisSaver`].
#[derive(Clone)]
pub struct ShallowRedisSaver(Core);

impl fmt::Debug for ShallowRedisSaver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ShallowRedisSaver").field("ttl", &self.0.ttl).finish_non_exhaustive()
    }
}

impl ShallowRedisSaver {
    /// Connects to `url` (`redis://`, or `rediss://` for TLS). Python
    /// `ShallowRedisSaver.from_conn_string`.
    pub async fn connect(url: &SecretString) -> Result<Self> {
        Ok(Self(Core::new(Connection::connect(url).await?)))
    }

    /// Uses a connection set up elsewhere.
    pub fn from_connection(connection: ConnectionManager) -> Self {
        Self(Core::new(Connection::from_manager(connection)))
    }

    /// Expires keys as [`RedisSaver::with_ttl`] does.
    #[must_use]
    pub fn with_ttl(mut self, ttl: TtlConfig) -> Self {
        self.0.ttl = Some(ttl);
        self
    }

    /// Serializes with `serde` instead of MessagePack. Python `serde=`.
    #[must_use]
    pub fn with_serde(mut self, serde: Arc<dyn Serializer>) -> Self {
        self.0.serde = serde;
        self
    }
}

#[async_trait]
impl CheckpointSaver for ShallowRedisSaver {
    async fn get_tuple(&self, config: &CheckpointConfig) -> Result<Option<CheckpointTuple>> {
        let ns = config.ns();
        let keys = Keys::new(&config.thread_id, ns);
        let wanted = Wanted {
            thread_id: config.thread_id.clone(),
            ns: ns.to_owned(),
            id: config.checkpoint_id.clone(),
            key: keys.shallow(),
        };
        let loaded = self.0.fetch(std::slice::from_ref(&wanted)).await?;
        let (mut tuples, mut touched) = self.0.finish(loaded, true).await?;
        if !tuples.is_empty() {
            touched.push(namespaces_key(&config.thread_id));
            self.0.refresh(&touched).await?;
        }
        Ok(tuples.pop())
    }

    async fn list(
        &self,
        config: Option<&CheckpointConfig>,
        options: &ListOptions,
    ) -> Result<Vec<CheckpointTuple>> {
        if options.is_empty_page() {
            return Ok(Vec::new());
        }
        let before = options.before.as_ref().and_then(|b| b.checkpoint_id.as_deref());
        let wanted: Vec<Wanted> = self
            .0
            .scopes(config)
            .await?
            .into_iter()
            .map(|(thread_id, ns)| {
                let key = Keys::new(&thread_id, &ns).shallow();
                Wanted { thread_id, ns, id: config.and_then(|c| c.checkpoint_id.clone()), key }
            })
            .collect();
        let mut loaded = Vec::new();
        for page in wanted.chunks(PAGE) {
            for item in self.0.fetch(page).await? {
                if before.is_some_and(|b| item.id.as_str() >= b) {
                    continue;
                }
                if let Some(filter) = &options.filter
                    && !item.metadata()?.matches(filter)
                {
                    continue;
                }
                loaded.push(item);
            }
        }
        loaded.sort_by(|a, b| b.id.cmp(&a.id));
        if let Some(limit) = options.limit {
            loaded.truncate(limit);
        }
        Ok(self.0.finish(loaded, true).await?.0)
    }

    async fn put(
        &self,
        config: &CheckpointConfig,
        checkpoint: &Checkpoint,
        metadata: &CheckpointMetadata,
        _new_versions: &ChannelVersions,
    ) -> Result<CheckpointConfig> {
        let ns = config.ns();
        let keys = Keys::new(&config.thread_id, ns);
        let fields = self.0.fields(config, checkpoint, metadata, None)?;
        let parent = config.checkpoint_id.as_deref();
        let script = Script::new(&format!("{LUA_HELPERS}{PUT_SHALLOW}"));
        let mut invocation = script.key(keys.shallow());
        invocation.key(namespaces_key(&config.thread_id)).key(keys.shallow_registry());
        invocation.arg(&keys.ns).arg(self.0.ttl_seconds()).arg(&checkpoint.id);
        invocation.arg(parent.unwrap_or_default()).arg(if parent.is_some() { "1" } else { "0" });
        add_fields(&mut invocation, fields);
        self.0.connection.run_script::<i64>(&invocation).await?;
        Ok(result_config(config, &checkpoint.id))
    }

    async fn put_writes(
        &self,
        config: &CheckpointConfig,
        writes: &[(String, Value)],
        task_id: &str,
        task_path: &str,
    ) -> Result<()> {
        self.0.put_writes(config, writes, task_id, task_path, true).await
    }

    async fn delete_thread(&self, thread_id: &str) -> Result<()> {
        self.0.delete_thread(thread_id).await
    }

    /// Deletes the checkpoints whose metadata has one of `run_ids` as
    /// `run_id`, in every thread and namespace, with their writes.
    async fn delete_for_runs(&self, run_ids: &[String]) -> Result<()> {
        for run in run_ids {
            let filter =
                serde_json::Map::from_iter([("run_id".to_owned(), Value::String(run.clone()))]);
            let options = ListOptions { filter: Some(filter), ..ListOptions::default() };
            for tuple in self.list(None, &options).await? {
                let keys = Keys::new(&tuple.config.thread_id, tuple.config.ns());
                let script = Script::new(&format!("{LUA_HELPERS}{DELETE_SHALLOW}"));
                let mut invocation = script.key(keys.shallow());
                invocation
                    .key(keys.shallow_registry())
                    .key(namespaces_key(&tuple.config.thread_id));
                invocation.arg(&keys.ns);
                self.0.connection.run_script::<i64>(&invocation).await?;
            }
        }
        Ok(())
    }

    /// Copies the checkpoint of each namespace of a thread, with its
    /// writes, to another thread. A source without checkpoints copies
    /// nothing.
    async fn copy_thread(&self, source_thread_id: &str, target_thread_id: &str) -> Result<()> {
        let config = CheckpointConfig {
            thread_id: source_thread_id.to_owned(),
            checkpoint_ns: None,
            checkpoint_id: None,
        };
        let tuples = self.list(Some(&config), &ListOptions::default()).await?;
        self.0.copy_tuples(self, target_thread_id, tuples, true).await
    }

    /// Python `ShallowRedisSaver.prune`: [`PruneStrategy::KeepLatest`]
    /// changes nothing, since only the latest checkpoint is kept anyway;
    /// [`PruneStrategy::Delete`] deletes the threads.
    async fn prune(&self, thread_ids: &[String], strategy: PruneStrategy) -> Result<()> {
        if strategy == PruneStrategy::Delete {
            for thread_id in thread_ids {
                self.0.delete_thread(thread_id).await?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use serde_json::json;

    use super::*;

    #[test]
    fn non_finite_floats_are_null() {
        // JsonPlusRedisSerializer().dumps_typed({"a": [nan, inf, -inf, 1.5]})
        // is ("json", b'{"a":[null,null,null,1.5]}').
        let value = json!({"a": [{"$python_float": "NaN"}, {"$python_float": "Infinity"},
            {"$python_float": "-Infinity"}, 1.5]});
        let (encoding, data) = RedisSerializer.dumps_typed(&value).unwrap();
        let read = RedisSerializer.loads_typed(&encoding, &data).unwrap();
        assert_eq!(read, json!({"a": [null, null, null, 1.5]}));
        // MessagePack written by Python's other serializers keeps them.
        let (encoding, data) = JsonPlusSerializer.dumps_typed(&value).unwrap();
        assert_eq!(RedisSerializer.loads_typed(&encoding, &data).unwrap(), value);
    }

    #[test]
    fn timestamps_come_from_uuid6_identifiers() {
        // Python: checkpoint_id_timestamp("1ef4f797-8335-6428-8001-8a1503f9b875")
        assert_eq!(uuid_millis("1ef4f797-8335-6428-8001-8a1503f9b875"), Some(1_722_456_859_804));
        assert_eq!(uuid_millis("not-a-uuid"), None);
        let id = langgraph_checkpoint::uuid6(0);
        let now = now_ms();
        assert!(uuid_millis(&id).is_some_and(|ms| ms.abs_diff(now) < 5_000));
    }
}
