# Changelog

## Unreleased

### Breaking

- **Agent checkpoint format.** The `create_agent` state is now one channel per key, as in
  Python (`messages`, `jump_to`, `structured_response` and every middleware key). Checkpoints
  that earlier Rust agents saved (one state value with `data`, `run`, `thread` and `finish`)
  cannot be loaded. This is a pre-1.0 format change: start old threads again.
- Writes to state keys that no schema declares are dropped, as in Python. Middleware must
  declare the keys it writes in `state_schema`.
- `structured_response` holds the answer itself; its name is in `AgentState::response_name`.
- The `tools` node receives Python's `Send("tools", [tool_call])` payload.
- A tool's `goto END` no longer ends the run (Python's `_control_branch` ignores it).
- The `__tool_end` and `structured_output_retries` keys were removed. Retries are counted from the
  messages.
- **pgvector store layout (`langchain-community`).** `PgVectorStore` (one table per store with
  `id`, `content`, `metadata`, `embedding` columns) is replaced by `PGVector`, langchain-postgres's
  original store: the shared `langchain_pg_collection` / `langchain_pg_embedding` tables,
  collections with a UUID and `cmetadata`, `JSONB` metadata with the package's filter dicts,
  `DistanceStrategy` (`l2`, `cosine`, `inner`) with raw distances as scores, `use_jsonb`,
  `pre_delete_collection` and lazy creation of the extension, tables and collection.
  `PgVectorConfig`, `PgColumns`, `PgIndex`, `PgDistance`, `PgFusion`, `PgHybridSearchConfig` and
  the `PgFilter` builder methods are gone (`PgFilter::dict` stays). Tables written by the old
  store are not read: re-index into `PGVector`, or use `pgvector::v2::PGVectorStore` (new,
  langchain-postgres v2: per-store tables, typed metadata columns, HNSW / IVFFlat indexes and
  hybrid search).
- **Qdrant** stores the text under Python's `page_content` payload key; points written with the
  old key are not read.
- **Weaviate** searches are hybrid by default, as in langchain-weaviate.
- **Wikipedia tool** is named `wikipedia` and its argument `query`, as in Python.
- **Mistral** is a struct with Python's defaults (temperature 0.7, top_p 1, 120 s timeout, five
  transport-only retries), and sends `stream: false`.
- **Ollama** returns thinking only when reasoning is enabled; `invoke` streams and aggregates;
  tool-call ids are fresh UUIDs; no client-side retries or timeout.
- **Gemini** sends tool results in Python's payload shape, always sends `candidateCount` 1, and
  no longer has a `voice_name` setting (use the per-call `generation_config`).
- **OpenAI family:** a `finish_reason` of `error` no longer raises; timeouts and retries follow the
  Python SDKs (no request timeout, `stream_chunk_timeout` 120 s); tool-call arguments are sent as
  `json.dumps(args, ensure_ascii=False)`.
- `DatabricksAuth::from_config` is async.
- `ToolCall` and `ContentBlock::InvalidToolCall` gained an `extras` field; struct literals need
  `extras: Default::default()` (or use `ToolCall::new`).

### Changed

- Untracked channels get a checkpoint version but no stored value, and their writes are not
  saved, as in Python's `apply_writes` and `put_writes`.
- Reducer channels start with the empty value of their declared type (`0`, `{}`, `[]`, `""`).
- `DeltaChannel` stores the quickjs snapshot, the deepagents `files` and the deep agent's
  `messages`.
