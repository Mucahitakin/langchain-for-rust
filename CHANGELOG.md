# Changelog

## Unreleased

### Breaking

- **OpenAI token counting.** `ChatOpenAi` (and `AzureChatOpenAi`, `ChatDeepSeek`, `ChatXai`)
  count tokens with tiktoken as `langchain_openai` does (the new default `tiktoken` feature of
  `langchain-openai`, ranks embedded). Unknown model names fall back to `o200k_base` /
  `cl100k_base` as Python does; text containing a special token is an error, as `encode()` is.
  Image URLs are fetched (SSRF-guarded) to size image tokens. Gemini and Vertex AI counts use the
  `countTokens` API.
- **Gemini `data:` URLs.** A v1 image/file block whose `url` is a `data:` URL is an error, as
  `requests.get` of it is in `ChatGoogleGenerativeAI`; Chat Completions `image_url` blocks are
  now read (data URLs inline, `gs://` as file data, HTTP(S) downloaded, an `extras["signature"]`
  sent as the part's `thoughtSignature`), where they were dropped. Vertex AI reads `image_url`
  blocks and v1 image URLs with `load_gapic_part`'s rules: a `gs://` image is typed from its GCS
  object metadata (`objects.get` with the model's credentials; `ChatVertexAi::with_storage_config`
  sets the endpoint), HTTP(S) URLs of unknown type are `application/octet-stream`, and `data:`
  URLs are checked against its pattern and typed as `PIL.Image.open` identifies them (else
  `cannot identify image file`).
- **Databricks** sends a human message without blocks as `[]`, as `content` is sent as it is.
- **`langchain-http`** enables tokio's `net` feature (for `ssrf::ssrf_safe_get`).
- **Empty list content of system and tool messages.** `Message::System`, `ToolMessage`,
  `ToolCommand` and the agent `ToolOutput` have a `list_content` field: LangChain's `content=[]`
  is kept apart from `content=""` (as `HumanMessage` already was). `Message::system_blocks`,
  `set_blocks` / `with_blocks` and `ToolCommand::blocks` set it; `ToolMessage::is_multimodal` is
  true for an empty list, and the new `Message::is_list_content` tells the two apart. OpenAI
  (Chat Completions and Responses), Anthropic, Bedrock and the Python dict / checkpoint
  conversions send and store `[]` for it, as in Python. Struct literals and exhaustive patterns
  of these types need the new field. A system message with list content is now sent to Chat
  Completions as a list of parts, as `langchain_openai` does (it was sent as its text).
- **dcode `ModelChoice`** has a new `codex_store` field; `openai_codex` is listed whenever
  `openai` is, signs in with ChatGPT from `/auth`, and `dcode auth remove openai_codex` signs out. `ChatOpenAiCodex` takes `max_retries` (the OpenAI SDK
  client's retries), which dcode now passes through.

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
- `AiMessageChunk` gained `usage_decrease` (Gemini's negative usage increments); `HttpConfig`
  gained `accept_invalid_certs` and `ca_bundle_pem`. Struct literals need `..Default::default()`.
- `RunnableExt::batch` moved to `Runnable::batch` (import `Runnable`); `RunnableRetry` batches
  rerun the failed inputs together, as Python, and need `Output: Clone`.
- `ChatModel::get_num_tokens_from_messages` was added (GPT-2 count behind the `tiktoken`
  feature); `ChatBedrockConverse::get_num_tokens_from_messages` takes the tools.
- A human message with no blocks is Python's `[]`, `Message::human("")` is `""`; Converse,
  Bedrock Anthropic and NVIDIA treat them differently, as Python does.
- Structured output: `ProviderStrategy`'s union is removed; `Auto` with several schemas fails
  with Python's error; `ToolStrategy` splits a raw JSON Schema `oneOf` into one tool each.
- `convert_to_openai_messages` moved from `langchain-aws` to `langchain_core::messages::openai`.
- Bedrock: retried errors end with botocore's ` (reached max retries: N)`; `timeout` sets the
  connect timeout too; `init_chat_model` accepts every declared ChatBedrock/Converse field and
  refuses `client`/`bedrock_client`.
- Azure OpenAI accepts `base_url`, as Python.
- watsonx reads Python's env names (`WATSONX_URL`, `WATSONX_API_KEY`, `WATSONX_TOKEN`,
  `WATSONX_PROJECT_ID`, ...); the `WATSONX_AI_*` names are gone. Cloud Pak for Data and AWS
  token auth are supported; `WatsonxAuth::from_env` follows `resolve_watsonx_credentials`.
- Gemini (`ChatGoogleGenerativeAi`) downloads http(s) media URLs and sends them inline before
  the model call, as Python.
- NVIDIA joins list content without media into text and rejects messages without content.
- Apify tools no longer need approval by default (Python has none); bad arguments fail with
  Pydantic's error text.
- `VertexFSVectorStore::to_bq_vector_store` is async and builds a new store, as Python.
- Unstructured loaders detect `languages` with langdetect instead of writing `["eng"]`. The
  e-mail loader follows `partition_email`: HTML bodies go through a port of `partition_html`
  (libxml2's parser; `parent_id`, `category_depth`), text through `partition_text`, attachments
  are processed by default, `last_modified` is the sent date in UTC and `sent_from` is the first
  address. Excel cells are typed and rendered as pandas does; Outlook RTF follows RTFDE.
- `DoclingLoader` (new `docling` feature) works over docling-serve; its markdown is a port of
  docling-core's `MarkdownDocSerializer`.
- New text splitters: `NLTKTextSplitter` (`nltk` feature, punkt_tab data from `nltk_data`) and
  `SpacyTextSplitter` (rule-based `sentencizer` pipeline).

### Changed

- Untracked channels get a checkpoint version but no stored value, and their writes are not
  saved, as in Python's `apply_writes` and `put_writes`.
- Reducer channels start with the empty value of their declared type (`0`, `{}`, `[]`, `""`).
- `DeltaChannel` stores the quickjs snapshot, the deepagents `files` and the deep agent's
  `messages`.
