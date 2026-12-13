# Changelog

## Unreleased

### Breaking

- **Cache keys.** Chat models have `ChatModel::llm_string`, the text of Python's
  `_get_llm_string()`, and `Cached` / `CacheKey::for_model` use it as the model part of a key, so
  caches can be shared with Python without `with_llm_string`. Entries already stored by a
  persistent cache under the old provider-and-model key are not found again. Where Python's string
  cannot be told (some output schemas, settings without a Python argument) and for models without
  a Python class, the old key is used; a `Cached` namespace keeps it too.
  **As in Python, some strings do not name the model:** `ChatOllama`, `ChatPerplexity`,
  `ChatHuggingFace`, `ChatWatsonx`, `ChatNvidia` and `ChatCloudflareWorkersAI` share entries
  between models of the same class; give each model its own cache or namespace to keep them apart.
  `with_constructor_argument` records what Python serializes but the settings here do not show.
- **Claude on Vertex AI** takes its default `max_tokens` from `langchain-google-vertexai`'s
  profile data, as `ChatAnthropicVertex` does, not from `langchain-anthropic`'s.
- **Python's `NaN`/`Infinity` in JSON.** Values read from Python's JSON, MessagePack, pickle or
  BSON (`loads`, `parse_partial_json`, tool arguments, cache entries, checkpoints, FAISS
  docstores, BigQuery and Neo4j floats, the CLI's MCP and skill JSON, HTTP replies) keep `NaN`,
  `Infinity` and `-Infinity` as the object `{"$python_float": "NaN" | "Infinity" | "-Infinity"}`
  instead of `null` (Neo4j and BigQuery: instead of text), and writers of Python's forms write the
  float back. New in `langchain_core::utils::python`: `float_value`, `non_finite_float`,
  `is_dict`, `from_value`/`to_value` (typed `f64` fields of tool arguments, structured output and
  graph state read and keep such floats), `has_non_finite`, `non_finite_to_null`. A request body
  holding one fails as httpx makes it fail (`Out of range float values are not JSON compliant:
  nan`) unless the client opts in with `HttpClient::with_allow_nan` (Gemini and Vertex AI do).
  PostgreSQL checkpoints and stores refuse them, as `jsonb` does; the SQLite store writes `null`,
  as `orjson` does.
  The Redis savers write `null` too. **Data loss:** `RedisStore` refuses a value holding one, as
  RedisJSON does, but only after deleting the item already stored under the key, which is Python's
  order; check such values before putting them. Store filters take these floats
  (`{"$lt": {"$python_float": "Infinity"}}`) and compare them as Python does.
- **PGVector v2 metadata.** Metadata columns are read as asyncpg's values: `json` keys keep their
  order, `timestamptz` is UTC, fractions of a second have six digits (`isoformat()`), `interval`
  is `str(timedelta)`, `bytea` is base64, `real` is widened, `numeric` digits a float would lose
  are kept as text, and `NaN` and the infinities are the object above.
- **Shell environment and default shell.** The `Shell` middleware and Deep Agents'
  `UnsandboxedShell`/`LocalShellBackend` no longer add `SystemRoot` on Windows (Python passes
  `env={}`): `cmd.exe` still starts, PowerShell fails with "Loading managed Windows PowerShell
  failed with error 8009001d" unless `SystemRoot` is passed with `env`. The `Shell` default
  command is Python's `/bin/bash` (no `--noprofile --norc`, no `cmd.exe`/`/bin/sh` fallback, also
  in Docker); on Windows the run fails to start unless `shell_command`/`powershell` is given.
- **Bedrock.** `ChatBedrock` guardrails sent through Converse carry `"trace": true` (Python's
  dict as given) instead of `"enabled"`. Reasoning made by other providers is sent to Anthropic,
  OpenAI and Qwen models in the form Python's content holds it (`thinking`, `reasoning_content`,
  Responses API `reasoning` items; `python_v0_blocks`), which the API may reject, as under Python;
  reasoning Python keeps in `additional_kwargs` is still left out. AI messages whose
  `response_metadata` has `output_version: "v1"` send their v1 blocks.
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
  `SpacyTextSplitter` (the rule-based `sentencizer` and trained English CNN pipelines such as
  `en_core_web_sm`).
- The Unstructured loaders classify text with spaCy's `en_core_web_sm`, as `unstructured` does. If
  the model is not installed it is **downloaded from GitHub on first use**;
  `UNSTRUCTURED_SPACY_AUTO_INSTALL=false` turns that off, and a missing model is then an error.
- `UNSTRUCTURED_LANGUAGE_CHECKS=true` needs a list of English words that is not shipped here: name
  the file with `UNSTRUCTURED_ENGLISH_WORDS_FILE` or `set_english_words_file`. Without one,
  classifying text with the checks on is an error. Python ships its own list.
- Fixed: `en_core_web_sm` did not load, as `${section:key}` references in its `config.cfg` were not
  understood.
- `PostgresStore` refuses a search filter with a NUL character, as PostgreSQL does for Python;
  it used to compare such filters in Rust.
- E-mail attachments go through a port of `partition()`: csv, xlsx, md, xml, json, eml, msg, docx
  and pptx, pandoc and soffice for the formats Python converts with them. Other types, PDF and
  images included, are skipped with a warning; a broken attachment fails the message, as in Python.
- `KonlpyTextSplitter` (new `konlpy` feature, off by default) runs the Kkma of an installed KoNLPy in
  a Java virtual machine started in the process, as Python does through JPype. Needs `pip install
  konlpy` and a Java runtime; nothing of KoNLPy (GPL v3 or later) or Kkma (GPL v2 or later) is
  bundled.
- Loaders that need a browser, in `langchain-community`: `PlaywrightUrlLoader` (`playwright`),
  `AsyncChromiumLoader` (`chromium`), `BrowserbaseLoader` (`browserbase`), `BrowserlessLoader`
  (`browserless`) and `SeleniumUrlLoader` (`selenium`). The first three drive Chromium over the
  Chrome DevTools Protocol as Playwright does (its launch switches, 1280x720 pages, load states,
  `page.content()`, proxies, error texts); selectors, visibility and `storage_state` (cookies,
  `localStorage`, IndexedDB, OPFS) run Playwright 1.65.2's own page scripts, kept under
  `browser/playwright/` with their Apache-2.0 license. Selectors enter frames as Playwright's
  server does, out-of-process frames included. They use the Chromium Playwright installed, else an
  installed Chrome, Chromium or Edge. `SeleniumUrlLoader` speaks WebDriver and finds its driver as
  Selenium 4.55 does (`SE_CHROMEDRIVER`, `executable_path`, then Selenium Manager, which downloads
  it when needed); its errors read as Selenium's `check_response` makes them, and attributes are
  read with Selenium's own `getAttribute` atom. Python's quirks are kept: `remove_selectors` skips
  matches that move up after a removal, `AsyncChromiumLoader` returns `Error: ...` as the page, and `BrowserbaseLoader`'s
  `proxy` fails.
- `langchain-soup` (new crate): Beautiful Soup 4.15's tree, `str(soup)`, `get_text`, `find_all`
  and `decompose` over Python 3.14's `html.parser`, ported rule by rule (character references,
  the HTML5 entity table, multi-valued attributes, charset rewriting, string containers). It
  matches Beautiful Soup on 1243 documents (`libs/soup/tests/data/soup_reference.json`).
- `AsyncHtmlLoader` (`async-html` feature of `langchain-community`): the raw page of each URL,
  at most `requests_per_second` at once, with Python's header template, three tries with 2 and
  3 second waits, `preserve_order`, `ignore_load_errors`, `trust_env`, and the `title`,
  `description` and `language` metadata Beautiful Soup finds. Python's quirks are kept: pages
  are read whatever their status and a page that does not decode is empty.
- Document transformers in `langchain-community`: `BeautifulSoupTransformer`
  (`beautiful-soup`) and `LongContextReorder` (`long-context-reorder`); `langchain`'s
  `document_transformers` module gives them the `DocumentTransformer` trait.

### Changed

- Untracked channels get a checkpoint version but no stored value, and their writes are not
  saved, as in Python's `apply_writes` and `put_writes`.
- Reducer channels start with the empty value of their declared type (`0`, `{}`, `[]`, `""`).
- `DeltaChannel` stores the quickjs snapshot, the deepagents `files` and the deep agent's
  `messages`.
