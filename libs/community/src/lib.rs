//! Community integrations, laid out like `@langchain/community`.
//!
//! Every integration is a Cargo feature, and none is on by default; `all`
//! turns them all on. Each one has a module in [`chat_models`],
//! [`embeddings`] and [`document_compressors`] (rerankers) for what the
//! provider serves.
//!
//! | Feature      | Chat model       | Embeddings             | Reranker       | Key variable          |
//! |--------------|------------------|------------------------|----------------|-----------------------|
//! | `baseten`    | `ChatBaseten`    |                        |                | `BASETEN_API_KEY`     |
//! | `cerebras`   | `ChatCerebras`   |                        |                | `CEREBRAS_API_KEY`    |
//! | `deepinfra`  | `ChatDeepInfra`  | `DeepInfraEmbeddings`  |                | `DEEPINFRA_API_TOKEN` |
//! | `fireworks`  | `ChatFireworks`  | `FireworksEmbeddings`  |                | `FIREWORKS_API_KEY`   |
//! | `huggingface`| `ChatHuggingFace`| `HuggingFaceInferenceEmbeddings` |      | `HF_TOKEN`            |
//! | `ibm`        | `ChatWatsonx`    | `WatsonxEmbeddings`    |                | `WATSONX_API_KEY`     |
//! | `jina`       |                  | `JinaEmbeddings`       | `JinaRerank`   | `JINA_API_KEY`        |
//! | `litellm`    | `ChatLiteLLM` (proxy) |                   |                | `LITELLM_API_KEY`     |
//! | `databricks` | `ChatDatabricks`      |                   |                | `DATABRICKS_TOKEN`    |
//! | `azure-ai`   | `AzureAiOpenAiApiChatModel` |             |                | `AZURE_OPENAI_ENDPOINT` |
//! | `llamacpp`   | `ChatLlamaCpp`   | `LlamaCppEmbeddings`   |                | none (optional key)   |
//! | `moonshot`   | `ChatMoonshot`   |                        |                | `MOONSHOT_API_KEY`    |
//! | `novita`     | `ChatNovitaAi`   |                        |                | `NOVITA_API_KEY`      |
//! | `nvidia`     | `ChatNvidia`     |                        |                | `NVIDIA_API_KEY`      |
//! | `perplexity` | `ChatPerplexity` |                        |                | `PERPLEXITY_API_KEY`  |
//! | `replicate`  | `Replicate`      |                        |                | `REPLICATE_API_TOKEN` |
//! | `together`   | `ChatTogetherAi` | `TogetherAiEmbeddings` |                | `TOGETHER_API_KEY`    |
//! | `voyageai`   |                  | `VoyageEmbeddings`     | `VoyageRerank` | `VOYAGE_API_KEY`      |
//! | `writer`     | `ChatWriter`     |                        |                | `WRITER_API_KEY`      |
//!
//! The chat servers speak OpenAI's Chat Completions API, so their wire
//! format comes from `langchain-openai`, with a `Compatibility` per provider
//! that describes how it differs. Each integration module lists the
//! differences. Reasoning that a server returns in a separate field becomes a
//! provider block; read it with `reasoning_text`.
//!
//! IBM watsonx.ai and Writer speak dialects of the same API, with their own
//! paths; watsonx.ai authenticates with short-lived IAM tokens that are
//! fetched and cached for you.
//!
//! Voyage AI, Jina AI, Replicate and the Hugging Face and watsonx.ai
//! embeddings have APIs of their own, so they have small clients on
//! `langchain-http`, with the same safeguards (TLS, no redirects, deadlines,
//! size limits, keys removed from errors).
//!
//! Local retrieval building blocks, with no network access and no
//! dependencies beyond what they name:
//!
//! | Feature                 | Type                                      | What it is                                  |
//! |-------------------------|-------------------------------------------|---------------------------------------------|
//! | `bm25`                  | `retrievers::Bm25Retriever`               | Okapi BM25 keyword retriever                |
//! | `hnsw`                  | `vectorstores::HnswVectorStore`           | HNSW vector store, persisted to a file      |
//! | `sqlite-record-manager` | `indexes::SqliteRecordManager`            | Record manager of the indexing API (SQLite) |
//!
//! Vector stores on database servers, each with typed filters run by the
//! server and support for maximal marginal relevance:
//!
//! | Feature          | Type                                     | Server                                   |
//! |------------------|------------------------------------------|------------------------------------------|
//! | `astradb`        | `vectorstores::AstraDBVectorStore`       | Astra DB Data API                        |
//! | `alloydb`        | `vectorstores::alloydb::AlloyDBVectorStore` | Google AlloyDB (pgvector v2, ScaNN / IVF) |
//! | `azure-cosmosdb` | `vectorstores::azure_cosmos_db_no_sql::AzureCosmosDBNoSqlVectorSearch` | Azure Cosmos DB for NoSQL vector, full text and hybrid search |
//! | `bigquery`       | `vectorstores::bigquery::BigQueryVectorStore` | BigQuery `VECTOR_SEARCH` (REST API v2) |
//! | `azure-aisearch` | `vectorstores::AzureAISearchVectorStore` | Azure AI Search (vector, hybrid, semantic) |
//! | `cassandra`      | `vectorstores::CassandraStore`           | Cassandra 5 / ScyllaDB (SAI), `scylla` driver |
//! | `chroma`         | `vectorstores::ChromaVectorStore`        | Chroma HTTP API v2, or Chroma Cloud      |
//! | `clickhouse`     | `vectorstores::ClickHouseStore`          | ClickHouse HTTP interface                |
//! | `elasticsearch`  | `vectorstores::ElasticVectorSearch`      | Elasticsearch kNN (and RRF hybrid), or Elastic Cloud |
//! | `milvus`         | `vectorstores::MilvusVectorStore`        | Milvus RESTful API v2, or Zilliz Cloud   |
//! | `opensearch`     | `vectorstores::OpenSearchVectorStore`    | OpenSearch with the k-NN plugin          |
//! | `pgvector`       | `vectorstores::PGVector`, `pgvector::v2::PGVectorStore` | PostgreSQL with the `pgvector` extension (langchain-postgres) |
//! | `supabase`       | `vectorstores::SupabaseVectorStore`      | Supabase (PostgREST and a match function) |
//! | `turbopuffer`    | `vectorstores::TurbopufferVectorStore`   | turbopuffer REST API v2                  |
//! | `upstash`        | `vectorstores::UpstashVectorStore`       | Upstash Vector REST API                  |
//!
//! Web search retrievers, in [`retrievers`]:
//!
//! | Feature  | Type                                    | Service                                 |
//! |----------|-----------------------------------------|-----------------------------------------|
//! | `arxiv`  | `retrievers::ArxivRetriever`            | arXiv API (abstracts and metadata)      |
//! | `elasticsearch` | `retrievers::ElasticsearchRetriever` | Any Elasticsearch query, from a body function |
//! | `tavily` | `retrievers::TavilySearchApiRetriever`  | Tavily Search API (`TAVILY_API_KEY`)    |
//! | `vespa`  | `retrievers::VespaRetriever`            | A Vespa application's search API        |
//! | `wikipedia` | `retrievers::WikipediaRetriever` | MediaWiki API (`WikipediaAPIWrapper`), no key |
//!
//! Tools for agents, in [`tools`], each a `langchain_core::Tool` with
//! typed arguments:
//!
//! | Feature           | Tools                                                     | Service and auth                                    |
//! |-------------------|-----------------------------------------------------------|-----------------------------------------------------|
//! | `aws-lambda`      | `AwsLambdaInvoke`                                         | Lambda Invoke API, SigV4 (`AWS_ACCESS_KEY_ID`, …, `AWS_REGION`) |
//! | `aws-sfn`         | `StepFunctionsStartExecution`, `StepFunctionsDescribeExecution`, `StepFunctionsSendTaskSuccess` | Step Functions API, SigV4 |
//! | `brave-search`    | `BraveSearch`                                             | Brave Web Search API (`BRAVE_SEARCH_API_KEY`)       |
//! | `calculator`      | `Calculator`                                              | none: arithmetic evaluated locally                  |
//! | `discord`         | `DiscordGetMessages`, `DiscordChannelSearch`, `DiscordGetGuilds`, `DiscordGetTextChannels`, `DiscordSendMessage` | Discord REST API v10 (`DISCORD_BOT_TOKEN`) |
//! | `duckduckgo`      | `DuckDuckGoSearch`                                        | DuckDuckGo HTML endpoint, no key                    |
//! | `gmail`           | `GmailSearch`, `GmailGetMessage`, `GmailGetThread`, `GmailCreateDraft`, `GmailSendMessage` | Gmail API, OAuth token from your `TokenSource` |
//! | `google-calendar` | `GoogleCalendarView`, `GoogleCalendarCreate`              | Calendar API v3, OAuth token from your `TokenSource` |
//! | `google-finance`  | `GoogleFinanceQueryRun` (`GoogleFinanceAPIWrapper`)       | Google Finance through SerpApi (`SERPAPI_API_KEY`)  |
//! | `google-jobs`     | `GoogleJobsQueryRun` (`GoogleJobsAPIWrapper`)             | Google Jobs through SerpApi (`SERPAPI_API_KEY`)     |
//! | `google-lens`     | `GoogleLensQueryRun` (`GoogleLensAPIWrapper`)             | Google Lens through SerpApi (`SERPAPI_API_KEY`)     |
//! | `google-places`   | `GooglePlacesTool` (`GooglePlacesAPIWrapper`)             | Places API text search and details (`GPLACES_API_KEY`) |
//! | `google-scholar`  | `GoogleScholarQueryRun` (`GoogleScholarAPIWrapper`)       | Google Scholar through SerpApi (`SERP_API_KEY`)     |
//! | `google-search`   | `GoogleSearchRun`, `GoogleSearchResults` (`GoogleSearchAPIWrapper`) | Custom Search JSON API (`GOOGLE_API_KEY`, `GOOGLE_CSE_ID`) |
//! | `google-trends`   | `GoogleTrendsQueryRun` (`GoogleTrendsAPIWrapper`)         | Google Trends through SerpApi (`SERPAPI_API_KEY`)   |
//! | `python-repl`     | `PythonREPLTool`, `PythonAstREPLTool` (`PythonREPL`)      | none: a local Python interpreter (`python`/`python3` on `PATH`) runs the code |
//! | `requests`        | `RequestsGetTool`, `RequestsPostTool`, `RequestsPatchTool`, `RequestsPutTool`, `RequestsDeleteTool` (`RequestsToolkit`) | Any URL; needs `allow_dangerous_requests` |
//! | `searchapi`       | `SearchApiRun`, `SearchApiResults` (`SearchApiAPIWrapper`) | SearchApi.io (`SEARCHAPI_API_KEY`)                 |
//! | `searxng`         | `SearxngSearch`                                           | A SearxNG instance (`SEARXNG_API_BASE`)             |
//! | `serpapi`         | `SerpApi`                                                 | SerpApi (`SERPAPI_API_KEY`)                         |
//! | `serper`          | `Serper`                                                  | Serper (`SERPER_API_KEY`)                           |
//! | `stackexchange`   | `StackExchangeTool`                                       | Stack Exchange API, optional key                    |
//! | `sql-database`    | `QuerySQLDatabaseTool`, `InfoSQLDatabaseTool`, `ListSQLDatabaseTool`, `QuerySQLCheckerTool` (`SQLDatabaseToolkit`, over `utilities::SQLDatabase`) | SQLite; PostgreSQL with `sql-database-postgres` |
//! | `tavily`          | `TavilySearch`, `TavilyExtract`, `TavilyCrawl`, `TavilyMap` | Tavily API (`TAVILY_API_KEY`)                       |
//! | `wikipedia`       | `WikipediaQueryRun`                                       | MediaWiki API, no key                               |
//! | `wolframalpha`    | `WolframAlphaTool`                                        | Wolfram\|Alpha LLM API (`WOLFRAM_APP_ID`)           |
//!
//! Tools that act on the world (sending mail or chat messages, creating
//! events, invoking functions, starting executions) require approval by
//! default and never retry their requests.
//!
//! Document loaders, in [`document_loaders`], each a
//! `langchain_core::BaseLoader` with a streaming `lazy_load`:
//!
//! | Feature         | Loaders                                                         | Source and auth                                      |
//! |-----------------|-----------------------------------------------------------------|------------------------------------------------------|
//! | `web`           | `WebBaseLoader` (and the `WebFetcher` the web loaders share)    | Any http(s) URL; private networks refused by default |
//! | `sitemap`       | `SitemapLoader`                                                 | Sitemaps and sitemap indexes (`.xml`, `.xml.gz`)     |
//! | `recursive-url` | `RecursiveUrlLoader`                                            | Breadth-first crawl from a start URL                 |
//! | `gitbook`       | `GitbookLoader`                                                 | A GitBook page, or every page of its sitemap         |
//! | `github`        | `GithubRepoLoader`                                              | GitHub REST API (`GITHUB_ACCESS_TOKEN`, optional)    |
//! | `s3`            | `S3Loader`, `S3DirectoryLoader`                                 | S3 or S3-compatible API, SigV4 (`AWS_ACCESS_KEY_ID`, …) |
//! | `gcs`           | `GcsLoader`, `GcsDirectoryLoader`                               | Cloud Storage JSON API, Google credentials           |
//! | `azure-blob`    | `AzureBlobStorageFileLoader`, `AzureBlobStorageContainerLoader` | Azure Blob Storage, SAS or bearer token              |
//! | `youtube`       | `YoutubeLoader`                                                 | YouTube captions, unofficial innertube API, no key   |
//! | `confluence`    | `ConfluencePagesLoader`                                         | Confluence REST API, Basic (email + API token) or bearer PAT |
//! | `figma`         | `FigmaFileLoader`                                               | Figma REST API, nodes of a file (`X-Figma-Token`)    |
//! | `jira`          | `JiraProjectLoader`                                             | Jira Cloud REST API v3, Basic (email + API token) or bearer |
//! | `notion-api`    | `NotionApiLoader`                                               | Notion API 2022-06-28 (`NOTION_INTEGRATION_TOKEN`)   |
//! | `airtable`      | `AirtableLoader`                                                | Airtable Web API (`AIRTABLE_API_TOKEN`)              |
//! | `firecrawl`     | `FireCrawlLoader`                                               | Firecrawl API v1, or self-hosted (`FIRECRAWL_API_KEY`) |
//! | `assemblyai`    | `AudioTranscriptLoader`, `AudioTranscriptParagraphsLoader`, `AudioTranscriptSentencesLoader`, `AudioSubtitleLoader` | AssemblyAI API v2 (`ASSEMBLYAI_API_KEY`) |
//! | `openai-whisper`| `OpenAIWhisperAudio`                                            | OpenAI audio transcriptions, multipart (`OPENAI_API_KEY`) |
//!
//! Files from GitHub and the object stores are parsed by extension with
//! `langchain-document-loaders`; `loader-pdf`, `loader-docx`, `loader-pptx`,
//! `loader-epub` and `loader-srt` add those formats.
//!
//! Memory: [`chat_message_histories`] (`dynamodb`, `file-history`,
//! `firestore`, `postgres-history`, `upstash-redis`), plus the Upstash Redis
//! byte store in [`storage`] and model cache in [`caches`].
//! DynamoDB requests are signed with AWS Signature Version 4 (from
//! `langchain-http`), and Firestore uses the Google credentials of
//! `langchain-google-vertexai`.
//!
//! Replicate runs text models that take one prompt; `chat_models::Replicate`
//! is a chat model that flattens the conversation into that prompt, since
//! the core crate has no separate interface for plain text models.

pub mod caches;
pub mod chat_message_histories;
pub mod chat_models;
pub mod document_compressors;
pub mod document_loaders;
pub mod document_transformers;
pub mod embeddings;
pub mod indexes;
#[cfg(any(feature = "databricks", feature = "azure-ai"))]
mod oauth;
#[cfg(any(
    feature = "figma",
    feature = "google-finance",
    feature = "google-jobs",
    feature = "google-lens",
    feature = "google-places",
    feature = "google-scholar",
    feature = "google-search",
    feature = "google-trends",
    feature = "searchapi"
))]
mod pyjson;
pub mod retrievers;
pub mod storage;
pub mod tools;
#[cfg(feature = "upstash-redis")]
pub mod upstash_redis;
#[cfg(feature = "sql-database")]
pub mod utilities;
pub mod vectorstores;

#[cfg(feature = "openai-compatible")]
mod compat;
#[cfg(feature = "native")]
mod native;
#[cfg(feature = "postgres")]
mod postgres;

#[cfg(any(
    feature = "openai-compatible",
    feature = "native",
    feature = "vector-http",
    feature = "rest"
))]
pub use langchain_http::HttpConfig;
#[cfg(feature = "openai-compatible")]
pub use langchain_openai::reasoning_text;
