//! Cloudflare integrations, like the Python package `langchain-cloudflare`.
//!
//! | Type                               | What it is                                              | Python class                       |
//! |------------------------------------|---------------------------------------------------------|------------------------------------|
//! | [`ChatCloudflareWorkersAI`]        | Workers AI chat model (tools, structured output, streaming) | `ChatCloudflareWorkersAI`      |
//! | [`CloudflareWorkersAIEmbeddings`]  | Workers AI text embeddings, sent in batches             | `CloudflareWorkersAIEmbeddings`    |
//! | [`CloudflareWorkersAIReranker`]    | Workers AI reranker (`@cf/baai/bge-reranker-base`)      | `CloudflareWorkersAIReranker`      |
//! | [`CloudflareVectorize`]            | Vectorize vector store, texts kept in a D1 table        | `CloudflareVectorize`              |
//! | [`CloudflareAISearchRetriever`]    | AI Search (AutoRAG) retriever                           | `CloudflareAISearchRetriever`      |
//! | [`D1Database`]                     | The D1 query API that [`CloudflareVectorize`] uses      | (SQLAlchemy D1 dialect in Python)  |
//! | [`CloudflareBrowserRunLoader`]     | Browser Run pages (markdown, content, scrape, crawl) as documents | `CloudflareBrowserRunLoader` |
//! | [`CloudflareBrowserRunTool`]       | Browser Run as a tool (markdown, JSON, links, screenshot, PDF, snapshot, accessibility tree) | `CloudflareBrowserRunTool` |
//!
//! Everything talks to the Cloudflare REST API (`https://api.cloudflare.com/client/v4`)
//! through `langchain-http`: TLS, no redirects, deadlines, bounded replies,
//! and API tokens sent as `Authorization: Bearer …`, kept in
//! [`SecretString`](langchain_core::SecretString)s and removed from errors.
//! The base URL of every [`HttpConfig`] here is that API root; account ids,
//! models and index names are added to the path.
//!
//! AI Gateway routing works as in Python since the unification of Workers
//! AI and AI Gateway: the same endpoint, with a `cf-aig-gateway-id` header
//! (see [`AiGateway`]).
//!
//! # Environment variables
//!
//! | Variable                     | Used by                                          |
//! |------------------------------|--------------------------------------------------|
//! | `CF_ACCOUNT_ID`              | everything                                       |
//! | `CF_API_TOKEN`, `CF_AI_API_TOKEN` | Browser Run loader and tool (first one set)  |
//! | `CF_AI_API_TOKEN`            | chat model, embeddings, reranker                 |
//! | `AI_GATEWAY`                 | chat model, embeddings, reranker (optional)      |
//! | `CF_API_TOKEN`               | Vectorize and D1 (global token), AI Search fallback |
//! | `CF_VECTORIZE_API_TOKEN`     | Vectorize (token scoped to Vectorize)            |
//! | `CF_D1_API_TOKEN`            | D1 (token scoped to D1)                          |
//! | `CF_D1_DATABASE_ID`          | Vectorize text storage (optional)                |
//! | `CF_AI_SEARCH_API_TOKEN`     | AI Search                                        |
//! | `CF_AI_SEARCH_INSTANCE_NAME` | AI Search                                        |
//! | `CF_AI_SEARCH_NAMESPACE`     | AI Search (`default` unless set)                 |
//!
//! # Not ported
//!
//! Workers bindings (`env.AI`, `env.VECTORIZE`, `env.D1`) exist only inside
//! Python Workers, so every type here uses the REST API. The Browser Run
//! Worker binding (`env.BROWSER`, its `quickAction()`) is one of them: the
//! Browser Run loader and tool use the REST endpoints, which cover every
//! mode (the binding has no crawl). The decision and extraction models of
//! the Python package are not part of this crate.

mod ai_search;
mod browser_run;
mod chat_models;
mod common;
pub mod d1;
mod embeddings;
mod rerank;
mod vectorize;

pub use ai_search::{
    AI_SEARCH_DEFAULT_K, AI_SEARCH_MAX_NUM_RESULTS, AiSearchOptions, CloudflareAISearchRetriever,
};
pub use browser_run::{
    BrowserRunLoaderMode, BrowserRunOptions, BrowserRunToolMode, CloudflareBrowserRunLoader,
    CloudflareBrowserRunTool, DEFAULT_REQUEST_TIMEOUT,
};
pub use chat_models::{AiGateway, ChatCloudflareWorkersAI, EndpointFormat};
pub use d1::D1Database;
pub use embeddings::CloudflareWorkersAIEmbeddings;
pub use langchain_http::HttpConfig;
pub use rerank::CloudflareWorkersAIReranker;
pub use vectorize::{
    AddOptions, CloudflareVectorize, DeleteOptions, IndexConfig, ReturnMetadata, SearchOptions,
    VectorizeCredentials,
};

/// Root of the Cloudflare REST API, the default base URL of every client.
pub const API_BASE_URL: &str = "https://api.cloudflare.com/client/v4";

/// Environment variable with the account id.
pub const ACCOUNT_ID_VARIABLE: &str = "CF_ACCOUNT_ID";
/// Environment variable with the Workers AI token.
pub const AI_API_TOKEN_VARIABLE: &str = "CF_AI_API_TOKEN";
/// Environment variable with an AI Gateway id.
pub const AI_GATEWAY_VARIABLE: &str = "AI_GATEWAY";
/// Environment variable with a token for all Cloudflare services.
pub const API_TOKEN_VARIABLE: &str = "CF_API_TOKEN";
/// Environment variable with a token scoped to Vectorize.
pub const VECTORIZE_API_TOKEN_VARIABLE: &str = "CF_VECTORIZE_API_TOKEN";
/// Environment variable with a token scoped to D1.
pub const D1_API_TOKEN_VARIABLE: &str = "CF_D1_API_TOKEN";
/// Environment variable with the D1 database id.
pub const D1_DATABASE_ID_VARIABLE: &str = "CF_D1_DATABASE_ID";
