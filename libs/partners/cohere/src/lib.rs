//! Cohere chat models, embeddings and reranking, like `@langchain/cohere`.
//!
//! - [`ChatCohere`]: the v2 Chat API (`/v2/chat`), with tools, streaming,
//!   structured output and grounded answers with citations.
//! - [`CohereEmbeddings`]: the v2 Embed API (`/v2/embed`). Documents are
//!   embedded as `search_document` and queries as `search_query`.
//! - [`CohereRerank`]: the v2 Rerank API (`/v2/rerank`). It is a
//!   [`Reranker`](langchain_core::Reranker) and so a
//!   [`DocumentCompressor`](langchain_core::DocumentCompressor), for
//!   [`ContextualCompressionRetriever`](langchain_core::ContextualCompressionRetriever).
//!
//! The key comes from `CO_API_KEY`, or else `COHERE_API_KEY`.
//!
//! # Provider options
//!
//! [`ChatRequest::provider_options`](langchain_core::ChatRequest::provider_options)
//! under the key `"cohere"` may hold an object with these fields, sent as given:
//!
//! - [`DOCUMENTS`] (`"documents"`): documents to ground the answer in, an
//!   array of strings or of `{"id": ..., "data": {...}}` objects. Build one
//!   from [`Document`]s with [`documents`].
//! - [`CITATION_OPTIONS`] (`"citation_options"`): an object such as
//!   `{"mode": "ACCURATE"}`.
//! - [`SAFETY_MODE`] (`"safety_mode"`): `"CONTEXTUAL"`, `"STRICT"` or `"OFF"`.
//! - [`THINKING`] (`"thinking"`): an object such as
//!   `{"type": "enabled", "token_budget": 1000}`.
//!
//! A field of the wrong type fails the request before it is sent.
//!
//! # Provider blocks
//!
//! Parts of a reply without a provider-neutral form become
//! [`ContentBlock::Provider`] blocks
//! of provider `"cohere"`, with a `type` field: `"thinking"` (sent back),
//! `"tool_plan"` (the model's plan before calling tools, sent back), and
//! `"citations"` (spans of the answer with their sources, not sent back).
//! Read them with [`citations`] and [`tool_plan`].

mod chat_models;
mod embeddings;
mod rerank;

pub use chat_models::ChatCohere;
pub use embeddings::{CohereEmbeddings, InputType, Truncate};
pub use langchain_http::HttpConfig;
pub use rerank::CohereRerank;

use langchain_core::{AiMessage, ContentBlock, Document, Error, Result, SecretString};
use serde_json::{Map, Value, json};

/// Provider name, also the key of this crate's entry in the provider options.
pub const PROVIDER: &str = "cohere";
/// Provider option with documents to ground the answer in.
pub const DOCUMENTS: &str = "documents";
/// Provider option with the citation settings.
pub const CITATION_OPTIONS: &str = "citation_options";
/// Provider option with the safety mode.
pub const SAFETY_MODE: &str = "safety_mode";
/// Provider option with the thinking settings.
pub const THINKING: &str = "thinking";

const API_KEY_VARIABLES: [&str; 2] = ["CO_API_KEY", "COHERE_API_KEY"];
const BASE_URL: &str = "https://api.cohere.com";

/// Reads the key from `CO_API_KEY`, or else `COHERE_API_KEY`.
fn api_key_from_env() -> Result<SecretString> {
    API_KEY_VARIABLES.iter().find_map(|name| SecretString::from_env(name).ok()).ok_or_else(|| {
        Error::Config(format!(
            "environment variable {} (or {}) is not set",
            API_KEY_VARIABLES[0], API_KEY_VARIABLES[1]
        ))
    })
}

fn client(config: HttpConfig, api_key: &SecretString) -> Result<langchain_http::HttpClient> {
    langchain_http::HttpClient::new(PROVIDER, config)?
        .with_header("x-client-name", "langchain-rust")?
        .with_secret("authorization", "Bearer ", api_key)
}

/// Turns documents into the value of the [`DOCUMENTS`] provider option. Each
/// becomes `{"id": ..., "data": {"text": ..., <metadata>}}`; the id is the
/// document's own, or `doc_<position>`. Metadata values that are not strings
/// are sent as JSON text, as the API expects string fields.
pub fn documents(documents: &[Document]) -> Value {
    let items = documents
        .iter()
        .enumerate()
        .map(|(i, document)| {
            let mut data = Map::new();
            for (key, value) in &document.metadata {
                let value = value.as_str().map_or_else(|| value.to_string(), str::to_owned);
                data.insert(key.clone(), value.into());
            }
            data.insert("text".into(), document.page_content.clone().into());
            let id = document.id.clone().unwrap_or_else(|| format!("doc_{i}"));
            json!({"id": id, "data": data})
        })
        .collect();
    Value::Array(items)
}

fn provider_block<'a>(message: &'a AiMessage, kind: &str) -> impl Iterator<Item = &'a Value> {
    message.content.iter().filter_map(move |block| match block {
        ContentBlock::Provider { provider, data }
            if provider == PROVIDER && data.get("type").and_then(Value::as_str) == Some(kind) =>
        {
            Some(data)
        }
        _ => None,
    })
}

/// The citations of a reply: objects with `start`, `end`, `text` and
/// `sources`, where each source names the document or tool call it came from.
pub fn citations(message: &AiMessage) -> Vec<&Value> {
    provider_block(message, "citations")
        .filter_map(|data| data.get("citations")?.as_array())
        .flatten()
        .collect()
}

/// The plan the model wrote before calling tools, if any.
pub fn tool_plan(message: &AiMessage) -> Option<&str> {
    provider_block(message, "tool_plan").find_map(|data| data.get("tool_plan")?.as_str())
}
