//! Agents, plus one import for the core and the provider crates.
//!
//! Providers are optional features: `openai` (which includes Azure OpenAI),
//! `anthropic`, `cohere` (chat, embeddings and reranking), `ollama`, `google-genai`,
//! `google-vertexai` (Gemini on Vertex AI), `mistralai`, `groq`, `xai`,
//! `deepseek`, `openrouter`, the `pinecone`, `qdrant`, `redis`, `weaviate`
//! and `mongodb` (Atlas Vector Search) vector stores, `document-loaders`,
//! `mcp` for tools of MCP servers, and `community` for every integration of
//! `langchain-community` (Fireworks, Together AI, Perplexity, DeepInfra,
//! Moonshot, Novita AI, Baseten, llama.cpp, Hugging Face, IBM watsonx.ai,
//! Writer, Replicate, and the Voyage AI and Jina AI embeddings and rerankers,
//! plus the local BM25 retriever, HNSW vector store and SQLite record manager,
//! the pgvector, Chroma, Milvus, Elasticsearch and OpenSearch vector
//! stores, the file, PostgreSQL, Upstash Redis, DynamoDB and Firestore chat
//! message histories, the Upstash Redis store and cache, and the arXiv,
//! Tavily and Vespa retrievers). `redis` also brings the Redis chat message
//! history, byte store and model cache; the in-memory history and
//! `WithMessageHistory` are in [`core::chat_history`].
//!
//! [`retrievers`] adds the retrievers that need a chat model or a text
//! splitter, such as `MultiQueryRetriever`, `ParentDocumentRetriever` and
//! `SelfQueryRetriever` (whose prompt and filter parser are in
//! [`query_constructor`]), and LLM and embeddings compressors; the
//! indexing API is [`indexing`]. [`output_parsers`] adds the parsers that
//! ask a model to repair a reply, such as `OutputFixingParser`.

pub mod agents;
pub mod chat_models;
#[cfg(feature = "community")]
pub mod document_transformers;
pub mod embeddings;
pub mod output_parsers;
pub mod query_constructor;
pub mod retrievers;

pub mod trim;

pub use agents::{create_agent, create_agent_from};
pub use chat_models::init_chat_model;
pub use embeddings::init_embeddings;
pub use retrievers::MultiQueryRetriever;
#[cfg(feature = "text-splitters")]
pub use retrievers::ParentDocumentRetriever;
pub use trim::{Trim, TrimStrategy, trim_messages};

pub use langchain_core as core;
pub use langchain_core::*;
pub use langgraph;

#[cfg(feature = "anthropic")]
pub use langchain_anthropic as anthropic;
#[cfg(feature = "cohere")]
pub use langchain_cohere as cohere;
#[cfg(feature = "community")]
pub use langchain_community as community;
#[cfg(feature = "deepseek")]
pub use langchain_deepseek as deepseek;
#[cfg(feature = "document-loaders")]
pub use langchain_document_loaders as document_loaders;
#[cfg(feature = "google-genai")]
pub use langchain_google_genai as google_genai;
#[cfg(feature = "google-vertexai")]
pub use langchain_google_vertexai as google_vertexai;
#[cfg(feature = "groq")]
pub use langchain_groq as groq;
#[cfg(feature = "mcp")]
pub mod mcp;
#[cfg(feature = "mistralai")]
pub use langchain_mistralai as mistralai;
#[cfg(feature = "mongodb")]
pub use langchain_mongodb as mongodb;
#[cfg(feature = "ollama")]
pub use langchain_ollama as ollama;
#[cfg(feature = "openai")]
pub use langchain_openai as openai;
#[cfg(feature = "openrouter")]
pub use langchain_openrouter as openrouter;
#[cfg(feature = "pinecone")]
pub use langchain_pinecone as pinecone;
#[cfg(feature = "qdrant")]
pub use langchain_qdrant as qdrant;
#[cfg(feature = "redis")]
pub use langchain_redis as redis;
#[cfg(feature = "text-splitters")]
pub use langchain_text_splitters as text_splitters;
#[cfg(feature = "weaviate")]
pub use langchain_weaviate as weaviate;
#[cfg(feature = "xai")]
pub use langchain_xai as xai;
