//! Local models served by [Ollama](https://ollama.com).

mod chat_models;
mod embeddings;

pub use chat_models::ChatOllama;
pub use embeddings::OllamaEmbeddings;
pub use langchain_http::HttpConfig;

const PROVIDER: &str = "ollama";
const BASE_URL: &str = "http://localhost:11434";
