//! Local models served by [Ollama](https://ollama.com).

mod chat_models;
mod embeddings;
mod llms;

pub use chat_models::ChatOllama;
pub use embeddings::OllamaEmbeddings;
pub use langchain_http::HttpConfig;
pub use llms::OllamaLlm;

const PROVIDER: &str = "ollama";
const BASE_URL: &str = "http://localhost:11434";
