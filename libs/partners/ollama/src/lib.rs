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

/// The `ollama` client's settings for `base_url`, as LangChain's Ollama
/// classes create it: no retries and no timeout (`httpx` with
/// `timeout=None`; here about a century).
pub fn http_config(base_url: impl Into<String>) -> HttpConfig {
    let never = std::time::Duration::from_secs(100 * 365 * 24 * 60 * 60);
    HttpConfig {
        timeout: never,
        connect_timeout: never,
        stream_idle_timeout: never,
        retry: langchain_core::utils::RetryPolicy::none(),
        ..HttpConfig::new(base_url)
    }
}
