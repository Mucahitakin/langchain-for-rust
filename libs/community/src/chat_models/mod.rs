//! Chat models, one module per integration. Each module is behind the
//! feature of the same name.

#[cfg(feature = "azure-ai")]
pub mod azure_ai;

/// The OpenAI SDK's defaults when a client gets no `timeout`
/// (`DEFAULT_TIMEOUT`: 600 s, 5 s to connect) and its retries.
#[cfg(any(feature = "azure-ai", feature = "baseten"))]
pub(crate) fn openai_sdk_default_timeouts(
    base_url: impl Into<String>,
) -> langchain_http::HttpConfig {
    let read = std::time::Duration::from_secs(600);
    langchain_http::HttpConfig {
        timeout: read,
        connect_timeout: std::time::Duration::from_secs(5),
        stream_idle_timeout: read,
        ..langchain_openai::sdk_http_config(base_url)
    }
}
#[cfg(feature = "azure-ai")]
mod azure_identity;
#[cfg(feature = "baseten")]
pub mod baseten;
#[cfg(feature = "cerebras")]
pub mod cerebras;
#[cfg(feature = "databricks")]
pub mod databricks;
#[cfg(feature = "databricks")]
mod databricks_auth;
#[cfg(feature = "deepinfra")]
pub mod deepinfra;
#[cfg(feature = "fireworks")]
pub mod fireworks;
#[cfg(feature = "huggingface")]
pub mod huggingface;
#[cfg(feature = "ibm")]
pub mod ibm;
#[cfg(feature = "litellm")]
pub mod litellm;
#[cfg(feature = "llamacpp")]
pub mod llamacpp;
#[cfg(feature = "moonshot")]
pub mod moonshot;
#[cfg(feature = "novita")]
pub mod novita;
#[cfg(feature = "nvidia")]
pub mod nvidia;
#[cfg(feature = "perplexity")]
pub mod perplexity;
#[cfg(feature = "replicate")]
pub mod replicate;
#[cfg(feature = "together")]
pub mod together;
#[cfg(feature = "writer")]
pub mod writer;

#[cfg(feature = "azure-ai")]
pub use azure_ai::AzureAiOpenAiApiChatModel;
#[cfg(feature = "baseten")]
pub use baseten::ChatBaseten;
#[cfg(feature = "cerebras")]
pub use cerebras::ChatCerebras;
#[cfg(feature = "databricks")]
pub use databricks::ChatDatabricks;
#[cfg(feature = "deepinfra")]
pub use deepinfra::ChatDeepInfra;
#[cfg(feature = "fireworks")]
pub use fireworks::{ChatFireworks, with_prompt_cache_affinity};
#[cfg(feature = "huggingface")]
pub use huggingface::ChatHuggingFace;
#[cfg(feature = "ibm")]
pub use ibm::{
    ChatWatsonx, CpdCredentials, WatsonxAuth, WatsonxCredentials, WatsonxScope, WatsonxVerify,
    api_key_from_env, aws_token_url, is_cloud_url, service_url_from_env,
};
#[cfg(feature = "litellm")]
pub use litellm::ChatLiteLLM;
#[cfg(feature = "llamacpp")]
pub use llamacpp::ChatLlamaCpp;
#[cfg(feature = "moonshot")]
pub use moonshot::{ChatMoonshot, MoonshotRegion};
#[cfg(feature = "novita")]
pub use novita::ChatNovitaAi;
#[cfg(feature = "nvidia")]
pub use nvidia::ChatNvidia;
#[cfg(feature = "perplexity")]
pub use perplexity::ChatPerplexity;
#[cfg(feature = "replicate")]
pub use replicate::Replicate;
#[cfg(feature = "together")]
pub use together::ChatTogetherAi;
#[cfg(feature = "writer")]
pub use writer::ChatWriter;
