//! Amazon Bedrock for LangChain, a port of the Python `langchain-aws`
//! package: [`ChatBedrockConverse`] (the Converse and ConverseStream APIs)
//! and [`BedrockEmbeddings`] (InvokeModel with Titan, Nova, Cohere and
//! TwelveLabs embedding models).
//!
//! Requests go to `https://bedrock-runtime.{region}.amazonaws.com`, signed
//! with AWS Signature Version 4 (service `bedrock`), or sent with a Bedrock
//! API key as a bearer token; see [`BedrockAuth`]. The region comes from
//! the model's settings, else `AWS_REGION` or `AWS_DEFAULT_REGION`.
//!
//! # Provider options
//!
//! [`ChatBedrockConverse`] reads `provider_options["bedrock_converse"]`, an
//! object of the keyword arguments `ChatBedrockConverse.invoke` and
//! `bind` take, in snake case or camel case: `additional_model_request_fields`,
//! `additional_model_response_field_paths`, `guardrail_config`,
//! `performance_config`, `service_tier`, `request_metadata`,
//! `output_config`, `response_format`, `cache_control`, `top_p`,
//! `stop_sequences`, `inference_config`, `tool_config`, `model_id`, and
//! `server_tools` (Nova system tools such as `"nova_grounding"`, or
//! `{"systemTool": ...}` objects) as `bind_tools` takes them. Other keys are
//! an error, as Python's `TypeError`.
//!
//! Content blocks the Converse API takes that have no LangChain form, such
//! as `{"cachePoint": {"type": "default"}}` or `{"guardContent": ...}`,
//! travel as non-standard blocks whose value is the Converse block.

mod auth;
pub mod bedrock;
mod bedrock_anthropic;
pub mod converse;
pub mod credentials;
mod embeddings;
pub mod eventstream;
pub mod llm;
mod llm_string;
pub mod profiles;
pub(crate) mod util;

pub use auth::{BedrockAuth, resolve_region};
pub use bedrock::ChatBedrock;
pub use converse::ChatBedrockConverse;
pub use embeddings::{
    BedrockEmbeddings, DEFAULT_MODEL as DEFAULT_EMBEDDINGS_MODEL, Media, MediaKind,
};
pub use langchain_http::HttpConfig;
pub use langchain_http::aws_sigv4::AwsCredentials;
pub use llm::BedrockLlm;
pub use util::{gpt2_num_tokens_from_messages, parse_model_provider};

/// Provider name of [`ChatBedrockConverse`], its `model_provider`
/// (`"bedrock_converse"`), and the key of its provider options.
pub const PROVIDER: &str = "bedrock_converse";

/// Name of the AWS service requests are signed for.
pub const SIGNING_SERVICE: &str = "bedrock";

/// The Bedrock runtime endpoint of `region`.
pub fn runtime_endpoint(region: &str) -> String {
    format!("https://bedrock-runtime.{region}.amazonaws.com")
}

/// The settings of a boto3 client with botocore's defaults, as LangChain
/// makes them without `timeout` or `max_retries`: 60 seconds to connect and
/// to read, and the `legacy` retry mode
/// ([`RetryPolicy::botocore_legacy`](langchain_core::utils::RetryPolicy::botocore_legacy)).
pub fn botocore_http_config(base_url: impl Into<String>) -> HttpConfig {
    let minute = std::time::Duration::from_secs(60);
    HttpConfig {
        timeout: minute,
        connect_timeout: minute,
        stream_idle_timeout: minute,
        retry: langchain_core::utils::RetryPolicy::botocore_legacy(),
        ..HttpConfig::new(base_url)
    }
}
