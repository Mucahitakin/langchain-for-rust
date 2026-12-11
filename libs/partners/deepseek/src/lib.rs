//! DeepSeek chat models.
//!
//! DeepSeek serves OpenAI's Chat Completions API at
//! `https://api.deepseek.com/v1`, so the wire format comes from
//! `langchain-openai` with a [`Compatibility`] that describes the
//! differences:
//!
//! - The output cap is `max_tokens`.
//! - Thinking models (such as `deepseek-reasoner`) return their chain of
//!   thought in `reasoning_content`. It becomes the reasoning block described
//!   in [`Compatibility`] and is sent back in later assistant messages:
//!   DeepSeek needs it to continue a conversation with tools and ignores it
//!   otherwise.
//! - There is no `json_schema` response format. An output schema is sent as
//!   JSON mode (`json_object`) with the schema in a system message, and
//!   [`ChatModel::supports_native_structured_output`] is `false`.
//! - The API takes text only, so [`ChatModel::supports_media`] is `false`.
//! - A multimodal tool result is sent as one string, the JSON of its content
//!   parts, as `ChatDeepSeek` sends it.
//! - `finish_reason: insufficient_system_resource` is a retryable error.
//! - A request with `strict: true` (from `bind_tools(strict=True)` or
//!   `with_structured_output(strict=True)`) goes to DeepSeek's beta endpoint,
//!   `https://api.deepseek.com/beta`, when the model uses the default base
//!   URL, as `ChatDeepSeek` does.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output
//! [`ChatModel::supports_media`]: langchain_core::ChatModel::supports_media

mod chat_models;
mod profiles;

pub use chat_models::ChatDeepSeek;
pub use langchain_openai::{HttpConfig, reasoning_text};

use langchain_openai::Compatibility;

const API_KEY_VARIABLE: &str = "DEEPSEEK_API_KEY";
/// LangChain's `DEFAULT_API_BASE`.
const BASE_URL: &str = "https://api.deepseek.com/v1";
/// LangChain's `DEFAULT_BETA_API_BASE`: requests with `strict` tools go
/// there when the model uses [`BASE_URL`].
const BETA_BASE_URL: &str = "https://api.deepseek.com/beta";

const COMPAT: Compatibility = Compatibility {
    provider: "deepseek",
    legacy_max_tokens: true,
    native_structured_output: false,
    json_schema: false,
    reasoning_field: Some("reasoning_content"),
    echo_reasoning: true,
    // `ChatDeepSeek` sends the parts of a multimodal tool result as a JSON string.
    tool_content_as_json: true,
    // `ChatDeepSeek.with_structured_output`: `BaseChatOpenAI`'s, with JSON
    // schema turned into function calling.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        json_schema: Some(langchain_core::language_models::StructuredOutputMethod::FunctionCalling),
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    },
    stream_chunk_timeout: true,
    ..Compatibility::openai()
};
