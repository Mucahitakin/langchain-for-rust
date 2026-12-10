//! Groq chat models.
//!
//! Groq serves OpenAI's Chat Completions API at
//! `https://api.groq.com/openai/v1`, so the wire format comes from
//! `langchain-openai` with a [`Compatibility`] that describes the
//! differences:
//!
//! - Reasoning models return their reasoning in a `reasoning` field (GPT-OSS
//!   by default, others with [`ReasoningFormat::Parsed`]). It becomes the
//!   reasoning block described in [`Compatibility`] and is not sent back.
//! - `json_schema` response formats exist but are enforced only on some
//!   models, so [`ChatModel::supports_native_structured_output`] is `false`.
//! - Groq rejects `logprobs`, `logit_bias`, `n` other than 1 and message
//!   `name` fields; none of them are sent.
//!
//! [`ChatModel::supports_native_structured_output`]: langchain_core::ChatModel::supports_native_structured_output

mod chat_models;
mod profiles;

pub use chat_models::{ChatGroq, ReasoningFormat};
pub use langchain_openai::{HttpConfig, reasoning_text};

use langchain_openai::Compatibility;

const API_KEY_VARIABLE: &str = "GROQ_API_KEY";
const BASE_URL: &str = "https://api.groq.com/openai/v1";

const COMPAT: Compatibility = Compatibility {
    provider: "groq",
    native_structured_output: false,
    reasoning_field: Some("reasoning"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // Its LangChain integration does not copy prompt cache breakpoints.
    prompt_cache_breakpoints: false,
    // `ChatGroq.with_structured_output`: the tool named in `tool_choice`, no
    // `parallel_tool_calls`, and `strict` only for JSON schema, where
    // `strict=true` counts only on the models that take it (see `ChatGroq`).
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        default_method: langchain_core::language_models::StructuredOutputMethod::FunctionCalling,
        parallel_tool_calls: None,
        strict_tools: false,
        strict_schema: true,
        openai_response_format: false,
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        ..langchain_core::language_models::StructuredOutputStyle::OPENAI
    },
    schema_strict: None,
    // Its LangChain integration converts v1 content itself and sends no
    // refusal parts.
    refusal_parts: false,
    ..Compatibility::openai()
};
