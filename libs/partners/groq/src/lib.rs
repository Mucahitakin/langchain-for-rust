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
    ..Compatibility::openai()
};
