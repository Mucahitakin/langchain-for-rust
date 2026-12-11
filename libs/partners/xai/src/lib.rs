//! xAI (Grok) chat models.
//!
//! xAI serves OpenAI's Chat Completions API at `https://api.x.ai/v1`, so the
//! wire format comes from `langchain-openai` with a [`Compatibility`] that
//! describes the differences:
//!
//! - Reasoning models may return reasoning text in `reasoning_content`. It
//!   becomes the reasoning block described in [`Compatibility`]. Chat
//!   Completions has no field for sending (encrypted) reasoning back, so it
//!   is not sent back.
//! - `json_schema` response formats are enforced, so structured output is
//!   native.
//! - Reasoning models reject `stop`, `presence_penalty` and
//!   `frequency_penalty`; only `stop` can be set, through
//!   [`ChatRequest::stop`](langchain_core::ChatRequest::stop), and it is
//!   dropped for them as in LangChain: for models with profile data when
//!   `reasoning_output` is set, otherwise for `grok-3*`, `grok-4*` and
//!   `grok-code-fast` models.

mod chat_models;
mod profiles;

pub use chat_models::ChatXai;
pub use langchain_openai::{HttpConfig, reasoning_text};

use langchain_openai::Compatibility;

const API_KEY_VARIABLE: &str = "XAI_API_KEY";
const BASE_URL: &str = "https://api.x.ai/v1";

const COMPAT: Compatibility = Compatibility {
    provider: "xai",
    stream_chunk_timeout: true,
    reasoning_field: Some("reasoning_content"),
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // `ChatXAI.with_structured_output`: `BaseChatOpenAI`'s, with `strict`
    // dropped for function calling.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        strict_tools: false,
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    },
    ..Compatibility::openai()
};
