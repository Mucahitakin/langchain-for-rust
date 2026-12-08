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
//!   [`ChatRequest::stop`](langchain_core::ChatRequest::stop), so leave it
//!   empty for them.

mod chat_models;

pub use chat_models::ChatXai;
pub use langchain_openai::{HttpConfig, reasoning_text};

use langchain_openai::Compatibility;

const API_KEY_VARIABLE: &str = "XAI_API_KEY";
const BASE_URL: &str = "https://api.x.ai/v1";

const COMPAT: Compatibility = Compatibility {
    provider: "xai",
    reasoning_field: Some("reasoning_content"),
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    ..Compatibility::openai()
};
