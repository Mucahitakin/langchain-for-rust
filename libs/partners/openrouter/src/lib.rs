//! OpenRouter chat models.
//!
//! OpenRouter serves OpenAI's Chat Completions API at
//! `https://openrouter.ai/api/v1` and routes each request to a model of
//! another provider, named like `anthropic/claude-sonnet-4.5`. The wire
//! format comes from `langchain-openai` with a [`Compatibility`] that
//! describes the differences:
//!
//! - Reasoning text arrives in a `reasoning` field. It becomes the reasoning
//!   block described in [`Compatibility`]. It is not sent back, and neither
//!   are `reasoning_details`.
//! - Whether a `json_schema` response format is enforced depends on the
//!   routed model, so structured output is not native.
//! - App attribution goes in the `HTTP-Referer` and `X-OpenRouter-Title`
//!   (also sent as `X-Title`) headers; see [`ChatOpenRouter::with_app`].
//! - Provider routing and model fallbacks are request body fields; see
//!   [`ProviderPreferences`] and [`ChatOpenRouter::with_fallback_models`].
//! - Errors may arrive inside the stream, or as `finish_reason: error`; both
//!   end the stream with an error.
//! - Media goes as `ChatOpenRouter` sends it
//!   (`langchain_openai::MediaFormat::OpenRouter`):
//!   images as `image_url`, base64 audio as `input_audio`, video as
//!   `video_url`, and a file as `file` whose `file_data` is its URL or a
//!   `data:` URL. File ids are an error.

mod chat_models;
mod profiles;

pub use chat_models::{ChatOpenRouter, ProviderPreferences};
pub use langchain_openai::{HttpConfig, reasoning_text};

use langchain_openai::{Compatibility, MediaFormat};

const API_KEY_VARIABLE: &str = "OPENROUTER_API_KEY";
const BASE_URL: &str = "https://openrouter.ai/api/v1";

const COMPAT: Compatibility = Compatibility {
    provider: "openrouter",
    native_structured_output: false,
    reasoning_field: Some("reasoning"),
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // `ChatOpenRouter` sends video as `video_url` and files as `file` with a
    // URL or `data:` URL.
    media: MediaFormat::OpenRouter,
    media_types: MEDIA_TYPES,
    // Its LangChain integration does not copy prompt cache breakpoints.
    prompt_cache_breakpoints: false,
    // `ChatOpenRouter.with_structured_output`: function calling by default,
    // JSON mode as an alias of JSON schema, whose schema is
    // `convert_to_json_schema`'s with `strict` only when asked.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        default_method: langchain_core::language_models::StructuredOutputMethod::FunctionCalling,
        parallel_tool_calls: None,
        json_mode: Some(langchain_core::language_models::StructuredOutputMethod::JsonSchema),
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

/// Images, PDF files, WAV and MP3 audio, and MP4 video; whether a model
/// takes them depends on the model.
const MEDIA_TYPES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/*",
    "application/pdf",
    "audio/wav",
    "audio/mp3",
    "video/mp4",
];
