//! Google Gemini chat models and embeddings, through the Gemini Developer API.
//!
//! # Multimodal content
//!
//! Image, audio, video, file and plain-text blocks of user messages (and of
//! tool results, whose data blocks go in parts of their own before the
//! function response) are sent as LangChain's `ChatGoogleGenerativeAI` sends
//! them: a file id, or a URL Gemini fetches itself (`gs://`, YouTube, the
//! Files API), as `fileData`; base64 data as `inlineData`, with the MIME type
//! guessed from the data when it is missing. Any other URL is downloaded
//! before the request, as LangChain does (`requests.get`, redirects followed,
//! an HTTP error fails the call), and its bytes go as `inlineData` (MIME type
//! from the block, else the URL's extension, else the bytes); a `data:` URL
//! goes as `inlineData`. A block with no usable source, such as a
//! plain-text block with only text, fails the request with
//! [`Error::InvalidInput`], as in LangChain.
//!
//! # Generation settings
//!
//! [`GeminiSettings`] holds what a provider-neutral request has no field for:
//! `top_p`, `top_k`, `seed`, `n`, penalties, `response_modalities`,
//! `media_resolution`, `safety_settings`, `cached_content` and built-in tools
//! (`google_search`, `code_execution`, `url_context`, ...). Set them with
//! [`ChatGoogleGenerativeAi::with_settings`], or per call as an object under
//! `"google_genai"` in
//! [`ChatRequest::provider_options`](langchain_core::ChatRequest::provider_options).
//!
//! Replies read code execution as `code_interpreter` server tool calls and
//! results, inline images and audio as data blocks, and grounding metadata
//! into `response_metadata["grounding_metadata"]` and citations on the first
//! text block, as LangChain does.

mod chat_models;
mod embeddings;
mod profiles;

/// The Gemini wire format, for other endpoints that serve it, such as
/// Vertex AI (`langchain-google-vertexai`).
///
/// [`ChatGoogleGenerativeAi`] is built from these pieces: a
/// [`GeminiRequest`](crate::gemini::GeminiRequest) is the JSON body of
/// `generateContent` and `streamGenerateContent`, a
/// [`GeminiResponse`](crate::gemini::GeminiResponse) reads a complete reply,
/// and a [`GeminiStreamDecoder`](crate::gemini::GeminiStreamDecoder) reads the
/// server-sent events of a stream. Each takes the name of the provider, which
/// names the block of raw reply parts (thought signatures included) that is
/// sent back in later turns.
pub mod gemini {
    pub use crate::chat_models::request::WireRequest as GeminiRequest;
    pub use crate::chat_models::request::{Downloads, vertex_gcs_uris};
    pub use crate::chat_models::response::WireResponse as GeminiResponse;
    pub use crate::chat_models::settings::GeminiSettings;
    pub use crate::chat_models::stream::Decoder as GeminiStreamDecoder;

    /// Whether Gemini takes inline data of this MIME type: images, audio,
    /// video, PDF and plain text (`image/*` stands for an image given by URL).
    pub fn supports_media(media_type: &str) -> bool {
        ["image/", "audio/", "video/"].iter().any(|p| media_type.starts_with(p))
            || matches!(media_type, "application/pdf" | "text/plain")
    }
}

pub use chat_models::{ChatGoogleGenerativeAi, GeminiSettings, ThinkingLevel};
pub use embeddings::{GoogleGenerativeAiEmbeddings, TaskType};
pub use langchain_http::HttpConfig;

use langchain_core::{Error, Result, SecretString};
use langchain_http::HttpClient;

const PROVIDER: &str = "google_genai";
const API_KEY_VARIABLE: &str = "GOOGLE_API_KEY";
const FALLBACK_API_KEY_VARIABLE: &str = "GEMINI_API_KEY";
const BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";
const MAX_MODEL_NAME_CHARS: usize = 256;

/// The key goes in a header: one in the query string would end up in proxy and server logs.
/// The google-genai SDK encodes bodies with `json.dumps`, which writes `NaN`
/// and the infinities.
fn client(api_key: &SecretString, config: HttpConfig) -> Result<HttpClient> {
    HttpClient::new(PROVIDER, config)?.with_allow_nan(true).with_secret(
        "x-goog-api-key",
        "",
        api_key,
    )
}

fn api_key_from_env() -> Result<SecretString> {
    SecretString::from_env(API_KEY_VARIABLE)
        .or_else(|_| SecretString::from_env(FALLBACK_API_KEY_VARIABLE))
        .map_err(|_| {
            Error::Config(format!(
                "environment variable {API_KEY_VARIABLE} or {FALLBACK_API_KEY_VARIABLE} is not set"
            ))
        })
}

/// Returns the bare model name. The name becomes part of the URL path, so
/// anything that could add segments or a query is rejected.
fn model_name(model: impl Into<String>) -> Result<String> {
    let model = model.into();
    let bare = model.strip_prefix("models/").unwrap_or(&model);
    let valid = !bare.is_empty()
        && bare.len() <= MAX_MODEL_NAME_CHARS
        && bare.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
        && bare.chars().any(|c| c.is_ascii_alphanumeric());
    if !valid {
        return Err(Error::Config(
            "model name may only contain ASCII letters, digits, `.`, `-` and `_`".into(),
        ));
    }
    Ok(bare.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_names_cannot_change_the_path() {
        assert_eq!(model_name("models/gemini-3.8-flash").unwrap(), "gemini-3.8-flash");
        assert_eq!(model_name("gemini_x.1").unwrap(), "gemini_x.1");
        for bad in ["", "models/", "a/b", "../x", "..", "m?key=1", "m:x", "m#", "m n", "ğ"] {
            assert!(model_name(bad).is_err(), "{bad}");
        }
    }
}
