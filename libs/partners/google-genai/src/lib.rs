//! Google Gemini chat models and embeddings, through the Gemini Developer API.

mod chat_models;
mod embeddings;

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
    pub use crate::chat_models::response::WireResponse as GeminiResponse;
    pub use crate::chat_models::stream::Decoder as GeminiStreamDecoder;
}

pub use chat_models::ChatGoogleGenerativeAi;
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
fn client(api_key: &SecretString, config: HttpConfig) -> Result<HttpClient> {
    HttpClient::new(PROVIDER, config)?.with_secret("x-goog-api-key", "", api_key)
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
