//! Mistral AI chat models and embeddings.
//!
//! Mistral's API is close to OpenAI's Chat Completions, so the wire format
//! comes from `langchain-openai` with a [`Compatibility`] that describes the
//! differences.

mod chat_models;
mod embeddings;
mod profiles;

pub use chat_models::ChatMistralAi;
pub use embeddings::MistralAiEmbeddings;
pub use langchain_openai::HttpConfig;

use std::borrow::Cow;

use langchain_openai::Compatibility;
use sha2::{Digest, Sha256};

const API_KEY_VARIABLE: &str = "MISTRAL_API_KEY";
const BASE_URL: &str = "https://api.mistral.ai/v1";
const TOOL_CALL_ID_LEN: usize = 9;

const COMPAT: Compatibility = Compatibility {
    provider: "mistralai",
    legacy_max_tokens: true,
    // Mistral reports usage in the last chunk without being asked.
    stream_usage_option: false,
    tool_message_names: true,
    tool_call_ids: Some(tool_call_id),
    // `ChatMistralAI.bind_tools` passes `"any"` and `"required"` on as they are.
    any_choice: "any",
    // Mistral has `json_schema`, but whether it is enforced depends on the model.
    native_structured_output: false,
    message_names: false,
    // Its LangChain integration sends no tool extras.
    tool_extras: &[],
    // Images only, as before; its LangChain integration sends them as
    // `image_url` parts.
    media_types: langchain_openai::IMAGE_MEDIA_TYPES,
    // Its LangChain integration does not copy prompt cache breakpoints.
    prompt_cache_breakpoints: false,
    // `ChatMistralAI.with_structured_output`: `tool_choice="any"`, `strict`
    // dropped, and JSON schema always strict.
    structured_output: langchain_core::language_models::StructuredOutputStyle {
        tool_choice: langchain_core::language_models::StructuredToolChoice::Any,
        parallel_tool_calls: None,
        strict_tools: false,
        strict_schema: false,
        forced_strict: Some(true),
        strict_rejected_with_json_mode: false,
        openai_refusals: false,
        ..langchain_core::language_models::StructuredOutputStyle::BASE_OPENAI
    },
    // Its LangChain integration converts v1 content itself and sends no
    // refusal parts.
    refusal_parts: false,
    // `_convert_message_to_mistral_chat_message`: tool calls without a
    // type, arguments from `json.dumps(args, ensure_ascii=False)` (the
    // default), `""` as the content of a message with tool calls, and
    // `prefix` passed on.
    assistant_tool_call_type: false,
    omit_empty_tool_call_ids: true,
    empty_content_with_tool_calls: true,
    assistant_kwargs: &["prefix"],
    // Magistral's `thinking` and citations' `reference` chunks.
    typed_content_lists: true,
    // `completion_with_retry` always sets `stream`.
    explicit_stream_false: true,
    ..Compatibility::openai()
};

/// `_convert_tool_call_id_to_mistral_compatible`: Mistral accepts only ids
/// of 9 ASCII letters and digits. Others (for example after falling back from
/// another provider) become the first 9 base-62 digits of their SHA-256, so a
/// call and its result still map to the same id, the one LangChain sends.
fn tool_call_id(id: &str) -> Cow<'_, str> {
    // `re.match(r"^[a-zA-Z0-9]{9}$")`: `$` also matches before a final newline.
    let body = id.strip_suffix('\n').unwrap_or(id);
    if body.len() == TOOL_CALL_ID_LEN && body.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Cow::Borrowed(id);
    }
    const ALPHABET: &[u8; 62] = b"0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut number: Vec<u8> = Sha256::digest(id.as_bytes()).to_vec();
    // Base-62 digits, least significant first, by long division.
    let mut digits = Vec::new();
    while number.iter().any(|&b| b != 0) {
        let mut remainder = 0u32;
        for byte in &mut number {
            let value = (remainder << 8) | u32::from(*byte);
            // `value / 62 < 256`, as `remainder < 62`.
            *byte = u8::try_from(value / 62).unwrap_or(u8::MAX);
            remainder = value % 62;
        }
        digits.push(ALPHABET[remainder as usize]);
    }
    if digits.is_empty() {
        digits.push(ALPHABET[0]);
    }
    let encoded: String = digits.iter().rev().map(|&b| char::from(b)).collect();
    if encoded.len() >= TOOL_CALL_ID_LEN {
        Cow::Owned(encoded[..TOOL_CALL_ID_LEN].to_owned())
    } else {
        Cow::Owned(format!("{encoded:0>9}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_foreign_tool_call_ids() {
        assert!(matches!(tool_call_id("aB3dE6gH9"), Cow::Borrowed("aB3dE6gH9")));
        for foreign in ["call_abc123", "toolu_01A", "", "aB3dE6gH-", "ab3de6gh9ü"] {
            let mapped = tool_call_id(foreign);
            assert_eq!(mapped.len(), TOOL_CALL_ID_LEN);
            assert!(mapped.bytes().all(|b| b.is_ascii_alphanumeric()), "{mapped}");
            assert_eq!(mapped, tool_call_id(foreign));
        }
        assert_ne!(tool_call_id("call_1"), tool_call_id("call_2"));
        // The ids LangChain's `_convert_tool_call_id_to_mistral_compatible`
        // gives (sha256, base 62, first 9 digits).
        assert_eq!(tool_call_id("call_abc123"), "eyvxv1det");
        assert_eq!(tool_call_id("toolu_01A"), "lw18Z8xDZ");
        assert_eq!(tool_call_id(""), "RZwTDmWjE");
        assert_eq!(tool_call_id("aB3dE6gH9\n"), "aB3dE6gH9\n");
    }
}
