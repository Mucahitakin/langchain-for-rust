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
    ..Compatibility::openai()
};

/// Mistral accepts only ids of 9 ASCII letters and digits. Ids it wrote itself
/// already are; others (for example after falling back from another provider)
/// are hashed, so a call and its result still map to the same id.
fn tool_call_id(id: &str) -> Cow<'_, str> {
    if id.len() == TOOL_CALL_ID_LEN && id.bytes().all(|b| b.is_ascii_alphanumeric()) {
        return Cow::Borrowed(id);
    }
    const ALPHABET: &[u8; 62] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    // FNV-1a, 64 bits: stable across runs and platforms, unlike `DefaultHasher`.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in id.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let mut mapped = String::with_capacity(TOOL_CALL_ID_LEN);
    for _ in 0..TOOL_CALL_ID_LEN {
        mapped.push(char::from(ALPHABET[(hash % 62) as usize]));
        hash /= 62;
    }
    Cow::Owned(mapped)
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
    }
}
