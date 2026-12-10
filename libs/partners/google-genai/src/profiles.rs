//! Model profiles, LangChain's `langchain_google_genai.data._profiles`.
//!
//! `data/profiles.json` is LangChain's `_PROFILES` table as JSON, unchanged:
//! `libs/genai/langchain_google_genai/data/_profiles.py` of
//! langchain-ai/langchain-google at commit `7c878cc` (2026-12-08), generated
//! by the `langchain-profiles` CLI from
//! [models.dev](https://github.com/sst/models.dev) (MIT License).

use langchain_core::language_models::{ModelProfile, ModelProfileRegistry};

static PROFILES: ModelProfileRegistry =
    ModelProfileRegistry::from_json(include_str!("data/profiles.json"));

/// The profile `ChatGoogleGenerativeAI` gives `model`: the name is
/// lowercased, cut to its last `/` segment, freed of a regional prefix
/// (`eu.gemini-…`) and of a `-001`-style version suffix, then matched
/// exactly. Mid-conversation system messages and tools are only sent in
/// place through the Interactions API, which this crate does not use, so
/// both claims are dropped.
pub(crate) fn lookup(model: &str) -> Option<ModelProfile> {
    let mut profile = PROFILES.get(&profile_key(model))?;
    if profile.mid_conversation_system_messages == Some(true) {
        profile.mid_conversation_system_messages = None;
        profile.mid_conversation_tools = None;
    }
    Some(profile)
}

/// `re.sub(r"-\d{3}$", "", _normalize_gemini_model_name(model))`.
fn profile_key(model: &str) -> String {
    let lower = model.to_lowercase();
    let last = lower.rsplit('/').next().unwrap_or_default();
    let bare = match last.split_once('.') {
        Some((region, rest))
            if region.len() >= 2
                && region.bytes().all(|b| b.is_ascii_lowercase())
                && (rest.starts_with("gemini-") || rest.starts_with("gemma-")) =>
        {
            rest
        }
        _ => last,
    };
    strip_version_suffix(bare).to_owned()
}

/// Removes a trailing `-` and three digits, such as `-001`.
fn strip_version_suffix(model: &str) -> &str {
    let bytes = model.as_bytes();
    let n = bytes.len();
    if n >= 4 && bytes[n - 4] == b'-' && bytes[n - 3..].iter().all(u8::is_ascii_digit) {
        &model[..n - 4]
    } else {
        model
    }
}

#[cfg(test)]
mod tests {
    use super::profile_key;

    #[test]
    fn normalizes_like_python() {
        assert_eq!(profile_key("models/Gemini-2.5-Flash-001"), "gemini-2.5-flash");
        assert_eq!(profile_key("eu.gemini-2.5-pro"), "gemini-2.5-pro");
        assert_eq!(profile_key("x.claude-1"), "x.claude-1");
        assert_eq!(profile_key("gemini-2.5-flash-12"), "gemini-2.5-flash-12");
    }
}
