//! Model profiles, LangChain's `langchain_google_vertexai.data._profiles`.
//!
//! `data/profiles.json` is LangChain's `_PROFILES` table as JSON, unchanged:
//! `libs/vertexai/langchain_google_vertexai/data/_profiles.py` of
//! langchain-ai/langchain-google at commit `7c878cc` (2026-12-08), generated
//! by the `langchain-profiles` CLI from
//! [models.dev](https://github.com/sst/models.dev) (MIT License).

use langchain_core::language_models::{ModelProfile, ModelProfileRegistry};

static PROFILES: ModelProfileRegistry =
    ModelProfileRegistry::from_json(include_str!("data/profiles.json"));

/// The profile `ChatVertexAI` gives `model`: `models/` is removed and a
/// `-001`-style version suffix cut, then the name is matched exactly.
pub(crate) fn lookup(model: &str) -> Option<ModelProfile> {
    let model = model.replace("models/", "");
    PROFILES.get(strip_version_suffix(&model))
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
