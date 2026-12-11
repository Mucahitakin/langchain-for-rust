//! Registry keys, Python's `profiles/_keys.py`.

use langchain::utils::python::repr_str;
use langchain::{Error, Result};

/// Checks a `provider` or `provider:model` registry key, Python's
/// `validate_profile_key`.
///
/// The first colon separates the provider from the complete model
/// identifier; the identifier may contain more colons (`ollama:glm-5.2:cloud`
/// is provider `ollama`, model `glm-5.2:cloud`). Fails when the key is empty,
/// has leading or trailing whitespace, has whitespace next to the first
/// colon, or has an empty provider or model half.
pub fn validate_profile_key(key: &str) -> Result<()> {
    if key.is_empty() {
        return Err(Error::Config("Profile key must be a non-empty string.".into()));
    }
    if key != py_strip(key) {
        return Err(Error::Config(format!(
            "Profile key {} has leading or trailing whitespace; expected 'provider' or \
             'provider:model'.",
            repr_str(key)
        )));
    }
    if let Some((provider, model)) = key.split_once(':') {
        if provider.is_empty() || model.is_empty() {
            return Err(Error::Config(format!(
                "Profile key {} has an empty provider or model half; expected 'provider:model'.",
                repr_str(key)
            )));
        }
        if provider != py_strip(provider) || model != py_strip(model) {
            return Err(Error::Config(format!(
                "Profile key {} has whitespace adjacent to ':'; expected 'provider:model' with no \
                 spaces around the first ':'.",
                repr_str(key)
            )));
        }
    }
    Ok(())
}

/// Python's `str.strip()`: Unicode whitespace on both ends.
pub(crate) fn py_strip(text: &str) -> &str {
    text.trim_matches(char::is_whitespace)
}
