//! Token counting with tiktoken, `BaseChatOpenAI.get_token_ids` and
//! `get_num_tokens_from_messages`. The BPE ranks are compiled into
//! `tiktoken-rs`; nothing is downloaded.

use std::time::Duration;

use base64::Engine as _;
use langchain_core::utils::python::{repr_str, repr_value};
use langchain_core::{Error, Result};
use langchain_http::ssrf::{SafeGet, SsrfPolicy, ssrf_safe_get};
use serde_json::Value;
use tiktoken_rs::CoreBPE;

/// tiktoken's `MODEL_TO_ENCODING`.
const MODEL_TO_ENCODING: &[(&str, &str)] = &[
    ("o1", "o200k_base"),
    ("o3", "o200k_base"),
    ("o4-mini", "o200k_base"),
    ("gpt-5", "o200k_base"),
    ("gpt-4.1", "o200k_base"),
    ("gpt-4o", "o200k_base"),
    ("gpt-4", "cl100k_base"),
    ("gpt-3.5-turbo", "cl100k_base"),
    ("gpt-3.5", "cl100k_base"),
    ("gpt-35-turbo", "cl100k_base"),
    ("davinci-002", "cl100k_base"),
    ("babbage-002", "cl100k_base"),
    ("text-embedding-ada-002", "cl100k_base"),
    ("text-embedding-3-small", "cl100k_base"),
    ("text-embedding-3-large", "cl100k_base"),
    ("text-davinci-003", "p50k_base"),
    ("text-davinci-002", "p50k_base"),
    ("text-davinci-001", "r50k_base"),
    ("text-curie-001", "r50k_base"),
    ("text-babbage-001", "r50k_base"),
    ("text-ada-001", "r50k_base"),
    ("davinci", "r50k_base"),
    ("curie", "r50k_base"),
    ("babbage", "r50k_base"),
    ("ada", "r50k_base"),
    ("code-davinci-002", "p50k_base"),
    ("code-davinci-001", "p50k_base"),
    ("code-cushman-002", "p50k_base"),
    ("code-cushman-001", "p50k_base"),
    ("davinci-codex", "p50k_base"),
    ("cushman-codex", "p50k_base"),
    ("text-davinci-edit-001", "p50k_edit"),
    ("code-davinci-edit-001", "p50k_edit"),
    ("text-similarity-davinci-001", "r50k_base"),
    ("text-similarity-curie-001", "r50k_base"),
    ("text-similarity-babbage-001", "r50k_base"),
    ("text-similarity-ada-001", "r50k_base"),
    ("text-search-davinci-doc-001", "r50k_base"),
    ("text-search-curie-doc-001", "r50k_base"),
    ("text-search-babbage-doc-001", "r50k_base"),
    ("text-search-ada-doc-001", "r50k_base"),
    ("code-search-babbage-code-001", "r50k_base"),
    ("code-search-ada-code-001", "r50k_base"),
    ("gpt2", "gpt2"),
    ("gpt-2", "gpt2"),
];

/// tiktoken's `MODEL_PREFIX_TO_ENCODING`, in its order.
const MODEL_PREFIX_TO_ENCODING: &[(&str, &str)] = &[
    ("o1-", "o200k_base"),
    ("o3-", "o200k_base"),
    ("o4-mini-", "o200k_base"),
    ("gpt-5", "o200k_base"),
    ("gpt-4.5-", "o200k_base"),
    ("gpt-4.1-", "o200k_base"),
    ("chatgpt-4o-", "o200k_base"),
    ("gpt-4o-", "o200k_base"),
    ("gpt-4-", "cl100k_base"),
    ("gpt-3.5-turbo-", "cl100k_base"),
    ("gpt-35-turbo-", "cl100k_base"),
    ("gpt-oss-", "o200k_harmony"),
    ("ft:gpt-4o", "o200k_base"),
    ("ft:gpt-4", "cl100k_base"),
    ("ft:gpt-3.5-turbo", "cl100k_base"),
    ("ft:davinci-002", "cl100k_base"),
    ("ft:babbage-002", "cl100k_base"),
];

/// tiktoken's `encoding_name_for_model`, `None` for its `KeyError`.
fn encoding_name_for_model(model: &str) -> Option<&'static str> {
    MODEL_TO_ENCODING
        .iter()
        .chain(MODEL_PREFIX_TO_ENCODING)
        .enumerate()
        .find(
            |(i, (name, _))| {
                if *i < MODEL_TO_ENCODING.len() { model == *name } else { model.starts_with(name) }
            },
        )
        .map(|(_, (_, encoding))| *encoding)
}

/// tiktoken's `get_encoding(name)`.
fn get_encoding(name: &str) -> Result<&'static CoreBPE> {
    use tiktoken_rs::tokenizer::Tokenizer;
    let tokenizer = match name {
        "o200k_base" => Tokenizer::O200kBase,
        "o200k_harmony" => Tokenizer::O200kHarmony,
        "cl100k_base" => Tokenizer::Cl100kBase,
        "p50k_base" => Tokenizer::P50kBase,
        "p50k_edit" => Tokenizer::P50kEdit,
        "r50k_base" => Tokenizer::R50kBase,
        "gpt2" => Tokenizer::Gpt2,
        other => return Err(Error::InvalidInput(format!("Unknown encoding {other}."))),
    };
    tiktoken_rs::bpe_for_tokenizer(tokenizer)
        .map_err(|e| Error::Config(format!("cannot load the {name} encoding: {e}")))
}

/// `BaseChatOpenAI._get_encoding_model`'s encoding for `model`: tiktoken's,
/// or else `o200k_base` for `gpt-4o`, `gpt-4.1`, `gpt-5` and `gpt-6` models
/// and `cl100k_base` for the rest.
pub(super) fn encoding_for_model(model: &str) -> Result<&'static CoreBPE> {
    let name = encoding_name_for_model(model).unwrap_or_else(|| {
        let lower = model.to_lowercase();
        if ["gpt-4o", "gpt-4.1", "gpt-5", "gpt-6"].iter().any(|p| lower.starts_with(p)) {
            "o200k_base"
        } else {
            "cl100k_base"
        }
    });
    get_encoding(name)
}

/// tiktoken's `Encoding.encode(text)`: every special token is disallowed,
/// so text containing one is an error, as in Python.
pub(super) fn encode(bpe: &CoreBPE, text: &str) -> Result<Vec<u32>> {
    let found = bpe
        .special_tokens()
        .into_iter()
        .filter_map(|token| text.find(token).map(|at| (at, token)))
        .min_by(|a, b| a.0.cmp(&b.0).then(b.1.len().cmp(&a.1.len())));
    if let Some((_, token)) = found {
        return Err(Error::InvalidInput(format!(
            "Encountered text corresponding to disallowed special token {token}.\nIf you want \
             this text to be encoded as a special token, pass it to `allowed_special`, e.g. \
             `allowed_special={{{token}, ...}}`.\nIf you want this text to be encoded as normal \
             text, disable the check for this token by passing \
             `disallowed_special=(enc.special_tokens_set - {{{token}}})`.\nTo disable this check \
             for all special tokens, pass `disallowed_special=()`.\n",
            token = repr_str(token),
        )));
    }
    Ok(bpe.encode_ordinary(text))
}

fn count(bpe: &CoreBPE, text: &str) -> Result<i64> {
    Ok(i64::try_from(encode(bpe, text)?.len()).unwrap_or(i64::MAX))
}

/// `get_num_tokens_from_messages` over `_convert_message_to_dict` output.
///
/// # Errors
///
/// Python's `NotImplementedError` for a model without a known message
/// format, `ValueError` for content blocks it does not count, and errors
/// decoding inline images.
pub(super) async fn count_message_dicts(
    model: &str,
    messages: &[Value],
    allow_fetching_images: bool,
) -> Result<u64> {
    let bpe = encoding_for_model(model)?;
    let (tokens_per_message, tokens_per_name): (i64, i64) =
        if model.starts_with("gpt-3.5-turbo-0301") {
            (4, -1)
        } else if ["gpt-3.5-turbo", "gpt-4", "gpt-5", "gpt-6", "o1", "o3", "o4"]
            .iter()
            .any(|p| model.starts_with(p))
        {
            (3, 1)
        } else {
            return Err(Error::InvalidInput(format!(
                "get_num_tokens_from_messages() is not presently implemented for model {model}. \
                 See https://platform.openai.com/docs/guides/text-generation/managing-tokens for \
                 information on how messages are converted to tokens."
            )));
        };
    let mut num_tokens: i64 = 0;
    for message in messages {
        num_tokens += tokens_per_message;
        let Value::Object(message) = message else { continue };
        for (key, value) in message {
            if key == "tool_call_id" {
                num_tokens += 3;
                continue;
            }
            if let Value::Array(values) = value {
                for val in values {
                    num_tokens += count_block(bpe, val, allow_fetching_images).await?;
                }
            } else if !is_truthy(value) {
                continue;
            } else {
                let text = match value {
                    Value::String(s) => s.clone(),
                    other => python_str(other),
                };
                num_tokens += count(bpe, &text)?;
            }
            if key == "name" {
                num_tokens += tokens_per_name;
            }
        }
    }
    num_tokens += 3;
    Ok(u64::try_from(num_tokens).unwrap_or_default())
}

/// The tokens of one entry of a content or tool call list.
async fn count_block(bpe: &CoreBPE, val: &Value, allow_fetching_images: bool) -> Result<i64> {
    if let Value::String(text) = val {
        return count(bpe, text);
    }
    let key_error = |key: &str| Error::InvalidInput(format!("KeyError: {}", repr_str(key)));
    let kind = val.get("type").ok_or_else(|| key_error("type"))?;
    match kind.as_str() {
        Some("text") => {
            let text = val.get("text").ok_or_else(|| key_error("text"))?;
            count(bpe, &python_str_or_text(text))
        }
        Some("image_url") => {
            let image_url = val.get("image_url").ok_or_else(|| key_error("image_url"))?;
            let Value::Object(image_url) = image_url else {
                return Err(Error::InvalidInput(
                    "AttributeError: 'str' object has no attribute 'get'".into(),
                ));
            };
            if image_url.get("detail").and_then(Value::as_str) == Some("low") {
                return Ok(85);
            }
            if !allow_fetching_images {
                return Ok(0);
            }
            let url = image_url.get("url").ok_or_else(|| key_error("url"))?;
            let url = url.as_str().unwrap_or_default();
            Ok(url_to_size(url).await?.map_or(0, |(w, h)| count_image_tokens(w, h)))
        }
        Some("function") => {
            let function = val.get("function").ok_or_else(|| key_error("function"))?;
            let arguments = function.get("arguments").ok_or_else(|| key_error("arguments"))?;
            let name = function.get("name").ok_or_else(|| key_error("name"))?;
            Ok(count(bpe, &python_str_or_text(arguments))? + count(bpe, &python_str_or_text(name))?)
        }
        Some("file") => {
            tracing::warn!("Token counts for file inputs are not supported. Ignoring file inputs.");
            Ok(0)
        }
        _ => Err(Error::InvalidInput(format!(
            "Unrecognized content block type\n\n{}",
            repr_value(val)
        ))),
    }
}

/// Python's truthiness of a JSON value.
fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `str(value)`.
fn python_str(value: &Value) -> String {
    repr_value(value)
}

/// A string as it is, anything else as `str(value)`.
fn python_str_or_text(value: &Value) -> String {
    value.as_str().map_or_else(|| python_str(value), str::to_owned)
}

/// `_url_to_size`: the size of an image at a URL (fetched through the
/// SSRF-safe client, failures logged and ignored) or in a `data:image` URL
/// (failures are errors), `None` for anything else.
async fn url_to_size(image_source: &str) -> Result<Option<(u64, u64)>> {
    if is_url(image_source) {
        const MAX_SIZE: usize = 50 * 1024 * 1024;
        let options = SafeGet {
            timeout: Duration::from_secs(5),
            max_bytes: MAX_SIZE,
            follow_redirects: false,
            max_redirects: 0,
        };
        return Ok(match ssrf_safe_get(image_source, &SsrfPolicy::default(), &options).await {
            Ok(bytes) => match image_size(&bytes) {
                Ok(size) => Some(size),
                Err(e) => {
                    tracing::warn!("Failed to fetch or process image from URL: {e}");
                    None
                }
            },
            Err(Error::Timeout(_)) => {
                tracing::warn!("Image URL request timed out after 5.0 seconds");
                None
            }
            Err(Error::LimitExceeded(_)) => {
                tracing::warn!("Image URL exceeds maximum size limit of {MAX_SIZE} bytes");
                None
            }
            Err(e) => {
                tracing::warn!("Failed to fetch or process image from URL: {e}");
                None
            }
        });
    }
    if image_source.starts_with("data:image") {
        let Some((_, encoded)) = image_source.split_once(',') else {
            return Err(Error::InvalidInput(
                "ValueError: not enough values to unpack (expected 2, got 1)".into(),
            ));
        };
        return image_size(&b64decode(encoded)?).map(Some);
    }
    Ok(None)
}

/// Python's `base64.b64decode(s)`: characters outside the alphabet are
/// discarded before decoding.
fn b64decode(encoded: &str) -> Result<Vec<u8>> {
    let cleaned: String = encoded
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '='))
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(cleaned.as_bytes())
        .map_err(|e| Error::InvalidInput(format!("binascii.Error: {e}")))
}

/// The width and height of an image, as `PIL.Image.open(...).size`.
fn image_size(bytes: &[u8]) -> Result<(u64, u64)> {
    imagesize::blob_size(bytes)
        .map(|size| (size.width as u64, size.height as u64))
        .map_err(|_| Error::InvalidInput("cannot identify image file".into()))
}

/// `_is_url`: a scheme and a network location, as `urlparse` finds them.
fn is_url(s: &str) -> bool {
    let Some((scheme, rest)) = s.split_once(':') else { return false };
    let valid_scheme = scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'));
    let Some(after) = rest.strip_prefix("//") else { return false };
    let netloc = after.split(['/', '?', '#']).next().unwrap_or_default();
    valid_scheme && !netloc.is_empty()
}

/// `_count_image_tokens`.
pub(super) fn count_image_tokens(width: u64, height: u64) -> i64 {
    let (width, height) = resize(width, height);
    let h = height.div_ceil(512);
    let w = width.div_ceil(512);
    i64::try_from(170 * h * w + 85).unwrap_or(i64::MAX)
}

/// `_resize`.
fn resize(mut width: u64, mut height: u64) -> (u64, u64) {
    if width > 2048 || height > 2048 {
        if width > height {
            height = height * 2048 / width;
            width = 2048;
        } else {
            width = width * 2048 / height;
            height = 2048;
        }
    }
    if width > 768 && height > 768 {
        if width > height {
            width = width * 768 / height;
            height = 768;
        } else {
            height = height * 768 / width;
            width = 768;
        }
    }
    (width, height)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]
    use super::*;

    #[test]
    fn encodings_follow_tiktoken_and_the_fallback() {
        let name = |m: &str| encoding_name_for_model(m);
        assert_eq!(name("gpt-4o"), Some("o200k_base"));
        assert_eq!(name("gpt-4-turbo"), Some("cl100k_base"));
        assert_eq!(name("gpt-5.4-mini"), Some("o200k_base"));
        assert_eq!(name("gpt-oss-120b"), Some("o200k_harmony"));
        // tiktoken's own prefixes, unlike tiktoken-rs's.
        assert_eq!(name("ft:gpt-4.1-mini:org::id"), Some("cl100k_base"));
        assert_eq!(name("codex-mini-latest"), None);
        assert_eq!(name("gpt-6"), None);
        let o200k = get_encoding("o200k_base").unwrap();
        let cl100k = get_encoding("cl100k_base").unwrap();
        let tokens = |m: &str| encode(encoding_for_model(m).unwrap(), "hello world").unwrap();
        assert_eq!(tokens("gpt-6"), encode(o200k, "hello world").unwrap());
        assert_eq!(tokens("codex-mini-latest"), encode(cl100k, "hello world").unwrap());
        assert_eq!(encode(cl100k, "hello world").unwrap(), vec![15339, 1917]);
        assert_eq!(encode(o200k, "hello world").unwrap(), vec![24912, 2375]);
    }

    #[test]
    fn special_tokens_are_disallowed() {
        let cl100k = get_encoding("cl100k_base").unwrap();
        let error = encode(cl100k, "a <|endoftext|> b").unwrap_err().to_string();
        assert!(error.contains("disallowed special token '<|endoftext|>'"), "{error}");
    }

    #[test]
    fn image_tokens_follow_openai() {
        assert_eq!(count_image_tokens(512, 512), 255);
        assert_eq!(count_image_tokens(1024, 1024), 765);
        assert_eq!(count_image_tokens(4096, 2048), 1105);
        assert!(is_url("https://example.com/a.png"));
        assert!(!is_url("data:image/png;base64,AAAA"));
        assert!(!is_url("example.com/a.png"));
    }
}
