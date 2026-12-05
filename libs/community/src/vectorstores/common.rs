//! Checks shared by the server-backed vector stores.

#![cfg_attr(
    not(all(
        feature = "astradb",
        feature = "azure-aisearch",
        feature = "cassandra",
        feature = "chroma",
        feature = "clickhouse",
        feature = "elasticsearch",
        feature = "milvus",
        feature = "opensearch",
        feature = "pgvector",
        feature = "supabase",
        feature = "turbopuffer",
        feature = "upstash"
    )),
    allow(dead_code)
)]

use langchain_core::{Error, Result, SecretString};

/// How many more hits to fetch when a closure filter will discard some.
pub(crate) const OVERFETCH: usize = 4;

/// Rejects empty vectors and NaN or infinite values, which JSON and SQL
/// cannot carry faithfully.
pub(crate) fn check_vector(vector: &[f32]) -> Result<()> {
    if vector.is_empty() || !vector.iter().all(|x| x.is_finite()) {
        return Err(Error::InvalidInput("vector is empty or not finite".into()));
    }
    Ok(())
}

/// Checks the vectors of a write: one per document, finite, one dimension.
/// Returns that dimension, or `None` when there are no vectors.
pub(crate) fn check_vectors(vectors: &[Vec<f32>], documents: usize) -> Result<Option<usize>> {
    if vectors.len() != documents {
        return Err(Error::InvalidInput(format!(
            "got {} vectors for {documents} documents",
            vectors.len()
        )));
    }
    let Some(dimension) = vectors.first().map(Vec::len) else { return Ok(None) };
    for vector in vectors {
        check_vector(vector)?;
        if vector.len() != dimension {
            return Err(Error::InvalidInput(format!(
                "vectors have different dimensions: {dimension} and {}",
                vector.len()
            )));
        }
    }
    Ok(Some(dimension))
}

/// A random version 4 UUID, so ids from separate processes do not collide.
pub(crate) fn fresh_id() -> String {
    let bits = fastrand::u128(..) & !(0xF << 76) & !(0x3 << 62) | (0x4 << 76) | (0x2 << 62);
    let hex = format!("{bits:032x}");
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

/// At most 64 characters of `text`, for error messages.
pub(crate) fn shorten(text: &str) -> String {
    text.chars().take(64).collect()
}

/// Names that become a URL path segment: 1 to `max` ASCII letters, digits,
/// `_`, `-` or `.`, and not `.` or `..`.
pub(crate) fn validate_segment(what: &str, name: &str, max: usize) -> Result<()> {
    let valid = (1..=max).contains(&name.len())
        && name != "."
        && name != ".."
        && name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'));
    if !valid {
        return Err(Error::InvalidInput(format!(
            "{what} must be 1 to {max} ASCII letters, digits, `_`, `-` or `.`, got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

/// The `Authorization` value of HTTP basic authentication.
pub(crate) fn basic_credentials(username: &str, password: &SecretString) -> SecretString {
    SecretString::new(base64_encode(format!("{username}:{}", password.expose()).as_bytes()))
}

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Standard base64 with padding.
pub(crate) fn base64_encode(input: &[u8]) -> String {
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let bytes = [chunk[0], *chunk.get(1).unwrap_or(&0), *chunk.get(2).unwrap_or(&0)];
        let n = u32::from(bytes[0]) << 16 | u32::from(bytes[1]) << 8 | u32::from(bytes[2]);
        for (i, shift) in [18u32, 12, 6, 0].into_iter().enumerate() {
            if i <= chunk.len() {
                out.push(char::from(ALPHABET[(n >> shift & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// Percent-encodes everything but ASCII letters, digits and `-._~`, for
/// values placed in a URL query string or path.
pub(crate) fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(byte));
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

/// Replaces every non-empty `secret` in `text`, for error text that does not
/// pass through the HTTP client's own redaction.
pub(crate) fn redact(text: &str, secrets: &[&SecretString]) -> String {
    let mut text = text.to_owned();
    for secret in secrets {
        let secret = secret.expose().trim();
        if !secret.is_empty() {
            text = text.replace(secret, "[REDACTED]");
        }
    }
    text
}

/// Plain identifiers: an ASCII letter (or `_` when `underscore_first`)
/// followed by letters, digits or `_`, 1 to `max` bytes. Used for names
/// spliced into queries, which cannot be bound as parameters.
pub(crate) fn validate_identifier(what: &str, name: &str, max: usize) -> Result<()> {
    let mut bytes = name.bytes();
    let valid = name.len() <= max
        && bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if !valid {
        return Err(Error::InvalidInput(format!(
            "{what} must be 1 to {max} ASCII letters, digits or `_`, starting with a letter or `_`; got {:?}",
            shorten(name)
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    #[test]
    fn checks_vectors_and_names() {
        assert!(check_vector(&[]).is_err());
        assert!(check_vector(&[f32::NAN]).is_err());
        assert_eq!(check_vectors(&[vec![1.0], vec![2.0]], 2).unwrap(), Some(1));
        assert!(check_vectors(&[vec![1.0], vec![2.0, 3.0]], 2).is_err());
        assert!(check_vectors(&[vec![1.0]], 2).is_err());
        assert_eq!(check_vectors(&[], 0).unwrap(), None);
        let id = fresh_id();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert_ne!(id, fresh_id());
        assert!(validate_segment("x", "docs_1.v-2", 10).is_ok());
        for bad in ["", ".", "..", "a/b", "a b", "a%2f", "abcdefghijk"] {
            assert!(validate_segment("x", bad, 10).is_err(), "{bad}");
        }
        assert!(validate_identifier("x", "_doc_1", 10).is_ok());
        for bad in ["", "1a", "a-b", "a b", "a;", "abcdefghijk", "a`b"] {
            assert!(validate_identifier("x", bad, 10).is_err(), "{bad}");
        }
        assert_eq!(percent_encode("a b/é~"), "a%20b%2F%C3%A9~");
        let secret = SecretString::new("s3cret");
        assert_eq!(redact("x s3cret y", &[&secret]), "x [REDACTED] y");
        assert_eq!(base64_encode(b"user:pw"), "dXNlcjpwdw==");
    }
}
