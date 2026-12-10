//! Random identifiers in the shape of Python's `uuid.uuid4()`.

/// A random (version 4) UUID as lowercase hexadecimal text, like Python's
/// `str(uuid.uuid4())`: for example `"2c1b9f0e-6d0f-4c6b-9e0a-6a7f3b2d1c4e"`.
///
/// Used for message ids, as LangGraph's `add_messages` does. The randomness
/// is not cryptographic; do not use it for secrets.
pub fn uuid4() -> String {
    let mut bytes = fastrand::u128(..).to_be_bytes();
    // Version 4, RFC 4122 variant.
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn looks_like_a_version_4_uuid() {
        let id = uuid4();
        let parts: Vec<&str> = id.split('-').collect();
        assert_eq!(parts.iter().map(|p| p.len()).collect::<Vec<_>>(), [8, 4, 4, 4, 12]);
        assert!(parts[2].starts_with('4'));
        assert!(matches!(parts[3].chars().next(), Some('8' | '9' | 'a' | 'b')));
        assert_ne!(uuid4(), id);
    }
}
