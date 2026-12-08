//! Small helpers.

use std::time::Duration;

/// Percent-encodes text for a URL path segment or query value.
pub(crate) fn encode(text: &str) -> String {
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

/// A random version 4 UUID, as Python's `uuid4()` makes.
pub(crate) fn uuid4() -> String {
    let mut bytes = fastrand::u128(..).to_be_bytes();
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

/// Seconds as Python prints an `int` or `float` of them.
pub(crate) fn seconds(duration: Duration) -> String {
    if duration.subsec_nanos() == 0 {
        duration.as_secs().to_string()
    } else {
        format!("{}", duration.as_secs_f64())
    }
}

/// Cuts `output` to at most `max` bytes at a character boundary.
pub(crate) fn limit(mut output: String, max: usize) -> (String, bool) {
    if output.len() <= max {
        return (output, false);
    }
    output.truncate(output.floor_char_boundary(max));
    (output, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers() {
        assert_eq!(encode("/a b/ü"), "%2Fa%20b%2F%C3%BC");
        let id = uuid4();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert_eq!(seconds(Duration::from_secs(30)), "30");
        assert_eq!(seconds(Duration::from_millis(1500)), "1.5");
        assert_eq!(limit("aé".into(), 2), ("a".into(), true));
        assert_eq!(limit("ab".into(), 2), ("ab".into(), false));
    }
}
