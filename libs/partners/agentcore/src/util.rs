//! Small helpers.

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

/// A random version 4 UUID, as Python's `uuid4()` prints it.
pub(crate) fn uuid4() -> String {
    let hex = uuid4_hex();
    format!("{}-{}-{}-{}-{}", &hex[..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..])
}

/// `uuid4().hex`.
pub(crate) fn uuid4_hex() -> String {
    let mut bytes = fastrand::u128(..).to_be_bytes();
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `uuid4().hex[:8]`.
pub(crate) fn hex8() -> String {
    uuid4_hex()[..8].to_owned()
}

/// Quotes text for a POSIX shell exactly as Python's `shlex.quote` does:
/// text of only safe characters stays as it is.
pub(crate) fn shlex_quote(text: &str) -> String {
    if text.is_empty() {
        return "''".into();
    }
    let safe = text.bytes().all(|b| {
        b.is_ascii_alphanumeric()
            || matches!(b, b'_' | b'@' | b'%' | b'+' | b'=' | b':' | b',' | b'.' | b'/' | b'-')
    });
    if safe {
        return text.to_owned();
    }
    format!("'{}'", text.replace('\'', "'\"'\"'"))
}

/// Length of `json.dumps(text)` in Python: ASCII-only, with escapes.
pub(crate) fn python_json_len(text: &str) -> usize {
    2 + text
        .chars()
        .map(|c| match c {
            '"' | '\\' | '\n' | '\r' | '\t' | '\u{8}' | '\u{c}' => 2,
            c if (c as u32) < 0x20 => 6,
            c if c.is_ascii() => 1,
            c if (c as u32) > 0xFFFF => 12,
            _ => 6,
        })
        .sum::<usize>()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quotes_like_shlex() {
        assert_eq!(shlex_quote("abc/d.txt"), "abc/d.txt");
        assert_eq!(shlex_quote(""), "''");
        assert_eq!(shlex_quote("a b"), "'a b'");
        assert_eq!(shlex_quote("it's"), "'it'\"'\"'s'");
        assert_eq!(shlex_quote("ü"), "'ü'");
    }

    #[test]
    fn measures_json_like_python() {
        assert_eq!(python_json_len("ab"), 4);
        assert_eq!(python_json_len("a\"\n"), 7);
        assert_eq!(python_json_len("é"), 8);
        assert_eq!(python_json_len("😀"), 14);
        assert_eq!(python_json_len("\u{1}"), 8);
        let id = uuid4();
        assert_eq!(id.len(), 36);
        assert_eq!(&id[14..15], "4");
        assert_eq!(hex8().len(), 8);
    }
}
