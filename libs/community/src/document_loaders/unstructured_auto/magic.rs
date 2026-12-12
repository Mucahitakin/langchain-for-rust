//! The MIME type libmagic (file 5.46) gives the start of a file, for the
//! types that matter to `detect_filetype`: text is told apart from binary
//! data as libmagic does it, then the rules for JSON, CSV, HTML, XML, mail,
//! RTF and PGP are tried in the order of their strength. Every other text
//! type (source code, vCard, calendar, ...) is `text/plain` here, which
//! `detect_filetype` treats the same way. Binary formats libmagic knows
//! but `unstructured` does not are `application/octet-stream`.

const OCTET_STREAM: &str = "application/octet-stream";

/// How many bytes `magic.from_buffer` is given.
const HEAD: usize = 8192;

/// Whether libmagic's `file_encoding` takes the bytes for text of one of its
/// single-byte or UTF-8 character sets.
fn looks_text(bytes: &[u8]) -> bool {
    let control = |b: &u8| matches!(b, 0..=6 | 14..=26 | 28..=31 | 127);
    !bytes.iter().any(control)
}

/// The bytes the text rules see: UTF-16 and UTF-32 text with a BOM as UTF-8,
/// other text without its UTF-8 BOM; `None` for binary data.
fn text(bytes: &[u8]) -> Option<Vec<u8>> {
    let wide = [&b"\xff\xfe"[..], b"\xfe\xff", b"\0\0\xfe\xff"];
    if wide.iter().any(|bom| bytes.starts_with(bom)) {
        let even = &bytes[..bytes.len() / 4 * 4];
        let text = super::encoding::detect_file_encoding(even).ok()?;
        return looks_text(text.as_bytes()).then(|| text.into_bytes());
    }
    looks_text(bytes).then(|| bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes).to_vec())
}

/// `string/cW`: whether `bytes` start with `pattern`, whose lower-case
/// letters match both cases and whose spaces match one or more white space
/// characters.
fn matches_at(bytes: &[u8], pattern: &str) -> bool {
    let mut at = 0;
    for p in pattern.bytes() {
        let Some(b) = bytes.get(at) else { return false };
        if p == b' ' {
            if !b.is_ascii_whitespace() {
                return false;
            }
            while bytes.get(at).is_some_and(u8::is_ascii_whitespace) {
                at += 1;
            }
            continue;
        }
        if b.to_ascii_lowercase() != p {
            return false;
        }
        at += 1;
    }
    true
}

/// `search/4096/cW`
fn search(bytes: &[u8], patterns: &[&str]) -> bool {
    (0..bytes.len().min(4096)).any(|i| {
        bytes[i] == b'<' && patterns.iter().any(|pattern| matches_at(&bytes[i..], pattern))
    })
}

/// `csv_parse` of `is_csv.c`: the first ten lines have the same number of
/// commas outside quotes, at least two.
fn is_csv(bytes: &[u8]) -> bool {
    let (mut fields, mut expected, mut lines) = (0_usize, 0_usize, 0_usize);
    let mut at = 0;
    while let Some(&b) = bytes.get(at) {
        at += 1;
        match b {
            b'"' => loop {
                match bytes.get(at) {
                    None => break,
                    Some(b'"') if bytes.get(at + 1) == Some(&b'"') => at += 2,
                    Some(b'"') => {
                        at += 1;
                        break;
                    }
                    Some(_) => at += 1,
                }
            },
            b',' => fields += 1,
            b'\n' => {
                lines += 1;
                if lines == 10 {
                    return expected > 1 && expected == fields;
                }
                if expected == 0 {
                    if fields == 0 {
                        return false;
                    }
                    expected = fields;
                } else if expected != fields {
                    return false;
                }
                fields = 0;
            }
            _ => {}
        }
    }
    expected > 1 && lines >= 2
}

/// `file_is_json`: one JSON value, or the start of a second line that is
/// one; only when there is an object, or an array with an item.
fn json(bytes: &[u8]) -> Option<&'static str> {
    use super::json::{Json, loads};
    let text = std::str::from_utf8(bytes).ok()?;
    let collection = |value: &Json| match value {
        Json::Dict(_) => true,
        Json::List(list) => !list.is_empty(),
        _ => false,
    };
    if let Some(value) = loads(text) {
        return collection(&value).then_some("application/json");
    }
    // -- only a second value is looked at, and it must start like the first --
    let mut lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
    let (first, second) = (lines.next()?, lines.next()?);
    let values = [loads(first)?, loads(second)?];
    (first.as_bytes().first() == second.as_bytes().first() && values.iter().any(collection))
        .then_some("application/x-ndjson")
}

const MAIL: &[&str] = &[
    "#! rnews",
    "N#! rnews",
    "Relay-Version: ",
    "Forward to ",
    "Pipe to ",
    "From:",
    "Date:",
    "Subject:",
    "Cc:",
    "To:",
    "Received:",
];

const HTML: &[&str] = &[
    "<head>",
    "<head ",
    "<title>",
    "<title ",
    "<html>",
    "<html ",
    "<script>",
    "<script ",
    "<style>",
    "<style ",
    "<table>",
    "<table ",
    "<a href=",
    "<!doctype html",
];

fn text_type(bytes: &[u8]) -> &'static str {
    if let Some(mime) = json(bytes) {
        return mime;
    }
    if is_csv(bytes) {
        return "text/csv";
    }
    let starts = |prefix: &str| bytes.starts_with(prefix.as_bytes());
    for (prefix, mime) in [
        ("-----BEGIN PGP MESSAGE-", "application/pgp-encrypted"),
        ("-----BEGIN PGP SIGNED MESSAGE-", "text/pgp"),
        ("-----BEGIN PGP SIGNATURE-", "application/pgp-signature"),
        ("<?xml version=", "text/xml"),
    ] {
        if starts(prefix) {
            return mime;
        }
    }
    if starts("---BEGIN PGP P") || bytes.get(2..).is_some_and(|b| b.starts_with(b"---BEGIN PGP P"))
    {
        return "application/pgp-keys";
    }
    if matches_at(bytes, "<!doctype html") {
        return "text/html";
    }
    if matches_at(bytes, "delivered-to:") || matches_at(bytes, "return-path:") {
        return "message/rfc822";
    }
    if matches_at(bytes, "<html>") {
        return "text/html";
    }
    if starts("Article ") || starts("Path:") || starts("Xref:") {
        return "message/news";
    }
    if MAIL.iter().any(|prefix| starts(prefix)) {
        return "message/rfc822";
    }
    if starts("From ") {
        return "application/mbox";
    }
    if starts("{\\rtf") && bytes.get(5) != Some(&b'\\') {
        return "text/rtf";
    }
    if starts("%!") {
        return "application/postscript";
    }
    if search(bytes, &["<hta:application "]) {
        return "application/hta";
    }
    if search(bytes, &["<!doctype svg"]) || starts("<svg") {
        return "image/svg+xml";
    }
    if matches_at(bytes, "<?xml") {
        return "text/xml";
    }
    if search(bytes, HTML) {
        return "text/html";
    }
    "text/plain"
}

/// The type of binary data: the ones `FileType` has, from libmagic or, where
/// it does not know them, from the `filetype` package.
fn binary_type(bytes: &[u8]) -> &'static str {
    let at = |offset: usize, magic: &[u8]| {
        bytes.get(offset..).is_some_and(|rest| rest.starts_with(magic))
    };
    if at(0, b"%PDF-") || at(1, b"%PDF-") || at(3, b"%PDF-") {
        "application/pdf"
    } else if at(0, b"\x89PNG") {
        "image/png"
    } else if at(0, b"\xff\xd8\xff") {
        "image/jpeg"
    } else if at(0, b"GIF8") {
        "image/gif"
    } else if at(0, b"II*\0") || at(0, b"MM\0*") {
        "image/tiff"
    } else if at(0, b"BM") {
        "image/bmp"
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        "image/webp"
    } else if at(0, b"RIFF") && at(8, b"WAVE") {
        "audio/x-wav"
    } else if at(4, b"ftypM4A") {
        "audio/x-m4a"
    } else if at(4, b"ftypheic") || at(4, b"ftypheix") {
        "image/heic"
    } else if at(0, b"fLaC") {
        "audio/flac"
    } else if at(0, b"OggS") {
        "audio/ogg"
    } else if at(0, b"ID3") || at(0, b"\xff\xfb") || at(0, b"\xff\xfa") || at(0, b"\xff\xf3") {
        "audio/mpeg"
    } else if bytes.windows(5).take(1024).any(|w| w == b"%PDF-") {
        "application/pdf"
    } else {
        OCTET_STREAM
    }
}

/// `magic.from_buffer(bytes[:8192], mime=True)`, lower-cased.
pub(crate) fn mime_type(bytes: &[u8]) -> &'static str {
    if bytes.is_empty() {
        return "application/x-empty";
    }
    let head = &bytes[..bytes.len().min(HEAD)];
    let binary = binary_type(head);
    if binary == "application/pdf" {
        return binary;
    }
    match text(head) {
        Some(text) => text_type(&text),
        None if head.starts_with(b"{\\rtf") && head.get(5) != Some(&b'\\') => "text/rtf",
        None => binary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn types() {
        for (data, mime) in [
            (&b""[..], "application/x-empty"),
            (b"hello\nthere", "text/plain"),
            (b"a,b,c\n1,2,3\n4,5,6\n", "text/csv"),
            (b"a,b\n1,2\n4,5\n", "text/plain"),
            (b"{\"a\": 1}", "application/json"),
            (b"{\"a\": 1}\n{\"a\": 2}\n", "application/x-ndjson"),
            (b"[]", "text/plain"),
            (b"hi <TABLE  border=1>", "text/html"),
            (b" <?xml version='1.0'?><a/>", "text/plain"),
            (b"<?xml version='1.0'?><html>", "text/xml"),
            (b"Received: from x", "message/rfc822"),
            (b"MIME-Version: 1.0\n", "text/plain"),
            (b"{\\rtf1\\ansi}", "text/rtf"),
            (b"%PDF-1.4\n", "application/pdf"),
            (b"\0\x01\x02", "application/octet-stream"),
            (b"\xff\xfe<\0h\0t\0m\0l\0>\0\n\0", "text/html"),
            (b"caf\xe9", "text/plain"),
        ] {
            assert_eq!(mime_type(data), mime, "{data:?}");
        }
    }
}
