//! Text decoding as `unstructured.file_utils.encoding` and Python's codecs
//! do it.

use encoding_rs::{Encoding, UTF_8, UTF_16BE, UTF_16LE, WINDOWS_1252};
use langchain_core::{Error, Result};

/// The text of UTF-32 bytes, `None` when they are not valid.
fn utf_32(bytes: &[u8], little: bool) -> Option<String> {
    let (units, rest) = bytes.as_chunks::<4>();
    if !rest.is_empty() {
        return None;
    }
    units
        .iter()
        .map(|b| {
            char::from_u32(if little { u32::from_le_bytes(*b) } else { u32::from_be_bytes(*b) })
        })
        .collect()
}

/// `bytes.decode(encoding)` with strict errors.
fn strict(encoding: &'static Encoding, bytes: &[u8]) -> Option<String> {
    encoding.decode_without_bom_handling_and_without_replacement(bytes).map(Into::into)
}

/// `bytes.decode("utf-8")`, with Python's error.
pub(crate) fn utf_8(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|e| {
        let at = e.valid_up_to();
        let byte = bytes.get(at).copied().unwrap_or_default();
        let reason = match (byte, e.error_len()) {
            (0x80..=0xc1 | 0xf5..=0xff, _) => "invalid start byte",
            (_, None) => "unexpected end of data",
            _ => "invalid continuation byte",
        };
        Error::Parse(format!(
            "'utf-8' codec can't decode byte {byte:#04x} in position {at}: {reason}"
        ))
    })
}

/// `any_specified_encoding` of `charset_normalizer`: the encoding the start
/// of the text names, as in `charset=...` or `encoding="..."`.
fn declared_encoding(bytes: &[u8]) -> Option<String> {
    static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    let start: String = bytes[..bytes.len().min(8192)]
        .iter()
        .filter(|b| b.is_ascii())
        .map(|b| char::from(*b))
        .collect();
    RE.get_or_init(|| {
        let pattern = r#"(?i)(?:encoding|charset|coding)[:= ]{1,10}["']?([a-zA-Z0-9\-_]+)["']?"#;
        regex::Regex::new(pattern).ok()
    })
    .as_ref()?
    .captures(&start)
    .map(|found| found[1].to_owned())
}

/// `detect_file_encoding`: a BOM, else strict UTF-8, else the most likely
/// encoding. Python asks `charset_normalizer` for the last one, which takes
/// the encoding the text names when it decodes, and otherwise scores every
/// codec of Python. Here the detector of Firefox (`chardetng`) makes that
/// guess, or it is UTF-16 when every other byte of the start is a NUL.
///
/// So text that is neither UTF-8 nor names its encoding may be decoded
/// differently: Python can settle on code pages `chardetng` does not know
/// (DOS, Mac and EBCDIC ones) or on another one of the same language, above
/// all for short texts, and it fails for data no codec makes sense of.
pub(crate) fn detect_file_encoding(bytes: &[u8]) -> Result<String> {
    let failed = |encoding: &str| {
        Error::Parse(format!(
            "File encoding detection failed: detected '{encoding}' but decode failed. Specify the \
             source encoding with encoding=, or check the file contents."
        ))
    };
    if let Some(rest) = bytes.strip_prefix(b"\xff\xfe\0\0") {
        return utf_32(rest, true).ok_or_else(|| failed("utf-32"));
    }
    if let Some(rest) = bytes.strip_prefix(b"\0\0\xfe\xff") {
        return utf_32(rest, false).ok_or_else(|| failed("utf-32"));
    }
    if let Some(rest) = bytes.strip_prefix(b"\xef\xbb\xbf") {
        return strict(UTF_8, rest).ok_or_else(|| failed("utf-8-sig"));
    }
    if let Some(rest) = bytes.strip_prefix(b"\xff\xfe") {
        return strict(UTF_16LE, rest).ok_or_else(|| failed("utf-16"));
    }
    if let Some(rest) = bytes.strip_prefix(b"\xfe\xff") {
        return strict(UTF_16BE, rest).ok_or_else(|| failed("utf-16"));
    }
    let has_nul = bytes.contains(&0);
    if !has_nul && let Ok(text) = std::str::from_utf8(bytes) {
        return Ok(text.to_owned());
    }
    if let Some(text) = declared_encoding(bytes)
        .and_then(|name| decode_replace(bytes, &name))
        .filter(|text| !text.contains(['\u{fffd}', '\0']))
    {
        return Ok(text);
    }
    let undetermined = || {
        Error::Parse(
            "Unable to determine file encoding. Specify the source encoding with encoding=, or \
             check whether the file is a supported text document."
                .into(),
        )
    };
    let encoding = if has_nul {
        let nuls =
            |parity: usize| bytes.iter().skip(parity).step_by(2).filter(|b| **b == 0).count();
        let (even, odd) = (nuls(0), nuls(1));
        if !bytes.len().is_multiple_of(2) || even.max(odd) * 4 < bytes.len() {
            return Err(undetermined());
        }
        if even > odd { UTF_16BE } else { UTF_16LE }
    } else {
        let mut detector = chardetng::EncodingDetector::new(chardetng::Iso2022JpDetection::Allow);
        detector.feed(bytes, true);
        detector.guess(None, chardetng::Utf8Detection::Allow)
    };
    let text = strict(encoding, bytes).ok_or_else(undetermined)?;
    tracing::warn!(
        "The file encoding was inferred as '{}'. Automatic detection may be ambiguous and can \
         produce incorrect text. Pass encoding= to specify the source encoding.",
        encoding.name()
    );
    Ok(text)
}

/// `bytes.decode(charset, errors="replace")`, `None` for a charset Python
/// does not know.
pub(crate) fn decode_replace(bytes: &[u8], charset: &str) -> Option<String> {
    let name = charset.trim().to_lowercase().replace(['_', ' '], "-");
    Some(match name.as_str() {
        "ascii" | "us-ascii" | "646" | "ansi-x3.4-1968" | "iso-ir-6" | "cp367" | "us" => {
            bytes.iter().map(|b| if b.is_ascii() { char::from(*b) } else { '\u{fffd}' }).collect()
        }
        "latin-1" | "latin1" | "iso-8859-1" | "iso8859-1" | "iso-ir-100" | "l1" | "cp819"
        | "8859" | "latin" => bytes.iter().map(|b| char::from(*b)).collect(),
        "utf-8" | "utf8" | "u8" | "utf" | "cp65001" => String::from_utf8_lossy(bytes).into_owned(),
        "utf-8-sig" => {
            String::from_utf8_lossy(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes))
                .into_owned()
        }
        "windows-1252" | "cp1252" | "1252" => bytes
            .iter()
            .map(|b| match b {
                0x81 | 0x8d | 0x8f | 0x90 | 0x9d => '\u{fffd}',
                _ => WINDOWS_1252
                    .decode_without_bom_handling(&[*b])
                    .0
                    .chars()
                    .next()
                    .unwrap_or('\u{fffd}'),
            })
            .collect(),
        "utf-16" | "utf16" | "u16" => {
            if let Some(rest) = bytes.strip_prefix(b"\xfe\xff") {
                UTF_16BE.decode_without_bom_handling(rest).0.into_owned()
            } else {
                let rest = bytes.strip_prefix(b"\xff\xfe").unwrap_or(bytes);
                UTF_16LE.decode_without_bom_handling(rest).0.into_owned()
            }
        }
        _ => {
            let label = match name.strip_prefix("cp") {
                Some(page) if page.starts_with("125") => format!("windows-{page}"),
                Some("932") => "shift_jis".to_owned(),
                Some("949") => "euc-kr".to_owned(),
                Some("936") => "gbk".to_owned(),
                Some("950") => "big5".to_owned(),
                Some(page) => format!("ibm{page}"),
                None => name.clone(),
            };
            let encoding = Encoding::for_label(label.as_bytes())
                .or_else(|| Encoding::for_label(label.replace('-', "_").as_bytes()))?;
            encoding.decode_without_bom_handling(bytes).0.into_owned()
        }
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn detects_encodings() {
        assert_eq!(detect_file_encoding("\u{feff}é".as_bytes()).unwrap(), "é");
        assert_eq!(detect_file_encoding(b"\xff\xfeh\0i\0").unwrap(), "hi");
        assert_eq!(detect_file_encoding(b"h\0i\0").unwrap(), "hi");
        assert_eq!(detect_file_encoding(b"\xff\xfe\0\0h\0\0\0").unwrap(), "h");
        assert_eq!(detect_file_encoding(b"Un caf\xe9 au lait").unwrap(), "Un café au lait");
        assert_eq!(
            detect_file_encoding("charset=cp1250 é".as_bytes()).unwrap(),
            "charset=cp1250 é"
        );
        // -- windows-1250 by its name, which chardetng takes for windows-1252 --
        let named = detect_file_encoding(b"charset=windows-1250 \xb9").unwrap();
        assert!(named.ends_with('\u{105}'));
        assert!(detect_file_encoding(b"\x01\0\x02\x03\x04\x05\x06").is_err());
        assert_eq!(decode_replace(b"\xe9\x80", "ASCII").unwrap(), "\u{fffd}\u{fffd}");
        assert_eq!(decode_replace(b"\xe9\x80", "iso-8859-1").unwrap(), "é\u{80}");
        assert_eq!(decode_replace(b"\x81\x80", "cp1252").unwrap(), "\u{fffd}€");
        assert_eq!(decode_replace(b"", "no-such"), None);
    }
}
