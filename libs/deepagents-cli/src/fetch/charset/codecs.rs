//! Python's codecs, as `charset_normalizer` and `requests` use them:
//! `bytes.decode(codec, errors)` with `strict`, `ignore` or `replace`.
//!
//! Single-byte codecs and the stateless CJK codecs are driven by tables
//! generated from Python; the UTF codecs and the stateful CJK codecs (`hz`,
//! `iso2022_*`) are ports of CPython's decoders, with the same error spans.
//! A Python string can hold a lone surrogate (`utf_7` makes them); a Rust
//! string cannot, so U+FFFD stands in for one.

use std::collections::HashMap;
use std::sync::OnceLock;

use super::tables::{mbcs, sbcs};

/// The `errors` argument of `bytes.decode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Errors {
    /// Fail on the first error.
    Strict,
    /// Drop undecodable bytes.
    Ignore,
    /// One U+FFFD per error.
    Replace,
}

/// Why a decode failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeError {
    /// `LookupError`: no such codec.
    Unknown,
    /// `UnicodeDecodeError`.
    Invalid,
}

/// Output with Python's error-handler semantics.
struct Out {
    text: String,
    errors: Errors,
    failed: bool,
}

impl Out {
    fn new(errors: Errors, capacity: usize) -> Self {
        Self { text: String::with_capacity(capacity), errors, failed: false }
    }

    /// An error: returns `false` when decoding must stop.
    fn error(&mut self) -> bool {
        match self.errors {
            Errors::Strict => {
                self.failed = true;
                false
            }
            Errors::Ignore => true,
            Errors::Replace => {
                self.text.push('\u{fffd}');
                true
            }
        }
    }

    fn finish(self) -> Result<String, DecodeError> {
        if self.failed { Err(DecodeError::Invalid) } else { Ok(self.text) }
    }
}

/// `bytes.decode(codec, errors)` for the codecs `charset_normalizer` knows.
pub(crate) fn decode(codec: &str, bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    match codec {
        "utf_8" => Ok(decode_utf8(bytes, errors)?),
        "utf_8_sig" => decode_utf8(bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes), errors),
        "utf_16" => {
            if let Some(rest) = bytes.strip_prefix(b"\xff\xfe") {
                decode_utf16(rest, false, errors)
            } else if let Some(rest) = bytes.strip_prefix(b"\xfe\xff") {
                decode_utf16(rest, true, errors)
            } else {
                decode_utf16(bytes, false, errors)
            }
        }
        "utf_16_le" => decode_utf16(bytes, false, errors),
        "utf_16_be" => decode_utf16(bytes, true, errors),
        "utf_32" => {
            if let Some(rest) = bytes.strip_prefix(b"\xff\xfe\x00\x00") {
                decode_utf32(rest, false, errors)
            } else if let Some(rest) = bytes.strip_prefix(b"\x00\x00\xfe\xff") {
                decode_utf32(rest, true, errors)
            } else {
                decode_utf32(bytes, false, errors)
            }
        }
        "utf_32_le" => decode_utf32(bytes, false, errors),
        "utf_32_be" => decode_utf32(bytes, true, errors),
        "utf_7" => decode_utf7(bytes, errors),
        "hz" => decode_hz(bytes, errors),
        _ => {
            if let Some(config) = iso2022_config(codec) {
                return decode_iso2022(config, bytes, errors);
            }
            if let Some(table) = sbcs_table(codec) {
                return decode_sbcs(table, bytes, errors);
            }
            if let Some(trie) = trie(codec) {
                return decode_trie(trie, bytes, errors);
            }
            Err(DecodeError::Unknown)
        }
    }
}

/// Whether Python has the codec.
pub(crate) fn known(codec: &str) -> bool {
    matches!(
        codec,
        "utf_8"
            | "utf_8_sig"
            | "utf_16"
            | "utf_16_le"
            | "utf_16_be"
            | "utf_32"
            | "utf_32_le"
            | "utf_32_be"
            | "utf_7"
            | "hz"
    ) || iso2022_config(codec).is_some()
        || sbcs_table(codec).is_some()
        || trie(codec).is_some()
}

// ---------------------------------------------------------------------------
// UTF
// ---------------------------------------------------------------------------

fn decode_utf8(mut bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    let mut out = Out::new(errors, bytes.len());
    loop {
        match std::str::from_utf8(bytes) {
            Ok(text) => {
                out.text.push_str(text);
                break;
            }
            Err(error) => {
                let (valid, rest) = bytes.split_at(error.valid_up_to());
                // Valid by construction.
                out.text.push_str(std::str::from_utf8(valid).unwrap_or_default());
                if !out.error() {
                    break;
                }
                match error.error_len() {
                    Some(len) => bytes = &rest[len..],
                    None => break,
                }
            }
        }
    }
    out.finish()
}

fn decode_utf16(bytes: &[u8], big: bool, errors: Errors) -> Result<String, DecodeError> {
    let unit = |i: usize| {
        let pair = [bytes[i], bytes[i + 1]];
        if big { u16::from_be_bytes(pair) } else { u16::from_le_bytes(pair) }
    };
    let mut out = Out::new(errors, bytes.len() / 2);
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 >= bytes.len() {
            // "truncated data": the rest.
            out.error();
            break;
        }
        let u = unit(i);
        if !(0xd800..0xe000).contains(&u) {
            out.text.push(char::from_u32(u32::from(u)).unwrap_or('\u{fffd}'));
            i += 2;
            continue;
        }
        if u >= 0xdc00 {
            // "illegal encoding"
            if !out.error() {
                break;
            }
            i += 2;
            continue;
        }
        if i + 3 >= bytes.len() {
            // "unexpected end of data": the rest.
            out.error();
            break;
        }
        let low = unit(i + 2);
        if (0xdc00..0xe000).contains(&low) {
            let c = 0x10000 + ((u32::from(u) - 0xd800) << 10) + (u32::from(low) - 0xdc00);
            out.text.push(char::from_u32(c).unwrap_or('\u{fffd}'));
            i += 4;
        } else {
            // "illegal UTF-16 surrogate"
            if !out.error() {
                break;
            }
            i += 2;
        }
    }
    out.finish()
}

fn decode_utf32(bytes: &[u8], big: bool, errors: Errors) -> Result<String, DecodeError> {
    let mut out = Out::new(errors, bytes.len() / 4);
    let (units, rest) = bytes.as_chunks::<4>();
    for &unit in units {
        let value = if big { u32::from_be_bytes(unit) } else { u32::from_le_bytes(unit) };
        match char::from_u32(value) {
            Some(c) => out.text.push(c),
            None => {
                if !out.error() {
                    return out.finish();
                }
            }
        }
    }
    if !rest.is_empty() {
        out.error();
    }
    out.finish()
}

/// CPython's `PyUnicode_DecodeUTF7Stateful`, not stateful.
fn decode_utf7(bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    let is_base64 = |c: u8| c.is_ascii_alphanumeric() || c == b'+' || c == b'/';
    let from_base64 = |c: u8| -> u32 {
        match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            _ => 63,
        }
    };
    let direct = |c: u8| c <= 127 && c != b'+';
    let mut out = Out::new(errors, bytes.len());
    let push = |out: &mut Out, c: u32| out.text.push(char::from_u32(c).unwrap_or('\u{fffd}'));
    let mut in_shift = false;
    let mut bits = 0u32;
    let mut buffer = 0u32;
    let mut surrogate = 0u32;
    let mut i = 0;
    let len = bytes.len();
    while i < len {
        let ch = bytes[i];
        if in_shift {
            if is_base64(ch) {
                buffer = (buffer << 6) | from_base64(ch);
                bits += 6;
                i += 1;
                if bits >= 16 {
                    let out_ch = buffer >> (bits - 16);
                    bits -= 16;
                    buffer &= (1 << bits) - 1;
                    if surrogate != 0 {
                        if (0xdc00..0xe000).contains(&out_ch) {
                            push(
                                &mut out,
                                0x10000 + ((surrogate - 0xd800) << 10) + (out_ch - 0xdc00),
                            );
                            surrogate = 0;
                            continue;
                        }
                        push(&mut out, surrogate);
                        surrogate = 0;
                    }
                    if (0xd800..0xdc00).contains(&out_ch) {
                        surrogate = out_ch;
                    } else {
                        push(&mut out, out_ch);
                    }
                }
            } else {
                in_shift = false;
                if bits > 0 && (bits >= 6 || buffer != 0) {
                    // "partial character in shift sequence" / "non-zero
                    // padding bits in shift sequence": up to and with `ch`.
                    i += 1;
                    if !out.error() {
                        return out.finish();
                    }
                    continue;
                }
                if surrogate != 0 && direct(ch) {
                    push(&mut out, surrogate);
                }
                surrogate = 0;
                if ch == b'-' {
                    i += 1;
                }
            }
        } else if ch == b'+' {
            i += 1;
            if i < len && bytes[i] == b'-' {
                i += 1;
                out.text.push('+');
            } else if i < len && !is_base64(bytes[i]) {
                i += 1;
                // "ill-formed sequence"
                if !out.error() {
                    return out.finish();
                }
            } else {
                in_shift = true;
                surrogate = 0;
                bits = 0;
                buffer = 0;
            }
        } else if direct(ch) {
            i += 1;
            out.text.push(char::from(ch));
        } else {
            i += 1;
            // "unexpected special character"
            if !out.error() {
                return out.finish();
            }
        }
    }
    if in_shift && (surrogate != 0 || bits >= 6 || (bits > 0 && buffer != 0)) {
        // "unterminated shift sequence"
        out.error();
    }
    out.finish()
}

// ---------------------------------------------------------------------------
// Single-byte codecs
// ---------------------------------------------------------------------------

fn sbcs_table(codec: &str) -> Option<&'static [char; 256]> {
    static TABLES: OnceLock<HashMap<&'static str, [char; 256]>> = OnceLock::new();
    TABLES
        .get_or_init(|| {
            sbcs::SBCS
                .iter()
                .map(|&(name, chars)| {
                    let mut table = ['\u{fffe}'; 256];
                    for (slot, c) in table.iter_mut().zip(chars.chars()) {
                        *slot = c;
                    }
                    (name, table)
                })
                .collect()
        })
        .get(codec)
}

fn decode_sbcs(table: &[char; 256], bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    let mut out = Out::new(errors, bytes.len());
    for &b in bytes {
        let c = table[usize::from(b)];
        if c == '\u{fffe}' {
            if !out.error() {
                break;
            }
        } else {
            out.text.push(c);
        }
    }
    out.finish()
}

// ---------------------------------------------------------------------------
// Stateless CJK codecs
// ---------------------------------------------------------------------------

/// A trie cell.
#[derive(Debug, Clone, Copy)]
enum Cell {
    Char(char),
    Error(usize),
    Node(usize),
    Multi(&'static str),
    Gb4,
    Jamo,
}

struct Trie {
    nodes: Vec<[Cell; 256]>,
}

fn build_trie(trie: &'static mbcs::Trie) -> Trie {
    let mut chars = trie.chars.chars();
    let nodes = trie
        .nodes
        .iter()
        .map(|segments| {
            let mut row = [Cell::Error(1); 256];
            let mut lo = 0usize;
            for &segment in *segments {
                let hi = (segment >> 24) as usize;
                let kind = (segment >> 16) & 0xff;
                let value = (segment & 0xffff) as usize;
                for cell in &mut row[lo..=hi] {
                    *cell = match kind {
                        0 => Cell::Char(chars.next().unwrap_or('\u{fffd}')),
                        1 => Cell::Error(value),
                        2 => Cell::Node(value),
                        3 => Cell::Multi(trie.multi.get(value).copied().unwrap_or("\u{fffd}")),
                        4 => Cell::Gb4,
                        _ => Cell::Jamo,
                    };
                }
                lo = hi + 1;
            }
            row
        })
        .collect();
    Trie { nodes }
}

fn trie(codec: &str) -> Option<&'static Trie> {
    static TRIES: OnceLock<HashMap<&'static str, OnceLock<Trie>>> = OnceLock::new();
    let tries =
        TRIES.get_or_init(|| mbcs::TRIES.iter().map(|t| (t.name, OnceLock::new())).collect());
    let slot = tries.get(codec)?;
    let source = mbcs::TRIES.iter().find(|t| t.name == codec)?;
    Some(slot.get_or_init(|| build_trie(source)))
}

/// One unit at the start of `bytes`: `Ok((consumed, output))`, or
/// `Err(Some(n))` for an error of `n` bytes, `Err(None)` when the input
/// ends inside the unit (an error spanning the rest).
fn trie_unit(trie: &Trie, bytes: &[u8]) -> Result<(usize, Unit), Option<usize>> {
    let mut node = 0;
    let mut depth = 0;
    loop {
        let Some(&b) = bytes.get(depth) else { return Err(None) };
        match trie.nodes[node][usize::from(b)] {
            Cell::Char(c) => return Ok((depth + 1, Unit::Char(c))),
            Cell::Multi(s) => return Ok((depth + 1, Unit::Str(s))),
            Cell::Error(n) => return Err(Some(n)),
            Cell::Node(next) => {
                node = next;
                depth += 1;
            }
            Cell::Gb4 => return gb18030_four(bytes).map(|c| (4, Unit::Char(c))),
            Cell::Jamo => return euc_kr_jamo(bytes).map(|c| (8, Unit::Char(c))),
        }
    }
}

enum Unit {
    Char(char),
    Str(&'static str),
}

fn gb18030_four(bytes: &[u8]) -> Result<char, Option<usize>> {
    if bytes.len() < 4 {
        return Err(None);
    }
    let (c, c2, c3, c4) = (bytes[0], bytes[1], bytes[2], bytes[3]);
    if !(0x81..=0xfe).contains(&c3) || !(0x30..=0x39).contains(&c4) {
        return Err(Some(1));
    }
    let c = i64::from(c) - 0x81;
    let tail = (i64::from(c2) - 0x30) * 1260 + (i64::from(c3) - 0x81) * 10 + (i64::from(c4) - 0x30);
    if (0..4).contains(&c) {
        let lseq = c * 12600 + tail;
        let found = mbcs::GB18030_RUNS
            .iter()
            .find(|&&(start, _, len)| (i64::from(start)..i64::from(start + len)).contains(&lseq));
        if let Some(&(start, cp, _)) = found {
            let offset = u32::try_from(lseq - i64::from(start)).unwrap_or(0);
            return char::from_u32(cp + offset).ok_or(Some(1));
        }
    } else if c >= 15 {
        let lseq = 0x10000 + (c - 15) * 12600 + tail;
        if lseq <= 0x10ffff {
            return u32::try_from(lseq).ok().and_then(char::from_u32).ok_or(Some(1));
        }
    }
    Err(Some(1))
}

fn euc_kr_jamo(bytes: &[u8]) -> Result<char, Option<usize>> {
    if bytes.len() < 8 {
        return Err(None);
    }
    if bytes[2] != 0xa4 || bytes[4] != 0xa4 || bytes[6] != 0xa4 {
        return Err(Some(1));
    }
    let parts = [
        mbcs::JAMO_CHO[usize::from(bytes[3])],
        mbcs::JAMO_JUNG[usize::from(bytes[5])],
        mbcs::JAMO_JONG[usize::from(bytes[7])],
    ];
    if parts.contains(&u16::MAX) {
        return Err(Some(1));
    }
    let offset: u32 = parts.iter().map(|&p| u32::from(p)).sum();
    char::from_u32(mbcs::JAMO_BASE + offset).ok_or(Some(1))
}

fn decode_trie(trie: &Trie, bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    let mut out = Out::new(errors, bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match trie_unit(trie, &bytes[i..]) {
            Ok((n, Unit::Char(c))) => {
                out.text.push(c);
                i += n;
            }
            Ok((n, Unit::Str(s))) => {
                out.text.push_str(s);
                i += n;
            }
            Err(n) => {
                if !out.error() {
                    break;
                }
                match n {
                    Some(n) => i += n,
                    None => break,
                }
            }
        }
    }
    out.finish()
}

/// A double-byte charset lookup through an EUC trie: the 7-bit pair
/// `(c, c2)` as `prefix + (c | 0x80, c2 ^ 0x80)`.
fn euc_lookup(codec: &str, prefix: &[u8], c: u8, c2: u8) -> Option<Unit> {
    let trie = trie(codec)?;
    let mut node = 0;
    for &b in prefix.iter().chain([c | 0x80, c2 ^ 0x80].iter()) {
        match trie.nodes[node][usize::from(b)] {
            Cell::Node(next) => node = next,
            Cell::Char(ch) => return Some(Unit::Char(ch)),
            Cell::Multi(s) => return Some(Unit::Str(s)),
            // KS X 1001's 0x2454 is the filler, U+3164, outside EUC-KR's
            // make-up sequences.
            Cell::Jamo => return Some(Unit::Char('\u{3164}')),
            Cell::Error(_) | Cell::Gb4 => return None,
        }
    }
    None
}

// ---------------------------------------------------------------------------
// HZ
// ---------------------------------------------------------------------------

/// CPython's `hz` decoder (`_codecs_cn.c`).
fn decode_hz(bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    let mut out = Out::new(errors, bytes.len());
    let mut gb = false;
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        let step: Result<usize, Option<usize>> = if c == b'~' {
            match bytes.get(i + 1) {
                None => Err(None),
                Some(b'~') if !gb => {
                    out.text.push('~');
                    Ok(2)
                }
                Some(b'{') if !gb => {
                    gb = true;
                    Ok(2)
                }
                Some(b'\n') if !gb => Ok(2),
                Some(b'}') if gb => {
                    gb = false;
                    Ok(2)
                }
                Some(_) => Err(Some(1)),
            }
        } else if c & 0x80 != 0 {
            Err(Some(1))
        } else if !gb {
            out.text.push(char::from(c));
            Ok(1)
        } else {
            match bytes.get(i + 1) {
                None => Err(None),
                Some(&c2) => match euc_lookup("gb2312", &[], c, c2) {
                    Some(Unit::Char(ch)) => {
                        out.text.push(ch);
                        Ok(2)
                    }
                    Some(Unit::Str(s)) => {
                        out.text.push_str(s);
                        Ok(2)
                    }
                    None => Err(Some(1)),
                },
            }
        };
        match step {
            Ok(n) => i += n,
            Err(n) => {
                if !out.error() {
                    break;
                }
                match n {
                    Some(n) => i += n,
                    None => break,
                }
            }
        }
    }
    out.finish()
}

// ---------------------------------------------------------------------------
// ISO-2022
// ---------------------------------------------------------------------------

const DBCS: u16 = 0x80;
const ASCII: u16 = b'B' as u16;
const JISX0201_R: u16 = b'J' as u16;
const JISX0201_K: u16 = b'I' as u16;
const JISX0208: u16 = b'B' as u16 | DBCS;
const JISX0208_O: u16 = b'@' as u16 | DBCS;
const JISX0212: u16 = b'D' as u16 | DBCS;
const GB2312: u16 = b'A' as u16 | DBCS;
const KSC5601: u16 = b'C' as u16 | DBCS;
const JISX0213_2000_1: u16 = b'O' as u16 | DBCS;
const JISX0213_2: u16 = b'P' as u16 | DBCS;
const JISX0213_2004_1: u16 = b'Q' as u16 | DBCS;
const ISO8859_1: u16 = b'A' as u16;
const ISO8859_7: u16 = b'F' as u16;

struct Iso2022 {
    /// Designatable charsets, with the probed table decoding each.
    designations: &'static [(u16, &'static str)],
    no_shift: bool,
    use_g2: bool,
    jisx0208_ext: bool,
}

fn iso2022_config(codec: &str) -> Option<&'static Iso2022> {
    static JP: Iso2022 = Iso2022 {
        designations: &[
            (JISX0208, "iso2022:JIS0208"),
            (JISX0208_O, "iso2022:JIS0208_O"),
            (JISX0201_R, ""),
        ],
        no_shift: true,
        use_g2: false,
        jisx0208_ext: true,
    };
    static JP1: Iso2022 = Iso2022 {
        designations: &[
            (JISX0208, "iso2022:JIS0208"),
            (JISX0208_O, "iso2022:JIS0208_O"),
            (JISX0212, "iso2022:JIS0212"),
            (JISX0201_R, ""),
        ],
        no_shift: true,
        use_g2: false,
        jisx0208_ext: true,
    };
    static JP2: Iso2022 = Iso2022 {
        designations: &[
            (JISX0208, "iso2022:JIS0208_2"),
            (JISX0208_O, "iso2022:JIS0208_O"),
            (JISX0212, "iso2022:JIS0212"),
            (KSC5601, "iso2022:KSC5601"),
            (GB2312, "iso2022:GB2312_94"),
            (JISX0201_R, ""),
            (ISO8859_1, ""),
            (ISO8859_7, ""),
        ],
        no_shift: true,
        use_g2: true,
        jisx0208_ext: true,
    };
    static JP2004: Iso2022 = Iso2022 {
        designations: &[
            (JISX0213_2004_1, "iso2022:JIS0213_2004_1"),
            (JISX0213_2, "iso2022:JIS0213_2_2004"),
            (JISX0208, "iso2022:JIS0208_2004"),
        ],
        no_shift: true,
        use_g2: false,
        jisx0208_ext: true,
    };
    static JP3: Iso2022 = Iso2022 {
        designations: &[
            (JISX0213_2000_1, "iso2022:JIS0213_2000_1"),
            (JISX0213_2, "iso2022:JIS0213_2_2000"),
            (JISX0208, "iso2022:JIS0208_3"),
        ],
        no_shift: true,
        use_g2: false,
        jisx0208_ext: true,
    };
    static JPEXT: Iso2022 = Iso2022 {
        designations: &[
            (JISX0208, "iso2022:JIS0208_EXT"),
            (JISX0208_O, "iso2022:JIS0208_O"),
            (JISX0212, "iso2022:JIS0212"),
            (JISX0201_R, ""),
            (JISX0201_K, ""),
        ],
        no_shift: true,
        use_g2: false,
        jisx0208_ext: true,
    };
    static KR: Iso2022 = Iso2022 {
        designations: &[(KSC5601, "iso2022:KSC5601_KR")],
        no_shift: false,
        use_g2: false,
        jisx0208_ext: false,
    };
    Some(match codec {
        "iso2022_jp" => &JP,
        "iso2022_jp_1" => &JP1,
        "iso2022_jp_2" => &JP2,
        "iso2022_jp_2004" => &JP2004,
        "iso2022_jp_3" => &JP3,
        "iso2022_jp_ext" => &JPEXT,
        "iso2022_kr" => &KR,
        _ => return None,
    })
}

/// A designated charset's decoder over its `width` bytes: the output, or
/// the error length.
fn iso2022_charset(config: &Iso2022, charset: u16, data: &[u8]) -> Result<Unit, usize> {
    let c = data[0];
    match charset {
        JISX0201_R => Ok(Unit::Char(match c {
            0x5c => '\u{a5}',
            0x7e => '\u{203e}',
            _ => char::from(c),
        })),
        JISX0201_K => (0x21..=0x5f)
            .contains(&c)
            .then(|| Unit::Char(char::from_u32(0xff61 - 0x21 + u32::from(c)).unwrap_or('\u{fffd}')))
            .ok_or(1),
        _ => {
            let table = config
                .designations
                .iter()
                .find(|(mark, _)| *mark == charset)
                .and_then(|(_, name)| trie(name))
                .ok_or(data.len())?;
            match trie_unit(table, data) {
                Ok((_, unit)) => Ok(unit),
                Err(n) => Err(n.unwrap_or(data.len())),
            }
        }
    }
}

const fn is_escend(c: u8) -> bool {
    c.is_ascii_uppercase() || c == b'@'
}

/// `iso2022processesc`: `Ok(length)` or the error.
fn iso2022_escape(
    config: &Iso2022,
    g: &mut [u16; 3],
    bytes: &[u8],
) -> Result<usize, Option<usize>> {
    const MAX_ESCSEQLEN: usize = 16;
    let mut esclen = 0;
    let mut i = 1;
    while i < MAX_ESCSEQLEN {
        if i >= bytes.len() {
            return Err(None);
        }
        if is_escend(bytes[i]) {
            esclen = i + 1;
            break;
        } else if config.jisx0208_ext
            && i + 1 < bytes.len()
            && bytes[i] == b'&'
            && bytes[i + 1] == b'@'
        {
            i += 2;
        }
        i += 1;
    }
    if i >= MAX_ESCSEQLEN {
        return Err(Some(1));
    }
    let (charset, designation) = match esclen {
        3 => {
            if bytes[1] == b'$' {
                (u16::from(bytes[2]) | DBCS, 0)
            } else {
                let designation = match bytes[1] {
                    b'(' => 0,
                    b')' => 1,
                    b'.' if config.use_g2 => 2,
                    _ => return Err(Some(3)),
                };
                (u16::from(bytes[2]), designation)
            }
        }
        4 => {
            if bytes[1] != b'$' {
                return Err(Some(4));
            }
            let designation = match bytes[2] {
                b'(' => 0,
                b')' => 1,
                _ => return Err(Some(4)),
            };
            (u16::from(bytes[3]) | DBCS, designation)
        }
        6 => {
            if config.jisx0208_ext && bytes[3] == 0x1b && bytes[4] == b'$' && bytes[5] == b'B' {
                (JISX0208, 0)
            } else {
                return Err(Some(6));
            }
        }
        _ => return Err(Some(esclen)),
    };
    if charset != ASCII && !config.designations.iter().any(|(mark, _)| *mark == charset) {
        return Err(Some(esclen));
    }
    g[designation] = charset;
    Ok(esclen)
}

/// CPython's ISO-2022 decoder (`_codecs_iso2022.c`).
fn decode_iso2022(config: &Iso2022, bytes: &[u8], errors: Errors) -> Result<String, DecodeError> {
    const ESC: u8 = 0x1b;
    let mut out = Out::new(errors, bytes.len());
    let mut g = [ASCII; 3];
    let mut shifted = false;
    let mut esc_throughout = false;
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        if esc_throughout {
            out.text.push(char::from(c));
            i += 1;
            if is_escend(c) {
                esc_throughout = false;
            }
            continue;
        }
        let step: Result<usize, Option<usize>> = match c {
            ESC => match bytes.get(i + 1) {
                None => Err(None),
                Some(b'(' | b')' | b'$' | b'.' | b'&') => {
                    iso2022_escape(config, &mut g, &bytes[i..])
                }
                Some(b'N') if config.use_g2 => match bytes.get(i + 2) {
                    None => Err(None),
                    Some(&c3) => {
                        let decoded = match g[2] {
                            ISO8859_1 => (c3 < 0x80).then(|| u32::from(c3) + 0x80),
                            ISO8859_7 => iso8859_7(c3 ^ 0x80),
                            _ => (c3 & 0x80 == 0).then(|| u32::from(c3)),
                        };
                        match decoded.and_then(char::from_u32) {
                            Some(ch) => {
                                out.text.push(ch);
                                Ok(3)
                            }
                            None => Err(Some(3)),
                        }
                    }
                },
                Some(_) => {
                    out.text.push('\u{1b}');
                    esc_throughout = true;
                    Ok(1)
                }
            },
            0x0f if !config.no_shift => {
                shifted = false;
                Ok(1)
            }
            0x0e if !config.no_shift => {
                shifted = true;
                Ok(1)
            }
            b'\n' => {
                shifted = false;
                out.text.push('\n');
                Ok(1)
            }
            _ if c < 0x20 => {
                out.text.push(char::from(c));
                Ok(1)
            }
            _ if c >= 0x80 => Err(Some(1)),
            _ => {
                let charset = if shifted { g[1] } else { g[0] };
                if charset == ASCII {
                    out.text.push(char::from(c));
                    Ok(1)
                } else {
                    let width = if charset & DBCS != 0 { 2 } else { 1 };
                    if i + width > bytes.len() {
                        Err(None)
                    } else {
                        match iso2022_charset(config, charset, &bytes[i..i + width]) {
                            Ok(Unit::Char(ch)) => {
                                out.text.push(ch);
                                Ok(width)
                            }
                            Ok(Unit::Str(s)) => {
                                out.text.push_str(s);
                                Ok(width)
                            }
                            Err(n) => Err(Some(n)),
                        }
                    }
                }
            }
        };
        match step {
            Ok(n) => i += n,
            Err(n) => {
                if !out.error() {
                    break;
                }
                match n {
                    Some(n) => i += n,
                    None => break,
                }
            }
        }
    }
    out.finish()
}

/// `ISO8859_7_DECODE`.
fn iso8859_7(c: u8) -> Option<u32> {
    let c32 = u32::from(c);
    if c < 0xa0 || (c < 0xc0 && (0x288f_3bc9_u32 & (1 << (c - 0xa0))) != 0) {
        Some(c32)
    } else if (0xb4..=0xfe).contains(&c) && (c >= 0xd4 || c != 0xd2) {
        Some(0x02d0 + c32)
    } else {
        match c {
            0xa1 => Some(0x2018),
            0xa2 => Some(0x2019),
            0xaf => Some(0x2015),
            _ => None,
        }
    }
}
