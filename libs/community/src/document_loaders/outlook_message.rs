//! Outlook `.msg` files, as `OutlookMessageLoader` of
//! `langchain_community.document_loaders.email` (which reads them with
//! `extract_msg`).
//!
//! The file is an OLE compound file; one document is made of it, with the
//! message body as content and `source`, `subject`, `sender` and `date` as
//! metadata, read the way `extract_msg.Message` reads them:
//!
//! - `body` is the `PR_BODY` string stream (`__substg1.0_1000`);
//! - `subject` is `PR_SUBJECT` (`__substg1.0_0037`);
//! - `sender` is the `From` field of the transport headers
//!   (`__substg1.0_007D`, RFC 2047 words decoded) when they exist, else
//!   `PR_SENDER_NAME <PR_SENDER_SMTP_ADDRESS>`;
//! - `date` is `PR_CLIENT_SUBMIT_TIME` of sent messages, in the local time
//!   zone, written as Python's `str(datetime)`
//!   (`2024-01-02 03:04:05+01:00`), since metadata is JSON here; `null` for
//!   unsent messages, as `None` in Python.
//!
//! Strings are UTF-16 when `PR_STORE_SUPPORT_MASK` says so, else in the
//! code page of `PR_MESSAGE_CODEPAGE` (ISO-8859-15 when absent).
//!
//! Without a `PR_BODY` stream the body comes from the compressed RTF body
//! (`PR_RTF_COMPRESSED`, `__substg1.0_10090102`, decompressed as
//! `compressed_rtf`), de-encapsulated as `RTFDE` does when the RTF holds
//! encapsulated plain text (`\fromtext`); files whose RTF encapsulates HTML
//! or nothing fail to load, as their body is `None` in Python.
//!
//! Dates past the year 4500 markers are `extract_msg`'s null dates
//! (`NullDate`, `NULL_DATE`), naive datetimes; dates before 1970 are naive,
//! as `olefile.filetime2datetime` makes them.

use std::io::{Cursor, Read as _};
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt as _};
use langchain_core::{BaseLoader, Document, Error, Result};
use serde_json::{Map, Value};

use super::common::read_file;

/// Largest file read.
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// FILETIME of the Unix epoch.
const UNIX_EPOCH_FILETIME: u64 = 116_444_736_000_000_000;

/// Loads one Outlook `.msg` file as one document.
#[derive(Debug, Clone)]
pub struct OutlookMessageLoader {
    path: PathBuf,
}

impl OutlookMessageLoader {
    /// A loader of `path`. Fails, as in Python, when it is not a file.
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            return Err(Error::InvalidInput(format!(
                "File path {} is not a valid file",
                path.display()
            )));
        }
        Ok(Self { path })
    }

    async fn document(&self) -> Result<Document> {
        let data = read_file(self.path.clone(), MAX_FILE_BYTES, "message").await?;
        let source = self.path.display().to_string();
        tokio::task::spawn_blocking(move || parse(&data, source))
            .await
            .map_err(|e| Error::Parse(format!("the parsing task failed: {e}")))?
    }
}

#[async_trait]
impl BaseLoader for OutlookMessageLoader {
    async fn load(&self) -> Result<Vec<Document>> {
        Ok(vec![self.document().await?])
    }

    fn lazy_load(&self) -> BoxStream<'_, Result<Document>> {
        stream::once(self.document()).boxed()
    }
}

/// The message in `data`, as a document with `source` in its metadata.
pub(crate) fn parse(data: &[u8], source: String) -> Result<Document> {
    let mut message = Message::open(data)?;
    let body = message
        .body()?
        .ok_or_else(|| Error::Parse(format!("{source}: the message has no plain text body")))?;
    let mut metadata = Map::new();
    metadata.insert("source".into(), Value::String(source));
    metadata.insert("subject".into(), message.string("0037")?.map_or(Value::Null, Value::String));
    metadata.insert("sender".into(), message.sender()?.map_or(Value::Null, Value::String));
    metadata.insert("date".into(), message.date().map_or(Value::Null, Value::String));
    Ok(Document { id: None, page_content: body, metadata })
}

/// The top-level message of a compound file.
struct Message {
    file: cfb::CompoundFile<Cursor<Vec<u8>>>,
    /// `(tag, value)` of the fixed-size properties.
    properties: Vec<(u32, [u8; 8])>,
}

impl Message {
    fn open(data: &[u8]) -> Result<Self> {
        let file = cfb::CompoundFile::open(Cursor::new(data.to_vec()))
            .map_err(|e| Error::Parse(format!("not an Outlook message: {e}")))?;
        let mut message = Self { file, properties: Vec::new() };
        // The top-level properties stream has a 32-byte header, then
        // 16-byte entries: tag, flags, value.
        if let Some(stream) = message.stream("/__properties_version1.0")? {
            message.properties = stream
                .get(32..)
                .unwrap_or_default()
                .as_chunks::<16>()
                .0
                .iter()
                .filter_map(|entry| {
                    let tag = u32::from_le_bytes(entry.get(..4)?.try_into().ok()?);
                    let value: [u8; 8] = entry.get(8..16)?.try_into().ok()?;
                    Some((tag, value))
                })
                .collect();
        }
        Ok(message)
    }

    fn stream(&mut self, path: &str) -> Result<Option<Vec<u8>>> {
        if !self.file.is_stream(path) {
            return Ok(None);
        }
        let mut data = Vec::new();
        self.file
            .open_stream(path)
            .and_then(|mut s| s.read_to_end(&mut data))
            .map_err(|e| Error::Parse(format!("cannot read {path}: {e}")))?;
        Ok(Some(data))
    }

    /// A fixed-size property, by `id` and `kind` (`0x0003` for 32-bit
    /// integers, `0x0040` for times).
    fn property(&self, id: u16, kind: u16) -> Option<[u8; 8]> {
        let tag = (u32::from(id) << 16) | u32::from(kind);
        self.properties.iter().find(|(t, _)| *t == tag).map(|(_, v)| *v)
    }

    fn integer(&self, id: u16) -> Option<u32> {
        self.property(id, 0x0003).map(|v| u32::from_le_bytes([v[0], v[1], v[2], v[3]]))
    }

    /// `areStringsUnicode`: `PR_STORE_SUPPORT_MASK & STORE_UNICODE_OK`, else
    /// whether any stream is a UTF-16 string.
    fn unicode(&self) -> bool {
        match self.integer(0x340D) {
            Some(mask) => mask & 0x40000 != 0,
            None => self
                .file
                .read_root_storage()
                .any(|entry| entry.name().to_ascii_uppercase().ends_with("001F")),
        }
    }

    /// `getStringStream("__substg1.0_{id}")`.
    fn string(&mut self, id: &str) -> Result<Option<String>> {
        let unicode = self.unicode();
        let suffix = if unicode { "001F" } else { "001E" };
        let Some(raw) = self.stream(&format!("/__substg1.0_{id}{suffix}"))? else {
            return Ok(None);
        };
        if unicode {
            let units: Vec<u16> =
                raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
            return String::from_utf16(&units)
                .map(Some)
                .map_err(|e| Error::Parse(format!("bad UTF-16 string: {e}")));
        }
        let encoding = match self.integer(0x3FFD) {
            None => encoding_rs::ISO_8859_15,
            Some(page) => code_page(page)
                .ok_or_else(|| Error::Parse(format!("unsupported code page {page}")))?,
        };
        let (text, _, bad) = encoding.decode(&raw);
        if bad {
            return Err(Error::Parse(format!("the string is not valid {}", encoding.name())));
        }
        Ok(Some(text.into_owned()))
    }

    /// `body`: `PR_BODY`, else the plain text de-encapsulated from the RTF
    /// body.
    fn body(&mut self) -> Result<Option<String>> {
        if let Some(body) = self.string("1000")? {
            return Ok(Some(body));
        }
        let Some(compressed) = self.stream("/__substg1.0_10090102")? else {
            return Ok(None);
        };
        if compressed.is_empty() {
            return Ok(None);
        }
        let rtf = decompress_rtf(&compressed)?;
        if rtf.is_empty() {
            return Ok(None);
        }
        let Some(end) = rtf.iter().rposition(|b| *b == b'}') else {
            return Err(Error::Parse("Invalid RTF data received.".into()));
        };
        Ok(deencapsulate_text(&rtf[..=end]).filter(|t| !t.is_empty()))
    }

    /// `sender`: the `From` header, else the sender's name and address.
    fn sender(&mut self) -> Result<Option<String>> {
        if let Some(headers) = self.string("007D")?.filter(|h| !h.is_empty()) {
            let headers = headers
                .strip_prefix("Microsoft Mail Internet Headers Version 2.0")
                .map_or(headers.as_str(), str::trim_start);
            return Ok(header(headers, "from").map(|v| decode_rfc2047(&v.replace("\r\n", ""))));
        }
        let name = self.string("0C1A")?;
        let address = self.string("5D01")?;
        Ok(match (name, address) {
            (None, address) => address,
            (Some(name), None) => Some(name),
            (Some(name), Some(address)) => Some(format!("{name} <{address}>")),
        })
    }

    /// `date`: the submit time of sent messages, in the local time zone.
    fn date(&self) -> Option<String> {
        let unsent = self.integer(0x0E07).unwrap_or(0) & 8 != 0;
        if unsent {
            return None;
        }
        let raw = u64::from_le_bytes(self.property(0x0039, 0x0040)?);
        Some(filetime_to_string(raw))
    }
}

/// Python's `str(datetime)` of a naive datetime.
fn naive_string(time: chrono::NaiveDateTime) -> String {
    let micros = time.format("%.6f").to_string();
    let fraction = if micros == ".000000" { String::new() } else { micros };
    format!("{}{fraction}", time.format("%Y-%m-%d %H:%M:%S"))
}

/// `filetimeToDatetime`, written as Python's `str(datetime)`.
fn filetime_to_string(raw: u64) -> String {
    let naive = |y, mo, d, h, mi| {
        chrono::NaiveDate::from_ymd_opt(y, mo, d)
            .and_then(|d| d.and_hms_opt(h, mi, 0))
            .unwrap_or_default()
    };
    if raw < UNIX_EPOCH_FILETIME {
        // olefile: 1601-01-01 plus the 100 ns intervals, naive.
        let micros = i64::try_from(raw / 10).unwrap_or(i64::MAX);
        let time = naive(1601, 1, 1, 0, 0) + chrono::Duration::microseconds(micros);
        return naive_string(time);
    }
    if raw == 915_151_392_000_000_000 {
        return naive_string(naive(4500, 12, 31, 23, 59));
    }
    if raw == 915_046_235_400_000_000 {
        return naive_string(naive(4500, 8, 31, 23, 59));
    }
    #[allow(clippy::cast_precision_loss)]
    let seconds = (raw - UNIX_EPOCH_FILETIME) as f64 / 10_000_000.0;
    if raw > 915_000_000_000_000_000 {
        // NullDate(1970, 1, 1, 1) + timedelta(seconds=...), capped at
        // datetime.max.
        #[allow(clippy::cast_possible_truncation)]
        let micros = (seconds * 1_000_000.0).round() as i64;
        let max = chrono::NaiveDate::from_ymd_opt(9999, 12, 31)
            .and_then(|d| d.and_hms_micro_opt(23, 59, 59, 999_999))
            .unwrap_or_default();
        let time = naive(1970, 1, 1, 1, 0)
            .checked_add_signed(chrono::Duration::microseconds(micros))
            .filter(|t| *t <= max)
            .unwrap_or(max);
        return naive_string(time);
    }
    let since = i64::try_from(raw - UNIX_EPOCH_FILETIME).unwrap_or(i64::MAX);
    let Some(time) = chrono::DateTime::from_timestamp(since / 10_000_000, 0) else {
        return String::new();
    };
    let time = time + chrono::Duration::microseconds((since % 10_000_000) / 10);
    let local = time.with_timezone(&chrono::Local);
    let micros = local.format("%.6f").to_string();
    let fraction = if micros == ".000000" { String::new() } else { micros };
    format!("{}{fraction}{}", local.format("%Y-%m-%d %H:%M:%S"), local.format("%:z"))
}

/// The dictionary `compressed_rtf` starts with (MS-OXRTFCP).
const RTF_PREBUF: &[u8] = b"{\\rtf1\\ansi\\mac\\deff0\\deftab720{\\fonttbl;}{\\f0\\fnil \\froman \\fswiss \\fmodern \\fscript \\fdecor MS Sans SerifSymbolArialTimes New RomanCourier{\\colortbl\\red0\\green0\\blue0\r\n\\par \\pard\\plain\\f0\\fs20\\b\\i\\u\\tab\\tx";

/// `compressed_rtf.decompress`: `MELA` data is stored as is, `LZFu` data is
/// LZ77 over a 4 KiB ring dictionary.
pub(crate) fn decompress_rtf(data: &[u8]) -> Result<Vec<u8>> {
    let bad = |what: &str| Error::Parse(format!("compressed RTF: {what}"));
    let word = |at: usize| {
        data.get(at..at + 4)
            .and_then(|b| b.try_into().ok())
            .map(u32::from_le_bytes)
            .ok_or_else(|| bad("the header is cut short"))
    };
    let comp_size = word(0)? as usize;
    let raw_size = word(4)? as usize;
    let comp_type = word(8)?;
    let end = (comp_size + 4).min(data.len());
    let body = data.get(16..end).unwrap_or_default();
    match comp_type {
        0x414C_454D => Ok(body.iter().take(raw_size).copied().collect()),
        0x7546_5A4C => {
            let mut dict = [0u8; 4096];
            dict[..RTF_PREBUF.len()].copy_from_slice(RTF_PREBUF);
            let mut write = RTF_PREBUF.len();
            let mut out = Vec::with_capacity(raw_size);
            let mut pos = 0;
            'outer: while pos < body.len() {
                let control = body[pos];
                pos += 1;
                for bit in 0..8 {
                    if pos >= body.len() {
                        break 'outer;
                    }
                    if control & (1 << bit) == 0 {
                        let byte = body[pos];
                        pos += 1;
                        out.push(byte);
                        dict[write] = byte;
                        write = (write + 1) % 4096;
                    } else {
                        let Some(pair) = body.get(pos..pos + 2) else { break 'outer };
                        pos += 2;
                        let token = u16::from_be_bytes([pair[0], pair[1]]);
                        let offset = usize::from(token >> 4);
                        let length = usize::from(token & 0xF) + 2;
                        if offset == write {
                            break 'outer;
                        }
                        for i in 0..length {
                            let byte = dict[(offset + i) % 4096];
                            out.push(byte);
                            dict[write] = byte;
                            write = (write + 1) % 4096;
                        }
                    }
                }
            }
            Ok(out)
        }
        _ => Err(bad("unknown compression type")),
    }
}

/// Destinations whose text is not part of the body.
const SKIPPED_DESTINATIONS: &[&str] = &[
    "fonttbl",
    "colortbl",
    "stylesheet",
    "info",
    "pict",
    "header",
    "footer",
    "headerl",
    "headerr",
    "footerl",
    "footerr",
    "listtable",
    "listoverridetable",
    "generator",
    "themedata",
    "colorschememapping",
    "latentstyles",
    "datastore",
    "xmlnstbl",
    "rsidtbl",
    "mmathPr",
    "pgdsctbl",
    "filetbl",
    "revtbl",
    "object",
    "fldinst",
    "userprops",
    "operator",
    "author",
];

/// The plain text RTFDE de-encapsulates from RTF that encapsulates text
/// (`\fromtext` in the header); `None` when it encapsulates HTML or
/// nothing.
pub(crate) fn deencapsulate_text(rtf: &[u8]) -> Option<String> {
    let head = &rtf[..rtf.len().min(1024)];
    let has = |word: &[u8]| {
        head.windows(word.len() + 1)
            .any(|w| w.starts_with(word) && !w[word.len()].is_ascii_alphanumeric())
    };
    if has(b"\\fromhtml1") || !has(b"\\fromtext") {
        return None;
    }
    let mut encoding = encoding_rs::WINDOWS_1252;
    #[derive(Clone)]
    struct State {
        skip: bool,
        uc: usize,
        htmlrtf: bool,
    }
    let mut stack: Vec<State> = Vec::new();
    let mut state = State { skip: false, uc: 1, htmlrtf: false };
    let mut out = String::new();
    let mut bytes: Vec<u8> = Vec::new();
    let mut pending_skip = 0usize;
    let flush =
        |bytes: &mut Vec<u8>, out: &mut String, encoding: &'static encoding_rs::Encoding| {
            if !bytes.is_empty() {
                out.push_str(&encoding.decode_without_bom_handling(bytes).0);
                bytes.clear();
            }
        };
    let mut i = 0;
    let mut first_in_group = false;
    while i < rtf.len() {
        let c = rtf[i];
        match c {
            b'{' => {
                flush(&mut bytes, &mut out, encoding);
                stack.push(state.clone());
                first_in_group = true;
                i += 1;
                continue;
            }
            b'}' => {
                flush(&mut bytes, &mut out, encoding);
                state = stack.pop().unwrap_or(State { skip: false, uc: 1, htmlrtf: false });
                i += 1;
            }
            b'\\' => {
                let next = rtf.get(i + 1).copied().unwrap_or(b' ');
                if next == b'\'' {
                    let hex = rtf.get(i + 2..i + 4).and_then(|h| std::str::from_utf8(h).ok());
                    i += 4;
                    if pending_skip > 0 {
                        pending_skip -= 1;
                    } else if let Some(byte) = hex.and_then(|h| u8::from_str_radix(h, 16).ok())
                        && !state.skip
                        && !state.htmlrtf
                    {
                        bytes.push(byte);
                    }
                } else if next == b'*' {
                    state.skip = true;
                    i += 2;
                } else if matches!(next, b'\\' | b'{' | b'}') {
                    if pending_skip > 0 {
                        pending_skip -= 1;
                    } else if !state.skip && !state.htmlrtf {
                        bytes.push(next);
                    }
                    i += 2;
                } else if next.is_ascii_alphabetic() {
                    let start = i + 1;
                    let mut j = start;
                    while j < rtf.len() && rtf[j].is_ascii_alphabetic() {
                        j += 1;
                    }
                    let word = std::str::from_utf8(&rtf[start..j]).unwrap_or_default();
                    let num_start = j;
                    if j < rtf.len() && rtf[j] == b'-' {
                        j += 1;
                    }
                    while j < rtf.len() && rtf[j].is_ascii_digit() {
                        j += 1;
                    }
                    let param: Option<i64> =
                        std::str::from_utf8(&rtf[num_start..j]).ok().and_then(|n| n.parse().ok());
                    if j < rtf.len() && rtf[j] == b' ' {
                        j += 1;
                    }
                    i = j;
                    if first_in_group && SKIPPED_DESTINATIONS.contains(&word) {
                        state.skip = true;
                    }
                    match word {
                        "ansicpg" => {
                            if let Some(page) = param.and_then(|p| u32::try_from(p).ok())
                                && let Some(e) = code_page(page)
                            {
                                flush(&mut bytes, &mut out, encoding);
                                encoding = e;
                            }
                        }
                        "htmlrtf" => {
                            flush(&mut bytes, &mut out, encoding);
                            state.htmlrtf = param != Some(0);
                        }
                        "uc" => state.uc = param.and_then(|p| usize::try_from(p).ok()).unwrap_or(1),
                        "u" if !state.skip && !state.htmlrtf => {
                            flush(&mut bytes, &mut out, encoding);
                            let code = param.unwrap_or(0);
                            let code = if code < 0 { code + 65536 } else { code };
                            if let Some(ch) = u32::try_from(code).ok().and_then(char::from_u32) {
                                out.push(ch);
                            }
                            pending_skip = state.uc;
                        }
                        "par" | "line" if !state.skip && !state.htmlrtf => bytes.push(b'\n'),
                        "tab" if !state.skip && !state.htmlrtf => bytes.push(b'\t'),
                        _ => {}
                    }
                } else {
                    // Control symbols such as `\~` (non-breaking space).
                    if next == b'~' && !state.skip && !state.htmlrtf {
                        bytes.push(0xA0);
                    }
                    i += 2;
                }
            }
            b'\r' | b'\n' => i += 1,
            _ => {
                if pending_skip > 0 {
                    pending_skip -= 1;
                } else if !state.skip && !state.htmlrtf {
                    bytes.push(c);
                }
                i += 1;
            }
        }
        first_in_group = false;
    }
    flush(&mut bytes, &mut out, encoding);
    Some(out)
}

/// The encoding of a Windows code page, for the pages Outlook writes.
fn code_page(page: u32) -> Option<&'static encoding_rs::Encoding> {
    let label = match page {
        65001 => "utf-8",
        20127 => "us-ascii",
        28591 => "iso-8859-1",
        28605 => "iso-8859-15",
        874 => "windows-874",
        932 => "shift_jis",
        936 => "gbk",
        949 => "euc-kr",
        950 => "big5",
        1250..=1258 => {
            return encoding_rs::Encoding::for_label(format!("windows-{page}").as_bytes());
        }
        20866 => "koi8-r",
        21866 => "koi8-u",
        50220 => "iso-2022-jp",
        51932 => "euc-jp",
        54936 => "gb18030",
        28592..=28604 => {
            return encoding_rs::Encoding::for_label(
                format!("iso-8859-{}", page - 28590).as_bytes(),
            );
        }
        _ => return None,
    };
    encoding_rs::Encoding::for_label(label.as_bytes())
}

/// The first `name` field of RFC 822 headers (`compat32`: folded lines
/// keep their line breaks).
fn header(headers: &str, name: &str) -> Option<String> {
    let mut value: Option<String> = None;
    for line in headers.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']).is_empty() {
            break;
        }
        if line.starts_with([' ', '\t']) {
            if let Some(v) = value.as_mut() {
                v.push_str(line);
            }
            continue;
        }
        if value.is_some() {
            break;
        }
        if let Some((field, rest)) = line.split_once(':')
            && field.trim().eq_ignore_ascii_case(name)
        {
            value = Some(rest.trim_start_matches([' ', '\t']).to_owned());
        }
    }
    value.map(|v| v.trim_end_matches(['\r', '\n']).to_owned())
}

/// `email.header.decode_header` joined as `extract_msg` joins it: encoded
/// words (`=?charset?B|Q?...?=`) decoded, whitespace between two of them
/// dropped and, when there is one, the start of each line left-trimmed.
fn decode_rfc2047(text: &str) -> String {
    if !text.lines().any(|line| next_word(line).is_some()) {
        return text.to_owned();
    }
    let mut out = String::new();
    for line in text.lines() {
        let mut rest = line.trim_start();
        let mut pending_space = String::new();
        let mut after_word = false;
        while let Some((start, length, decoded)) = next_word(rest) {
            let between = &rest[..start];
            if after_word && between.chars().all(char::is_whitespace) && !between.is_empty() {
                pending_space.clear();
            } else {
                out.push_str(&pending_space);
                pending_space.clear();
                out.push_str(between);
            }
            out.push_str(&decoded);
            rest = &rest[start + length..];
            after_word = true;
            if rest.chars().all(char::is_whitespace) && !rest.is_empty() {
                pending_space = rest.to_owned();
                rest = "";
            }
        }
        out.push_str(&pending_space);
        out.push_str(rest);
    }
    out
}

/// The first encoded word of `text`: its start, length and text.
fn next_word(text: &str) -> Option<(usize, usize, String)> {
    let mut from = 0;
    while let Some(offset) = text[from..].find("=?") {
        let start = from + offset;
        if let Some((length, decoded)) = encoded_word(&text[start..]) {
            return Some((start, length, decoded));
        }
        from = start + 2;
    }
    None
}

/// The length and text of the encoded word at the start of `text`.
fn encoded_word(text: &str) -> Option<(usize, String)> {
    let inner = text.strip_prefix("=?")?;
    let (charset, inner) = inner.split_once('?')?;
    let mut chars = inner.chars();
    let mode = chars.next()?.to_ascii_lowercase();
    let inner = inner.get(1..)?.strip_prefix('?')?;
    let end = inner.find("?=")?;
    let payload = &inner[..end];
    let length = 2 + charset.len() + 3 + end + 2;
    let bytes = match mode {
        'b' => base64_decode(payload)?,
        'q' => {
            let raw = payload.as_bytes();
            let mut out = Vec::new();
            let mut i = 0;
            while i < raw.len() {
                match raw[i] {
                    b'_' => out.push(b' '),
                    b'=' if i + 2 < raw.len() => {
                        let hex = std::str::from_utf8(&raw[i + 1..i + 3]).ok()?;
                        out.push(u8::from_str_radix(hex, 16).ok()?);
                        i += 2;
                    }
                    other => out.push(other),
                }
                i += 1;
            }
            out
        }
        _ => return None,
    };
    let label = charset.split('*').next().unwrap_or(charset);
    let encoding = encoding_rs::Encoding::for_label(label.as_bytes())?;
    let (decoded, _, _) = encoding.decode(&bytes);
    Some((length, decoded.into_owned()))
}

fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut buffer = 0u32;
    let mut bits = 0;
    for c in text.bytes().filter(|c| *c != b'=') {
        let value = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buffer >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers_and_encoded_words() {
        let headers = "Received: x\r\nFrom: =?utf-8?B?SsO8cmdlbg==?=\r\n =?utf-8?Q?_M=C3=BCller?= <j@x.de>\r\nTo: a\r\n\r\nbody";
        let from = header(headers, "FROM").unwrap();
        assert_eq!(decode_rfc2047(&from.replace("\r\n", "")), "Jürgen Müller <j@x.de>");
        assert_eq!(decode_rfc2047("plain"), "plain");
        assert_eq!(code_page(1252).unwrap().name(), "windows-1252");
        assert_eq!(code_page(28592).unwrap().name(), "ISO-8859-2");
    }

    #[test]
    fn compressed_rtf_spec_example() {
        assert_eq!(RTF_PREBUF.len(), 207);
        // MS-OXRTFCP 4.1.1.
        let data = [
            0x2d, 0x00, 0x00, 0x00, 0x2b, 0x00, 0x00, 0x00, 0x4c, 0x5a, 0x46, 0x75, 0xf1, 0xc5,
            0xc7, 0xa7, 0x03, 0x00, 0x0a, 0x00, 0x72, 0x63, 0x70, 0x67, 0x31, 0x32, 0x35, 0x42,
            0x32, 0x0a, 0xf3, 0x20, 0x68, 0x65, 0x6c, 0x09, 0x00, 0x20, 0x62, 0x77, 0x05, 0xb0,
            0x6c, 0x64, 0x7d, 0x0a, 0x80, 0x0f, 0xa0,
        ];
        let out = decompress_rtf(&data).unwrap();
        assert_eq!(out, b"{\\rtf1\\ansi\\ansicpg1252\\pard hello world}\r\n");
        let mut mela = vec![0u8; 16];
        mela[0..4].copy_from_slice(&15u32.to_le_bytes());
        mela[4..8].copy_from_slice(&3u32.to_le_bytes());
        mela[8..12].copy_from_slice(&0x414C_454Du32.to_le_bytes());
        mela.extend_from_slice(b"abc");
        assert_eq!(decompress_rtf(&mela).unwrap(), b"abc");
    }

    #[test]
    fn deencapsulates_text_only() {
        let rtf = b"{\\rtf1\\ansi\\ansicpg1252\\fromtext \\deff0{\\fonttbl{\\f0\\fswiss Arial;}}{\\*\\generator Riched20;}Hello\\par caf\\'e9 \\u8364?\\tab x\\{y\\}}";
        assert_eq!(deencapsulate_text(rtf).unwrap(), "Hello\ncaf\u{e9} \u{20ac}\tx{y}");
        assert!(deencapsulate_text(b"{\\rtf1\\ansi\\fromhtml1 \\fromtext x}").is_none());
        assert!(deencapsulate_text(b"{\\rtf1\\ansi plain}").is_none());
        let html = b"{\\rtf1\\fromtext {\\*\\htmltag <b>}\\htmlrtf {hidden}\\htmlrtf0 shown}";
        assert_eq!(deencapsulate_text(html).unwrap(), "shown");
    }

    #[test]
    fn null_dates() {
        assert_eq!(filetime_to_string(915_151_392_000_000_000), "4500-12-31 23:59:00");
        assert_eq!(filetime_to_string(915_046_235_400_000_000), "4500-08-31 23:59:00");
        assert_eq!(filetime_to_string(0), "1601-01-01 00:00:00");
        assert!(filetime_to_string(915_100_000_000_000_000).starts_with("4500-"));
    }
}
