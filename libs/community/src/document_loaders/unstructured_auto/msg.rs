//! `unstructured.partition.msg` on top of `python-oxmsg` 0.0.2: Outlook
//! messages and their attachments.

use std::collections::HashMap;
use std::io::{Cursor, Read};

use langchain_core::{Error, Result};
use serde_json::{Map, Value};

use super::super::unstructured_elements::{Element, apply_metadata, py_strip};
use super::super::unstructured_email::partition_text;
use super::super::unstructured_html::partition_html;
use super::encoding::{decode_replace, utf_8};
use super::filetype::FileType;
use super::{Arguments, attach, common_metadata, partition_attachment};

const PTYP_STRING8: u16 = 0x1e;
const PTYP_STRING: u16 = 0x1f;
const PTYP_TIME: u16 = 0x40;
const PTYP_BINARY: u16 = 0x102;

const PID_BODY: u16 = 0x1000;
/// `PID_HTML` and `PID_BODY_HTML`
const PID_HTML: u16 = 0x1013;

/// `oxmsg.domain.encodings`: the Python codec of a code page, for the ones
/// Windows writes. The EBCDIC, DOS and Mac pages are not supported.
fn encoding_name(page: u32) -> Result<String> {
    Ok(match page {
        874 | 1250..=1258 => format!("windows-{page}"),
        866 => "ibm866".into(),
        932 => "shift_jis".into(),
        936 => "gb2312".into(),
        949 | 51949 => "euc-kr".into(),
        950 => "big5".into(),
        1200 => "utf-16le".into(),
        1201 => "utf-16be".into(),
        10000 => "macintosh".into(),
        10007 => "x-mac-cyrillic".into(),
        20127 => "us-ascii".into(),
        20866 => "koi8-r".into(),
        21866 => "koi8-u".into(),
        20932 | 51932 => "euc-jp".into(),
        28591..=28598 | 28603 | 28605 => format!("iso-8859-{}", page - 28590),
        28599 => "windows-1254".into(),
        50220..=50222 => "iso-2022-jp".into(),
        51936 => "gbk".into(),
        54936 => "gb18030".into(),
        65001 => "utf-8".into(),
        _ => {
            return Err(Error::Parse(format!(
                "UnrecognizedCodePageError: the code-page {page} specified in this message is not \
                 a supported character encoding"
            )));
        }
    })
}

/// `bytes.decode(encoding)`
fn decode(bytes: &[u8], encoding: &str) -> Result<String> {
    if encoding == "utf-8" {
        return utf_8(bytes).map(str::to_owned);
    }
    decode_replace(bytes, encoding).filter(|text| !text.contains('\u{fffd}')).ok_or_else(|| {
        Error::Parse(format!("UnicodeDecodeError: '{encoding}' codec can't decode the property"))
    })
}

/// `oxmsg.storage.Storage` with its `Properties`.
struct Storage {
    streams: HashMap<String, Vec<u8>>,
    /// The type, id and value of the properties, sorted by id.
    properties: Vec<(u16, u16, [u8; 8])>,
    string_encoding: String,
    body_encoding: String,
}

type File<'a> = cfb::CompoundFile<Cursor<&'a [u8]>>;

impl Storage {
    /// The storage at `path`; `header` is the size of the header of its
    /// properties stream.
    fn read(file: &mut File<'_>, path: &str, header: usize) -> Result<Self> {
        let failed = |e: std::io::Error| Error::Parse(format!("cannot read {path}: {e}"));
        let entries: Vec<_> = file
            .read_storage(path)
            .map_err(failed)?
            .filter(cfb::Entry::is_stream)
            .map(|entry| (entry.name().to_owned(), entry.path().to_owned()))
            .collect();
        let mut streams = HashMap::new();
        for (name, path) in entries {
            let mut data = Vec::new();
            file.open_stream(path)
                .and_then(|mut stream| stream.read_to_end(&mut data))
                .map_err(failed)?;
            streams.insert(name, data);
        }
        let name = "__properties_version1.0";
        let stream =
            streams.get(name).ok_or_else(|| Error::Parse(format!("KeyError: '{name}'")))?;
        let segments = stream.get(header..).unwrap_or_default().as_chunks::<16>().0;
        let mut properties: Vec<(u16, u16, [u8; 8])> = segments
            .iter()
            .map(|[a, b, c, d, _, _, _, _, value @ ..]| {
                (u16::from_le_bytes([*a, *b]), u16::from_le_bytes([*c, *d]), *value)
            })
            .collect();
        let page = |id: u16| {
            let value = properties.iter().find(|p| p.1 == id).map(|p| p.2);
            value
                .map(|[a, b, c, d, ..]| encoding_name(u32::from_le_bytes([a, b, c, d])))
                .transpose()
        };
        // -- PID_MESSAGE_CODEPAGE and PID_INTERNET_CODEPAGE --
        let string_encoding = page(0x3ffd)?.unwrap_or_else(|| "iso-8859-15".into());
        let body_encoding = page(0x3fde)?.unwrap_or_else(|| string_encoding.clone());
        properties.sort_by_key(|p| p.1);
        Ok(Self { streams, properties, string_encoding, body_encoding })
    }

    fn stream(&self, id: u16, kind: u16) -> Result<&[u8]> {
        let name = format!("__substg1.0_{id:04X}{kind:04X}");
        match self.streams.get(&name) {
            Some(data) => Ok(data),
            None => Err(Error::Parse(format!("KeyError: '{name}'"))),
        }
    }

    /// `binary_prop_value`
    fn binary(&self, id: u16) -> Result<Option<&[u8]>> {
        let found = self.properties.iter().any(|p| p.1 == id && p.0 == PTYP_BINARY);
        found.then(|| self.stream(id, PTYP_BINARY)).transpose()
    }

    /// `str_prop_value`, `None` for an empty string too.
    fn string(&self, id: u16) -> Result<Option<String>> {
        let is_string = |kind| kind == PTYP_STRING || kind == PTYP_STRING8;
        let Some((kind, ..)) = self.properties.iter().find(|p| p.1 == id && is_string(p.0)) else {
            return Ok(None);
        };
        let encoding = match *kind {
            PTYP_STRING => "utf-16le",
            _ if id == PID_BODY => &self.body_encoding,
            _ => &self.string_encoding,
        };
        let text = decode(self.stream(id, *kind)?, encoding)?;
        Ok(Some(text).filter(|t| !t.is_empty()))
    }

    /// `date_prop_value(id).isoformat()`
    fn date(&self, id: u16) -> Result<Option<String>> {
        let Some((.., value)) = self.properties.iter().rfind(|p| p.1 == id && p.0 == PTYP_TIME)
        else {
            return Ok(None);
        };
        let seconds = i64::try_from(u64::from_le_bytes(*value) / 10_000_000).unwrap_or(i64::MAX);
        // -- the seconds from 1601 to 1970 --
        chrono::DateTime::from_timestamp(seconds - 11_644_473_600, 0)
            .filter(|_| seconds < 265_046_774_400)
            .map(|time| Some(time.format("%Y-%m-%dT%H:%M:%S+00:00").to_string()))
            .ok_or_else(|| Error::Parse("OverflowError: date value out of range".into()))
    }
}

/// `dict(HeaderParser().parsestr(headers))`: the first value of each name.
fn parse_headers(text: &str) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = Vec::new();
    let mut known = false;
    let text = text.replace("\r\n", "\n").replace('\r', "\n");
    for line in text.split_inclusive('\n') {
        if line.starts_with([' ', '\t']) {
            if known && let Some((_, value)) = headers.last_mut() {
                value.push_str(line);
            }
            continue;
        }
        if line.starts_with("From ") {
            known = false;
            continue;
        }
        let Some((name, value)) = line.split_once(':') else { break };
        if !name.bytes().all(|b| matches!(b, 0x21..=0x7e)) {
            break;
        }
        known = !name.is_empty();
        if known {
            headers.push((name.to_owned(), value.to_owned()));
        }
    }
    let mut out: Vec<(String, String)> = Vec::new();
    for (name, value) in headers {
        if !out.iter().any(|(n, _)| n.eq_ignore_ascii_case(&name)) {
            let value = value.trim_start_matches([' ', '\t', '\r', '\n']);
            out.push((name, value.trim_end_matches(['\r', '\n']).to_owned()));
        }
    }
    out
}

/// `_split_addresses`: commas in quoted names and comments do not count.
fn split_addresses(addresses: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let (mut start, mut quoted, mut depth, mut escaped) = (0, false, 0_usize, false);
    for (i, c) in addresses.char_indices() {
        if escaped {
            escaped = false;
        } else if c == '\\' && (quoted || depth > 0) {
            escaped = true;
        } else if quoted {
            quoted = c != '"';
        } else if c == '(' {
            depth += 1;
        } else if c == ')' && depth > 0 {
            depth -= 1;
        } else if depth > 0 {
        } else if c == '"' {
            quoted = true;
        } else if c == ',' {
            parts.push(py_strip(&addresses[start..i]));
            start = i + 1;
        }
    }
    parts.push(py_strip(&addresses[start..]));
    parts
}

/// `Message.sender`
fn sender(message: &Storage, headers: &[(String, String)]) -> Result<Option<String>> {
    let from = headers.iter().find(|(name, _)| name.eq_ignore_ascii_case("from"));
    if let Some((_, value)) = from.filter(|(_, value)| !value.is_empty()) {
        return Ok(Some(value.clone()));
    }
    let name = message.string(0x0c1a)?.unwrap_or_default();
    let address = match message.string(0x0c1f)? {
        Some(address) => Some(address),
        None => message.string(0x5d01)?,
    };
    match (address, py_strip(&name)) {
        (Some(address), "") => Ok(Some(format!("<{address}>"))),
        (Some(address), name) => Ok(Some(format!("\"{name}\" <{address}>"))),
        // -- PID_SENT_REPRESENTING_NAME --
        (None, _) => message.string(0x0042),
    }
}

/// `_attachment_file_name`
fn safe_name(name: Option<String>) -> String {
    let name = name.unwrap_or_default().replace('\\', "/").replace('\0', "");
    match name.rsplit('/').next().unwrap_or_default() {
        "" | "." | ".." => "unknown".into(),
        name => name.to_owned(),
    }
}

/// `partition_msg`
pub(super) fn partition_msg(
    data: &[u8],
    filename: Option<&str>,
    last_modified: Option<&str>,
    arguments: &Arguments<'_>,
) -> Result<Vec<Element>> {
    let mut file = File::open(Cursor::new(data)).map_err(|e| {
        Error::Parse(format!("ValueError: msg_file is not an Outlook MSG file: {e}"))
    })?;
    let message = Storage::read(&mut file, "/", 32)?;
    let headers = parse_headers(&message.string(0x007d)?.unwrap_or_default());
    if headers.iter().any(|(name, value)| name == "Content-Type" && value.contains("encrypted")) {
        tracing::warn!("Encrypted email detected. Partitioner will return an empty list.");
        return Ok(Vec::new());
    }
    let mut storages: Vec<String> = file
        .read_root_storage()
        .filter(cfb::Entry::is_storage)
        .map(|entry| entry.name().to_owned())
        .collect();
    storages.sort();
    let sent_date = message.date(0x0039)?;
    let last_modified = last_modified.map(str::to_owned).or(sent_date);

    let html = match message.binary(PID_HTML)?.filter(|html| !html.is_empty()) {
        Some(html) => Some(decode(html, &message.body_encoding)?),
        None => message.string(PID_HTML)?,
    };
    let mut elements = match html {
        Some(html) => partition_html(&html, arguments.html)?,
        None => partition_text(&message.string(PID_BODY)?.unwrap_or_default())?,
    };
    let common = common_metadata(filename, last_modified.as_deref(), FileType::MSG);
    apply_metadata(&mut elements, arguments.languages, &common);

    let mut meta = Map::new();
    let header =
        |name: &str| headers.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| v);
    for (key, name) in [("bcc_recipient", "bcc"), ("cc_recipient", "cc")] {
        if let Some(value) = header(name).filter(|v| !v.is_empty()) {
            meta.insert(key.into(), Value::from(split_addresses(value)));
        }
    }
    if let Some(id) = header("message-id") {
        let id = id.strip_prefix('<').unwrap_or(id);
        meta.insert("email_message_id".into(), Value::from(id.strip_suffix('>').unwrap_or(id)));
    }
    if let Some(sender) = sender(&message, &headers)? {
        meta.insert("sent_from".into(), Value::from(split_addresses(&sender)));
    }
    let mut recipients = Vec::new();
    for name in storages.iter().filter(|name| name.starts_with("__recip_version1.0_#")) {
        let recipient = Storage::read(&mut file, &format!("/{name}"), 8)?;
        // -- PID_SMTP_ADDRESS, else PID_EMAIL_ADDRESS --
        let address = match recipient.string(0x39fe)? {
            Some(address) => Some(address),
            None => recipient.string(0x3003)?,
        };
        recipients.push(address.unwrap_or_default());
    }
    if !recipients.is_empty() {
        meta.insert("sent_to".into(), Value::from(recipients));
    }
    if let Some(subject) = message.string(0x0037)? {
        meta.insert("subject".into(), Value::from(subject));
    }
    for element in &mut elements {
        element.metadata.extend(meta.clone());
    }

    let message_name = filename.map(Value::from);
    for name in storages.iter().filter(|name| name.starts_with("__attach_version1.0_#")) {
        let attachment = Storage::read(&mut file, &format!("/{name}"), 8)?;
        let name = safe_name(attachment.string(0x3707)?);
        let modified = attachment.date(0x3008)?.or_else(|| last_modified.clone());
        let data = attachment.binary(0x3701)?.unwrap_or_default();
        let mut found =
            partition_attachment(data, Some(&name), modified.as_deref(), None, arguments)?;
        attach(&mut found, message_name.as_ref());
        elements.extend(found);
    }
    Ok(elements)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::io::Write;

    use super::super::super::unstructured_elements::LanguageOptions;
    use super::super::super::unstructured_html::HtmlOptions;
    use super::*;

    fn storage(
        file: &mut cfb::CompoundFile<Cursor<Vec<u8>>>,
        path: &str,
        header: usize,
        properties: &[(u16, u16, &[u8])],
    ) {
        let mut stream = vec![0; header];
        for (id, kind, value) in properties {
            stream.extend(kind.to_le_bytes());
            stream.extend(id.to_le_bytes());
            stream.extend([0; 4]);
            if matches!(*kind, PTYP_TIME | 3) {
                stream.extend(*value);
            } else {
                stream.extend([0; 8]);
                let name = format!("{path}/__substg1.0_{id:04X}{kind:04X}");
                file.create_stream(name).unwrap().write_all(value).unwrap();
            }
        }
        let name = format!("{path}/__properties_version1.0");
        file.create_stream(name).unwrap().write_all(&stream).unwrap();
    }

    #[test]
    fn message_with_attachment() {
        let mut file = cfb::CompoundFile::create(Cursor::new(Vec::new())).unwrap();
        let headers = b"From: \"Doe, J\" <j@x.y>, k@x.y\r\nCC: a@b.c (d, e),\r\n f@g.h\r\n\
            Message-ID: <1@x>\r\n\r\n";
        // -- 2020-01-01 --
        let date = 132_223_104_000_000_000_u64.to_le_bytes();
        let subject: Vec<u8> = "Caf\u{e9}".encode_utf16().flat_map(u16::to_le_bytes).collect();
        storage(
            &mut file,
            "",
            32,
            &[
                (0x007d, PTYP_STRING8, headers),
                (0x0037, PTYP_STRING, &subject),
                (0x0039, PTYP_TIME, &date),
                (0x3fde, 3, &[0xe9, 0xfd, 0, 0, 0, 0, 0, 0]),
                (PID_HTML, PTYP_BINARY, "<p>Hello to the w\u{f6}rld.</p>".as_bytes()),
            ],
        );
        file.create_storage("/__recip_version1.0_#00000000").unwrap();
        storage(
            &mut file,
            "/__recip_version1.0_#00000000",
            8,
            &[(0x3003, PTYP_STRING8, b"to@x.y")],
        );
        file.create_storage("/__attach_version1.0_#00000000").unwrap();
        storage(
            &mut file,
            "/__attach_version1.0_#00000000",
            8,
            &[(0x3707, PTYP_STRING8, b"..\\dir/t.csv"), (0x3701, PTYP_BINARY, b"a,b\n1,2\n")],
        );
        let data = file.into_inner().into_inner();
        let languages = LanguageOptions::default();
        let arguments = Arguments { languages: &languages, html: HtmlOptions::default() };
        let elements = super::super::partition(&data, Some("d/m.msg"), None, None, &arguments);
        let Ok(elements) = elements else { unreachable!() };
        assert_eq!(elements.len(), 2);
        assert_eq!(elements[0].text, "Hello to the w\u{f6}rld.");
        let meta = serde_json::to_value(&elements[0].metadata).unwrap();
        for (key, value) in [
            ("sent_from", serde_json::json!(["\"Doe, J\" <j@x.y>", "k@x.y"])),
            ("cc_recipient", serde_json::json!(["a@b.c (d, e)", "f@g.h"])),
            ("email_message_id", "1@x".into()),
            ("sent_to", serde_json::json!(["to@x.y"])),
            ("subject", "Caf\u{e9}".into()),
            ("last_modified", "2020-01-01T00:00:00+00:00".into()),
            ("filename", "m.msg".into()),
            ("filetype", "application/vnd.ms-outlook".into()),
        ] {
            assert_eq!(meta[key], value, "{key}");
        }
        assert_eq!(elements[1].category, "Table");
        assert_eq!(elements[1].metadata["filename"], "t.csv");
        assert_eq!(elements[1].metadata["attached_to_filename"], "d/m.msg");
        assert_eq!(elements[1].metadata["last_modified"], "2020-01-01T00:00:00+00:00");
    }
}
