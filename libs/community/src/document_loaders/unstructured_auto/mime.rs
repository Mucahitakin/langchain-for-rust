//! The MIME tree of a message as Python's `email` package builds it
//! (`BytesParser(policy=default)`), with `get_body`, `iter_attachments` and
//! `get_content` of `EmailMessage`.

use langchain_core::{Error, Result};
use mail_parser::MessageParser;

use super::encoding;

/// A MIME part, or the whole message.
#[derive(Debug, Clone, Default)]
pub(crate) struct Part<'a> {
    /// The main type, lower-cased.
    pub maintype: String,
    /// The subtype, lower-cased.
    pub subtype: String,
    charset: Option<String>,
    start: Option<String>,
    disposition: Option<String>,
    filename: Option<String>,
    content_id: Option<String>,
    transfer_encoding: String,
    /// The header block, as it is in the message.
    headers: Vec<&'a [u8]>,
    /// What follows the headers.
    body: &'a [u8],
    /// The parts of a `multipart/*` or `message/*` part.
    children: Vec<Part<'a>>,
}

/// The lines of `data`, ending at `\r\n`, `\r` or `\n`.
fn lines(data: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while let Some(&b) = data.get(i) {
        i += 1;
        if b == b'\r' && data.get(i) == Some(&b'\n') {
            i += 1;
        } else if b != b'\r' && b != b'\n' {
            continue;
        }
        out.push(&data[start..i]);
        start = i;
    }
    if start < data.len() {
        out.push(&data[start..]);
    }
    out
}

fn trim_line_end(line: &[u8]) -> &[u8] {
    line.strip_suffix(b"\r\n")
        .or_else(|| line.strip_suffix(b"\n"))
        .or_else(|| line.strip_suffix(b"\r"))
        .unwrap_or(line)
}

/// Whether `line` is the delimiter line of `boundary`; `Some(true)` for the
/// closing one.
fn boundary_line(line: &[u8], boundary: &[u8]) -> Option<bool> {
    let rest = trim_line_end(line).strip_prefix(b"--")?.strip_prefix(boundary)?;
    let blank = |rest: &[u8]| rest.iter().all(|b| *b == b' ' || *b == b'\t');
    match rest.strip_prefix(b"--") {
        Some(after) if blank(after) => Some(true),
        _ => blank(rest).then_some(false),
    }
}

struct Parser<'a> {
    data: &'a [u8],
    lines: Vec<&'a [u8]>,
    at: usize,
    /// The boundaries of the parts around the current one.
    boundaries: Vec<Vec<u8>>,
}

impl<'a> Parser<'a> {
    /// The next line of the current part.
    fn peek(&self) -> Option<&'a [u8]> {
        let line = *self.lines.get(self.at)?;
        let ends = self.boundaries.iter().any(|b| boundary_line(line, b).is_some());
        (!ends).then_some(line)
    }

    fn next(&mut self) -> Option<&'a [u8]> {
        let line = self.peek()?;
        self.at += 1;
        Some(line)
    }

    fn offset(&self) -> usize {
        self.lines
            .get(self.at)
            .map_or(self.data.len(), |line| line.as_ptr() as usize - self.data.as_ptr() as usize)
    }

    /// Whether a line continues the header block: `headerRE`.
    fn is_header(line: &[u8]) -> bool {
        if line.starts_with(b"From ") || line.starts_with(b" ") || line.starts_with(b"\t") {
            return true;
        }
        let name = line.iter().take_while(|b| matches!(b, 0x21..=0x39 | 0x3b..=0x7e)).count();
        line.get(name) == Some(&b':')
    }

    fn part(&mut self, default: (&str, &str)) -> Part<'a> {
        let mut headers: Vec<&'a [u8]> = Vec::new();
        while let Some(line) = self.peek() {
            if !Self::is_header(line) {
                // -- the blank line after the headers --
                if trim_line_end(line).is_empty() {
                    self.at += 1;
                }
                break;
            }
            self.at += 1;
            headers.push(line);
        }
        let mut part = Part::new(headers, default);
        let start = self.offset();
        if part.maintype == "multipart"
            && let Some(boundary) = part.boundary()
        {
            self.children(&mut part, boundary);
        } else if part.subtype == "delivery-status" && part.maintype == "message" {
            // -- blocks of headers, each a message --
            while self.peek().is_some() {
                let mut block = Vec::new();
                while let Some(line) = self.next() {
                    if trim_line_end(line).is_empty() {
                        break;
                    }
                    block.push(line);
                }
                part.children.push(Part::new(block, ("text", "plain")));
            }
        } else if part.maintype == "message" {
            let child = self.part(("text", "plain"));
            part.children.push(child);
        } else {
            while self.next().is_some() {}
        }
        part.body = &self.data[start..self.offset()];
        // -- the line break before a delimiter line belongs to it --
        if !self.boundaries.is_empty() && self.at < self.lines.len() {
            part.body = trim_line_end(part.body);
        }
        part
    }

    /// The parts of a multipart; none when the delimiter is missing.
    fn children(&mut self, part: &mut Part<'a>, boundary: Vec<u8>) {
        while let Some(line) = self.peek() {
            let Some(close) = boundary_line(line, &boundary) else {
                self.at += 1;
                continue;
            };
            self.at += 1;
            if close {
                break;
            }
            // -- several delimiter lines in a row are one --
            while self.peek().is_some_and(|l| boundary_line(l, &boundary).is_some()) {
                self.at += 1;
            }
            self.boundaries.push(boundary.clone());
            let default =
                if part.subtype == "digest" { ("message", "rfc822") } else { ("text", "plain") };
            let child = self.part(default);
            self.boundaries.pop();
            part.children.push(child);
        }
        // -- the epilogue --
        while self.next().is_some() {}
    }
}

impl<'a> Part<'a> {
    fn new(headers: Vec<&'a [u8]>, default: (&str, &str)) -> Self {
        let mut part = Self { headers, ..Self::default() };
        let mut block = part.headers.concat();
        block.extend_from_slice(b"\r\n\r\n");
        let parsed = MessageParser::default().parse(&block);
        let root = parsed.as_ref().map(mail_parser::Message::root_part);
        let content_type = root.and_then(|root| root.content_type());
        let attribute = |name: &str| {
            content_type.and_then(|c| c.attribute(name)).map(|value| value.trim().to_owned())
        };
        (part.maintype, part.subtype) = match content_type {
            Some(c) if c.subtype().is_some_and(|s| !s.is_empty()) && !c.ctype().is_empty() => {
                (c.ctype().to_lowercase(), c.subtype().unwrap_or_default().to_lowercase())
            }
            Some(_) => ("text".into(), "plain".into()),
            None => (default.0.into(), default.1.into()),
        };
        part.charset = attribute("charset");
        part.start = attribute("start");
        if let Some(root) = root {
            part.disposition = root.content_disposition().map(|d| d.ctype().to_lowercase());
            part.filename = root.attachment_name().map(|name| name.trim().to_owned());
        }
        part.content_id = part.header("content-id");
        part.transfer_encoding =
            part.header("content-transfer-encoding").unwrap_or_default().to_lowercase();
        part
    }

    /// Parses a message.
    pub(crate) fn parse(data: &'a [u8]) -> Self {
        let mut parser = Parser { data, lines: lines(data), at: 0, boundaries: Vec::new() };
        parser.part(("text", "plain"))
    }

    /// The first value of a header, unfolded.
    fn header(&self, name: &str) -> Option<String> {
        let mut found: Option<String> = None;
        for line in &self.headers {
            let text = String::from_utf8_lossy(trim_line_end(line));
            if let Some(value) = &mut found {
                if !text.starts_with([' ', '\t']) {
                    break;
                }
                value.push_str(&text);
            } else if let Some((key, value)) = text.split_once(':')
                && key.eq_ignore_ascii_case(name)
            {
                found = Some(value.to_owned());
            }
        }
        found.map(|value| value.trim().to_owned())
    }

    fn boundary(&self) -> Option<Vec<u8>> {
        let mut block = self.headers.concat();
        block.extend_from_slice(b"\r\n\r\n");
        let parsed = MessageParser::default().parse(&block)?;
        let boundary = parsed.root_part().content_type()?.attribute("boundary")?;
        (!boundary.is_empty()).then(|| boundary.trim_end().as_bytes().to_vec())
    }

    /// `get_filename()`
    pub(crate) fn filename(&self) -> Option<&str> {
        self.filename.as_deref()
    }

    /// `get_content_type()`
    pub(crate) fn content_type(&self) -> String {
        format!("{}/{}", self.maintype, self.subtype)
    }

    fn is_attachment(&self) -> bool {
        self.disposition.as_deref() == Some("attachment")
    }

    /// The root of a `multipart/related` part: the one `start` names.
    fn start_part(&self) -> Option<usize> {
        let start = self.start.as_ref().filter(|s| !s.is_empty())?;
        self.children.iter().position(|c| c.content_id.as_ref() == Some(start))
    }

    fn bodies<'b>(&'b self, found: &mut Vec<&'b Part<'a>>) {
        if self.is_attachment() {
            return;
        }
        if self.maintype == "text" {
            found.push(self);
        } else if self.maintype == "multipart" && self.subtype == "related" {
            if let Some(root) = self.children.get(self.start_part().unwrap_or(0)) {
                root.bodies(found);
            }
        } else if self.maintype == "multipart" {
            for child in &self.children {
                child.bodies(found);
            }
        }
    }

    /// `get_body(preferencelist)` for subtypes of `text`.
    pub(crate) fn body(&self, preference: &[&str]) -> Option<&Part<'a>> {
        let mut found = Vec::new();
        self.bodies(&mut found);
        preference.iter().find_map(|subtype| found.iter().find(|p| p.subtype == *subtype).copied())
    }

    /// `iter_attachments()`
    pub(crate) fn attachments(&self) -> Vec<&Part<'a>> {
        if self.maintype != "multipart" || self.subtype == "alternative" {
            return Vec::new();
        }
        if self.subtype == "related" {
            let root = self.start_part().unwrap_or(0);
            return self
                .children
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != root)
                .map(|c| c.1)
                .collect();
        }
        let mut seen: Vec<&str> = Vec::new();
        self.children
            .iter()
            .filter(|part| {
                let body_type = matches!(
                    (part.maintype.as_str(), part.subtype.as_str()),
                    ("text", "plain" | "html") | ("multipart", "related" | "alternative")
                );
                if body_type && !part.is_attachment() && !seen.contains(&part.subtype.as_str()) {
                    seen.push(&part.subtype);
                    return false;
                }
                true
            })
            .collect()
    }

    /// `get_payload(decode=True)`
    fn payload(&self) -> Vec<u8> {
        match self.transfer_encoding.as_str() {
            "base64" => decode_base64(self.body).unwrap_or_else(|| self.body.to_vec()),
            "quoted-printable" => decode_quoted_printable(self.body),
            "x-uuencode" | "uuencode" | "uue" | "x-uue" => {
                decode_uu(self.body).unwrap_or_else(|| self.body.to_vec())
            }
            _ => self.body.to_vec(),
        }
    }

    /// `_part_content` of a `text/*` part: its text, the encoding detected
    /// when Python does not know the charset.
    pub(crate) fn text(&self) -> Result<String> {
        let payload = self.payload();
        match encoding::decode_replace(&payload, self.charset.as_deref().unwrap_or("ASCII")) {
            Some(text) => Ok(text),
            None => encoding::detect_file_encoding(&payload),
        }
    }

    /// `_file_bytes` of an attachment.
    pub(crate) fn file_bytes(&self) -> Result<Vec<u8>> {
        let unix = |data: &[u8]| {
            let mut out = Vec::with_capacity(data.len());
            for line in lines(data) {
                out.extend_from_slice(trim_line_end(line));
                if trim_line_end(line).len() < line.len() {
                    out.push(b'\n');
                }
            }
            out
        };
        match (self.maintype.as_str(), self.subtype.as_str()) {
            // -- `_serialized_multipart_bytes` --
            ("multipart", _) => {
                let mut out = Vec::new();
                let mut skip = false;
                for line in &self.headers {
                    if !line.starts_with(b" ") && !line.starts_with(b"\t") {
                        let name = line.split(|b| *b == b':').next().unwrap_or_default();
                        skip = name.eq_ignore_ascii_case(b"content-disposition");
                    }
                    if !skip {
                        out.extend_from_slice(line);
                    }
                }
                out.extend_from_slice(b"\n");
                out.extend_from_slice(self.body);
                Ok(unix(&out))
            }
            ("text", _) => self.text().map(String::into_bytes),
            ("audio" | "image" | "video" | "application", _) => Ok(self.payload()),
            ("message", "rfc822" | "external-body") => Ok(self.body.to_vec()),
            ("message", _) => {
                let Some(child) = self.children.first() else {
                    return Err(Error::Parse("list index out of range".into()));
                };
                let mut out = child.headers.concat();
                out.extend_from_slice(b"\n");
                out.extend_from_slice(child.body);
                Ok(unix(&out))
            }
            // -- no content manager has a handler for the type --
            _ => Err(Error::Parse(format!("KeyError: '{}'", self.content_type()))),
        }
    }
}

/// `_encoded_words.decode_b`, leniently; `None` when Python keeps the text.
fn decode_base64(body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(body.len() / 4 * 3);
    let (mut bits, mut count) = (0_u32, 0);
    for b in body {
        let value = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            // -- what follows complete padding is ignored --
            b'=' if count >= 2 => break,
            _ => continue,
        };
        bits = (bits << 6) | u32::from(value);
        count += 1;
        if count == 4 {
            out.extend_from_slice(&bits.to_be_bytes()[1..]);
            (bits, count) = (0, 0);
        }
    }
    match count {
        1 => return None,
        2 => out.push(u8::try_from(bits >> 4 & 0xff).unwrap_or_default()),
        3 => out.extend_from_slice(&(bits >> 2 & 0xffff).to_be_bytes()[2..]),
        _ => {}
    }
    Some(out)
}

/// `quopri.decodestring`
fn decode_quoted_printable(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len());
    let hex = |b: Option<&u8>| b.and_then(|b| char::from(*b).to_digit(16));
    let mut i = 0;
    while let Some(&b) = body.get(i) {
        i += 1;
        if b != b'=' {
            out.push(b);
            continue;
        }
        match body.get(i) {
            None => break,
            Some(b'\n' | b'\r') => {
                // -- a soft line break --
                while body.get(i).is_some_and(|b| *b != b'\n') {
                    i += 1;
                }
                i += 1;
            }
            Some(b'=') => {
                out.push(b'=');
                i += 1;
            }
            _ => match (hex(body.get(i)), hex(body.get(i + 1))) {
                (Some(high), Some(low)) => {
                    out.push(u8::try_from(high * 16 + low).unwrap_or_default());
                    i += 2;
                }
                _ => out.push(b'='),
            },
        }
    }
    out
}

/// `_decode_uu`
fn decode_uu(body: &[u8]) -> Option<Vec<u8>> {
    let lines: Vec<&[u8]> = lines(body).into_iter().map(trim_line_end).collect();
    let begin = lines.iter().position(|line| {
        line.strip_prefix(b"begin ").is_some_and(|rest| {
            rest.split(|b| *b == b' ').next().is_some_and(|mode| {
                !mode.is_empty() && mode.iter().all(|b| (b'0'..b'8').contains(b))
            })
        })
    })?;
    let mut out = Vec::new();
    for line in &lines[begin + 1..] {
        if line.is_empty() || *line == b"end" {
            break;
        }
        let length = usize::from(line[0].wrapping_sub(32) & 63);
        let mut decoded = Vec::new();
        for group in line[1..].chunks(4) {
            let mut bits = 0_u32;
            for i in 0..4 {
                let value = group.get(i).map_or(0, |b| b.wrapping_sub(32) & 63);
                bits = (bits << 6) | u32::from(value);
            }
            decoded.extend_from_slice(&bits.to_be_bytes()[1..]);
        }
        decoded.resize(length, 0);
        out.extend(decoded);
    }
    Some(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn bodies_and_attachments() {
        let data = b"Content-Type: multipart/mixed; boundary=\"a b\"\r\n\r\npreamble\r\n--a b\r\n\
            Content-Type: multipart/alternative; boundary=b\r\n\r\n--b\r\n\r\nplain\r\n--b\r\n\
            Content-Type: text/html; charset=utf-8\r\nContent-Transfer-Encoding: quoted-printable\r\n\r\n\
            <p>caf=C3=A9 =\r\nx</p>\r\n--b--\r\n--a b\r\n\r\nsecond\r\n--a b\r\nContent-Type: text/plain\r\n\r\nthird\r\n\
            --a b\r\nContent-Type: application/x; name=\"=?utf-8?q?caf=C3=A9?=.bin\"\r\n\
            Content-Transfer-Encoding: BASE64\r\n\r\nAAEC\r\nAw==\r\n--a b--\r\nepilogue";
        let message = Part::parse(data);
        assert_eq!(message.body(&["html", "plain"]).unwrap().text().unwrap(), "<p>caf\u{e9} x</p>");
        assert_eq!(message.body(&["plain", "html"]).unwrap().text().unwrap(), "plain");
        let attachments = message.attachments();
        assert_eq!(attachments.len(), 2);
        assert_eq!(attachments[0].file_bytes().unwrap(), b"third");
        assert_eq!(attachments[1].file_bytes().unwrap(), [0, 1, 2, 3]);
        assert_eq!(attachments[1].filename(), Some("caf\u{e9}.bin"));
    }

    #[test]
    fn nested_messages_and_digests() {
        let data = b"Content-Type: multipart/digest; boundary=b\n\n--b\n\nSubject: x\n\nhi\n--b\n\
            Content-Type: font/ttf\n\nx\n--b\nContent-Type: multipart/related; boundary=c\n\
            Content-Disposition: attachment\n\n--c\n\nA\n--c\nContent-Type: image/png\n\nB\n--c--\n--b--\n";
        let message = Part::parse(data);
        let attachments = message.attachments();
        assert_eq!(attachments[0].content_type(), "message/rfc822");
        assert_eq!(attachments[0].file_bytes().unwrap(), b"Subject: x\n\nhi");
        assert!(attachments[1].file_bytes().unwrap_err().to_string().contains("font/ttf"));
        assert!(
            attachments[2]
                .file_bytes()
                .unwrap()
                .starts_with(b"Content-Type: multipart/related; boundary=c\n\n--c\n\nA\n--c")
        );
        assert_eq!(attachments[2].attachments().len(), 1);
    }

    #[test]
    fn transfer_encodings() {
        assert_eq!(decode_base64(b"YWI=YWI=").unwrap(), b"ab");
        assert_eq!(decode_base64(b"Y*W J").unwrap(), b"ab");
        assert_eq!(decode_base64(b"Y"), None);
        assert_eq!(decode_quoted_printable(b"a==b=3dc=zz"), b"a=b=c=zz");
        assert_eq!(decode_uu(b"begin 644 a\n#8V%T\n`\nend\n").unwrap(), b"cat");
    }
}
