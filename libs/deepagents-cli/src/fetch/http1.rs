//! The HTTP/1.1 exchange of `requests.Session.get` (requests 2.34, urllib3
//! 2.8, `http.client` of Python 3.14): connecting to each address in turn,
//! TLS with the platform's trust store, `http.client`'s status line and
//! header parsing (with the `email` parser's leniency), and urllib3's body
//! reading (`Content-Length` from both layers, its chunked decoder), so the
//! same bytes give the same response, or the same exception text.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use reqwest::cookie::CookieStore;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;

use super::{Endpoint, os_error, py_repr, ssl_error};

/// `http.client._MAXLINE`.
const MAX_LINE: usize = 65536;
/// `http.client._MAXHEADERS`.
const MAX_HEADERS: usize = 100;
/// `http.client._MAXINTERIMRESPONSES`.
const MAX_INTERIM: usize = 100;
/// requests' `CONTENT_CHUNK_SIZE`: the `amt` of every urllib3 read.
const CHUNK: usize = 10 * 1024;

/// A response as requests holds it.
pub(super) struct Response {
    pub(super) status: u16,
    /// `http.client`'s `reason`: the status line's rest, Latin-1, stripped.
    pub(super) reason: String,
    /// The header fields `http.client`'s `email` parser kept, in order.
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
}

impl Response {
    /// requests' `headers[name]`: urllib3 joins repeated fields with `, `.
    pub(super) fn header(&self, name: &str) -> Option<String> {
        joined(&self.headers, name)
    }
}

fn joined(headers: &[(String, String)], name: &str) -> Option<String> {
    let values: Vec<&str> = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
        .collect();
    (!values.is_empty()).then(|| values.join(", "))
}

/// `email.message.Message.get`: the first field.
fn first<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
}

trait Stream: AsyncRead + AsyncWrite + Unpin + Send {}
impl<T: AsyncRead + AsyncWrite + Unpin + Send> Stream for T {}

enum ReadError {
    Timeout,
    Io(std::io::Error),
}

/// The socket's buffered file: every read waits at most `timeout`.
struct Reader {
    stream: Box<dyn Stream>,
    buf: Vec<u8>,
    pos: usize,
    eof: bool,
    timeout: Duration,
    tls: bool,
}

impl Reader {
    async fn fill(&mut self) -> Result<bool, ReadError> {
        if self.eof {
            return Ok(false);
        }
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        let mut chunk = [0u8; 16 * 1024];
        match tokio::time::timeout(self.timeout, self.stream.read(&mut chunk)).await {
            Err(_) => Err(ReadError::Timeout),
            // `ssl` suppresses ragged EOFs: a close without `close_notify` is EOF.
            Ok(Err(error)) if self.tls && error.kind() == std::io::ErrorKind::UnexpectedEof => {
                self.eof = true;
                Ok(false)
            }
            Ok(Err(error)) => Err(ReadError::Io(error)),
            Ok(Ok(0)) => {
                self.eof = true;
                Ok(false)
            }
            Ok(Ok(n)) => {
                self.buf.extend_from_slice(&chunk[..n]);
                Ok(true)
            }
        }
    }

    fn take(&mut self, n: usize) -> Vec<u8> {
        let out = self.buf[self.pos..self.pos + n].to_vec();
        self.pos += n;
        out
    }

    /// `readline(limit)`: through the next `\n`, at most `limit` bytes.
    async fn readline(&mut self, limit: usize) -> Result<Vec<u8>, ReadError> {
        let mut scanned = 0;
        loop {
            let avail = &self.buf[self.pos..];
            if let Some(i) = avail[scanned..].iter().position(|&b| b == b'\n') {
                return Ok(self.take((scanned + i + 1).min(limit)));
            }
            if avail.len() >= limit {
                return Ok(self.take(limit));
            }
            scanned = avail.len();
            if !self.fill().await? {
                let n = self.buf.len() - self.pos;
                return Ok(self.take(n));
            }
        }
    }

    /// `read(n)`: `n` bytes, fewer only at EOF; `None` reads to EOF.
    async fn read(&mut self, n: Option<usize>) -> Result<Vec<u8>, ReadError> {
        loop {
            let avail = self.buf.len() - self.pos;
            if let Some(n) = n
                && avail >= n
            {
                return Ok(self.take(n));
            }
            if !self.fill().await? {
                return Ok(self.take(avail));
            }
        }
    }
}

/// `str.isspace()` for a Latin-1 character.
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.split(None, 2)`.
fn py_split3(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = line.trim_start_matches(py_space);
    while !rest.is_empty() {
        if parts.len() == 2 {
            parts.push(rest.trim_end_matches(py_space));
            break;
        }
        let end = rest.find(py_space).unwrap_or(rest.len());
        parts.push(&rest[..end]);
        rest = rest[end..].trim_start_matches(py_space);
    }
    parts
}

/// `int(text)`: an optional sign, then digits with single underscores
/// between them (the text has no surrounding whitespace here).
fn py_int(text: &str) -> Option<i128> {
    py_int_digits(text.as_bytes(), 10)
}

/// `int(line, 16)` of a chunk-size line.
fn py_int16(line: &[u8]) -> Option<i128> {
    let space = |b: &u8| matches!(b, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let start = line.iter().position(|b| !space(b))?;
    let end = line.iter().rposition(|b| !space(b))? + 1;
    py_int_digits(&line[start..end], 16)
}

fn py_int_digits(text: &[u8], base: u32) -> Option<i128> {
    let (negative, mut digits) = match text.first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    let mut underscore_ok = false;
    if base == 16 && digits.len() >= 2 && digits[0] == b'0' && matches!(digits[1], b'x' | b'X') {
        digits = &digits[2..];
        underscore_ok = true;
    }
    let mut value: i128 = 0;
    let mut seen = false;
    for &b in digits {
        if b == b'_' {
            if !underscore_ok {
                return None;
            }
            underscore_ok = false;
            continue;
        }
        let digit = char::from(b).to_digit(base)?;
        value = value.saturating_mul(i128::from(base)).saturating_add(i128::from(digit));
        seen = true;
        underscore_ok = true;
    }
    // A trailing underscore leaves `underscore_ok` false after a digit run.
    if !seen || digits.last() == Some(&b'_') {
        return None;
    }
    Some(if negative { -value } else { value })
}

/// Python's `repr()` of `bytes`.
fn py_bytes_repr(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { b'"' } else { b'\'' };
    let mut out = String::from("b");
    out.push(char::from(quote));
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            _ if b == quote => {
                out.push('\\');
                out.push(char::from(b));
            }
            0x20..=0x7e => out.push(char::from(b)),
            _ => out.push_str(&format!("\\x{b:02x}")),
        }
    }
    out.push(char::from(quote));
    out
}

fn latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| char::from(b)).collect()
}

/// The fields of a header block as `email.parser` (policy `compat32`)
/// reads `http.client`'s Latin-1 text: lines that do not look like fields
/// end the block, continuation lines join the field before them.
fn parse_fields(text: &str) -> Vec<(String, String)> {
    // `NLCRE_crack`: lines keep their `\r\n`, `\r` or `\n`.
    let mut lines = Vec::new();
    let mut start = 0;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\r' => {
                let end = if bytes.get(i + 1) == Some(&b'\n') { i + 2 } else { i + 1 };
                lines.push(&text[start..end]);
                start = end;
                i = end;
            }
            b'\n' => {
                lines.push(&text[start..=i]);
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    // `headerRE`: `^(From |[\041-\071\073-\176]*:|[\t ])`.
    let is_field = |line: &str| {
        line.starts_with("From ")
            || line.starts_with([' ', '\t'])
            || line
                .find(|c: char| !('\u{21}'..='\u{7e}').contains(&c) || c == ':')
                .is_some_and(|i| line[i..].starts_with(':'))
    };
    let lines: Vec<&str> = lines.into_iter().take_while(|line| is_field(line)).collect();
    let mut fields = Vec::new();
    let mut last: Vec<&str> = Vec::new();
    let flush = |last: &mut Vec<&str>, fields: &mut Vec<(String, String)>| {
        if let Some((head, rest)) = last.split_first()
            && let Some((name, value)) = head.split_once(':')
        {
            let mut value = value.trim_start_matches([' ', '\t']).to_owned();
            value.extend(rest.iter().copied());
            fields.push((name.to_owned(), value.trim_end_matches(['\r', '\n']).to_owned()));
        }
        last.clear();
    };
    for line in &lines {
        if line.starts_with([' ', '\t']) {
            if !last.is_empty() {
                last.push(line);
            }
            continue;
        }
        flush(&mut last, &mut fields);
        if line.starts_with("From ") {
            // The envelope line, or a misplaced one: never a field.
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        last.push(line);
    }
    flush(&mut last, &mut fields);
    fields
}

/// What `fetch_url` sends: requests' default headers with its user agent.
pub(super) struct Request<'a> {
    pub(super) endpoint: &'a Endpoint,
    pub(super) url: &'a url::Url,
    /// The host the guard validated, for SNI and the certificate.
    pub(super) server_name: &'a str,
    pub(super) ips: &'a [IpAddr],
    pub(super) user_agent: &'a str,
    pub(super) jar: &'a reqwest::cookie::Jar,
}

/// `Session.get(url, timeout=…, allow_redirects=False)` with the body read.
pub(super) async fn get(request: &Request<'_>) -> Result<Response, String> {
    let endpoint = request.endpoint;
    let timeout = Duration::from_secs(endpoint.timeout.unsigned_abs());
    let port = request.url.port_or_known_default().unwrap_or(80);
    let tcp = connect(endpoint, request.ips, port, timeout).await?;
    let _ = tcp.set_nodelay(true);
    let stream: Box<dyn Stream> = if endpoint.https {
        Box::new(handshake(endpoint, request.server_name, tcp, timeout).await?)
    } else {
        Box::new(tcp)
    };
    let mut reader =
        Reader { stream, buf: Vec::new(), pos: 0, eof: false, timeout, tls: endpoint.https };

    let aborted = |repr: &str| format!("('Connection aborted.', {repr})");
    let read_timeout =
        || format!("{}: Read timed out. (read timeout={})", endpoint.pool(), endpoint.timeout);
    let head_error = |error: ReadError| match error {
        ReadError::Timeout => read_timeout(),
        ReadError::Io(error) => io_aborted(endpoint, &error),
    };

    let mut message = format!("GET {} HTTP/1.1\r\nHost: ", endpoint.path_url);
    message.push_str(request.url.host_str().unwrap_or_default());
    if let Some(port) = request.url.port() {
        message.push_str(&format!(":{port}"));
    }
    message.push_str(&format!(
        "\r\nUser-Agent: {}\r\nAccept-Encoding: identity\r\nAccept: */*\r\nConnection: \
         keep-alive\r\n",
        request.user_agent
    ));
    if let Some(cookie) = request.jar.cookies(request.url)
        && let Ok(cookie) = cookie.to_str()
    {
        message.push_str(&format!("Cookie: {cookie}\r\n"));
    }
    message.push_str("\r\n");
    // urllib3 ignores a reset or broken pipe while sending, and reads on.
    match tokio::time::timeout(timeout, reader.stream.write_all(message.as_bytes())).await {
        Err(_) => return Err(aborted("TimeoutError('timed out')")),
        Ok(Err(error))
            if !matches!(
                error.kind(),
                std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::ConnectionReset
            ) =>
        {
            return Err(io_aborted(endpoint, &error));
        }
        Ok(_) => {}
    }

    // `HTTPResponse.begin`.
    let mut interim = 0;
    let (version, status, reason) = loop {
        let line = reader.readline(MAX_LINE + 1).await.map_err(head_error)?;
        if line.len() > MAX_LINE {
            return Err(aborted(
                "LineTooLong('got more than 65536 bytes when reading status line')",
            ));
        }
        if line.is_empty() {
            return Err(aborted(
                "RemoteDisconnected('Remote end closed connection without response')",
            ));
        }
        let line = latin1(&line);
        let parts = py_split3(&line);
        let version = if parts.len() >= 2 { parts[0] } else { "" };
        let bad = || aborted(&format!("BadStatusLine({})", py_repr(&line)));
        if !version.starts_with("HTTP/") {
            return Err(bad());
        }
        let status = py_int(parts[1]).filter(|s| (100..=999).contains(s)).ok_or_else(bad)?;
        let reason = parts.get(2).copied().unwrap_or("").trim_matches(py_space).to_owned();
        if status != 100 {
            break (version.to_owned(), status, reason);
        }
        read_header_lines(&mut reader).await.map_err(|e| e.text(endpoint))?;
        interim += 1;
        if interim == MAX_INTERIM {
            return Err(aborted("HTTPException('got more than 100 interim responses')"));
        }
    };
    if !(version == "HTTP/1.0" || version == "HTTP/0.9" || version.starts_with("HTTP/1.")) {
        return Err(aborted(&format!("UnknownProtocol({})", py_repr(&version))));
    }
    let block = read_header_lines(&mut reader).await.map_err(|e| e.text(endpoint))?;
    let headers = parse_fields(&latin1(&block));
    let status = u16::try_from(status).unwrap_or(0);
    let set_cookies: Vec<reqwest::header::HeaderValue> = headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case("set-cookie"))
        .filter_map(|(_, v)| {
            let bytes: Vec<u8> =
                v.chars().filter_map(|c| u8::try_from(u32::from(c)).ok()).collect();
            reqwest::header::HeaderValue::from_bytes(&bytes).ok()
        })
        .collect();
    if !set_cookies.is_empty() {
        request.jar.set_cookies(&mut set_cookies.iter(), request.url);
    }

    // `http.client`'s framing.
    let exact_chunked = first(&headers, "transfer-encoding")
        .is_some_and(|te| !te.is_empty() && te.to_lowercase() == "chunked");
    let mut client_length = first(&headers, "content-length")
        .filter(|l| !l.is_empty() && !exact_chunked)
        .and_then(|l| py_int(l.trim_matches(py_space)))
        .filter(|l| *l >= 0);
    let no_body = status == 204 || status == 304 || (100..200).contains(&status);
    if no_body {
        client_length = Some(0);
    }
    // urllib3's.
    let chunked = joined(&headers, "transfer-encoding").is_some_and(|te| {
        te.to_lowercase().split(',').any(|e| e.trim_matches(py_space) == "chunked")
    });
    let mut remaining = None;
    if let Some(value) = joined(&headers, "content-length")
        && !chunked
    {
        let lengths: Option<Vec<i128>> =
            value.split(',').map(|v| py_int(v.trim_matches(py_space))).collect();
        if let Some(mut lengths) = lengths {
            lengths.sort_unstable();
            lengths.dedup();
            if lengths.len() > 1 {
                return Err(format!(
                    "Content-Length contained multiple unmatching values ({value})"
                ));
            }
            remaining = lengths.first().copied().filter(|l| *l >= 0);
        }
    }
    if no_body {
        remaining = Some(0);
    }

    let body = if chunked {
        read_chunked(&mut reader, endpoint).await?
    } else {
        read_plain(&mut reader, endpoint, client_length, remaining).await?
    };
    Ok(Response { status, reason, headers, body })
}

/// `('Connection aborted.', repr)` for an I/O error before the body.
fn io_aborted(endpoint: &Endpoint, error: &std::io::Error) -> String {
    if let Some(tls) = error.get_ref().and_then(|e| e.downcast_ref::<rustls::Error>()) {
        return endpoint.max_retries(&format!("SSLError({})", ssl_error(tls, &endpoint.host)));
    }
    let repr = os_error(error)
        .map_or_else(|| format!("OSError({})", py_repr(&error.to_string())), |(_, repr)| repr);
    format!("('Connection aborted.', {repr})")
}

enum HeadError {
    Read(ReadError),
    Python(&'static str),
}

impl HeadError {
    fn text(self, endpoint: &Endpoint) -> String {
        match self {
            Self::Read(ReadError::Timeout) => {
                format!("{}: Read timed out. (read timeout={})", endpoint.pool(), endpoint.timeout)
            }
            Self::Read(ReadError::Io(error)) => io_aborted(endpoint, &error),
            Self::Python(repr) => format!("('Connection aborted.', {repr})"),
        }
    }
}

/// `http.client._read_headers`: the raw block, through the blank line.
async fn read_header_lines(reader: &mut Reader) -> Result<Vec<u8>, HeadError> {
    let mut block = Vec::new();
    let mut count = 0;
    loop {
        let line = reader.readline(MAX_LINE + 1).await.map_err(HeadError::Read)?;
        if line.len() > MAX_LINE {
            return Err(HeadError::Python(
                "LineTooLong('got more than 65536 bytes when reading header line')",
            ));
        }
        count += 1;
        if count > MAX_HEADERS {
            return Err(HeadError::Python("HTTPException('got more than 100 headers')"));
        }
        let end = matches!(line.as_slice(), b"\r\n" | b"\n" | b"");
        block.extend_from_slice(&line);
        if end {
            return Ok(block);
        }
    }
}

/// requests' `ChunkedEncodingError`/`ConnectionError` text for a body read
/// failure (urllib3's `_error_catcher`).
fn body_error(endpoint: &Endpoint, error: ReadError) -> String {
    match error {
        ReadError::Timeout => format!("{}: Read timed out.", endpoint.pool()),
        ReadError::Io(error) => {
            let repr = os_error(&error).map_or_else(
                || format!("OSError({})", py_repr(&error.to_string())),
                |(_, repr)| repr,
            );
            broken(&repr)
        }
    }
}

/// `ProtocolError(f"Connection broken: {e!r}", e)`.
fn broken(repr: &str) -> String {
    format!("({}, {repr})", py_repr(&format!("Connection broken: {repr}")))
}

/// `IncompleteRead(partial, expected)`'s repr.
fn incomplete(partial: i128, expected: i128) -> String {
    format!("IncompleteRead({partial} bytes read, {expected} more expected)")
}

/// urllib3's `stream()` over `http.client`'s `read(amt)`.
async fn read_plain(
    reader: &mut Reader,
    endpoint: &Endpoint,
    mut client_length: Option<i128>,
    mut remaining: Option<i128>,
) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    loop {
        let amt = client_length.map_or(CHUNK, |l| usize::try_from(l).unwrap_or(0).min(CHUNK));
        let data = reader.read(Some(amt)).await.map_err(|e| body_error(endpoint, e))?;
        let read = i128::try_from(data.len()).unwrap_or(i128::MAX);
        let mut closed = data.is_empty() && amt > 0;
        if let Some(length) = client_length.as_mut()
            && !data.is_empty()
        {
            *length -= read;
            closed = *length == 0;
        } else if client_length == Some(0) {
            closed = true;
        }
        if data.is_empty()
            && let Some(left) = remaining.filter(|l| *l != 0)
        {
            let partial = i128::try_from(body.len()).unwrap_or(i128::MAX);
            let e = incomplete(partial, left);
            let arg = if left == -partial {
                "Response may not contain content.".to_owned()
            } else {
                format!("Connection broken: {e}")
            };
            return Err(format!("({}, {e})", py_repr(&arg)));
        }
        body.extend_from_slice(&data);
        if let Some(left) = remaining.as_mut() {
            *left -= read;
        }
        if closed || data.is_empty() {
            return Ok(body);
        }
    }
}

/// `http.client`'s `_safe_read(amt)`.
async fn safe_read(reader: &mut Reader, endpoint: &Endpoint, amt: i128) -> Result<Vec<u8>, String> {
    let want = usize::try_from(amt).ok();
    let data = reader
        .read(if amt < 0 { None } else { want })
        .await
        .map_err(|e| body_error(endpoint, e))?;
    let got = i128::try_from(data.len()).unwrap_or(i128::MAX);
    if got >= amt {
        return Ok(data);
    }
    Err(broken(&incomplete(got, amt - got)))
}

/// urllib3's `read_chunked(amt=10240)`.
async fn read_chunked(reader: &mut Reader, endpoint: &Endpoint) -> Result<Vec<u8>, String> {
    let amt = i128::try_from(CHUNK).unwrap_or(0);
    let mut body = Vec::new();
    let mut chunk_left: Option<i128> = None;
    loop {
        let left = match chunk_left {
            Some(left) => left,
            None => {
                let line =
                    reader.read_line_unbounded().await.map_err(|e| body_error(endpoint, e))?;
                let size = line.split(|&b| b == b';').next().unwrap_or_default();
                match py_int16(size) {
                    Some(left) => left,
                    None if size.is_empty() => return Err("Response ended prematurely".to_owned()),
                    None => {
                        let e = format!(
                            "InvalidChunkLength(got length {}, 0 bytes read)",
                            py_bytes_repr(size)
                        );
                        return Err(broken(&e));
                    }
                }
            }
        };
        if left == 0 {
            break;
        }
        if amt < left {
            body.extend(safe_read(reader, endpoint, amt).await?);
            chunk_left = Some(left - amt);
        } else {
            body.extend(safe_read(reader, endpoint, left).await?);
            safe_read(reader, endpoint, 2).await?;
            chunk_left = None;
        }
    }
    // The trailer section, up to its blank line or EOF.
    loop {
        let line = reader.read_line_unbounded().await.map_err(|e| body_error(endpoint, e))?;
        if line.is_empty() || line == b"\r\n" {
            return Ok(body);
        }
    }
}

impl Reader {
    async fn read_line_unbounded(&mut self) -> Result<Vec<u8>, ReadError> {
        self.readline(usize::MAX).await
    }
}

/// `urllib3.util.connection.create_connection`: each address in turn, the
/// last error wins.
async fn connect(
    endpoint: &Endpoint,
    ips: &[IpAddr],
    port: u16,
    timeout: Duration,
) -> Result<TcpStream, String> {
    let mut last: Option<Option<std::io::Error>> = None;
    for ip in ips {
        match tokio::time::timeout(timeout, TcpStream::connect((*ip, port))).await {
            Ok(Ok(stream)) => return Ok(stream),
            Ok(Err(error)) => last = Some(Some(error)),
            Err(_) => last = Some(None),
        }
    }
    let new_connection = |detail: &str| {
        endpoint.max_retries(&format!(
            "NewConnectionError({})",
            py_repr(&format!(
                "{}: Failed to establish a new connection: {detail}",
                endpoint.conn()
            ))
        ))
    };
    match last {
        None => Err(new_connection("getaddrinfo returns an empty list")),
        // `TimeoutError`, from the timer or the OS (`ETIMEDOUT`).
        Some(None) => Err(endpoint.connect_timeout()),
        Some(Some(error)) if error.kind() == std::io::ErrorKind::TimedOut => {
            Err(endpoint.connect_timeout())
        }
        Some(Some(error)) => {
            let detail = os_error(&error).map_or_else(|| error.to_string(), |(text, _)| text);
            Err(new_connection(&detail))
        }
    }
}

/// The TLS handshake, as `ssl.SSLContext.wrap_socket` with the default
/// context does it (TLS 1.2+, ALPN `http/1.1`, the platform's trust).
async fn handshake(
    endpoint: &Endpoint,
    server_name: &str,
    tcp: TcpStream,
    timeout: Duration,
) -> Result<tokio_rustls::client::TlsStream<TcpStream>, String> {
    use rustls_platform_verifier::BuilderVerifierExt;
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .and_then(BuilderVerifierExt::with_platform_verifier)
        .map(|builder| builder.with_no_client_auth())
        .map_err(|error| {
            endpoint.max_retries(&format!("SSLError({})", ssl_error(&error, &endpoint.host)))
        })?;
    let mut config = config;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    let name =
        rustls::pki_types::ServerName::try_from(server_name.to_owned()).map_err(|error| {
            endpoint.max_retries(&format!("SSLError({})", py_repr(&error.to_string())))
        })?;
    let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
    match tokio::time::timeout(timeout, connector.connect(name, tcp)).await {
        Err(_) => {
            Err(format!("{}: Read timed out. (read timeout={})", endpoint.pool(), endpoint.timeout))
        }
        Ok(Ok(stream)) => Ok(stream),
        Ok(Err(error)) if error.kind() == std::io::ErrorKind::UnexpectedEof => Err(endpoint
            .max_retries(
                "SSLError(SSLEOFError(8, '[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in \
                 violation of protocol (_ssl.c:1082)'))",
            )),
        Ok(Err(error)) => Err(io_aborted(endpoint, &error)),
    }
}
