//! `fetch_url`, Python's `deepagents_code.tools.fetch_url`: fetches a web page
//! behind an SSRF guard and returns it as markdown.
//!
//! The guard is ported from Python step by step:
//!
//! - the URL is put in the form `requests` sends ([`prepare_url`], a port of
//!   `requests.PreparedRequest.prepare_url` over urllib3's `parse_url`), that
//!   form must be stable, and Python's `urlparse` must agree with the
//!   transport parser on the host ([`canonical_target`]);
//! - the host is resolved once and every address must be publicly routable
//!   ([`resolve_validated_ips`], [`is_blocked_ip`], Python's `ipaddress`
//!   rules, IPv4-mapped and 6to4 addresses unwrapped);
//! - the connection is pinned to the validated addresses, and any other host
//!   is refused (Python's `_pinned_dns`);
//! - redirects are followed by hand, at most [`MAX_FETCH_REDIRECTS`], each
//!   hop validated again; environment proxies are never used.
//!
//! The page is converted with a port of `markdownify` (default options, as
//! Python calls it) over a tree built the way BeautifulSoup's `html.parser`
//! builder builds it; when the nesting is deeper than Python's recursion
//! limit allows, the text-extraction fallback is used, as in Python.
//!
//! Network failures are reported with the text of the `requests` exception
//! Python would raise (urllib3 2.8 formats: `MaxRetryError` with
//! `NewConnectionError`, `ConnectTimeoutError` or `SSLError`, read
//! timeouts, `Connection aborted.`, `IncompleteRead`, OS errors as Python
//! prints them on this platform). The HTTP/1.1 exchange is `http.client`'s
//! and urllib3's own parsing (see `http1`), so status lines, headers,
//! chunk sizes and cut bodies fail with the same texts. Where TLS keeps
//! less than OpenSSL does, the text is approximated: the `_ssl.c` line is
//! CPython 3.14's, a certificate from
//! an unknown issuer (self-signed included) reads `unable to get local
//! issuer certificate`, and a TLS handshake timeout reads as a read
//! timeout only when the handshake stalls after connecting.
//!
//! Bodies without a declared charset are decoded as [`response_text`]
//! describes.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::sync::Arc;

use html5ever::TokenizerResult;
use html5ever::tendril::StrTendril;
use html5ever::tokenizer::states::RawKind;
use html5ever::tokenizer::{
    BufferQueue, TagKind, Token, TokenSink, TokenSinkResult, Tokenizer, TokenizerOpts,
};
mod charset;
mod http1;

use langchain_core::tools::FnTool;
use langchain_core::{Error, Result};
use schemars::JsonSchema;
use serde::{Deserialize, Deserializer};
use serde_json::{Value, json};

/// Python's `_ALLOWED_URL_SCHEMES`.
pub const ALLOWED_URL_SCHEMES: [&str; 2] = ["http", "https"];

/// Python's `_MAX_FETCH_REDIRECTS`: redirects followed before giving up.
pub const MAX_FETCH_REDIRECTS: usize = 5;

/// The `User-Agent` header of every request.
pub const USER_AGENT: &str = "Mozilla/5.0 (compatible; DeepAgents/1.0)";

/// The tool's name.
pub const FETCH_URL_TOOL_NAME: &str = "fetch_url";

/// The tool's description, the docstring's first line in Python.
pub const FETCH_URL_DESCRIPTION: &str = "Fetch a URL and return the page content as markdown.";

/// Node nesting (elements and text, below the document) beyond which
/// `markdownify` hits Python's recursion limit.
///
/// `markdownify` recurses twice per level (`process_tag` and
/// `process_element`) under Python's default limit of 1000 frames, and the
/// frames already on the stack when the tool runs take the rest; Python's
/// exact threshold depends on that stack, this is its usual value.
pub const MARKDOWNIFY_MAX_DEPTH: usize = 470;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// An error of the URL checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UrlError {
    /// Python's `_UrlValidationError`: the SSRF guard rejected the URL. The
    /// tool reports it as `{"error": …, "category": "validation"}`.
    Validation(String),
    /// A Python `ValueError` that `fetch_url` does not catch (for example
    /// `Invalid IPv6 URL` from `urlparse`): the tool call fails.
    Value(String),
}

impl UrlError {
    /// The message.
    pub fn message(&self) -> &str {
        match self {
            Self::Validation(message) | Self::Value(message) => message,
        }
    }
}

impl fmt::Display for UrlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for UrlError {}

fn validation(message: impl Into<String>) -> UrlError {
    UrlError::Validation(message.into())
}

// ---------------------------------------------------------------------------
// Python string helpers
// ---------------------------------------------------------------------------

/// Python's `str.isspace` for one character.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

fn py_rstrip(s: &str) -> &str {
    s.trim_end_matches(py_isspace)
}

fn strip_chars<'a>(s: &'a str, chars: &str) -> &'a str {
    s.trim_matches(|c| chars.contains(c))
}

/// Whether Python's `str.isprintable` holds for one character, for `repr`.
fn py_isprintable(c: char) -> bool {
    if c == ' ' {
        return true;
    }
    if c.is_control() || c.is_whitespace() {
        return false;
    }
    !matches!(
        c,
        '\u{ad}'
            | '\u{600}'..='\u{605}'
            | '\u{61c}'
            | '\u{6dd}'
            | '\u{70f}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{206f}'
            | '\u{e000}'..='\u{f8ff}'
            | '\u{feff}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{f0000}'..
    )
}

/// Python's `repr` of a string.
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if py_isprintable(c) => out.push(c),
            c if (c as u32) < 0x100 => out.push_str(&format!("\\x{:02x}", c as u32)),
            c if (c as u32) < 0x10000 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push_str(&format!("\\U{:08x}", c as u32)),
        }
    }
    out.push(quote);
    out
}

fn py_repr_opt(s: Option<&str>) -> String {
    s.map_or_else(|| "None".to_owned(), py_repr)
}

/// Python's `str.partition`.
fn partition(s: &str, sep: char) -> (&str, bool, &str) {
    match s.find(sep) {
        Some(i) => (&s[..i], true, &s[i + sep.len_utf8()..]),
        None => (s, false, ""),
    }
}

/// Python's `str.rpartition`.
fn rpartition(s: &str, sep: char) -> (&str, bool, &str) {
    match s.rfind(sep) {
        Some(i) => (&s[..i], true, &s[i + sep.len_utf8()..]),
        None => ("", false, s),
    }
}

fn is_hex2(bytes: &[u8], i: usize) -> bool {
    bytes.len() > i + 2 && bytes[i + 1].is_ascii_hexdigit() && bytes[i + 2].is_ascii_hexdigit()
}

// ---------------------------------------------------------------------------
// Blocked addresses (Python's `ipaddress`)
// ---------------------------------------------------------------------------

const fn v4(a: u8, b: u8, c: u8, d: u8, prefix: u32) -> (u32, u32) {
    (u32::from_be_bytes([a, b, c, d]), prefix)
}

/// `_IPv4Constants._private_networks`.
const V4_PRIVATE: &[(u32, u32)] = &[
    v4(0, 0, 0, 0, 8),
    v4(10, 0, 0, 0, 8),
    v4(127, 0, 0, 0, 8),
    v4(169, 254, 0, 0, 16),
    v4(172, 16, 0, 0, 12),
    v4(192, 0, 0, 0, 24),
    v4(192, 0, 0, 170, 31),
    v4(192, 0, 2, 0, 24),
    v4(192, 168, 0, 0, 16),
    v4(198, 18, 0, 0, 15),
    v4(198, 51, 100, 0, 24),
    v4(203, 0, 113, 0, 24),
    v4(240, 0, 0, 0, 4),
    v4(255, 255, 255, 255, 32),
];

/// `_IPv4Constants._private_networks_exceptions`.
const V4_PRIVATE_EXCEPTIONS: &[(u32, u32)] = &[v4(192, 0, 0, 9, 32), v4(192, 0, 0, 10, 32)];

const fn v6(prefix_bits: u128, prefix: u32) -> (u128, u32) {
    (prefix_bits, prefix)
}

/// `_IPv6Constants._private_networks`.
const V6_PRIVATE: &[(u128, u32)] = &[
    v6(1, 128),
    v6(0, 128),
    v6(0xffff_0000_0000, 96),
    v6(0x0064_ff9b_0001 << 80, 48),
    v6(0x0100 << 112, 64),
    v6(0x2001 << 112, 23),
    v6(0x2001_0db8 << 96, 32),
    v6(0x2002 << 112, 16),
    v6(0x3fff << 112, 20),
    v6(0xfc00 << 112, 7),
    v6(0xfe80 << 112, 10),
];

/// `_IPv6Constants._private_networks_exceptions`.
const V6_PRIVATE_EXCEPTIONS: &[(u128, u32)] = &[
    v6((0x2001_0001 << 96) | 1, 128),
    v6((0x2001_0001 << 96) | 2, 128),
    v6(0x2001_0003 << 96, 32),
    v6(0x2001_0004_0112 << 80, 48),
    v6(0x2001_0020 << 96, 28),
    v6(0x2001_0030 << 96, 28),
];

/// `_IPv6Constants._reserved_networks`.
const V6_RESERVED: &[(u128, u32)] = &[
    v6(0, 8),
    v6(0x0100 << 112, 8),
    v6(0x0200 << 112, 7),
    v6(0x0400 << 112, 6),
    v6(0x0800 << 112, 5),
    v6(0x1000 << 112, 4),
    v6(0x4000 << 112, 3),
    v6(0x6000 << 112, 3),
    v6(0x8000 << 112, 3),
    v6(0xa000 << 112, 3),
    v6(0xc000 << 112, 3),
    v6(0xe000 << 112, 4),
    v6(0xf000 << 112, 5),
    v6(0xf800 << 112, 6),
    v6(0xfe00 << 112, 9),
];

fn in_v4(ip: u32, (net, prefix): (u32, u32)) -> bool {
    let mask = if prefix == 0 { 0 } else { u32::MAX << (32 - prefix) };
    ip & mask == net & mask
}

fn in_v6(ip: u128, (net, prefix): (u128, u32)) -> bool {
    let mask = if prefix == 0 { 0 } else { u128::MAX << (128 - prefix) };
    ip & mask == net & mask
}

fn v4_blocked(ip: Ipv4Addr) -> bool {
    let n = u32::from(ip);
    let private = V4_PRIVATE.iter().any(|&net| in_v4(n, net))
        && !V4_PRIVATE_EXCEPTIONS.iter().any(|&net| in_v4(n, net));
    let global = !in_v4(n, v4(100, 64, 0, 0, 10)) && !private;
    !global
        || private
        || in_v4(n, v4(127, 0, 0, 0, 8))
        || in_v4(n, v4(169, 254, 0, 0, 16))
        || in_v4(n, v4(240, 0, 0, 0, 4))
        || in_v4(n, v4(224, 0, 0, 0, 4))
        || n == 0
}

fn v6_blocked(ip: Ipv6Addr) -> bool {
    let n = u128::from(ip);
    let private = V6_PRIVATE.iter().any(|&net| in_v6(n, net))
        && !V6_PRIVATE_EXCEPTIONS.iter().any(|&net| in_v6(n, net));
    private
        || n == 1
        || in_v6(n, v6(0xfe80 << 112, 10))
        || V6_RESERVED.iter().any(|&net| in_v6(n, net))
        || in_v6(n, v6(0xff00 << 112, 8))
        || n == 0
}

/// Python's `_is_blocked_ip`: whether `ip` is not publicly routable.
///
/// Private (RFC 1918, ULA), loopback, link-local (cloud metadata at
/// `169.254.169.254` included), reserved, multicast, unspecified and every
/// other non-global range, with Python's `ipaddress` tables. IPv4-mapped
/// (`::ffff:a.b.c.d`) and 6to4 (`2002::/16`) addresses are judged by the IPv4
/// address they carry.
pub fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => v4_blocked(ip),
        IpAddr::V6(ip) => {
            let n = u128::from(ip);
            if n >> 32 == 0xffff {
                v4_blocked(Ipv4Addr::from((n & 0xffff_ffff) as u32))
            } else if n >> 112 == 0x2002 {
                v4_blocked(Ipv4Addr::from(((n >> 80) & 0xffff_ffff) as u32))
            } else {
                v6_blocked(ip)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Python's `urllib.parse`
// ---------------------------------------------------------------------------

/// `urllib.parse.uses_relative`.
const USES_RELATIVE: &[&str] = &[
    "", "ftp", "http", "gopher", "nntp", "imap", "wais", "file", "https", "shttp", "mms",
    "prospero", "rtsp", "rtsps", "rtspu", "sftp", "svn", "svn+ssh", "ws", "wss",
];

/// `urllib.parse.uses_netloc`.
const USES_NETLOC: &[&str] = &[
    "",
    "ftp",
    "http",
    "gopher",
    "nntp",
    "telnet",
    "imap",
    "wais",
    "file",
    "mms",
    "https",
    "shttp",
    "snews",
    "prospero",
    "rtsp",
    "rtsps",
    "rtspu",
    "rsync",
    "svn",
    "svn+ssh",
    "sftp",
    "nfs",
    "git",
    "git+ssh",
    "ws",
    "wss",
    "itms-services",
];

/// Python's `_urlsplit` result: absent components are `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Split {
    scheme: Option<String>,
    netloc: Option<String>,
    path: String,
    query: Option<String>,
    fragment: Option<String>,
}

impl Split {
    /// `SplitResult.hostname`.
    fn hostname(&self) -> Option<String> {
        let netloc = self.netloc.as_deref().unwrap_or("");
        let (_, _, hostinfo) = rpartition(netloc, '@');
        let (_, have_open_br, bracketed) = partition(hostinfo, '[');
        let hostname =
            if have_open_br { partition(bracketed, ']').0 } else { partition(hostinfo, ':').0 };
        if hostname.is_empty() {
            return None;
        }
        let (host, percent, zone) = partition(hostname, '%');
        let mut out = host.to_lowercase();
        if percent {
            out.push('%');
            out.push_str(zone);
        }
        Some(out)
    }
}

/// Python's `ipaddress.ip_address`, scope ids accepted as Python does.
fn py_ip_address(s: &str) -> Option<IpAddr> {
    if let Ok(ip) = s.parse::<Ipv4Addr>() {
        return Some(IpAddr::V4(ip));
    }
    let (addr, has_scope, scope) = partition(s, '%');
    if has_scope && (scope.is_empty() || scope.contains('%')) {
        return None;
    }
    addr.parse::<Ipv6Addr>().ok().map(IpAddr::V6)
}

/// `_check_bracketed_host`.
fn check_bracketed_host(hostname: &str) -> std::result::Result<(), UrlError> {
    if hostname.starts_with(['v', 'V']) {
        // \A[vV][a-fA-F0-9]+\..+\z
        let rest = &hostname[1..];
        let hex_len = rest.bytes().take_while(u8::is_ascii_hexdigit).count();
        let after = &rest[hex_len..];
        let valid =
            hex_len > 0 && after.starts_with('.') && after.len() > 1 && !after[1..].contains('\n');
        if !valid {
            return Err(UrlError::Value("IPvFuture address is invalid".into()));
        }
        return Ok(());
    }
    match py_ip_address(hostname) {
        None => Err(UrlError::Value(format!(
            "{} does not appear to be an IPv4 or IPv6 address",
            py_repr(hostname)
        ))),
        Some(IpAddr::V4(_)) => Err(UrlError::Value("An IPv4 address cannot be in brackets".into())),
        Some(IpAddr::V6(_)) => Ok(()),
    }
}

/// `_check_bracketed_netloc`.
pub(crate) fn check_bracketed_netloc(netloc: &str) -> std::result::Result<(), UrlError> {
    let (_, _, hostname_and_port) = rpartition(netloc, '@');
    let (before, have_open_br, bracketed) = partition(hostname_and_port, '[');
    let hostname = if have_open_br {
        if !before.is_empty() {
            return Err(UrlError::Value("Invalid IPv6 URL".into()));
        }
        let (hostname, _, port) = partition(bracketed, ']');
        if !port.is_empty() && !port.starts_with(':') {
            return Err(UrlError::Value("Invalid IPv6 URL".into()));
        }
        hostname
    } else {
        partition(hostname_and_port, ':').0
    };
    check_bracketed_host(hostname)
}

/// `_checknetloc`: rejects hosts that NFKC normalization turns into URL
/// delimiters.
pub(crate) fn check_netloc(netloc: &str) -> std::result::Result<(), UrlError> {
    use unicode_normalization::UnicodeNormalization;

    if netloc.is_empty() || netloc.is_ascii() {
        return Ok(());
    }
    let n: String = netloc.chars().filter(|c| !matches!(c, '@' | ':' | '#' | '?')).collect();
    let normalized: String = n.nfkc().collect();
    if n == normalized {
        return Ok(());
    }
    if normalized.contains(['/', '?', '#', '@', ':']) {
        return Err(UrlError::Value(format!(
            "netloc '{netloc}' contains invalid characters under NFKC normalization"
        )));
    }
    Ok(())
}

/// Python's `_urlsplit(url, None, True)`.
fn urlsplit(url: &str) -> std::result::Result<Split, UrlError> {
    let url = url.trim_start_matches(|c: char| c <= ' ');
    let mut url: String = url.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let mut scheme = None;
    if let Some(i) = url.find(':')
        && i > 0
        && url.as_bytes()[0].is_ascii_alphabetic()
        && url[..i].bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        scheme = Some(url[..i].to_ascii_lowercase());
        url = url[i + 1..].to_owned();
    }
    let mut netloc = None;
    if url.starts_with("//") {
        let delim = url[2..].find(['/', '?', '#']).map_or(url.len(), |i| i + 2);
        let found = url[2..delim].to_owned();
        url = url[delim..].to_owned();
        if found.contains('[') != found.contains(']') {
            return Err(UrlError::Value("Invalid IPv6 URL".into()));
        }
        if found.contains('[') && found.contains(']') {
            check_bracketed_netloc(&found)?;
        }
        netloc = Some(found);
    }
    let mut fragment = None;
    if let Some(i) = url.find('#') {
        fragment = Some(url[i + 1..].to_owned());
        url.truncate(i);
    }
    let mut query = None;
    if let Some(i) = url.find('?') {
        query = Some(url[i + 1..].to_owned());
        url.truncate(i);
    }
    check_netloc(netloc.as_deref().unwrap_or(""))?;
    Ok(Split { scheme, netloc, path: url, query, fragment })
}

/// Python's `_urlunsplit`.
fn urlunsplit(
    scheme: Option<&str>,
    netloc: Option<&str>,
    path: &str,
    query: Option<&str>,
    fragment: Option<&str>,
) -> String {
    let mut url = path.to_owned();
    if let Some(netloc) = netloc {
        if !url.is_empty() && !url.starts_with('/') {
            url.insert(0, '/');
        }
        url = format!("//{netloc}{url}");
    } else if url.starts_with("//") {
        url = format!("//{url}");
    }
    if let Some(scheme) = scheme.filter(|s| !s.is_empty()) {
        url = format!("{scheme}:{url}");
    }
    if let Some(query) = query {
        url.push('?');
        url.push_str(query);
    }
    if let Some(fragment) = fragment {
        url.push('#');
        url.push_str(fragment);
    }
    url
}

/// Python's `urllib.parse.urljoin(base, url)`.
///
/// # Errors
///
/// [`UrlError::Value`] when Python's `urlsplit` raises `ValueError`.
pub fn urljoin(base: &str, url: &str) -> std::result::Result<String, UrlError> {
    if base.is_empty() {
        return Ok(url.to_owned());
    }
    if url.is_empty() {
        return Ok(base.to_owned());
    }
    let b = urlsplit(base)?;
    let u = urlsplit(url)?;
    let scheme = u.scheme.clone().or_else(|| b.scheme.clone());
    if scheme != b.scheme
        || scheme.as_deref().is_some_and(|s| !s.is_empty() && !USES_RELATIVE.contains(&s))
    {
        return Ok(url.to_owned());
    }
    let mut netloc = u.netloc.clone();
    if scheme.as_deref().is_none_or(|s| s.is_empty() || USES_NETLOC.contains(&s)) {
        if u.netloc.as_deref().is_some_and(|n| !n.is_empty()) {
            return Ok(urlunsplit(
                scheme.as_deref(),
                netloc.as_deref(),
                &u.path,
                u.query.as_deref(),
                u.fragment.as_deref(),
            ));
        }
        netloc = b.netloc.clone();
    }
    let mut query = u.query.clone();
    let mut fragment = u.fragment.clone();
    if u.path.is_empty() {
        if query.is_none() {
            query = b.query.clone();
            if fragment.is_none() {
                fragment = b.fragment.clone();
            }
        }
        return Ok(urlunsplit(
            scheme.as_deref(),
            netloc.as_deref(),
            &b.path,
            query.as_deref(),
            fragment.as_deref(),
        ));
    }
    let mut base_parts: Vec<&str> = b.path.split('/').collect();
    if base_parts.last().is_some_and(|last| !last.is_empty()) {
        base_parts.pop();
    }
    let segments: Vec<&str> = if u.path.starts_with('/') {
        u.path.split('/').collect()
    } else {
        let mut segments = base_parts;
        segments.extend(u.path.split('/'));
        if segments.len() > 2 {
            let last = segments.len() - 1;
            let middle: Vec<&str> =
                segments[1..last].iter().copied().filter(|s| !s.is_empty()).collect();
            let mut joined = vec![segments[0]];
            joined.extend(middle);
            joined.push(segments[last]);
            segments = joined;
        }
        segments
    };
    let mut resolved: Vec<&str> = Vec::new();
    for seg in &segments {
        match *seg {
            ".." => {
                resolved.pop();
            }
            "." => {}
            seg => resolved.push(seg),
        }
    }
    if segments.last().is_some_and(|s| *s == "." || *s == "..") {
        resolved.push("");
    }
    let path = resolved.join("/");
    let path = if path.is_empty() { "/".to_owned() } else { path };
    Ok(urlunsplit(
        scheme.as_deref(),
        netloc.as_deref(),
        &path,
        query.as_deref(),
        fragment.as_deref(),
    ))
}

// ---------------------------------------------------------------------------
// urllib3's `parse_url` and requests' `prepare_url`
// ---------------------------------------------------------------------------

const UNRESERVED: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-~";
const SUB_DELIMS: &str = "!$&'()*+,;=";

fn userinfo_char(c: u8) -> bool {
    UNRESERVED.as_bytes().contains(&c) || SUB_DELIMS.as_bytes().contains(&c) || c == b':'
}

fn path_char(c: u8) -> bool {
    userinfo_char(c) || c == b'@' || c == b'/'
}

fn query_char(c: u8) -> bool {
    path_char(c) || c == b'?'
}

fn unreserved_char(c: u8) -> bool {
    UNRESERVED.as_bytes().contains(&c)
}

/// urllib3's `LocationParseError`, as `requests` re-raises it.
fn location_parse_error(location: &str) -> String {
    format!("Failed to parse: {location}")
}

/// `_PERCENT_RE.subn(upper, s)`.
fn upper_percent(s: &str) -> (String, usize) {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut count = 0;
    let mut i = 0;
    let mut start = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && is_hex2(bytes, i) {
            out.push_str(&s[start..i]);
            out.push_str(&s[i..i + 3].to_ascii_uppercase());
            count += 1;
            i += 3;
            start = i;
        } else {
            i += 1;
        }
    }
    out.push_str(&s[start..]);
    (out, count)
}

/// urllib3's `_encode_invalid_chars`.
fn encode_invalid_chars(component: &str, allowed: fn(u8) -> bool) -> String {
    if !component.contains('%') && component.bytes().all(|b| b.is_ascii() && allowed(b)) {
        return component.to_owned();
    }
    let (component, percent_encodings) = upper_percent(component);
    let bytes = component.as_bytes();
    let is_percent_encoded = percent_encodings == bytes.iter().filter(|&&b| b == b'%').count();
    let mut out = String::with_capacity(bytes.len());
    for &b in bytes {
        if (is_percent_encoded && b == b'%') || (b < 128 && allowed(b)) {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// urllib3's `_remove_path_dot_segments`.
fn remove_path_dot_segments(path: &str) -> String {
    let mut output: Vec<&str> = Vec::new();
    for segment in path.split('/') {
        if segment == "." {
            continue;
        }
        if segment != ".." {
            output.push(segment);
        } else {
            output.pop();
        }
    }
    if path.starts_with('/') && output.first().is_none_or(|first| !first.is_empty()) {
        output.insert(0, "");
    }
    if path.ends_with("/.") || path.ends_with("/..") {
        output.push("");
    }
    output.join("/")
}

/// The RFC 3986 `IPv6address` rule, urllib3's `_IPV6_PAT`.
fn is_rfc3986_ipv6(s: &str) -> bool {
    fn h16(part: &str) -> bool {
        (1..=4).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_hexdigit())
    }
    fn ipv4(part: &str) -> bool {
        let octets: Vec<&str> = part.split('.').collect();
        octets.len() == 4
            && octets
                .iter()
                .all(|o| (1..=3).contains(&o.len()) && o.bytes().all(|b| b.is_ascii_digit()))
    }
    /// Units of a `:`-separated list of h16, the last one possibly an IPv4.
    fn units(list: &str, allow_ipv4: bool) -> Option<usize> {
        if list.is_empty() {
            return Some(0);
        }
        let parts: Vec<&str> = list.split(':').collect();
        let mut count = 0;
        for (i, part) in parts.iter().enumerate() {
            if h16(part) {
                count += 1;
            } else if allow_ipv4 && i == parts.len() - 1 && ipv4(part) {
                count += 2;
            } else {
                return None;
            }
        }
        Some(count)
    }
    match s.find("::") {
        Some(i) => {
            let (left, right) = (&s[..i], &s[i + 2..]);
            if right.contains("::") {
                return false;
            }
            let (Some(l), Some(r)) = (units(left, false), units(right, true)) else {
                return false;
            };
            // An IPv4 tail needs the full ls32 slot: `::h16` alone is fine,
            // but `::a.b.c.d` counts two units.
            l + r <= 7
        }
        None => units(s, true) == Some(8),
    }
}

/// `(?:%25|%)(?:[unreserved]|%[hex]{2})+`, the whole of `zone`.
fn is_zone_id(zone: &str) -> bool {
    fn rest_ok(rest: &str) -> bool {
        let bytes = rest.as_bytes();
        if bytes.is_empty() {
            return false;
        }
        let mut i = 0;
        while i < bytes.len() {
            if unreserved_char(bytes[i]) {
                i += 1;
            } else if bytes[i] == b'%' && is_hex2(bytes, i) {
                i += 3;
            } else {
                return false;
            }
        }
        true
    }
    (zone.starts_with("%25") && rest_ok(&zone[3..]))
        || (zone.starts_with('%') && rest_ok(&zone[1..]))
}

/// `_IPV6_ADDRZ_RE`: `[` IPv6 zone? `]`.
fn is_ipv6_addrz(host: &str) -> bool {
    let Some(inner) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) else {
        return false;
    };
    match inner.find('%') {
        Some(i) => is_rfc3986_ipv6(&inner[..i]) && is_zone_id(&inner[i..]),
        None => is_rfc3986_ipv6(inner),
    }
}

/// `_IPV4_RE`: dotted numbers, decimal or `0x` hex, one to four parts.
fn is_urllib3_ipv4(host: &str) -> bool {
    let parts: Vec<&str> = host.split('.').collect();
    parts.len() <= 4
        && parts.iter().all(|part| {
            let hex = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X"));
            match hex {
                Some(hex) if !hex.is_empty() && hex.bytes().all(|b| b.is_ascii_hexdigit()) => true,
                _ => !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit()),
            }
        })
}

fn host_invalid_char(s: &str) -> Option<char> {
    s.chars().find(|&c| c <= ' ' || c == '\u{7f}')
}

/// `_HOST_PORT_RE.fullmatch(host_port)`: `(host, port)` or `None`.
fn match_host_port(host_port: &str) -> Option<(String, Option<String>)> {
    let port_ok = |rest: &str| -> Option<Option<String>> {
        // :0*?(|0|[1-9][0-9]{0,4})
        let digits = rest.trim_start_matches('0');
        if digits.is_empty() {
            return Some(if rest.is_empty() { None } else { Some("0".to_owned()) });
        }
        let valid = digits.len() <= 5
            && digits.bytes().all(|b| b.is_ascii_digit())
            && !digits.starts_with('0');
        valid.then(|| Some(digits.to_owned()))
    };
    if host_port.starts_with('[') {
        let end = host_port.find(']')?;
        let host = &host_port[..=end];
        if !is_ipv6_addrz(host) {
            return None;
        }
        let rest = &host_port[end + 1..];
        if rest.is_empty() {
            return Some((host.to_owned(), None));
        }
        let port = port_ok(rest.strip_prefix(':')?)?;
        return Some((host.to_owned(), port));
    }
    let (host, has_port, rest) = partition(host_port, ':');
    let bytes = host.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'[' | b']' | b'/' | b'?' | b'#' => return None,
            b'%' if is_hex2(bytes, i) => i += 3,
            b'%' => return None,
            _ => i += 1,
        }
    }
    let port = if has_port { port_ok(rest)? } else { None };
    Some((host.to_owned(), port))
}

/// urllib3's `_idna_encode` for one label.
fn idna_encode_label(name: &str) -> std::result::Result<String, String> {
    if name.is_ascii() {
        return Ok(upper_percent(&name.to_ascii_lowercase()).0);
    }
    let lower = name.to_lowercase();
    let error = || location_parse_error(&format!("Name '{name}' is not a valid IDNA label"));
    if lower.contains('.') {
        return Err(error());
    }
    let encoded = idna::uts46::Uts46::new()
        .to_ascii(
            lower.as_bytes(),
            idna::uts46::AsciiDenyList::STD3,
            idna::uts46::Hyphens::Check,
            idna::uts46::DnsLength::Verify,
        )
        .map_err(|_| error())?
        .into_owned();
    // IDNA 2008 without UTS 46 mapping: the label must already be in its
    // final form, so the mapping must not change it.
    let (back, result) = idna::domain_to_unicode(&encoded);
    if result.is_err() || back != lower {
        return Err(error());
    }
    Ok(encoded)
}

/// urllib3's `_normalize_host` for the `http` and `https` schemes.
fn normalize_host(host: &str) -> std::result::Result<String, String> {
    if host.is_empty() {
        return Ok(String::new());
    }
    if let Some(c) = host_invalid_char(host) {
        return Err(location_parse_error(&format!(
            "Host {} contains invalid character {}",
            py_repr(host),
            py_repr(&c.to_string())
        )));
    }
    if is_ipv6_addrz(host) {
        let Some(start) = host.find('%') else {
            return Ok(host.to_lowercase());
        };
        let end = host.len() - 1;
        let zone = &host[start..end];
        let zone = if zone.starts_with("%25") && zone != "%25" { &zone[3..] } else { &zone[1..] };
        let bytes = zone.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && is_hex2(bytes, i) {
                let octet = u8::from_str_radix(&zone[i + 1..i + 3], 16).unwrap_or(0);
                if octet < 0x20 || octet == 0x7f {
                    return Err(location_parse_error(&format!(
                        "Host {} contains invalid percent-encoded control character {}",
                        py_repr(host),
                        py_repr(&zone[i..i + 3])
                    )));
                }
                i += 3;
            } else {
                i += 1;
            }
        }
        let zone = encode_invalid_chars(&upper_percent(zone).0, unreserved_char);
        return Ok(format!("{}%{zone}{}", host[..start].to_lowercase(), &host[end..]));
    }
    if is_urllib3_ipv4(host) {
        return Ok(host.to_owned());
    }
    let mut host = host.to_owned();
    if host.contains('%') {
        let bytes = host.as_bytes();
        let mut out = String::with_capacity(host.len());
        let mut i = 0;
        let mut start = 0;
        while i < bytes.len() {
            if bytes[i] != b'%' {
                i += 1;
                continue;
            }
            out.push_str(&host[start..i]);
            if !is_hex2(bytes, i) {
                return Err(location_parse_error(&format!(
                    "{} is not a valid host",
                    py_repr(&host)
                )));
            }
            let octet = u8::from_str_radix(&host[i + 1..i + 3], 16).unwrap_or(0);
            if octet < 0x20 || octet == 0x7f {
                return Err(location_parse_error(&format!(
                    "Host {} contains invalid percent-encoded control character {}",
                    py_repr(&host),
                    py_repr(&host[i..i + 3])
                )));
            }
            if unreserved_char(octet) {
                out.push(char::from(octet));
            } else {
                out.push_str(&host[i..i + 3].to_ascii_uppercase());
            }
            i += 3;
            start = i;
        }
        out.push_str(&host[start..]);
        host = out;
    }
    let labels: std::result::Result<Vec<String>, String> =
        host.split('.').map(idna_encode_label).collect();
    Ok(labels?.join("."))
}

/// urllib3's `Url` fields that `requests` uses.
struct ParsedUrl {
    scheme: Option<String>,
    auth: Option<String>,
    host: Option<String>,
    port: Option<u32>,
    path: Option<String>,
    query: Option<String>,
    fragment: Option<String>,
}

/// urllib3's `parse_url`; the error is the `LocationParseError` message.
fn parse_url(url: &str) -> std::result::Result<ParsedUrl, String> {
    if url.is_empty() {
        return Ok(ParsedUrl {
            scheme: None,
            auth: None,
            host: None,
            port: None,
            path: None,
            query: None,
            fragment: None,
        });
    }
    // _SCHEME_RE: ^(?:[a-zA-Z][a-zA-Z0-9+-]*:|/)
    let has_scheme = url.starts_with('/') || {
        let bytes = url.as_bytes();
        bytes[0].is_ascii_alphabetic() && {
            let n = bytes[1..]
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-'))
                .count();
            bytes.get(n + 1) == Some(&b':')
        }
    };
    let url = if has_scheme { url.to_owned() } else { format!("//{url}") };

    // _URI_RE
    let mut rest = url.as_str();
    let mut scheme = None;
    if rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) {
        let n = rest
            .bytes()
            .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'.' | b'-'))
            .count();
        if rest.as_bytes().get(n) == Some(&b':') {
            scheme = Some(rest[..n].to_owned());
            rest = &rest[n + 1..];
        }
    }
    let mut authority = None;
    if let Some(after) = rest.strip_prefix("//") {
        let end = after.find(['\\', '/', '?', '#']).unwrap_or(after.len());
        authority = Some(&after[..end]);
        rest = &after[end..];
    }
    let path_end = rest.find(['?', '#']).unwrap_or(rest.len());
    let mut path = Some(rest[..path_end].to_owned());
    rest = &rest[path_end..];
    let mut query = None;
    if let Some(after) = rest.strip_prefix('?') {
        let end = after.find('#').unwrap_or(after.len());
        query = Some(after[..end].to_owned());
        rest = &after[end..];
    }
    let mut fragment = rest.strip_prefix('#').map(str::to_owned);

    let normalize_uri = scheme
        .as_deref()
        .is_none_or(|s| matches!(s.to_ascii_lowercase().as_str(), "http" | "https"));
    let scheme = scheme.map(|s| s.to_ascii_lowercase());

    let (mut auth, mut host, mut port) = (None, None, None);
    if let Some(authority) = authority.filter(|a| !a.is_empty()) {
        let (auth_part, _, host_port) = rpartition(authority, '@');
        auth = (!auth_part.is_empty()).then(|| auth_part.to_owned());
        let Some((h, p)) = match_host_port(host_port) else {
            if let Some(c) = host_invalid_char(host_port) {
                return Err(location_parse_error(&format!(
                    "Host {} contains invalid character {}",
                    py_repr(host_port),
                    py_repr(&c.to_string())
                )));
            }
            return Err(location_parse_error(&format!(
                "{} is not a valid host or port",
                py_repr(host_port)
            )));
        };
        if normalize_uri {
            auth = auth.map(|a| encode_invalid_chars(&a, userinfo_char));
        }
        host = Some(h);
        port = p;
    }
    let port = match port {
        Some(port) => {
            let value: u32 = port.parse().map_err(|_| location_parse_error(&url))?;
            if value > 65535 {
                return Err(location_parse_error(&url));
            }
            Some(value)
        }
        None => None,
    };
    if matches!(scheme.as_deref(), None | Some("http" | "https"))
        && let Some(h) = &host
    {
        host = Some(normalize_host(h)?);
    }
    if normalize_uri {
        if let Some(p) = path.as_deref().filter(|p| !p.is_empty()) {
            path = Some(encode_invalid_chars(&remove_path_dot_segments(p), path_char));
        }
        if let Some(q) = query.as_deref().filter(|q| !q.is_empty()) {
            query = Some(encode_invalid_chars(q, query_char));
        }
        if let Some(f) = fragment.as_deref().filter(|f| !f.is_empty()) {
            fragment = Some(encode_invalid_chars(f, query_char));
        }
    }
    if path.as_deref().is_none_or(str::is_empty) {
        path = (query.is_some() || fragment.is_some()).then(String::new);
    }
    if let Some(p) = &path
        && !p.is_empty()
        && !p.starts_with('/')
    {
        path = Some(format!("/{p}"));
    }
    Ok(ParsedUrl { scheme, auth, host, port, path, query, fragment })
}

/// `urllib.parse.quote(s, safe)`.
fn quote(s: &str, safe: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric()
            || matches!(b, b'_' | b'.' | b'-' | b'~')
            || safe.as_bytes().contains(&b)
        {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// requests' `unquote_unreserved`; `None` is its `InvalidURL`.
fn unquote_unreserved(uri: &str) -> Option<String> {
    let mut parts = uri.split('%');
    let mut out = parts.next().unwrap_or("").to_owned();
    for part in parts {
        let h: String = part.chars().take(2).collect();
        if h.chars().count() == 2 && h.chars().all(char::is_alphanumeric) {
            let code = u8::from_str_radix(&h, 16).ok().filter(|_| h.is_ascii())?;
            if unreserved_char(code) {
                out.push(char::from(code));
                out.push_str(&part[2..]);
            } else {
                out.push('%');
                out.push_str(part);
            }
        } else {
            out.push('%');
            out.push_str(part);
        }
    }
    Some(out)
}

/// requests' `requote_uri`.
fn requote_uri(uri: &str) -> String {
    match unquote_unreserved(uri) {
        Some(unquoted) => quote(&unquoted, "!#$%&'()*+,/:;=?@[]~"),
        None => quote(uri, "!#$&'()*+,/:;=?@[]~"),
    }
}

/// `requests.Request("GET", url).prepare().url`: the URL exactly as
/// `requests` sends it.
///
/// # Errors
///
/// The text of the `requests` exception (`InvalidURL`, `MissingSchema`).
pub fn prepare_url(url: &str) -> std::result::Result<String, String> {
    let url = url.trim_start_matches(py_isspace);
    if url.contains(':') && !url.to_lowercase().starts_with("http") {
        return Ok(url.to_owned());
    }
    let parsed = parse_url(url)?;
    let Some(scheme) = parsed.scheme.filter(|s| !s.is_empty()) else {
        return Err(format!(
            "Invalid URL {}: No scheme supplied. Perhaps you meant https://{url}?",
            py_repr(url)
        ));
    };
    let Some(mut host) = parsed.host.filter(|h| !h.is_empty()) else {
        return Err(format!("Invalid URL {}: No host supplied", py_repr(url)));
    };
    if !host.is_ascii() {
        host = idna::domain_to_ascii_cow(host.as_bytes(), idna::AsciiDenyList::EMPTY)
            .map_err(|_| "URL has an invalid label.".to_owned())?
            .into_owned();
    } else if host.starts_with(['*', '.']) {
        return Err("URL has an invalid label.".into());
    }
    let mut netloc = parsed.auth.unwrap_or_default();
    if !netloc.is_empty() {
        netloc.push('@');
    }
    netloc.push_str(&host);
    if let Some(port) = parsed.port.filter(|&p| p != 0) {
        netloc.push_str(&format!(":{port}"));
    }
    let path = parsed.path.filter(|p| !p.is_empty()).unwrap_or_else(|| "/".to_owned());
    let unparsed = urlunsplit(
        Some(&scheme),
        Some(&netloc),
        &path,
        parsed.query.as_deref().filter(|q| !q.is_empty()),
        parsed.fragment.as_deref().filter(|f| !f.is_empty()),
    );
    Ok(requote_uri(&unparsed))
}

// ---------------------------------------------------------------------------
// The SSRF guard
// ---------------------------------------------------------------------------

/// Python's `_encode_hostname`: the hostname as `requests` dials it, IDNA
/// 2008 with UTS 46 mapping for non-ASCII names.
///
/// # Errors
///
/// A validation error when the name cannot be IDNA-encoded.
pub fn encode_hostname(hostname: &str) -> std::result::Result<String, UrlError> {
    if hostname.is_ascii() {
        return Ok(hostname.to_owned());
    }
    match idna::uts46::Uts46::new().to_ascii(
        hostname.as_bytes(),
        idna::uts46::AsciiDenyList::EMPTY,
        idna::uts46::Hyphens::Check,
        idna::uts46::DnsLength::VerifyAllowRootDot,
    ) {
        Ok(encoded) => Ok(encoded.into_owned()),
        Err(error) => Err(validation(format!(
            "Could not encode hostname {} as IDNA: {error}",
            py_repr(hostname)
        ))),
    }
}

/// Python's `_check_scheme_and_host`.
///
/// # Errors
///
/// A validation error for a disallowed scheme or a missing host.
pub fn check_scheme_and_host(url: &str) -> std::result::Result<(), UrlError> {
    let parsed = urlsplit(url)?;
    let scheme = parsed.scheme.clone().unwrap_or_default();
    if !ALLOWED_URL_SCHEMES.contains(&scheme.as_str()) {
        return Err(validation(format!(
            "URL scheme not allowed: {} (must be http or https)",
            py_repr(&scheme)
        )));
    }
    if parsed.hostname().is_none() {
        return Err(validation("URL is missing a hostname"));
    }
    Ok(())
}

/// Python's `_prepare_url`: [`prepare_url`] with its errors as validation
/// errors.
fn prepare_checked(url: &str) -> std::result::Result<String, UrlError> {
    match prepare_url(url) {
        Ok(prepared) if prepared.is_empty() => {
            Err(validation(format!("Malformed URL {}", py_repr(url))))
        }
        Ok(prepared) => Ok(prepared),
        Err(error) => Err(validation(format!("Malformed URL {}: {error}", py_repr(url)))),
    }
}

/// Python's `_canonical_target`: the URL exactly as it is sent, and its
/// lowercase, IDNA-encoded hostname.
///
/// The canonical form must be a fixed point of `requests` preparation, and
/// Python's `urlparse` and urllib3 must agree on its host.
///
/// # Errors
///
/// A validation error for a disallowed scheme, a missing host, a backslash
/// or an ambiguous parse; [`UrlError::Value`] where Python's `urlparse`
/// raises.
pub fn canonical_target(url: &str) -> std::result::Result<(String, String), UrlError> {
    check_scheme_and_host(url)?;
    if url.contains('\\') {
        return Err(validation(
            "URL contains a backslash, which HTTP clients parse inconsistently",
        ));
    }
    let canonical = prepare_checked(url)?;
    if prepare_checked(&canonical)? != canonical {
        return Err(validation(format!(
            "URL {} does not have a stable canonical form",
            py_repr(url)
        )));
    }
    let hostname = urlsplit(&canonical)?.hostname();
    let transport_host = parse_url(&canonical)
        .ok()
        .and_then(|parsed| parsed.host)
        .unwrap_or_default()
        .trim_matches(['[', ']'])
        .to_lowercase();
    match hostname {
        Some(hostname) if !hostname.is_empty() && hostname == transport_host => {
            Ok((canonical, hostname))
        }
        hostname => Err(validation(format!(
            "URL {} has an ambiguous host ({} vs {})",
            py_repr(url),
            py_repr_opt(hostname.as_deref()),
            py_repr(&transport_host)
        ))),
    }
}

/// How the guard resolves names and judges addresses.
///
/// [`SsrfGuard::default`] is Python's: the system resolver
/// (`getaddrinfo`) and [`is_blocked_ip`]. The tool always uses it; other
/// values exist so tests can reach a local server.
#[derive(Clone, Copy)]
pub struct SsrfGuard {
    /// Resolves a hostname to its addresses, in `getaddrinfo` order.
    pub resolve: fn(&str) -> std::io::Result<Vec<IpAddr>>,
    /// Whether an address must not be connected to.
    pub is_blocked: fn(IpAddr) -> bool,
}

impl fmt::Debug for SsrfGuard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SsrfGuard").finish_non_exhaustive()
    }
}

impl Default for SsrfGuard {
    fn default() -> Self {
        Self { resolve: system_resolve, is_blocked: is_blocked_ip }
    }
}

/// `socket.getaddrinfo(host, None, type=SOCK_STREAM, proto=IPPROTO_TCP)`.
///
/// # Errors
///
/// When the name does not resolve.
pub fn system_resolve(host: &str) -> std::io::Result<Vec<IpAddr>> {
    Ok((host, 0).to_socket_addrs()?.map(|addr| addr.ip()).collect())
}

/// Python's `_resolve_validated_ips`: every address `hostname` resolves to,
/// all checked with [`is_blocked_ip`]. `url` is used in messages only.
///
/// # Errors
///
/// A validation error when the name cannot be encoded or resolved, resolves
/// to nothing, or resolves to a blocked address.
pub fn resolve_validated_ips(
    hostname: &str,
    url: &str,
) -> std::result::Result<Vec<String>, UrlError> {
    resolve_validated_ips_with(hostname, url, &SsrfGuard::default())
}

/// [`resolve_validated_ips`] with another [`SsrfGuard`].
///
/// # Errors
///
/// As [`resolve_validated_ips`].
pub fn resolve_validated_ips_with(
    hostname: &str,
    url: &str,
    guard: &SsrfGuard,
) -> std::result::Result<Vec<String>, UrlError> {
    let encoded = encode_hostname(hostname)?;
    let addresses = (guard.resolve)(&encoded).map_err(|error| {
        validation(format!("Could not resolve hostname {}: {error}", py_repr(hostname)))
    })?;
    let mut validated = Vec::with_capacity(addresses.len());
    for ip in addresses {
        if (guard.is_blocked)(ip) {
            tracing::warn!(
                "SSRF guard blocked URL {}: hostname {} resolves to {ip}",
                py_repr(url),
                py_repr(hostname)
            );
            return Err(validation(format!(
                "URL hostname {} resolves to blocked address {ip} \
                 (private, loopback, link-local, reserved, or non-global range)",
                py_repr(hostname)
            )));
        }
        validated.push(ip.to_string());
    }
    if validated.is_empty() {
        return Err(validation(format!("Hostname {} resolved to no addresses", py_repr(hostname))));
    }
    Ok(validated)
}

/// Python's `_validate_url`: rejects URLs that target private, internal or
/// metadata addresses, and returns the validated addresses the connection
/// must be pinned to.
///
/// # Errors
///
/// As [`canonical_target`] and [`resolve_validated_ips`].
pub fn validate_url(url: &str) -> std::result::Result<Vec<String>, UrlError> {
    validate_url_with(url, &SsrfGuard::default())
}

/// [`validate_url`] with another [`SsrfGuard`].
///
/// # Errors
///
/// As [`validate_url`].
pub fn validate_url_with(
    url: &str,
    guard: &SsrfGuard,
) -> std::result::Result<Vec<String>, UrlError> {
    let (_, hostname) = canonical_target(url)?;
    resolve_validated_ips_with(&hostname, url, guard)
}

// ---------------------------------------------------------------------------
// HTML tokens (Python's `html.parser`)
// ---------------------------------------------------------------------------

/// One `html.parser` event.
#[derive(Debug, Clone)]
enum Event {
    Start {
        name: String,
        attrs: Vec<(String, String)>,
        self_closing: bool,
    },
    End(String),
    Text(String),
    Comment(String),
    Doctype,
    /// A `<![CDATA[…]]>` section or a `<?…>` processing instruction: a
    /// string of its own, which BeautifulSoup keeps as text.
    Special(String),
}

/// Elements `html.parser` reads as raw text (`CDATA_CONTENT_ELEMENTS`).
const RAWTEXT_ELEMENTS: &[&str] = &["script", "style", "xmp", "iframe", "noembed", "noframes"];

/// Elements `html.parser` reads as escapable raw text.
const RCDATA_ELEMENTS: &[&str] = &["textarea", "title"];

struct EventSink(RefCell<Vec<Event>>);

impl EventSink {
    fn push_text(&self, text: &str) {
        let mut events = self.0.borrow_mut();
        if let Some(Event::Text(last)) = events.last_mut() {
            last.push_str(text);
        } else {
            events.push(Event::Text(text.to_owned()));
        }
    }
}

impl TokenSink for EventSink {
    type Handle = ();

    fn process_token(&self, token: Token, _line_number: u64) -> TokenSinkResult<()> {
        match token {
            Token::CharacterTokens(text) => self.push_text(&text),
            Token::NullCharacterToken => self.push_text("\0"),
            Token::TagToken(tag) => {
                let name = tag.name.to_string();
                match tag.kind {
                    TagKind::StartTag => {
                        let attrs = tag
                            .attrs
                            .iter()
                            .map(|a| (a.name.local.to_string(), a.value.to_string()))
                            .collect();
                        let self_closing = tag.self_closing;
                        self.0.borrow_mut().push(Event::Start {
                            name: name.clone(),
                            attrs,
                            self_closing,
                        });
                        if !self_closing {
                            if RAWTEXT_ELEMENTS.contains(&name.as_str()) {
                                return TokenSinkResult::RawData(RawKind::Rawtext);
                            }
                            if RCDATA_ELEMENTS.contains(&name.as_str()) {
                                return TokenSinkResult::RawData(RawKind::Rcdata);
                            }
                            if name == "plaintext" {
                                return TokenSinkResult::Plaintext;
                            }
                        }
                    }
                    TagKind::EndTag => self.0.borrow_mut().push(Event::End(name)),
                }
            }
            Token::CommentToken(text) => {
                let text = text.to_string();
                let event = if let Some(pi) = text.strip_prefix('?') {
                    Event::Special(pi.to_owned())
                } else if let Some(cdata) = text.strip_prefix("[CDATA[") {
                    Event::Special(cdata.strip_suffix("]]").unwrap_or(cdata).to_owned())
                } else {
                    Event::Comment(text)
                };
                self.0.borrow_mut().push(event);
            }
            Token::DoctypeToken(_) => self.0.borrow_mut().push(Event::Doctype),
            Token::EOFToken | Token::ParseError(_) => {}
        }
        TokenSinkResult::Continue
    }
}

fn tokenize(html: &str) -> Vec<Event> {
    let opts = TokenizerOpts { discard_bom: false, ..TokenizerOpts::default() };
    let tokenizer = Tokenizer::new(EventSink(RefCell::new(Vec::new())), opts);
    let input = BufferQueue::default();
    input.push_back(StrTendril::from_slice(html));
    while !matches!(tokenizer.feed(&input), TokenizerResult::Done) {}
    tokenizer.end();
    tokenizer.sink.0.into_inner()
}

// ---------------------------------------------------------------------------
// The BeautifulSoup tree
// ---------------------------------------------------------------------------

/// Elements BeautifulSoup's HTML builders close at once.
const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "keygen", "link", "menuitem",
    "meta", "param", "source", "track", "wbr", "basefont", "bgsound", "command", "frame", "image",
    "isindex", "nextid", "spacer",
];

type NodeId = usize;

const ROOT: NodeId = 0;

#[derive(Debug)]
enum Kind {
    Document,
    Element {
        name: String,
        attrs: Vec<(String, String)>,
    },
    /// `NavigableString` (and `CData`, `ProcessingInstruction`).
    Text(String),
    /// `Comment` or `Doctype`, which `markdownify` skips.
    Skipped(String),
}

#[derive(Debug)]
struct Node {
    kind: Kind,
    parent: Option<NodeId>,
    children: Vec<NodeId>,
    index: usize,
}

#[derive(Debug)]
struct Dom {
    nodes: Vec<Node>,
}

impl Dom {
    /// `BeautifulSoup(html, "html.parser")`.
    fn parse(events: &[Event]) -> Self {
        let mut builder = Builder {
            dom: Dom {
                nodes: vec![Node {
                    kind: Kind::Document,
                    parent: None,
                    children: Vec::new(),
                    index: 0,
                }],
            },
            stack: vec![ROOT],
            pending: String::new(),
            already_closed: Vec::new(),
        };
        for event in events {
            builder.event(event);
        }
        builder.flush();
        builder.dom
    }

    fn name(&self, id: NodeId) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Document => Some("[document]"),
            Kind::Element { name, .. } => Some(name),
            _ => None,
        }
    }

    fn is_tag(&self, id: NodeId) -> bool {
        matches!(self.nodes[id].kind, Kind::Document | Kind::Element { .. })
    }

    fn attr(&self, id: NodeId, key: &str) -> Option<&str> {
        match &self.nodes[id].kind {
            Kind::Element { attrs, .. } => {
                attrs.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
            }
            _ => None,
        }
    }

    fn parent(&self, id: NodeId) -> Option<NodeId> {
        self.nodes[id].parent
    }

    fn children(&self, id: NodeId) -> &[NodeId] {
        &self.nodes[id].children
    }

    fn previous_sibling(&self, id: NodeId) -> Option<NodeId> {
        let parent = self.parent(id)?;
        let index = self.nodes[id].index;
        index.checked_sub(1).map(|i| self.nodes[parent].children[i])
    }

    fn next_sibling(&self, id: NodeId) -> Option<NodeId> {
        let parent = self.parent(id)?;
        self.nodes[parent].children.get(self.nodes[id].index + 1).copied()
    }

    /// Python truthiness: strings are false when empty, tags always true.
    fn truthy(&self, id: Option<NodeId>) -> bool {
        match id.map(|id| &self.nodes[id].kind) {
            None => false,
            Some(Kind::Text(s) | Kind::Skipped(s)) => !s.is_empty(),
            Some(_) => true,
        }
    }

    fn find_parent(&self, id: NodeId, name: &str) -> bool {
        let mut node = self.parent(id);
        while let Some(parent) = node {
            if self.name(parent) == Some(name) {
                return true;
            }
            node = self.parent(parent);
        }
        false
    }

    /// `find_all(names)`: descendant tags with one of these names.
    fn find_all(&self, id: NodeId, names: &[&str]) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut stack: Vec<NodeId> = self.children(id).iter().rev().copied().collect();
        while let Some(node) = stack.pop() {
            if self.name(node).is_some_and(|n| names.contains(&n)) {
                out.push(node);
            }
            stack.extend(self.children(node).iter().rev());
        }
        out
    }

    /// `find_previous_sibling()`: the previous tag sibling.
    fn previous_tag_sibling(&self, id: NodeId) -> Option<NodeId> {
        let parent = self.parent(id)?;
        let index = self.nodes[id].index;
        self.nodes[parent].children[..index].iter().rev().copied().find(|&c| self.is_tag(c))
    }

    /// Deepest node (element or string) below the document.
    fn max_depth(&self) -> usize {
        let mut max = 0;
        let mut stack = vec![(ROOT, 0usize)];
        while let Some((node, depth)) = stack.pop() {
            max = max.max(depth);
            for &child in self.children(node) {
                stack.push((child, depth + 1));
            }
        }
        max
    }
}

struct Builder {
    dom: Dom,
    stack: Vec<NodeId>,
    pending: String,
    already_closed: Vec<String>,
}

impl Builder {
    fn current(&self) -> NodeId {
        self.stack.last().copied().unwrap_or(ROOT)
    }

    fn add(&mut self, kind: Kind) -> NodeId {
        let parent = self.current();
        let id = self.dom.nodes.len();
        let index = self.dom.nodes[parent].children.len();
        self.dom.nodes.push(Node { kind, parent: Some(parent), children: Vec::new(), index });
        self.dom.nodes[parent].children.push(id);
        id
    }

    /// `endData`'s whitespace rule.
    fn collapse(&self, text: String) -> String {
        let ascii_space = |c: char| matches!(c, ' ' | '\n' | '\t' | '\u{0c}' | '\r');
        let preserve =
            self.stack.iter().any(|&id| matches!(self.dom.name(id), Some("pre" | "textarea")));
        if text.chars().all(ascii_space) && !preserve {
            return if text.contains('\n') { "\n".into() } else { " ".into() };
        }
        text
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.pending);
        let text = self.collapse(text);
        self.add(Kind::Text(text));
    }

    /// `_popToTag`.
    fn pop_to(&mut self, name: &str) {
        if let Some(position) =
            self.stack.iter().rposition(|&id| id != ROOT && self.dom.name(id) == Some(name))
        {
            self.stack.truncate(position);
        }
    }

    fn event(&mut self, event: &Event) {
        match event {
            Event::Text(text) => self.pending.push_str(text),
            Event::Start { name, attrs, self_closing } => {
                self.flush();
                let id = self.add(Kind::Element { name: name.clone(), attrs: attrs.clone() });
                if *self_closing {
                    return;
                }
                if VOID_ELEMENTS.contains(&name.as_str()) {
                    self.already_closed.push(name.clone());
                    return;
                }
                self.stack.push(id);
            }
            Event::End(name) => {
                self.flush();
                if let Some(i) = self.already_closed.iter().position(|n| n == name) {
                    self.already_closed.remove(i);
                } else {
                    self.pop_to(name);
                }
            }
            Event::Comment(text) => {
                self.flush();
                let text = self.collapse(text.clone());
                self.add(Kind::Skipped(text));
            }
            Event::Doctype => {
                self.flush();
                self.add(Kind::Skipped("doctype".into()));
            }
            Event::Special(text) => {
                self.flush();
                let text = self.collapse(text.clone());
                self.add(Kind::Text(text));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// markdownify
// ---------------------------------------------------------------------------

/// `markdownify` conversion functions, by `convert_<name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Conv {
    None,
    A,
    Inline(&'static str),
    Blockquote,
    Br,
    Code,
    Div,
    Dd,
    Dt,
    Heading(usize),
    Hr,
    Img,
    Video,
    List,
    Li,
    P,
    Pre,
    Q,
    Empty,
    Table,
    Caption,
    Figcaption,
    Cell,
    Tr,
    Document,
    /// `convert_soup`, which cannot take the arguments.
    SoupTypeError,
    /// `convert_fn_cache`, the cache dictionary.
    DictTypeError,
}

/// Why `markdownify` failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MarkdownifyError {
    /// Python's `RecursionError`: the HTML nests too deeply.
    Recursion,
    /// A Python `TypeError` `markdownify` raises on some tag names (`soup`,
    /// `fn-cache`); it escapes `fetch_url`.
    Type(String),
}

impl fmt::Display for MarkdownifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Recursion => f.write_str("maximum recursion depth exceeded"),
            Self::Type(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for MarkdownifyError {}

fn is_heading(name: &str) -> Option<usize> {
    let digits = name.strip_prefix('h')?;
    let n = digits.bytes().take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    Some(digits[..n].parse::<usize>().unwrap_or(usize::MAX))
}

fn remove_whitespace_inside_name(name: Option<&str>) -> bool {
    let Some(name) = name else { return false };
    is_heading(name).is_some()
        || matches!(
            name,
            "p" | "blockquote"
                | "article"
                | "div"
                | "section"
                | "ol"
                | "ul"
                | "li"
                | "dl"
                | "dt"
                | "dd"
                | "table"
                | "thead"
                | "tbody"
                | "tfoot"
                | "tr"
                | "td"
                | "th"
        )
}

/// `chomp`.
fn chomp(text: &str) -> (&'static str, &'static str, &str) {
    let prefix = if text.starts_with(' ') { " " } else { "" };
    let suffix = if text.ends_with(' ') { " " } else { "" };
    (prefix, suffix, py_strip(text))
}

/// `re_line_with_content.sub(f, text)`.
fn map_lines(text: &str, f: impl Fn(&str) -> String) -> String {
    text.split('\n').map(f).collect::<Vec<_>>().join("\n")
}

/// `re.sub(r'[\t \r\n]+', ' ', text)`.
fn collapse_all_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    for c in text.chars() {
        if matches!(c, '\t' | ' ' | '\r' | '\n') {
            if !in_run {
                out.push(' ');
            }
            in_run = true;
        } else {
            out.push(c);
            in_run = false;
        }
    }
    out
}

/// `re_newline_whitespace.sub('\n', …)` then `re_whitespace.sub(' ', …)`.
fn normalize_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut run = String::new();
    let flush = |run: &mut String, out: &mut String| {
        if run.is_empty() {
            return;
        }
        if run.contains(['\r', '\n']) {
            out.push('\n');
        } else {
            out.push(' ');
        }
        run.clear();
    };
    for c in text.chars() {
        if matches!(c, '\t' | ' ' | '\r' | '\n') {
            run.push(c);
        } else {
            flush(&mut run, &mut out);
            out.push(c);
        }
    }
    flush(&mut run, &mut out);
    out
}

/// `re_extract_newlines`: `(leading newlines, content, trailing newlines)`.
fn extract_newlines(s: &str) -> (&str, &str, &str) {
    let lead = s.len() - s.trim_start_matches('\n').len();
    let rest = &s[lead..];
    let content = rest.trim_end_matches('\n');
    (&s[..lead], content, &rest[content.len()..])
}

/// Adds a small count to a decimal string (Python's unbounded `int`).
fn add_decimal(digits: &str, add: usize) -> String {
    let digits = digits.trim_start_matches('0');
    let mut out: Vec<u8> = digits.bytes().rev().map(|b| b - b'0').collect();
    let mut carry = add;
    let mut i = 0;
    while carry > 0 {
        if i == out.len() {
            out.push(0);
        }
        let sum = usize::from(out[i]) + carry;
        out[i] = (sum % 10) as u8;
        carry = sum / 10;
        i += 1;
    }
    if out.is_empty() {
        return "0".into();
    }
    out.iter().rev().map(|d| char::from(b'0' + d)).collect()
}

fn colspan(value: Option<&str>) -> usize {
    match value {
        Some(v) if !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit()) => {
            v.parse::<usize>().unwrap_or(usize::MAX).clamp(1, 1000)
        }
        _ => 1,
    }
}

struct Converter<'a> {
    dom: &'a Dom,
    cache: RefCell<HashMap<String, Conv>>,
}

impl Converter<'_> {
    fn inside(&self, id: Option<NodeId>) -> bool {
        id.is_some_and(|id| self.dom.truthy(Some(id)))
            && remove_whitespace_inside_name(id.and_then(|id| self.dom.name(id)))
    }

    fn outside(&self, id: Option<NodeId>) -> bool {
        self.inside(id) || id.is_some_and(|id| self.dom.name(id) == Some("pre"))
    }

    fn is_block_content(&self, id: NodeId) -> bool {
        match &self.dom.nodes[id].kind {
            Kind::Document | Kind::Element { .. } => true,
            Kind::Skipped(_) => false,
            Kind::Text(s) => !py_strip(s).is_empty(),
        }
    }

    fn next_block_content_sibling(&self, id: NodeId) -> Option<NodeId> {
        let mut node = self.dom.next_sibling(id);
        while let Some(n) = node {
            if self.is_block_content(n) {
                return Some(n);
            }
            node = self.dom.next_sibling(n);
        }
        None
    }

    fn conv(&self, name: &str) -> Conv {
        if let Some(conv) = self.cache.borrow().get(name) {
            return *conv;
        }
        let cache_empty = self.cache.borrow().is_empty();
        let lower = name.to_lowercase();
        let fn_name: String = lower
            .chars()
            .map(|c| if matches!(c, '[' | ']' | ':' | '-') { '_' } else { c })
            .collect();
        let conv = match fn_name.as_str() {
            "a" => Conv::A,
            "b" | "strong" => Conv::Inline("**"),
            "em" | "i" => Conv::Inline("*"),
            "del" | "s" => Conv::Inline("~~"),
            "sub" | "sup" => Conv::Inline(""),
            "blockquote" => Conv::Blockquote,
            "br" => Conv::Br,
            "code" | "kbd" | "samp" => Conv::Code,
            "div" | "article" | "section" | "dl" => Conv::Div,
            "dd" => Conv::Dd,
            "dt" => Conv::Dt,
            "hr" => Conv::Hr,
            "img" => Conv::Img,
            "video" => Conv::Video,
            "list" | "ul" | "ol" => Conv::List,
            "li" => Conv::Li,
            "p" => Conv::P,
            "pre" => Conv::Pre,
            "q" => Conv::Q,
            "script" | "style" => Conv::Empty,
            "table" => Conv::Table,
            "caption" => Conv::Caption,
            "figcaption" => Conv::Figcaption,
            "td" | "th" => Conv::Cell,
            "tr" => Conv::Tr,
            "_document_" => Conv::Document,
            "soup" => Conv::SoupTypeError,
            "fn_cache" if !cache_empty => Conv::DictTypeError,
            _ => is_heading(&lower).map_or(Conv::None, Conv::Heading),
        };
        self.cache.borrow_mut().insert(name.to_owned(), conv);
        conv
    }

    fn process_element(
        &self,
        id: NodeId,
        tags: &HashSet<String>,
    ) -> std::result::Result<String, MarkdownifyError> {
        match &self.dom.nodes[id].kind {
            Kind::Text(text) => Ok(self.process_text(id, text, tags)),
            _ => self.process_tag(id, tags),
        }
    }

    fn can_ignore(&self, id: NodeId, remove_inside: bool) -> bool {
        match &self.dom.nodes[id].kind {
            Kind::Document | Kind::Element { .. } => false,
            Kind::Skipped(_) => true,
            Kind::Text(text) => {
                let prev = self.dom.previous_sibling(id);
                let next = self.dom.next_sibling(id);
                if !py_strip(text).is_empty() {
                    false
                } else if remove_inside && (!self.dom.truthy(prev) || !self.dom.truthy(next)) {
                    true
                } else {
                    self.outside(prev) || self.outside(next)
                }
            }
        }
    }

    fn process_tag(
        &self,
        id: NodeId,
        parent_tags: &HashSet<String>,
    ) -> std::result::Result<String, MarkdownifyError> {
        let name = self.dom.name(id).unwrap_or_default().to_owned();
        let remove_inside = self.inside(Some(id));
        let children: Vec<NodeId> = self
            .dom
            .children(id)
            .iter()
            .copied()
            .filter(|&c| !self.can_ignore(c, remove_inside))
            .collect();
        let mut tags = parent_tags.clone();
        tags.insert(name.clone());
        if is_heading(&name).is_some() || matches!(name.as_str(), "td" | "th") {
            tags.insert("_inline".into());
        }
        if matches!(name.as_str(), "pre" | "code" | "kbd" | "samp") {
            tags.insert("_noformat".into());
        }
        let mut strings = Vec::with_capacity(children.len());
        for child in children {
            let s = self.process_element(child, &tags)?;
            if !s.is_empty() {
                strings.push(s);
            }
        }
        let text = if name == "pre" || self.dom.find_parent(id, "pre") {
            strings.concat()
        } else {
            let mut updated: Vec<String> = vec![String::new()];
            for s in &strings {
                let (leading, content, trailing) = extract_newlines(s);
                let mut leading = leading.to_owned();
                if updated.last().is_some_and(|l| !l.is_empty()) && !leading.is_empty() {
                    let prev = updated.pop().unwrap_or_default();
                    let n = prev.len().max(leading.len()).min(2);
                    leading = "\n".repeat(n);
                }
                updated.push(leading);
                updated.push(content.to_owned());
                updated.push(trailing.to_owned());
            }
            updated.concat()
        };
        self.convert(id, &name, text, parent_tags)
    }

    fn process_text(&self, id: NodeId, text: &str, tags: &HashSet<String>) -> String {
        let mut text =
            if tags.contains("pre") { text.to_owned() } else { normalize_whitespace(text) };
        if !tags.contains("_noformat") && !text.is_empty() {
            text = text.replace('*', "\\*").replace('_', "\\_");
        }
        let parent = self.dom.parent(id);
        let prev = self.dom.previous_sibling(id);
        let next = self.dom.next_sibling(id);
        if self.outside(prev) || (self.inside(parent) && !self.dom.truthy(prev)) {
            text = text.trim_start_matches([' ', '\t', '\r', '\n']).to_owned();
        }
        if self.outside(next) || (self.inside(parent) && !self.dom.truthy(next)) {
            text = py_rstrip(&text).to_owned();
        }
        text
    }

    fn convert(
        &self,
        id: NodeId,
        name: &str,
        text: String,
        tags: &HashSet<String>,
    ) -> std::result::Result<String, MarkdownifyError> {
        let inline = tags.contains("_inline");
        let noformat = tags.contains("_noformat");
        Ok(match self.conv(name) {
            Conv::None => text,
            Conv::SoupTypeError => {
                return Err(MarkdownifyError::Type(
                    "MarkdownConverter.convert_soup() got an unexpected keyword argument \
                     'parent_tags'"
                        .into(),
                ));
            }
            Conv::DictTypeError => {
                return Err(MarkdownifyError::Type("'dict' object is not callable".into()));
            }
            Conv::Document => text.trim_matches('\n').to_owned(),
            Conv::A => {
                if noformat {
                    return Ok(text);
                }
                let (prefix, suffix, text) = chomp(&text);
                if text.is_empty() {
                    return Ok(String::new());
                }
                let href = self.dom.attr(id, "href");
                let title = self.dom.attr(id, "title").filter(|t| !t.is_empty());
                if Some(text.replace("\\_", "_").as_str()) == href && title.is_none() {
                    return Ok(format!("<{}>", href.unwrap_or_default()));
                }
                let title_part =
                    title.map_or_else(String::new, |t| format!(" \"{}\"", t.replace('"', "\\\"")));
                match href.filter(|h| !h.is_empty()) {
                    Some(href) => format!("{prefix}[{text}]({href}{title_part}){suffix}"),
                    None => text.to_owned(),
                }
            }
            Conv::Inline(markup) => {
                if noformat {
                    return Ok(text);
                }
                let (prefix, suffix, text) = chomp(&text);
                if text.is_empty() {
                    return Ok(String::new());
                }
                format!("{prefix}{markup}{text}{markup}{suffix}")
            }
            Conv::Blockquote => {
                let text = text.trim_matches([' ', '\t', '\r', '\n']);
                if inline {
                    return Ok(format!(" {text} "));
                }
                if text.is_empty() {
                    return Ok("\n".into());
                }
                let text =
                    map_lines(text, |l| if l.is_empty() { ">".into() } else { format!("> {l}") });
                format!("\n{text}\n\n")
            }
            Conv::Br => {
                if inline {
                    return Ok(if text.is_empty() { " ".into() } else { format!("{text} ") });
                }
                format!("  \n{text}")
            }
            Conv::Code => {
                if noformat {
                    return Ok(text);
                }
                let (prefix, suffix, text) = chomp(&text);
                if text.is_empty() {
                    return Ok(String::new());
                }
                let max = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
                let delimiter = "`".repeat(max + 1);
                let text = if max > 0 { format!(" {text} ") } else { text.to_owned() };
                format!("{prefix}{delimiter}{text}{delimiter}{suffix}")
            }
            Conv::Div => {
                if inline {
                    return Ok(format!(" {} ", py_strip(&text)));
                }
                let text = py_strip(&text);
                if text.is_empty() { String::new() } else { format!("\n\n{text}\n\n") }
            }
            Conv::Dd => {
                let text = py_strip(&text);
                if inline {
                    return Ok(format!(" {text} "));
                }
                if text.is_empty() {
                    return Ok("\n".into());
                }
                let text =
                    map_lines(
                        text,
                        |l| if l.is_empty() { String::new() } else { format!("    {l}") },
                    );
                let rest: String = text.chars().skip(1).collect();
                format!(":{rest}\n")
            }
            Conv::Dt => {
                let text = collapse_all_whitespace(py_strip(&text));
                if inline {
                    return Ok(format!(" {text} "));
                }
                if text.is_empty() {
                    return Ok("\n".into());
                }
                format!("\n\n{text}\n")
            }
            Conv::Heading(n) => {
                if inline {
                    return Ok(text);
                }
                let n = n.clamp(1, 6);
                let text = py_strip(&text);
                if n <= 2 {
                    let text = py_rstrip(text);
                    if text.is_empty() {
                        return Ok(String::new());
                    }
                    let pad = if n == 1 { "=" } else { "-" };
                    return Ok(format!("\n\n{text}\n{}\n\n", pad.repeat(text.chars().count())));
                }
                let text = collapse_all_whitespace(text);
                format!("\n\n{} {text}\n\n", "#".repeat(n))
            }
            Conv::Hr => "\n\n---\n\n".into(),
            Conv::Img => {
                let alt = self.dom.attr(id, "alt").unwrap_or_default();
                let src = self.dom.attr(id, "src").unwrap_or_default();
                let title = self.dom.attr(id, "title").unwrap_or_default();
                let title_part = if title.is_empty() {
                    String::new()
                } else {
                    format!(" \"{}\"", title.replace('"', "\\\""))
                };
                if inline {
                    return Ok(alt.to_owned());
                }
                format!("![{alt}]({src}{title_part})")
            }
            Conv::Video => {
                if inline {
                    return Ok(text);
                }
                let mut src = self.dom.attr(id, "src").unwrap_or_default();
                if src.is_empty()
                    && let Some(&source) = self
                        .dom
                        .find_all(id, &["source"])
                        .iter()
                        .find(|&&s| self.dom.attr(s, "src").is_some())
                {
                    src = self.dom.attr(source, "src").unwrap_or_default();
                }
                let poster = self.dom.attr(id, "poster").unwrap_or_default();
                match (src.is_empty(), poster.is_empty()) {
                    (false, false) => format!("[![{text}]({poster})]({src})"),
                    (false, true) => format!("[{text}]({src})"),
                    (true, false) => format!("![{text}]({poster})"),
                    (true, true) => text,
                }
            }
            Conv::List => {
                let before_paragraph = self
                    .next_block_content_sibling(id)
                    .is_some_and(|n| !matches!(self.dom.name(n), Some("ul" | "ol")));
                if tags.contains("li") {
                    return Ok(format!("\n{}", py_rstrip(&text)));
                }
                format!("\n\n{text}{}", if before_paragraph { "\n" } else { "" })
            }
            Conv::Li => self.convert_li(id, &text),
            Conv::P => {
                let text = text.trim_matches([' ', '\t', '\r', '\n']);
                if inline {
                    return Ok(format!(" {text} "));
                }
                if text.is_empty() { String::new() } else { format!("\n\n{text}\n\n") }
            }
            Conv::Pre => {
                if text.is_empty() {
                    return Ok(String::new());
                }
                // re_pre_lstrip: ^[ \n]*\n
                let lead = text.len() - text.trim_start_matches([' ', '\n']).len();
                let text = match text[..lead].rfind('\n') {
                    Some(i) => &text[i + 1..],
                    None => text.as_str(),
                };
                let text = text.trim_end_matches([' ', '\n']);
                format!("\n\n```\n{text}\n```\n\n")
            }
            Conv::Q => format!("\"{text}\""),
            Conv::Empty => String::new(),
            Conv::Table => format!("\n\n{}\n\n", py_strip(&text)),
            Conv::Caption => format!("{}\n\n", py_strip(&text)),
            Conv::Figcaption => format!("\n\n{}\n\n", py_strip(&text)),
            Conv::Cell => {
                let span = colspan(self.dom.attr(id, "colspan"));
                format!(" {}{}", py_strip(&text).replace('\n', " "), " |".repeat(span))
            }
            Conv::Tr => self.convert_tr(id, &text),
        })
    }

    fn convert_li(&self, id: NodeId, text: &str) -> String {
        let text = py_strip(text);
        if text.is_empty() {
            return "\n".into();
        }
        let parent = self.dom.parent(id);
        let bullet = if parent.is_some_and(|p| self.dom.name(p) == Some("ol")) {
            let parent = parent.unwrap_or(ROOT);
            let start = self
                .dom
                .attr(parent, "start")
                .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
                .unwrap_or("1");
            let index = self.dom.nodes[id].index;
            let previous = self.dom.children(parent)[..index]
                .iter()
                .filter(|&&c| self.dom.name(c) == Some("li"))
                .count();
            format!("{}.", add_decimal(start, previous))
        } else {
            let mut depth: i64 = -1;
            let mut node = Some(id);
            while let Some(n) = node {
                if self.dom.name(n) == Some("ul") {
                    depth += 1;
                }
                node = self.dom.parent(n);
            }
            let bullets = ['*', '+', '-'];
            bullets[depth.rem_euclid(3) as usize].to_string()
        };
        let bullet = format!("{bullet} ");
        let width = bullet.chars().count();
        let indent = " ".repeat(width);
        let text =
            map_lines(text, |l| if l.is_empty() { String::new() } else { format!("{indent}{l}") });
        let rest: String = text.chars().skip(width).collect();
        format!("{bullet}{rest}\n")
    }

    fn convert_tr(&self, id: NodeId, text: &str) -> String {
        let dom = self.dom;
        let cells = dom.find_all(id, &["td", "th"]);
        let parent = dom.parent(id).unwrap_or(ROOT);
        let parent_name = dom.name(parent);
        let is_first_row = dom.previous_tag_sibling(id).is_none();
        let is_headrow = cells.iter().all(|&c| dom.name(c) == Some("th"))
            || (parent_name == Some("thead") && dom.find_all(parent, &["tr"]).len() == 1);
        let is_head_row_missing = (is_first_row && parent_name != Some("tbody"))
            || (is_first_row
                && parent_name == Some("tbody")
                && dom.parent(parent).is_some_and(|pp| dom.find_all(pp, &["thead"]).is_empty()));
        let full_colspan: usize = cells.iter().map(|&c| colspan(dom.attr(c, "colspan"))).sum();
        let row = |cell: &str| {
            let cells = vec![cell; full_colspan];
            format!("| {} |\n", cells.join(" | "))
        };
        let mut overline = String::new();
        let mut underline = String::new();
        if is_headrow && is_first_row {
            underline = row("---");
        } else if is_head_row_missing
            || (is_first_row
                && (parent_name == Some("table")
                    || (parent_name == Some("tbody")
                        && dom.previous_tag_sibling(parent).is_none())))
        {
            overline = row("") + &row("---");
        }
        format!("{overline}|{text}\n{underline}")
    }
}

/// `markdownify.markdownify(html)` with its default options.
///
/// # Errors
///
/// [`MarkdownifyError::Recursion`] when the elements nest deeper than
/// [`MARKDOWNIFY_MAX_DEPTH`], Python's `RecursionError`.
pub fn markdownify(html: &str) -> std::result::Result<String, MarkdownifyError> {
    let dom = Dom::parse(&tokenize(html));
    if dom.max_depth() > MARKDOWNIFY_MAX_DEPTH {
        return Err(MarkdownifyError::Recursion);
    }
    let converter = Converter { dom: &dom, cache: RefCell::new(HashMap::new()) };
    converter.process_tag(ROOT, &HashSet::new())
}

/// Python's `_TextExtractor`: the text of the page, script, style, noscript
/// and template content left out, each run of text whitespace-collapsed,
/// separated by blank lines.
pub fn extract_text(html: &str) -> String {
    const SKIP: &[&str] = &["script", "style", "noscript", "template"];
    let mut parts: Vec<String> = Vec::new();
    let mut skip_depth = 0usize;
    for event in tokenize(html) {
        match event {
            Event::Start { name, self_closing, .. } => {
                if SKIP.contains(&name.as_str()) && !self_closing {
                    skip_depth += 1;
                }
            }
            Event::End(name) => {
                if SKIP.contains(&name.as_str()) && skip_depth > 0 {
                    skip_depth -= 1;
                }
            }
            Event::Text(data) => {
                if skip_depth > 0 {
                    continue;
                }
                let text =
                    data.split(py_isspace).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ");
                if !text.is_empty() {
                    parts.push(text);
                }
            }
            Event::Comment(_) | Event::Doctype | Event::Special(_) => {}
        }
    }
    parts.join("\n\n")
}

/// Python's `_html_to_markdown_content`: [`markdownify`], or
/// [`extract_text`] when the HTML nests too deeply.
///
/// # Errors
///
/// The `TypeError` `markdownify` raises on some tag names, which Python
/// does not catch either.
pub fn html_to_markdown_content(html: &str) -> std::result::Result<String, MarkdownifyError> {
    match markdownify(html) {
        Err(MarkdownifyError::Recursion) => {
            tracing::warn!("markdownify hit recursion depth; falling back to text extraction");
            Ok(extract_text(html))
        }
        other => other,
    }
}

// ---------------------------------------------------------------------------
// Fetching
// ---------------------------------------------------------------------------

/// requests' `Response.text`: the body decoded with the `Content-Type`
/// charset, `ISO-8859-1` for other `text` types, UTF-8 for JSON, and else
/// with requests' `apparent_encoding` (see [`apparent_encoding`]); always
/// with `errors="replace"`, through a port of Python's codec lookup and
/// codecs. A charset Python does not know decodes as UTF-8, as requests
/// falls back on a `LookupError`.
#[must_use]
pub fn response_text(body: &[u8], content_type: Option<&str>) -> String {
    if body.is_empty() {
        return String::new();
    }
    let encoding = content_type.filter(|c| !c.is_empty()).and_then(|header| {
        let mut tokens = header.split(';');
        let content_type = tokens.next().unwrap_or("").trim();
        let mut charset = None;
        for param in tokens {
            let param = param.trim();
            if let Some(idx) = param.find('=') {
                let key = strip_chars(&param[..idx], "\"' ").to_lowercase();
                let value = strip_chars(&param[idx + 1..], "\"' ");
                if key == "charset" {
                    charset = Some(strip_chars(value, "'\"").to_owned());
                }
            }
        }
        charset.or_else(|| {
            if content_type.contains("text") {
                Some("ISO-8859-1".to_owned())
            } else if content_type.contains("application/json") {
                Some("utf-8".to_owned())
            } else {
                None
            }
        })
    });
    let codec = match encoding {
        Some(label) => charset::lookup(&label),
        None => charset::detect(body).map(|(_, codec)| codec),
    };
    codec
        .and_then(|codec| charset::decode(codec, body, charset::Errors::Replace).ok())
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned())
}

/// requests' `Response.apparent_encoding`: `charset_normalizer.detect(body)
/// ["encoding"]`, by a port of `charset_normalizer` 3.5.2 (`from_bytes`, its
/// mess and coherence detectors, language frequencies and `best()`), with
/// Python's codecs; `None` when no encoding fits.
#[must_use]
pub fn apparent_encoding(body: &[u8]) -> Option<String> {
    charset::detect(body).map(|(name, _)| name)
}

/// A finished hop.
struct Hop {
    status: u16,
    reason: String,
    location: Option<String>,
    content_type: Option<String>,
    body: Vec<u8>,
}

/// Why a fetch failed, with the category the tool reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FetchError {
    /// `category: "validation"`.
    Validation(String),
    /// `category: "redirects"`.
    Redirects(String),
    /// `category: "network"`: connection, timeout and HTTP status errors.
    Network(String),
    /// An exception Python does not catch: the tool call fails.
    Uncaught(String),
}

impl From<UrlError> for FetchError {
    fn from(error: UrlError) -> Self {
        match error {
            UrlError::Validation(message) => Self::Validation(message),
            UrlError::Value(message) => Self::Uncaught(message),
        }
    }
}

/// An OS error as Python shows it: `str()` (`[WinError N] message` or
/// `[Errno N] message`) and `repr()` (`ConnectionResetError(…)`).
fn os_error(error: &std::io::Error) -> Option<(String, String)> {
    use std::io::ErrorKind;
    let code = error.raw_os_error()?;
    let full = std::io::Error::from_raw_os_error(code).to_string();
    let message = full.strip_suffix(&format!(" (os error {code})")).unwrap_or(&full);
    let class = match error.kind() {
        ErrorKind::ConnectionReset => "ConnectionResetError",
        ErrorKind::ConnectionRefused => "ConnectionRefusedError",
        ErrorKind::ConnectionAborted => "ConnectionAbortedError",
        ErrorKind::BrokenPipe => "BrokenPipeError",
        ErrorKind::TimedOut => "TimeoutError",
        _ => "OSError",
    };
    if cfg!(windows) {
        // `FormatMessageW` text without trailing blanks and dots; Winsock
        // codes are their own errno, other codes are approximated as EINVAL.
        let message = message.trim_end_matches(|c: char| c <= ' ' || c == '.');
        let errno = if (10000..12000).contains(&code) { code } else { 22 };
        Some((
            format!("[WinError {code}] {message}"),
            format!("{class}({errno}, {}, None, {code}, None)", py_repr(message)),
        ))
    } else {
        Some((
            format!("[Errno {code}] {message}"),
            format!("{class}({code}, {})", py_repr(message)),
        ))
    }
}

/// The `ssl` exception (repr) Python raises for a TLS failure.
fn ssl_error(error: &rustls::Error, host: &str) -> String {
    use rustls::{AlertDescription, CertificateError as Cert, Error as Tls};
    let verify = |reason: String| {
        format!(
            "SSLCertVerificationError(1, {})",
            py_repr(&format!(
                "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: {reason} \
                 (_ssl.c:1082)"
            ))
        )
    };
    let ssl = |code: &str, reason: &str| {
        format!("SSLError(1, {})", py_repr(&format!("[SSL: {code}] {reason} (_ssl.c:1082)")))
    };
    match error {
        Tls::InvalidCertificate(cert) => verify(match cert {
            Cert::UnknownIssuer => "unable to get local issuer certificate".to_owned(),
            Cert::Expired | Cert::ExpiredContext { .. } => "certificate has expired".to_owned(),
            Cert::NotValidYet | Cert::NotValidYetContext { .. } => {
                "certificate is not yet valid".to_owned()
            }
            Cert::Revoked => "certificate revoked".to_owned(),
            Cert::BadSignature => "certificate signature failure".to_owned(),
            Cert::InvalidPurpose | Cert::InvalidPurposeContext { .. } => {
                "unsupported certificate purpose".to_owned()
            }
            Cert::NotValidForName | Cert::NotValidForNameContext { .. } => {
                if py_ip_address(host).is_some() {
                    format!("IP address mismatch, certificate is not valid for {}.", py_repr(host))
                } else {
                    format!("Hostname mismatch, certificate is not valid for {}.", py_repr(host))
                }
            }
            other => other.to_string(),
        }),
        Tls::InvalidMessage(_) => ssl("WRONG_VERSION_NUMBER", "wrong version number"),
        Tls::AlertReceived(AlertDescription::HandshakeFailure) => {
            ssl("SSLV3_ALERT_HANDSHAKE_FAILURE", "sslv3 alert handshake failure")
        }
        Tls::AlertReceived(AlertDescription::ProtocolVersion) => {
            ssl("TLSV1_ALERT_PROTOCOL_VERSION", "tlsv1 alert protocol version")
        }
        other => format!("SSLError(1, {})", py_repr(&other.to_string())),
    }
}

/// What urllib3 shows of a connection in its error texts.
struct Endpoint {
    https: bool,
    /// The pool's host: lower case, without IPv6 brackets.
    host: String,
    port: u32,
    /// requests' `PreparedRequest.path_url`.
    path_url: String,
    timeout: i64,
}

impl Endpoint {
    fn new(target: &str, timeout: i64) -> Self {
        let parsed = parse_url(target).ok();
        let https = parsed
            .as_ref()
            .and_then(|p| p.scheme.as_deref())
            .is_some_and(|s| s.eq_ignore_ascii_case("https"));
        let host = parsed
            .as_ref()
            .and_then(|p| p.host.as_deref())
            .map(|h| {
                let h = h.to_lowercase();
                match h.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
                    Some(inner) => inner.to_owned(),
                    None => h,
                }
            })
            .unwrap_or_default();
        let port = parsed.as_ref().and_then(|p| p.port).unwrap_or(if https { 443 } else { 80 });
        let path_url = urlsplit(target).map_or_else(
            |_| "/".to_owned(),
            |split| {
                let mut path = if split.path.is_empty() { "/".to_owned() } else { split.path };
                if let Some(query) = split.query.filter(|q| !q.is_empty()) {
                    path.push('?');
                    path.push_str(&query);
                }
                path
            },
        );
        Self { https, host, port, path_url, timeout }
    }

    fn prefix(&self) -> &'static str {
        if self.https { "HTTPS" } else { "HTTP" }
    }

    /// `str(HTTPConnectionPool)`.
    fn pool(&self) -> String {
        format!("{}ConnectionPool(host={}, port={})", self.prefix(), py_repr(&self.host), self.port)
    }

    /// The connection's `host`: trailing dots dropped.
    fn conn_host(&self) -> &str {
        self.host.trim_end_matches('.')
    }

    /// `str(HTTPConnection)`.
    fn conn(&self) -> String {
        format!(
            "{}Connection(host={}, port={})",
            self.prefix(),
            py_repr(self.conn_host()),
            self.port
        )
    }

    /// `ConnectTimeoutError` under `MaxRetryError`.
    fn connect_timeout(&self) -> String {
        // Python's object address is arbitrary; any address will do.
        self.max_retries(&format!(
            "ConnectTimeoutError(<{} at {:p}>, {})",
            self.conn(),
            self,
            py_repr(&format!(
                "Connection to {} timed out. (connect timeout={})",
                self.conn_host(),
                self.timeout
            ))
        ))
    }

    /// `MaxRetryError` as requests shows it.
    fn max_retries(&self, reason: &str) -> String {
        format!(
            "{}: Max retries exceeded with url: {} (Caused by {reason})",
            self.pool(),
            self.path_url
        )
    }
}

async fn send(
    target: &str,
    hostname: &str,
    ips: Vec<IpAddr>,
    timeout: i64,
    jar: &Arc<reqwest::cookie::Jar>,
) -> std::result::Result<Hop, String> {
    let endpoint = Endpoint::new(target, timeout);
    let url = url::Url::parse(target).map_err(|error| error.to_string())?;
    let response = http1::get(&http1::Request {
        endpoint: &endpoint,
        url: &url,
        server_name: hostname,
        ips: &ips,
        user_agent: USER_AGENT,
        jar,
    })
    .await?;
    Ok(Hop {
        status: response.status,
        reason: response.reason.clone(),
        location: response.header("location"),
        content_type: response.header("content-type"),
        body: response.body,
    })
}

/// The transport (the `url` crate, which `reqwest` dials) must reach the
/// host the guard validated.
fn check_transport_host(
    target: &str,
    current_url: &str,
    hostname: &str,
    encoded: &str,
    ips: &[IpAddr],
) -> std::result::Result<(), UrlError> {
    let parsed = url::Url::parse(target).ok();
    let (ok, shown) = match parsed.as_ref().and_then(url::Url::host) {
        Some(url::Host::Domain(domain)) => (domain == encoded, domain.to_owned()),
        Some(url::Host::Ipv4(ip)) => (ips.contains(&IpAddr::V4(ip)), ip.to_string()),
        Some(url::Host::Ipv6(ip)) => (ips.contains(&IpAddr::V6(ip)), ip.to_string()),
        None => (false, String::new()),
    };
    if ok {
        return Ok(());
    }
    Err(validation(format!(
        "URL {} has an ambiguous host ({} vs {})",
        py_repr(current_url),
        py_repr(hostname),
        py_repr(&shown)
    )))
}

/// Python's `_fetch_with_redirects`: the final target URL, status and text.
async fn fetch_with_redirects(
    url: &str,
    timeout: i64,
    guard: &SsrfGuard,
) -> std::result::Result<(String, u16, String), FetchError> {
    let jar = Arc::new(reqwest::cookie::Jar::default());
    let mut current_url = url.to_owned();
    for _hop in 0..=MAX_FETCH_REDIRECTS {
        let (target, hostname) = canonical_target(&current_url)?;
        let validated = {
            let (hostname, current_url, guard) = (hostname.clone(), current_url.clone(), *guard);
            tokio::task::spawn_blocking(move || {
                resolve_validated_ips_with(&hostname, &current_url, &guard)
            })
            .await
            .map_err(|error| FetchError::Uncaught(error.to_string()))??
        };
        let encoded = encode_hostname(&hostname)?;
        let ips: Vec<IpAddr> = validated.iter().filter_map(|ip| ip.parse().ok()).collect();
        check_transport_host(&target, &current_url, &hostname, &encoded, &ips)?;
        if timeout <= 0 {
            return Err(FetchError::Uncaught(format!(
                "Attempted to set connect timeout to {timeout}, but the timeout cannot be set to \
                 a value less than or equal to 0."
            )));
        }
        let hop = send(&target, &encoded, ips, timeout, &jar).await.map_err(FetchError::Network)?;

        if (300..400).contains(&hop.status) {
            let Some(location) = hop.location.filter(|l| !l.is_empty()) else {
                return Err(FetchError::Validation(format!(
                    "Redirect response (status {}) at {} is missing a Location header",
                    hop.status,
                    py_repr(&current_url)
                )));
            };
            current_url = urljoin(&target, &location)?;
            continue;
        }
        let kind = match hop.status {
            400..=499 => Some("Client"),
            500..=599 => Some("Server"),
            _ => None,
        };
        if let Some(kind) = kind {
            return Err(FetchError::Network(format!(
                "{} {kind} Error: {} for url: {target}",
                hop.status, hop.reason
            )));
        }
        let text = response_text(&hop.body, hop.content_type.as_deref());
        return Ok((target, hop.status, text));
    }
    Err(FetchError::Redirects(format!(
        "Exceeded {MAX_FETCH_REDIRECTS} redirects starting from {}",
        py_repr(url)
    )))
}

/// Python's `fetch_url`: `{"url", "markdown_content", "status_code",
/// "content_length"}`, or `{"error": "Fetch URL error: …", "url",
/// "category"}` with category `validation`, `redirects` or `network`.
///
/// # Errors
///
/// What Python does not catch either: a `ValueError` of `urlparse`, a
/// timeout of zero or less, a `TypeError` of `markdownify`.
pub async fn fetch_url(url: &str, timeout: i64) -> Result<Value> {
    fetch_url_with(url, timeout, &SsrfGuard::default()).await
}

/// [`fetch_url`] with another [`SsrfGuard`].
///
/// # Errors
///
/// As [`fetch_url`].
pub async fn fetch_url_with(url: &str, timeout: i64, guard: &SsrfGuard) -> Result<Value> {
    let (final_url, status, text) = match fetch_with_redirects(url, timeout, guard).await {
        Ok(response) => response,
        Err(error) => {
            let (message, category) = match error {
                FetchError::Validation(m) => (m, "validation"),
                FetchError::Redirects(m) => (m, "redirects"),
                FetchError::Network(m) => (m, "network"),
                FetchError::Uncaught(m) => return Err(Error::InvalidInput(m)),
            };
            return Ok(json!({
                "error": format!("Fetch URL error: {message}"),
                "url": url,
                "category": category,
            }));
        }
    };
    let markdown_content =
        html_to_markdown_content(&text).map_err(|error| Error::InvalidInput(error.to_string()))?;
    if markdown_content.is_empty() {
        tracing::warn!("fetch_url produced empty content for {final_url} (status {status})");
    }
    let content_length = markdown_content.chars().count();
    Ok(json!({
        "url": final_url,
        "markdown_content": markdown_content,
        "status_code": status,
        "content_length": content_length,
    }))
}

/// Python's `fetch_url` arguments.
#[derive(Debug, Deserialize, JsonSchema)]
struct FetchUrlArgs {
    /// The URL to fetch (must be a valid HTTP/HTTPS URL).
    url: String,
    /// Request timeout in seconds.
    #[serde(default = "default_timeout", deserialize_with = "lax_int")]
    #[schemars(with = "i64")]
    timeout: i64,
}

fn default_timeout() -> i64 {
    30
}

/// Pydantic's lax `int`: integers, integral floats, integer strings and
/// booleans.
fn lax_int<'de, D: Deserializer<'de>>(deserializer: D) -> std::result::Result<i64, D::Error> {
    use serde::de::Error as _;

    let value = Value::deserialize(deserializer)?;
    let invalid = || D::Error::custom("Input should be a valid integer");
    match value {
        Value::Bool(b) => Ok(i64::from(b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                return Ok(i);
            }
            match n.as_f64() {
                Some(f) if f.fract() == 0.0 && f.abs() < 9.2e18 => Ok(f as i64),
                _ => Err(invalid()),
            }
        }
        Value::String(s) => s.trim().parse::<i64>().map_err(|_| invalid()),
        _ => Err(invalid()),
    }
}

/// The `fetch_url` tool, Python's `fetch_url` under `@tool`.
///
/// # Errors
///
/// When the argument schema cannot be built.
pub fn fetch_url_tool() -> Result<FnTool> {
    FnTool::new(FETCH_URL_TOOL_NAME, FETCH_URL_DESCRIPTION, |args: FetchUrlArgs| async move {
        Ok(langchain_core::utils::python::json_dumps(&fetch_url(&args.url, args.timeout).await?))
    })
}
