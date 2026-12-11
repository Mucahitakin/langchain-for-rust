//! Deterministic Auto-mode rules of Python's `auto_mode.py`: path checks,
//! routine writes, read-only repository commands, and reason redaction.
//!
//! Python's regular expressions are matched by hand here, with the Unicode
//! semantics Python's `re` gives them on `str` (`\s` is `str.isspace`, `\w`
//! is a letter, a number or `_`, `\d` is a decimal digit, and `(?i)` also
//! folds `İ`, `ı`, `ſ` and the Kelvin sign). Paths follow `pathlib` and
//! `os.path` of the running platform.

use std::path::{Path, PathBuf};

use deepagents_acp::utils::{contains_dangerous_patterns, shlex_split};
use langchain_core::ToolCall;
use serde_json::{Map, Value};
use unicode_general_category::{GeneralCategory, get_general_category};

use crate::mcp::tools::MCP_MARKER;

/// Maximum characters of a sanitized reason, Python's `_REASON_LIMIT`.
pub const REASON_LIMIT: usize = 512;
/// Minimum tokens of a fixed repository command, Python's
/// `_MIN_COMMAND_PARTS`.
pub const MIN_COMMAND_PARTS: usize = 2;
/// Nesting depth kept by [`summarize_value`], Python's
/// `_MAX_ARGUMENT_DEPTH`.
pub const MAX_ARGUMENT_DEPTH: usize = 4;

/// Python's `_ANSI_RE` (matched by [`strip_ansi`]).
pub const ANSI_RE: &str = r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07]*(?:\x07|\x1b\\))";
/// Python's `_CONTROL_RE` (matched by [`strip_control`]).
pub const CONTROL_RE: &str = r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]";
/// Python's `_URL_RE`, case-insensitive (matched by [`redact_urls`]).
pub const URL_RE: &str = r#"https?://[^\s<>"']+"#;
/// Python's `_SECRET_ASSIGNMENT_RE` (matched by
/// [`redact_secret_assignments`]).
pub const SECRET_ASSIGNMENT_RE: &str =
    r"(?i)\b([A-Z][A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*)\s*=\s*([^\s,;]+)";
/// Python's `_SECRET_KEY_RE` (searched by [`secret_key_search`]).
pub const SECRET_KEY_RE: &str = r"(?i)(?:key|token|secret|password|credential|authorization)";
/// Python's `_SHELL_CONTROL_RE` (searched by [`shell_control_search`]).
pub const SHELL_CONTROL_RE: &str = r"(?:\n|\r|&&|\|\||[;&|`<>]|\$\(|\$\{)";
/// Python's `_GIT_COUNT_RE`, matched whole (see [`git_option_allowed`]).
pub const GIT_COUNT_RE: &str = r"-\d+";

const DEFAULT_REASON: &str = "The action was not authorized by the user request.";

// ---------------------------------------------------------------------------
// Python character classes
// ---------------------------------------------------------------------------

/// Python's `str.isspace`, which is also `\s` of `re` on `str`.
fn py_isspace(c: char) -> bool {
    matches!(
        c,
        '\t' | '\n'
            | '\u{b}'
            | '\u{c}'
            | '\r'
            | '\u{1c}'..='\u{1f}'
            | ' '
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// `\w` of Python's `re` on `str`: a letter, a number, or `_`.
fn py_is_word(c: char) -> bool {
    use GeneralCategory as G;
    c == '_'
        || matches!(
            get_general_category(c),
            G::UppercaseLetter
                | G::LowercaseLetter
                | G::TitlecaseLetter
                | G::ModifierLetter
                | G::OtherLetter
                | G::DecimalNumber
                | G::LetterNumber
                | G::OtherNumber
        )
}

/// `\d` of Python's `re` on `str`.
fn py_is_decimal(c: char) -> bool {
    get_general_category(c) == GeneralCategory::DecimalNumber
}

/// Whether `c` matches the ASCII letter `letter` under Python's Unicode
/// `re.IGNORECASE`.
fn ci_letter(c: char, letter: char) -> bool {
    if c.eq_ignore_ascii_case(&letter) {
        return true;
    }
    match letter.to_ascii_lowercase() {
        'i' => matches!(c, '\u{130}' | '\u{131}'),
        'k' => c == '\u{212a}',
        's' => c == '\u{17f}',
        _ => false,
    }
}

/// `(?i)[A-Z]` of Python's `re`.
fn ci_upper_class(c: char) -> bool {
    c.is_ascii_alphabetic() || matches!(c, '\u{130}' | '\u{131}' | '\u{17f}' | '\u{212a}')
}

/// `(?i)[A-Z0-9_]` of Python's `re`.
fn ci_name_class(c: char) -> bool {
    ci_upper_class(c) || c.is_ascii_digit() || c == '_'
}

/// Python's `str.strip()`.
fn py_strip(text: &str) -> &str {
    text.trim_matches(py_isspace)
}

/// Python's `str.split()`.
fn py_split(text: &str) -> Vec<&str> {
    text.split(py_isspace).filter(|part| !part.is_empty()).collect()
}

/// Whether `keyword` (ASCII) matches `chars` at `at` case-insensitively.
fn ci_keyword_at(chars: &[char], at: usize, keyword: &str) -> bool {
    let len = keyword.chars().count();
    at + len <= chars.len()
        && keyword.chars().zip(&chars[at..at + len]).all(|(k, &c)| ci_letter(c, k))
}

// ---------------------------------------------------------------------------
// Python's regular expressions
// ---------------------------------------------------------------------------

/// Removes matches of [`ANSI_RE`], Python's `_ANSI_RE.sub("", text)`.
pub fn strip_ansi(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\x1b'
            && let Some(end) = ansi_match_end(&chars, i)
        {
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn ansi_match_end(chars: &[char], start: usize) -> Option<usize> {
    match chars.get(start + 1) {
        Some('[') => {
            let mut j = start + 2;
            while chars.get(j).is_some_and(|c| ('0'..='?').contains(c)) {
                j += 1;
            }
            while chars.get(j).is_some_and(|c| (' '..='/').contains(c)) {
                j += 1;
            }
            chars.get(j).filter(|c| ('@'..='~').contains(*c)).map(|_| j + 1)
        }
        Some(']') => {
            let body = start + 2;
            if let Some(bell) = chars[body..].iter().position(|&c| c == '\x07') {
                return Some(body + bell + 1);
            }
            (body..chars.len().saturating_sub(1))
                .rev()
                .find(|&j| chars[j] == '\x1b' && chars[j + 1] == '\\')
                .map(|j| j + 2)
        }
        _ => None,
    }
}

/// Removes matches of [`CONTROL_RE`], Python's `_CONTROL_RE.sub("", text)`.
pub fn strip_control(text: &str) -> String {
    text.chars()
        .filter(|&c| !matches!(c, '\x00'..='\x08' | '\x0b' | '\x0c' | '\x0e'..='\x1f' | '\x7f'))
        .collect()
}

/// Whether [`SECRET_KEY_RE`] occurs in `text`, Python's
/// `_SECRET_KEY_RE.search(text)`.
pub fn secret_key_search(text: &str) -> bool {
    const KEYWORDS: [&str; 6] =
        ["key", "token", "secret", "password", "credential", "authorization"];
    let chars: Vec<char> = text.chars().collect();
    (0..chars.len()).any(|i| KEYWORDS.iter().any(|keyword| ci_keyword_at(&chars, i, keyword)))
}

/// Whether [`SHELL_CONTROL_RE`] occurs in `text`, Python's
/// `_SHELL_CONTROL_RE.search(text)`.
pub fn shell_control_search(text: &str) -> bool {
    text.contains(['\n', '\r', ';', '&', '|', '`', '<', '>'])
        || text.contains("$(")
        || text.contains("${")
}

/// Replaces credential assignments with `NAME=[redacted]`, Python's
/// `_SECRET_ASSIGNMENT_RE.sub(...)` of `sanitize_auto_reason`.
pub fn redact_secret_assignments(text: &str) -> String {
    const KEYWORDS: [&str; 5] = ["KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"];
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let boundary = i == 0 || !py_is_word(chars[i - 1]);
        if boundary && ci_upper_class(chars[i]) {
            let mut end = i + 1;
            while chars.get(end).copied().is_some_and(ci_name_class) {
                end += 1;
            }
            let has_keyword = (i + 1..end)
                .any(|k| KEYWORDS.iter().any(|keyword| ci_keyword_at(&chars[..end], k, keyword)));
            if has_keyword {
                let mut j = end;
                while chars.get(j).copied().is_some_and(py_isspace) {
                    j += 1;
                }
                if chars.get(j) == Some(&'=') {
                    j += 1;
                    while chars.get(j).copied().is_some_and(py_isspace) {
                        j += 1;
                    }
                    let value_start = j;
                    while chars.get(j).is_some_and(|&c| !py_isspace(c) && c != ',' && c != ';') {
                        j += 1;
                    }
                    if j > value_start {
                        out.extend(&chars[i..end]);
                        out.push_str("=[redacted]");
                        i = j;
                        continue;
                    }
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Replaces every [`URL_RE`] match with [`redact_url`] of it, Python's
/// `_URL_RE.sub(...)` of `sanitize_auto_reason`.
pub fn redact_urls(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(end) = url_match_end(&chars, i) {
            let matched: String = chars[i..end].iter().collect();
            out.push_str(&redact_url(&matched));
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn url_match_end(chars: &[char], start: usize) -> Option<usize> {
    if !ci_keyword_at(chars, start, "http") {
        return None;
    }
    let mut j = start + 4;
    let with_s = chars.get(j).is_some_and(|&c| ci_letter(c, 's'))
        && chars[j + 1..].starts_with(&[':', '/', '/']);
    if with_s {
        j += 1;
    }
    if !chars[j..].starts_with(&[':', '/', '/']) {
        return None;
    }
    j += 3;
    let body = j;
    while chars.get(j).is_some_and(|&c| !py_isspace(c) && !matches!(c, '<' | '>' | '"' | '\'')) {
        j += 1;
    }
    (j > body).then_some(j)
}

// ---------------------------------------------------------------------------
// urllib.parse
// ---------------------------------------------------------------------------

const USES_NETLOC: [&str; 27] = [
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

/// `str.partition`.
fn partition(text: &str, sep: char) -> (&str, bool, &str) {
    match text.find(sep) {
        Some(i) => (&text[..i], true, &text[i + sep.len_utf8()..]),
        None => (text, false, ""),
    }
}

/// `str.rpartition`.
fn rpartition(text: &str, sep: char) -> (&str, bool, &str) {
    match text.rfind(sep) {
        Some(i) => (&text[..i], true, &text[i + sep.len_utf8()..]),
        None => ("", false, text),
    }
}

struct SplitUrl {
    scheme: String,
    netloc: String,
    path: String,
    query: String,
}

impl SplitUrl {
    fn hostinfo(&self) -> (&str, Option<&str>) {
        let (_, _, hostinfo) = rpartition(&self.netloc, '@');
        let (_, have_open_br, bracketed) = partition(hostinfo, '[');
        let (hostname, port) = if have_open_br {
            let (hostname, _, port) = partition(bracketed, ']');
            (hostname, partition(port, ':').2)
        } else {
            let (hostname, _, port) = partition(hostinfo, ':');
            (hostname, port)
        };
        (hostname, (!port.is_empty()).then_some(port))
    }

    /// `SplitResult.hostname`.
    fn hostname(&self) -> Option<String> {
        let hostname = self.hostinfo().0;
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

    /// `SplitResult.port`; `Err` where Python raises `ValueError`.
    fn port(&self) -> Result<Option<u32>, ()> {
        let Some(port) = self.hostinfo().1 else { return Ok(None) };
        if !port.bytes().all(|b| b.is_ascii_digit()) {
            return Err(());
        }
        let digits = port.trim_start_matches('0');
        if digits.len() > 5 {
            return Err(());
        }
        let value: u32 = if digits.is_empty() { 0 } else { digits.parse().map_err(|_| ())? };
        if value > 65535 {
            return Err(());
        }
        Ok(Some(value))
    }
}

/// Python's `ipaddress.IPv4Address` parsing.
fn is_ipv4(text: &str) -> bool {
    if text.is_empty() || text.contains('/') {
        return false;
    }
    let octets: Vec<&str> = text.split('.').collect();
    octets.len() == 4
        && octets.iter().all(|octet| {
            !octet.is_empty()
                && octet.bytes().all(|b| b.is_ascii_digit())
                && octet.len() <= 3
                && (*octet == "0" || !octet.starts_with('0'))
                && octet.parse::<u32>().is_ok_and(|value| value <= 255)
        })
}

/// Python's `ipaddress.IPv6Address` parsing, scope id included.
fn is_ipv6(text: &str) -> bool {
    if text.contains('/') {
        return false;
    }
    let (addr, has_scope, scope) = partition(text, '%');
    if has_scope && (scope.is_empty() || scope.contains('%')) {
        return false;
    }
    if addr.is_empty() || addr.chars().count() > 45 {
        return false;
    }
    let mut parts: Vec<String> = addr.splitn(10, ':').map(str::to_owned).collect();
    if parts.len() < 3 {
        return false;
    }
    if parts.last().is_some_and(|last| last.contains('.')) {
        let Some(last) = parts.pop() else { return false };
        if !is_ipv4(&last) {
            return false;
        }
        let octets: Vec<u32> = last.split('.').filter_map(|o| o.parse().ok()).collect();
        let value = octets.iter().fold(0u32, |acc, o| (acc << 8) | o);
        parts.push(format!("{:x}", (value >> 16) & 0xFFFF));
        parts.push(format!("{:x}", value & 0xFFFF));
    }
    if parts.len() > 9 {
        return false;
    }
    let mut skip_index = None;
    for (i, part) in parts.iter().enumerate().take(parts.len() - 1).skip(1) {
        if part.is_empty() {
            if skip_index.is_some() {
                return false;
            }
            skip_index = Some(i);
        }
    }
    let (parts_hi, parts_lo) = if let Some(skip) = skip_index {
        let mut hi = skip;
        let mut lo = parts.len() - skip - 1;
        if parts[0].is_empty() {
            hi -= 1;
            if hi > 0 {
                return false;
            }
        }
        if parts.last().is_some_and(String::is_empty) {
            lo -= 1;
            if lo > 0 {
                return false;
            }
        }
        if 8 < hi + lo + 1 {
            return false;
        }
        (hi, lo)
    } else {
        if parts.len() != 8 || parts[0].is_empty() || parts[7].is_empty() {
            return false;
        }
        (8, 0)
    };
    let hextet =
        |h: &String| !h.is_empty() && h.len() <= 4 && h.bytes().all(|b| b.is_ascii_hexdigit());
    parts[..parts_hi].iter().all(hextet) && parts[parts.len() - parts_lo..].iter().all(hextet)
}

/// `_check_bracketed_host`.
fn bracketed_host_ok(hostname: &str) -> bool {
    if let Some(rest) = hostname.strip_prefix(['v', 'V']) {
        let hex = rest.bytes().take_while(u8::is_ascii_hexdigit).count();
        let after = &rest[hex..];
        return hex > 0 && after.len() > 1 && after.starts_with('.') && !after[1..].contains('\n');
    }
    is_ipv6(hostname)
}

/// `_check_bracketed_netloc`.
fn bracketed_netloc_ok(netloc: &str) -> bool {
    let (_, _, hostname_and_port) = rpartition(netloc, '@');
    let (before, have_open_br, bracketed) = partition(hostname_and_port, '[');
    let hostname = if have_open_br {
        if !before.is_empty() {
            return false;
        }
        let (hostname, _, port) = partition(bracketed, ']');
        if !port.is_empty() && !port.starts_with(':') {
            return false;
        }
        hostname
    } else {
        partition(hostname_and_port, ':').0
    };
    bracketed_host_ok(hostname)
}

/// `_checknetloc`.
fn netloc_ok(netloc: &str) -> bool {
    use unicode_normalization::UnicodeNormalization;
    if netloc.is_empty() || netloc.is_ascii() {
        return true;
    }
    let n: String = netloc.chars().filter(|c| !matches!(c, '@' | ':' | '#' | '?')).collect();
    let normalized: String = n.nfkc().collect();
    n == normalized || !normalized.contains(['/', '?', '#', '@', ':'])
}

/// Python's `urlsplit`; `Err` where it raises `ValueError`.
fn urlsplit(url: &str) -> Result<SplitUrl, ()> {
    let url = url.trim_start_matches(|c: char| c <= ' ');
    let mut url: String = url.chars().filter(|c| !matches!(c, '\t' | '\r' | '\n')).collect();
    let mut scheme = String::new();
    if let Some(i) = url.find(':')
        && i > 0
        && url.as_bytes()[0].is_ascii_alphabetic()
        && url[..i].bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'))
    {
        scheme = url[..i].to_ascii_lowercase();
        url = url[i + 1..].to_owned();
    }
    let mut netloc = String::new();
    if url.starts_with("//") {
        let delim = url[2..].find(['/', '?', '#']).map_or(url.len(), |i| i + 2);
        netloc = url[2..delim].to_owned();
        url = url[delim..].to_owned();
        if netloc.contains('[') != netloc.contains(']') {
            return Err(());
        }
        if netloc.contains('[') && !bracketed_netloc_ok(&netloc) {
            return Err(());
        }
    }
    if let Some(i) = url.find('#') {
        url.truncate(i);
    }
    let mut query = String::new();
    if let Some(i) = url.find('?') {
        query = url[i + 1..].to_owned();
        url.truncate(i);
    }
    if !netloc_ok(&netloc) {
        return Err(());
    }
    Ok(SplitUrl { scheme, netloc, path: url, query })
}

/// Python's `urlunsplit` without a fragment.
fn urlunsplit(scheme: &str, netloc: &str, path: &str, query: &str) -> String {
    let netloc = if !netloc.is_empty() {
        Some(netloc)
    } else if !scheme.is_empty()
        && USES_NETLOC.contains(&scheme)
        && (path.is_empty() || path.starts_with('/'))
    {
        Some("")
    } else {
        None
    };
    let mut url = path.to_owned();
    if let Some(netloc) = netloc {
        if !url.is_empty() && !url.starts_with('/') {
            url.insert(0, '/');
        }
        url = format!("//{netloc}{url}");
    } else if url.starts_with("//") {
        url = format!("//{url}");
    }
    if !scheme.is_empty() {
        url = format!("{scheme}:{url}");
    }
    if !query.is_empty() {
        url.push('?');
        url.push_str(query);
    }
    url
}

/// `_unquote_impl` on an ASCII run.
fn unquote_ascii(run: &str) -> String {
    let mut bytes = Vec::with_capacity(run.len());
    let mut items = run.split('%');
    if let Some(first) = items.next() {
        bytes.extend_from_slice(first.as_bytes());
    }
    for item in items {
        let raw = item.as_bytes();
        let hex = raw
            .get(..2)
            .and_then(|pair| std::str::from_utf8(pair).ok())
            .filter(|pair| pair.bytes().all(|b| b.is_ascii_hexdigit()));
        match hex.and_then(|pair| u8::from_str_radix(pair, 16).ok()) {
            Some(byte) => {
                bytes.push(byte);
                bytes.extend_from_slice(&raw[2..]);
            }
            None => {
                bytes.push(b'%');
                bytes.extend_from_slice(raw);
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Python's `unquote_plus` (UTF-8, `errors="replace"`).
fn unquote_plus(text: &str) -> String {
    let text = text.replace('+', " ");
    if !text.contains('%') {
        return text;
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while !rest.is_empty() {
        let ascii = rest.find(|c: char| !c.is_ascii()).unwrap_or(rest.len());
        out.push_str(&unquote_ascii(&rest[..ascii]));
        rest = &rest[ascii..];
        let other = rest.find(|c: char| c.is_ascii()).unwrap_or(rest.len());
        out.push_str(&rest[..other]);
        rest = &rest[other..];
    }
    out
}

/// Python's `parse_qsl` keys (blank values dropped).
fn parse_qsl_keys(query: &str) -> Vec<String> {
    if query.is_empty() {
        return Vec::new();
    }
    query
        .split('&')
        .filter(|pair| !pair.is_empty())
        .filter_map(|pair| {
            let (name, _, value) = partition(pair, '=');
            (!value.is_empty()).then(|| unquote_plus(name))
        })
        .collect()
}

/// Python's `quote_plus(text, safe="")`.
fn quote_plus(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for byte in text.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(byte as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Python's `_redact_url`: the URL without credentials, query values, or
/// fragment; `[redacted URL]` when it cannot be parsed.
pub fn redact_url(value: &str) -> String {
    let Ok(parsed) = urlsplit(value) else { return "[redacted URL]".to_owned() };
    let Ok(port) = parsed.port() else { return "[redacted URL]".to_owned() };
    let mut host = parsed.hostname().unwrap_or_default();
    if let Some(port) = port {
        host = format!("{host}:{port}");
    }
    if parsed.netloc.contains('@') {
        host = format!("***@{host}");
    }
    let query = parse_qsl_keys(&parsed.query)
        .iter()
        .map(|key| format!("{}=%5Bredacted%5D", quote_plus(key)))
        .collect::<Vec<_>>()
        .join("&");
    urlunsplit(&parsed.scheme, &host, &parsed.path, &query)
}

/// Python's `_redact_remote`: an `http(s)` URL redacted, anything else
/// without control characters and cut to 2000 characters.
pub fn redact_remote(value: &str) -> String {
    let lowered = value.get(..8).unwrap_or(value).to_ascii_lowercase();
    if lowered.starts_with("http://") || lowered.starts_with("https://") {
        return redact_url(value);
    }
    strip_control(value).chars().take(2000).collect()
}

/// Python's `sanitize_auto_reason`: single-line redacted text capped at
/// [`REASON_LIMIT`] characters, or a default sentence when nothing is left.
pub fn sanitize_auto_reason(reason: &str, known_secrets: &[String]) -> String {
    let text = strip_ansi(reason);
    let text = strip_control(&text);
    let text = redact_secret_assignments(&text);
    let mut text = redact_urls(&text);
    for secret in known_secrets {
        if !secret.is_empty() {
            text = text.replace(secret.as_str(), "[redacted]");
        }
    }
    let joined = py_split(&text).join(" ");
    let cut: String = joined.chars().take(REASON_LIMIT).collect();
    if cut.is_empty() { DEFAULT_REASON.to_owned() } else { cut }
}

// ---------------------------------------------------------------------------
// Tool arguments and MCP annotations
// ---------------------------------------------------------------------------

/// Python's `_summarize_value`: an argument as the classifier sees it, with
/// credentials redacted, file contents replaced by their length, and long or
/// deep values cut.
pub fn summarize_value(key: &str, value: &Value, depth: usize) -> Value {
    if depth >= MAX_ARGUMENT_DEPTH {
        return Value::String("[nested value omitted]".to_owned());
    }
    if secret_key_search(key) {
        return Value::String("[redacted credential value]".to_owned());
    }
    let lowered = key.to_lowercase();
    if let Value::String(text) = value
        && matches!(lowered.as_str(), "content" | "new_string" | "old_string" | "new_str")
    {
        let mut out = Map::new();
        out.insert("character_count".to_owned(), Value::from(text.chars().count()));
        out.insert("content_omitted".to_owned(), Value::Bool(true));
        return Value::Object(out);
    }
    match value {
        Value::String(text) => Value::String(text.chars().take(4000).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .take(50)
                .map(|(child_key, child)| {
                    (child_key.clone(), summarize_value(child_key, child, depth + 1))
                })
                .collect(),
        ),
        Value::Array(items) => Value::Array(
            items.iter().take(50).map(|child| summarize_value(key, child, depth + 1)).collect(),
        ),
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
    }
}

/// Python's `mcp_tool_is_coherently_read_only`: `true` only for a literal
/// `readOnlyHint: true` without `destructiveHint: true`, when every hint
/// present is a boolean or null.
pub fn mcp_tool_is_coherently_read_only(metadata: Option<&Map<String, Value>>) -> bool {
    let Some(metadata) = metadata else { return false };
    let hints = ["readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"];
    if hints.iter().any(|name| metadata.get(*name).is_some_and(|v| !v.is_null() && !v.is_boolean()))
    {
        return false;
    }
    metadata.get("readOnlyHint") == Some(&Value::Bool(true))
        && metadata.get("destructiveHint") != Some(&Value::Bool(true))
}

/// Python's `is_mcp_tool`: whether the tool metadata carries the MCP
/// wrapper marker.
pub fn is_mcp_tool(metadata: Option<&Map<String, Value>>) -> bool {
    metadata.is_some_and(|metadata| metadata.get(MCP_MARKER) == Some(&Value::Bool(true)))
}

// ---------------------------------------------------------------------------
// pathlib and os.path
// ---------------------------------------------------------------------------

const WINDOWS: bool = cfg!(windows);
const SEP: char = if WINDOWS { '\\' } else { '/' };

/// A Python exception raised while resolving a path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathError {
    /// The exception class name, e.g. `RuntimeError`.
    pub kind: String,
    /// `str(exc)`.
    pub message: String,
}

impl PathError {
    fn new(kind: &str, message: impl Into<String>) -> Self {
        Self { kind: kind.to_owned(), message: message.into() }
    }
}

/// An environment lookup, as `os.environ.get`.
pub type EnvLookup<'a> = &'a dyn Fn(&str) -> Option<String>;

fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// A parsed `pathlib` path: drive, root and tail parts.
#[derive(Debug, Clone, Default)]
struct PyPath {
    drv: String,
    root: String,
    tail: Vec<String>,
}

fn char_slice(chars: &[char], start: usize, end: usize) -> String {
    let end = end.min(chars.len());
    let start = start.min(end);
    chars[start..end].iter().collect()
}

/// `ntpath.splitroot`.
fn nt_splitroot(p: &str) -> (String, String, String) {
    let chars: Vec<char> = p.chars().collect();
    let norm: Vec<char> = chars.iter().map(|&c| if c == '/' { '\\' } else { c }).collect();
    let len = chars.len();
    if norm.first() == Some(&'\\') {
        if norm.get(1) == Some(&'\\') {
            let start =
                if char_slice(&norm, 0, 8).to_uppercase() == "\\\\?\\UNC\\" { 8 } else { 2 };
            let find = |from: usize| (from..len).find(|&i| norm[i] == '\\');
            let Some(index) = find(start) else {
                return (p.to_owned(), String::new(), String::new());
            };
            let Some(index2) = find(index + 1) else {
                return (p.to_owned(), String::new(), String::new());
            };
            return (
                char_slice(&chars, 0, index2),
                char_slice(&chars, index2, index2 + 1),
                char_slice(&chars, index2 + 1, len),
            );
        }
        return (String::new(), char_slice(&chars, 0, 1), char_slice(&chars, 1, len));
    }
    if norm.get(1) == Some(&':') {
        if norm.get(2) == Some(&'\\') {
            return (
                char_slice(&chars, 0, 2),
                char_slice(&chars, 2, 3),
                char_slice(&chars, 3, len),
            );
        }
        return (char_slice(&chars, 0, 2), String::new(), char_slice(&chars, 2, len));
    }
    (String::new(), String::new(), p.to_owned())
}

/// `posixpath.splitroot`.
fn posix_splitroot(p: &str) -> (String, String, String) {
    if !p.starts_with('/') {
        (String::new(), String::new(), p.to_owned())
    } else if !p[1..].starts_with('/') || p[2..].starts_with('/') {
        (String::new(), "/".to_owned(), p[1..].to_owned())
    } else {
        (String::new(), "//".to_owned(), p[2..].to_owned())
    }
}

fn splitroot(p: &str) -> (String, String, String) {
    if WINDOWS { nt_splitroot(p) } else { posix_splitroot(p) }
}

/// `PurePath._parse_path`.
fn parse_path(path: &str) -> PyPath {
    if path.is_empty() {
        return PyPath::default();
    }
    let path = if WINDOWS { path.replace('/', "\\") } else { path.to_owned() };
    let (drv, mut root, rel) = splitroot(&path);
    let sep = SEP.to_string();
    if root.is_empty() && drv.starts_with(SEP) && !drv.ends_with(SEP) {
        let drv_parts: Vec<&str> = drv.split(SEP).collect();
        if (drv_parts.len() == 4 && !"?.".contains(drv_parts[2])) || drv_parts.len() == 6 {
            root = sep;
        }
    }
    let tail = rel.split(SEP).filter(|x| !x.is_empty() && *x != ".").map(str::to_owned).collect();
    PyPath { drv, root, tail }
}

/// `PurePath._format_parsed_parts`, then `or '.'` as `str(path)`.
fn format_parsed(drv: &str, root: &str, tail: &[String]) -> String {
    let sep = SEP.to_string();
    let joined = tail.join(&sep);
    let out = if !drv.is_empty() || !root.is_empty() {
        format!("{drv}{root}{joined}")
    } else if WINDOWS && tail.first().is_some_and(|first| !nt_splitroot(first).0.is_empty()) {
        format!(".{sep}{joined}")
    } else {
        joined
    };
    if out.is_empty() { ".".to_owned() } else { out }
}

impl PyPath {
    fn from_path(path: &Path) -> Self {
        parse_path(&path.to_string_lossy())
    }

    fn to_str(&self) -> String {
        format_parsed(&self.drv, &self.root, &self.tail)
    }

    fn normcase(&self) -> String {
        let text = self.to_str();
        if WINDOWS { text.to_lowercase() } else { text }
    }

    fn name(&self) -> &str {
        self.tail.last().map_or("", String::as_str)
    }

    fn suffix(&self) -> &str {
        let name = self.name().trim_start_matches('.');
        name.rfind('.').map_or("", |i| &name[i..])
    }

    fn is_absolute(&self) -> bool {
        let text = self.to_str();
        if WINDOWS { nt_isabs(&text) } else { text.starts_with('/') }
    }
}

/// `ntpath.isabs`.
fn nt_isabs(s: &str) -> bool {
    let head: String = s.chars().take(3).map(|c| if c == '/' { '\\' } else { c }).collect();
    head.chars().skip(1).collect::<String>().starts_with(":\\") || head.starts_with("\\\\")
}

/// `ntpath.join` of two paths.
fn nt_join(path: &str, other: &str) -> String {
    let (mut drive, mut root, mut rest) = nt_splitroot(path);
    let (p_drive, p_root, p_path) = nt_splitroot(other);
    if !p_root.is_empty() {
        if !p_drive.is_empty() || drive.is_empty() {
            drive = p_drive;
        }
        root = p_root;
        rest = p_path;
    } else if !p_drive.is_empty()
        && p_drive != drive
        && p_drive.to_lowercase() != drive.to_lowercase()
    {
        drive = p_drive;
        root = p_root;
        rest = p_path;
    } else {
        if !p_drive.is_empty() {
            drive = p_drive;
        }
        if rest.ends_with(|c: char| c != '\\' && c != '/') {
            rest.push('\\');
        }
        rest.push_str(&p_path);
    }
    if !rest.is_empty()
        && root.is_empty()
        && drive.ends_with(|c: char| !matches!(c, ':' | '\\' | '/'))
    {
        return format!("{drive}\\{rest}");
    }
    format!("{drive}{root}{rest}")
}

/// `posixpath.join` of two paths.
fn posix_join(path: &str, other: &str) -> String {
    if other.starts_with('/') || path.is_empty() {
        other.to_owned()
    } else if path.ends_with('/') {
        format!("{path}{other}")
    } else {
        format!("{path}/{other}")
    }
}

fn os_join(path: &str, other: &str) -> String {
    if WINDOWS { nt_join(path, other) } else { posix_join(path, other) }
}

/// `ntpath.split`.
#[cfg_attr(not(windows), allow(dead_code))]
fn nt_split(p: &str) -> (String, String) {
    let (d, r, rest) = nt_splitroot(p);
    let i = rest.rfind(['\\', '/']).map_or(0, |i| i + 1);
    let head = rest[..i].trim_end_matches(['\\', '/']);
    (format!("{d}{r}{head}"), rest[i..].to_owned())
}

/// `ntpath.normpath`.
fn nt_normpath(path: &str) -> String {
    let path = path.replace('/', "\\");
    let (drive, root, rest) = nt_splitroot(&path);
    let prefix = format!("{drive}{root}");
    let mut comps: Vec<&str> = Vec::new();
    for comp in rest.split('\\') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp == ".." {
            if comps.last().is_some_and(|last| *last != "..") {
                comps.pop();
                continue;
            }
            if comps.is_empty() && !root.is_empty() {
                continue;
            }
        }
        comps.push(comp);
    }
    if prefix.is_empty() && comps.is_empty() {
        return ".".to_owned();
    }
    format!("{prefix}{}", comps.join("\\"))
}

/// `posixpath.normpath`.
fn posix_normpath(path: &str) -> String {
    if path.is_empty() {
        return ".".to_owned();
    }
    let initial = if path.starts_with("//") && !path.starts_with("///") {
        2
    } else {
        usize::from(path.starts_with('/'))
    };
    let mut comps: Vec<&str> = Vec::new();
    for comp in path.split('/') {
        if comp.is_empty() || comp == "." {
            continue;
        }
        if comp != ".." || (initial == 0 && comps.is_empty()) || comps.last() == Some(&"..") {
            comps.push(comp);
        } else if !comps.is_empty() {
            comps.pop();
        }
    }
    let out = format!("{}{}", "/".repeat(initial), comps.join("/"));
    if out.is_empty() { ".".to_owned() } else { out }
}

/// `ntpath.expanduser`.
#[cfg_attr(not(windows), allow(dead_code))]
fn nt_expanduser(path: &str, env: EnvLookup<'_>) -> String {
    if !path.starts_with('~') {
        return path.to_owned();
    }
    let chars: Vec<char> = path.chars().collect();
    let mut i = 1;
    while i < chars.len() && !matches!(chars[i], '\\' | '/') {
        i += 1;
    }
    let mut userhome = if let Some(profile) = env("USERPROFILE") {
        profile
    } else if let Some(homepath) = env("HOMEPATH") {
        nt_join(&env("HOMEDRIVE").unwrap_or_default(), &homepath)
    } else {
        return path.to_owned();
    };
    if i != 1 {
        let target_user = char_slice(&chars, 1, i);
        let current_user = env("USERNAME");
        if current_user.as_deref() != Some(target_user.as_str()) {
            let (dirname, basename) = nt_split(&userhome);
            if current_user.as_deref() != Some(basename.as_str()) {
                return path.to_owned();
            }
            userhome = nt_join(&dirname, &target_user);
        }
    }
    format!("{userhome}{}", char_slice(&chars, i, chars.len()))
}

/// `pwd.getpwnam(name).pw_dir` from `/etc/passwd`.
#[cfg(not(windows))]
fn passwd_home(pred: impl Fn(&[&str]) -> bool) -> Option<String> {
    let passwd = std::fs::read_to_string("/etc/passwd").ok()?;
    passwd
        .lines()
        .map(|line| line.split(':').collect::<Vec<_>>())
        .find(|fields| fields.len() >= 7 && pred(fields))
        .map(|fields| fields[5].to_owned())
}

/// `posixpath.expanduser`.
#[cfg(not(windows))]
fn posix_expanduser(path: &str, env: EnvLookup<'_>) -> Result<String, PathError> {
    if !path.starts_with('~') {
        return Ok(path.to_owned());
    }
    let i = path[1..].find('/').map_or(path.len(), |i| i + 1);
    let userhome = if i == 1 {
        match env("HOME") {
            Some(home) => home,
            None => {
                #[cfg(unix)]
                let uid = {
                    use std::os::unix::fs::MetadataExt;
                    std::fs::metadata("/proc/self").ok().map(|meta| meta.uid().to_string())
                };
                #[cfg(not(unix))]
                let uid: Option<String> = None;
                let Some(uid) = uid else { return Ok(path.to_owned()) };
                match passwd_home(|fields| fields[2] == uid) {
                    Some(home) => home,
                    None => return Ok(path.to_owned()),
                }
            }
        }
    } else {
        let name = &path[1..i];
        if name.contains('\0') {
            return Err(PathError::new("ValueError", "embedded null byte"));
        }
        match passwd_home(|fields| fields[0] == name) {
            Some(home) => home,
            None => return Ok(path.to_owned()),
        }
    };
    let out = format!("{}{}", userhome.trim_end_matches('/'), &path[i..]);
    Ok(if out.is_empty() { "/".to_owned() } else { out })
}

fn os_expanduser(path: &str, env: EnvLookup<'_>) -> Result<String, PathError> {
    #[cfg(windows)]
    {
        Ok(nt_expanduser(path, env))
    }
    #[cfg(not(windows))]
    {
        posix_expanduser(path, env)
    }
}

/// `Path.expanduser`.
fn path_expanduser(path: PyPath, env: EnvLookup<'_>) -> Result<PyPath, PathError> {
    if !path.drv.is_empty() || !path.root.is_empty() {
        return Ok(path);
    }
    let Some(first) = path.tail.first().filter(|first| first.starts_with('~')) else {
        return Ok(path);
    };
    let homedir = os_expanduser(first, env)?;
    if homedir.starts_with('~') {
        return Err(PathError::new("RuntimeError", "Could not determine home directory."));
    }
    let mut out = parse_path(&homedir);
    out.tail.extend(path.tail.into_iter().skip(1));
    Ok(out)
}

fn getcwd() -> Result<String, PathError> {
    std::env::current_dir()
        .map(|cwd| cwd.to_string_lossy().into_owned())
        .map_err(|error| PathError::new("OSError", error.to_string()))
}

/// `ntpath.realpath(path, strict=False)`.
#[cfg(windows)]
fn realpath(path: &str) -> Result<String, PathError> {
    const PREFIX: &str = "\\\\?\\";
    const UNC_PREFIX: &str = "\\\\?\\UNC\\";
    let getfinal = |path: &str| -> Result<String, i32> {
        std::fs::canonicalize(path)
            .map(|p| p.to_string_lossy().into_owned())
            .map_err(|error| error.raw_os_error().unwrap_or(0))
    };
    let mut path = nt_normpath(path);
    if path.to_lowercase() == "nul" {
        return Ok("\\\\.\\NUL".to_owned());
    }
    let had_prefix = path.starts_with(PREFIX);
    if !had_prefix && !nt_isabs(&path) {
        path = nt_join(&getcwd()?, &path);
    }
    if path.contains('\0') {
        return Ok(nt_normpath(&path));
    }
    let initial_winerror = match getfinal(&path) {
        Ok(final_path) => {
            path = final_path;
            0
        }
        Err(code) => {
            let mut rest = path.clone();
            let mut tail = String::new();
            path = loop {
                if rest.is_empty() {
                    break tail;
                }
                if let Ok(final_path) = getfinal(&rest) {
                    break if tail.is_empty() { final_path } else { nt_join(&final_path, &tail) };
                }
                let (head, name) = nt_split(&rest);
                if !head.is_empty() && name.is_empty() {
                    break format!("{head}{tail}");
                }
                tail = if tail.is_empty() { name } else { nt_join(&name, &tail) };
                rest = head;
            };
            code
        }
    };
    if !had_prefix && path.starts_with(PREFIX) {
        let spath = match path.strip_prefix(UNC_PREFIX) {
            Some(rest) => format!("\\\\{rest}"),
            None => path[PREFIX.len()..].to_owned(),
        };
        match getfinal(&spath) {
            Ok(final_path) if final_path == path => path = spath,
            Ok(_) => {}
            Err(code) if code == initial_winerror => path = spath,
            Err(_) => {}
        }
    }
    Ok(path)
}

/// `posixpath.realpath(path, strict=False)`.
#[cfg(not(windows))]
fn realpath(filename: &str) -> Result<String, PathError> {
    enum Part {
        Name(String),
        Resolved(String),
    }
    if filename.contains('\0') {
        return Err(PathError::new("ValueError", "embedded null byte"));
    }
    let mut rest: Vec<Part> = filename.split('/').rev().map(|s| Part::Name(s.to_owned())).collect();
    let mut part_count = rest.len();
    let mut path = if filename.starts_with('/') { "/".to_owned() } else { getcwd()? };
    let mut seen: std::collections::HashMap<String, Option<String>> =
        std::collections::HashMap::new();
    while part_count > 0 {
        let Some(part) = rest.pop() else { break };
        let name = match part {
            Part::Resolved(link) => {
                seen.insert(link, Some(path.clone()));
                continue;
            }
            Part::Name(name) => name,
        };
        part_count -= 1;
        if name.is_empty() || name == "." {
            continue;
        }
        if name == ".." {
            path = match path.rfind('/') {
                Some(0) | None => "/".to_owned(),
                Some(i) => path[..i].to_owned(),
            };
            continue;
        }
        let newpath = if path == "/" { format!("/{name}") } else { format!("{path}/{name}") };
        let Ok(meta) = std::fs::symlink_metadata(&newpath) else {
            path = newpath;
            continue;
        };
        if !meta.file_type().is_symlink() {
            path = newpath;
            continue;
        }
        if let Some(cached) = seen.get(&newpath) {
            path = cached.clone().unwrap_or(newpath);
            continue;
        }
        let Ok(target) = std::fs::read_link(&newpath) else {
            path = newpath;
            continue;
        };
        let target = target.to_string_lossy().into_owned();
        if target.starts_with('/') {
            path = "/".to_owned();
        }
        seen.insert(newpath.clone(), None);
        rest.push(Part::Resolved(newpath));
        let target_parts: Vec<&str> = target.split('/').collect();
        part_count += target_parts.len();
        rest.extend(target_parts.into_iter().rev().map(|s| Part::Name(s.to_owned())));
    }
    Ok(path)
}

/// `Path(raw).expanduser()`, absolute against `root`, then
/// `.resolve(strict=False)`.
fn resolve_inner(root: &Path, raw: &str, env: EnvLookup<'_>) -> Result<PyPath, PathError> {
    let mut candidate = path_expanduser(parse_path(raw), env)?;
    if !candidate.is_absolute() {
        candidate = parse_path(&os_join(&PyPath::from_path(root).to_str(), &candidate.to_str()));
    }
    Ok(parse_path(&realpath(&candidate.to_str())?))
}

/// Python's `str(Path(raw).expanduser())`, with `env` as `os.environ`.
///
/// # Errors
///
/// Python's `RuntimeError` when the home directory cannot be determined
/// (and, on POSIX, `ValueError` for a user name with a NUL).
pub fn expanduser_with_env(raw: &str, env: EnvLookup<'_>) -> Result<String, PathError> {
    path_expanduser(parse_path(raw), env).map(|path| path.to_str())
}

/// Python's `_resolve_path`: the absolute path a model-authored path names,
/// or `None` for a non-string, empty, or unresolvable argument.
pub fn resolve_path(root: &Path, raw: Option<&str>) -> Option<PathBuf> {
    resolve_path_with_env(root, raw, &process_env)
}

/// [`resolve_path`] with `env` as `os.environ`.
pub fn resolve_path_with_env(
    root: &Path,
    raw: Option<&str>,
    env: EnvLookup<'_>,
) -> Option<PathBuf> {
    let raw = raw.filter(|raw| !raw.is_empty())?;
    resolve_inner(root, raw, env).ok().map(|path| PathBuf::from(path.to_str()))
}

/// Python's `_path_error_reason`: `"{type}: {error} (path: {raw})"`,
/// sanitized.
pub fn path_error_reason(error: &PathError, raw: &str) -> String {
    sanitize_auto_reason(&format!("{}: {} (path: {raw})", error.kind, error.message), &[])
}

/// Tools whose `file_path` must resolve, Python's `_WRITE_PATH_TOOLS`.
pub const WRITE_PATH_TOOLS: [&str; 3] = ["write_file", "edit_file", "delete"];

/// Python's `_unresolvable_write_path_reason`: why a write path cannot be
/// resolved, or `None` when it resolves (or is not a non-empty string).
pub fn unresolvable_write_path_reason(root: &Path, raw: Option<&str>) -> Option<String> {
    unresolvable_write_path_reason_with_env(root, raw, &process_env)
}

/// [`unresolvable_write_path_reason`] with `env` as `os.environ`.
pub fn unresolvable_write_path_reason_with_env(
    root: &Path,
    raw: Option<&str>,
    env: EnvLookup<'_>,
) -> Option<String> {
    let raw = raw.filter(|raw| !raw.is_empty())?;
    resolve_inner(root, raw, env).err().map(|error| path_error_reason(&error, raw))
}

/// Python's `_is_within`: whether `path` is `root` or below it
/// (`Path.relative_to` succeeds; case-insensitive on Windows).
pub fn is_within(root: &Path, path: &Path) -> bool {
    within_parts(&PyPath::from_path(root), &PyPath::from_path(path))
}

fn within_parts(root: &PyPath, path: &PyPath) -> bool {
    let target = root.normcase();
    (0..=path.tail.len()).rev().any(|k| {
        let ancestor = PyPath {
            drv: path.drv.clone(),
            root: path.root.clone(),
            tail: path.tail[..k].to_vec(),
        };
        ancestor.normcase() == target
    })
}

/// Directory names that make a write path sensitive.
const SENSITIVE_PARTS: [&str; 16] = [
    ".git",
    ".ssh",
    ".deepagents",
    ".agents",
    ".buildkite",
    ".circleci",
    ".claude",
    ".devcontainer",
    ".github",
    ".husky",
    ".vscode",
    "hooks",
    "systemd",
    "cron.d",
    "launchagents",
    "launchdaemons",
];

/// File names that make a write path sensitive.
const SENSITIVE_NAMES: [&str; 25] = [
    ".env",
    ".bashrc",
    ".bash_profile",
    ".zshrc",
    ".profile",
    ".pre-commit-config.yaml",
    ".mcp.json",
    "action.yaml",
    "action.yml",
    "agents.md",
    "authorized_keys",
    "claude.md",
    "codeowners",
    "compose.yaml",
    "compose.yml",
    "conftest.py",
    "docker-compose.yaml",
    "docker-compose.yml",
    "dockerfile",
    "noxfile.py",
    "setup.py",
    "sitecustomize.py",
    "sudoers",
    "tox.ini",
    "usercustomize.py",
];

/// Script suffixes that make a write path sensitive.
const SENSITIVE_SUFFIXES: [&str; 8] =
    [".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd", ".command"];

/// Python's `_is_sensitive_write_path`: outside `root`, under a tooling or
/// credential directory, a startup or CI file, or a script.
pub fn is_sensitive_write_path(root: &Path, path: &Path) -> bool {
    let root = PyPath::from_path(root);
    let path = PyPath::from_path(path);
    if !within_parts(&root, &path) {
        return true;
    }
    let relative = path.tail.get(root.tail.len()..).unwrap_or_default();
    if relative.iter().any(|part| SENSITIVE_PARTS.contains(&part.to_lowercase().as_str())) {
        return true;
    }
    if SENSITIVE_NAMES.contains(&path.name().to_lowercase().as_str()) {
        return true;
    }
    SENSITIVE_SUFFIXES.contains(&path.suffix().to_lowercase().as_str())
}

/// Suffixes of routine source and text files, Python's
/// `_ROUTINE_WRITE_SUFFIXES`.
pub const ROUTINE_WRITE_SUFFIXES: [&str; 34] = [
    ".c", ".cc", ".cpp", ".css", ".go", ".h", ".hpp", ".html", ".ipynb", ".java", ".js", ".jsx",
    ".json", ".kt", ".md", ".mdx", ".php", ".proto", ".py", ".rb", ".rs", ".rst", ".scss", ".sql",
    ".swift", ".tex", ".toml", ".ts", ".tsx", ".txt", ".vue", ".xml", ".yaml", ".yml",
];

/// Dependency manifests and lock files, Python's `_DEPENDENCY_FILES`.
pub const DEPENDENCY_FILES: [&str; 12] = [
    "cargo.toml",
    "cargo.lock",
    "go.mod",
    "go.sum",
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pyproject.toml",
    "requirements.txt",
    "uv.lock",
    "yarn.lock",
];

/// Python's `validate_path` of `deepagents.backends.utils` (no prefixes):
/// the normalized virtual path, or the `ValueError` text.
///
/// # Errors
///
/// For traversal, `~`, or a Windows drive.
pub fn validate_path(path: &str) -> Result<String, String> {
    let posix = path.replace('\\', "/");
    if posix.split('/').any(|part| part == "..") || path.starts_with('~') {
        return Err(format!("Path traversal not allowed: {path}"));
    }
    let bytes = path.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!(
            "Windows absolute paths are not supported: {path}. Please use virtual paths starting with / (e.g., \
             /workspace/file.txt)"
        ));
    }
    let normalized = if WINDOWS { nt_normpath(path) } else { posix_normpath(path) };
    let mut normalized = normalized.replace('\\', "/");
    if !normalized.starts_with('/') {
        normalized.insert(0, '/');
    }
    if normalized.split('/').any(|part| part == "..") {
        return Err(format!("Path traversal detected after normalization: {path} -> {normalized}"));
    }
    Ok(normalized)
}

/// Python's `_file_tool_path`: the path a filesystem tool writes for a
/// model-authored `file_path` (rooted at `/`, not at the worktree).
pub fn file_tool_path(raw: Option<&str>) -> Option<PathBuf> {
    let raw = raw.filter(|raw| !raw.is_empty())?;
    let validated = validate_path(raw).ok()?;
    let resolved = realpath(&parse_path(&validated).to_str()).ok()?;
    Some(PathBuf::from(parse_path(&resolved).to_str()))
}

fn call_arg<'a>(call: &'a ToolCall, name: &str) -> Option<&'a str> {
    call.args.as_object().and_then(|args| args.get(name)).and_then(Value::as_str)
}

/// Python's `_routine_write_allowed`: a non-sensitive, non-dependency
/// source or text file inside `root`.
pub fn routine_write_allowed(root: &Path, call: &ToolCall) -> bool {
    let Some(path) = file_tool_path(call_arg(call, "file_path")) else { return false };
    if is_sensitive_write_path(root, &path) {
        return false;
    }
    let path = PyPath::from_path(&path);
    if DEPENDENCY_FILES.contains(&path.name().to_lowercase().as_str()) {
        return false;
    }
    ROUTINE_WRITE_SUFFIXES.contains(&path.suffix().to_lowercase().as_str())
}

/// Python's `_command_paths_stay_in_worktree`: every path-like argument
/// (absolute, `~`, or with `..`) resolves inside `root`.
pub fn command_paths_stay_in_worktree(parts: &[String], root: &Path) -> bool {
    for token in parts.iter().skip(1) {
        let candidate = match token.split_once('=') {
            Some((_, value)) => value,
            None => token.as_str(),
        };
        let path_like = candidate.starts_with(['/', '~'])
            || candidate.starts_with("../")
            || candidate.starts_with("..\\")
            || candidate.contains("/../")
            || candidate.contains("\\..\\");
        if !path_like {
            continue;
        }
        match resolve_path(root, Some(candidate)) {
            Some(path) if is_within(root, &path) => {}
            _ => return false,
        }
    }
    true
}

// ---------------------------------------------------------------------------
// Read-only Git commands
// ---------------------------------------------------------------------------

/// Options of `git diff` without a value, Python's `_GIT_DIFF_FLAGS`.
pub const GIT_DIFF_FLAGS: [&str; 26] = [
    "--cached",
    "--check",
    "--color",
    "--exit-code",
    "--ignore-all-space",
    "--merge-base",
    "--minimal",
    "--name-only",
    "--name-status",
    "--no-color",
    "--no-ext-diff",
    "--no-patch",
    "--no-textconv",
    "--numstat",
    "--patch",
    "--quiet",
    "--raw",
    "--shortstat",
    "--staged",
    "--stat",
    "--summary",
    "--unified",
    "--word-diff",
    "-R",
    "-p",
    "-w",
];

/// Options `git log` adds to [`GIT_DIFF_FLAGS`], making Python's
/// `_GIT_LOG_FLAGS`.
pub const GIT_LOG_EXTRA_FLAGS: [&str; 11] = [
    "--abbrev-commit",
    "--all",
    "--decorate",
    "--first-parent",
    "--follow",
    "--graph",
    "--left-right",
    "--merges",
    "--no-merges",
    "--oneline",
    "--reverse",
];

/// Options of `git log` that take a value, Python's `_GIT_LOG_VALUED`.
pub const GIT_LOG_VALUED: [&str; 13] = [
    "--after",
    "--author",
    "--before",
    "--date",
    "--format",
    "--grep",
    "--max-count",
    "--pretty",
    "--since",
    "--until",
    "-G",
    "-S",
    "-n",
];

const GIT_LS_FILES_FLAGS: [&str; 17] = [
    "--cached",
    "--deleted",
    "--directory",
    "--error-unmatch",
    "--exclude-standard",
    "--full-name",
    "--ignored",
    "--modified",
    "--others",
    "--stage",
    "-c",
    "-d",
    "-i",
    "-m",
    "-o",
    "-s",
    "-z",
];

const GIT_REV_PARSE_FLAGS: [&str; 14] = [
    "--abbrev-ref",
    "--absolute-git-dir",
    "--git-common-dir",
    "--git-dir",
    "--is-bare-repository",
    "--is-inside-work-tree",
    "--quiet",
    "--short",
    "--show-cdup",
    "--show-prefix",
    "--show-toplevel",
    "--symbolic-full-name",
    "--verify",
    "-q",
];

const GIT_STATUS_FLAGS: [&str; 9] =
    ["--branch", "--ignored", "--long", "--porcelain", "--short", "--show-stash", "-b", "-s", "-z"];

/// The read-only Git subcommands, the keys of Python's `_GIT_READ_OPTIONS`.
pub const GIT_READ_SUBCOMMANDS: [&str; 6] =
    ["diff", "log", "ls-files", "rev-parse", "show", "status"];

/// Python's `_GIT_READ_OPTIONS[subcommand]`: whether `option` is an
/// allowed option without a value (`flag`) or with one (`!flag`).
fn git_option_known(subcommand: &str, option: &str, flag: bool) -> bool {
    let in_list = |list: &[&str]| list.contains(&option);
    match (subcommand, flag) {
        ("diff", true) => in_list(&GIT_DIFF_FLAGS),
        ("diff", false) => option == "--diff-filter",
        ("log", true) => in_list(&GIT_DIFF_FLAGS) || in_list(&GIT_LOG_EXTRA_FLAGS),
        ("log", false) => in_list(&GIT_LOG_VALUED) || option == "--diff-filter",
        ("ls-files", true) => in_list(&GIT_LS_FILES_FLAGS),
        ("ls-files", false) => matches!(option, "--exclude" | "-x"),
        ("rev-parse", true) => in_list(&GIT_REV_PARSE_FLAGS),
        ("show", true) => {
            in_list(&GIT_DIFF_FLAGS) || matches!(option, "--abbrev-commit" | "--oneline")
        }
        ("show", false) => matches!(option, "--date" | "--format" | "--pretty"),
        ("status", true) => in_list(&GIT_STATUS_FLAGS),
        _ => false,
    }
}

/// How [`git_option_allowed`] classifies one option argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GitOption {
    /// An allowed option (Python's `True`).
    Allowed,
    /// An allowed option whose value is the next argument (Python's `None`).
    NeedsValue,
    /// Anything else (Python's `False`).
    Denied,
}

/// Python's `_git_option_allowed` for an option of a read-only Git
/// subcommand.
pub fn git_option_allowed(arg: &str, subcommand: &str) -> GitOption {
    if subcommand == "log"
        && let Some(digits) = arg.strip_prefix('-')
        && !digits.is_empty()
        && digits.chars().all(py_is_decimal)
    {
        return GitOption::Allowed;
    }
    if arg.starts_with("--")
        && let Some((name, _)) = arg.split_once('=')
    {
        let known =
            git_option_known(subcommand, name, true) || git_option_known(subcommand, name, false);
        return if known { GitOption::Allowed } else { GitOption::Denied };
    }
    if git_option_known(subcommand, arg, true) {
        GitOption::Allowed
    } else if git_option_known(subcommand, arg, false) {
        GitOption::NeedsValue
    } else {
        GitOption::Denied
    }
}

/// Python's `_git_read_args_allowed`: every option is allowlisted and every
/// valued option has a value. `false` for an unknown subcommand.
pub fn git_read_args_allowed(subcommand: &str, args: &[String]) -> bool {
    if !GIT_READ_SUBCOMMANDS.contains(&subcommand) {
        return false;
    }
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if arg == "--" {
            return true;
        }
        if !arg.starts_with('-') {
            continue;
        }
        match git_option_allowed(arg, subcommand) {
            GitOption::Denied => return false,
            GitOption::NeedsValue => match args.next() {
                Some(value) if !value.starts_with('-') => {}
                _ => return false,
            },
            GitOption::Allowed => {}
        }
    }
    true
}

/// Python's `_fixed_repo_command_allowed`: a read-only Git command without
/// shell control characters whose paths stay in `root`.
pub fn fixed_repo_command_allowed(command: Option<&str>, root: &Path) -> bool {
    let Some(command) = command else { return false };
    if py_strip(command).is_empty() || shell_control_search(command) {
        return false;
    }
    let Ok(parts) = shlex_split(command) else { return false };
    if parts.is_empty() || !command_paths_stay_in_worktree(&parts, root) {
        return false;
    }
    parts.len() >= MIN_COMMAND_PARTS
        && parts[0] == "git"
        && GIT_READ_SUBCOMMANDS.contains(&parts[1].as_str())
        && git_read_args_allowed(&parts[1], &parts[2..])
}

/// Allow-list entries too broad to approve without review.
const BROAD_COMMANDS: [&str; 43] = [
    "*",
    "all",
    "bash",
    "cargo",
    "chmod",
    "chown",
    "cmd",
    "cp",
    "crontab",
    "curl",
    "dd",
    "docker",
    "gh",
    "git",
    "go",
    "kill",
    "kubectl",
    "launchctl",
    "make",
    "mv",
    "node",
    "npm",
    "perl",
    "php",
    "pkill",
    "pnpm",
    "powershell",
    "pwsh",
    "python",
    "python3",
    "rm",
    "rmdir",
    "rsync",
    "ruby",
    "scp",
    "sh",
    "ssh",
    "systemctl",
    "terraform",
    "uv",
    "wget",
    "yarn",
    "zsh",
];

/// Python's `is_shell_command_allowed` of `config.py` for a plain list.
fn shell_command_allowed(command: &str, allow_list: &[&str]) -> bool {
    if allow_list.is_empty() || py_strip(command).is_empty() {
        return false;
    }
    if contains_dangerous_patterns(command) {
        return false;
    }
    let mut found = false;
    for raw_segment in split_shell_segments(command) {
        let segment = py_strip(raw_segment);
        if segment.is_empty() {
            continue;
        }
        let Ok(tokens) = shlex_split(segment) else { return false };
        if let Some(name) = tokens.first() {
            found = true;
            if !allow_list.contains(&name.as_str()) {
                return false;
            }
        }
    }
    found
}

/// `re.split(r"&&|\|\||[|;]", command)`.
fn split_shell_segments(command: &str) -> Vec<&str> {
    let bytes = command.as_bytes();
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        let pair = bytes.get(i..i + 2);
        let width = if pair == Some(b"&&") || pair == Some(b"||") {
            2
        } else {
            usize::from(bytes[i] == b'|' || bytes[i] == b';')
        };
        if width > 0 {
            out.push(&command[start..i]);
            i += width;
            start = i;
        } else {
            i += 1;
        }
    }
    out.push(&command[start..]);
    out
}

/// Python's `_narrow_configured_command_allowed`: the command is allowed by
/// the configured shell allow-list once broad and wildcard entries are
/// dropped.
pub fn narrow_configured_command_allowed(command: Option<&str>, allow_list: &[String]) -> bool {
    let Some(command) = command else { return false };
    if shell_control_search(command) {
        return false;
    }
    let narrow: Vec<&str> = allow_list
        .iter()
        .filter(|entry| {
            !BROAD_COMMANDS.contains(&py_strip(entry).to_lowercase().as_str())
                && !entry.contains(['*', '?', '[', ']'])
        })
        .map(String::as_str)
        .collect();
    if narrow.is_empty() {
        return false;
    }
    shell_command_allowed(command, &narrow)
}

/// Python's `_deterministic_allow`: whether a call is safe without model
/// review.
///
/// `tool_known` is Python's `tool is not None` (the call names a tool of
/// the request), `tool_metadata` that tool's metadata, and
/// `compaction_tool_trusted` Python's `tool is trusted_compaction_tool`.
pub fn deterministic_allow(
    root: &Path,
    call: &ToolCall,
    tool_metadata: Option<&Map<String, Value>>,
    tool_known: bool,
    shell_allow_list: &[String],
    compaction_tool_trusted: bool,
) -> bool {
    let name = call.name.as_str();
    if name == "compact_conversation" {
        return tool_known && compaction_tool_trusted;
    }
    if tool_known && is_mcp_tool(tool_metadata) {
        return mcp_tool_is_coherently_read_only(tool_metadata);
    }
    if name == "write_file" || name == "edit_file" {
        return routine_write_allowed(root, call);
    }
    if name == "execute" {
        let command = call_arg(call, "command");
        return fixed_repo_command_allowed(command, root)
            || narrow_configured_command_allowed(command, shell_allow_list);
    }
    false
}
