//! The parts of Python's `urllib.parse` the marketplace code uses, and its
//! credential redaction (`_redact_url_credentials`, `redact_urls_in_text`).

use std::sync::LazyLock;

/// Python's `urlparse` result.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedUrl {
    /// Lowercased scheme.
    pub scheme: String,
    /// `user:pass@host:port`.
    pub netloc: String,
    /// The path.
    pub path: String,
    /// `;params` of the last path segment.
    pub params: String,
    /// The query.
    pub query: String,
    /// The fragment.
    pub fragment: String,
}

/// Python's `urlparse` (3.14's `urlsplit` underneath: leading C0
/// controls and spaces stripped, tabs and newlines removed, and the
/// netloc validated).
///
/// # Errors
///
/// Python's `ValueError`s: `Invalid IPv6 URL`, a bracketed host that is not
/// an IPv6 or IPvFuture address, or a netloc that NFKC normalization turns
/// into delimiters.
pub fn urlparse(url: &str) -> Result<ParsedUrl, String> {
    let cleaned: String = url
        .trim_start_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let url = cleaned.as_str();
    let mut out = ParsedUrl::default();
    let mut rest = url;
    if let Some(colon) = url.find(':') {
        let scheme = &url[..colon];
        if scheme.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
            && scheme.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            out.scheme = scheme.to_ascii_lowercase();
            rest = &url[colon + 1..];
        }
    }
    let mut rest = rest.to_owned();
    if let Some(after) = rest.strip_prefix("//") {
        let end = after.find(['/', '?', '#']).unwrap_or(after.len());
        out.netloc = after[..end].to_owned();
        rest = after[end..].to_owned();
        if out.netloc.contains('[') != out.netloc.contains(']') {
            return Err("Invalid IPv6 URL".into());
        }
        if out.netloc.contains('[') && out.netloc.contains(']') {
            crate::fetch::check_bracketed_netloc(&out.netloc)
                .map_err(|e| e.message().to_owned())?;
        }
    }
    if let Some((before, fragment)) = rest.split_once('#') {
        out.fragment = fragment.to_owned();
        rest = before.to_owned();
    }
    if let Some((before, query)) = rest.split_once('?') {
        out.query = query.to_owned();
        rest = before.to_owned();
    }
    let uses_params = matches!(
        out.scheme.as_str(),
        "" | "ftp"
            | "hdl"
            | "prospero"
            | "http"
            | "imap"
            | "https"
            | "shttp"
            | "rtsp"
            | "rtsps"
            | "rtspu"
            | "sip"
            | "sips"
            | "mms"
            | "sftp"
            | "tel"
    );
    if uses_params && rest.contains(';') {
        let start = rest.rfind('/').unwrap_or(0);
        if let Some(at) = rest[start..].find(';') {
            out.params = rest[start + at + 1..].to_owned();
            rest.truncate(start + at);
        }
    }
    crate::fetch::check_netloc(&out.netloc).map_err(|e| e.message().to_owned())?;
    out.path = rest;
    Ok(out)
}

impl ParsedUrl {
    fn hostinfo(&self) -> (String, Option<String>) {
        let host_port = self.netloc.rsplit_once('@').map_or(self.netloc.as_str(), |(_, h)| h);
        if let Some(bracketed) = host_port.strip_prefix('[') {
            let (host, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
            let port = after.strip_prefix(':').map(str::to_owned);
            return (host.to_owned(), port);
        }
        match host_port.split_once(':') {
            Some((host, port)) => (host.to_owned(), Some(port.to_owned())),
            None => (host_port.to_owned(), None),
        }
    }

    /// `hostname`: lowercased, `None` when empty; the zone of a scoped
    /// IPv6 address keeps its case.
    pub fn hostname(&self) -> Option<String> {
        let (host, _) = self.hostinfo();
        if host.is_empty() {
            return None;
        }
        Some(match host.split_once('%') {
            Some((address, zone)) => format!("{}%{zone}", address.to_lowercase()),
            None => host.to_lowercase(),
        })
    }

    /// `port`.
    ///
    /// # Errors
    ///
    /// When it is not a number from 0 to 65535.
    pub fn port(&self) -> Result<Option<u32>, String> {
        let (_, port) = self.hostinfo();
        match port.filter(|p| !p.is_empty()) {
            None => Ok(None),
            Some(p) if p.chars().all(|c| c.is_ascii_digit()) => match p.parse::<u32>() {
                Ok(n) if n <= 65535 => Ok(Some(n)),
                _ => Err("Port out of range 0-65535".into()),
            },
            Some(p) => Err(format!(
                "Port could not be cast to integer value as {}",
                crate::paths::py_repr(&p)
            )),
        }
    }

    /// Python's `urlunparse`.
    pub fn unparse(&self) -> String {
        let mut url = self.path.clone();
        if !self.params.is_empty() {
            url = format!("{url};{}", self.params);
        }
        let uses_netloc = matches!(
            self.scheme.as_str(),
            "" | "ftp"
                | "http"
                | "gopher"
                | "nntp"
                | "telnet"
                | "imap"
                | "wais"
                | "file"
                | "mms"
                | "https"
                | "shttp"
                | "snews"
                | "prospero"
                | "rtsp"
                | "rtsps"
                | "rtspu"
                | "rsync"
                | "svn"
                | "svn+ssh"
                | "sftp"
                | "nfs"
                | "git"
                | "git+ssh"
                | "ws"
                | "wss"
                | "itms-services"
        );
        if !self.netloc.is_empty()
            || (uses_netloc && !self.scheme.is_empty() && !url.starts_with("//"))
        {
            if !url.is_empty() && !url.starts_with('/') {
                url = format!("/{url}");
            }
            url = format!("//{}{url}", self.netloc);
        }
        if !self.scheme.is_empty() {
            url = format!("{}:{url}", self.scheme);
        }
        if !self.query.is_empty() {
            url = format!("{url}?{}", self.query);
        }
        if !self.fragment.is_empty() {
            url = format!("{url}#{}", self.fragment);
        }
        url
    }
}

/// Python's `unquote`.
pub fn unquote(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1].is_ascii_hexdigit()
            && bytes[i + 2].is_ascii_hexdigit()
            && let Ok(byte) = u8::from_str_radix(&text[i + 1..i + 3], 16)
        {
            out.push(byte);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn quote_plus(text: &str) -> String {
    let mut out = String::new();
    for byte in text.bytes() {
        match byte {
            b' ' => out.push('+'),
            b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_' | b'.' | b'-' | b'~' => {
                out.push(char::from(byte));
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// `parse_qsl(query, keep_blank_values=True)`.
pub fn parse_qsl(query: &str) -> Vec<(String, String)> {
    query
        .split('&')
        .filter(|part| !part.is_empty())
        .map(|part| {
            let (name, value) = part.split_once('=').unwrap_or((part, ""));
            (unquote(&name.replace('+', " ")), unquote(&value.replace('+', " ")))
        })
        .collect()
}

/// `urlencode(pairs)`.
pub fn urlencode(pairs: &[(String, String)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", quote_plus(k), quote_plus(v)))
        .collect::<Vec<_>>()
        .join("&")
}

const SENSITIVE_QUERY_TERMS: [&str; 6] =
    ["credential", "key", "password", "secret", "signature", "token"];

static SENSITIVE_PATH_KEY: LazyLock<Option<regex::Regex>> = LazyLock::new(|| {
    regex::Regex::new(
        r"(?i)^(?:access[-_.]?token|api[-_.]?key|credential|key|password|secret|signature|token)s?$",
    )
    .ok()
});

static HTTP_URL: LazyLock<Option<regex::Regex>> =
    LazyLock::new(|| regex::Regex::new(r"https?://\S+").ok());

/// Python's `_redact_url_credentials`.
pub fn redact_url_credentials(value: &str) -> String {
    let Ok(mut parsed) = urlparse(value) else {
        return if value.starts_with("https://") { "https://***" } else { "http://***" }.into();
    };
    if parsed.scheme != "http" && parsed.scheme != "https" {
        return value.to_owned();
    }
    if parsed.netloc.contains('@') {
        let mut host = parsed.hostname().unwrap_or_default();
        match parsed.port() {
            Ok(Some(port)) => host = format!("{host}:{port}"),
            Ok(None) => {}
            Err(_) => return format!("{}://***", parsed.scheme),
        }
        parsed.netloc = format!("***@{host}");
    }
    let pairs: Vec<(String, String)> = parse_qsl(&parsed.query)
        .into_iter()
        .map(|(key, item)| {
            let lower = key.to_lowercase();
            if SENSITIVE_QUERY_TERMS.iter().any(|t| lower.contains(t)) {
                (key, "***".to_owned())
            } else {
                (key, item)
            }
        })
        .collect();
    parsed.query = urlencode(&pairs);
    let mut parts: Vec<String> = parsed.path.split('/').map(str::to_owned).collect();
    let mut redact_next = false;
    for part in &mut parts {
        if redact_next && !part.is_empty() {
            *part = "***".into();
            redact_next = false;
        } else if !part.is_empty() {
            redact_next = SENSITIVE_PATH_KEY.as_ref().is_some_and(|re| re.is_match(&unquote(part)));
        }
    }
    parsed.path = parts.join("/");
    parsed.unparse()
}

/// Python's `redact_marketplace_source`.
pub fn redact_marketplace_source(value: &str) -> String {
    redact_url_credentials(value)
}

/// Python's `redact_urls_in_text`.
pub fn redact_urls_in_text(value: &str) -> String {
    match HTTP_URL.as_ref() {
        Some(re) => re
            .replace_all(value, |caps: &regex::Captures<'_>| redact_url_credentials(&caps[0]))
            .into_owned(),
        None => value.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts() {
        assert_eq!(
            redact_url_credentials("https://user:pass@example.com/?token=x"),
            "https://***@example.com/?token=%2A%2A%2A"
        );
        assert_eq!(
            redact_url_credentials("https://example.com/api/token/abc/x?a=b c"),
            "https://example.com/api/token/***/x?a=b+c"
        );
        assert_eq!(redact_url_credentials("owner/repo"), "owner/repo");
        assert_eq!(
            redact_urls_in_text("failed https://u:p@h.io/x.git now"),
            "failed https://***@h.io/x.git now"
        );
    }
}
