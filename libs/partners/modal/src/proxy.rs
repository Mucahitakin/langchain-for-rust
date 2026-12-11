//! `modal._utils.proxy_support`: the proxy of a connection, found as
//! `urllib.request.getproxies()` and `proxy_bypass()` find it (environment,
//! then the Windows registry or the macOS system settings), and the tunnel
//! through it as `python-socks` 3.2.2 opens it, with its messages.

use std::collections::BTreeMap;
use std::net::IpAddr;
use std::time::Duration;

use base64::Engine;
use percent_encoding::percent_decode_str;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use crate::config::ModalConfig;

/// The error of a failed connection.
pub(crate) type BoxError = Box<dyn std::error::Error + Send + Sync>;

// ---------------------------------------------------------------------------
// urllib.request.getproxies_environment / proxy_bypass_environment
// ---------------------------------------------------------------------------

/// `getproxies_environment()`. Names come from the process environment and
/// the usual schemes; values are read through `config`. Windows names are
/// upper-cased by `os.environ`, so only the first pass applies there.
fn env_proxies(config: &ModalConfig) -> BTreeMap<String, String> {
    let windows = cfg!(windows);
    let mut names: Vec<String> = Vec::new();
    for scheme in ["http", "https", "all", "no", "ftp", "socks", "gopher"] {
        names.push(format!("{}_PROXY", scheme.to_uppercase()));
        if !windows {
            names.push(format!("{scheme}_proxy"));
        }
    }
    for (name, _) in std::env::vars_os() {
        if let Some(name) = name.to_str() {
            let name = if windows { name.to_uppercase() } else { name.to_owned() };
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    let mut environment = Vec::new();
    let mut proxies = BTreeMap::new();
    for name in names {
        let chars: Vec<char> = name.chars().collect();
        let n = chars.len();
        if n > 5
            && chars[n - 6] == '_'
            && chars[n - 5..].iter().collect::<String>().to_lowercase() == "proxy"
            && let Some(value) = config.env(&name)
        {
            let proxy_name = chars[..n - 6].iter().collect::<String>().to_lowercase();
            if !value.is_empty() {
                proxies.insert(proxy_name.clone(), value.clone());
            }
            environment.push((name, value, proxy_name));
        }
    }
    if config.env("REQUEST_METHOD").is_some() {
        proxies.remove("http");
    }
    for (name, value, proxy_name) in environment {
        if name.ends_with("_proxy") {
            if value.is_empty() {
                proxies.remove(&proxy_name);
            } else {
                proxies.insert(proxy_name, value);
            }
        }
    }
    proxies
}

/// `urllib.parse._splitport(host)[0]`.
fn split_port(host: &str) -> &str {
    match host.rsplit_once(':') {
        Some((head, port)) if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => host,
    }
}

/// `proxy_bypass_environment(host, proxies)`.
fn bypass_environment(host: &str, proxies: &BTreeMap<String, String>) -> bool {
    let Some(no_proxy) = proxies.get("no") else {
        return false;
    };
    if no_proxy == "*" {
        return true;
    }
    let host = host.to_lowercase();
    let hostonly = split_port(&host);
    for name in no_proxy.split(',') {
        let name = name.trim();
        if name.is_empty() {
            continue;
        }
        let name = name.trim_start_matches('.').to_lowercase();
        if hostonly == name || host == name {
            return true;
        }
        let name = format!(".{name}");
        if hostonly.ends_with(&name) || host.ends_with(&name) {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// fnmatch
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Glob {
    Star,
    Any,
    Char(char),
    /// `[...]`: ranges, negated.
    Class(Vec<(char, char)>, bool),
}

/// `fnmatch._translate`: `*`, `?`, `[seq]` and `[!seq]`, an unclosed `[`
/// being literal and reversed ranges dropped.
fn glob(pattern: &str) -> Vec<Glob> {
    let pat: Vec<char> = pattern.chars().collect();
    let n = pat.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = pat[i];
        i += 1;
        match c {
            '*' => {
                if !matches!(out.last(), Some(Glob::Star)) {
                    out.push(Glob::Star);
                }
            }
            '?' => out.push(Glob::Any),
            '[' => {
                let mut j = i;
                if j < n && pat[j] == '!' {
                    j += 1;
                }
                if j < n && pat[j] == ']' {
                    j += 1;
                }
                while j < n && pat[j] != ']' {
                    j += 1;
                }
                if j >= n {
                    out.push(Glob::Char('['));
                    continue;
                }
                let mut stuff = &pat[i..j];
                i = j + 1;
                let negated = stuff.first() == Some(&'!');
                if negated {
                    stuff = &stuff[1..];
                }
                let mut ranges = Vec::new();
                let mut k = 0;
                while k < stuff.len() {
                    if k + 2 < stuff.len() && stuff[k + 1] == '-' {
                        let (lo, hi) = (stuff[k], stuff[k + 2]);
                        if lo <= hi {
                            ranges.push((lo, hi));
                        }
                        k += 3;
                    } else {
                        ranges.push((stuff[k], stuff[k]));
                        k += 1;
                    }
                }
                out.push(Glob::Class(ranges, negated));
            }
            other => out.push(Glob::Char(other)),
        }
    }
    out
}

fn glob_match(pattern: &[Glob], name: &[char]) -> bool {
    match pattern.split_first() {
        None => name.is_empty(),
        Some((Glob::Star, rest)) => (0..=name.len()).any(|skip| glob_match(rest, &name[skip..])),
        Some((token, rest)) => {
            let Some((&c, tail)) = name.split_first() else {
                return false;
            };
            let ok = match token {
                Glob::Any => true,
                Glob::Char(expected) => c == *expected,
                Glob::Class(ranges, negated) => {
                    ranges.iter().any(|(lo, hi)| *lo <= c && c <= *hi) != *negated
                }
                Glob::Star => false,
            };
            ok && glob_match(rest, tail)
        }
    }
}

/// `fnmatch.fnmatch(name, pattern)`; `os.path.normcase` lowers case and
/// turns `/` into `\` on Windows.
fn fnmatch(name: &str, pattern: &str) -> bool {
    let normcase = |s: &str| {
        if cfg!(windows) { s.to_lowercase().replace('/', "\\") } else { s.to_owned() }
    };
    let name: Vec<char> = normcase(name).chars().collect();
    glob_match(&glob(&normcase(pattern)), &name)
}

// ---------------------------------------------------------------------------
// Windows: getproxies_registry / proxy_bypass_registry
// ---------------------------------------------------------------------------

/// `getproxies_registry()` from `ProxyServer` once `ProxyEnable` is set; a
/// malformed entry ends the parse with what was found so far.
#[cfg_attr(not(windows), allow(dead_code))]
fn registry_proxies(proxy_server: &str) -> BTreeMap<String, String> {
    let mut proxies = BTreeMap::new();
    let server = if !proxy_server.contains('=') && !proxy_server.contains(';') {
        format!("http={0};https={0};ftp={0}", proxy_server)
    } else {
        proxy_server.to_owned()
    };
    for entry in server.split(';') {
        let Some((protocol, address)) = entry.split_once('=') else {
            return proxies;
        };
        let typed = address
            .split_once("://")
            .is_some_and(|(kind, _)| !kind.is_empty() && !kind.contains(['/', ':']));
        let address = if typed {
            address.to_owned()
        } else if matches!(protocol, "http" | "https" | "ftp") {
            format!("http://{address}")
        } else if protocol == "socks" {
            format!("socks://{address}")
        } else {
            address.to_owned()
        };
        proxies.insert(protocol.to_owned(), address);
    }
    if let Some(socks) = proxies.get("socks").filter(|s| !s.is_empty()).cloned() {
        let address = match socks.strip_prefix("socks://") {
            Some(rest) => format!("socks4://{rest}"),
            None => socks,
        };
        for scheme in ["http", "https"] {
            if proxies.get(scheme).is_none_or(|v| v.is_empty()) {
                proxies.insert(scheme.to_owned(), address.clone());
            }
        }
    }
    proxies
}

/// `_proxy_bypass_winreg_override(host, override)`.
#[cfg_attr(not(windows), allow(dead_code))]
fn bypass_winreg_override(host: &str, proxy_override: &str) -> bool {
    let host = split_port(host);
    for test in proxy_override.split(';') {
        let test = test.trim();
        if test == "<local>" {
            if !host.contains('.') {
                return true;
            }
        } else if fnmatch(host, test) {
            return true;
        }
    }
    false
}

#[cfg(windows)]
mod registry {
    use windows_registry::{CURRENT_USER, Key, Type};

    const INTERNET_SETTINGS: &str = r"Software\Microsoft\Windows\CurrentVersion\Internet Settings";

    fn settings() -> Option<Key> {
        CURRENT_USER.open(INTERNET_SETTINGS).ok()
    }

    /// Python's truth value of what `QueryValueEx` returns.
    fn truthy(key: &Key, name: &str) -> Option<bool> {
        let value = key.get_value(name).ok()?;
        Some(match value.ty() {
            Type::U32 | Type::U64 => u64::try_from(value).ok()? != 0,
            Type::String | Type::ExpandString => !String::try_from(value).ok()?.is_empty(),
            Type::MultiString => !Vec::<String>::try_from(value).ok()?.is_empty(),
            _ => !value.is_empty(),
        })
    }

    /// `str()` of what `QueryValueEx` returns, for strings and numbers.
    fn text(key: &Key, name: &str) -> Option<String> {
        let value = key.get_value(name).ok()?;
        match value.ty() {
            Type::U32 | Type::U64 => u64::try_from(value).ok().map(|v| v.to_string()),
            Type::String | Type::ExpandString => String::try_from(value).ok(),
            _ => None,
        }
    }

    /// `ProxyServer` when `ProxyEnable` is set.
    pub(super) fn proxy_server() -> Option<String> {
        let key = settings()?;
        if !truthy(&key, "ProxyEnable")? {
            return None;
        }
        text(&key, "ProxyServer")
    }

    /// `ProxyOverride` when `ProxyEnable` is set and it is not empty.
    pub(super) fn proxy_override() -> Option<String> {
        let key = settings()?;
        let enabled = truthy(&key, "ProxyEnable")?;
        let value = text(&key, "ProxyOverride")?;
        (enabled && !value.is_empty()).then_some(value)
    }
}

// ---------------------------------------------------------------------------
// macOS: _scproxy through `scutil --proxy`
// ---------------------------------------------------------------------------

/// The proxy dictionary `SCDynamicStoreCopyProxies` returns, as printed by
/// `scutil --proxy`: scalars, and arrays of strings.
#[derive(Debug, Default, PartialEq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
struct ScProxies {
    values: BTreeMap<String, String>,
    arrays: BTreeMap<String, Vec<String>>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_scutil(output: &str) -> ScProxies {
    let mut parsed = ScProxies::default();
    let mut array: Option<(String, Vec<String>)> = None;
    for line in output.lines() {
        let line = line.trim();
        if line == "}" {
            if let Some((key, items)) = array.take() {
                parsed.arrays.insert(key, items);
            }
            continue;
        }
        let Some((key, value)) = line.split_once(" : ") else {
            continue;
        };
        let (key, value) = (key.trim(), value.trim());
        if let Some((_, items)) = array.as_mut() {
            items.push(value.to_owned());
        } else if value.starts_with("<array>") {
            array = Some((key.to_owned(), Vec::new()));
        } else if !value.starts_with('<') {
            parsed.values.insert(key.to_owned(), value.to_owned());
        }
    }
    parsed
}

impl ScProxies {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn number(&self, key: &str) -> Option<i64> {
        self.values.get(key).and_then(|v| v.parse().ok())
    }

    /// `_scproxy._get_proxies()`: `http://host[:port]` for every enabled
    /// protocol, SOCKS included.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn proxies(&self) -> BTreeMap<String, String> {
        let mut proxies = BTreeMap::new();
        for (proto, prefix) in [
            ("http", "HTTP"),
            ("https", "HTTPS"),
            ("ftp", "FTP"),
            ("gopher", "Gopher"),
            ("socks", "SOCKS"),
        ] {
            if self.number(&format!("{prefix}Enable")).unwrap_or(0) == 0 {
                continue;
            }
            let Some(host) = self.values.get(&format!("{prefix}Proxy")) else {
                continue;
            };
            let url = match self.number(&format!("{prefix}Port")) {
                Some(port) => format!("http://{host}:{}", port as i32),
                None => format!("http://{host}"),
            };
            proxies.insert(proto.to_owned(), url);
        }
        proxies
    }

    /// `_proxy_bypass_macosx_sysconf(host, _get_proxy_settings())`.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn bypass(&self, host: &str) -> bool {
        let hostonly = split_port(host);
        if !host.contains('.') && self.number("ExcludeSimpleHostnames").unwrap_or(0) != 0 {
            return true;
        }
        let host_ip = ipv4_number(hostonly);
        for value in self.arrays.get("ExceptionsList").into_iter().flatten() {
            if value.is_empty() {
                continue;
            }
            match (prefix_network(value), host_ip) {
                (Some((base, mask)), Some(ip)) => {
                    if !(0..=32).contains(&mask) {
                        continue;
                    }
                    let shift = (32 - mask) as u32;
                    if ip.checked_shr(shift).unwrap_or(0) == base.checked_shr(shift).unwrap_or(0) {
                        return true;
                    }
                }
                _ => {
                    if fnmatch(host, value) {
                        return true;
                    }
                }
            }
        }
        false
    }
}

/// `int(IPv4Address(host))`: four decimal octets, without leading zeros.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn ipv4_number(host: &str) -> Option<u128> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let mut number = 0u128;
    for part in parts {
        if part.is_empty() || part.len() > 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        if part.len() > 1 && part.starts_with('0') {
            return None;
        }
        let octet: u128 = part.parse().ok()?;
        if octet > 255 {
            return None;
        }
        number = (number << 8) | octet;
    }
    Some(number)
}

/// `re.match(r"(\d+(?:\.\d+)*)(/\d+)?", value)` with `ip2num` and the
/// default mask of 8 bits per given part.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn prefix_network(value: &str) -> Option<(u128, i64)> {
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let first = digits(value);
    if first == 0 {
        return None;
    }
    let mut end = first;
    let mut count = 1;
    while value[end..].starts_with('.') && digits(&value[end + 1..]) > 0 {
        end += 1 + digits(&value[end + 1..]);
        count += 1;
    }
    let address = &value[..end];
    let mask = match value[end..].strip_prefix('/') {
        Some(rest) if digits(rest) > 0 => rest[..digits(rest)].parse::<i64>().unwrap_or(i64::MAX),
        _ => 8 * count,
    };
    let mut parts: Vec<u128> =
        address.split('.').map(|p| p.parse::<u128>().unwrap_or(u128::MAX >> 32)).collect();
    parts.resize(4, 0);
    let base = (parts[0] << 24) | (parts[1] << 16) | (parts[2] << 8) | parts[3];
    Some((base, mask))
}

#[cfg(target_os = "macos")]
fn scutil() -> ScProxies {
    std::process::Command::new("scutil")
        .arg("--proxy")
        .output()
        .ok()
        .map(|o| parse_scutil(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// getproxies / proxy_bypass / get_proxy_url
// ---------------------------------------------------------------------------

/// `getproxies()`: the environment, else the system settings.
fn getproxies(config: &ModalConfig) -> BTreeMap<String, String> {
    let env = env_proxies(config);
    if !env.is_empty() {
        return env;
    }
    #[cfg(windows)]
    {
        registry::proxy_server().map(|s| registry_proxies(&s)).unwrap_or_default()
    }
    #[cfg(target_os = "macos")]
    {
        scutil().proxies()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        env
    }
}

/// `proxy_bypass(host)`.
fn proxy_bypass(config: &ModalConfig, host: &str) -> bool {
    let env = env_proxies(config);
    if cfg!(not(any(windows, target_os = "macos"))) || !env.is_empty() {
        return bypass_environment(host, &env);
    }
    #[cfg(windows)]
    {
        registry::proxy_override().is_some_and(|o| bypass_winreg_override(host, &o))
    }
    #[cfg(target_os = "macos")]
    {
        scutil().bypass(host)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        false
    }
}

/// `get_proxy_url(host, use_ssl=...)`.
pub(crate) fn proxy_url(config: &ModalConfig, host: &str, use_ssl: bool) -> Option<String> {
    if config.flag("disable_api_proxy") {
        return None;
    }
    if proxy_bypass(config, host) {
        return None;
    }
    let proxies = getproxies(config);
    let scheme = if use_ssl { "https" } else { "http" };
    proxies
        .get(scheme)
        .filter(|v| !v.is_empty())
        .or_else(|| proxies.get("all").filter(|v| !v.is_empty()))
        .cloned()
}

// ---------------------------------------------------------------------------
// python-socks
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProxyKind {
    Http,
    Socks4,
    Socks5,
}

/// A proxy URL as `python_socks.parse_proxy_url` reads it.
#[derive(Debug, PartialEq, Eq)]
struct ProxySpec {
    kind: ProxyKind,
    host: String,
    port: u16,
    username: String,
    password: String,
    /// Names are resolved by the proxy (`socks5h`, `socks4a`).
    rdns: bool,
}

/// `_normalize_proxy_url` and `parse_proxy_url`, with `urlparse` rules.
fn parse_proxy(url: &str) -> Result<ProxySpec, BoxError> {
    let (scheme, rest) = match url.split_once(':') {
        Some((scheme, rest))
            if scheme.starts_with(|c: char| c.is_ascii_alphabetic())
                && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) =>
        {
            (scheme.to_ascii_lowercase(), rest)
        }
        _ => (String::new(), url),
    };
    let (kind, rdns, scheme) = match scheme.as_str() {
        "socks5h" => (Some(ProxyKind::Socks5), true, "socks5".to_owned()),
        "socks4a" => (Some(ProxyKind::Socks4), true, "socks4".to_owned()),
        "socks5" => (Some(ProxyKind::Socks5), false, scheme),
        "socks4" => (Some(ProxyKind::Socks4), false, scheme),
        "http" => (Some(ProxyKind::Http), false, scheme),
        _ => (None, false, scheme),
    };
    let Some(kind) = kind else {
        return Err(format!("Invalid scheme component: {scheme}").into());
    };
    let netloc = rest
        .strip_prefix("//")
        .map(|r| r.split(['/', '?', '#']).next().unwrap_or_default())
        .unwrap_or_default();
    let (userinfo, hostinfo) = match netloc.rsplit_once('@') {
        Some((userinfo, hostinfo)) => (Some(userinfo), hostinfo),
        None => (None, netloc),
    };
    let (host, port) = if let Some(bracketed) = hostinfo.strip_prefix('[') {
        let (host, after) = bracketed.split_once(']').unwrap_or((bracketed, ""));
        (host, after.split_once(':').map(|(_, port)| port))
    } else {
        match hostinfo.split_once(':') {
            Some((host, port)) => (host, Some(port)),
            None => (hostinfo, None),
        }
    };
    let host = host.to_lowercase();
    if host.is_empty() {
        return Err("Empty host component".into());
    }
    let port = port
        .filter(|p| !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|p| p.parse::<u16>().ok())
        .ok_or("Invalid port component")?;
    let unquote = |s: &str| percent_decode_str(s).decode_utf8_lossy().into_owned();
    let (username, password) = match userinfo.and_then(|u| u.split_once(':')) {
        Some((user, password)) => (unquote(user), unquote(password)),
        None => (String::new(), String::new()),
    };
    Ok(ProxySpec { kind, host, port, username, password, rdns })
}

/// `DEFAULT_TIMEOUT` of `python_socks.async_.asyncio.Proxy.connect`.
const PROXY_TIMEOUT: u64 = 60;

/// `DEFAULT_USER_AGENT` of `python_socks._protocols.http`.
const USER_AGENT: &str = "Python/3.13 python-socks/3.2.2";

/// `create_proxied_connection`: `Proxy.from_url(...).connect(host, port)`.
pub(crate) async fn connect_via(url: &str, host: &str, port: u16) -> Result<TcpStream, BoxError> {
    let proxy = parse_proxy(url)?;
    match tokio::time::timeout(Duration::from_secs(PROXY_TIMEOUT), connect(&proxy, host, port))
        .await
    {
        Ok(result) => result,
        Err(_) => Err(format!("Proxy connection timed out: {PROXY_TIMEOUT}").into()),
    }
}

/// `str(OSError(errno, strerror))`.
fn os_error(error: &std::io::Error, message: String) -> String {
    match error.raw_os_error() {
        Some(errno) => format!("[Errno {errno}] {message}"),
        None => message,
    }
}

/// The OS text of an error, without Rust's `(os error N)` suffix.
fn strerror(error: &std::io::Error) -> String {
    let text = error.to_string();
    match text.rfind(" (os error ") {
        Some(at) => text[..at].to_owned(),
        None => text,
    }
}

async fn connect(proxy: &ProxySpec, host: &str, port: u16) -> Result<TcpStream, BoxError> {
    let mut stream = match TcpStream::connect((proxy.host.as_str(), proxy.port)).await {
        Ok(stream) => stream,
        Err(error) => {
            let message = format!(
                "Could not connect to proxy {}:{} [{}]",
                proxy.host,
                proxy.port,
                strerror(&error)
            );
            return Err(os_error(&error, message).into());
        }
    };
    let result = match proxy.kind {
        ProxyKind::Http => http_connect(&mut stream, proxy, host, port).await,
        ProxyKind::Socks5 => socks5_connect(&mut stream, proxy, host, port).await,
        ProxyKind::Socks4 => socks4_connect(&mut stream, proxy, host, port).await,
    };
    result.map(|()| stream)
}

/// `read_exactly`.
async fn read_exactly(stream: &mut TcpStream, n: usize) -> Result<Vec<u8>, BoxError> {
    let mut data = vec![0u8; n];
    match stream.read_exact(&mut data).await {
        Ok(_) => Ok(data),
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
            Err("Connection closed unexpectedly".into())
        }
        Err(error) => Err(error.into()),
    }
}

/// `f"{value:#02X}"`.
fn hex(value: u8) -> String {
    format!("0X{value:X}")
}

fn is_ipv6(host: &str) -> bool {
    host.parse::<std::net::Ipv6Addr>().is_ok()
}

async fn http_connect(
    stream: &mut TcpStream,
    proxy: &ProxySpec,
    host: &str,
    port: u16,
) -> Result<(), BoxError> {
    let host = if is_ipv6(host) { format!("[{host}]") } else { host.to_owned() };
    let mut request = format!(
        "CONNECT {host}:{port} HTTP/1.1\r\nHost: {host}:{port}\r\nUser-Agent: {USER_AGENT}\r\n"
    );
    if !proxy.username.is_empty() {
        if proxy.username.contains(':') {
            return Err("A \":\" is not allowed in login (RFC 1945#section-11.1)".into());
        }
        let credentials = format!("{}:{}", proxy.username, proxy.password);
        let mut latin1 = Vec::new();
        for c in credentials.chars() {
            let code = u32::from(c);
            if code > 0xff {
                return Err(format!(
                    "'latin-1' codec can't encode character '\\u{code:04x}' in position {}: ordinal not in range(256)",
                    latin1.len()
                )
                .into());
            }
            latin1.push(code as u8);
        }
        let token = base64::engine::general_purpose::STANDARD.encode(latin1);
        request.push_str(&format!("Proxy-Authorization: Basic {token}\r\n"));
    }
    request.push_str("\r\n");
    stream.write_all(request.as_bytes()).await?;
    // One read, as `stream.read()` does.
    let mut buffer = vec![0u8; 65536];
    let read = stream.read(&mut buffer).await?;
    if read == 0 {
        return Err("Invalid proxy response".into());
    }
    let data = &buffer[..read];
    let line_end = data.windows(2).position(|w| w == b"\r\n").unwrap_or(data.len());
    let line = String::from_utf8_lossy(&data[..line_end]).into_owned();
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err(format!("Invalid status line: {line}").into());
    }
    let code = parts[1];
    let status_code: i64 = code
        .strip_prefix('+')
        .unwrap_or(code)
        .replace('_', "")
        .parse()
        .map_err(|_| format!("Invalid status code: {code}"))?;
    if status_code != 200 {
        return Err(format!("{status_code} {}", parts[2..].join(" ")).into());
    }
    Ok(())
}

/// `Resolver.resolve(host, family=...)`: the first address, IPv4 first.
async fn resolve(host: &str, v4_only: bool) -> Result<IpAddr, BoxError> {
    let mut addresses: Vec<IpAddr> = tokio::net::lookup_host((host, 0))
        .await?
        .map(|addr| addr.ip())
        .filter(|ip| !v4_only || ip.is_ipv4())
        .collect();
    addresses.sort_by_key(|ip| !ip.is_ipv4());
    addresses.first().copied().ok_or_else(|| {
        let family = if v4_only { 2 } else { 0 };
        format!("Can`t resolve address {host}:0 [{family}]").into()
    })
}

/// `ReplyMessages` of SOCKS5.
fn socks5_message(code: u8) -> Option<&'static str> {
    Some(match code {
        0 => "Request granted",
        1 => "General SOCKS server failure",
        2 => "Connection not allowed by ruleset",
        3 => "Network unreachable",
        4 => "Host unreachable",
        5 => "Connection refused by destination host",
        6 => "TTL expired",
        7 => "Command not supported or protocol error",
        8 => "Address type not supported",
        _ => return None,
    })
}

async fn socks5_connect(
    stream: &mut TcpStream,
    proxy: &ProxySpec,
    host: &str,
    port: u16,
) -> Result<(), BoxError> {
    let mut methods = vec![0u8];
    if !proxy.username.is_empty() && !proxy.password.is_empty() {
        methods.push(2);
    }
    let mut greeting = vec![5, methods.len() as u8];
    greeting.extend(&methods);
    stream.write_all(&greeting).await?;
    let reply = read_exactly(stream, 2).await?;
    if reply[0] != 5 {
        return Err(format!("Unexpected SOCKS version number: {}", reply[0]).into());
    }
    let method = reply[1];
    if !matches!(method, 0 | 1 | 2 | 0xff) {
        return Err(format!("Invalid authentication method: {}", hex(method)).into());
    }
    if method == 0xff {
        return Err("No acceptable authentication methods were offered".into());
    }
    if !methods.contains(&method) {
        return Err(format!("Unexpected SOCKS authentication method: {method}").into());
    }
    if method == 2 {
        let mut auth = vec![1, proxy.username.chars().count() as u8];
        auth.extend(proxy.username.as_bytes());
        auth.push(proxy.password.chars().count() as u8);
        auth.extend(proxy.password.as_bytes());
        stream.write_all(&auth).await?;
        let reply = read_exactly(stream, 2).await?;
        if reply[0] != 1 {
            return Err("Invalid authentication response".into());
        }
        if reply[1] != 0 {
            return Err("Username and password authentication failure".into());
        }
    }
    let target = match host.parse::<IpAddr>() {
        Ok(ip) => Some(ip),
        Err(_) if !proxy.rdns => Some(resolve(host, false).await?),
        Err(_) => None,
    };
    let mut request = vec![5, 1, 0];
    match target {
        Some(IpAddr::V4(ip)) => {
            request.push(1);
            request.extend(ip.octets());
        }
        Some(IpAddr::V6(ip)) => {
            request.push(4);
            request.extend(ip.octets());
        }
        None => {
            request.push(3);
            request.push(host.len() as u8);
            request.extend(host.as_bytes());
        }
    }
    request.extend(port.to_be_bytes());
    stream.write_all(&request).await?;
    // `_read_reply`, then `ConnectReply.loads`.
    let mut data = read_exactly(stream, 3).await?;
    if data[0] == 5 && data[1] == 0 && data[2] == 0 {
        data.extend(read_exactly(stream, 1).await?);
        match data[3] {
            1 => data.extend(read_exactly(stream, 6).await?),
            4 => data.extend(read_exactly(stream, 18).await?),
            3 => {
                let len = read_exactly(stream, 1).await?;
                data.extend(&len);
                data.extend(read_exactly(stream, usize::from(len[0]) + 2).await?);
            }
            _ => {}
        }
    }
    if data[0] != 5 {
        return Err(format!("Unexpected SOCKS version number: {}", hex(data[0])).into());
    }
    match socks5_message(data[1]) {
        None => return Err(format!("Invalid reply code: {}", hex(data[1])).into()),
        Some(message) if data[1] != 0 => return Err(message.into()),
        Some(_) => {}
    }
    if data[2] != 0 {
        return Err(format!("The reserved byte must be {}", hex(0)).into());
    }
    if !matches!(data[3], 1 | 3 | 4) {
        return Err(format!("Invalid address type: {}", hex(data[3])).into());
    }
    Ok(())
}

async fn socks4_connect(
    stream: &mut TcpStream,
    proxy: &ProxySpec,
    host: &str,
    port: u16,
) -> Result<(), BoxError> {
    let host = if host.parse::<IpAddr>().is_err() && !proxy.rdns {
        resolve(host, true).await?.to_string()
    } else {
        host.to_owned()
    };
    let mut request = vec![4, 1];
    request.extend(port.to_be_bytes());
    let ipv4 = host.parse::<std::net::Ipv4Addr>().ok();
    match ipv4 {
        Some(ip) => request.extend(ip.octets()),
        None => request.extend([0, 0, 0, 1]),
    }
    request.extend(proxy.username.as_bytes());
    request.push(0);
    if ipv4.is_none() {
        request.extend(host.as_bytes());
        request.push(0);
    }
    stream.write_all(&request).await?;
    let reply = read_exactly(stream, 8).await?;
    if reply[0] != 0 {
        return Err(format!("Unexpected reply version: {}", hex(reply[0])).into());
    }
    let message = match reply[1] {
        0x5a => return Ok(()),
        0x5b => "Request rejected or failed",
        0x5c => "Request rejected because SOCKS server cannot connect to identd on the client",
        0x5d => "Request rejected because the client program and identd report different user-ids",
        other => return Err(format!("Invalid reply code: {}", hex(other)).into()),
    };
    Err(message.into())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use tokio::net::TcpListener;

    use super::*;

    fn config(vars: &[(&str, &str)]) -> ModalConfig {
        let mut map: HashMap<String, String> =
            vars.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        map.insert("MODAL_CONFIG_PATH".into(), "/nonexistent/modal.toml".into());
        ModalConfig::from_env(Arc::new(move |key: &str| map.get(key).cloned())).unwrap()
    }

    fn env(vars: &[(&str, &str)]) -> BTreeMap<String, String> {
        vars.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
    }

    #[test]
    fn picks_environment_proxies_like_urllib() {
        let c = config(&[("HTTPS_PROXY", "http://p:1"), ("ALL_PROXY", "socks5h://s:2")]);
        assert_eq!(proxy_url(&c, "api.modal.com", true).as_deref(), Some("http://p:1"));
        assert_eq!(proxy_url(&c, "api.modal.com", false).as_deref(), Some("socks5h://s:2"));
        let c = config(&[("HTTPS_PROXY", "http://p:1"), ("NO_PROXY", "localhost,.modal.com")]);
        assert_eq!(proxy_url(&c, "api.modal.com", true), None);
        assert_eq!(proxy_url(&c, "modal.com", true), None);
        assert_eq!(proxy_url(&c, "notmodal.com", true).as_deref(), Some("http://p:1"));
        let c = config(&[("HTTPS_PROXY", "http://p:1"), ("NO_PROXY", "*")]);
        assert_eq!(proxy_url(&c, "x", true), None);
        let c = config(&[("HTTPS_PROXY", "http://p:1"), ("MODAL_DISABLE_API_PROXY", "1")]);
        assert_eq!(proxy_url(&c, "x", true), None);
        let c = config(&[("HTTP_PROXY", "http://p:1"), ("REQUEST_METHOD", "GET")]);
        assert_eq!(env_proxies(&c).get("http"), None);
        let c = config(&[("HTTP_PROXY", "")]);
        assert!(!env_proxies(&c).contains_key("http"));
        if !cfg!(windows) {
            let c = config(&[("HTTPS_PROXY", "http://upper:1"), ("https_proxy", "http://lower:1")]);
            assert_eq!(proxy_url(&c, "x", true).as_deref(), Some("http://lower:1"));
            let c = config(&[("HTTPS_PROXY", "http://upper:1"), ("https_proxy", "")]);
            assert_eq!(env_proxies(&c).get("https"), None);
        }
        assert!(bypass_environment("h:8080", &env(&[("no", "h")])));
        assert!(!bypass_environment("h", &env(&[])));
    }

    #[test]
    fn reads_windows_registry_settings_like_urllib() {
        assert_eq!(
            registry_proxies("proxy:8080"),
            env(&[
                ("ftp", "http://proxy:8080"),
                ("http", "http://proxy:8080"),
                ("https", "http://proxy:8080")
            ])
        );
        assert_eq!(
            registry_proxies("https=s:1;socks=k:2"),
            env(&[("http", "socks4://k:2"), ("https", "http://s:1"), ("socks", "socks://k:2")])
        );
        assert_eq!(registry_proxies("http=a:1;bad;https=b:2"), env(&[("http", "http://a:1")]));
        assert_eq!(registry_proxies("http=socks5://a:1;x"), env(&[("http", "socks5://a:1")]));
        assert!(bypass_winreg_override("intranet", "<local>"));
        assert!(!bypass_winreg_override("a.b", "<local>"));
        assert!(bypass_winreg_override("www.example.net", "x.com; *.example.net"));
        assert!(bypass_winreg_override("192.168.0.1:80", "192.168.0.*"));
        assert!(!bypass_winreg_override("example.org", "*.example.net;[!e]*.org"));
        assert!(bypass_winreg_override("fxample.org", "[!e]*.org"));
        assert!(bypass_winreg_override("b.org", "[a-c].org"));
    }

    #[test]
    fn reads_macos_system_settings_like_scproxy() {
        let output = "<dictionary> {
  ExceptionsList : <array> {
    0 : *.local
    1 : 169.254/16
    2 : 10.1
  }
  ExcludeSimpleHostnames : 1
  FTPPassive : 1
  HTTPEnable : 1
  HTTPPort : 8080
  HTTPProxy : proxy.example.com
  HTTPSEnable : 0
  HTTPSProxy : other
  SOCKSEnable : 1
  SOCKSProxy : socks.example.com
}
";
        let settings = parse_scutil(output);
        assert_eq!(
            settings.proxies(),
            env(&[
                ("http", "http://proxy.example.com:8080"),
                ("socks", "http://socks.example.com")
            ])
        );
        assert!(settings.bypass("intranet"));
        assert!(settings.bypass("printer.local"));
        assert!(settings.bypass("169.254.3.4"));
        assert!(settings.bypass("10.1.2.3"));
        assert!(!settings.bypass("10.2.0.1"));
        assert!(!settings.bypass("api.modal.com"));
    }

    #[test]
    fn parses_proxy_urls_like_python_socks() {
        let spec = parse_proxy("SOCKS5H://us%40r:p%3Ass@Proxy.Example:1080/x").unwrap();
        assert_eq!(
            spec,
            ProxySpec {
                kind: ProxyKind::Socks5,
                host: "proxy.example".into(),
                port: 1080,
                username: "us@r".into(),
                password: "p:ss".into(),
                rdns: true,
            }
        );
        let spec = parse_proxy("http://[::1]:3128").unwrap();
        assert_eq!((spec.kind, spec.host.as_str(), spec.port), (ProxyKind::Http, "::1", 3128));
        let error = |url: &str| parse_proxy(url).unwrap_err().to_string();
        assert_eq!(error("https://p:1"), "Invalid scheme component: https");
        assert_eq!(error("socks5h:"), "Empty host component");
        assert_eq!(error("p:3128"), "Invalid scheme component: p");
        assert_eq!(error("http://p"), "Invalid port component");
        assert_eq!(error("http://:1"), "Empty host component");
        assert_eq!(parse_proxy("socks4a://u@h:1").unwrap().username, "");
    }

    /// A one-shot proxy: answers `reply` up front, then records the
    /// `request` bytes the client sends.
    async fn scripted(reply: Vec<u8>, request: usize) -> (u16, tokio::task::JoinHandle<Vec<u8>>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = tokio::spawn(async move {
            let (mut client, _) = listener.accept().await.unwrap();
            client.write_all(&reply).await.unwrap();
            let mut seen = vec![0u8; request];
            client.read_exact(&mut seen).await.unwrap();
            seen
        });
        (port, handle)
    }

    #[tokio::test]
    async fn speaks_the_python_socks_protocols_and_messages() {
        // HTTP CONNECT with Basic auth.
        let expected = format!(
            "CONNECT [::1]:443 HTTP/1.1\r\nHost: [::1]:443\r\nUser-Agent: {USER_AGENT}\r\nProxy-Authorization: Basic dTo=\r\n\r\n"
        );
        let (port, seen) = scripted(
            b"HTTP/1.1 407 Proxy  Authentication Required\r\n\r\n".to_vec(),
            expected.len(),
        )
        .await;
        let error =
            connect_via(&format!("http://u:@127.0.0.1:{port}"), "::1", 443).await.unwrap_err();
        assert_eq!(error.to_string(), "407 Proxy Authentication Required");
        assert_eq!(String::from_utf8(seen.await.unwrap()).unwrap(), expected);

        // SOCKS5: remote names, then the reply message.
        let (port, seen) = scripted(vec![5, 0, 5, 5, 0], 3 + 5 + 9 + 2).await;
        let error =
            connect_via(&format!("socks5h://127.0.0.1:{port}"), "localhost", 80).await.unwrap_err();
        assert_eq!(error.to_string(), "Connection refused by destination host");
        let seen = seen.await.unwrap();
        assert_eq!(&seen[..8], &[5, 1, 0, 5, 1, 0, 3, 9]);

        let (port, _) = scripted(vec![5, 3], 3).await;
        let error =
            connect_via(&format!("socks5://127.0.0.1:{port}"), "1.2.3.4", 80).await.unwrap_err();
        assert_eq!(error.to_string(), "Invalid authentication method: 0X3");

        // SOCKS4a: the name after the user id.
        let (port, seen) = scripted(vec![0, 0x5b, 0, 0, 0, 0, 0, 0], 8 + 3 + 10).await;
        let error = connect_via(&format!("socks4a://id:x@127.0.0.1:{port}"), "localhost", 80)
            .await
            .unwrap_err();
        assert_eq!(error.to_string(), "Request rejected or failed");
        assert_eq!(seen.await.unwrap(), b"\x04\x01\x00\x50\x00\x00\x00\x01id\x00localhost\x00");

        // Closed early.
        let (port, _) = scripted(vec![5], 3).await;
        let error =
            connect_via(&format!("socks5://127.0.0.1:{port}"), "1.2.3.4", 80).await.unwrap_err();
        assert_eq!(error.to_string(), "Connection closed unexpectedly");

        // Nobody listening.
        let unused = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = unused.local_addr().unwrap().port();
        drop(unused);
        let error = connect_via(&format!("http://127.0.0.1:{port}"), "h", 1).await.unwrap_err();
        let text = error.to_string();
        assert!(text.starts_with("[Errno "), "{text}");
        assert!(
            text.contains(&format!("] Could not connect to proxy 127.0.0.1:{port} [")),
            "{text}"
        );
    }
}
