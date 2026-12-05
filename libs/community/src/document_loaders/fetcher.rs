//! A fetcher for arbitrary URLs that refuses to reach private networks, for
//! the web loaders.
//!
//! URLs given to a web loader, and the links and sitemap entries it finds,
//! are untrusted: a page can link to `http://169.254.169.254/` (a cloud
//! metadata service) or a name that resolves to `127.0.0.1`. [`WebFetcher`]
//! guards against such server-side request forgery:
//!
//! - only `http` and `https` URLs, without user names or passwords;
//! - the fetcher resolves every host name itself and only connects to the
//!   addresses it checked (its resolver is the one the connection uses, so
//!   a second, different DNS answer cannot slip in); addresses that are not
//!   public ([`is_public_ip`]: loopback, private, link-local, shared
//!   (CGNAT), unique-local, unspecified, multicast, documentation and
//!   reserved ranges, and IPv4-mapped, NAT64 or 6to4 forms of these) are
//!   refused, as are such addresses written as the host;
//! - system proxies are not used, since a proxy would resolve names itself;
//! - redirects are followed by the fetcher, at most
//!   [`max_redirects`](WebFetcherBuilder::max_redirects) of them, and each
//!   hop is checked like the first URL; a redirect from `https` to `http` is
//!   refused unless allowed;
//! - one deadline covers the whole fetch, redirects included; bodies are
//!   bounded in size and checked for an accepted content type before they
//!   are read;
//! - requests to one host can be limited in number and spaced out.
//!
//! [`allow_private_network`](WebFetcherBuilder::allow_private_network) lifts
//! the address checks, for intranets and local test servers.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use langchain_core::{Error, Result};
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::header::{CONTENT_TYPE, LOCATION};
use reqwest::{Client, Response, redirect};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use url::{Host, Url};

const PROVIDER: &str = "web";
/// Content types [`WebFetcher::fetch`] accepts unless set otherwise.
const DEFAULT_CONTENT_TYPES: &[&str] = &[
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "text/markdown",
    "text/xml",
    "application/xml",
];
const DEFAULT_USER_AGENT: &str = concat!("langchain-rust/", env!("CARGO_PKG_VERSION"));
/// Longest URL accepted, in bytes.
const MAX_URL_BYTES: usize = 8 * 1024;

/// Whether `ip` is an address on the public internet. Refused, with
/// IPv4-mapped (`::ffff:a.b.c.d`), IPv4-compatible (`::a.b.c.d`), NAT64
/// (`64:ff9b::/96`) and 6to4 (`2002::/16`) forms of the IPv4 ranges
/// classified by the address they embed:
///
/// - IPv4: `0.0.0.0/8`, `10.0.0.0/8`, `100.64.0.0/10` (shared, CGNAT),
///   `127.0.0.0/8`, `169.254.0.0/16` (link-local, cloud metadata),
///   `172.16.0.0/12`, `192.0.0.0/24`, `192.0.2.0/24`, `192.168.0.0/16`,
///   `198.18.0.0/15`, `198.51.100.0/24`, `203.0.113.0/24`, `224.0.0.0/4`
///   (multicast) and `240.0.0.0/4` (reserved, broadcast);
/// - IPv6: `::`, `::1`, `100::/64`, `64:ff9b:1::/48`, `2001::/32` (Teredo),
///   `2001:db8::/32`, `fc00::/7` (unique-local), `fe80::/10` (link-local),
///   `fec0::/10` (site-local) and `ff00::/8` (multicast).
pub fn is_public_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => is_public_v6(ip),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    let private = a == 0
        || a == 10
        || a == 127
        || (a == 100 && (64..128).contains(&b))
        || (a == 169 && b == 254)
        || (a == 172 && (16..32).contains(&b))
        || (a == 192 && b == 0 && (c == 0 || c == 2))
        || (a == 192 && b == 168)
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || a >= 224;
    !private
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    let segments = ip.segments();
    let embedded = |high: usize| {
        let [a, b] = segments[high].to_be_bytes();
        let [c, d] = segments[high + 1].to_be_bytes();
        Ipv4Addr::new(a, b, c, d)
    };
    if ip.is_unspecified() || ip.is_loopback() {
        return false;
    }
    match segments {
        // IPv4-compatible (deprecated) and IPv4-mapped.
        [0, 0, 0, 0, 0, 0, _, _] | [0, 0, 0, 0, 0, 0xffff, _, _] => is_public_v4(embedded(6)),
        // IPv4-translated (`::ffff:0:a.b.c.d`).
        [0, 0, 0, 0, 0xffff, 0, _, _] => is_public_v4(embedded(6)),
        // NAT64 well-known prefix.
        [0x64, 0xff9b, 0, 0, 0, 0, _, _] => is_public_v4(embedded(6)),
        // NAT64 local use.
        [0x64, 0xff9b, 1, ..] => false,
        // Discard-only.
        [0x100, 0, 0, 0, ..] => false,
        // Teredo and documentation.
        [0x2001, 0, ..] | [0x2001, 0xdb8, ..] => false,
        // 6to4 carries an IPv4 address in bits 16 to 48.
        [0x2002, ..] => is_public_v4(embedded(1)),
        [first, ..] => {
            let unique_local = first & 0xfe00 == 0xfc00;
            let link_local = first & 0xffc0 == 0xfe80;
            let site_local = first & 0xffc0 == 0xfec0;
            let multicast = first & 0xff00 == 0xff00;
            !(unique_local || link_local || site_local || multicast)
        }
    }
}

/// A successful reply of [`WebFetcher`].
#[derive(Debug, Clone)]
pub struct FetchedPage {
    /// The URL that answered, after redirects.
    pub url: String,
    /// The status code, in the 2xx range.
    pub status: u16,
    /// The media type of `content-type`, lowercase and without parameters,
    /// such as `text/html`; `None` when the server sent none.
    pub content_type: Option<String>,
    /// The body.
    pub body: Vec<u8>,
}

/// Fetches untrusted URLs without reaching private networks; see the
/// [module documentation](self) for what it checks. Cloning is cheap and
/// shares the connection pool and per-host limits.
///
/// ```no_run
/// # async fn demo() -> langchain_core::Result<()> {
/// use std::time::Duration;
/// use langchain_community::document_loaders::WebFetcher;
///
/// let fetcher = WebFetcher::builder()
///     .user_agent("my-bot/1.0")
///     .per_host_concurrency(2)
///     .per_host_delay(Duration::from_millis(500))
///     .build()?;
/// let page = fetcher.fetch("https://example.com/").await?;
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct WebFetcher {
    client: Client,
    settings: Arc<Settings>,
    gate: Arc<HostGate>,
}

struct Settings {
    allow_private_network: bool,
    allow_https_downgrade: bool,
    max_redirects: usize,
    timeout: Duration,
    max_bytes: usize,
    content_types: Vec<String>,
}

impl fmt::Debug for WebFetcher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let settings = &self.settings;
        f.debug_struct("WebFetcher")
            .field("allow_private_network", &settings.allow_private_network)
            .field("allow_https_downgrade", &settings.allow_https_downgrade)
            .field("max_redirects", &settings.max_redirects)
            .field("timeout", &settings.timeout)
            .field("max_bytes", &settings.max_bytes)
            .field("content_types", &settings.content_types)
            .field("per_host_concurrency", &self.gate.concurrency)
            .field("per_host_delay", &self.gate.delay)
            .finish()
    }
}

/// Settings of a [`WebFetcher`]; start with [`WebFetcher::builder`].
#[derive(Debug, Clone)]
pub struct WebFetcherBuilder {
    allow_private_network: bool,
    allow_https_downgrade: bool,
    max_redirects: usize,
    timeout: Duration,
    connect_timeout: Duration,
    max_bytes: usize,
    content_types: Vec<String>,
    user_agent: String,
    per_host_concurrency: Option<usize>,
    per_host_delay: Option<Duration>,
    lookup: Lookup,
}

impl Default for WebFetcherBuilder {
    fn default() -> Self {
        Self {
            allow_private_network: false,
            allow_https_downgrade: false,
            max_redirects: 5,
            timeout: Duration::from_secs(30),
            connect_timeout: Duration::from_secs(10),
            max_bytes: 10 * 1024 * 1024,
            content_types: DEFAULT_CONTENT_TYPES.iter().map(|t| (*t).to_owned()).collect(),
            user_agent: DEFAULT_USER_AGENT.to_owned(),
            per_host_concurrency: None,
            per_host_delay: None,
            lookup: Lookup::System,
        }
    }
}

impl WebFetcherBuilder {
    /// Allows loopback, private, link-local and other non-public addresses
    /// (`false` by default). Only for trusted URLs on networks you control,
    /// or local test servers: pages can then make the loader read internal
    /// services, such as cloud metadata endpoints.
    #[must_use]
    pub fn allow_private_network(mut self, allow: bool) -> Self {
        self.allow_private_network = allow;
        self
    }

    /// Follows redirects from `https` to `http` (`false` by default; from
    /// `http` to `https` is always allowed).
    #[must_use]
    pub fn allow_https_downgrade(mut self, allow: bool) -> Self {
        self.allow_https_downgrade = allow;
        self
    }

    /// Most redirects followed for one fetch (5 by default; 0 refuses
    /// every redirect).
    #[must_use]
    pub fn max_redirects(mut self, max: usize) -> Self {
        self.max_redirects = max.min(20);
        self
    }

    /// Deadline of one fetch, redirects and body included (30 seconds by
    /// default).
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Deadline for connecting (10 seconds by default).
    #[must_use]
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    /// Largest body read, in bytes (10 MiB by default).
    #[must_use]
    pub fn max_bytes(mut self, max: usize) -> Self {
        self.max_bytes = max;
        self
    }

    /// The media types [`WebFetcher::fetch`] accepts, such as `text/html`;
    /// `type/*` accepts a whole type and `*/*` anything. Replies without a
    /// `content-type` are accepted. By default HTML, XHTML, plain text,
    /// Markdown and XML.
    #[must_use]
    pub fn content_types<I, S>(mut self, types: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.content_types = types.into_iter().map(|t| t.into().to_ascii_lowercase()).collect();
        self
    }

    /// The `user-agent` header (`langchain-rust/<version>` by default).
    #[must_use]
    pub fn user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// Most requests in flight to one host (unlimited by default).
    #[must_use]
    pub fn per_host_concurrency(mut self, max: usize) -> Self {
        self.per_host_concurrency = Some(max.max(1));
        self
    }

    /// Least time between the starts of two requests to one host (none by
    /// default), for polite crawling.
    #[must_use]
    pub fn per_host_delay(mut self, delay: Duration) -> Self {
        self.per_host_delay = Some(delay);
        self
    }

    /// Answers DNS queries from a fixed table, for tests.
    #[cfg(test)]
    fn fixed_dns(mut self, table: &[(&str, IpAddr)]) -> Self {
        let table = table.iter().map(|(host, ip)| ((*host).to_owned(), *ip)).collect();
        self.lookup = Lookup::Fixed(Arc::new(table));
        self
    }

    /// Creates the fetcher.
    pub fn build(self) -> Result<WebFetcher> {
        let resolver =
            GuardedResolver { allow_private: self.allow_private_network, lookup: self.lookup };
        let client = Client::builder()
            .redirect(redirect::Policy::none())
            .no_proxy()
            .connect_timeout(self.connect_timeout)
            .user_agent(self.user_agent)
            .dns_resolver(resolver)
            .build()
            .map_err(|error| Error::Config(format!("cannot create the web client: {error}")))?;
        let settings = Settings {
            allow_private_network: self.allow_private_network,
            allow_https_downgrade: self.allow_https_downgrade,
            max_redirects: self.max_redirects,
            timeout: self.timeout,
            max_bytes: self.max_bytes,
            content_types: self.content_types,
        };
        let gate = HostGate {
            concurrency: self.per_host_concurrency,
            delay: self.per_host_delay,
            hosts: Mutex::new(HashMap::new()),
        };
        Ok(WebFetcher { client, settings: Arc::new(settings), gate: Arc::new(gate) })
    }
}

impl WebFetcher {
    /// A fetcher with the default settings.
    pub fn new() -> Result<Self> {
        WebFetcherBuilder::default().build()
    }

    /// Settings to change before [`build`](WebFetcherBuilder::build).
    pub fn builder() -> WebFetcherBuilder {
        WebFetcherBuilder::default()
    }

    /// Largest body read, in bytes.
    pub fn max_bytes(&self) -> usize {
        self.settings.max_bytes
    }

    /// Fetches `url` with a GET, accepting the configured content types.
    pub async fn fetch(&self, url: &str) -> Result<FetchedPage> {
        let types: Vec<&str> = self.settings.content_types.iter().map(String::as_str).collect();
        self.fetch_accepting(url, &types).await
    }

    /// Fetches `url` with a GET, accepting the media types `content_types`
    /// (see [`WebFetcherBuilder::content_types`]) instead of the configured
    /// ones.
    pub async fn fetch_accepting(&self, url: &str, content_types: &[&str]) -> Result<FetchedPage> {
        let url = check_url(url, self.settings.allow_private_network)?;
        let timeout = self.settings.timeout;
        tokio::time::timeout(timeout, self.follow(url, content_types))
            .await
            .unwrap_or(Err(Error::Timeout(timeout)))
    }

    async fn follow(&self, mut url: Url, content_types: &[&str]) -> Result<FetchedPage> {
        let mut redirects = 0;
        loop {
            let _permit = self.gate.enter(&host_key(&url)).await;
            let response = self
                .client
                .get(url.clone())
                .send()
                .await
                .map_err(|error| transport_error(&error, &url))?;
            let status = response.status();
            let location = response.headers().get(LOCATION).map(|value| value.as_bytes().to_vec());
            if status.is_redirection()
                && let Some(location) = location
            {
                if redirects >= self.settings.max_redirects {
                    return Err(Error::LimitExceeded(format!(
                        "{} redirected more than {} times",
                        redact(&url),
                        self.settings.max_redirects
                    )));
                }
                url = next_hop(&url, &location, &self.settings)?;
                redirects += 1;
                continue;
            }
            if !status.is_success() {
                let code = status.as_u16();
                return Err(Error::Provider {
                    provider: PROVIDER.to_owned(),
                    status: Some(code),
                    message: format!("GET {} failed", redact(&url)),
                    retryable: matches!(code, 408 | 429 | 500..),
                    retry_after: None,
                });
            }
            let content_type = media_type(&response);
            if let Some(found) = &content_type
                && !accepts(content_types, found)
            {
                return Err(Error::InvalidInput(format!(
                    "{} has the content type {found}, not one of {}",
                    redact(&url),
                    content_types.join(", ")
                )));
            }
            let body = read_body(response, self.settings.max_bytes, &url).await?;
            return Ok(FetchedPage {
                url: url.to_string(),
                status: status.as_u16(),
                content_type,
                body,
            });
        }
    }
}

/// Parses `text` and checks the scheme, credentials and, for addresses
/// written as the host, the address.
fn check_url(text: &str, allow_private: bool) -> Result<Url> {
    if text.len() > MAX_URL_BYTES {
        return Err(Error::InvalidInput(format!("a URL is longer than {MAX_URL_BYTES} bytes")));
    }
    // The URL itself stays out of this error: it may hold credentials.
    let url = Url::parse(text.trim())
        .map_err(|error| Error::InvalidInput(format!("not a valid URL: {error}")))?;
    check_parsed(url, allow_private)
}

fn check_parsed(url: Url, allow_private: bool) -> Result<Url> {
    if !matches!(url.scheme(), "http" | "https") {
        return Err(Error::InvalidInput(format!(
            "only http and https URLs can be fetched, not {}:",
            url.scheme()
        )));
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err(Error::InvalidInput("URLs with credentials are not fetched".into()));
    }
    let ip = match url.host() {
        Some(Host::Ipv4(ip)) => Some(IpAddr::V4(ip)),
        Some(Host::Ipv6(ip)) => Some(IpAddr::V6(ip)),
        Some(Host::Domain(_)) => None,
        None => return Err(Error::InvalidInput("the URL has no host".into())),
    };
    if let Some(ip) = ip
        && !allow_private
        && !is_public_ip(ip)
    {
        return Err(blocked(&url_host(&url), ip));
    }
    Ok(url)
}

/// The URL a redirect from `from` to `location` leads to, checked like the
/// first one.
fn next_hop(from: &Url, location: &[u8], settings: &Settings) -> Result<Url> {
    let location = std::str::from_utf8(location)
        .map_err(|_| Error::InvalidInput(format!("{} redirected to a bad URL", redact(from))))?;
    let next = from
        .join(location.trim())
        .map_err(|_| Error::InvalidInput(format!("{} redirected to a bad URL", redact(from))))?;
    if from.scheme() == "https" && next.scheme() == "http" && !settings.allow_https_downgrade {
        return Err(Error::InvalidInput(format!(
            "{} redirected from https to http, which is not allowed",
            redact(from)
        )));
    }
    check_parsed(next, settings.allow_private_network)
}

fn url_host(url: &Url) -> String {
    url.host_str().unwrap_or_default().to_owned()
}

fn host_key(url: &Url) -> String {
    format!("{}:{}", url_host(url), url.port_or_known_default().unwrap_or_default())
}

/// The URL without credentials, query or fragment, for error text.
fn redact(url: &Url) -> String {
    let mut text = format!("{}://{}", url.scheme(), url_host(url));
    if let Some(port) = url.port() {
        text.push_str(&format!(":{port}"));
    }
    let path = url.path();
    match path.char_indices().nth(200) {
        Some((end, _)) => {
            text.push_str(&path[..end]);
            text.push('…');
        }
        None => text.push_str(path),
    }
    text
}

fn blocked(host: &str, ip: IpAddr) -> Error {
    Error::InvalidInput(format!(
        "refusing to fetch from {host}: {ip} is not a public address \
         (see WebFetcherBuilder::allow_private_network)"
    ))
}

fn media_type(response: &Response) -> Option<String> {
    let value = response.headers().get(CONTENT_TYPE)?.to_str().ok()?;
    let essence = value.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
    (!essence.is_empty()).then_some(essence)
}

/// Whether `found` (a media type) matches one of `accepted`.
fn accepts(accepted: &[&str], found: &str) -> bool {
    accepted.iter().any(|pattern| {
        let pattern = pattern.trim().to_ascii_lowercase();
        pattern == "*/*"
            || pattern == found
            || pattern.strip_suffix("/*").is_some_and(|kind| found.split('/').next() == Some(kind))
    })
}

async fn read_body(mut response: Response, max: usize, url: &Url) -> Result<Vec<u8>> {
    let too_large = || Error::LimitExceeded(format!("{} is larger than {max} bytes", redact(url)));
    if response.content_length().is_some_and(|length| length > max as u64) {
        return Err(too_large());
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|error| transport_error(&error, url))? {
        if body.len() + chunk.len() > max {
            return Err(too_large());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

/// A failed request: the fetcher's own refusal when the resolver blocked the
/// host, else a transport error without the URL's query.
fn transport_error(error: &reqwest::Error, url: &Url) -> Error {
    let mut source: Option<&(dyn StdError + 'static)> = error.source();
    let mut causes = Vec::new();
    while let Some(cause) = source {
        if let Some(refused) = cause.downcast_ref::<Refused>() {
            return Error::InvalidInput(refused.to_string());
        }
        causes.push(cause.to_string());
        source = cause.source();
    }
    let kind = if error.is_timeout() {
        "timed out"
    } else if error.is_connect() {
        "could not connect"
    } else {
        "failed"
    };
    let mut message = format!("GET {} {kind}", redact(url));
    for cause in causes {
        message.push_str(": ");
        message.push_str(&cause);
    }
    Error::Transport { message, retryable: error.is_connect() || error.is_timeout() }
}

/// Why the resolver refused a host.
#[derive(Debug)]
struct Refused(String);

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl StdError for Refused {}

/// Where host names are looked up.
#[derive(Debug, Clone)]
enum Lookup {
    /// The operating system's resolver.
    System,
    /// A fixed table, for tests.
    #[cfg(test)]
    Fixed(Arc<HashMap<String, IpAddr>>),
}

impl Lookup {
    async fn lookup(&self, host: &str) -> std::io::Result<Vec<IpAddr>> {
        match self {
            Self::System => {
                let addresses = tokio::net::lookup_host((host, 0)).await?;
                Ok(addresses.map(|address| address.ip()).collect())
            }
            #[cfg(test)]
            Self::Fixed(table) => Ok(table.get(host).copied().into_iter().collect()),
        }
    }
}

/// The resolver of the fetcher's connections: it drops addresses that are
/// not public, so the connection only reaches addresses that were checked.
struct GuardedResolver {
    allow_private: bool,
    lookup: Lookup,
}

impl Resolve for GuardedResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_owned();
        let allow_private = self.allow_private;
        let lookup = self.lookup.clone();
        Box::pin(async move {
            let found = lookup.lookup(&host).await?;
            let Some(first) = found.first().copied() else {
                return Err(Box::new(Refused(format!("{host} has no addresses")))
                    as Box<dyn StdError + Send + Sync>);
            };
            let allowed: Vec<SocketAddr> = found
                .into_iter()
                .filter(|ip| allow_private || is_public_ip(*ip))
                .map(|ip| SocketAddr::new(ip, 0))
                .collect();
            if allowed.is_empty() {
                let refused = match blocked(&host, first) {
                    Error::InvalidInput(message) => message,
                    other => other.to_string(),
                };
                return Err(Box::new(Refused(refused)) as Box<dyn StdError + Send + Sync>);
            }
            Ok(Box::new(allowed.into_iter()) as Addrs)
        })
    }
}

/// Per-host limits: requests in flight and spacing of their starts.
struct HostGate {
    concurrency: Option<usize>,
    delay: Option<Duration>,
    hosts: Mutex<HashMap<String, HostSlot>>,
}

struct HostSlot {
    permits: Option<Arc<Semaphore>>,
    next_start: Option<Instant>,
}

impl HostGate {
    /// Waits for a turn at `host`; the permit ends the turn when dropped.
    async fn enter(&self, host: &str) -> Option<OwnedSemaphorePermit> {
        if self.concurrency.is_none() && self.delay.is_none() {
            return None;
        }
        let semaphore = self.with_slot(host, |slot| slot.permits.clone());
        let permit = match semaphore {
            Some(semaphore) => semaphore.acquire_owned().await.ok(),
            None => None,
        };
        if let Some(delay) = self.delay {
            let wait = self.with_slot(host, |slot| {
                let now = Instant::now();
                let start = slot.next_start.map_or(now, |next| next.max(now));
                slot.next_start = Some(start + delay);
                start - now
            });
            if !wait.is_zero() {
                tokio::time::sleep(wait).await;
            }
        }
        permit
    }

    fn with_slot<T>(&self, host: &str, f: impl FnOnce(&mut HostSlot) -> T) -> T {
        let mut hosts = self.hosts.lock().unwrap_or_else(PoisonError::into_inner);
        let slot = hosts.entry(host.to_owned()).or_insert_with(|| HostSlot {
            permits: self.concurrency.map(|n| Arc::new(Semaphore::new(n))),
            next_start: None,
        });
        f(slot)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn ip(text: &str) -> IpAddr {
        text.parse().unwrap()
    }

    #[test]
    fn classifies_addresses() {
        for private in [
            "0.0.0.0",
            "0.1.2.3",
            "10.0.0.1",
            "100.64.0.1",
            "100.127.255.255",
            "127.0.0.1",
            "127.255.0.1",
            "169.254.169.254",
            "172.16.0.1",
            "172.31.255.255",
            "192.0.0.8",
            "192.0.2.1",
            "192.168.1.1",
            "198.18.0.1",
            "198.51.100.7",
            "203.0.113.9",
            "224.0.0.1",
            "239.255.255.250",
            "240.0.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "::ffff:127.0.0.1",
            "::ffff:169.254.169.254",
            "::ffff:10.0.0.1",
            "::ffff:0:192.168.0.1",
            "::127.0.0.1",
            "64:ff9b::a9fe:a9fe",
            "64:ff9b:1::1",
            "100::1",
            "2001::1",
            "2001:db8::1",
            "2002:7f00:1::",
            "2002:a9fe:a9fe::1",
            "fc00::1",
            "fd12:3456::1",
            "fe80::1",
            "febf::1",
            "fec0::1",
            "ff02::1",
        ] {
            assert!(!is_public_ip(ip(private)), "{private} should not be public");
        }
        for public in [
            "1.1.1.1",
            "8.8.8.8",
            "100.63.255.255",
            "100.128.0.1",
            "172.15.0.1",
            "172.32.0.1",
            "192.0.1.1",
            "192.169.0.1",
            "198.20.0.1",
            "223.255.255.255",
            "::ffff:8.8.8.8",
            "64:ff9b::808:808",
            "2002:808:808::1",
            "2606:4700:4700::1111",
            "2a00:1450:4001::200e",
        ] {
            assert!(is_public_ip(ip(public)), "{public} should be public");
        }
    }

    #[test]
    fn checks_urls() {
        for bad in [
            "ftp://example.com/",
            "file:///etc/passwd",
            "https://user:pw@example.com/",
            "https://user@example.com/",
            "http://127.0.0.1/",
            "http://2130706433/",
            "http://0x7f.1/",
            "http://[::1]/",
            "http://[::ffff:169.254.169.254]/",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.1.2.3:8080/",
            "http://0.0.0.0/",
            "not a url",
        ] {
            assert!(check_url(bad, false).is_err(), "{bad}");
        }
        assert!(check_url("https://example.com/a?b#c", false).is_ok());
        assert!(check_url("http://93.184.216.34/", false).is_ok());
        assert!(check_url("http://127.0.0.1:8080/", true).is_ok());
        let long = format!("https://example.com/{}", "a".repeat(MAX_URL_BYTES));
        assert!(check_url(&long, false).is_err());
    }

    fn settings(allow_private: bool, allow_downgrade: bool) -> Settings {
        Settings {
            allow_private_network: allow_private,
            allow_https_downgrade: allow_downgrade,
            max_redirects: 5,
            timeout: Duration::from_secs(1),
            max_bytes: 1024,
            content_types: Vec::new(),
        }
    }

    #[test]
    fn rechecks_every_redirect() {
        let from = Url::parse("https://example.com/a/b").unwrap();
        let strict = settings(false, false);
        let hop =
            |location: &str, settings: &Settings| next_hop(&from, location.as_bytes(), settings);
        assert_eq!(hop("c?d=1", &strict).unwrap().as_str(), "https://example.com/a/c?d=1");
        assert_eq!(hop("//other.org/x", &strict).unwrap().as_str(), "https://other.org/x");
        for refused in [
            "http://169.254.169.254/latest/meta-data/",
            "https://127.0.0.1/",
            "https://[::ffff:127.0.0.1]/",
            "https://[fd00::1]/",
            "file:///etc/passwd",
            "https://u:p@example.com/",
            "http://example.com/",
        ] {
            assert!(hop(refused, &strict).is_err(), "{refused}");
        }
        let error = hop("https://169.254.169.254/", &strict).unwrap_err().to_string();
        assert!(error.contains("not a public address"), "{error}");
        // Downgrades only when allowed; private hops only when allowed.
        assert!(hop("http://example.com/", &settings(false, true)).is_ok());
        assert!(hop("https://127.0.0.1/", &settings(true, false)).is_ok());
        // Upgrades are fine.
        let plain = Url::parse("http://example.com/").unwrap();
        assert!(next_hop(&plain, b"https://example.com/", &strict).is_ok());
    }

    #[test]
    fn matches_content_types_and_redacts() {
        assert!(accepts(&["text/html"], "text/html"));
        assert!(accepts(&["text/*"], "text/plain"));
        assert!(accepts(&["*/*"], "image/png"));
        assert!(!accepts(&["text/html"], "application/json"));
        assert!(!accepts(&["text/*"], "textual/x"));
        let url = Url::parse("https://example.com:8443/path?token=secret#frag").unwrap();
        assert_eq!(redact(&url), "https://example.com:8443/path");
    }

    #[tokio::test]
    async fn resolved_names_must_be_public() {
        // `rebind.test` resolves to the metadata address and `local.test`
        // to loopback: neither is connected to.
        let fetcher = WebFetcher::builder()
            .fixed_dns(&[
                ("rebind.test", ip("169.254.169.254")),
                ("local.test", ip("127.0.0.1")),
                ("mapped.test", ip("::ffff:10.0.0.1")),
            ])
            .connect_timeout(Duration::from_secs(2))
            .build()
            .unwrap();
        for url in ["http://rebind.test/", "http://local.test:1/", "http://mapped.test/"] {
            let error = fetcher.fetch(url).await.unwrap_err();
            assert!(matches!(error, Error::InvalidInput(_)), "{url}: {error:?}");
            assert!(error.to_string().contains("not a public address"), "{error}");
        }
        let missing = fetcher.fetch("http://unknown.test/").await.unwrap_err();
        assert!(missing.to_string().contains("no addresses"), "{missing}");
    }

    #[tokio::test]
    async fn gate_spaces_requests_to_a_host() {
        let gate = HostGate {
            concurrency: Some(1),
            delay: Some(Duration::from_millis(50)),
            hosts: Mutex::new(HashMap::new()),
        };
        let started = Instant::now();
        drop(gate.enter("a:80").await);
        drop(gate.enter("a:80").await);
        drop(gate.enter("b:80").await);
        let elapsed = started.elapsed();
        assert!(elapsed >= Duration::from_millis(50), "{elapsed:?}");
        assert!(elapsed < Duration::from_millis(1000), "{elapsed:?}");
    }
}
