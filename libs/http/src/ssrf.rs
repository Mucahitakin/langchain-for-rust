//! SSRF protection, LangChain's `langchain_core._security`: a policy of
//! blocked addresses and hostnames, URL validation, and a client that
//! resolves names itself and connects only to addresses that pass.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use langchain_core::{Error, Result};
use reqwest::Client;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect;

/// IPv4 ranges blocked by `block_private_ips`, `_BLOCKED_IPV4_NETWORKS`.
const BLOCKED_IPV4: &[([u8; 4], u8)] = &[
    ([10, 0, 0, 0], 8),
    ([172, 16, 0, 0], 12),
    ([192, 168, 0, 0], 16),
    ([127, 0, 0, 0], 8),
    ([169, 254, 0, 0], 16),
    ([0, 0, 0, 0], 8),
    ([100, 64, 0, 0], 10),
    ([192, 0, 0, 0], 24),
    ([192, 0, 2, 0], 24),
    ([198, 18, 0, 0], 15),
    ([198, 51, 100, 0], 24),
    ([203, 0, 113, 0], 24),
    ([224, 0, 0, 0], 4),
    ([240, 0, 0, 0], 4),
    ([255, 255, 255, 255], 32),
];

/// IPv6 ranges blocked by `block_private_ips`, `_BLOCKED_IPV6_NETWORKS`.
const BLOCKED_IPV6: &[(u128, u8)] = &[
    (1, 128),
    (0xfc00 << 112, 7),
    (0xfe80 << 112, 10),
    (0xff00 << 112, 8),
    (0xffff << 32, 96),
    (0, 96),
    (0x0064_ff9b << 96, 96),
    ((0x0064_ff9b << 96) | (1 << 80), 48),
];

/// `_CLOUD_METADATA_IPS`.
const CLOUD_METADATA_IPS: &[&str] = &[
    "169.254.169.254",
    "169.254.170.2",
    "169.254.170.23",
    "100.100.100.200",
    "fd00:ec2::254",
    "fd00:ec2::23",
    "fe80::a9fe:a9fe",
];

/// `_CLOUD_METADATA_HOSTNAMES`.
const CLOUD_METADATA_HOSTNAMES: &[&str] =
    &["metadata.google.internal", "metadata.amazonaws.com", "metadata", "instance-data"];

/// `_LOCALHOST_NAMES`.
const LOCALHOST_NAMES: &[&str] = &["localhost", "localhost.localdomain", "host.docker.internal"];

/// `_K8S_SUFFIX`.
const K8S_SUFFIX: &str = ".svc.cluster.local";

/// A blocked network, `ipaddress.IPv4Network` or `IPv6Network`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IpNetwork {
    /// The network address.
    pub address: IpAddr,
    /// The prefix length.
    pub prefix: u8,
}

impl IpNetwork {
    /// Whether `ip` is in the network; addresses of the other family never
    /// are.
    pub fn contains(&self, ip: IpAddr) -> bool {
        match (self.address, ip) {
            (IpAddr::V4(net), IpAddr::V4(ip)) => {
                in_network(u128::from(net.to_bits()), u128::from(ip.to_bits()), self.prefix, 32)
            }
            (IpAddr::V6(net), IpAddr::V6(ip)) => {
                in_network(net.to_bits(), ip.to_bits(), self.prefix, 128)
            }
            _ => false,
        }
    }
}

fn in_network(net: u128, ip: u128, prefix: u8, bits: u32) -> bool {
    let prefix = u32::from(prefix).min(bits);
    if prefix == 0 {
        return true;
    }
    let shift = bits - prefix;
    (net >> shift) == (ip >> shift)
}

/// LangChain's `SSRFPolicy`: which URLs and addresses are considered safe.
/// The default is `DEFAULT_SSRF_POLICY`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SsrfPolicy {
    /// Schemes that may be fetched.
    pub allowed_schemes: Vec<String>,
    /// Blocks private, loopback, link-local and other special ranges.
    pub block_private_ips: bool,
    /// Blocks loopback addresses and localhost names.
    pub block_localhost: bool,
    /// Blocks cloud metadata endpoints.
    pub block_cloud_metadata: bool,
    /// Blocks Kubernetes internal names (`*.svc.cluster.local`).
    pub block_k8s_internal: bool,
    /// Hosts allowed without any check.
    pub allowed_hosts: Vec<String>,
    /// More blocked networks.
    pub additional_blocked_cidrs: Vec<IpNetwork>,
}

impl Default for SsrfPolicy {
    fn default() -> Self {
        Self {
            allowed_schemes: vec!["http".into(), "https".into()],
            block_private_ips: true,
            block_localhost: true,
            block_cloud_metadata: true,
            block_k8s_internal: true,
            allowed_hosts: Vec::new(),
            additional_blocked_cidrs: Vec::new(),
        }
    }
}

impl SsrfPolicy {
    /// `_effective_allowed_hosts`: `allowed_hosts`, with `localhost` and
    /// `testserver` when `LANGCHAIN_ENV` starts with `local`.
    fn effective_allowed_hosts(&self) -> Vec<String> {
        let mut hosts: Vec<String> = self.allowed_hosts.iter().map(|h| h.to_lowercase()).collect();
        if std::env::var("LANGCHAIN_ENV").is_ok_and(|v| v.starts_with("local")) {
            hosts.extend(["localhost".to_owned(), "testserver".to_owned()]);
        }
        hosts
    }

    fn allows_host(&self, hostname: &str) -> bool {
        let lower = hostname.to_lowercase();
        self.effective_allowed_hosts().contains(&lower)
    }
}

/// `SSRFBlockedError(reason)`.
fn blocked(reason: &str) -> Error {
    Error::InvalidInput(format!("SSRF blocked: {reason}"))
}

/// `_extract_embedded_ipv4`: the IPv4 address in an IPv4-mapped,
/// NAT64 or IPv4-compatible IPv6 address.
fn embedded_ipv4(addr: Ipv6Addr) -> Option<Ipv4Addr> {
    let bits = addr.to_bits();
    if bits >> 32 == 0xffff {
        return addr.to_ipv4_mapped();
    }
    let nat64 = in_network(0x0064_ff9b << 96, bits, 96, 128)
        || in_network((0x0064_ff9b << 96) | (1 << 80), bits, 48, 128);
    let low = u32::try_from(bits & 0xffff_ffff).unwrap_or_default();
    if nat64 {
        return Some(Ipv4Addr::from_bits(low));
    }
    if bits >> 32 == 0 && bits > 1 {
        return Some(Ipv4Addr::from_bits(low));
    }
    None
}

/// `_ip_in_blocked_networks`: why `addr` is blocked, if it is.
fn blocked_reason(addr: IpAddr, policy: &SsrfPolicy) -> Option<&'static str> {
    match addr {
        IpAddr::V4(ip) => {
            let bits = u128::from(ip.to_bits());
            if policy.block_private_ips
                && BLOCKED_IPV4.iter().any(|(net, prefix)| {
                    in_network(u128::from(Ipv4Addr::from(*net).to_bits()), bits, *prefix, 32)
                })
            {
                return Some("private IP range");
            }
        }
        IpAddr::V6(ip) => {
            let bits = ip.to_bits();
            if policy.block_private_ips
                && BLOCKED_IPV6.iter().any(|(net, prefix)| in_network(*net, bits, *prefix, 128))
            {
                return Some("private IP range");
            }
        }
    }
    if policy.additional_blocked_cidrs.iter().any(|net| net.contains(addr)) {
        return Some("blocked CIDR");
    }
    if policy.block_localhost {
        match addr {
            IpAddr::V4(ip) if ip.octets()[0] == 127 || ip.octets()[0] == 0 => {
                return Some("localhost address");
            }
            IpAddr::V6(ip) if ip == Ipv6Addr::LOCALHOST => return Some("localhost address"),
            _ => {}
        }
    }
    if policy.block_cloud_metadata {
        let listed =
            CLOUD_METADATA_IPS.iter().any(|s| s.parse::<IpAddr>().is_ok_and(|ip| ip == addr));
        let link_local = matches!(addr, IpAddr::V4(ip) if ip.octets()[..2] == [169, 254]);
        if listed || link_local {
            return Some("cloud metadata endpoint");
        }
    }
    None
}

/// `validate_resolved_ip`: an error when `ip` is blocked. Addresses with an
/// embedded IPv4 address are judged by it.
///
/// # Errors
///
/// `SSRF blocked: {reason}`.
pub fn validate_resolved_ip(ip: IpAddr, policy: &SsrfPolicy) -> Result<()> {
    let addr = match ip {
        IpAddr::V6(v6) => embedded_ipv4(v6).map_or(ip, IpAddr::V4),
        IpAddr::V4(_) => ip,
    };
    blocked_reason(addr, policy).map_or(Ok(()), |reason| Err(blocked(reason)))
}

/// `validate_hostname`: an error when `hostname` names localhost, a cloud
/// metadata service or a Kubernetes internal service.
///
/// # Errors
///
/// `SSRF blocked: {reason}`.
pub fn validate_hostname(hostname: &str, policy: &SsrfPolicy) -> Result<()> {
    let lower = hostname.to_lowercase();
    if policy.block_localhost && LOCALHOST_NAMES.contains(&lower.as_str()) {
        return Err(blocked("localhost address"));
    }
    if policy.block_cloud_metadata && CLOUD_METADATA_HOSTNAMES.contains(&lower.as_str()) {
        return Err(blocked("cloud metadata endpoint"));
    }
    if policy.block_k8s_internal && lower.ends_with(K8S_SUFFIX) {
        return Err(blocked("Kubernetes internal DNS"));
    }
    Ok(())
}

/// The scheme and hostname of `url` as `urllib.parse.urlparse` gives them,
/// the hostname lowercase and without IPv6 brackets.
fn scheme_and_host(url: &str) -> (String, Option<String>) {
    match url::Url::parse(url) {
        Ok(parsed) => {
            let host = match parsed.host() {
                Some(url::Host::Domain(d)) => Some(d.to_lowercase()),
                Some(url::Host::Ipv4(ip)) => Some(ip.to_string()),
                Some(url::Host::Ipv6(ip)) => Some(ip.to_string()),
                None => None,
            }
            .filter(|h| !h.is_empty());
            (parsed.scheme().to_lowercase(), host)
        }
        Err(_) => {
            let scheme = url.split_once(':').map(|(s, _)| s.to_lowercase()).unwrap_or_default();
            (scheme, None)
        }
    }
}

/// `validate_url_sync`: the scheme and hostname checks, without DNS
/// resolution.
///
/// # Errors
///
/// `SSRF blocked: {reason}`.
pub fn validate_url_sync(url: &str, policy: &SsrfPolicy) -> Result<()> {
    let (scheme, host) = scheme_and_host(url);
    if !policy.allowed_schemes.iter().any(|s| s.eq_ignore_ascii_case(&scheme)) {
        return Err(blocked(&format!("scheme '{scheme}' not allowed")));
    }
    let Some(hostname) = host else {
        return Err(blocked("missing hostname"));
    };
    if policy.allows_host(&hostname) {
        return Ok(());
    }
    if let Ok(ip) = hostname.parse::<IpAddr>() {
        return validate_resolved_ip(ip, policy);
    }
    validate_hostname(&hostname, policy)
}

/// `validate_url`: [`validate_url_sync`], then every address the hostname
/// resolves to is validated.
///
/// # Errors
///
/// `SSRF blocked: {reason}`, or `SSRF blocked: DNS resolution failed`.
pub async fn validate_url(url: &str, policy: &SsrfPolicy) -> Result<()> {
    validate_url_sync(url, policy)?;
    let (scheme, host) = scheme_and_host(url);
    let hostname = host.unwrap_or_default();
    if policy.allows_host(&hostname) {
        return Ok(());
    }
    let port = url::Url::parse(url).ok().and_then(|u| u.port()).unwrap_or(if scheme == "https" {
        443
    } else {
        80
    });
    resolve_checked(&hostname, port, policy).await.map(|_| ())
}

/// Resolves `hostname` and validates every address, as `SSRFSafeTransport`
/// does before connecting.
async fn resolve_checked(
    hostname: &str,
    port: u16,
    policy: &SsrfPolicy,
) -> Result<Vec<SocketAddr>> {
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((hostname, port))
        .await
        .map_err(|_| blocked("DNS resolution failed"))?
        .collect();
    if addrs.is_empty() {
        return Err(blocked("DNS resolution returned no results"));
    }
    for addr in &addrs {
        validate_resolved_ip(addr.ip(), policy)?;
    }
    Ok(addrs)
}

/// The resolver of the SSRF-safe client: names are resolved here and only
/// addresses that pass the policy are connected to.
struct SafeResolver(Arc<SsrfPolicy>);

impl Resolve for SafeResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let policy = Arc::clone(&self.0);
        Box::pin(async move {
            let host = name.as_str().to_owned();
            let addrs = if policy.allows_host(&host) {
                tokio::net::lookup_host((host.as_str(), 0)).await?.collect()
            } else {
                resolve_checked(&host, 0, &policy).await?
            };
            let addrs: Addrs = Box::new(addrs.into_iter());
            Ok(addrs)
        })
    }
}

/// Options of an [`ssrf_safe_get`].
#[derive(Debug, Clone)]
pub struct SafeGet {
    /// The whole request's deadline.
    pub timeout: Duration,
    /// The largest body accepted.
    pub max_bytes: usize,
    /// Whether redirects are followed (each hop validated again), up to
    /// `max_redirects`.
    pub follow_redirects: bool,
    /// The most redirects followed.
    pub max_redirects: usize,
}

/// A GET through LangChain's `ssrf_safe_client`, followed by
/// `raise_for_status()`: the URL and every redirect target are validated,
/// names are resolved and every address validated before connecting, and
/// no proxy is used. A status other than 2xx is an error, as in `httpx`.
///
/// # Errors
///
/// `SSRF blocked: …`, transport errors, a status other than 2xx, or a body
/// larger than `options.max_bytes`.
pub async fn ssrf_safe_get(url: &str, policy: &SsrfPolicy, options: &SafeGet) -> Result<Bytes> {
    validate_url_sync(url, policy)?;
    let policy = Arc::new(policy.clone());
    let redirects = if options.follow_redirects {
        let policy = Arc::clone(&policy);
        let max = options.max_redirects;
        redirect::Policy::custom(move |attempt| {
            if attempt.previous().len() > max {
                return attempt.error("Exceeded maximum allowed redirects.");
            }
            match validate_url_sync(attempt.url().as_str(), &policy) {
                Ok(()) => attempt.follow(),
                Err(e) => attempt.error(e.to_string()),
            }
        })
    } else {
        redirect::Policy::none()
    };
    let client = Client::builder()
        .no_proxy()
        .redirect(redirects)
        .timeout(options.timeout)
        .dns_resolver(Arc::new(SafeResolver(Arc::clone(&policy))))
        .build()
        .map_err(crate::error::from_reqwest)?;
    let response = client.get(url).send().await.map_err(crate::error::from_reqwest)?;
    let status = response.status();
    if !status.is_success() {
        return Err(Error::Provider {
            provider: "http".into(),
            status: Some(status.as_u16()),
            message: format!(
                "{} {} for url '{}'",
                status.as_u16(),
                status.canonical_reason().unwrap_or_default(),
                response.url()
            ),
            retryable: false,
            retry_after: None,
        });
    }
    crate::client::read_body(response, options.max_bytes).await.map(bytes::BytesMut::freeze)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(ip: &str) -> Option<String> {
        let ip: IpAddr = ip.parse().ok()?;
        validate_resolved_ip(ip, &SsrfPolicy::default()).err().map(|e| e.to_string())
    }

    #[test]
    fn blocks_private_and_special_addresses() {
        for ip in ["10.1.2.3", "172.31.0.1", "192.168.1.1", "127.0.0.1", "0.1.2.3", "::1"] {
            assert!(check(ip).is_some_and(|e| e.contains("private IP range")), "{ip}");
        }
        assert!(check("8.8.8.8").is_none());
        assert!(check("2001:4860:4860::8888").is_none());
        // Embedded IPv4 addresses are judged by it.
        assert!(check("::ffff:127.0.0.1").is_some());
        assert!(check("::ffff:8.8.8.8").is_none());
        assert!(check("64:ff9b::a00:1").is_some());
        assert!(check("::10.0.0.1").is_some());
        assert!(check("fd00:ec2::254").is_some_and(|e| e.contains("private IP range")));
    }

    #[test]
    fn reasons_follow_the_policy_order() {
        let policy = SsrfPolicy { block_private_ips: false, ..SsrfPolicy::default() };
        let reason = |ip: &str| {
            validate_resolved_ip(ip.parse().unwrap_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED)), &policy)
                .err()
                .map(|e| e.to_string())
        };
        assert_eq!(
            reason("127.0.0.1").as_deref(),
            Some("invalid input: SSRF blocked: localhost address")
        );
        assert_eq!(
            reason("169.254.169.254").as_deref(),
            Some("invalid input: SSRF blocked: cloud metadata endpoint")
        );
        assert_eq!(reason("10.0.0.1"), None);
    }

    #[test]
    fn validates_urls_without_resolving() {
        let policy = SsrfPolicy::default();
        let err = |url: &str| validate_url_sync(url, &policy).err().map(|e| e.to_string());
        assert!(err("ftp://example.com/x").is_some_and(|e| e.contains("scheme 'ftp' not allowed")));
        assert!(err("http://localhost:8080/").is_some_and(|e| e.contains("localhost address")));
        assert!(
            err("http://metadata.google.internal/").is_some_and(|e| e.contains("cloud metadata"))
        );
        assert!(
            err("http://api.default.svc.cluster.local/").is_some_and(|e| e.contains("Kubernetes"))
        );
        assert!(err("http://[::1]/").is_some());
        assert!(err("https://example.com/a.png").is_none());
        let allowed = SsrfPolicy { allowed_hosts: vec!["LOCALHOST".into()], ..policy.clone() };
        assert!(validate_url_sync("http://localhost/", &allowed).is_ok());
    }

    #[test]
    fn networks_contain_their_addresses() {
        let net = IpNetwork { address: IpAddr::V4(Ipv4Addr::new(8, 8, 0, 0)), prefix: 16 };
        assert!(net.contains(IpAddr::V4(Ipv4Addr::new(8, 8, 4, 4))));
        assert!(!net.contains(IpAddr::V4(Ipv4Addr::new(8, 9, 4, 4))));
        assert!(!net.contains(IpAddr::V6(Ipv6Addr::LOCALHOST)));
    }
}

#[cfg(test)]
mod fetch_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use wiremock::matchers::method;
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn options(follow_redirects: bool) -> SafeGet {
        SafeGet {
            timeout: Duration::from_secs(5),
            max_bytes: 16,
            follow_redirects,
            max_redirects: 10,
        }
    }

    #[tokio::test]
    async fn blocks_loopback_unless_allowed() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(b"abc".to_vec()))
            .mount(&server)
            .await;
        let url = format!("{}/img.png", server.uri());
        let error = ssrf_safe_get(&url, &SsrfPolicy::default(), &options(false)).await.unwrap_err();
        assert!(error.to_string().contains("SSRF blocked: private IP range"), "{error}");
        let policy =
            SsrfPolicy { allowed_hosts: vec!["127.0.0.1".into()], ..SsrfPolicy::default() };
        let body = ssrf_safe_get(&url, &policy, &options(false)).await.unwrap();
        assert_eq!(&body[..], b"abc");
        // Nothing was fetched while blocked.
        assert_eq!(server.received_requests().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn redirects_and_large_bodies_fail() {
        let server = MockServer::start().await;
        Mock::given(method("GET"))
            .and(wiremock::matchers::path("/r"))
            .respond_with(ResponseTemplate::new(302).insert_header("location", "/big"))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(wiremock::matchers::path("/big"))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(vec![0_u8; 64]))
            .mount(&server)
            .await;
        let policy =
            SsrfPolicy { allowed_hosts: vec!["127.0.0.1".into()], ..SsrfPolicy::default() };
        let base = server.uri();
        let error =
            ssrf_safe_get(&format!("{base}/r"), &policy, &options(false)).await.unwrap_err();
        assert!(error.to_string().contains("302"), "{error}");
        let error = ssrf_safe_get(&format!("{base}/r"), &policy, &options(true)).await.unwrap_err();
        assert!(error.to_string().contains("larger than 16 bytes"), "{error}");
    }
}
