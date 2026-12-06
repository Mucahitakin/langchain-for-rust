//! Redaction rules for command output, Python's `langchain.agents.middleware._redaction`
//! (`RedactionRule`, the built-in detectors and the four strategies).
//!
//! The detectors and strategies give the same results as Python's, with two
//! differences: match positions are byte offsets, not character offsets, and
//! patterns use the syntax of the [`regex`] crate (no look-around or
//! back-references) instead of Python's `re`.

use std::fmt;
use std::sync::{Arc, LazyLock};

use langchain_core::{Error, Result};
use regex::{Regex, RegexBuilder};

/// Largest compiled size of a custom pattern, so that a pattern cannot use
/// unbounded memory.
const PATTERN_SIZE_LIMIT: usize = 1 << 20;

/// What to do with sensitive values found in output, Python's
/// `RedactionStrategy`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RedactionStrategy {
    /// Withhold the whole output (`"block"`).
    Block,
    /// Replace each value with `[REDACTED_<TYPE>]` (`"redact"`, the default).
    #[default]
    Redact,
    /// Hide most of each value, by type: `user@****.com`,
    /// `****-****-****-1234`, `*.*.*.42`, `**:**:**:**:**:5e`, `[MASKED_URL]`,
    /// otherwise `****` and the last four characters (`"mask"`).
    Mask,
    /// Replace each value with `<type_hash:xxxxxxxx>`, the first eight hex
    /// digits of its SHA-256 (`"hash"`).
    Hash,
}

/// One sensitive value found in a text, Python's `PIIMatch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PiiMatch {
    /// The kind of value, such as `email`.
    pub pii_type: String,
    /// The value as found.
    pub value: String,
    /// Byte offset where it starts.
    pub start: usize,
    /// Byte offset where it ends.
    pub end: usize,
}

impl PiiMatch {
    fn new(pii_type: &str, value: &str, start: usize, end: usize) -> Self {
        Self { pii_type: pii_type.to_owned(), value: value.to_owned(), start, end }
    }
}

/// Found values under [`RedactionStrategy::Block`], Python's
/// `PIIDetectionError`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PiiDetectionError {
    /// The kind of the first value found.
    pub pii_type: String,
    /// Every value found.
    pub matches: Vec<PiiMatch>,
}

impl fmt::Display for PiiDetectionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = self.matches.len();
        write!(f, "Detected {count} instance(s) of {} in text content", self.pii_type)
    }
}

impl std::error::Error for PiiDetectionError {}

/// A function that finds sensitive values, Python's `Detector`.
pub type PiiDetector = Arc<dyn Fn(&str) -> Vec<PiiMatch> + Send + Sync>;

#[derive(Clone)]
enum DetectorSpec {
    Builtin,
    Pattern(String),
    Custom(PiiDetector),
}

/// How one kind of sensitive value is handled, Python's `RedactionRule`.
///
/// Built-in types are `email`, `credit_card` (16 digits, optionally grouped,
/// with a valid check digit), `ip` (IPv4), `mac_address` and `url` (with
/// `http(s)://`, or bare with `www.` or a path). Any other type needs a
/// [`pattern`](Self::pattern) or a [`detector`](Self::detector).
#[derive(Clone)]
pub struct RedactionRule {
    pii_type: String,
    strategy: RedactionStrategy,
    detector: DetectorSpec,
}

impl fmt::Debug for RedactionRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let detector = match &self.detector {
            DetectorSpec::Builtin => "builtin".to_owned(),
            DetectorSpec::Pattern(pattern) => format!("pattern {pattern:?}"),
            DetectorSpec::Custom(_) => "custom".to_owned(),
        };
        f.debug_struct("RedactionRule")
            .field("pii_type", &self.pii_type)
            .field("strategy", &self.strategy)
            .field("detector", &detector)
            .finish()
    }
}

impl RedactionRule {
    /// A rule for this type with [`RedactionStrategy::Redact`] and the built-in
    /// detector of the type.
    pub fn new(pii_type: impl Into<String>) -> Self {
        Self {
            pii_type: pii_type.into(),
            strategy: RedactionStrategy::Redact,
            detector: DetectorSpec::Builtin,
        }
    }

    /// Sets what happens to found values.
    #[must_use]
    pub fn strategy(mut self, strategy: RedactionStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    /// Finds values with this regular expression instead (Python's
    /// `detector="<regex>"`). Its compiled size is limited.
    #[must_use]
    pub fn pattern(mut self, pattern: impl Into<String>) -> Self {
        self.detector = DetectorSpec::Pattern(pattern.into());
        self
    }

    /// Finds values with this function instead (Python's callable
    /// `detector`). Matches with an empty `pii_type` get the rule's type;
    /// positions must be byte offsets on character boundaries.
    #[must_use]
    pub fn detector(
        mut self,
        detector: impl Fn(&str) -> Vec<PiiMatch> + Send + Sync + 'static,
    ) -> Self {
        self.detector = DetectorSpec::Custom(Arc::new(detector));
        self
    }

    /// The type of value.
    pub fn pii_type(&self) -> &str {
        &self.pii_type
    }

    /// Checks the type and compiles the pattern, Python's `resolve`.
    pub(crate) fn resolve(&self) -> Result<ResolvedRule> {
        let pii_type = self.pii_type.clone();
        let detect: PiiDetector = match &self.detector {
            DetectorSpec::Builtin => match builtin(&pii_type) {
                Some(detect) => Arc::new(detect),
                None => {
                    return Err(Error::Config(format!(
                        "Unknown PII type: {pii_type}. Must be one of ['email', 'credit_card', \
                         'ip', 'mac_address', 'url'] or provide a custom detector."
                    )));
                }
            },
            DetectorSpec::Pattern(pattern) => {
                let regex = RegexBuilder::new(pattern)
                    .size_limit(PATTERN_SIZE_LIMIT)
                    .dfa_size_limit(PATTERN_SIZE_LIMIT)
                    .build()
                    .map_err(|e| Error::Config(format!("bad pattern for {pii_type}: {e}")))?;
                let kind = pii_type.clone();
                Arc::new(move |content: &str| {
                    regex
                        .find_iter(content)
                        .map(|found| {
                            PiiMatch::new(&kind, found.as_str(), found.start(), found.end())
                        })
                        .collect()
                })
            }
            DetectorSpec::Custom(detect) => {
                let (detect, kind) = (Arc::clone(detect), pii_type.clone());
                Arc::new(move |content: &str| {
                    let mut found = detect(content);
                    for one in &mut found {
                        if one.pii_type.is_empty() {
                            one.pii_type.clone_from(&kind);
                        }
                    }
                    found
                })
            }
        };
        Ok(ResolvedRule { pii_type, strategy: self.strategy, detect })
    }
}

/// A rule ready to use, Python's `ResolvedRedactionRule`.
#[derive(Clone)]
pub(crate) struct ResolvedRule {
    pub(crate) pii_type: String,
    strategy: RedactionStrategy,
    detect: PiiDetector,
}

impl ResolvedRule {
    /// What to do with found values.
    pub(crate) fn strategy(&self) -> RedactionStrategy {
        self.strategy
    }

    /// The values found in a text, Python's `detector(content)`.
    pub(crate) fn detect(&self, content: &str) -> Vec<PiiMatch> {
        (self.detect)(content)
    }

    /// The changed content and what was found.
    pub(crate) fn apply(
        &self,
        content: &str,
    ) -> std::result::Result<(String, Vec<PiiMatch>), PiiDetectionError> {
        let matches = (self.detect)(content);
        if matches.is_empty() {
            return Ok((content.to_owned(), matches));
        }
        let updated = apply_strategy(content, &matches, self.strategy)?;
        Ok((updated, matches))
    }
}

fn builtin(pii_type: &str) -> Option<fn(&str) -> Vec<PiiMatch>> {
    Some(match pii_type {
        "email" => detect_email,
        "credit_card" => detect_credit_card,
        "ip" => detect_ip,
        "mac_address" => detect_mac_address,
        "url" => detect_url,
        _ => return None,
    })
}

fn compiled(pattern: &str) -> Option<Regex> {
    Regex::new(pattern).ok()
}

static EMAIL: LazyLock<Option<Regex>> =
    LazyLock::new(|| compiled(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"));
static CREDIT_CARD: LazyLock<Option<Regex>> =
    LazyLock::new(|| compiled(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"));
static IPV4: LazyLock<Option<Regex>> =
    LazyLock::new(|| compiled(r"\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b"));
static MAC: LazyLock<Option<Regex>> =
    LazyLock::new(|| compiled(r"\b([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}\b"));
static URL_SCHEME: LazyLock<Option<Regex>> =
    LazyLock::new(|| compiled(r#"https?://[^\s<>"{}|\\^`\[\]]+"#));
static URL_BARE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    compiled(
        r"\b(?:www\.)?[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+(?:/[^\s]*)?",
    )
});

fn find_all(regex: &LazyLock<Option<Regex>>, pii_type: &str, content: &str) -> Vec<PiiMatch> {
    let Some(regex) = regex.as_ref() else { return Vec::new() };
    regex
        .find_iter(content)
        .map(|found| PiiMatch::new(pii_type, found.as_str(), found.start(), found.end()))
        .collect()
}

/// Email addresses, Python's `detect_email`.
pub fn detect_email(content: &str) -> Vec<PiiMatch> {
    find_all(&EMAIL, "email", content)
}

/// Card numbers that pass the Luhn check, Python's `detect_credit_card`.
pub fn detect_credit_card(content: &str) -> Vec<PiiMatch> {
    let mut found = find_all(&CREDIT_CARD, "credit_card", content);
    found.retain(|one| passes_luhn(&one.value));
    found
}

/// IPv4 addresses, Python's `detect_ip`.
pub fn detect_ip(content: &str) -> Vec<PiiMatch> {
    let mut found = find_all(&IPV4, "ip", content);
    found.retain(|one| one.value.parse::<std::net::Ipv4Addr>().is_ok());
    found
}

/// Hardware addresses, Python's `detect_mac_address`.
pub fn detect_mac_address(content: &str) -> Vec<PiiMatch> {
    find_all(&MAC, "mac_address", content)
}

/// The network location of `http://<rest>` as Python's `urlparse` finds it.
fn netloc(rest: &str) -> &str {
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    &rest[..end]
}

/// Web addresses with or without a scheme, Python's `detect_url`.
pub fn detect_url(content: &str) -> Vec<PiiMatch> {
    let mut matches: Vec<PiiMatch> = find_all(&URL_SCHEME, "url", content)
        .into_iter()
        .filter(|one| one.value.split_once("://").is_some_and(|(_, rest)| !netloc(rest).is_empty()))
        .collect();
    for one in find_all(&URL_BARE, "url", content) {
        let (start, end) = (one.start, one.end);
        let overlaps = matches
            .iter()
            .any(|m| (m.start <= start && start < m.end) || (m.start < end && end <= m.end));
        if overlaps {
            continue;
        }
        if one.value.contains('/') || one.value.starts_with("www.") {
            let location = netloc(&one.value);
            if !location.is_empty() && location.contains('.') {
                matches.push(one);
            }
        }
    }
    matches
}

fn passes_luhn(number: &str) -> bool {
    let digits: Vec<u32> = number.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    let checksum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(index, &digit)| {
            if index % 2 == 1 {
                let doubled = digit * 2;
                if doubled > 9 { doubled - 9 } else { doubled }
            } else {
                digit
            }
        })
        .sum();
    checksum.is_multiple_of(10)
}

/// Applies a strategy to the matches in a text, Python's `apply_strategy`.
/// Matches are replaced from the last to the first; one whose offsets do not
/// fit the text (any more) is skipped.
pub fn apply_strategy(
    content: &str,
    matches: &[PiiMatch],
    strategy: RedactionStrategy,
) -> std::result::Result<String, PiiDetectionError> {
    let Some(first) = matches.first() else { return Ok(content.to_owned()) };
    let replace = |one: &PiiMatch| -> String {
        match strategy {
            RedactionStrategy::Redact => format!("[REDACTED_{}]", one.pii_type.to_uppercase()),
            RedactionStrategy::Mask => mask(one),
            RedactionStrategy::Hash | RedactionStrategy::Block => {
                let digest = sha256_hex(one.value.as_bytes());
                format!("<{}_hash:{}>", one.pii_type, &digest[..8])
            }
        }
    };
    if strategy == RedactionStrategy::Block {
        return Err(PiiDetectionError {
            pii_type: first.pii_type.clone(),
            matches: matches.to_vec(),
        });
    }
    let mut sorted: Vec<&PiiMatch> = matches.iter().collect();
    sorted.sort_by_key(|one| std::cmp::Reverse(one.start));
    let mut result = content.to_owned();
    for one in sorted {
        let (Some(before), Some(after)) = (result.get(..one.start), result.get(one.end..)) else {
            continue;
        };
        if one.start > one.end {
            continue;
        }
        result = format!("{before}{}{after}", replace(one));
    }
    Ok(result)
}

fn last_chars(value: &str, count: usize) -> String {
    let total = value.chars().count();
    value.chars().skip(total.saturating_sub(count)).collect()
}

fn mask(one: &PiiMatch) -> String {
    let value = one.value.as_str();
    match one.pii_type.as_str() {
        "email" => {
            let parts: Vec<&str> = value.split('@').collect();
            if let [local, domain] = parts.as_slice() {
                let domain_parts: Vec<&str> = domain.split('.').collect();
                match domain_parts.as_slice() {
                    [.., last] if domain_parts.len() > 1 => format!("{local}@****.{last}"),
                    _ => format!("{local}@****"),
                }
            } else {
                "****".to_owned()
            }
        }
        "credit_card" => {
            let digits: String = value.chars().filter(char::is_ascii_digit).collect();
            let separator = if value.contains('-') {
                "-"
            } else if value.contains(' ') {
                " "
            } else {
                ""
            };
            let last = last_chars(&digits, 4);
            if separator.is_empty() {
                format!("************{last}")
            } else {
                format!("****{separator}****{separator}****{separator}{last}")
            }
        }
        "ip" => {
            let octets: Vec<&str> = value.split('.').collect();
            match octets.as_slice() {
                [_, _, _, last] => format!("*.*.*.{last}"),
                _ => "****".to_owned(),
            }
        }
        "mac_address" => {
            let s = if value.contains(':') { ":" } else { "-" };
            format!("**{s}**{s}**{s}**{s}**{s}{}", last_chars(value, 2))
        }
        "url" => "[MASKED_URL]".to_owned(),
        _ if value.chars().count() > 4 => format!("****{}", last_chars(value, 4)),
        _ => "****".to_owned(),
    }
}

/// SHA-256 of some bytes, as lower-case hex (FIPS 180-4).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bit_len.to_be_bytes());
    for block in message.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (state, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *state = state.wrapping_add(add);
        }
    }
    h.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;

    fn run(rule: RedactionRule, text: &str) -> std::result::Result<String, PiiDetectionError> {
        rule.resolve().unwrap().apply(text).map(|(text, _)| text)
    }

    #[test]
    fn sha256_matches_known_digests() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = vec![b'a'; 1000];
        assert_eq!(
            sha256_hex(&long),
            "41edece42d63e8d9bf515a9ba6932e1c20cbc9f5a5d134645adb5db1b9737ea3"
        );
    }

    #[test]
    fn strategies_match_python() {
        let rule = |t: &str, s| RedactionRule::new(t).strategy(s);
        use RedactionStrategy::*;
        assert_eq!(
            run(rule("email", Redact), "mail a.b@ex.com now").unwrap(),
            "mail [REDACTED_EMAIL] now"
        );
        assert_eq!(run(rule("email", Mask), "a.b@mail.ex.com").unwrap(), "a.b@****.com");
        // hashlib.sha256(b"a.b@ex.com").hexdigest()[:8]
        let hashed = run(rule("email", Hash), "a.b@ex.com").unwrap();
        assert_eq!(hashed, format!("<email_hash:{}>", &sha256_hex(b"a.b@ex.com")[..8]));
        assert_eq!(
            run(rule("credit_card", Mask), "4242-4242-4242-4242").unwrap(),
            "****-****-****-4242"
        );
        assert_eq!(run(rule("credit_card", Mask), "4242424242424242").unwrap(), "************4242");
        assert_eq!(
            run(rule("credit_card", Redact), "4242424242424243").unwrap(),
            "4242424242424243"
        );
        assert_eq!(run(rule("ip", Mask), "at 10.0.0.42.").unwrap(), "at *.*.*.42.");
        assert_eq!(run(rule("ip", Redact), "999.1.1.1 01.2.3.4").unwrap(), "999.1.1.1 01.2.3.4");
        assert_eq!(
            run(rule("mac_address", Mask), "00:1A:2b:3c:4d:5e").unwrap(),
            "**:**:**:**:**:5e"
        );
        assert_eq!(
            run(rule("url", Redact), "see https://a.example/x?y=1 and www.b.org, c.io/p, d.com")
                .unwrap(),
            // The path of a bare URL runs to the next white space, as in Python.
            "see [REDACTED_URL] and [REDACTED_URL], [REDACTED_URL] d.com"
        );
        assert_eq!(run(rule("url", Mask), "http://x.y").unwrap(), "[MASKED_URL]");
        let blocked = run(rule("email", Block), "x a@b.co y a@c.co").unwrap_err();
        assert_eq!(blocked.pii_type, "email");
        assert_eq!(blocked.matches.len(), 2);
        assert_eq!(blocked.to_string(), "Detected 2 instance(s) of email in text content");
    }

    #[test]
    fn custom_rules() {
        assert!(RedactionRule::new("ssn").resolve().is_err());
        let rule = RedactionRule::new("ssn")
            .pattern(r"\d{3}-\d{2}-\d{4}")
            .strategy(RedactionStrategy::Mask);
        assert_eq!(run(rule, "id 123-45-6789").unwrap(), "id ****6789");
        let rule = RedactionRule::new("secret").detector(|text: &str| {
            text.find("hunter2")
                .map(|at| PiiMatch {
                    pii_type: String::new(),
                    value: "hunter2".into(),
                    start: at,
                    end: at + 7,
                })
                .into_iter()
                .collect()
        });
        assert_eq!(run(rule, "pw: hunter2").unwrap(), "pw: [REDACTED_SECRET]");
        assert!(RedactionRule::new("x").pattern("(").resolve().is_err());
    }
}
