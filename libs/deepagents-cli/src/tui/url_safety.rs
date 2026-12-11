//! The URL check of approvals, Python's `check_url_safety` and
//! `looks_like_url_key` (`unicode_security.py`).

use std::collections::BTreeSet;

use unicode_general_category::{GeneralCategory, get_general_category};

use crate::tui::text::{detect_dangerous_unicode, summarize_issues};

/// Python's `CONFUSABLES` keys.
const CONFUSABLES: [char; 26] = [
    '\u{0430}', '\u{0435}', '\u{043e}', '\u{0440}', '\u{0441}', '\u{0443}', '\u{0445}', '\u{043d}',
    '\u{0456}', '\u{0458}', '\u{043a}', '\u{0455}', '\u{03b1}', '\u{03b5}', '\u{03bf}', '\u{03c1}',
    '\u{03c7}', '\u{03ba}', '\u{03bd}', '\u{03c4}', '\u{0570}', '\u{0578}', '\u{057d}', '\u{ff41}',
    '\u{ff45}', '\u{ff4f}',
];

/// Python's `URL_ARG_KEYS`.
const URL_ARG_KEYS: [&str; 6] = ["url", "uri", "href", "link", "base_url", "endpoint"];

/// Python's `UrlSafetyResult` without the issue list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UrlSafety {
    /// Nothing suspicious.
    pub safe: bool,
    /// The decoded host when Punycode changed it.
    pub decoded_domain: Option<String>,
    /// Warnings.
    pub warnings: Vec<String>,
}

/// Python's `looks_like_url_key`.
pub fn looks_like_url_key(arg_path: &str) -> bool {
    let key = arg_path.rsplit('.').next().unwrap_or_default();
    let key = key.split('[').next().unwrap_or_default().to_lowercase();
    URL_ARG_KEYS.contains(&key.as_str())
}

/// Python's `format_warning_detail` (two shown).
pub fn format_warning_detail(warnings: &[String]) -> String {
    let mut detail = warnings.iter().take(2).cloned().collect::<Vec<_>>().join("; ");
    if warnings.len() > 2 {
        detail.push_str(&format!("; +{} more", warnings.len() - 2));
    }
    detail
}

/// `urlparse(url).hostname`: lowercased, without user info, port or IPv6
/// brackets.
fn hostname(url: &str) -> Option<String> {
    let rest = match url.find(':') {
        Some(i)
            if url[..i].chars().next().is_some_and(|c| c.is_ascii_alphabetic())
                && url[..i].chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) =>
        {
            &url[i + 1..]
        }
        _ => url,
    };
    let rest = rest.strip_prefix("//")?;
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let netloc = &rest[..end];
    let host = netloc.rsplit_once('@').map_or(netloc, |(_, h)| h);
    let host = if let Some(inner) = host.strip_prefix('[') {
        inner.split(']').next().unwrap_or_default()
    } else {
        host.split(':').next().unwrap_or_default()
    };
    (!host.is_empty()).then(|| host.to_lowercase())
}

fn labels(host: &str) -> Vec<&str> {
    host.split('.').filter(|l| !l.is_empty()).collect()
}

/// Python's `_decode_hostname`.
fn decode_hostname(host: &str) -> (String, Vec<String>) {
    let mut decoded = Vec::new();
    let mut failed = Vec::new();
    for label in labels(host) {
        if let Some(code) = label.strip_prefix("xn--") {
            match idna::punycode::decode_to_string(code) {
                Some(text) if !text.is_empty() => decoded.push(text),
                _ => {
                    decoded.push(label.to_owned());
                    failed.push(label.to_owned());
                }
            }
            continue;
        }
        decoded.push(label.to_owned());
    }
    (decoded.join("."), failed)
}

/// Python's `_is_local_or_ip_hostname`.
fn is_local_or_ip(host: &str) -> bool {
    let host = host.trim().trim_end_matches('.');
    if host.is_empty() {
        return false;
    }
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok()
}

/// Python's `_char_script`, from the character's name and category.
fn char_script(c: char) -> &'static str {
    let name = unicode_names2::name(c).map(|n| n.to_string()).unwrap_or_default();
    if name.contains("FULLWIDTH LATIN") {
        return "Fullwidth";
    }
    for (token, script) in
        [("LATIN", "Latin"), ("CYRILLIC", "Cyrillic"), ("GREEK", "Greek"), ("ARMENIAN", "Armenian")]
    {
        if name.contains(token) {
            return script;
        }
    }
    if ["CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO", "IDEOGRAPHIC"]
        .iter()
        .any(|t| name.contains(t))
    {
        return "EastAsian";
    }
    use GeneralCategory as G;
    match get_general_category(c) {
        G::NonspacingMark | G::SpacingMark | G::EnclosingMark => "Inherited",
        G::DecimalNumber
        | G::LetterNumber
        | G::OtherNumber
        | G::ConnectorPunctuation
        | G::DashPunctuation
        | G::OpenPunctuation
        | G::ClosePunctuation
        | G::InitialPunctuation
        | G::FinalPunctuation
        | G::OtherPunctuation
        | G::MathSymbol
        | G::CurrencySymbol
        | G::ModifierSymbol
        | G::OtherSymbol
        | G::SpaceSeparator
        | G::LineSeparator
        | G::ParagraphSeparator
        | G::Control
        | G::Format
        | G::Surrogate
        | G::PrivateUse
        | G::Unassigned => "Common",
        _ => "Other",
    }
}

fn scripts(label: &str) -> BTreeSet<&'static str> {
    label.chars().map(char_script).filter(|s| !matches!(*s, "Common" | "Inherited")).collect()
}

/// Python's `check_url_safety`.
pub fn check_url_safety(url: &str) -> UrlSafety {
    let mut warnings = Vec::new();
    let mut suspicious = false;
    let issues = detect_dangerous_unicode(url);
    if !issues.is_empty() {
        suspicious = true;
        warnings.push(format!(
            "URL contains hidden Unicode characters ({})",
            summarize_issues(&issues)
        ));
    }
    let Some(host) = hostname(url) else {
        return UrlSafety { safe: !suspicious, decoded_domain: None, warnings };
    };
    let (decoded, failed) = decode_hostname(&host);
    let decoded_domain = (decoded != host).then(|| decoded.clone());
    if let Some(domain) = &decoded_domain {
        warnings.push(format!("Punycode domain decodes to '{domain}'"));
    }
    if !failed.is_empty() {
        suspicious = true;
        warnings.push(format!("Punycode label(s) could not be decoded: {}", failed.join(", ")));
    }
    if is_local_or_ip(&decoded) {
        return UrlSafety { safe: !suspicious, decoded_domain, warnings };
    }
    for label in labels(&decoded) {
        let found = scripts(label);
        if found.len() > 1 {
            suspicious = true;
            let names = found.iter().copied().collect::<Vec<_>>().join(", ");
            warnings.push(format!("Domain label '{label}' mixes scripts ({names})"));
        }
        if label.chars().any(|c| CONFUSABLES.contains(&c)) && found.len() > 1 {
            suspicious = true;
            warnings.push(format!("Domain label '{label}' contains confusable Unicode characters"));
        }
    }
    UrlSafety { safe: !suspicious, decoded_domain, warnings }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_urls_are_safe() {
        assert!(check_url_safety("https://example.com/a?b").safe);
        assert!(check_url_safety("http://localhost:8080").safe);
        assert!(check_url_safety("not a url").safe);
    }

    #[test]
    fn mixed_scripts_warn_like_python() {
        let result = check_url_safety("https://\u{0430}pple.com");
        assert!(!result.safe);
        assert_eq!(
            result.warnings,
            vec![
                "Domain label '\u{0430}pple' mixes scripts (Cyrillic, Latin)".to_owned(),
                "Domain label '\u{0430}pple' contains confusable Unicode characters".to_owned(),
            ]
        );
    }

    #[test]
    fn punycode_is_decoded() {
        let result = check_url_safety("https://xn--pple-43d.com/");
        assert_eq!(result.decoded_domain.as_deref(), Some("\u{0430}pple.com"));
        assert_eq!(result.warnings[0], "Punycode domain decodes to '\u{0430}pple.com'");
        assert!(!result.safe);
    }

    #[test]
    fn url_keys() {
        assert!(looks_like_url_key("url"));
        assert!(looks_like_url_key("request.base_url"));
        assert!(looks_like_url_key("links.href[0]"));
        assert!(!looks_like_url_key("path"));
    }
}
