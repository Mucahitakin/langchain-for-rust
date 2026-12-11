//! Elements as the `unstructured` library makes them locally, and the
//! modes of langchain's `UnstructuredBaseLoader` that turn them into
//! documents (`single`, `elements`, `paged`).
//!
//! The text classifiers follow `unstructured.partition.text_type`. Its NLTK
//! sentence tokenizer and part-of-speech tagger are not available here:
//! sentences split at `.`, `!` or `?` followed by white space, and a verb
//! is detected from a list of common verbs and the `-ed` / `-ing` endings.

use std::path::Path;

use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// How elements become documents (`mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UnstructuredMode {
    /// One document of every element's text joined by blank lines.
    #[default]
    Single,
    /// One document per element, with the element's metadata.
    Elements,
    /// One document per page.
    Paged,
}

impl UnstructuredMode {
    /// Parses `single`, `elements` or `paged`.
    pub fn parse(mode: &str) -> Result<Self> {
        match mode {
            "single" => Ok(Self::Single),
            "elements" => Ok(Self::Elements),
            "paged" => Ok(Self::Paged),
            other => Err(Error::InvalidInput(format!(
                "Got {other} for `mode`, but should be one of `{{'single', 'elements', 'paged'}}`"
            ))),
        }
    }
}

/// One element: its category, text and metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Element {
    /// `Title`, `NarrativeText`, `ListItem`, `Text`, `Table`, ...
    pub category: &'static str,
    /// The text (`str(element)`).
    pub text: String,
    /// The element metadata (`metadata.to_dict()`).
    pub metadata: Map<String, Value>,
}

impl Element {
    /// An element of `category`.
    pub fn new(category: &'static str, text: impl Into<String>) -> Self {
        Self { category, text: text.into(), metadata: Map::new() }
    }
}

fn is_python_upper(text: &str) -> bool {
    text.chars().any(char::is_uppercase) && !text.chars().any(char::is_lowercase)
}

fn is_python_numeric(text: &str) -> bool {
    !text.is_empty() && text.chars().all(char::is_numeric)
}

fn is_python_title(word: &str) -> bool {
    let mut seen = false;
    let mut previous_cased = false;
    for c in word.chars() {
        if c.is_uppercase() {
            if previous_cased {
                return false;
            }
            previous_cased = true;
            seen = true;
        } else if c.is_lowercase() {
            if !previous_cased {
                return false;
            }
            previous_cased = true;
            seen = true;
        } else {
            previous_cased = false;
        }
    }
    seen
}

fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        current.push(c);
        if matches!(c, '.' | '!' | '?') && chars.peek().is_none_or(|n| n.is_whitespace()) {
            out.push(std::mem::take(&mut current).trim().to_owned());
        }
    }
    if !current.trim().is_empty() {
        out.push(current.trim().to_owned());
    }
    out.retain(|s| !s.is_empty());
    out
}

fn words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '\'' {
            current.push(c);
        } else {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
            if !c.is_whitespace() {
                out.push(c.to_string());
            }
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// `sentence_count(text, min_length)`.
fn sentence_count(text: &str, min_length: Option<usize>) -> usize {
    sentences(text)
        .iter()
        .filter(|s| {
            min_length.is_none_or(|min| {
                let stripped: String = s.chars().filter(|c| !c.is_ascii_punctuation()).collect();
                stripped.split_whitespace().filter(|w| *w != ".").count() >= min
            })
        })
        .count()
}

fn under_non_alpha_ratio(text: &str, threshold: f64) -> bool {
    let total = text.chars().filter(|c| !c.is_whitespace()).count();
    if total == 0 {
        return false;
    }
    let alpha = text.chars().filter(|c| !c.is_whitespace() && c.is_alphabetic()).count();
    #[allow(clippy::cast_precision_loss)]
    let ratio = alpha as f64 / total as f64;
    ratio < threshold
}

fn exceeds_cap_ratio(text: &str, threshold: f64) -> bool {
    if sentence_count(text, Some(3)) > 1 {
        return false;
    }
    if is_python_upper(text) {
        return true;
    }
    let tokens: Vec<String> =
        words(text).into_iter().filter(|w| w.chars().all(char::is_alphabetic)).collect();
    if tokens.is_empty() {
        return true;
    }
    let capitalized = tokens.iter().filter(|t| is_python_title(t) || is_python_upper(t)).count();
    #[allow(clippy::cast_precision_loss)]
    let ratio = capitalized as f64 / tokens.len() as f64;
    ratio > threshold
}

const COMMON_VERBS: &[&str] = &[
    "is", "are", "was", "were", "be", "been", "being", "am", "has", "have", "had", "do", "does",
    "did", "can", "could", "will", "would", "shall", "should", "may", "might", "must", "go",
    "goes", "make", "makes", "made", "get", "gets", "got", "take", "takes", "took", "see", "saw",
    "know", "knew", "think", "say", "says", "said", "come", "came", "give", "gave", "find",
    "found", "use", "uses", "need", "needs", "want", "wants", "let", "keep", "run", "runs", "ran",
    "show", "shows", "read", "write", "contains", "include", "includes", "provide", "provides",
];

fn env_threshold(name: &str, default: f64) -> f64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn contains_verb(text: &str) -> bool {
    let text = if is_python_upper(text) { text.to_lowercase() } else { text.to_owned() };
    words(&text).iter().any(|w| {
        let lower = w.to_lowercase();
        COMMON_VERBS.contains(&lower.as_str())
            || (lower.len() > 4 && (lower.ends_with("ed") || lower.ends_with("ing")))
    })
}

/// `is_possible_narrative_text` (language checks off, as by default).
pub fn is_possible_narrative_text(text: &str) -> bool {
    if text.is_empty() || is_python_numeric(text) {
        return false;
    }
    if under_non_alpha_ratio(
        text,
        env_threshold("UNSTRUCTURED_NARRATIVE_TEXT_NON_ALPHA_THRESHOLD", 0.5),
    ) {
        return false;
    }
    if exceeds_cap_ratio(text, env_threshold("UNSTRUCTURED_NARRATIVE_TEXT_CAP_THRESHOLD", 0.5)) {
        return false;
    }
    !(sentence_count(text, Some(3)) < 2 && !contains_verb(text))
}

/// `is_possible_title` (language checks off, as by default).
pub fn is_possible_title(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let ends_in_punct = text
        .chars()
        .last()
        .is_some_and(|c| !(c.is_alphanumeric() || c == '_' || c.is_whitespace()));
    if is_python_upper(text) && ends_in_punct {
        return false;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let max_words = env_threshold("UNSTRUCTURED_TITLE_MAX_WORD_LENGTH", 12.0) as usize;
    if text.split(' ').count() > max_words {
        return false;
    }
    if under_non_alpha_ratio(text, env_threshold("UNSTRUCTURED_TITLE_NON_ALPHA_THRESHOLD", 0.5)) {
        return false;
    }
    if text.ends_with(',') || is_python_numeric(text) {
        return false;
    }
    sentence_count(text, Some(5)) <= 1
}

const UNAMBIGUOUS_BULLETS: &[char] = &[
    '\u{0095}', '\u{2022}', '\u{2023}', '\u{2043}', '\u{3164}', '\u{204c}', '\u{204d}', '\u{2219}',
    '\u{25cb}', '\u{25cf}', '\u{25d8}', '\u{25e6}', '\u{2619}', '\u{2765}', '\u{2767}', '\u{29be}',
    '\u{29bf}', '\u{2013}', '\u{f0b7}', '·',
];

/// `is_bulleted_text`: a bullet starts the stripped text (`-` and `*` only
/// before white space).
pub fn is_bulleted_text(text: &str) -> bool {
    let text = text.trim();
    let mut chars = text.chars();
    match chars.next() {
        Some(c) if UNAMBIGUOUS_BULLETS.contains(&c) => {
            chars.next().is_none_or(|n| !UNAMBIGUOUS_BULLETS.contains(&n) && n != '-' && n != '*')
        }
        Some('-' | '*') => chars.next().is_some_and(char::is_whitespace),
        _ => false,
    }
}

/// `clean_bullets`: drops the leading bullet and the white space after it.
pub fn clean_bullets(text: &str) -> String {
    if !is_bulleted_text(text) {
        return text.to_owned();
    }
    let text = text.trim();
    let mut chars = text.chars();
    chars.next();
    chars.as_str().trim().to_owned()
}

/// `is_possible_numbered_list`: `^\d+(\.|\))\s(.+)`.
pub fn is_possible_numbered_list(text: &str) -> bool {
    let text = text.trim();
    let digits = text.chars().take_while(char::is_ascii_digit).count();
    if digits == 0 {
        return false;
    }
    let rest = &text[digits..];
    let mut chars = rest.chars();
    matches!(chars.next(), Some('.' | ')'))
        && chars.next().is_some_and(char::is_whitespace)
        && chars.next().is_some()
}

/// The element `_create_element` / `element_from_text` makes of a line.
pub fn classify(text: &str) -> Element {
    if is_bulleted_text(text) {
        Element::new("ListItem", clean_bullets(text))
    } else if is_possible_numbered_list(text) {
        Element::new("ListItem", text)
    } else if is_possible_narrative_text(text) {
        Element::new("NarrativeText", text)
    } else if is_possible_title(text) {
        Element::new("Title", text)
    } else {
        Element::new("Text", text)
    }
}

/// HTML-escapes cell text as `lxml` serializes it.
pub fn escape_html(text: &str) -> String {
    text.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;")
}

/// The file metadata `apply_metadata` adds: `filename`, `file_directory`,
/// `last_modified`, `filetype` and `languages`.
pub fn file_metadata(path: &Path, filetype: &str) -> Map<String, Value> {
    let mut m = Map::new();
    if let Some(name) = path.file_name() {
        m.insert("filename".into(), Value::from(name.to_string_lossy().into_owned()));
    }
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        m.insert("file_directory".into(), Value::from(dir.to_string_lossy().into_owned()));
    }
    if let Ok(modified) = std::fs::metadata(path).and_then(|m| m.modified()) {
        let time: chrono::DateTime<chrono::Local> = modified.into();
        m.insert("last_modified".into(), Value::from(time.format("%Y-%m-%dT%H:%M:%S").to_string()));
    }
    m.insert("filetype".into(), Value::from(filetype));
    m.insert("languages".into(), Value::from(vec!["eng"]));
    m
}

/// Gives every element its `element_id`, as `assign_and_map_hash_ids`:
/// the first 32 hex digits of SHA-256 of the file name, text, page number
/// and index of the element on its page.
pub fn assign_ids(elements: &mut [Element]) -> Vec<String> {
    let mut counters: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut ids = Vec::with_capacity(elements.len());
    for element in elements.iter() {
        let page =
            element.metadata.get("page_number").map_or_else(|| "None".into(), Value::to_string);
        let index = counters.entry(page.clone()).or_insert(0);
        let filename =
            element.metadata.get("filename").and_then(Value::as_str).unwrap_or("None").to_owned();
        let digest = Sha256::digest(format!("{filename}{}{page}{index}", element.text).as_bytes());
        *index += 1;
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        ids.push(hex.chars().take(32).collect());
    }
    ids
}

/// `UnstructuredBaseLoader.lazy_load`: elements become documents by `mode`;
/// `source` is the loader metadata (`{"source": file_path}`).
pub fn to_documents(
    mut elements: Vec<Element>,
    mode: UnstructuredMode,
    source: &str,
) -> Vec<Document> {
    let base = |m: &mut Map<String, Value>| {
        m.insert("source".into(), Value::from(source));
    };
    match mode {
        UnstructuredMode::Single => {
            let mut metadata = Map::new();
            base(&mut metadata);
            let text = elements.iter().map(|e| e.text.as_str()).collect::<Vec<_>>().join("\n\n");
            let mut document = Document::new(text);
            document.metadata = metadata;
            vec![document]
        }
        UnstructuredMode::Elements => {
            let ids = assign_ids(&mut elements);
            elements
                .into_iter()
                .zip(ids)
                .map(|(element, id)| {
                    let mut metadata = Map::new();
                    base(&mut metadata);
                    metadata.extend(element.metadata);
                    metadata.insert("category".into(), Value::from(element.category));
                    metadata.insert("element_id".into(), Value::from(id));
                    let mut document = Document::new(element.text);
                    document.metadata = metadata;
                    document
                })
                .collect()
        }
        UnstructuredMode::Paged => {
            let mut pages: Vec<(Value, String, Map<String, Value>)> = Vec::new();
            for element in elements {
                let page = element.metadata.get("page_number").cloned().unwrap_or(Value::from(1));
                if let Some((_, text, _)) = pages.iter_mut().find(|(p, _, _)| *p == page) {
                    text.push_str("\n\n");
                    text.push_str(&element.text);
                } else {
                    let mut metadata = Map::new();
                    base(&mut metadata);
                    metadata.extend(element.metadata);
                    pages.push((page, element.text, metadata));
                }
            }
            pages
                .into_iter()
                .map(|(_, text, metadata)| {
                    let mut document = Document::new(text);
                    document.metadata = metadata;
                    document
                })
                .collect()
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn classifies_like_text_type() {
        assert_eq!(classify("• first point").category, "ListItem");
        assert_eq!(classify("• first point").text, "first point");
        assert_eq!(classify("1. Install it").category, "ListItem");
        assert_eq!(classify("Quarterly Report").category, "Title");
        assert_eq!(classify("The team has won the cup in 2019.").category, "NarrativeText");
        assert_eq!(classify("12345").category, "Text");
        assert!(!is_possible_title("ENDS WITH PUNCT!"));
        assert!(is_python_title("Hello"));
        assert!(!is_python_title("HeLLo"));
    }

    #[test]
    fn modes() {
        let mut a = Element::new("Title", "A");
        a.metadata.insert("page_number".into(), Value::from(1));
        let mut b = Element::new("Text", "B");
        b.metadata.insert("page_number".into(), Value::from(2));
        let single = to_documents(vec![a.clone(), b.clone()], UnstructuredMode::Single, "f");
        assert_eq!(single[0].page_content, "A\n\nB");
        let elements = to_documents(vec![a.clone(), b.clone()], UnstructuredMode::Elements, "f");
        assert_eq!(elements[1].metadata["category"], "Text");
        assert_eq!(elements[1].metadata["element_id"].as_str().unwrap().len(), 32);
        assert_eq!(to_documents(vec![a, b], UnstructuredMode::Paged, "f").len(), 2);
        assert!(UnstructuredMode::parse("bad").is_err());
    }
}
