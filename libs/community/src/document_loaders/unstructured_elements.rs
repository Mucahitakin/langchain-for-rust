//! Elements as the `unstructured` library makes them locally, and the
//! modes of langchain's `UnstructuredBaseLoader` that turn them into
//! documents (`single`, `elements`, `paged`).
//!
//! The text classifiers follow `unstructured.partition.text_type`. The
//! sentence tokenizer and part-of-speech tagger it uses are those of the
//! neural spaCy model `en_core_web_sm`, which is not available here:
//! sentences split at `.`, `!` or `?` followed by white space, and a verb
//! is detected from a list of common verbs and the `-ed` / `-ing` endings.
//!
//! The `languages` metadata is detected as `apply_lang_metadata` and
//! `detect_languages` of `unstructured.partition.common.lang` do it, with
//! the port of `langdetect` in [`super::langdetect`].

use std::path::Path;
use std::sync::Arc;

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
    /// The hash id `apply_metadata` gave it (computed in `to_documents`
    /// when unset).
    pub element_id: Option<String>,
}

impl Element {
    /// An element of `category`.
    pub fn new(category: &'static str, text: impl Into<String>) -> Self {
        Self { category, text: text.into(), metadata: Map::new(), element_id: None }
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

/// The bullets of `UNICODE_BULLETS` other than the ambiguous `-` and `–`.
pub(crate) const UNAMBIGUOUS_BULLETS: &[char] = &[
    '\u{0095}', '\u{2022}', '\u{2023}', '\u{2043}', '\u{3164}', '\u{204c}', '\u{204d}', '\u{2219}',
    '\u{25cb}', '\u{25cf}', '\u{25d8}', '\u{25e6}', '\u{2619}', '\u{2765}', '\u{2767}', '\u{29be}',
    '\u{29bf}', '\u{f0b7}', '*', '·',
];

/// `-` and `–`, bullets only before white space or the end.
pub(crate) const AMBIGUOUS_BULLETS: &[char] = &['-', '\u{2013}'];

/// The length of the bullet `UNICODE_BULLETS_RE` matches at the start of
/// `text`: an unambiguous bullet, or an ambiguous one followed by white
/// space or the end, not followed by another bullet.
fn bullet_match(text: &str) -> Option<usize> {
    let mut chars = text.chars();
    let first = chars.next()?;
    let next = chars.next();
    if AMBIGUOUS_BULLETS.contains(&first) {
        if !next.is_none_or(is_py_space) {
            return None;
        }
    } else if !UNAMBIGUOUS_BULLETS.contains(&first) {
        return None;
    }
    if next.is_some_and(|n| UNAMBIGUOUS_BULLETS.contains(&n) || AMBIGUOUS_BULLETS.contains(&n)) {
        return None;
    }
    Some(first.len_utf8())
}

/// `is_bulleted_text`: `UNICODE_BULLETS_RE.match(text.strip())`.
pub fn is_bulleted_text(text: &str) -> bool {
    bullet_match(py_strip(text)).is_some()
}

/// `clean_bullets`: drops the bullet `UNICODE_BULLETS_RE` matches at the
/// start of `text` and strips the rest.
pub fn clean_bullets(text: &str) -> String {
    match bullet_match(text) {
        Some(len) => py_strip(&text[len..]).to_owned(),
        None => text.to_owned(),
    }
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
        Element::new("UncategorizedText", text)
    }
}

/// `US_CITY_STATE_ZIP_PATTERN` of `unstructured.nlp.patterns`.
const US_CITY_STATE_ZIP_PATTERN: &str = concat!(
    r"(?i)\b(?:[A-Z][a-z.-]{1,15}[ ]?){1,5},\s?",
    r"(?:Alabama|Alaska|Arizona|Arkansas|California|Colorado|Connecticut|Delaware|Florida",
    r"|Georgia|Hawaii|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland",
    r"|Massachusetts|Michigan|Minnesota|Mississippi|Missouri|Montana|Nebraska|Nevada|",
    r"New[ ]Hampshire|New[ ]Jersey|New[ ]Mexico|New[ ]York|North[ ]Carolina|North[ ]Dakota",
    r"|Ohio|Oklahoma|Oregon|Pennsylvania|Rhode[ ]Island|South[ ]Carolina|South[ ]Dakota",
    r"|Tennessee|Texas|Utah|Vermont|Virginia|Washington|West[ ]Virginia|Wisconsin|Wyoming",
    r"|AL|AK|AS|AZ|AR|CA|CO|CT|DE|DC|FM|FL|GA|GU|HI|ID|IL|IN|IA|KS|KY|LA|ME|MH|MD|MA|MI|MN",
    r"|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|MP|OH|OK|OR|PW|PA|PR|RI|SC|SD|TN|TX|UT|VT|VI|VA|",
    r"WA|WV|WI|WY)(, |\s)?(?:\b\d{5}(?:-\d{4})?\b)"
);

/// `is_us_city_state_zip`: `US_CITY_STATE_ZIP_RE.fullmatch(text.strip())`.
pub fn is_us_city_state_zip(text: &str) -> bool {
    static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(&format!("^(?:{US_CITY_STATE_ZIP_PATTERN})$")).ok())
        .as_ref()
        .is_some_and(|re| re.is_match(py_strip(text)))
}

/// `is_email_address`: `[a-z0-9\.\-+_]+@[a-z0-9\.\-+_]+\.[a-z]+` matches
/// all of `text.strip()`.
pub fn is_email_address(text: &str) -> bool {
    static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"^(?:[a-z0-9\.\-+_]+@[a-z0-9\.\-+_]+\.[a-z]+)$").ok())
        .as_ref()
        .is_some_and(|re| re.is_match(py_strip(text)))
}

/// `derive_element_type_from_text` of the HTML parser: the category of a
/// paragraph, `None` for a single character that is not a list item.
pub fn derive_element_type_from_text(text: &str) -> Option<&'static str> {
    if is_bulleted_text(text) {
        Some("ListItem")
    } else if is_us_city_state_zip(text) {
        Some("Address")
    } else if is_email_address(text) {
        Some("EmailAddress")
    } else if text.chars().count() < 2 {
        None
    } else if is_possible_narrative_text(text) {
        Some("NarrativeText")
    } else {
        Some("UncategorizedText")
    }
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

/// `" ".join(text.split())`.
pub fn py_split_join(text: &str) -> String {
    text.split(is_py_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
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
    m
}

/// Python's `str.isspace()` for one character.
pub fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// A `language_fallback` callable: the ISO 639-3 codes of short text, or
/// `None` to leave its language unspecified.
pub type LanguageFallback = Arc<dyn Fn(&str) -> Option<Vec<String>> + Send + Sync>;

/// The language keyword arguments every partitioner takes (`languages`,
/// `detect_language_per_element`, `language_fallback`).
#[derive(Clone, Default)]
pub struct LanguageOptions {
    /// `languages`: `None` (or `["auto"]`) detects the languages, `[""]`
    /// skips detection, other codes are used as they are.
    pub languages: Option<Vec<String>>,
    /// `detect_language_per_element`.
    pub detect_language_per_element: bool,
    /// `language_fallback`: called for short ASCII text when detecting.
    pub language_fallback: Option<LanguageFallback>,
}

impl std::fmt::Debug for LanguageOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LanguageOptions")
            .field("languages", &self.languages)
            .field("detect_language_per_element", &self.detect_language_per_element)
            .field("language_fallback", &self.language_fallback.as_ref().map(|_| "<fn>"))
            .finish()
    }
}

/// `_get_iso639_language_object(lang[:3]).part3`: `iso639.Language.match`
/// of the first three characters, lower-cased, with a warning when no
/// language matches.
pub fn iso639_part3(lang: &str) -> Option<String> {
    let prefix: String = lang.chars().take(3).collect::<String>().to_lowercase();
    let key = py_strip(&prefix);
    let codes = super::unstructured_lang_tables::ISO639_3_CODES.as_bytes();
    let is_code = key.len() == 3 && {
        let (mut lo, mut hi) = (0, codes.len() / 3);
        let mut found = false;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match codes.get(mid * 3..mid * 3 + 3).unwrap_or(&[]).cmp(key.as_bytes()) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => {
                    found = true;
                    break;
                }
            }
        }
        found
    };
    let found = if is_code {
        Some(key.to_owned())
    } else {
        super::unstructured_lang_tables::ISO639_OTHER
            .binary_search_by(|(k, _)| (*k).cmp(key))
            .ok()
            .and_then(|i| super::unstructured_lang_tables::ISO639_OTHER.get(i))
            .map(|(_, part3)| (*part3).to_owned())
    };
    if found.is_none() {
        tracing::warn!("{prefix} is not a valid standard language code.");
    }
    found
}

/// `_validate_fallback_languages`.
fn validate_fallback_languages(value: Option<Vec<String>>) -> Option<Vec<String>> {
    let mut validated = Vec::new();
    for item in value? {
        let lang = py_strip(&item);
        if lang.is_empty() {
            continue;
        }
        if lang == "zho" {
            validated.push("zho".to_owned());
        } else if let Some(part3) = iso639_part3(lang) {
            validated.push(part3);
        }
    }
    if validated.is_empty() { None } else { Some(validated) }
}

/// `detect_languages(text, languages, language_fallback)`: `None` for blank
/// text or `languages=[""]`; with `"auto"` in `languages` (the default),
/// English (or the fallback's answer) for short ASCII text (fewer than five
/// words), else the ISO 639-3 codes of the languages `langdetect.detect_langs`
/// gives with seed 0, Chinese variants as `zho`, without duplicates; other
/// `languages` as ISO 639-3 codes.
pub fn detect_languages(
    text: &str,
    languages: Option<&[String]>,
    fallback: Option<&LanguageFallback>,
) -> Option<Vec<String>> {
    let auto = ["auto".to_owned()];
    let languages = match languages {
        Some(l) if !l.is_empty() => l,
        _ => &auto[..],
    };
    if languages.first().is_some_and(String::is_empty) || py_strip(text).is_empty() {
        return None;
    }
    let is_auto = languages.iter().any(|l| l == "auto");
    if is_auto && text.is_ascii() && text.split(is_py_space).filter(|w| !w.is_empty()).count() < 5 {
        if let Some(fallback) = fallback {
            return validate_fallback_languages(fallback(text));
        }
        return Some(vec!["eng".to_owned()]);
    }
    let mut doc_languages: Vec<String> = Vec::new();
    if !is_auto {
        for lang in languages {
            let lower = lang.to_lowercase();
            let mapped = super::unstructured_lang_tables::TESSERACT_LANGUAGES_AND_CODES
                .iter()
                .find(|(name, _)| *name == lower)
                .map_or(lang.as_str(), |(_, code)| code);
            if let Some(part3) = iso639_part3(mapped) {
                doc_languages.push(part3);
            }
        }
        return Some(doc_languages);
    }
    if languages.len() > 1 {
        tracing::warn!(
            "Since \"auto\" is present in the input languages provided ({languages:?}), the \
             language will be auto detected and the rest of the inputted languages will be \
             ignored."
        );
    }
    let detected = super::langdetect::default_factory().and_then(|factory| {
        let mut detector = factory.create(None)?;
        // `DetectorFactory.seed = 0` for deterministic outputs.
        detector.seed = Some(0);
        detector.append(text);
        detector.get_probabilities()
    });
    let detected = match detected {
        Ok(detected) => detected,
        Err(e) => {
            tracing::warn!("{e}");
            return None;
        }
    };
    for language in detected {
        let code = if language.lang.starts_with("zh") {
            Some("zho".to_owned())
        } else {
            iso639_part3(&language.lang)
        };
        if let Some(code) = code
            && !doc_languages.contains(&code)
        {
            doc_languages.push(code);
        }
    }
    Some(doc_languages)
}

fn set_languages(element: &mut Element, languages: Option<Vec<String>>) {
    match languages {
        // `to_dict()` drops `None` and empty lists.
        Some(languages) if !languages.is_empty() => {
            element.metadata.insert("languages".into(), Value::from(languages));
        }
        _ => {
            element.metadata.remove("languages");
        }
    }
}

/// `apply_lang_metadata(elements, languages, detect_language_per_element,
/// language_fallback)`: the languages of the text of all elements (joined
/// by spaces) when one language is found and not detecting per element,
/// else the languages of each element's own text; nothing with
/// `languages=[""]`.
pub fn apply_lang_metadata(elements: &mut [Element], options: &LanguageOptions) {
    let languages = options.languages.as_deref();
    if languages.is_some_and(|l| l.len() == 1 && l[0].is_empty()) {
        return;
    }
    let fallback = options.language_fallback.as_ref();
    let full_text =
        elements.iter().map(|e| e.text.as_str()).filter(|t| !t.is_empty()).collect::<Vec<_>>();
    let detected = detect_languages(&full_text.join(" "), languages, fallback);
    match detected {
        Some(detected) if detected.len() == 1 && !options.detect_language_per_element => {
            for element in elements.iter_mut() {
                set_languages(element, Some(detected.clone()));
            }
        }
        _ => {
            for element in elements.iter_mut() {
                let detected = detect_languages(&element.text, languages, fallback);
                set_languages(element, detected);
            }
        }
    }
}

/// `HIERARCHY_RULE_SET`: the categories each category is a parent of.
fn hierarchy_children(category: &str) -> &'static [&'static str] {
    const UNDER_TITLE: &[&str] = &[
        "Text",
        "UncategorizedText",
        "NarrativeText",
        "ListItem",
        "BulletedText",
        "Table",
        "FigureCaption",
        "CheckBox",
        "Image",
        "PageBreak",
        "Formula",
        "CodeSnippet",
        "Address",
        "EmailAddress",
        "PageNumber",
        "Footer",
    ];
    const UNDER_HEADER: &[&str] = &[
        "Title",
        "Text",
        "UncategorizedText",
        "NarrativeText",
        "ListItem",
        "BulletedText",
        "Table",
        "FigureCaption",
        "CheckBox",
        "Image",
        "PageBreak",
        "Formula",
        "CodeSnippet",
        "Address",
        "EmailAddress",
        "PageNumber",
        "Footer",
    ];
    match category {
        "Title" => UNDER_TITLE,
        "Header" => UNDER_HEADER,
        _ => &[],
    }
}

/// `set_element_hierarchy`: the `parent_id` of each element without one,
/// from its category and `category_depth`.
pub fn set_element_hierarchy(elements: &mut [Element]) {
    let depth = |e: &Element| e.metadata.get("category_depth").and_then(Value::as_i64).unwrap_or(0);
    let mut stack: Vec<usize> = Vec::new();
    for i in 0..elements.len() {
        if elements[i].metadata.get("parent_id").is_some_and(|p| !p.is_null()) {
            continue;
        }
        let category = elements[i].category;
        let element_depth = depth(&elements[i]);
        let mut parent = None;
        while let Some(&top) = stack.last() {
            let top_category = elements[top].category;
            if (top_category == category && depth(&elements[top]) < element_depth)
                || (top_category != category
                    && hierarchy_children(top_category).contains(&category))
            {
                parent = elements[top].element_id.clone();
                break;
            }
            stack.pop();
        }
        match parent {
            Some(parent) => {
                elements[i].metadata.insert("parent_id".into(), Value::from(parent));
            }
            None => {
                elements[i].metadata.remove("parent_id");
            }
        }
        stack.push(i);
    }
}

/// The `apply_metadata` decorator of the partitioners: languages, the
/// common metadata (`filetype`, `filename`, `file_directory`,
/// `last_modified`, `url`; not on elements of attachments), element ids as
/// hashes and the `parent_id` hierarchy.
pub fn apply_metadata(
    elements: &mut [Element],
    languages: &LanguageOptions,
    common: &Map<String, Value>,
) {
    apply_lang_metadata(elements, languages);
    for element in elements.iter_mut() {
        if element.metadata.get("attached_to_filename").is_some_and(|v| !v.is_null()) {
            continue;
        }
        for (key, value) in common {
            element.metadata.insert(key.clone(), value.clone());
        }
    }
    let ids = assign_ids(elements);
    for (element, id) in elements.iter_mut().zip(ids) {
        element.element_id = Some(id);
    }
    set_element_hierarchy(elements);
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
            let computed = assign_ids(&mut elements);
            let ids: Vec<String> = elements
                .iter()
                .zip(computed)
                .map(|(e, computed)| e.element_id.clone().unwrap_or(computed))
                .collect();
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
        assert_eq!(classify("12345").category, "UncategorizedText");
        assert!(is_bulleted_text("* starred"));
        assert!(is_bulleted_text("*starred"));
        assert!(!is_bulleted_text("-not a bullet"));
        assert!(is_bulleted_text("\u{2013} dash"));
        assert!(!is_bulleted_text("\u{2022}\u{2022} double"));
        assert_eq!(clean_bullets("  \u{2022} kept"), "  \u{2022} kept");
        assert_eq!(clean_bullets("\u{2022}  x "), "x");
        assert!(is_us_city_state_zip("Doylestown, PA 18901"));
        assert!(is_us_city_state_zip("DOYLESTOWN, PENNSYLVANIA 18901"));
        assert!(is_email_address(" a.b@c.org "));
        assert!(!is_email_address("A@b.org"));
        assert_eq!(derive_element_type_from_text("x"), None);
        assert_eq!(derive_element_type_from_text("- x"), Some("ListItem"));
        assert!(!is_possible_title("ENDS WITH PUNCT!"));
        assert!(is_python_title("Hello"));
        assert!(!is_python_title("HeLLo"));
    }

    #[test]
    fn detects_languages_as_unstructured() {
        let detect = |t: &str| detect_languages(t, None, None);
        assert_eq!(detect("   "), None);
        assert_eq!(detect("Short text"), Some(vec!["eng".to_owned()]));
        assert_eq!(
            detect("Ceci est un document rédigé en français, assez long pour le test."),
            Some(vec!["fra".to_owned()])
        );
        assert_eq!(
            detect("这是一个用中文写的句子，用来测试语言检测。"),
            Some(vec!["zho".to_owned()])
        );
        assert_eq!(detect("1 2 3 4 5 6"), None);
        let mut elements = vec![
            Element::new("Title", "Der Bericht"),
            Element::new(
                "NarrativeText",
                "Das ist ein kurzer deutscher Satz über das Wetter heute.",
            ),
        ];
        apply_lang_metadata(&mut elements, &LanguageOptions::default());
        assert_eq!(elements[0].metadata["languages"], serde_json::json!(["deu"]));
        assert_eq!(elements[1].metadata["languages"], serde_json::json!(["deu"]));
        let mut numbers = vec![Element::new("Text", "12 34 56 78 90 12")];
        apply_lang_metadata(&mut numbers, &LanguageOptions::default());
        assert!(!numbers[0].metadata.contains_key("languages"));
    }

    #[test]
    fn explicit_languages_and_fallback() {
        let langs = |l: &[&str]| l.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
        // -- explicit codes are kept for short text and mapped to ISO 639-3 --
        let explicit = langs(&["en", "French", "chi_sim", "xx"]);
        assert_eq!(
            detect_languages("Hi", Some(&explicit), None),
            Some(langs(&["eng", "fra", "zho"]))
        );
        assert_eq!(iso639_part3("deu"), Some("deu".into()));
        assert_eq!(iso639_part3("ger"), Some("deu".into()));
        assert_eq!(iso639_part3("Spanish"), Some("spa".into()));
        assert_eq!(detect_languages("Hi", Some(&langs(&[""])), None), None);
        let fallback: LanguageFallback =
            Arc::new(|_| Some(vec!["de".into(), " ".into(), "zz".into()]));
        assert_eq!(detect_languages("Hallo Welt", None, Some(&fallback)), Some(langs(&["deu"])));
        let none: LanguageFallback = Arc::new(|_| None);
        assert_eq!(detect_languages("Hallo Welt", None, Some(&none)), None);
        let mut elements = vec![Element::new("Title", "A"), Element::new("Title", "B")];
        let options = LanguageOptions {
            languages: Some(langs(&["spa"])),
            detect_language_per_element: true,
            language_fallback: None,
        };
        apply_lang_metadata(&mut elements, &options);
        assert_eq!(elements[1].metadata["languages"], serde_json::json!(["spa"]));
        let mut skipped = vec![Element::new("Title", "A")];
        let options = LanguageOptions { languages: Some(langs(&[""])), ..Default::default() };
        apply_lang_metadata(&mut skipped, &options);
        assert!(!skipped[0].metadata.contains_key("languages"));
    }

    #[test]
    fn hierarchy_as_set_element_hierarchy() {
        let mut elements = vec![
            Element::new("Title", "A"),
            Element::new("NarrativeText", "a"),
            Element::new("Title", "B"),
            Element::new("Title", "C"),
            Element::new("ListItem", "c"),
            Element::new("ListItem", "d"),
        ];
        elements[2].metadata.insert("category_depth".into(), Value::from(0));
        elements[3].metadata.insert("category_depth".into(), Value::from(1));
        elements[5].metadata.insert("category_depth".into(), Value::from(1));
        apply_metadata(&mut elements, &LanguageOptions::default(), &Map::new());
        let id = |i: usize| Value::from(elements[i].element_id.clone().unwrap());
        assert!(!elements[0].metadata.contains_key("parent_id"));
        assert_eq!(elements[1].metadata["parent_id"], id(0));
        assert!(!elements[2].metadata.contains_key("parent_id"));
        assert_eq!(elements[3].metadata["parent_id"], id(2));
        assert_eq!(elements[4].metadata["parent_id"], id(3));
        assert_eq!(elements[5].metadata["parent_id"], id(4));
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
