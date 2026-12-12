//! Elements as the `unstructured` library makes them locally, and the
//! modes of langchain's `UnstructuredBaseLoader` that turn them into
//! documents (`single`, `elements`, `paged`).
//!
//! The text classifiers follow `unstructured.partition.text_type`, with the
//! sentences, words and part-of-speech tags of [`super::unstructured_nlp`]
//! (the spaCy model `en_core_web_sm`). `UNSTRUCTURED_LANGUAGE_CHECKS=true`
//! also asks for an English word. The list `unstructured` ships for that is
//! not included here: name a file with `UNSTRUCTURED_ENGLISH_WORDS_FILE` or
//! [`set_english_words_file`]. Without one, classifying text with the
//! language checks on is an error.
//!
//! The `languages` metadata is detected as `apply_lang_metadata` and
//! `detect_languages` of `unstructured.partition.common.lang` do it, with
//! the port of `langdetect` in [`super::langdetect`].

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use langchain_core::utils::python::repr_str;
use langchain_core::{Document, Error, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use super::unstructured_nlp::{analyze, contains_verb};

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

/// The titlecase letters (category `Lt`).
fn is_titlecase(c: char) -> bool {
    matches!(c,
        '\u{1c5}' | '\u{1c8}' | '\u{1cb}' | '\u{1f2}' | '\u{1f88}'..='\u{1f8f}'
        | '\u{1f98}'..='\u{1f9f}' | '\u{1fa8}'..='\u{1faf}' | '\u{1fbc}' | '\u{1fcc}' | '\u{1ffc}')
}

/// `str.isupper`
pub(super) fn is_python_upper(text: &str) -> bool {
    text.chars().any(char::is_uppercase)
        && !text.chars().any(|c| c.is_lowercase() || is_titlecase(c))
}

/// The ideographs with a numeric value (`Numeric_Type=Numeric`), which are
/// letters and not in `char::is_numeric`.
const NUMERIC_IDEOGRAPHS: &str = "\
\u{3405}\u{3483}\u{382a}\u{3b4d}\u{4e00}\u{4e03}\u{4e07}\u{4e09}\u{4e24}\u{4e5d}\u{4e8c}\
\u{4e94}\u{4e96}\u{4eac}\u{4ebf}\u{4ec0}\u{4edf}\u{4ee8}\u{4f0d}\u{4f70}\u{4fe9}\u{5006}\
\u{5104}\u{5146}\u{5169}\u{516b}\u{516d}\u{5341}\u{5343}\u{5344}\u{5345}\u{534c}\u{53c1}\
\u{53c2}\u{53c3}\u{53c4}\u{56db}\u{58f1}\u{58f9}\u{5e7a}\u{5efe}\u{5eff}\u{5f0c}\u{5f0d}\
\u{5f0e}\u{5f10}\u{62d0}\u{62fe}\u{634c}\u{67d2}\u{6d1e}\u{6f06}\u{7396}\u{767e}\u{7695}\
\u{79ed}\u{8086}\u{842c}\u{8cae}\u{8cb3}\u{8d30}\u{920e}\u{94a9}\u{9621}\u{9646}\u{964c}\
\u{9678}\u{96f6}\u{f96b}\u{f973}\u{f978}\u{f9b2}\u{f9d1}\u{f9d3}\u{f9fd}\u{20001}\u{20064}\
\u{200e2}\u{20121}\u{2092a}\u{20983}\u{2098c}\u{2099c}\u{20aea}\u{20afd}\u{20b19}\u{22390}\
\u{22998}\u{23b1b}\u{2626d}\u{2f890}";

/// `str.isnumeric` of one character.
pub(super) fn is_py_numeric(c: char) -> bool {
    c.is_numeric() || (c >= '\u{3405}' && NUMERIC_IDEOGRAPHS.contains(c))
}

/// `str.isnumeric`
fn is_python_numeric(text: &str) -> bool {
    !text.is_empty() && text.chars().all(is_py_numeric)
}

/// Whether the class `pattern` of the `regex` crate matches `c`.
macro_rules! char_class {
    ($name:ident, $pattern:literal, $doc:literal) => {
        #[doc = $doc]
        fn $name(c: char) -> bool {
            static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
            let mut buffer = [0; 4];
            RE.get_or_init(|| regex::Regex::new($pattern).ok())
                .as_ref()
                .is_some_and(|re| re.is_match(c.encode_utf8(&mut buffer)))
        }
    };
}

char_class!(is_py_alpha, r"\p{L}", "`str.isalpha` of one character.");
char_class!(is_decimal, r"\p{Nd}", "`str.isdecimal` of one character.");
char_class!(is_punctuation, r"\p{P}", "What `remove_punctuation` removes.");

fn is_python_title(word: &str) -> bool {
    let mut seen = false;
    let mut previous_cased = false;
    for c in word.chars() {
        if c.is_uppercase() || is_titlecase(c) {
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

/// `sentence_count(text, min_length)`.
fn sentence_count(text: &str, min_length: usize) -> Result<usize> {
    Ok(analyze(text)?
        .sentences
        .iter()
        .filter(|sentence| {
            let stripped: String = sentence.chars().filter(|c| !is_punctuation(*c)).collect();
            stripped.split(is_py_space).filter(|w| !w.is_empty() && *w != ".").count() >= min_length
        })
        .count())
}

fn under_non_alpha_ratio(text: &str, threshold: f64) -> bool {
    let total = text.chars().filter(|c| !is_py_space(*c)).count();
    if total == 0 {
        return false;
    }
    let alpha = text.chars().filter(|c| is_py_alpha(*c)).count();
    #[allow(clippy::cast_precision_loss)]
    let ratio = alpha as f64 / total as f64;
    ratio < threshold
}

fn exceeds_cap_ratio(text: &str, threshold: f64) -> Result<bool> {
    if sentence_count(text, 3)? > 1 {
        return Ok(false);
    }
    if is_python_upper(text) {
        return Ok(true);
    }
    let analysis = analyze(text)?;
    let tokens: Vec<&String> =
        analysis.words.iter().filter(|w| w.chars().all(is_py_alpha)).collect();
    if tokens.is_empty() {
        return Ok(true);
    }
    let capitalized = tokens.iter().filter(|t| is_python_title(t) || is_python_upper(t)).count();
    #[allow(clippy::cast_precision_loss)]
    let ratio = capitalized as f64 / tokens.len() as f64;
    Ok(ratio > threshold)
}

/// The text `float()` and `int()` parse: stripped, with decimal digits of
/// any script as ASCII and without the `_` between digits. `None` when an
/// underscore is misplaced.
fn py_number_text(value: &str) -> Option<String> {
    let digits: Vec<char> = py_strip(value)
        .chars()
        .map(|c| py_decimal_digit(c).and_then(|d| char::from_digit(d, 10)).unwrap_or(c))
        .collect();
    let digit = |i: Option<usize>| i.and_then(|i| digits.get(i)).is_some_and(char::is_ascii_digit);
    let mut out = String::with_capacity(digits.len());
    for (i, &c) in digits.iter().enumerate() {
        if c != '_' {
            out.push(c);
        } else if !digit(i.checked_sub(1)) || !digit(Some(i + 1)) {
            return None;
        }
    }
    Some(out)
}

/// The value of a decimal digit (`Nd`): the digits of each script are ten
/// consecutive characters, the first one at 0 or 6 modulo 16 but for the
/// mathematical ones.
fn py_decimal_digit(c: char) -> Option<u32> {
    if let Some(digit) = c.to_digit(10) {
        return Some(digit);
    }
    if c.is_ascii() || !is_decimal(c) {
        return None;
    }
    let code = c as u32;
    if (0x1d7ce..=0x1d7ff).contains(&code) {
        return Some((code - 0x1d7ce) % 10);
    }
    // The run of digits that holds `c` starts at a multiple of ten before it.
    let mut start = code;
    while char::from_u32(start - 1).is_some_and(is_decimal) {
        start -= 1;
    }
    Some((code - start) % 10)
}

/// `float(value)`.
fn py_float(value: &str) -> Result<f64> {
    py_number_text(value).and_then(|v| v.parse().ok()).ok_or_else(|| {
        Error::InvalidInput(format!("could not convert string to float: {}", repr_str(value)))
    })
}

/// `int(value)`, saturating.
pub(super) fn py_int(value: &str) -> Result<i64> {
    let text = py_number_text(value).filter(|v| {
        let digits = v.strip_prefix(['+', '-']).unwrap_or(v);
        !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
    });
    let text = text.ok_or_else(|| {
        Error::InvalidInput(format!("invalid literal for int() with base 10: {}", repr_str(value)))
    })?;
    Ok(text.parse().unwrap_or(if text.starts_with('-') { i64::MIN } else { i64::MAX }))
}

fn env_threshold(name: &str, default: f64) -> Result<f64> {
    std::env::var(name).map_or(Ok(default), |value| py_float(&value))
}

/// `UNSTRUCTURED_LANGUAGE_CHECKS`
fn language_checks() -> bool {
    std::env::var("UNSTRUCTURED_LANGUAGE_CHECKS").is_ok_and(|v| v.to_lowercase() == "true")
}

/// The environment variable that names the English word list.
const ENGLISH_WORDS_VAR: &str = "UNSTRUCTURED_ENGLISH_WORDS_FILE";

/// `ENGLISH_WORDS`, once loaded.
static ENGLISH_WORDS: Mutex<Option<Arc<HashSet<String>>>> = Mutex::new(None);

/// Reads the list of English words that `UNSTRUCTURED_LANGUAGE_CHECKS=true`
/// looks words up in, one word per line, and uses it in this process instead
/// of the file that `UNSTRUCTURED_ENGLISH_WORDS_FILE` names. The file that
/// Python uses is `nlp/english-words.txt` of the `unstructured` package.
/// `None` goes back to the environment variable.
///
/// # Errors
/// When the file cannot be read as UTF-8 text.
pub fn set_english_words_file(path: Option<&Path>) -> Result<()> {
    let words = path.map(read_english_words).transpose()?.map(Arc::new);
    *ENGLISH_WORDS.lock().unwrap_or_else(PoisonError::into_inner) = words;
    Ok(())
}

fn read_english_words(path: &Path) -> Result<HashSet<String>> {
    let text = std::fs::read_to_string(path).map_err(|error| {
        Error::Config(format!("cannot read the English word list {}: {error}", path.display()))
    })?;
    Ok(parse_english_words(&text))
}

/// The lines that a word can equal after `NON_LOWERCASE_ALPHA_RE`: those of
/// more than one letter, all of them a to z.
fn parse_english_words(text: &str) -> HashSet<String> {
    text.split(['\n', '\r'])
        .filter(|w| w.len() > 1 && w.bytes().all(|b| b.is_ascii_lowercase()))
        .map(str::to_owned)
        .collect()
}

/// The word list, read on first use. An error is not remembered.
fn english_words() -> Result<Arc<HashSet<String>>> {
    let mut words = ENGLISH_WORDS.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(words) = &*words {
        return Ok(words.clone());
    }
    let path = std::env::var_os(ENGLISH_WORDS_VAR).filter(|p| !p.is_empty()).ok_or_else(|| {
        Error::Config(format!(
            "UNSTRUCTURED_LANGUAGE_CHECKS needs a list of English words, which is not shipped \
             here: set {ENGLISH_WORDS_VAR} to the path of one, such as nlp/english-words.txt of \
             the Python package unstructured"
        ))
    })?;
    let loaded = Arc::new(read_english_words(Path::new(&path))?);
    *words = Some(loaded.clone());
    Ok(loaded)
}

/// `contains_english_word`
fn contains_english_word(text: &str, words: &HashSet<String>) -> bool {
    text.to_lowercase()
        .split(|c| is_py_space(c) || matches!(c, '-' | ',' | '.' | '!' | '?' | '_' | '/'))
        .any(|word| {
            let word: String = word.chars().filter(char::is_ascii_lowercase).collect();
            word.len() > 1 && words.contains(&word)
        })
}

/// `is_possible_narrative_text`
///
/// # Errors
/// When the spaCy model is missing, for a threshold in the environment that
/// is not a number, and when the language checks are on without a word list.
pub fn is_possible_narrative_text(text: &str) -> Result<bool> {
    if text.is_empty() || is_python_numeric(text) {
        return Ok(false);
    }
    if language_checks() && !contains_english_word(text, &*english_words()?) {
        return Ok(false);
    }
    let cap_threshold = env_threshold("UNSTRUCTURED_NARRATIVE_TEXT_CAP_THRESHOLD", 0.5)?;
    if exceeds_cap_ratio(text, cap_threshold)? {
        return Ok(false);
    }
    if under_non_alpha_ratio(
        text,
        env_threshold("UNSTRUCTURED_NARRATIVE_TEXT_NON_ALPHA_THRESHOLD", 0.5)?,
    ) {
        return Ok(false);
    }
    Ok(sentence_count(text, 3)? >= 2 || contains_verb(text)?)
}

/// `is_possible_title`
///
/// # Errors
/// As [`is_possible_narrative_text`].
pub fn is_possible_title(text: &str) -> Result<bool> {
    if text.is_empty() {
        return Ok(false);
    }
    let ends_in_punct = text
        .chars()
        .last()
        .is_some_and(|c| !(is_py_alpha(c) || is_py_numeric(c) || c == '_' || is_py_space(c)));
    if is_python_upper(text) && ends_in_punct {
        return Ok(false);
    }
    let max_words = std::env::var("UNSTRUCTURED_TITLE_MAX_WORD_LENGTH")
        .map_or(Ok(12), |value| py_int(&value))?;
    if i64::try_from(text.split(' ').count()).unwrap_or(i64::MAX) > max_words {
        return Ok(false);
    }
    if under_non_alpha_ratio(text, env_threshold("UNSTRUCTURED_TITLE_NON_ALPHA_THRESHOLD", 0.5)?) {
        return Ok(false);
    }
    if text.ends_with(',') {
        return Ok(false);
    }
    if language_checks() && !contains_english_word(text, &*english_words()?) {
        return Ok(false);
    }
    if is_python_numeric(text) {
        return Ok(false);
    }
    Ok(sentence_count(text, 5)? <= 1)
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
    static RE: std::sync::OnceLock<Option<regex::Regex>> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"^\d+(\.|\))[\s\x1c-\x1f](.+)").ok())
        .as_ref()
        .is_some_and(|re| re.is_match(py_strip(text)))
}

/// The element `_create_element` / `element_from_text` makes of a line.
pub fn classify(text: &str) -> Result<Element> {
    Ok(if is_bulleted_text(text) {
        Element::new("ListItem", clean_bullets(text))
    } else if is_possible_numbered_list(text) {
        Element::new("ListItem", text)
    } else if is_possible_narrative_text(text)? {
        Element::new("NarrativeText", text)
    } else if is_possible_title(text)? {
        Element::new("Title", text)
    } else {
        Element::new("UncategorizedText", text)
    })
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
pub fn derive_element_type_from_text(text: &str) -> Result<Option<&'static str>> {
    Ok(if is_bulleted_text(text) {
        Some("ListItem")
    } else if is_us_city_state_zip(text) {
        Some("Address")
    } else if is_email_address(text) {
        Some("EmailAddress")
    } else if text.chars().count() < 2 {
        None
    } else if is_possible_narrative_text(text)? {
        Some("NarrativeText")
    } else {
        Some("UncategorizedText")
    })
}

/// Python's `str.strip()`.
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

/// `" ".join(text.split())`.
pub fn py_split_join(text: &str) -> String {
    text.split(is_py_space).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// A limit of unstructured's `env_config`: the variable, or the default when
/// it is unset or empty.
#[cfg(feature = "unstructured-excel")]
pub(super) fn env_limit(name: &str, default: i64) -> Result<i64> {
    match std::env::var(name) {
        Ok(value) if !value.is_empty() => py_int(&value),
        _ => Ok(default),
    }
}

/// `f"{number:,}"`
#[cfg(feature = "unstructured-excel")]
pub(super) fn thousands(number: u64) -> String {
    let digits = number.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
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
        assert_eq!(classify("• first point").unwrap().category, "ListItem");
        assert_eq!(classify("• first point").unwrap().text, "first point");
        assert_eq!(classify("1. Install it").unwrap().category, "ListItem");
        assert_eq!(classify("Quarterly Report").unwrap().category, "Title");
        assert_eq!(
            classify("The team has won the cup in 2019.").unwrap().category,
            "NarrativeText"
        );
        assert_eq!(classify("12345").unwrap().category, "UncategorizedText");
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
        assert_eq!(derive_element_type_from_text("x").unwrap(), None);
        assert_eq!(derive_element_type_from_text("- x").unwrap(), Some("ListItem"));
        assert!(!is_possible_title("ENDS WITH PUNCT!").unwrap());
        assert!(is_python_title("Hello"));
        assert!(!is_python_title("HeLLo"));
    }

    #[test]
    fn numbers_as_python_reads_them() {
        assert!(
            is_python_numeric("\u{4e03}\u{767e}\u{5341}") && is_python_numeric("\u{bd}\u{2167}")
        );
        assert!(!is_python_numeric("\u{4e03}\u{6708}") && !is_python_numeric("-1"));
        assert_eq!(classify("\u{4e03}\u{767e}").unwrap().category, "UncategorizedText");
        for (text, value) in [(" 1_0.5 ", 10.5), ("1e-1", 0.1), (".5", 0.5), ("\u{0663}", 3.0)] {
            assert!((py_float(text).unwrap() - value).abs() < 1e-12, "{text}");
        }
        assert!(py_float("nan").unwrap().is_nan() && py_float("-Infinity").unwrap() < 0.0);
        let error = py_float("0,5").unwrap_err().to_string();
        assert!(error.contains("could not convert string to float: '0,5'"), "{error}");
        assert!(py_float("").is_err() && py_float("_1").is_err() && py_float("1__0").is_err());
        assert_eq!((py_int(" +12 ").unwrap(), py_int("-1_0").unwrap()), (12, -10));
        let error = py_int("12.0").unwrap_err().to_string();
        assert!(error.contains("invalid literal for int() with base 10: '12.0'"), "{error}");
        assert_eq!(py_decimal_digit('\u{1d7d9}'), Some(1));
    }

    #[test]
    fn english_word_list() {
        let words = parse_english_words("a\na-ok\nbeggars\r\nhouse\nthe\n");
        assert_eq!(words.len(), 3);
        let contains = |text: &str| contains_english_word(text, &words);
        assert!(contains("xqzt, the 'Beggar's'!") && contains("a/house"));
        assert!(!contains("a b c xqzt 123") && !contains("a-ok") && !contains(""));

        // Nothing is shipped, so a list has to be named.
        let error = english_words().unwrap_err().to_string();
        assert!(error.contains(ENGLISH_WORDS_VAR), "{error}");
        let path = std::env::temp_dir().join(format!("lc-words-{}.txt", std::process::id()));
        assert!(set_english_words_file(Some(&path)).is_err());
        std::fs::write(&path, "house\n").unwrap();
        set_english_words_file(Some(&path)).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(contains_english_word("A House.", &english_words().unwrap()));
        set_english_words_file(None).unwrap();
        assert!(english_words().is_err());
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
