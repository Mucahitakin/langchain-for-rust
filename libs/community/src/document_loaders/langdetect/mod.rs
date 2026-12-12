//! A port of the `langdetect` package (Mimino666/langdetect 1.0.9, itself a
//! port of Cybozu Labs' language-detection), which `unstructured` uses to
//! detect the languages of elements.
//!
//! The 55 language profiles and `messages.properties` are the files of the
//! Python package, shipped with this crate as its wheel ships them (Apache
//! License 2.0, see `NOTICE` beside them). The random numbers come from a
//! port of CPython's Mersenne Twister (`random.Random`), so that a seeded
//! detection gives the probabilities Python gives.

mod random;

use std::collections::HashMap;
use std::fmt;
use std::sync::{Mutex, OnceLock};

use regex::Regex;

use self::random::PyRandom;

/// `ErrorCode`: what went wrong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    /// `NoTextError`.
    NoTextError,
    /// `FormatError`: a profile is not valid.
    FormatError,
    /// `FileLoadError`.
    FileLoadError,
    /// `DuplicateLangError`: two profiles of one language.
    DuplicateLangError,
    /// `NeedLoadProfileError`: no profiles were loaded.
    NeedLoadProfileError,
    /// `CantDetectError`: the text has no features.
    CantDetectError,
    /// `CantOpenTrainData`.
    CantOpenTrainData,
    /// `TrainDataFormatError`.
    TrainDataFormatError,
    /// `InitParamError`: a bad prior map.
    InitParamError,
}

/// `LangDetectException`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LangDetectError {
    /// The error code.
    pub code: ErrorCode,
    /// The message.
    pub message: String,
}

impl LangDetectError {
    fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self { code, message: message.into() }
    }
}

impl fmt::Display for LangDetectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LangDetectError {}

/// A result of this module.
pub type LangResult<T> = std::result::Result<T, LangDetectError>;

/// `Language`: a detected language and its probability.
#[derive(Debug, Clone, PartialEq)]
pub struct Language {
    /// The language code (`en`, `zh-cn`, ...).
    pub lang: String,
    /// The probability.
    pub prob: f64,
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.lang, py_float_repr(self.prob))
    }
}

/// Python's `repr(float)` for the probabilities `Language.__repr__` prints.
fn py_float_repr(value: f64) -> String {
    if value.is_finite() && value == value.trunc() && value.abs() < 1e16 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

const N_GRAM: usize = 3;

/// The data of `messages.properties`.
struct Messages {
    latin1_excluded: Vec<char>,
    normalized_vi_chars: Vec<Vec<char>>,
    to_normalize_vi_chars: Vec<char>,
    dmark_class: Vec<char>,
    cjk_map: HashMap<char, char>,
}

/// `value.encode().decode('unicode_escape')` for the `\uXXXX` escapes and
/// ASCII text of `messages.properties`.
fn unicode_unescape(value: &str) -> String {
    let mut out = String::new();
    let mut chars = value.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' && chars.peek() == Some(&'u') {
            let hex: String = chars.clone().skip(1).take(4).collect();
            if let (4, Ok(code)) = (hex.len(), u32::from_str_radix(&hex, 16))
                && let Some(ch) = char::from_u32(code)
            {
                out.push(ch);
                for _ in 0..5 {
                    chars.next();
                }
                continue;
            }
        }
        out.push(c);
    }
    out
}

const KANJI_KEYS: &[&str] = &[
    "1_0", "1_2", "1_4", "1_8", "1_11", "1_12", "1_13", "1_14", "1_16", "1_18", "1_22", "1_27",
    "1_29", "1_31", "1_35", "2_0", "2_1", "2_4", "2_9", "2_10", "2_11", "2_12", "2_13", "2_15",
    "2_16", "2_18", "2_21", "2_22", "2_23", "2_28", "2_29", "2_30", "2_31", "2_32", "2_35", "2_36",
    "2_37", "2_38", "3_1", "3_2", "3_3", "3_4", "3_5", "3_8", "3_9", "3_11", "3_12", "3_13",
    "3_15", "3_16", "3_18", "3_19", "3_22", "3_23", "3_27", "3_29", "3_30", "3_31", "3_32", "3_35",
    "3_36", "3_37", "3_38", "4_0", "4_9", "4_10", "4_16", "4_17", "4_18", "4_22", "4_24", "4_28",
    "4_34", "4_39", "5_10", "5_11", "5_12", "5_13", "5_14", "5_18", "5_26", "5_29", "5_34", "5_39",
    "6_0", "6_3", "6_9", "6_10", "6_11", "6_12", "6_16", "6_18", "6_20", "6_21", "6_22", "6_23",
    "6_25", "6_28", "6_29", "6_30", "6_32", "6_34", "6_35", "6_37", "6_39", "7_0", "7_3", "7_6",
    "7_7", "7_9", "7_11", "7_12", "7_13", "7_16", "7_18", "7_19", "7_20", "7_21", "7_23", "7_25",
    "7_28", "7_29", "7_32", "7_33", "7_35", "7_37",
];

fn messages() -> &'static Messages {
    static MESSAGES: OnceLock<Messages> = OnceLock::new();
    MESSAGES.get_or_init(|| {
        let mut map: HashMap<String, String> = HashMap::new();
        for line in include_str!("messages.properties").lines() {
            let line = line.trim();
            let (key, value) = line.split_once('=').unwrap_or((line, ""));
            map.insert(key.to_owned(), unicode_unescape(value));
        }
        // `get_string` gives `!key!` for a missing key.
        let get = |key: &str| -> Vec<char> {
            map.get(key).cloned().unwrap_or_else(|| format!("!{key}!")).chars().collect()
        };
        let mut cjk_map = HashMap::new();
        for key in KANJI_KEYS {
            let class = get(&format!("NGram.KANJI_{key}"));
            if let Some(&representative) = class.first() {
                for ch in class {
                    cjk_map.insert(ch, representative);
                }
            }
        }
        Messages {
            latin1_excluded: get("NGram.LATIN1_EXCLUDE"),
            normalized_vi_chars: ["0300", "0301", "0303", "0309", "0323"]
                .iter()
                .map(|k| get(&format!("NORMALIZED_VI_CHARS_{k}")))
                .collect(),
            to_normalize_vi_chars: get("TO_NORMALIZE_VI_CHARS"),
            dmark_class: get("DMARK_CLASS"),
            cjk_map,
        }
    })
}

/// `NGram.normalize`: maps a character to the one its n-grams use. The
/// Unicode blocks are those of `unicode_block.py`.
pub fn normalize(ch: char) -> char {
    let cp = u32::from(ch);
    match cp {
        // Basic Latin
        0x0000..=0x007F => {
            if ch < 'A' || ('Z' < ch && ch < 'a') || 'z' < ch {
                ' '
            } else {
                ch
            }
        }
        // Latin-1 Supplement
        0x0080..=0x00FF => {
            if messages().latin1_excluded.contains(&ch) {
                ' '
            } else {
                ch
            }
        }
        // Latin Extended-B: normalization for Romanian
        0x0180..=0x024F => match ch {
            '\u{0219}' => '\u{015f}',
            '\u{021b}' => '\u{0163}',
            _ => ch,
        },
        // General Punctuation
        0x2000..=0x206F => ' ',
        // Arabic: Farsi yeh => Arabic yeh
        0x0600..=0x06FF => {
            if ch == '\u{06cc}' {
                '\u{064a}'
            } else {
                ch
            }
        }
        // Latin Extended Additional
        0x1E00..=0x1EFF => {
            if ch >= '\u{1ea0}' {
                '\u{1ec3}'
            } else {
                ch
            }
        }
        // Hiragana
        0x3040..=0x309F => '\u{3042}',
        // Katakana
        0x30A0..=0x30FF => '\u{30a2}',
        // Bopomofo, Bopomofo Extended
        0x3100..=0x312F | 0x31A0..=0x31BF => '\u{3105}',
        // CJK Unified Ideographs
        0x4E00..=0x9FFF => messages().cjk_map.get(&ch).copied().unwrap_or(ch),
        // Hangul Syllables
        0xAC00..=0xD7AF => '\u{ac00}',
        _ => ch,
    }
}

/// `NGram.normalize_vi`: an alphabet followed by a combining diacritical
/// mark (U+03xx) becomes the precomposed U+1Exx character.
pub fn normalize_vi(text: &str) -> String {
    let m = messages();
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if let (Some(alphabet), Some(next)) =
            (m.to_normalize_vi_chars.iter().position(|x| *x == c), chars.get(i + 1))
            && let Some(dmark) = m.dmark_class.iter().position(|x| x == next)
            && let Some(&replacement) =
                m.normalized_vi_chars.get(dmark).and_then(|row| row.get(alphabet))
        {
            out.push(replacement);
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Python's `str.isupper()` for one character.
fn is_upper(ch: char) -> bool {
    ch.is_uppercase()
}

/// `NGram`: the buffer of the last three normalized characters.
#[derive(Debug, Clone)]
pub struct NGram {
    grams: Vec<char>,
    /// `capitalword`: the buffer is inside a word of capitals.
    pub capitalword: bool,
}

impl Default for NGram {
    fn default() -> Self {
        Self::new()
    }
}

impl NGram {
    /// An empty buffer (`' '`).
    pub fn new() -> Self {
        Self { grams: vec![' '], capitalword: false }
    }

    /// `add_char`: appends a character into the buffer.
    pub fn add_char(&mut self, ch: char) {
        let ch = normalize(ch);
        let last_char = self.grams.last().copied().unwrap_or(' ');
        if last_char == ' ' {
            self.grams = vec![' '];
            self.capitalword = false;
            if ch == ' ' {
                return;
            }
        } else if self.grams.len() >= N_GRAM {
            self.grams.remove(0);
        }
        self.grams.push(ch);
        if is_upper(ch) {
            if is_upper(last_char) {
                self.capitalword = true;
            }
        } else {
            self.capitalword = false;
        }
    }

    /// `get(n)`: the n-gram, if there is one.
    pub fn get(&self, n: usize) -> Option<String> {
        if self.capitalword || !(1..=N_GRAM).contains(&n) || self.grams.len() < n {
            return None;
        }
        if n == 1 {
            let ch = *self.grams.last()?;
            if ch == ' ' {
                return None;
            }
            return Some(ch.to_string());
        }
        Some(self.grams[self.grams.len() - n..].iter().collect())
    }
}

/// `LangProfile`: the n-gram frequencies of one language.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LangProfile {
    /// The language code.
    pub name: Option<String>,
    /// The frequency of every n-gram.
    #[serde(default)]
    pub freq: HashMap<String, i64>,
    /// The number of 1-, 2- and 3-grams.
    #[serde(default = "zero_words")]
    pub n_words: Vec<i64>,
}

fn zero_words() -> Vec<i64> {
    vec![0; N_GRAM]
}

impl LangProfile {
    const MINIMUM_FREQ: i64 = 2;
    const LESS_FREQ_RATIO: i64 = 100_000;

    /// An empty profile of `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self { name: Some(name.into()), freq: HashMap::new(), n_words: zero_words() }
    }

    /// `add`: counts one n-gram.
    pub fn add(&mut self, gram: &str) {
        if self.name.is_none() {
            return;
        }
        let length = gram.chars().count();
        if !(1..=N_GRAM).contains(&length) {
            return;
        }
        if let Some(n) = self.n_words.get_mut(length - 1) {
            *n += 1;
        }
        *self.freq.entry(gram.to_owned()).or_insert(0) += 1;
    }

    /// `omit_less_freq`: drops rare n-grams and noise Latin alphabets.
    pub fn omit_less_freq(&mut self) {
        if self.name.is_none() {
            return;
        }
        let first = self.n_words.first().copied().unwrap_or(0);
        let threshold = first.div_euclid(Self::LESS_FREQ_RATIO).max(Self::MINIMUM_FREQ);
        let mut roman = 0;
        let keys: Vec<String> = self.freq.keys().cloned().collect();
        for key in &keys {
            let count = self.freq.get(key).copied().unwrap_or(0);
            if count <= threshold {
                self.remove_gram(key, count);
            } else if key.chars().count() == 1 && key.chars().all(|c| c.is_ascii_alphabetic()) {
                roman += count;
            }
        }
        if roman < self.n_words.first().copied().unwrap_or(0).div_euclid(3) {
            let keys: Vec<String> = self.freq.keys().cloned().collect();
            for key in keys {
                if key.chars().any(|c| c.is_ascii_alphabetic()) {
                    let count = self.freq.get(&key).copied().unwrap_or(0);
                    self.remove_gram(&key, count);
                }
            }
        }
    }

    fn remove_gram(&mut self, key: &str, count: i64) {
        let length = key.chars().count();
        // Python indexes `n_words[len(key) - 1]`.
        let index = if length == 0 { self.n_words.len().wrapping_sub(1) } else { length - 1 };
        if let Some(n) = self.n_words.get_mut(index) {
            *n -= count;
        }
        self.freq.remove(key);
    }

    /// `update`: counts the n-grams of a text.
    pub fn update(&mut self, text: &str) {
        let text = normalize_vi(text);
        let mut gram = NGram::new();
        for ch in text.chars() {
            gram.add_char(ch);
            for n in 1..=N_GRAM {
                if let Some(g) = gram.get(n) {
                    self.add(&g);
                }
            }
        }
    }
}

/// `DetectorFactory`: the loaded profiles.
#[derive(Debug, Clone, Default)]
pub struct DetectorFactory {
    word_index: HashMap<String, usize>,
    word_probs: Vec<Vec<f64>>,
    langlist: Vec<String>,
    /// `seed`: the seed of every detector made (`None`: from the system).
    pub seed: Option<u64>,
}

impl DetectorFactory {
    /// A factory without profiles.
    pub fn new() -> Self {
        Self::default()
    }

    /// `load_json_profile`: loads profiles from JSON strings.
    pub fn load_json_profile(&mut self, json_profiles: &[&str]) -> LangResult<()> {
        let langsize = json_profiles.len();
        if langsize < 2 {
            return Err(LangDetectError::new(
                ErrorCode::NeedLoadProfileError,
                "Need more than 2 profiles.",
            ));
        }
        for (index, json) in json_profiles.iter().enumerate() {
            let profile: LangProfile = serde_json::from_str(json).map_err(|_| {
                LangDetectError::new(ErrorCode::FormatError, "Profile format error.")
            })?;
            // Any failure, a duplicate language included, is a format error.
            self.add_profile(&profile, index, langsize).map_err(|_| {
                LangDetectError::new(ErrorCode::FormatError, "Profile format error.")
            })?;
        }
        Ok(())
    }

    /// `add_profile`: adds the profile as language `index` of `langsize`.
    pub fn add_profile(
        &mut self,
        profile: &LangProfile,
        index: usize,
        langsize: usize,
    ) -> LangResult<()> {
        let lang = profile.name.clone().unwrap_or_default();
        if self.langlist.contains(&lang) {
            return Err(LangDetectError::new(
                ErrorCode::DuplicateLangError,
                "Duplicate the same language profile.",
            ));
        }
        self.langlist.push(lang);
        for (word, &count) in &profile.freq {
            let slot = match self.word_index.get(word) {
                Some(&slot) => slot,
                None => {
                    self.word_probs.push(vec![0.0; langsize]);
                    let slot = self.word_probs.len() - 1;
                    self.word_index.insert(word.clone(), slot);
                    slot
                }
            };
            let length = word.chars().count();
            if (1..=N_GRAM).contains(&length) {
                let n_words = profile.n_words.get(length - 1).copied().ok_or_else(|| {
                    LangDetectError::new(ErrorCode::FormatError, "Profile format error.")
                })?;
                #[allow(clippy::cast_precision_loss)]
                let prob = count as f64 / n_words as f64;
                let cell = self.word_probs.get_mut(slot).and_then(|row| row.get_mut(index));
                match cell {
                    Some(cell) => *cell = prob,
                    None => {
                        return Err(LangDetectError::new(
                            ErrorCode::FormatError,
                            "Profile format error.",
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// `clear`: forgets every profile.
    pub fn clear(&mut self) {
        self.langlist.clear();
        self.word_index.clear();
        self.word_probs.clear();
    }

    /// `create(alpha)`: a detector of these profiles.
    pub fn create(&self, alpha: Option<f64>) -> LangResult<Detector<'_>> {
        if self.langlist.is_empty() {
            return Err(LangDetectError::new(
                ErrorCode::NeedLoadProfileError,
                "Need to load profiles.",
            ));
        }
        let mut detector = Detector::new(self);
        if let Some(alpha) = alpha {
            detector.set_alpha(alpha);
        }
        Ok(detector)
    }

    /// `set_seed`.
    pub fn set_seed(&mut self, seed: Option<u64>) {
        self.seed = seed;
    }

    /// `get_lang_list`.
    pub fn get_lang_list(&self) -> Vec<String> {
        self.langlist.clone()
    }
}

/// The profiles of the package, in file-name order.
///
/// Python's `load_profile` takes the order of `os.listdir`, which depends on
/// the file system: NTFS and APFS list these names sorted, as here, while
/// ext4 lists them in hash order. The order numbers the languages, which
/// decides ties between equally probable languages and the order of the
/// floating-point sums that normalise probabilities, so Python's results
/// can differ in the last digits from one file system to another. This
/// port gives the sorted-listing results everywhere.
const PROFILES: &[&str] = &[
    include_str!("profiles/af"),
    include_str!("profiles/ar"),
    include_str!("profiles/bg"),
    include_str!("profiles/bn"),
    include_str!("profiles/ca"),
    include_str!("profiles/cs"),
    include_str!("profiles/cy"),
    include_str!("profiles/da"),
    include_str!("profiles/de"),
    include_str!("profiles/el"),
    include_str!("profiles/en"),
    include_str!("profiles/es"),
    include_str!("profiles/et"),
    include_str!("profiles/fa"),
    include_str!("profiles/fi"),
    include_str!("profiles/fr"),
    include_str!("profiles/gu"),
    include_str!("profiles/he"),
    include_str!("profiles/hi"),
    include_str!("profiles/hr"),
    include_str!("profiles/hu"),
    include_str!("profiles/id"),
    include_str!("profiles/it"),
    include_str!("profiles/ja"),
    include_str!("profiles/kn"),
    include_str!("profiles/ko"),
    include_str!("profiles/lt"),
    include_str!("profiles/lv"),
    include_str!("profiles/mk"),
    include_str!("profiles/ml"),
    include_str!("profiles/mr"),
    include_str!("profiles/ne"),
    include_str!("profiles/nl"),
    include_str!("profiles/no"),
    include_str!("profiles/pa"),
    include_str!("profiles/pl"),
    include_str!("profiles/pt"),
    include_str!("profiles/ro"),
    include_str!("profiles/ru"),
    include_str!("profiles/sk"),
    include_str!("profiles/sl"),
    include_str!("profiles/so"),
    include_str!("profiles/sq"),
    include_str!("profiles/sv"),
    include_str!("profiles/sw"),
    include_str!("profiles/ta"),
    include_str!("profiles/te"),
    include_str!("profiles/th"),
    include_str!("profiles/tl"),
    include_str!("profiles/tr"),
    include_str!("profiles/uk"),
    include_str!("profiles/ur"),
    include_str!("profiles/vi"),
    include_str!("profiles/zh-cn"),
    include_str!("profiles/zh-tw"),
];

/// The seed `DetectorFactory.seed` holds for the module-level factory.
static DEFAULT_SEED: Mutex<Option<u64>> = Mutex::new(None);

/// `DetectorFactory.seed = seed` for the module-level `detect` and
/// `detect_langs`.
pub fn set_default_seed(seed: Option<u64>) {
    if let Ok(mut guard) = DEFAULT_SEED.lock() {
        *guard = seed;
    }
}

/// `init_factory`: the factory of the package's profiles, loaded once.
pub fn default_factory() -> LangResult<&'static DetectorFactory> {
    static FACTORY: OnceLock<LangResult<DetectorFactory>> = OnceLock::new();
    FACTORY
        .get_or_init(|| {
            let mut factory = DetectorFactory::new();
            // `load_profile` reports a profile that fails to load as a
            // format error naming the file.
            for (index, json) in PROFILES.iter().enumerate() {
                let profile: LangProfile = serde_json::from_str(json).map_err(|_| {
                    LangDetectError::new(ErrorCode::FormatError, "Profile format error")
                })?;
                factory.add_profile(&profile, index, PROFILES.len())?;
            }
            Ok(factory)
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn module_detector() -> LangResult<Detector<'static>> {
    let mut detector = default_factory()?.create(None)?;
    detector.seed = DEFAULT_SEED.lock().map(|g| *g).unwrap_or(None);
    Ok(detector)
}

/// `langdetect.detect`: the most probable language of `text`.
pub fn detect(text: &str) -> LangResult<String> {
    let mut detector = module_detector()?;
    detector.append(text);
    detector.detect()
}

/// `langdetect.detect_langs`: the languages of `text` above probability 0.1,
/// most probable first.
pub fn detect_langs(text: &str) -> LangResult<Vec<Language>> {
    let mut detector = module_detector()?;
    detector.append(text);
    detector.get_probabilities()
}

fn url_re() -> &'static Option<Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"https?://[-_.?&~;+=/#0-9A-Za-z]{1,2076}").ok())
}

fn mail_re() -> &'static Option<Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[-_.0-9A-Za-z]{1,64}@[-_0-9A-Za-z]{1,255}[-_.0-9A-Za-z]{1,255}").ok()
    })
}

/// `Detector`: detects the language of the text appended to it.
#[derive(Debug, Clone)]
pub struct Detector<'a> {
    factory: &'a DetectorFactory,
    /// `seed`: the seed of the random trials (`None`: from the system).
    pub seed: Option<u64>,
    random: PyRandom,
    text: Vec<char>,
    langprob: Option<Vec<f64>>,
    alpha: f64,
    n_trial: usize,
    max_text_length: usize,
    prior_map: Option<Vec<f64>>,
}

impl<'a> Detector<'a> {
    const ALPHA_DEFAULT: f64 = 0.5;
    const ALPHA_WIDTH: f64 = 0.05;
    const ITERATION_LIMIT: usize = 1000;
    const PROB_THRESHOLD: f64 = 0.1;
    const CONV_THRESHOLD: f64 = 0.99999;
    const BASE_FREQ: f64 = 10000.0;
    /// `UNKNOWN_LANG`.
    pub const UNKNOWN_LANG: &'static str = "unknown";

    /// A detector of the factory's profiles.
    pub fn new(factory: &'a DetectorFactory) -> Self {
        Self {
            factory,
            seed: factory.seed,
            random: PyRandom::new(),
            text: Vec::new(),
            langprob: None,
            alpha: Self::ALPHA_DEFAULT,
            n_trial: 7,
            max_text_length: 10000,
            prior_map: None,
        }
    }

    /// `set_alpha`.
    pub fn set_alpha(&mut self, alpha: f64) {
        self.alpha = alpha;
    }

    /// `set_max_text_length` (default 10000 characters).
    pub fn set_max_text_length(&mut self, max_text_length: usize) {
        self.max_text_length = max_text_length;
    }

    /// `set_prior_map`: prior probabilities of languages.
    pub fn set_prior_map(&mut self, prior_map: &HashMap<String, f64>) -> LangResult<()> {
        let mut prior = vec![0.0; self.factory.langlist.len()];
        let mut sump = 0.0;
        for (i, lang) in self.factory.langlist.iter().enumerate() {
            if let Some(&p) = prior_map.get(lang) {
                if p < 0.0 {
                    return Err(LangDetectError::new(
                        ErrorCode::InitParamError,
                        "Prior probability must be non-negative.",
                    ));
                }
                prior[i] = p;
                sump += p;
            }
        }
        if sump <= 0.0 {
            return Err(LangDetectError::new(
                ErrorCode::InitParamError,
                "More one of prior probability must be non-zero.",
            ));
        }
        for p in &mut prior {
            *p /= sump;
        }
        self.prior_map = Some(prior);
        Ok(())
    }

    /// `append`: adds text, without URLs and e-mail addresses, up to the
    /// maximum length, collapsing runs of spaces.
    pub fn append(&mut self, text: &str) {
        let text = match url_re() {
            Some(re) => re.replace_all(text, " ").into_owned(),
            None => text.to_owned(),
        };
        let text = match mail_re() {
            Some(re) => re.replace_all(&text, " ").into_owned(),
            None => text,
        };
        let text = normalize_vi(&text);
        let mut pre: Option<char> = None;
        for ch in text.chars().take(self.max_text_length) {
            if ch != ' ' || pre != Some(' ') {
                self.text.push(ch);
            }
            pre = Some(ch);
        }
    }

    /// `cleaning_text`: drops Latin letters from text mostly not Latin.
    fn cleaning_text(&mut self) {
        let mut latin_count = 0usize;
        let mut non_latin_count = 0usize;
        for &ch in &self.text {
            if ('A'..='z').contains(&ch) {
                latin_count += 1;
            } else if ch >= '\u{0300}' {
                // Python compares `unicode_block(ch)` (an int) with the
                // string 'Latin Extended Additional', which is never equal.
                non_latin_count += 1;
            }
        }
        if latin_count * 2 < non_latin_count {
            self.text.retain(|ch| !('A'..='z').contains(ch));
        }
    }

    /// `detect`: the most probable language, or `unknown`.
    pub fn detect(&mut self) -> LangResult<String> {
        let probabilities = self.get_probabilities()?;
        Ok(probabilities
            .into_iter()
            .next()
            .map_or_else(|| Self::UNKNOWN_LANG.to_owned(), |l| l.lang))
    }

    /// `get_probabilities`: the languages above probability 0.1.
    pub fn get_probabilities(&mut self) -> LangResult<Vec<Language>> {
        if self.langprob.is_none() {
            self.detect_block()?;
        }
        Ok(self.sort_probability(self.langprob.as_deref().unwrap_or_default()))
    }

    fn detect_block(&mut self) -> LangResult<()> {
        self.cleaning_text();
        let ngrams = self.extract_ngrams();
        if ngrams.is_empty() {
            return Err(LangDetectError::new(ErrorCode::CantDetectError, "No features in text."));
        }
        let langsize = self.factory.langlist.len();
        let mut langprob = vec![0.0; langsize];
        self.random.seed(self.seed);
        for _ in 0..self.n_trial {
            let mut prob = self.init_probability();
            let alpha = self.alpha + self.random.gauss(0.0, 1.0) * Self::ALPHA_WIDTH;
            let mut i = 0usize;
            loop {
                let word = ngrams[self.random.randbelow(ngrams.len())];
                self.update_lang_prob(&mut prob, word, alpha);
                if i.is_multiple_of(5)
                    && (normalize_prob(&mut prob) > Self::CONV_THRESHOLD
                        || i >= Self::ITERATION_LIMIT)
                {
                    break;
                }
                i += 1;
            }
            #[allow(clippy::cast_precision_loss)]
            let n_trial = self.n_trial as f64;
            for (total, p) in langprob.iter_mut().zip(&prob) {
                *total += p / n_trial;
            }
        }
        self.langprob = Some(langprob);
        Ok(())
    }

    fn init_probability(&self) -> Vec<f64> {
        if let Some(prior) = &self.prior_map {
            return prior.clone();
        }
        let n = self.factory.langlist.len();
        #[allow(clippy::cast_precision_loss)]
        let p = 1.0 / n as f64;
        vec![p; n]
    }

    /// `_extract_ngrams`: the known n-grams of the text, as word slots.
    fn extract_ngrams(&self) -> Vec<usize> {
        let mut result = Vec::new();
        let mut ngram = NGram::new();
        let mut w = String::new();
        for &ch in &self.text {
            ngram.add_char(ch);
            if ngram.capitalword {
                continue;
            }
            for n in 1..=N_GRAM {
                if ngram.grams.len() < n {
                    break;
                }
                w.clear();
                w.extend(&ngram.grams[ngram.grams.len() - n..]);
                if !w.is_empty()
                    && w != " "
                    && let Some(&slot) = self.factory.word_index.get(&w)
                {
                    result.push(slot);
                }
            }
        }
        result
    }

    fn update_lang_prob(&self, prob: &mut [f64], word: usize, alpha: f64) {
        let Some(lang_prob_map) = self.factory.word_probs.get(word) else {
            return;
        };
        let weight = alpha / Self::BASE_FREQ;
        for (p, w) in prob.iter_mut().zip(lang_prob_map) {
            *p *= weight + w;
        }
    }

    fn sort_probability(&self, prob: &[f64]) -> Vec<Language> {
        let mut result: Vec<Language> = self
            .factory
            .langlist
            .iter()
            .zip(prob)
            .filter(|(_, p)| **p > Self::PROB_THRESHOLD)
            .map(|(lang, p)| Language { lang: lang.clone(), prob: *p })
            .collect();
        // `sort(reverse=True)` is stable: equal probabilities keep their order.
        result.sort_by(|a, b| b.prob.partial_cmp(&a.prob).unwrap_or(std::cmp::Ordering::Equal));
        result
    }
}

/// Python 3.12's `sum()` of floats: Neumaier's compensated summation.
fn py_sum(values: &[f64]) -> f64 {
    let mut iter = values.iter();
    let Some(&first) = iter.next() else {
        return 0.0;
    };
    // `0 + first` is the start of the float loop.
    let mut f_result = 0.0 + first;
    let mut c = 0.0;
    for &x in iter {
        let t = f_result + x;
        if f_result.abs() >= x.abs() {
            c += (f_result - t) + x;
        } else {
            c += (x - t) + f_result;
        }
        f_result = t;
    }
    if c != 0.0 && c.is_finite() {
        f_result += c;
    }
    f_result
}

/// `_normalize_prob`: normalizes and gives the largest probability.
fn normalize_prob(prob: &mut [f64]) -> f64 {
    let sump = py_sum(prob);
    let mut maxp = 0.0;
    for p in prob.iter_mut() {
        let q = *p / sump;
        if maxp < q {
            maxp = q;
        }
        *p = q;
    }
    maxp
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn factory() -> DetectorFactory {
        let mut factory = DetectorFactory::new();
        for (index, (name, training)) in [
            ("en", "a a a b b c c d e"),
            ("fr", "a b b c c c d d d"),
            ("ja", "\u{3042} \u{3042} \u{3042} \u{3044} \u{3046} \u{3048} \u{3048}"),
        ]
        .into_iter()
        .enumerate()
        {
            let mut profile = LangProfile::new(name);
            for w in training.split_whitespace() {
                profile.add(w);
            }
            factory.add_profile(&profile, index, 3).unwrap();
        }
        factory.set_seed(Some(0));
        factory
    }

    fn detect_with(factory: &DetectorFactory, text: &str) -> String {
        let mut detector = factory.create(None).unwrap();
        detector.append(text);
        detector.detect().unwrap()
    }

    #[test]
    fn detector_tests_of_the_package() {
        let factory = factory();
        assert_eq!(detect_with(&factory, "a"), "en");
        assert_eq!(detect_with(&factory, "b d"), "fr");
        assert_eq!(detect_with(&factory, "d e"), "en");
        assert_eq!(detect_with(&factory, "\u{3042}\u{3042}\u{3042}\u{3042}a"), "ja");
        assert_eq!(factory.get_lang_list(), ["en", "fr", "ja"]);
        let mut factory = factory;
        factory.clear();
        factory
            .load_json_profile(&[
                r#"{"freq":{"A":3,"B":6,"C":3,"AB":2,"BC":1,"ABC":2,"BBC":1,"CBA":1},"n_words":[12,3,4],"name":"lang1"}"#,
                r#"{"freq":{"A":6,"B":3,"C":3,"AA":3,"AB":2,"ABC":1,"ABA":1,"CAA":1},"n_words":[12,5,3],"name":"lang2"}"#,
            ])
            .unwrap();
        assert_eq!(factory.get_lang_list(), ["lang1", "lang2"]);
        let mut detector = factory.create(None).unwrap();
        detector.append("123 !!");
        assert_eq!(detector.detect().unwrap_err().code, ErrorCode::CantDetectError);
    }

    #[test]
    fn ngram_tests_of_the_package() {
        assert_eq!(normalize('\u{0000}'), ' ');
        assert_eq!(normalize('\u{0041}'), 'A');
        assert_eq!(normalize('\u{005b}'), ' ');
        assert_eq!(normalize('\u{0080}'), '\u{0080}');
        assert_eq!(normalize('\u{00a0}'), ' ');
        assert_eq!(normalize('\u{00a1}'), '\u{00a1}');
        assert_eq!(normalize('\u{0219}'), '\u{015f}');
        assert_eq!(normalize('\u{021b}'), '\u{0163}');
        // NGram.KANJI_1_0 maps to its first character.
        assert_eq!(normalize('\u{6934}'), '\u{4F7C}');
        let mut ngram = NGram::new();
        assert_eq!(ngram.get(1), None);
        ngram.add_char(' ');
        assert_eq!(ngram.get(1), None);
        ngram.add_char('A');
        assert_eq!(ngram.get(1).as_deref(), Some("A"));
        assert_eq!(ngram.get(2).as_deref(), Some(" A"));
        assert_eq!(ngram.get(3), None);
        ngram.add_char('\u{06cc}');
        assert_eq!(ngram.get(3).as_deref(), Some(" A\u{064a}"));
        ngram.add_char('\u{1ea0}');
        assert_eq!(ngram.get(3).as_deref(), Some("A\u{064a}\u{1ec3}"));
        ngram.add_char('\u{3044}');
        ngram.add_char('\u{30a4}');
        ngram.add_char('\u{3106}');
        ngram.add_char('\u{ac01}');
        assert_eq!(ngram.get(3).as_deref(), Some("\u{30a2}\u{3105}\u{ac00}"));
        ngram.add_char('\u{2010}');
        assert_eq!(ngram.get(1), None);
        assert_eq!(ngram.get(3).as_deref(), Some("\u{3105}\u{ac00} "));
        ngram.add_char('a');
        assert_eq!(ngram.get(2).as_deref(), Some(" a"));
        assert_eq!(ngram.get(3), None);

        let mut ngram = NGram::new();
        ngram.add_char('A');
        ngram.add_char('1');
        assert_eq!(ngram.get(1), None);
        assert_eq!(ngram.get(3).as_deref(), Some(" A "));
        ngram.add_char('B');
        assert_eq!(ngram.get(2).as_deref(), Some(" B"));

        assert_eq!(normalize_vi(""), "");
        assert_eq!(normalize_vi("ABC"), "ABC");
        assert_eq!(normalize_vi("\u{0041}\u{0300}"), "\u{00C0}");
        assert_eq!(normalize_vi("\u{0059}\u{0300}"), "\u{1EF2}");
        assert_eq!(normalize_vi("\u{00C2}\u{0300}"), "\u{1EA6}");
        assert_eq!(normalize_vi("\u{00CA}\u{0300}"), "\u{1EC0}");
    }

    #[test]
    fn profile_counts() {
        let mut profile = LangProfile::new("x");
        profile.update("ab ab");
        assert_eq!(profile.freq["a"], 2);
        assert_eq!(profile.freq[" ab"], 2);
        assert_eq!(profile.n_words, [4, 5, 3]);
        profile.omit_less_freq();
        assert!(profile.freq.is_empty());
    }

    #[test]
    fn python_sum_compensates() {
        assert_eq!(py_sum(&[0.1; 10]), 1.0);
        assert_eq!(py_sum(&[1e100, 1.0, -1e100, 1.0]), 2.0);
    }

    #[test]
    fn detects_with_the_package_profiles() {
        set_default_seed(Some(0));
        assert_eq!(default_factory().unwrap().get_lang_list().len(), 55);
        assert_eq!(
            detect("This is a sample text written in English to see what language it is.").unwrap(),
            "en"
        );
        assert_eq!(
            detect("Ceci est un texte rédigé en français pour vérifier la détection.").unwrap(),
            "fr"
        );
        let first = detect_langs("Das ist ein kurzer deutscher Satz über das Wetter.").unwrap();
        let again = detect_langs("Das ist ein kurzer deutscher Satz über das Wetter.").unwrap();
        assert_eq!(first, again);
        assert_eq!(first[0].lang, "de");
        assert_eq!(detect("这是一个用中文写的句子，用来测试语言检测。").unwrap(), "zh-cn");
        assert_eq!(detect("1234 5678").unwrap_err().code, ErrorCode::CantDetectError);
        assert_eq!(Language { lang: "en".into(), prob: 1.0 }.to_string(), "en:1.0");
    }
}
