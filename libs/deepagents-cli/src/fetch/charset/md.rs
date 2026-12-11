//! `charset_normalizer.md`: the mess detector.

use super::tables::chars;

/// `_LATIN` and the other `_character_flags` bits.
pub(crate) const LATIN: u32 = 1;
const ACCENTUATED: u32 = 2;
pub(crate) const CJK: u32 = 4;
const HANGUL: u32 = 8;
const KATAKANA: u32 = 16;
const HIRAGANA: u32 = 32;
const THAI: u32 = 64;
const ARABIC: u32 = 128;
const ARABIC_ISOLATED_FORM: u32 = 256;
const HALFWIDTH_KATAKANA: u32 = 512;
const LIGATURE: u32 = 1024;
const SUPERSCRIPT: u32 = 2048;
const SENTENCE_OPEN_PUNCTUATION: u32 = 4096;
const GLYPH: u32 = CJK | HANGUL | KATAKANA | HIRAGANA | THAI;

/// `md.CharInfo`, from the generated table.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CharInfo {
    bits: u32,
    /// Index into [`chars::RANGES`]; `RANGES.len()` is `None`.
    pub(crate) range: u16,
    pub(crate) is_ascii: bool,
    pub(crate) unaccented: char,
}

macro_rules! bit {
    ($name:ident, $bit:expr) => {
        pub(crate) const fn $name(&self) -> bool {
            self.bits & (1 << $bit) != 0
        }
    };
}

macro_rules! flag {
    ($name:ident, $flag:expr) => {
        pub(crate) const fn $name(&self) -> bool {
            self.flags() & $flag != 0
        }
    };
}

impl CharInfo {
    bit!(printable, 0);
    bit!(alpha, 1);
    bit!(upper, 2);
    bit!(lower, 3);
    bit!(space, 4);
    bit!(digit, 5);
    bit!(punct, 6);
    bit!(sym, 7);
    bit!(sep, 8);
    bit!(emoticon, 9);
    bit!(safe, 10);
    bit!(common_cjk, 11);
    flag!(accentuated, ACCENTUATED);
    flag!(latin, LATIN);
    flag!(is_cjk, CJK);
    flag!(is_katakana, KATAKANA);
    flag!(is_halfwidth_katakana, HALFWIDTH_KATAKANA);
    flag!(is_arabic, ARABIC);
    flag!(is_arabic_isolated_form, ARABIC_ISOLATED_FORM);
    flag!(is_ligature, LIGATURE);
    flag!(is_superscript, SUPERSCRIPT);
    flag!(is_sentence_open_punctuation, SENTENCE_OPEN_PUNCTUATION);
    flag!(is_glyph, GLYPH);

    pub(crate) const fn flags(&self) -> u32 {
        self.bits >> 12
    }

    pub(crate) const fn case_variable(&self) -> bool {
        self.lower() != self.upper()
    }
}

/// `_char_info(character)`.
pub(crate) fn char_info(c: char) -> CharInfo {
    let cp = u64::from(u32::from(c));
    let index = chars::RUNS.partition_point(|&run| (run >> 40) <= cp).saturating_sub(1);
    let run = chars::RUNS[index];
    let bits = u32::try_from(run & 0x0fff_ffff).unwrap_or(0);
    let range = u16::try_from((run >> 28) & 0xfff).unwrap_or(u16::MAX);
    let unaccented = match chars::UNACCENTED.binary_search_by_key(&u32::from(c), |&(a, _)| a) {
        Ok(i) => char::from_u32(chars::UNACCENTED[i].1).unwrap_or(c),
        Err(_) => c,
    };
    CharInfo { bits, range, is_ascii: c.is_ascii(), unaccented }
}

/// `is_suspiciously_successive_range` over range indices.
pub(crate) fn is_suspiciously_successive_range(a: u16, b: u16) -> bool {
    let n = chars::RANGES.len() + 1;
    let index = usize::from(a) * n + usize::from(b);
    chars::SUSPICIOUS[index / 64] & (1 << (index % 64)) != 0
}

#[derive(Default)]
struct TooManySymbolOrPunctuation {
    punctuation_count: u32,
    symbol_count: u32,
    character_count: u32,
    last_printable_char: Option<char>,
}

impl TooManySymbolOrPunctuation {
    fn feed(&mut self, c: char, info: &CharInfo) {
        self.character_count += 1;
        if Some(c) != self.last_printable_char && !info.safe() {
            if info.punct() {
                self.punctuation_count += 1;
            } else if !info.digit() && info.sym() && !info.emoticon() {
                self.symbol_count += 2;
            }
        }
        self.last_printable_char = Some(c);
    }

    fn ratio(&self) -> f64 {
        if self.character_count == 0 {
            return 0.0;
        }
        let ratio =
            f64::from(self.punctuation_count + self.symbol_count) / f64::from(self.character_count);
        if ratio >= 0.3 { ratio } else { 0.0 }
    }
}

#[derive(Default)]
struct TooManyAccentuated {
    character_count: u32,
    accentuated_count: u32,
}

impl TooManyAccentuated {
    fn feed(&mut self, info: &CharInfo) {
        self.character_count += 1;
        if info.accentuated() {
            self.accentuated_count += 1;
        }
    }

    fn ratio(&self) -> f64 {
        if self.character_count < 8 {
            return 0.0;
        }
        let ratio = f64::from(self.accentuated_count) / f64::from(self.character_count);
        if ratio >= 0.35 { ratio } else { 0.0 }
    }
}

#[derive(Default)]
struct Unprintable {
    unprintable_count: u32,
    character_count: u32,
    has_escape: bool,
}

impl Unprintable {
    fn feed(&mut self, c: char, info: &CharInfo) {
        if c == '\u{1b}' {
            self.has_escape = true;
        }
        if !info.printable() && !info.space() && c != '\u{1a}' && c != '\u{feff}' {
            self.unprintable_count += 1;
        }
        self.character_count += 1;
    }

    fn ratio(&self) -> f64 {
        if self.character_count == 0 {
            return 0.0;
        }
        if self.has_escape {
            return 1.0;
        }
        f64::from(self.unprintable_count * 8) / f64::from(self.character_count)
    }
}

#[derive(Default)]
struct SuspiciousDuplicateAccent {
    successive_count: u32,
    character_count: u32,
    last_latin_character: Option<CharInfo>,
    last_was_accentuated: bool,
}

impl SuspiciousDuplicateAccent {
    fn feed(&mut self, info: &CharInfo) {
        self.character_count += 1;
        if let Some(last) = self.last_latin_character
            && info.accentuated()
            && self.last_was_accentuated
        {
            if info.upper() && last.upper() {
                self.successive_count += 1;
            }
            if info.unaccented == last.unaccented {
                self.successive_count += 1;
            }
        }
        self.last_latin_character = Some(*info);
        self.last_was_accentuated = info.accentuated();
    }

    fn ratio(&self) -> f64 {
        if self.character_count == 0 {
            return 0.0;
        }
        f64::from(self.successive_count * 2) / f64::from(self.character_count)
    }
}

#[derive(Default)]
struct SuspiciousRange {
    suspicious_successive_range_count: u32,
    character_count: u32,
    last_printable_range: Option<u16>,
}

impl SuspiciousRange {
    fn feed(&mut self, info: &CharInfo) {
        self.character_count += 1;
        if info.space() || info.punct() || info.safe() {
            self.last_printable_range = None;
            return;
        }
        let Some(a) = self.last_printable_range else {
            self.last_printable_range = Some(info.range);
            return;
        };
        let b = info.range;
        let none = u16::try_from(chars::RANGES.len()).unwrap_or(u16::MAX);
        if (a != b || a == none) && is_suspiciously_successive_range(a, b) {
            self.suspicious_successive_range_count += 1;
        }
        self.last_printable_range = Some(b);
    }

    fn ratio(&self) -> f64 {
        if self.character_count <= 13 {
            return 0.0;
        }
        f64::from(self.suspicious_successive_range_count * 2) / f64::from(self.character_count)
    }
}

#[derive(Default)]
#[allow(clippy::struct_excessive_bools)]
struct SuperWeirdWord {
    word_count: u32,
    foreign_long_count: u32,
    is_current_word_bad: bool,
    foreign_long_watch: bool,
    character_count: u32,
    bad_character_count: u32,
    buffer_length: u32,
    buffer_last_char_upper: bool,
    buffer_last_char_accentuated: bool,
    buffer_accent_count: u32,
    buffer_glyph_count: u32,
    buffer_upper_count: u32,
    buffer_first_lower: bool,
    buffer_has_non_ascii: bool,
    buffer_last_char_ligature: bool,
    buffer_has_internal_ligature: bool,
    is_current_word_invalid: bool,
    invalid_word_count: u32,
}

impl SuperWeirdWord {
    fn feed(&mut self, c: char, info: &CharInfo) {
        if info.alpha() {
            if self.buffer_last_char_ligature {
                self.buffer_has_internal_ligature = true;
            }
            self.buffer_last_char_ligature = info.is_ligature();
            if self.buffer_length == 0 {
                self.buffer_first_lower = info.lower();
            }
            self.buffer_length += 1;
            self.buffer_last_char_upper = info.upper();
            if info.upper() {
                self.buffer_upper_count += 1;
            }
            if !info.is_ascii {
                self.buffer_has_non_ascii = true;
            }
            self.buffer_last_char_accentuated = info.accentuated();
            if info.accentuated() {
                self.buffer_accent_count += 1;
            }
            if info.is_glyph() {
                self.buffer_glyph_count += 1;
            } else if !self.foreign_long_watch && (!info.latin() || info.accentuated()) {
                self.foreign_long_watch = true;
            }
            return;
        }
        if self.buffer_length == 0 {
            return;
        }
        if info.is_sentence_open_punctuation()
            || (info.is_superscript() && self.buffer_has_internal_ligature)
        {
            self.is_current_word_bad = true;
            self.is_current_word_invalid = true;
        }
        if info.space() || info.punct() || info.sep() {
            self.word_count += 1;
            let buffer_length = self.buffer_length;
            self.character_count += buffer_length;
            if buffer_length >= 4 {
                if f64::from(self.buffer_accent_count) / f64::from(buffer_length) >= 0.5 {
                    self.is_current_word_bad = true;
                } else if self.buffer_last_char_accentuated
                    && self.buffer_last_char_upper
                    && self.buffer_upper_count != buffer_length
                {
                    self.foreign_long_count += 1;
                    self.is_current_word_bad = true;
                } else if self.buffer_glyph_count == 1 {
                    self.is_current_word_bad = true;
                    self.foreign_long_count += 1;
                } else if self.buffer_has_non_ascii
                    && self.buffer_first_lower
                    && self.buffer_upper_count == buffer_length - 1
                {
                    self.foreign_long_count += 1;
                    self.is_current_word_bad = true;
                }
            }
            if buffer_length >= 24 && self.foreign_long_watch {
                let probable_camel_cased = self.buffer_upper_count > 0
                    && f64::from(self.buffer_upper_count) / f64::from(buffer_length) <= 0.3;
                if !probable_camel_cased {
                    self.foreign_long_count += 1;
                    self.is_current_word_bad = true;
                }
            }
            if self.is_current_word_bad {
                self.bad_character_count += buffer_length;
                self.is_current_word_bad = false;
            }
            if self.is_current_word_invalid {
                self.invalid_word_count += 1;
                self.is_current_word_invalid = false;
            }
            self.foreign_long_watch = false;
            self.buffer_length = 0;
            self.buffer_last_char_upper = false;
            self.buffer_last_char_accentuated = false;
            self.buffer_accent_count = 0;
            self.buffer_glyph_count = 0;
            self.buffer_upper_count = 0;
            self.buffer_first_lower = false;
            self.buffer_has_non_ascii = false;
            self.buffer_last_char_ligature = false;
            self.buffer_has_internal_ligature = false;
        } else if !matches!(c, '<' | '>' | '-' | '=' | '~' | '|' | '_')
            && !info.digit()
            && info.sym()
        {
            self.is_current_word_bad = true;
            self.buffer_length += 1;
            // `str.isupper()` of the symbol.
            self.buffer_last_char_upper = info.upper();
            self.buffer_last_char_accentuated = false;
        }
    }

    fn ratio(&self) -> f64 {
        if self.invalid_word_count > 0 {
            return 1.0;
        }
        if self.word_count <= 10 && self.foreign_long_count == 0 {
            return 0.0;
        }
        f64::from(self.bad_character_count) / f64::from(self.character_count)
    }
}

#[derive(Default)]
struct CjkUncommon {
    character_count: u32,
    uncommon_count: u32,
}

impl CjkUncommon {
    fn feed(&mut self, info: &CharInfo) {
        self.character_count += 1;
        if !info.common_cjk() {
            self.uncommon_count += 1;
        }
    }

    fn ratio(&self) -> f64 {
        if self.character_count < 4 {
            return 0.0;
        }
        let usage = (2.0 * f64::from(self.uncommon_count) - f64::from(self.character_count))
            / f64::from(5 * self.character_count.max(16));
        usage.max(0.0)
    }
}

#[derive(Default)]
struct SuspiciousKatakana {
    katakana_count: u32,
    halfwidth_katakana_count: u32,
    cjk_count: u32,
    uncommon_cjk_count: u32,
}

impl SuspiciousKatakana {
    fn feed(&mut self, info: &CharInfo) {
        if info.is_katakana() {
            self.katakana_count += 1;
            if info.is_halfwidth_katakana() {
                self.halfwidth_katakana_count += 1;
            }
            return;
        }
        self.cjk_count += 1;
        if !info.common_cjk() {
            self.uncommon_cjk_count += 1;
        }
    }

    fn ratio(&self) -> f64 {
        if self.halfwidth_katakana_count >= 4
            && self.halfwidth_katakana_count == self.katakana_count
            && 3 <= self.cjk_count
            && self.cjk_count == self.uncommon_cjk_count
        {
            1.0
        } else {
            0.0
        }
    }
}

#[allow(clippy::struct_excessive_bools)]
struct ArchaicUpperLower {
    buf: bool,
    character_count_since_last_sep: u32,
    successive_upper_lower_count: u32,
    successive_upper_lower_count_final: u32,
    character_count: u32,
    last_alpha_seen_upper: bool,
    last_alpha_seen_lower: bool,
    current_ascii_only: bool,
}

impl Default for ArchaicUpperLower {
    fn default() -> Self {
        Self {
            buf: false,
            character_count_since_last_sep: 0,
            successive_upper_lower_count: 0,
            successive_upper_lower_count_final: 0,
            character_count: 0,
            last_alpha_seen_upper: false,
            last_alpha_seen_lower: false,
            current_ascii_only: true,
        }
    }
}

impl ArchaicUpperLower {
    fn feed(&mut self, info: &CharInfo) {
        let is_concerned = info.alpha() && info.case_variable();
        if !is_concerned && self.character_count_since_last_sep > 0 {
            if self.character_count_since_last_sep <= 64
                && !info.digit()
                && !self.current_ascii_only
            {
                self.successive_upper_lower_count_final += self.successive_upper_lower_count;
            }
            self.successive_upper_lower_count = 0;
            self.character_count_since_last_sep = 0;
            self.buf = false;
            self.character_count += 1;
            self.current_ascii_only = true;
            return;
        }
        if self.current_ascii_only && !info.is_ascii {
            self.current_ascii_only = false;
        }
        if self.character_count_since_last_sep > 0 {
            if (info.upper() && self.last_alpha_seen_lower)
                || (info.lower() && self.last_alpha_seen_upper)
            {
                if self.buf {
                    self.successive_upper_lower_count += 2;
                    self.buf = false;
                } else {
                    self.buf = true;
                }
            } else {
                self.buf = false;
            }
        }
        self.character_count += 1;
        self.character_count_since_last_sep += 1;
        self.last_alpha_seen_upper = info.upper();
        self.last_alpha_seen_lower = info.lower();
    }

    fn ratio(&self) -> f64 {
        if self.character_count == 0 {
            return 0.0;
        }
        f64::from(self.successive_upper_lower_count_final) / f64::from(self.character_count)
    }
}

#[derive(Default)]
struct ArabicIsolatedForm {
    character_count: u32,
    isolated_form_count: u32,
}

impl ArabicIsolatedForm {
    fn feed(&mut self, info: &CharInfo) {
        self.character_count += 1;
        if info.is_arabic_isolated_form() {
            self.isolated_form_count += 1;
        }
    }

    fn ratio(&self) -> f64 {
        if self.character_count < 8 {
            return 0.0;
        }
        f64::from(self.isolated_form_count) / f64::from(self.character_count)
    }
}

/// Python's `round(x, ndigits)`: correctly rounded, ties to even.
pub(crate) fn py_round(x: f64, ndigits: usize) -> f64 {
    format!("{x:.ndigits$}").parse().unwrap_or(x)
}

/// `mess_ratio(decoded_sequence, maximum_threshold)`.
pub(crate) fn mess_ratio(sequence: &[char], maximum_threshold: f64) -> f64 {
    let seq_len = sequence.len();
    let step = if seq_len < 511 {
        32
    } else if seq_len < 1024 {
        64
    } else {
        128
    };
    let is_pure_ascii = sequence.iter().all(char::is_ascii);
    let mut sp = TooManySymbolOrPunctuation::default();
    let mut ta = TooManyAccentuated::default();
    let mut up = Unprintable::default();
    let mut sda = SuspiciousDuplicateAccent::default();
    let mut sr = SuspiciousRange::default();
    let mut sw = SuperWeirdWord::default();
    let mut cu = CjkUncommon::default();
    let mut sk = SuspiciousKatakana::default();
    let mut au = ArchaicUpperLower::default();
    let mut ai = ArabicIsolatedForm::default();
    let total = |sp: &TooManySymbolOrPunctuation,
                 ta: &TooManyAccentuated,
                 up: &Unprintable,
                 sda: &SuspiciousDuplicateAccent,
                 sr: &SuspiciousRange,
                 sw: &SuperWeirdWord,
                 cu: &CjkUncommon,
                 sk: &SuspiciousKatakana,
                 au: &ArchaicUpperLower,
                 ai: &ArabicIsolatedForm| {
        sp.ratio()
            + ta.ratio()
            + up.ratio()
            + sda.ratio()
            + sr.ratio()
            + sw.ratio()
            + cu.ratio()
            + sk.ratio()
            + au.ratio()
            + ai.ratio()
    };
    let mut mean_mess_ratio = 0.0;
    let mut broke = false;
    for block in sequence.chunks(step) {
        for &c in block {
            let info = char_info(c);
            up.feed(c, &info);
            sw.feed(c, &info);
            if is_pure_ascii {
                if info.printable() {
                    sp.feed(c, &info);
                }
                continue;
            }
            au.feed(&info);
            if info.printable() {
                sp.feed(c, &info);
                sr.feed(&info);
            }
            if info.alpha() {
                ta.feed(&info);
                if info.latin() {
                    sda.feed(&info);
                }
                if info.is_cjk() {
                    cu.feed(&info);
                    sk.feed(&info);
                } else if info.is_katakana() {
                    sk.feed(&info);
                }
                if info.is_arabic() {
                    ai.feed(&info);
                }
            }
        }
        mean_mess_ratio = total(&sp, &ta, &up, &sda, &sr, &sw, &cu, &sk, &au, &ai);
        if mean_mess_ratio >= maximum_threshold {
            broke = true;
            break;
        }
    }
    if !broke {
        let nl = char_info('\n');
        sw.feed('\n', &nl);
        if !is_pure_ascii {
            au.feed(&nl);
        }
        up.feed('\n', &nl);
        mean_mess_ratio = total(&sp, &ta, &up, &sda, &sr, &sw, &cu, &sk, &au, &ai);
    }
    py_round(mean_mess_ratio, 3)
}
